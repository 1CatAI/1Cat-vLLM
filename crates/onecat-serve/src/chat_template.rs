// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Jinja2 chat template renderer (minijinja) with HF auto-load, tools & multimodal extraction.

#[path = "mistral_chat.rs"]
pub(crate) mod mistral_chat;
#[path = "muse_glimmer_chat.rs"]
mod muse_glimmer_chat;

use std::fs;
use std::path::Path;

use minijinja::{Environment, Error as MiniJinjaError, ErrorKind, UndefinedBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tracing::{debug, warn};

use self::mistral_chat::{is_mistral_ident, render_mistral5_chat};
use self::muse_glimmer_chat::render_muse_glimmer_chat;
use crate::parsers::muse_glimmer::is_muse_glimmer_ident;

use crate::chat_template_pycompat::pycompat_unknown_method;
use crate::chat_templates_builtin::{
    GEMMA4_TEMPLATE, INKLING2_TEMPLATE, LLAMA3_TEMPLATE, PositionalToolPlan, QWEN_CHATML_TEMPLATE,
    format_utc_now, plan_positional_tool_alignment, render_qwen4_chat,
};
pub use crate::chat_templates_builtin::{
    ImagePart, MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds,
    extract_content_and_images, extract_content_and_media, media_to_images,
    parse_anthropic_image_source, parse_image_url, parse_video_part, try_extract_content_and_media,
    try_parse_anthropic_image_source, try_parse_image_url, try_parse_video_part,
};
pub(crate) use crate::chat_templates_builtin::{
    validate_tool_result_references, validate_tool_result_references_with_mode,
};
use crate::chat_templates_deepseek::{
    is_deepseek_v41_ident, render_deepseek_v32_chat, render_deepseek_v41_chat,
};

/// Built-in fallback template families when `tokenizer_config.json` is missing
/// or contains Python-only Jinja2 constructs unsupported by `minijinja`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateFamily {
    QwenChatMl,
    Qwen4,
    DeepSeekV41,
    DeepSeekV32,
    Inkling2,
    Llama3,
    Gemma4,
    Mistral5,
    MuseGlimmer,
}

impl TemplateFamily {
    fn from_identifier(ident: &str) -> Option<Self> {
        let s = ident.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if is_deepseek_v41_ident(&s) {
            Some(Self::DeepSeekV41)
        } else if s.contains("deepseek") {
            Some(Self::DeepSeekV32)
        } else if s.contains("gemma") {
            Some(Self::Gemma4)
        } else if s.contains("inkling") {
            Some(Self::Inkling2)
        } else if is_mistral_ident(&s) {
            Some(Self::Mistral5)
        } else if is_muse_glimmer_ident(&s) {
            Some(Self::MuseGlimmer)
        } else if s.contains("llama") {
            Some(Self::Llama3)
        } else if s.contains("qwen4") {
            Some(Self::Qwen4)
        } else if s.contains("qwen") {
            Some(Self::QwenChatMl)
        } else {
            None
        }
    }

    /// Detects the fallback chat template family. Known model architecture/family strings
    /// always take strict precedence; `served_name` is only inspected when `model_family` is
    /// unknown or empty.
    pub fn detect(model_family: &str, served_name: &str) -> Self {
        Self::from_identifier(model_family)
            .or_else(|| Self::from_identifier(served_name))
            .unwrap_or(Self::QwenChatMl)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::QwenChatMl => "qwen_chatml",
            Self::Qwen4 => "qwen4",
            Self::DeepSeekV41 => "deepseek_v41",
            Self::DeepSeekV32 => "deepseek_v32",
            Self::Inkling2 => "inkling2",
            Self::Llama3 => "llama3",
            Self::Gemma4 => "gemma4",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
        }
    }

    fn builtin_name(self) -> &'static str {
        match self {
            Self::QwenChatMl => "builtin_qwen_chatml",
            Self::Qwen4 => "builtin_qwen4",
            Self::DeepSeekV41 => "builtin_deepseek_v41",
            Self::DeepSeekV32 => "builtin_deepseek_v32",
            Self::Inkling2 => "builtin_inkling2",
            Self::Llama3 => "builtin_llama3",
            Self::Gemma4 => "builtin_gemma4",
            Self::Mistral5 => "builtin_mistral5",
            Self::MuseGlimmer => "builtin_muse_glimmer",
        }
    }
}

/// Tool call representation passed to Jinja2 chat templates in assistant history turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateFunctionCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: TemplateFunctionCall,
}

/// Normalized chat message supplied to `ChatTemplateRenderer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<TemplateToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip)]
    pub images: Vec<ImagePart>,
    #[serde(skip)]
    pub media: Vec<MediaPart>,
    #[serde(skip)]
    pub(crate) response_items: Vec<(String, Value)>,
}

impl TemplateMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
            media: Vec::new(),
            response_items: Vec::new(),
        }
    }
}

/// Rendering flags for chat template evaluation.
#[derive(Debug, Clone, Default)]
pub struct RenderOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tools: Option<&'a [Value]>,
    pub extra_kwargs: Option<&'a Map<String, Value>>,
}

/// Rendered prompt string plus metadata derived from the prompt tail.
#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub text: String,
    pub implicit_thinking: bool,
    pub image_count: usize,
    /// Optional permutation of input `messages` indices when the active template reorders
    /// turns (e.g. Qwen4 tool-response alignment), so multimodal extraction preserves placeholder order.
    pub message_order: Option<Vec<usize>>,
}

/// Production Jinja2 chat template engine backed by `minijinja::Environment<'static>`.
pub struct ChatTemplateRenderer {
    env: Environment<'static>,
    hf_template: Option<Environment<'static>>,
    hf_has_think_tag: bool,
    hf_uses_tool_call_id: bool,
    fallback_family: TemplateFamily,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplateRenderer {
    /// Loads `chat_template`, `bos_token`, and `eos_token` from `<model_path>/tokenizer_config.json`
    /// (falling back to `<pack_dir>/tokenizer_config.json` and `chat_template.jinja`),
    /// while always registering clean built-in family templates as safe fallbacks.
    pub fn from_model_paths(
        model_path: &Path,
        pack_dir: &Path,
        model_family: &str,
        served_name: &str,
    ) -> Self {
        let fallback_family = TemplateFamily::detect(model_family, served_name);
        let loaded =
            load_hf_template_config(model_path).or_else(|| load_hf_template_config(pack_dir));

        match loaded {
            Some(cfg) => Self::build(cfg.template, cfg.bos_token, cfg.eos_token, fallback_family),
            None => Self::build(None, String::new(), String::new(), fallback_family),
        }
    }

    /// Creates a renderer from an explicit Jinja2 template string (useful for tests & overrides).
    pub fn from_template_str(
        template: Option<&str>,
        bos_token: &str,
        eos_token: &str,
        fallback_family: TemplateFamily,
    ) -> Self {
        Self::build(
            template.map(ToOwned::to_owned),
            bos_token.to_string(),
            eos_token.to_string(),
            fallback_family,
        )
    }

    fn build(
        hf_template: Option<String>,
        bos_token: String,
        eos_token: String,
        fallback_family: TemplateFamily,
    ) -> Self {
        let mut env = make_env();
        let _ = env.add_template("builtin_qwen_chatml", QWEN_CHATML_TEMPLATE);
        let _ = env.add_template("builtin_inkling2", INKLING2_TEMPLATE);
        let _ = env.add_template("builtin_llama3", LLAMA3_TEMPLATE);
        let _ = env.add_template("builtin_gemma4", GEMMA4_TEMPLATE);

        let hf_has_think_tag = hf_template
            .as_deref()
            .is_some_and(|t| t.contains("<think>"));
        let hf_uses_tool_call_id = hf_template
            .as_deref()
            .is_some_and(|t| t.contains("tool_call_id"));
        let hf_template = hf_template.filter(|s| !s.trim().is_empty()).and_then(|tpl| {
            match compile_hf(tpl) {
                Ok(compiled) => Some(compiled),
                Err(e) => {
                    warn!(
                        error = %e,
                        family = ?fallback_family,
                        "HF chat_template failed to compile in minijinja; using built-in family template"
                    );
                    None
                }
            }
        });

        Self {
            env,
            hf_template,
            hf_has_think_tag,
            hf_uses_tool_call_id,
            fallback_family,
            bos_token,
            eos_token,
        }
    }

    pub fn has_hf_template(&self) -> bool {
        self.hf_template.is_some()
    }

    pub fn fallback_family(&self) -> TemplateFamily {
        self.fallback_family
    }

    /// Renders `messages` into a model-ready prompt string.
    /// Automatically falls back to the built-in family template if a HuggingFace
    /// template uses unsupported Python methods at render time.
    pub fn render(&self, messages: &[TemplateMessage], opts: &RenderOptions<'_>) -> RenderedPrompt {
        let image_count: usize = messages
            .iter()
            .map(|m| {
                if m.media.is_empty() {
                    m.images.len()
                } else {
                    m.media.len()
                }
            })
            .sum();
        let plan = plan_positional_tool_alignment(messages);
        let is_reordered = plan.is_reordered();
        let needs_adjust = is_reordered || !plan.content_overrides.is_empty();

        let (text, message_order) = if let Some(ref hf) = self.hf_template {
            let hf_ctx = if !self.hf_uses_tool_call_id && needs_adjust {
                self.build_context_planned(messages, &plan, opts)
            } else {
                self.build_context(messages, opts)
            };
            match hf.get_template("hf_chat").and_then(|t| t.render(&hf_ctx)) {
                Ok(rendered) => {
                    let mo = (!self.hf_uses_tool_call_id && is_reordered).then_some(plan.order);
                    (rendered, mo)
                }
                Err(e) => {
                    debug!(
                        error = %e,
                        family = ?self.fallback_family,
                        "HF chat_template render fell back to built-in family template"
                    );
                    let fb_ctx = if self.hf_uses_tool_call_id && needs_adjust {
                        self.build_context_planned(messages, &plan, opts)
                    } else {
                        hf_ctx
                    };
                    self.render_fallback(&fb_ctx, messages, &plan, is_reordered, opts)
                }
            }
        } else {
            let fb_ctx = if needs_adjust {
                self.build_context_planned(messages, &plan, opts)
            } else {
                self.build_context(messages, opts)
            };
            self.render_fallback(&fb_ctx, messages, &plan, is_reordered, opts)
        };

        let implicit_thinking = detect_implicit_thinking(&text);
        RenderedPrompt {
            text,
            implicit_thinking,
            image_count,
            message_order,
        }
    }

    fn build_context(&self, messages: &[TemplateMessage], opts: &RenderOptions<'_>) -> Value {
        let msgs_val = serde_json::to_value(messages).unwrap_or_else(|_| Value::Array(Vec::new()));
        self.build_context_value(msgs_val, opts)
    }

    fn build_context_planned(
        &self,
        messages: &[TemplateMessage],
        plan: &PositionalToolPlan,
        opts: &RenderOptions<'_>,
    ) -> Value {
        let msgs_val = if plan.content_overrides.is_empty() {
            let ordered: Vec<&TemplateMessage> =
                plan.order.iter().map(|&idx| &messages[idx]).collect();
            serde_json::to_value(&ordered).unwrap_or_else(|_| Value::Array(Vec::new()))
        } else {
            let adjusted: Vec<TemplateMessage> = plan
                .order
                .iter()
                .map(|&idx| {
                    let mut cloned = messages[idx].clone();
                    if let Some(ov) = plan.content_overrides.get(&idx) {
                        cloned.content.clone_from(ov);
                    }
                    cloned
                })
                .collect();
            serde_json::to_value(&adjusted).unwrap_or_else(|_| Value::Array(Vec::new()))
        };
        self.build_context_value(msgs_val, opts)
    }

    fn build_context_value(&self, msgs_val: Value, opts: &RenderOptions<'_>) -> Value {
        let mut map = Map::new();
        map.insert("messages".to_string(), msgs_val);
        map.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(opts.add_generation_prompt),
        );
        map.insert(
            "bos_token".to_string(),
            Value::String(self.bos_token.clone()),
        );
        map.insert(
            "eos_token".to_string(),
            Value::String(self.eos_token.clone()),
        );
        if let Some(tools) = opts.tools
            && !tools.is_empty()
        {
            map.insert("tools".to_string(), Value::Array(tools.to_vec()));
        }
        if let Some(et) = opts.enable_thinking {
            map.insert("enable_thinking".to_string(), Value::Bool(et));
        }
        if let Some(eff) = opts.reasoning_effort {
            map.insert(
                "reasoning_effort".to_string(),
                Value::String(eff.to_string()),
            );
        }
        if let Some(extra) = opts.extra_kwargs {
            for (k, v) in extra {
                map.insert(k.clone(), v.clone());
            }
        }
        if self.fallback_family == TemplateFamily::MuseGlimmer
            && (map.get("enable_thinking") == Some(&Value::Bool(false))
                || map.get("reasoning_effort").and_then(Value::as_str) == Some("none"))
        {
            map.insert("reasoning_effort".to_string(), Value::String("low".into()));
        } else if matches!(
            self.fallback_family,
            TemplateFamily::Inkling2 | TemplateFamily::Mistral5
        ) && map.get("enable_thinking") == Some(&Value::Bool(false))
        {
            map.insert("reasoning_effort".to_string(), Value::String("none".into()));
        }
        Value::Object(map)
    }

    fn render_named(&self, name: &str, ctx: &Value) -> Result<String, MiniJinjaError> {
        let tmpl = self.env.get_template(name)?;
        tmpl.render(ctx)
    }

    fn render_fallback(
        &self,
        ctx: &Value,
        messages: &[TemplateMessage],
        plan: &PositionalToolPlan,
        is_reordered: bool,
        opts: &RenderOptions<'_>,
    ) -> (String, Option<Vec<usize>>) {
        match self.fallback_family {
            TemplateFamily::Qwen4 => {
                let (text, order) = render_qwen4_chat(messages, opts);
                return (text, Some(order));
            }
            TemplateFamily::DeepSeekV41 => {
                let (text, order) = render_deepseek_v41_chat(messages, opts);
                return (text, Some(order));
            }
            TemplateFamily::DeepSeekV32 => {
                let (text, order) = render_deepseek_v32_chat(messages, opts);
                return (text, Some(order));
            }
            TemplateFamily::Mistral5 => {
                return (render_mistral5_chat(messages, opts), None);
            }
            TemplateFamily::MuseGlimmer => {
                return (render_muse_glimmer_chat(messages, opts), None);
            }
            _ => {}
        }
        let effective_ctx;
        let ctx_ref = if self.hf_has_think_tag
            && opts.enable_thinking.is_none()
            && self.fallback_family == TemplateFamily::QwenChatMl
        {
            let mut cloned = ctx.clone();
            if let Some(map) = cloned.as_object_mut() {
                map.entry("enable_thinking".to_string())
                    .or_insert(Value::Bool(true));
            }
            effective_ctx = cloned;
            &effective_ctx
        } else {
            ctx
        };
        if let Ok(s) = self.render_named(self.fallback_family.builtin_name(), ctx_ref) {
            return (s, is_reordered.then(|| plan.order.clone()));
        }
        let mut out = String::new();
        for &idx in &plan.order {
            let m = &messages[idx];
            out.push_str("<|im_start|>");
            out.push_str(&m.role);
            out.push('\n');
            out.push_str(plan.effective_content(idx, m));
            out.push_str("<|im_end|>\n");
        }
        if opts.add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
        }
        (out, is_reordered.then(|| plan.order.clone()))
    }
}

/// Keep the model template in its own environment. HF's generation blocks mark
/// training spans and render their body unchanged for inference. Rewrite only
/// the rejected statement token so whitespace controls and literal text survive.
fn compile_hf(mut source: String) -> Result<Environment<'static>, MiniJinjaError> {
    let mut env = make_env();
    loop {
        let Err(err) = env.add_template_owned("hf_chat", source.clone()) else {
            return Ok(env);
        };
        let Some(range) = err.range() else {
            return Err(err);
        };
        let replacement = match (err.detail(), source.get(range.clone())) {
            (Some("unknown statement generation"), Some("generation")) => "if true",
            (Some("unknown statement endgeneration"), Some("endgeneration")) => "endif",
            _ => return Err(err),
        };
        source.replace_range(range, replacement);
    }
}

fn make_env<'s>() -> Environment<'s> {
    let mut env = Environment::new();
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, MiniJinjaError> {
            Err(MiniJinjaError::new(ErrorKind::InvalidOperation, msg))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        format_utc_now(&fmt)
    });
    env
}

/// Detects whether a rendered prompt leaves an unclosed `<think>` tag at the end of the
/// assistant generation prompt, putting the model into implicit thinking mode (Qwen3.5/Qwen4/DeepSeek).
pub fn detect_implicit_thinking(prompt: &str) -> bool {
    let tail = prompt.trim_end();
    if tail.ends_with("<think>")
        || tail.ends_with("[THINK]")
        || tail.ends_with("<|content_thinking|>")
        || tail.ends_with("<|channel>thought")
    {
        return true;
    }
    const GEN_ANCHORS: &[&str] = &[
        "<|im_start|>assistant",
        "<｜Assistant｜>",
        "<|message_model|>",
        "<|turn>model",
        "<|start_header_id|>assistant<|end_header_id|>",
        "[/INST]",
    ];
    let Some(gen_anchor) = GEN_ANCHORS.iter().filter_map(|a| prompt.rfind(a)).max() else {
        return false;
    };
    let after_gen = &prompt[gen_anchor..];
    if let Some(o) = after_gen.rfind("<|channel>thought") {
        return after_gen.rfind("<channel|>").is_none_or(|c| o > c);
    }
    if let Some(o) = after_gen.rfind("<|content_thinking|>") {
        let closed = after_gen
            .rfind("<|end_message|>")
            .into_iter()
            .chain(after_gen.rfind("<|content_text|>"))
            .max();
        return closed.is_none_or(|c| o > c);
    }
    if let Some(o) = after_gen.rfind("[THINK]") {
        return after_gen.rfind("[/THINK]").is_none_or(|c| o > c);
    }
    match (after_gen.rfind("<think>"), after_gen.rfind("</think>")) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    }
}

struct HfTemplateConfig {
    template: Option<String>,
    bos_token: String,
    eos_token: String,
}

fn load_hf_template_config(dir: &Path) -> Option<HfTemplateConfig> {
    if dir.as_os_str().is_empty() {
        return None;
    }
    let cfg_path = dir.join("tokenizer_config.json");
    let jinja_path = dir.join("chat_template.jinja");
    if !cfg_path.is_file() && !jinja_path.is_file() {
        return None;
    }

    let mut template: Option<String> = None;
    let mut bos_token = String::new();
    let mut eos_token = String::new();

    if let Ok(raw) = fs::read_to_string(&cfg_path)
        && let Ok(root) = serde_json::from_str::<Value>(&raw)
    {
        bos_token = extract_special_token(root.get("bos_token"));
        eos_token = extract_special_token(root.get("eos_token"));
        template = extract_chat_template_value(root.get("chat_template"));
    }
    if template.is_none()
        && let Ok(raw_jinja) = fs::read_to_string(&jinja_path)
        && !raw_jinja.trim().is_empty()
    {
        template = Some(raw_jinja);
    }
    Some(HfTemplateConfig {
        template,
        bos_token,
        eos_token,
    })
}

fn extract_special_token(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => map
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

fn extract_chat_template_value(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if item.get("name").and_then(Value::as_str) == Some("default")
                    && let Some(t) = item.get("template").and_then(Value::as_str)
                {
                    return Some(t.to_string());
                }
            }
            arr.first()
                .and_then(|item| item.get("template").and_then(Value::as_str))
                .map(ToOwned::to_owned)
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "chat_template_tests.rs"]
mod tests;
