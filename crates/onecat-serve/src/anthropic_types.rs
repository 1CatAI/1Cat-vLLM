// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Anthropic Messages API (/v1/messages) DTOs & template conversion helpers.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::chat_template::{
    ImagePart, MediaPart, TemplateFunctionCall, TemplateMessage, TemplateToolCall,
    VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds, media_to_images,
    try_extract_content_and_media, try_parse_anthropic_image_source, try_parse_image_url,
    try_parse_video_part,
};
use crate::grammar::ResponseFormat;
use crate::sampling_defaults::extract_anthropic_document_text;

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicContentBlock {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<Value>,
    #[serde(default)]
    pub source: Option<Value>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub tool_use_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub input: Option<Value>,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub is_error: Option<bool>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub url: Option<Value>,
    #[serde(default)]
    pub video_url: Option<Value>,
    #[serde(default)]
    pub video: Option<Value>,
    #[serde(default)]
    pub frames: Option<Vec<Value>>,
    #[serde(default)]
    pub min_pixels: Option<usize>,
    #[serde(default)]
    pub max_pixels: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicMessageContent,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_object_schema")]
    pub input_schema: Value,
}

fn default_object_schema() -> Value {
    json!({"type": "object"})
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicToolChoice {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicOutputConfig {
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub format: Option<ResponseFormat>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    pub min_pixels: Option<usize>,
    #[serde(default)]
    pub max_pixels: Option<usize>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    #[serde(default)]
    pub cache_creation_input_tokens: usize,
    #[serde(default)]
    pub cache_read_input_tokens: usize,
    pub output_tokens: usize,
}

impl AnthropicUsage {
    pub fn with_cache(
        total_prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    ) -> Self {
        let cached = cached_tokens.min(total_prompt_tokens);
        Self {
            input_tokens: total_prompt_tokens - cached,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: cached,
            output_tokens,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicOutBlock {
    Thinking {
        thinking: String,
        signature: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub content: Vec<AnthropicOutBlock>,
    pub model: String,
    pub stop_reason: &'static str,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

pub fn anthropic_tools_to_openai(tools: &[AnthropicTool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            let mut fn_obj = Map::new();
            fn_obj.insert("name".to_string(), Value::String(t.name.clone()));
            if let Some(ref desc) = t.description {
                fn_obj.insert("description".to_string(), Value::String(desc.clone()));
            }
            fn_obj.insert("parameters".to_string(), t.input_schema.clone());
            json!({ "type": "function", "function": Value::Object(fn_obj) })
        })
        .collect()
}

pub fn anthropic_to_template_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Vec<TemplateMessage> {
    try_anthropic_to_template_messages(system, messages).unwrap_or_default()
}

pub fn try_anthropic_to_template_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Result<Vec<TemplateMessage>, String> {
    let mut out = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(blocks) => {
                let mut parts = Vec::with_capacity(blocks.len());
                for (idx, blk) in blocks.into_iter().enumerate() {
                    match blk.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            let t = require_anthropic_text(blk.text, "system", idx, &blk.kind)?;
                            parts.push(t);
                        }
                        other => {
                            return Err(format!("unsupported system[{idx}] block type '{other}'"));
                        }
                    }
                }
                parts.join("\n")
            }
        };
        if !sys_text.is_empty() {
            out.push(TemplateMessage::simple("system", sys_text));
        }
    }

    for msg in messages {
        match msg.content {
            AnthropicMessageContent::Text(s) => out.push(TemplateMessage::simple(msg.role, s)),
            AnthropicMessageContent::Blocks(blocks) => {
                convert_anthropic_blocks(&msg.role, blocks, &mut tool_names, &mut out)?;
            }
        }
    }
    Ok(out)
}

fn require_anthropic_text(
    val: Option<Value>,
    section: &str,
    idx: usize,
    kind: &str,
) -> Result<String, String> {
    match val {
        Some(Value::String(t)) => Ok(t),
        None => Err(format!(
            "invalid {section}[{idx}] '{kind}': missing or null required string field 'text'"
        )),
        Some(_) => Err(format!(
            "invalid {section}[{idx}] '{kind}': 'text' must be a string"
        )),
    }
}

fn convert_anthropic_blocks(
    role: &str,
    blocks: Vec<AnthropicContentBlock>,
    tool_names: &mut HashMap<String, String>,
    out: &mut Vec<TemplateMessage>,
) -> Result<(), String> {
    let mut text = String::new();
    let mut saw_text_block = false;
    let mut reasoning = String::new();
    let mut images: Vec<ImagePart> = Vec::new();
    let mut media: Vec<MediaPart> = Vec::new();
    let mut tool_calls: Vec<TemplateToolCall> = Vec::new();
    let mut tool_results: Vec<TemplateMessage> = Vec::new();

    for (blk_idx, blk) in blocks.into_iter().enumerate() {
        match blk.kind.as_str() {
            "text" | "input_text" | "output_text" => {
                let t = require_anthropic_text(blk.text, "content", blk_idx, &blk.kind)?;
                saw_text_block = true;
                text.push_str(&t);
            }
            "thinking" => {
                if let Some(th) = blk.thinking {
                    reasoning.push_str(&th);
                }
            }
            "redacted_thinking" => {}
            "image" => {
                let img = if let Some(ref src) = blk.source {
                    try_parse_anthropic_image_source(src)
                        .map_err(|e| format!("content[{blk_idx}]: {e}"))?
                } else if let Some(ref url_val) = blk.url {
                    let Some(url) = url_val.as_str() else {
                        return Err(format!(
                            "invalid content[{blk_idx}] 'image': 'url' must be a string"
                        ));
                    };
                    try_parse_image_url(url).map_err(|e| format!("content[{blk_idx}]: {e}"))?
                } else {
                    return Err(format!(
                        "invalid content[{blk_idx}] 'image': missing required 'source' object or 'url' string"
                    ));
                };
                let bounds = VisionPixelBounds {
                    min_pixels: blk.min_pixels,
                    max_pixels: blk.max_pixels,
                };
                images.push(img.clone());
                media.push(MediaPart::Image { part: img, bounds });
                text.push_str(VISION_PLACEHOLDER);
            }
            "video" | "video_url" | "input_video" => {
                let mut obj = Map::new();
                if let Some(v) = blk.video_url {
                    obj.insert("video_url".to_string(), v);
                }
                if let Some(v) = blk.video {
                    obj.insert("video".to_string(), v);
                }
                if let Some(f) = blk.frames {
                    obj.insert("frames".to_string(), Value::Array(f));
                }
                if let Some(u) = blk.url {
                    obj.insert("url".to_string(), u);
                }
                if let Some(s) = blk.source {
                    obj.insert("source".to_string(), s);
                }
                if let Some(lo) = blk.min_pixels {
                    obj.insert("min_pixels".to_string(), Value::from(lo as u64));
                }
                if let Some(hi) = blk.max_pixels {
                    obj.insert("max_pixels".to_string(), Value::from(hi as u64));
                }
                let (frames, bounds) = try_parse_video_part(&Value::Object(obj), blk_idx)?;
                media.push(MediaPart::Video { frames, bounds });
                text.push_str(VIDEO_PLACEHOLDER);
            }
            "tool_use" => {
                let id = blk.id.unwrap_or_else(|| "call_0".to_string());
                let name = blk.name.unwrap_or_default();
                if !id.is_empty() && !name.is_empty() {
                    tool_names.insert(id.clone(), name.clone());
                }
                let arguments = blk.input.unwrap_or_else(|| Value::Object(Map::new()));
                tool_calls.push(TemplateToolCall {
                    id,
                    kind: "function".to_string(),
                    function: TemplateFunctionCall { name, arguments },
                });
            }
            "tool_result" => {
                let (mut res_text, res_media) =
                    try_extract_content_and_media(blk.content.as_ref())?;
                if blk.is_error == Some(true) && !res_text.starts_with("[TOOL ERROR]") {
                    res_text = if res_text.is_empty() {
                        "[TOOL ERROR]".to_string()
                    } else {
                        format!("[TOOL ERROR]\n{res_text}")
                    };
                }
                let resolved_name = blk
                    .tool_use_id
                    .as_deref()
                    .and_then(|id| tool_names.get(id))
                    .cloned()
                    .or(blk.name);
                let mut tm = TemplateMessage::simple("tool", res_text);
                tm.name = resolved_name;
                tm.tool_call_id = blk.tool_use_id;
                tm.images = media_to_images(&res_media);
                tm.media = res_media;
                tool_results.push(tm);
            }
            "document" => {
                let doc_text =
                    extract_anthropic_document_text(blk.source.as_ref(), blk.title.as_deref())?;
                if !text.is_empty() && !doc_text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&doc_text);
            }
            other => {
                return Err(format!("unsupported content[{blk_idx}] type '{other}'"));
            }
        }
    }

    let has_tool_results = !tool_results.is_empty();
    for tr in tool_results {
        out.push(tr);
    }
    if !text.is_empty()
        || (saw_text_block && !has_tool_results)
        || !reasoning.is_empty()
        || !tool_calls.is_empty()
        || !images.is_empty()
        || !media.is_empty()
    {
        out.push(TemplateMessage {
            role: role.to_string(),
            content: text,
            name: None,
            tool_call_id: None,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            reasoning_content: if reasoning.is_empty() {
                None
            } else {
                Some(reasoning)
            },
            images,
            media,
            response_items: Vec::new(),
        });
    }
    Ok(())
}
