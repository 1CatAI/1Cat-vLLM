// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Mistral 5 (NemoChonk / Tekken v15) chat template renderer & family helpers.

use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use crate::chat_template::{RenderOptions, TemplateMessage};
use crate::parsers::ParserFamily;

/// Returns `true` when a lowercase family/architecture/model identifier targets Mistral 5 / Tekken.
pub(crate) fn is_mistral_ident(lower: &str) -> bool {
    lower.contains("mistral")
        || lower.contains("nemochonk")
        || lower.contains("ministral")
        || lower.contains("pixtral")
        || lower.contains("devstral")
}

/// Family-specific closing reasoning token candidates shared with `sampling_defaults.rs`.
pub(crate) fn close_think_candidates(family: ParserFamily) -> &'static [&'static str] {
    match family {
        ParserFamily::Inkling2 => &[
            "<|end_message|>",
            "<|/content_thinking|>",
            "<|content_text|>",
            "</think>",
        ],
        ParserFamily::Gemma4 => &["<channel|>", "</think>"],
        ParserFamily::Mistral5 => &["[/THINK]", "</think>"],
        ParserFamily::MuseGlimmer => &["<|eom|>", "<|eot|>"],
        ParserFamily::Qwen
        | ParserFamily::Qwen4
        | ParserFamily::DeepSeekV41
        | ParserFamily::DeepSeekV32
        | ParserFamily::Generic => &["</think>", "<|/content_thinking|>", "<channel|>"],
    }
}

/// Family-specific opening reasoning token candidates shared with `sampling_defaults.rs`.
pub(crate) fn open_think_candidates(family: ParserFamily) -> &'static [&'static str] {
    match family {
        ParserFamily::Inkling2 => &["<|content_thinking|>", "<|message_model|>", "<think>"],
        ParserFamily::Gemma4 => &["<|channel>thought", "<|channel>", "<think>"],
        ParserFamily::Mistral5 => &["[THINK]", "<think>"],
        ParserFamily::MuseGlimmer => &[
            "<|start|>assistant to=self<|message|>",
            "to=self<|message|>",
        ],
        ParserFamily::Qwen
        | ParserFamily::Qwen4
        | ParserFamily::DeepSeekV41
        | ParserFamily::DeepSeekV32
        | ParserFamily::Generic => &["<think>"],
    }
}

/// Resolves Mistral 5 `v15` `model_settings_builder.reasoning_effort` (`low` | `high` | `max` | None).
///
/// Official `NemoChonk` Tekken `v15` schema:
/// `{"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]}`.
pub(crate) fn resolve_mistral_reasoning_effort(opts: &RenderOptions<'_>) -> Option<&'static str> {
    let extra = opts.extra_kwargs;
    let enable_thinking = opts.enable_thinking.or_else(|| {
        extra
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    if enable_thinking == Some(false) {
        return None;
    }

    if let Some(raw_effort) = opts.reasoning_effort {
        return normalize_effort_str(raw_effort);
    }
    if let Some(val) = extra.and_then(|m| m.get("reasoning_effort")) {
        return match val {
            Value::Null => None,
            Value::String(s) => normalize_effort_str(s),
            _ => Some("high"),
        };
    }

    // Default from official `model_settings_builder.reasoning_effort.default`.
    Some("high")
}

fn normalize_effort_str(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "false" | "0" => None,
        "low" | "minimal" => Some("low"),
        "max" | "xhigh" | "very_high" => Some("max"),
        _ => Some("high"),
    }
}

fn normalize_mistral_tool(tool: &Value) -> Value {
    if tool.get("type").and_then(Value::as_str) == Some("function")
        && tool.get("function").is_some_and(Value::is_object)
    {
        return tool.clone();
    }
    let fn_obj = tool.get("function").unwrap_or(tool);
    let mut func = Map::new();
    if let Some(name) = fn_obj.get("name").and_then(Value::as_str) {
        func.insert("name".to_string(), Value::String(name.to_string()));
    }
    if let Some(desc) = fn_obj.get("description").and_then(Value::as_str) {
        func.insert("description".to_string(), Value::String(desc.to_string()));
    }
    let params = fn_obj
        .get("parameters")
        .or_else(|| fn_obj.get("input_schema"))
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    func.insert("parameters".to_string(), params);
    json!({
        "type": "function",
        "function": Value::Object(func),
    })
}

fn serialize_tool_arguments(val: &Value) -> String {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                trimmed.to_string()
            } else if trimmed.is_empty() {
                "{}".to_string()
            } else {
                serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Value::Null => "{}".to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    }
}

/// Renders chat messages in Mistral 5 (`NemoChonk`) Tekken `v15` wire format:
/// `<s>` + optional `[MODEL_SETTINGS]{"reasoning_effort":"..."}[/MODEL_SETTINGS]`
/// + optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
/// + optional `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`
/// + alternating `[INST]...[/INST]`, assistant (`[THINK]...[/THINK]` + content +
///   `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` + `</s>`), and `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
pub(crate) fn render_mistral5_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("<s>");

    if let Some(effort) = resolve_mistral_reasoning_effort(opts) {
        out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\":\"");
        out.push_str(effort);
        out.push_str("\"}[/MODEL_SETTINGS]");
    }

    let mut idx = 0usize;
    let mut leading_sys = String::new();
    while idx < messages.len() && matches!(messages[idx].role.as_str(), "system" | "developer") {
        if !messages[idx].content.is_empty() {
            if !leading_sys.is_empty() {
                leading_sys.push_str("\n\n");
            }
            leading_sys.push_str(&messages[idx].content);
        }
        idx += 1;
    }
    if !leading_sys.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&leading_sys);
        out.push_str("[/SYSTEM_PROMPT]");
    }

    if let Some(tools) = opts.tools
        && !tools.is_empty()
    {
        let normalized: Vec<Value> = tools.iter().map(normalize_mistral_tool).collect();
        let tools_json = serde_json::to_string(&normalized).unwrap_or_else(|_| "[]".to_string());
        out.push_str("[AVAILABLE_TOOLS]");
        out.push_str(&tools_json);
        out.push_str("[/AVAILABLE_TOOLS]");
    }

    for (pos, msg) in messages.iter().enumerate().skip(idx) {
        let is_last = pos + 1 == messages.len();
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&msg.content);
                out.push_str("[/SYSTEM_PROMPT]");
            }
            "user" => {
                out.push_str("[INST]");
                out.push_str(&msg.content);
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(ref reasoning) = msg.reasoning_content
                    && !reasoning.is_empty()
                {
                    out.push_str("[THINK]");
                    out.push_str(reasoning);
                    out.push_str("[/THINK]");
                }
                if !msg.content.is_empty() {
                    out.push_str(&msg.content);
                }
                if let Some(ref calls) = msg.tool_calls {
                    for (call_idx, tc) in calls.iter().enumerate() {
                        out.push_str("[TOOL_CALLS]");
                        out.push_str(&tc.function.name);
                        out.push_str("[CALL_ID]");
                        let cid = tc.id.trim();
                        if cid.is_empty() {
                            let _ = write!(out, "call_{call_idx}");
                        } else {
                            out.push_str(cid);
                        }
                        out.push_str("[ARGS]");
                        out.push_str(&serialize_tool_arguments(&tc.function.arguments));
                    }
                }
                if opts.add_generation_prompt || !is_last {
                    out.push_str("</s>");
                }
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                if let Some(cid) = msg
                    .tool_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    out.push_str("[CALL_ID]");
                    out.push_str(cid);
                    out.push_str("[TOOL_CONTENT]");
                }
                out.push_str(&msg.content);
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(&msg.content);
                out.push_str("[/INST]");
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{
        ChatTemplateRenderer, TemplateFamily, TemplateFunctionCall, TemplateToolCall,
        detect_implicit_thinking,
    };
    use crate::sampling_defaults::{
        ThinkingBudgetMask, find_close_think_token_for_family, find_open_think_token_for_family,
    };
    use onecat_engine::request::TokenMaskProvider;

    #[test]
    fn mistral5_chat_template_reasoning_effort_and_model_settings() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let msgs = vec![
            TemplateMessage::simple("system", "You are concise."),
            TemplateMessage::simple("user", "What is 2+2?"),
        ];

        // Default -> high reasoning effort.
        let r_default = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        );
        assert_eq!(
            r_default.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][INST]What is 2+2?[/INST]"
        );
        assert!(!r_default.implicit_thinking);

        // Explicit low / max effort.
        let r_low = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("low"),
                ..Default::default()
            },
        );
        assert!(
            r_low
                .text
                .starts_with("<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS]")
        );

        let r_max = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("max"),
                ..Default::default()
            },
        );
        assert!(
            r_max
                .text
                .starts_with("<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]")
        );

        // enable_thinking=false or reasoning_effort="none" omits [MODEL_SETTINGS].
        let r_off = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(
            r_off.text,
            "<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][INST]What is 2+2?[/INST]"
        );

        let r_none = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("none"),
                ..Default::default()
            },
        );
        assert!(!r_none.text.contains("[MODEL_SETTINGS]"));
    }

    #[test]
    fn mistral5_chat_template_tools_multiturn_and_assistant_prefill() {
        let renderer =
            ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
        let tools = vec![json!({
            "name": "get_weather",
            "description": "Fetch weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        })];

        let mut assistant_call = TemplateMessage::simple("assistant", "");
        assistant_call.reasoning_content = Some("Need city weather.".to_string());
        assistant_call.tool_calls = Some(vec![TemplateToolCall {
            id: "call_abc12".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        }]);

        let mut tool_result = TemplateMessage::simple("tool", "{\"temp_c\":18}");
        tool_result.tool_call_id = Some("call_abc12".to_string());

        let msgs = vec![
            TemplateMessage::simple("user", "Weather in Paris?"),
            assistant_call,
            tool_result,
        ];
        let rendered = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                tools: Some(&tools),
                ..Default::default()
            },
        );
        assert!(rendered.text.contains("[AVAILABLE_TOOLS]"));
        assert!(rendered.text.contains("\"type\":\"function\""));
        assert!(rendered.text.contains("\"name\":\"get_weather\""));
        assert!(rendered.text.contains("[INST]Weather in Paris?[/INST]"));
        assert!(rendered.text.contains(
            "[THINK]Need city weather.[/THINK][TOOL_CALLS]get_weather[CALL_ID]call_abc12[ARGS]{\"city\":\"Paris\"}</s>"
        ));
        assert!(rendered.text.contains(
            "[TOOL_RESULTS][CALL_ID]call_abc12[TOOL_CONTENT]{\"temp_c\":18}[/TOOL_RESULTS]"
        ));

        // Assistant prefill without generation prompt keeps [THINK] open and omits </s>.
        let prefill_msgs = vec![
            TemplateMessage::simple("user", "Solve"),
            TemplateMessage::simple("assistant", "[THINK]Step 1"),
        ];
        let prefill = renderer.render(
            &prefill_msgs,
            &RenderOptions {
                add_generation_prompt: false,
                ..Default::default()
            },
        );
        assert!(prefill.text.ends_with("[/INST][THINK]Step 1"));
        assert!(prefill.implicit_thinking);
    }

    #[test]
    fn mistral5_detect_implicit_thinking_and_budget_tokens() {
        assert!(!detect_implicit_thinking("<s>[INST]hello[/INST]"));
        assert!(detect_implicit_thinking("<s>[INST]hello[/INST][THINK]"));
        assert!(detect_implicit_thinking(
            "<s>[INST]hello[/INST][THINK]drafting"
        ));
        assert!(!detect_implicit_thinking(
            "<s>[INST]hello[/INST][THINK]done[/THINK]Answer"
        ));
        assert!(!detect_implicit_thinking(
            "<s>[INST]q1[/INST][THINK]t1[/THINK]a1</s>[INST]q2[/INST]"
        ));

        assert_eq!(
            TemplateFamily::detect("mistral5", "deepseek-flash"),
            TemplateFamily::Mistral5
        );
        assert_eq!(
            TemplateFamily::detect("", "NemoChonk-Nano-95B-A7B-Preview"),
            TemplateFamily::Mistral5
        );
        assert_eq!(
            ParserFamily::detect("nemochonk", "rsi-qwen"),
            ParserFamily::Mistral5
        );
        assert_eq!(
            ParserFamily::from_override("mistral5"),
            Some(ParserFamily::Mistral5)
        );

        let mut vocab: Vec<String> = (0..40).map(|i| format!("<SPECIAL_{i}>")).collect();
        vocab[34] = "[THINK]".to_string();
        vocab[35] = "[/THINK]".to_string();
        assert_eq!(
            find_open_think_token_for_family(&vocab, ParserFamily::Mistral5),
            Some(34)
        );
        assert_eq!(
            find_close_think_token_for_family(&vocab, ParserFamily::Mistral5),
            Some((35, "[/THINK]"))
        );

        let mask =
            ThinkingBudgetMask::new(1, 35, "[/THINK]", false, None).with_open_think_token(Some(34));
        assert!(mask.allowed_token_mask("[THINK]step0", 40).is_none());
        let forced = mask.allowed_token_mask("[THINK]step0 step1", 40).unwrap();
        assert_eq!(forced[35], 1);
        assert_eq!(forced.iter().filter(|&&b| b == 1).count(), 1);
        assert!(
            mask.allowed_token_mask("[THINK]step0[/THINK]answer", 40)
                .is_none()
        );
    }
}
