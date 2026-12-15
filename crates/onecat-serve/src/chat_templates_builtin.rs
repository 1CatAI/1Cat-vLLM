// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Built-in Jinja2 fallback chat templates & multimodal content extraction.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::chat_template::{RenderOptions, TemplateMessage, TemplateToolCall};
pub use crate::media_parse::{
    AUDIO_PLACEHOLDER, AudioPart, ImagePart, MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER,
    VisionPixelBounds, extract_content_and_images, extract_content_and_media, media_to_images,
    parse_anthropic_image_source, parse_audio_part, parse_audio_url, parse_image_url,
    parse_video_part, try_extract_content_and_media, try_parse_anthropic_image_source,
    try_parse_image_url, try_parse_video_part,
};

pub(crate) fn format_utc_now(fmt: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

pub(crate) const QWEN_CHATML_TEMPLATE: &str = r#"{%- if tools -%}
<|im_start|>system
{% if messages and messages[0].role == 'system' %}{{ messages[0].content }}{% else %}You are a helpful assistant.{% endif %}

# Tools

You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>{% for tool in tools %}
{{ tool | tojson }}{% endfor %}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
{% elif messages and messages[0].role == 'system' -%}
<|im_start|>system
{{ messages[0].content }}<|im_end|>
{% endif -%}
{%- for msg in messages -%}
{%- if loop.first and msg.role == 'system' -%}
{%- elif msg.role == 'tool' -%}
<|im_start|>user
<tool_response>
{{ msg.content }}
</tool_response><|im_end|>
{% elif msg.role == 'assistant' -%}
<|im_start|>assistant
{% if msg.reasoning_content %}<think>
{{ msg.reasoning_content }}
</think>
{% endif %}{{ msg.content }}{% if msg.tool_calls %}{% for tc in msg.tool_calls %}
<tool_call>
{"name": {{ tc.function.name | tojson }}, "arguments": {{ tc.function.arguments | tojson }}}
</tool_call>{% endfor %}{% endif %}<|im_end|>
{% else -%}
<|im_start|>{{ msg.role }}
{{ msg.content }}<|im_end|>
{% endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking == true %}<think>
{% elif enable_thinking is defined and enable_thinking == false %}<think>

</think>

{% endif %}{%- endif -%}"#;

pub(crate) const INKLING2_TEMPLATE: &str = r#"{%- if tools -%}<|message_system|>tool_declare<|content_xml|>[{%- for tool in tools -%}{%- set fn = tool.function if tool.function is defined else tool -%}{"description":{{ (fn.description if fn.description is defined and fn.description else "") | tojson }},"name":{{ fn.name | tojson }},"parameters":{{ (fn.parameters if fn.parameters is defined and fn.parameters else {}) | tojson }},"type":{{ (tool.type if tool.type is defined and tool.type else "function") | tojson }}}{%- if not loop.last -%},{%- endif -%}{%- endfor -%}]<|end_message|>{%- endif -%}{%- for msg in messages -%}{%- if msg.role == 'system' -%}<|message_system|><|content_text|>{{ msg.content }}<|end_message|>{%- endif -%}{%- endfor -%}<|message_system|><|content_text|>Thinking effort level: {%- if enable_thinking is defined and enable_thinking == false -%}0{%- else -%}0.9{%- endif -%}<|end_message|>{%- for msg in messages -%}{%- if msg.role == 'system' -%}{%- elif msg.role == 'tool' -%}<|message_tool|>{{ msg.name if msg.name else '' }}<|content_text|>{{ msg.content }}<|end_message|>{%- elif msg.role == 'assistant' -%}{%- if msg.reasoning_content -%}<|message_model|><|content_thinking|>{{ msg.reasoning_content }}<|end_message|>{%- endif -%}{%- if msg.content or not msg.tool_calls -%}<|message_model|><|content_text|>{{ msg.content }}<|end_message|>{%- endif -%}{%- if msg.tool_calls -%}{%- for tc in msg.tool_calls -%}<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>{"name":{{ tc.function.name | tojson }},"args":{{ tc.function.arguments if tc.function.arguments is string else (tc.function.arguments | tojson) }}}<|end_message|>{%- endfor -%}{%- endif -%}<|content_model_end_sampling|>{%- else -%}<|message_user|><|content_text|>{{ msg.content }}<|end_message|>{%- endif -%}{%- endfor -%}"#;

pub(crate) const LLAMA3_TEMPLATE: &str = r#"<|begin_of_text|>{%- for msg in messages -%}<|start_header_id|>{{ msg.role }}<|end_header_id|>

{{ msg.content }}<|eot_id|>{%- endfor -%}{%- if add_generation_prompt -%}<|start_header_id|>assistant<|end_header_id|>

{%- endif -%}"#;

pub(crate) const GEMMA4_TEMPLATE: &str = r#"{%- if bos_token -%}{{ bos_token }}{%- else -%}<bos>{%- endif -%}{%- if (enable_thinking is defined and enable_thinking == true) or tools or (messages and (messages[0].role == 'system' or messages[0].role == 'developer')) -%}<|turn>system
{% if enable_thinking is defined and enable_thinking == true %}<|think|>
{% endif %}{%- if messages and (messages[0].role == 'system' or messages[0].role == 'developer') -%}{{ messages[0].content }}{%- endif -%}{%- if tools -%}{% for tool in tools %}<|tool>declaration:{{ tool.function.name if tool.function is defined else tool.name }}{{ tool | tojson }}<tool|>{% endfor %}{%- endif -%}<turn|>
{% endif -%}{%- for msg in messages -%}{%- if loop.first and (msg.role == 'system' or msg.role == 'developer') -%}{%- elif msg.role == 'tool' -%}<|turn>user
<|tool_response>response:{{ msg.name if msg.name else 'unknown' }}{value:{{ msg.content | tojson }}}<tool_response|><turn|>
{% elif msg.role == 'assistant' or msg.role == 'model' -%}<|turn>model
{% if msg.reasoning_content %}<|channel>thought
{{ msg.reasoning_content }}
<channel|>{% endif %}{% if msg.tool_calls %}{% for tc in msg.tool_calls %}<|tool_call>call:{{ tc.function.name }}{{ tc.function.arguments | tojson }}<tool_call|>{% endfor %}{% endif %}{{ msg.content }}<turn|>
{% else -%}<|turn>{{ msg.role }}
{{ msg.content }}<turn|>
{% endif -%}{%- endfor -%}{%- if add_generation_prompt -%}<|turn>model
{% endif -%}"#;

/// Resolves Qwen4's effective `reasoning_effort` (`"off"`, `"low"`, `"high"`, `"xhigh"`)
/// matching official `Qwen4ChatEncoder.normalize_thinking_controls`.
pub(crate) fn resolve_qwen4_reasoning_effort(opts: &RenderOptions<'_>) -> &'static str {
    let raw_effort = opts.reasoning_effort.or_else(|| {
        opts.extra_kwargs
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(Value::as_str)
    });
    if let Some(eff) = raw_effort {
        return match eff.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => "off",
            "low" => "low",
            "xhigh" => "xhigh",
            _ => "high",
        };
    }
    let enable_thinking = opts.enable_thinking.or_else(|| {
        opts.extra_kwargs
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    match enable_thinking {
        Some(false) => "off",
        _ => "high",
    }
}

fn normalize_qwen4_tool(tool: &Value) -> Value {
    if let Some(obj) = tool.as_object() {
        if obj.get("type").and_then(Value::as_str) == Some("function")
            && obj.contains_key("function")
        {
            return tool.clone();
        }
        if let Some(f) = obj.get("function") {
            return json!({ "type": "function", "function": f });
        }
    }
    json!({ "type": "function", "function": tool })
}

fn qwen4_value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn qwen4_argument_pairs(args: &Value) -> Vec<(String, String)> {
    let parsed_owned;
    let effective = match args {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Vec::new();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(v) => {
                    parsed_owned = v;
                    &parsed_owned
                }
                Err(_) => return vec![(String::new(), s.clone())],
            }
        }
        other => other,
    };
    let mut pairs = Vec::new();
    match effective {
        Value::Null => {}
        Value::Object(map) => {
            for (k, v) in map {
                pairs.push((k.clone(), qwen4_value_as_text(v)));
            }
        }
        Value::Array(items) => {
            for item in items {
                if let Value::Object(map) = item {
                    for (k, v) in map {
                        pairs.push((k.clone(), qwen4_value_as_text(v)));
                    }
                }
            }
        }
        other => pairs.push((String::new(), qwen4_value_as_text(other))),
    }
    pairs
}

fn push_qwen4_tool_call(out: &mut String, tc: &TemplateToolCall) {
    out.push_str("<tool_call>\n<function=");
    out.push_str(&tc.function.name);
    out.push_str(">\n");
    for (k, v) in qwen4_argument_pairs(&tc.function.arguments) {
        let _ = write!(out, "<parameter={k}>\n{v}\n</parameter>\n");
    }
    out.push_str("</function>\n</tool_call>");
}

/// Planned index permutation and optional content disambiguation for position-sensitive
/// chat templates (HF Qwen2.5/ChatML, built-in fallbacks, Qwen4, DeepSeek).
pub(crate) struct PositionalToolPlan {
    pub order: Vec<usize>,
    pub content_overrides: HashMap<usize, String>,
}

impl PositionalToolPlan {
    pub(crate) fn is_reordered(&self) -> bool {
        self.order.iter().enumerate().any(|(pos, &idx)| pos != idx)
    }

    pub(crate) fn effective_content<'a>(&'a self, idx: usize, msg: &'a TemplateMessage) -> &'a str {
        self.content_overrides
            .get(&idx)
            .map_or(msg.content.as_str(), String::as_str)
    }
}

fn format_partial_tool_binding(tc: &TemplateToolCall, content: &str) -> String {
    let args = match &tc.function.arguments {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    format!(
        "[tool_call_id={} name={} arguments={}]\n{content}",
        tc.id, tc.function.name, args
    )
}

/// Validates `role == "tool"` `tool_call_id` references against preceding assistant `tool_calls`
/// before template rendering so unknown, missing, duplicate, or already-completed IDs fail closed
/// with HTTP 400 instead of silently degrading into positional misbinding.
///
/// Preserves legal in-order/reversed full backfills, legal partial backfills (unique subset of
/// preceding calls), multi-turn tool histories, independent child branches forked from the same
/// parent response, cross-turn delayed results for still-pending calls, and (when
/// `require_known_calls` is `false`) stateless trimmed histories without prior assistant calls.
pub(crate) fn validate_tool_result_references(messages: &[TemplateMessage]) -> Result<(), String> {
    validate_tool_result_references_with_mode(messages, false)
}

pub(crate) fn validate_tool_result_references_with_mode(
    messages: &[TemplateMessage],
    require_known_calls: bool,
) -> Result<(), String> {
    let mut active_calls: Option<(usize, &[TemplateToolCall])> = None;
    let mut all_seen_call_ids: HashSet<&str> = HashSet::new();
    let mut pending_call_ids: HashSet<&str> = HashSet::new();
    let mut completed_call_ids: HashSet<&str> = HashSet::new();
    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        if m.role == "assistant" {
            active_calls = None;
            if let Some(ref tcs) = m.tool_calls
                && !tcs.is_empty()
            {
                for tc in tcs {
                    let id = tc.id.trim();
                    if !id.is_empty() {
                        all_seen_call_ids.insert(id);
                        completed_call_ids.remove(id);
                        pending_call_ids.insert(id);
                    }
                }
                active_calls = Some((i, tcs.as_slice()));
            }
            i += 1;
            continue;
        }
        if m.role != "tool" {
            active_calls = None;
            i += 1;
            continue;
        }
        let start = i;
        while i < messages.len() && messages[i].role == "tool" {
            i += 1;
        }
        let run = &messages[start..i];
        if let Some((asst_idx, calls)) = active_calls {
            let mut expected: HashSet<&str> = HashSet::with_capacity(calls.len());
            for tc in calls {
                let id = tc.id.trim();
                if id.is_empty() {
                    return Err(format!(
                        "assistant message[{asst_idx}] contains a tool_call with an empty id"
                    ));
                }
                if !expected.insert(id) {
                    return Err(format!(
                        "assistant message[{asst_idx}] contains duplicate tool_call id '{id}'"
                    ));
                }
            }
            let mut seen: HashSet<&str> = HashSet::with_capacity(run.len());
            for (off, tm) in run.iter().enumerate() {
                let msg_idx = start + off;
                let cid = tm.tool_call_id.as_deref().map_or("", str::trim);
                if cid.is_empty() {
                    return Err(format!(
                        "tool message[{msg_idx}] is missing required non-empty `tool_call_id` matching preceding assistant tool_calls"
                    ));
                }
                if !seen.insert(cid) {
                    return Err(format!(
                        "duplicate tool result for `tool_call_id` '{cid}' at message[{msg_idx}]"
                    ));
                }
                if !expected.contains(cid) {
                    return Err(format!(
                        "tool message[{msg_idx}] references unknown `tool_call_id` '{cid}' not present in preceding assistant tool_calls"
                    ));
                }
                pending_call_ids.remove(cid);
                completed_call_ids.insert(cid);
            }
        } else {
            let mut seen: HashSet<&str> = HashSet::with_capacity(run.len());
            for (off, tm) in run.iter().enumerate() {
                let msg_idx = start + off;
                let cid = tm.tool_call_id.as_deref().map_or("", str::trim);
                if cid.is_empty() {
                    return Err(format!(
                        "tool message[{msg_idx}] is missing required non-empty `tool_call_id`"
                    ));
                }
                if !seen.insert(cid) {
                    return Err(format!(
                        "duplicate tool result for `tool_call_id` '{cid}' at message[{msg_idx}]"
                    ));
                }
                if completed_call_ids.contains(cid) {
                    return Err(format!(
                        "tool message[{msg_idx}] references already-completed `tool_call_id` '{cid}'"
                    ));
                }
                if require_known_calls || !all_seen_call_ids.is_empty() {
                    if !pending_call_ids.remove(cid) {
                        return Err(format!(
                            "tool message[{msg_idx}] references unknown `tool_call_id` '{cid}' not found in pending conversation tool_calls"
                        ));
                    }
                    completed_call_ids.insert(cid);
                }
            }
        }
        active_calls = None;
    }
    Ok(())
}

/// Computes a message permutation and optional content disambiguation so consecutive `tool`
/// turns stay accurately bound to their originating assistant `tool_calls` on position-sensitive
/// templates:
/// - Full 1:1 backfills reorder to exact `assistant.tool_calls` order with zero content mutation.
/// - Legal partial backfills reorder matched calls and annotate explicit call bindings so a
///   missing earlier call never shifts a later result into the wrong positional slot.
/// - Even if called directly with unmatched/orphan results bypassing HTTP validation, valid
///   matched calls are placed first in call order with explicit bindings and never swapped.
pub(crate) fn plan_positional_tool_alignment(messages: &[TemplateMessage]) -> PositionalToolPlan {
    let mut out: Vec<usize> = Vec::with_capacity(messages.len());
    let mut content_overrides: HashMap<usize, String> = HashMap::new();
    let mut id_calls: HashMap<&str, (usize, &TemplateToolCall)> = HashMap::new();
    let mut all_calls: HashMap<&str, &TemplateToolCall> = HashMap::new();
    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        if m.role == "assistant" {
            id_calls.clear();
            if let Some(ref tcs) = m.tool_calls {
                let mut valid_calls = !tcs.is_empty();
                for (pos, tc) in tcs.iter().enumerate() {
                    let id = tc.id.trim();
                    if id.is_empty() || id_calls.insert(id, (pos, tc)).is_some() {
                        valid_calls = false;
                        break;
                    }
                }
                if valid_calls {
                    for tc in tcs {
                        all_calls.insert(tc.id.trim(), tc);
                    }
                } else {
                    id_calls.clear();
                }
            }
            out.push(i);
            i += 1;
            continue;
        }
        if m.role != "tool" {
            id_calls.clear();
            out.push(i);
            i += 1;
            continue;
        }
        let start = i;
        while i < messages.len() && messages[i].role == "tool" {
            i += 1;
        }
        if !id_calls.is_empty() {
            let mut matched: Vec<(usize, usize, usize, &TemplateToolCall)> = Vec::new();
            let mut unmatched: Vec<(usize, usize)> = Vec::new();
            let mut seen_ids: HashSet<&str> = HashSet::new();
            for (off, tm) in messages[start..i].iter().enumerate() {
                let idx = start + off;
                if let Some(cid) = tm
                    .tool_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && let Some(&(pos, tc)) = id_calls.get(cid)
                    && seen_ids.insert(cid)
                {
                    matched.push((pos, off, idx, tc));
                } else {
                    unmatched.push((off, idx));
                }
            }
            matched.sort_by_key(|&(pos, off, _, _)| (pos, off));
            let need_binding =
                (!matched.is_empty() && matched.len() < id_calls.len()) || !unmatched.is_empty();
            for (_, _, idx, tc) in matched {
                if need_binding {
                    content_overrides
                        .insert(idx, format_partial_tool_binding(tc, &messages[idx].content));
                }
                out.push(idx);
            }
            for (_, idx) in unmatched {
                out.push(idx);
            }
        } else {
            for (off, tm) in messages[start..i].iter().enumerate() {
                let idx = start + off;
                if let Some(cid) = tm
                    .tool_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && let Some(&tc) = all_calls.get(cid)
                {
                    content_overrides.insert(idx, format_partial_tool_binding(tc, &tm.content));
                }
                out.push(idx);
            }
        }
        id_calls.clear();
    }
    PositionalToolPlan {
        order: out,
        content_overrides,
    }
}

/// Computes a message permutation so consecutive `tool` turns match the immediately
/// preceding assistant turn's `tool_calls` order by `tool_call_id`.
#[cfg(test)]
pub(crate) fn reorder_qwen4_message_indices(messages: &[TemplateMessage]) -> Vec<usize> {
    plan_positional_tool_alignment(messages).order
}

/// Official `Qwen4ChatEncoder` renderer (`encoding_qwen4.py` parity):
/// - Prepends `<|im_start|>system\nReasoning effort is set to {effort}.` (with `# Tools` if tools exist).
/// - Renders `developer` as `system`, `<|im_start|>tool\n{content}\n<|im_end|>\n` for tool results,
///   and tight `<think>...</think>` + XML-ish `<function=...>` tool calls on historical assistant turns.
/// - Appends `<|im_start|>assistant\n<think>` (or `<think></think>` when `effort == "off"`).
pub(crate) fn render_qwen4_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> (String, Vec<usize>) {
    let effort = resolve_qwen4_reasoning_effort(opts);
    let plan = plan_positional_tool_alignment(messages);

    let mut out = String::with_capacity(256 + messages.len() * 64);
    let _ = write!(
        out,
        "<|im_start|>system\nReasoning effort is set to {effort}."
    );
    if let Some(tools) = opts.tools
        && !tools.is_empty()
    {
        out.push_str(
            "\n\n# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
        );
        for t in tools {
            let norm = normalize_qwen4_tool(t);
            if let Ok(s) = serde_json::to_string(&norm) {
                out.push_str(&s);
                out.push('\n');
            }
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
             <tool_call>\n\
             <function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n\
             </tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");

    for &idx in &plan.order {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" | "developer" => {
                let _ = write!(out, "<|im_start|>system\n{}<|im_end|>\n", m.content);
            }
            "tool" => {
                let content = plan.effective_content(idx, m);
                let _ = write!(out, "<|im_start|>tool\n{content}\n<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = m.reasoning_content.as_deref().unwrap_or("").trim();
                let content = m.content.trim();
                let _ = write!(
                    out,
                    "<|im_start|>assistant\n<think>{reasoning}</think>{content}"
                );
                if let Some(ref tcs) = m.tool_calls {
                    for tc in tcs {
                        push_qwen4_tool_call(&mut out, tc);
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            _ => {
                let _ = write!(out, "<|im_start|>user\n{}<|im_end|>\n", m.content);
            }
        }
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    (out, plan.order)
}

#[cfg(test)]
#[path = "tool_alignment_tests.rs"]
mod tests;
