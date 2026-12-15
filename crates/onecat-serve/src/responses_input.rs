// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — OpenAI Responses API input normalization, `item_reference` resolution & conversation assembly.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::chat_template::{
    TemplateFunctionCall, TemplateMessage, TemplateToolCall, media_to_images,
    try_extract_content_and_media,
};
use crate::media_parse::try_parse_inline_text_file;
use crate::responses::ResponseInput;

use super::{ResponsesStore, resolve_previous_response_id, seed_call_names_from_history};

pub fn normalize_responses_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            if t.get("function").is_some() {
                t.clone()
            } else if let Some(name) = t.get("name").and_then(Value::as_str) {
                let mut fn_map = Map::new();
                fn_map.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(desc) = t.get("description") {
                    fn_map.insert("description".to_string(), desc.clone());
                }
                if let Some(params) = t.get("parameters") {
                    fn_map.insert("parameters".to_string(), params.clone());
                }
                json!({ "type": "function", "function": Value::Object(fn_map) })
            } else {
                t.clone()
            }
        })
        .collect()
}

fn extract_reasoning_item_text(item: &Value) -> String {
    for key in ["content", "summary"] {
        let mut parts: Vec<String> = Vec::new();
        match item.get(key) {
            Some(Value::String(s)) if !s.is_empty() => parts.push(s.clone()),
            Some(Value::Array(arr)) => {
                for elem in arr {
                    if let Some(s) = elem.as_str() {
                        if !s.is_empty() {
                            parts.push(s.to_string());
                        }
                    } else if let Some(t) = elem.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        parts.push(t.to_string());
                    }
                }
            }
            _ => {}
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    item.get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn push_or_merge_assistant<F>(msgs: &mut Vec<TemplateMessage>, update: F)
where
    F: FnOnce(&mut TemplateMessage),
{
    if let Some(last) = msgs.last_mut()
        && last.role == "assistant"
    {
        update(last);
        return;
    }
    let mut msg = TemplateMessage::simple("assistant", "");
    update(&mut msg);
    msgs.push(msg);
}

pub fn responses_input_to_messages(
    instructions: Option<&str>,
    input: ResponseInput,
) -> Vec<TemplateMessage> {
    try_responses_input_to_messages(instructions, input).unwrap_or_default()
}

pub fn try_responses_input_to_messages(
    instructions: Option<&str>,
    input: ResponseInput,
) -> Result<Vec<TemplateMessage>, String> {
    try_responses_input_to_messages_with_store(instructions, input, HashMap::new(), None, None)
}

fn require_non_empty_field<'a>(
    item: &'a Value,
    idx: usize,
    item_type: &str,
    field: &str,
) -> Result<&'a str, String> {
    match item.get(field) {
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(s.as_str()),
        Some(Value::String(_)) => Err(format!(
            "invalid input[{idx}] '{item_type}': '{field}' must be a non-empty string"
        )),
        None | Some(Value::Null) => Err(format!(
            "invalid input[{idx}] '{item_type}': missing required non-empty string field '{field}'"
        )),
        Some(_) => Err(format!(
            "invalid input[{idx}] '{item_type}': '{field}' must be a string"
        )),
    }
}

fn parse_item_type(item: &Value, idx: usize) -> Result<&str, String> {
    if !item.is_object() {
        return Err(format!("invalid input[{idx}]: expected a JSON object"));
    }
    match item.get("type") {
        None | Some(Value::Null) => Ok("message"),
        Some(Value::String(s)) => Ok(s.as_str()),
        Some(_) => Err(format!("invalid input[{idx}]: 'type' must be a string")),
    }
}

fn apply_responses_item(
    item: &Value,
    idx: usize,
    call_names: &mut HashMap<String, String>,
    msgs: &mut Vec<TemplateMessage>,
) -> Result<(), String> {
    let item_type = parse_item_type(item, idx)?;
    match item_type {
        "reasoning" => {
            let r = extract_reasoning_item_text(item);
            if !r.is_empty() {
                push_or_merge_assistant(msgs, |m| match m.reasoning_content {
                    Some(ref mut prev) => {
                        if !prev.is_empty() {
                            prev.push('\n');
                        }
                        prev.push_str(&r);
                    }
                    None => m.reasoning_content = Some(r),
                });
            }
        }
        "function_call_output" => {
            let call_id = match item.get("call_id") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(format!(
                        "invalid input[{idx}] 'function_call_output': 'call_id' must be a string"
                    ));
                }
            };
            let raw_output = match item.get("output") {
                Some(v @ (Value::String(_) | Value::Array(_))) => v,
                None | Some(Value::Null) => {
                    return Err(format!(
                        "invalid input[{idx}] 'function_call_output': missing required field 'output'"
                    ));
                }
                Some(_) => {
                    return Err(format!(
                        "invalid input[{idx}] 'function_call_output': 'output' must be a string or content block array"
                    ));
                }
            };
            let (out_text, media) = try_extract_content_and_media(Some(raw_output))?;
            let resolved_name = call_id
                .as_deref()
                .and_then(|id| call_names.get(id))
                .cloned();
            let mut m = TemplateMessage::simple("tool", out_text);
            m.name = resolved_name;
            m.tool_call_id = call_id;
            m.images = media_to_images(&media);
            m.media = media;
            msgs.push(m);
        }
        "function_call" => {
            let call_id =
                require_non_empty_field(item, idx, "function_call", "call_id")?.to_string();
            let name = require_non_empty_field(item, idx, "function_call", "name")?.to_string();
            call_names.insert(call_id.clone(), name.clone());
            let arguments = match item.get("arguments") {
                Some(Value::String(s)) => {
                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                }
                Some(Value::Object(obj)) => Value::Object(obj.clone()),
                None | Some(Value::Null) => {
                    return Err(format!(
                        "invalid input[{idx}] 'function_call': missing required field 'arguments'"
                    ));
                }
                Some(_) => {
                    return Err(format!(
                        "invalid input[{idx}] 'function_call': 'arguments' must be a JSON string or object"
                    ));
                }
            };
            let tc = TemplateToolCall {
                id: call_id,
                kind: "function".to_string(),
                function: TemplateFunctionCall { name, arguments },
            };
            push_or_merge_assistant(msgs, |m| {
                m.tool_calls.get_or_insert_default().push(tc);
            });
        }
        "input_file" | "file" => {
            let file_text = try_parse_inline_text_file(item, item_type, idx)?;
            msgs.push(TemplateMessage::simple("user", file_text));
        }
        "message" => {
            let raw_role = match item.get("role") {
                None | Some(Value::Null) => "user",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => {
                    return Err(format!(
                        "invalid input[{idx}] 'message': 'role' must be a string"
                    ));
                }
            };
            let role = if raw_role == "developer" {
                "system".to_string()
            } else {
                raw_role.to_string()
            };
            let (text, media) = try_extract_content_and_media(item.get("content"))?;
            if role == "assistant" {
                push_or_merge_assistant(msgs, |m| {
                    if !text.is_empty() {
                        if !m.content.is_empty() {
                            m.content.push('\n');
                        }
                        m.content.push_str(&text);
                    }
                    m.images.extend(media_to_images(&media));
                    m.media.extend(media);
                });
            } else {
                let mut m = TemplateMessage::simple(role, text);
                m.images = media_to_images(&media);
                m.media = media;
                msgs.push(m);
            }
        }
        other => {
            return Err(format!("unsupported input[{idx}] item type '{other}'"));
        }
    }
    Ok(())
}

fn try_responses_input_to_messages_with_store(
    instructions: Option<&str>,
    input: ResponseInput,
    mut call_names: HashMap<String, String>,
    store_scope: Option<(&ResponsesStore, &str)>,
    mut storable_items: Option<&mut Vec<(String, Value)>>,
) -> Result<Vec<TemplateMessage>, String> {
    let mut msgs = Vec::new();
    if let Some(inst) = instructions
        && !inst.is_empty()
    {
        msgs.push(TemplateMessage::simple("system", inst));
    }
    match input {
        ResponseInput::Text(s) => msgs.push(TemplateMessage::simple("user", s)),
        ResponseInput::Items(items) => {
            for (idx, item) in items.into_iter().enumerate() {
                let item_type = parse_item_type(&item, idx)?;
                if item_type == "item_reference" {
                    let ref_id = match item.get("id") {
                        Some(Value::String(s)) if !s.trim().is_empty() => s.trim(),
                        Some(Value::String(_)) | None | Some(Value::Null) => {
                            return Err(format!(
                                "invalid input[{idx}] 'item_reference': missing required non-empty string field 'id'"
                            ));
                        }
                        Some(_) => {
                            return Err(format!(
                                "invalid input[{idx}] 'item_reference': 'id' must be a string"
                            ));
                        }
                    };
                    let Some((store, scope)) = store_scope else {
                        return Err(format!("item_reference '{ref_id}' not found or expired"));
                    };
                    let Some(resolved) = store.get_item(scope, ref_id) else {
                        return Err(format!("item_reference '{ref_id}' not found or expired"));
                    };
                    if resolved.get("type").and_then(Value::as_str) == Some("item_reference") {
                        return Err(format!(
                            "item_reference '{ref_id}' resolves to another item_reference"
                        ));
                    }
                    apply_responses_item(&resolved, idx, &mut call_names, &mut msgs)?;
                    continue;
                }
                apply_responses_item(&item, idx, &mut call_names, &mut msgs)?;
                if let Some(out_items) = storable_items.as_mut() {
                    let item_id = item
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    if let Some(id) = item_id {
                        out_items.push((id, item));
                    }
                }
            }
        }
    }
    Ok(msgs)
}

pub(crate) struct ResolvedResponsesConversation {
    pub previous_response_id: Option<String>,
    pub prompt_messages: Vec<TemplateMessage>,
    pub storable_turns: Vec<TemplateMessage>,
    pub storable_items: Vec<(String, Value)>,
}

/// Resolves optional `previous_response_id` and `item_reference` items against `store` within
/// `scope`, and constructs prompt messages plus storable turn/item history.
pub(crate) fn resolve_responses_conversation(
    store: &ResponsesStore,
    scope: &str,
    previous_response_id: Option<&str>,
    instructions: Option<&str>,
    input: ResponseInput,
    should_store: bool,
) -> Result<ResolvedResponsesConversation, String> {
    let (resolved_prev_id, prior_turns) =
        resolve_previous_response_id(store, scope, previous_response_id)?;
    let seeded_names = seed_call_names_from_history(&prior_turns);
    let mut storable_items = Vec::new();
    let input_turns = try_responses_input_to_messages_with_store(
        None,
        input,
        seeded_names,
        Some((store, scope)),
        should_store.then_some(&mut storable_items),
    )?;
    let mut storable_turns = prior_turns;
    storable_turns.extend(input_turns);
    let mut prompt_messages = Vec::with_capacity(storable_turns.len() + 1);
    if let Some(inst) = instructions
        && !inst.is_empty()
    {
        prompt_messages.push(TemplateMessage::simple("system", inst));
    }
    if should_store {
        prompt_messages.extend(storable_turns.iter().cloned());
    } else {
        prompt_messages.extend(std::mem::take(&mut storable_turns));
    }
    Ok(ResolvedResponsesConversation {
        previous_response_id: resolved_prev_id,
        prompt_messages,
        storable_turns,
        storable_items,
    })
}
