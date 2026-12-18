// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Streaming Mistral tool-call parser supporting Tekken v15
// (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`) and legacy (`[TOOL_CALLS][{"name":...}]`).

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::tools::{ToolDelta, make_tool_call_id};

const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
const CALL_ID_TAG: &str = "[CALL_ID]";
const ARGS_TAG: &str = "[ARGS]";

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Outside,
    Detecting,
    InName,
    InCallId {
        name: String,
    },
    InArgs {
        name: String,
        call_id: Option<String>,
    },
    InJsonArray,
    InJsonObj,
}

/// Streaming parser for Mistral Tekken `v15` (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`)
/// and legacy JSON-array (`[TOOL_CALLS][{"name":...,"arguments":...}]`) tool calls.
pub(crate) struct MistralToolStreamParser {
    state: State,
    buf: String,
    next_index: usize,
}

impl MistralToolStreamParser {
    pub(crate) fn new() -> Self {
        Self {
            state: State::Outside,
            buf: String::new(),
            next_index: 0,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.state != State::Outside
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let state = std::mem::replace(&mut self.state, State::Outside);
            match state {
                State::Outside => {
                    if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
                        if pos > 0 {
                            out.push(ToolDelta::Text(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                    } else {
                        let keep = partial_tag_overlap(&self.buf, TOOL_CALLS_TAG);
                        let emit = self.buf.len() - keep;
                        if emit > 0 {
                            out.push(ToolDelta::Text(self.buf[..emit].to_string()));
                            self.buf.drain(..emit);
                        }
                        self.state = State::Outside;
                        break;
                    }
                }
                State::Detecting => {
                    self.trim_buf_leading_ws();
                    if self.buf.is_empty() {
                        self.state = State::Detecting;
                        break;
                    }
                    if self.buf.starts_with(TOOL_CALLS_TAG) {
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                    } else if TOOL_CALLS_TAG.starts_with(&self.buf) {
                        self.state = State::Detecting;
                        break;
                    } else if self.buf.starts_with('[') {
                        self.state = State::InJsonArray;
                    } else if self.buf.starts_with('{') {
                        self.state = State::InJsonObj;
                    } else {
                        self.state = State::InName;
                    }
                }
                State::InName => {
                    let earliest = [CALL_ID_TAG, ARGS_TAG, TOOL_CALLS_TAG]
                        .into_iter()
                        .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, tag)))
                        .min_by_key(|&(pos, _)| pos);
                    match earliest {
                        Some((pos, CALL_ID_TAG)) => {
                            let name = self.buf[..pos].trim().to_string();
                            self.buf.drain(..pos + CALL_ID_TAG.len());
                            self.state = State::InCallId { name };
                        }
                        Some((pos, ARGS_TAG)) => {
                            let name = self.buf[..pos].trim().to_string();
                            self.buf.drain(..pos + ARGS_TAG.len());
                            self.state = State::InArgs {
                                name,
                                call_id: None,
                            };
                        }
                        Some((pos, TOOL_CALLS_TAG)) => {
                            self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                            self.state = State::Detecting;
                        }
                        _ => {
                            self.state = State::InName;
                            break;
                        }
                    }
                }
                State::InCallId { name } => {
                    let earliest = [ARGS_TAG, TOOL_CALLS_TAG]
                        .into_iter()
                        .filter_map(|tag| self.buf.find(tag).map(|pos| (pos, tag)))
                        .min_by_key(|&(pos, _)| pos);
                    match earliest {
                        Some((pos, ARGS_TAG)) => {
                            let raw_id = self.buf[..pos].trim().to_string();
                            let call_id = (!raw_id.is_empty()).then_some(raw_id);
                            self.buf.drain(..pos + ARGS_TAG.len());
                            self.state = State::InArgs { name, call_id };
                        }
                        Some((pos, TOOL_CALLS_TAG)) => {
                            self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                            self.state = State::Detecting;
                        }
                        _ => {
                            self.state = State::InCallId { name };
                            break;
                        }
                    }
                }
                State::InArgs { name, call_id } => {
                    self.trim_buf_leading_ws();
                    if self.buf.is_empty() {
                        self.state = State::InArgs { name, call_id };
                        break;
                    }
                    if self.buf.starts_with(TOOL_CALLS_TAG) {
                        self.emit_call(name, call_id, "{}".to_string(), &mut out);
                        self.buf.drain(..TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                    } else if TOOL_CALLS_TAG.starts_with(&self.buf) {
                        self.state = State::InArgs { name, call_id };
                        break;
                    } else if self.buf.starts_with('{') {
                        if let Some(end_idx) = find_balanced_json_end(&self.buf, b'{', b'}') {
                            let raw_args = self.buf[..end_idx].to_string();
                            self.buf.drain(..end_idx);
                            self.state = State::Outside;
                            if serde_json::from_str::<Value>(&raw_args).is_ok() {
                                self.emit_call(name, call_id, raw_args, &mut out);
                            }
                        } else {
                            self.state = State::InArgs { name, call_id };
                            break;
                        }
                    } else if let Some(pos) = self.buf.find(TOOL_CALLS_TAG) {
                        let raw_args = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + TOOL_CALLS_TAG.len());
                        self.state = State::Detecting;
                        if serde_json::from_str::<Value>(&raw_args).is_ok() {
                            self.emit_call(name, call_id, raw_args, &mut out);
                        }
                    } else {
                        self.state = State::InArgs { name, call_id };
                        break;
                    }
                }
                State::InJsonArray => {
                    if let Some(end_idx) = find_balanced_json_end(&self.buf, b'[', b']') {
                        let raw = self.buf[..end_idx].to_string();
                        self.buf.drain(..end_idx);
                        self.state = State::Outside;
                        self.emit_legacy_json_array(&raw, &mut out);
                    } else {
                        self.state = State::InJsonArray;
                        break;
                    }
                }
                State::InJsonObj => {
                    if let Some(end_idx) = find_balanced_json_end(&self.buf, b'{', b'}') {
                        let raw = self.buf[..end_idx].to_string();
                        self.buf.drain(..end_idx);
                        self.state = State::Outside;
                        self.emit_legacy_json_object(&raw, &mut out);
                    } else {
                        self.state = State::InJsonObj;
                        break;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        let mut out = Vec::new();
        match prev {
            State::Outside => {
                if !rem.is_empty() {
                    out.push(ToolDelta::Text(rem));
                }
            }
            State::InArgs { name, call_id } => {
                let trimmed = rem.trim();
                if trimmed.is_empty() {
                    self.emit_call(name, call_id, "{}".to_string(), &mut out);
                } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                    self.emit_call(name, call_id, trimmed.to_string(), &mut out);
                }
            }
            State::InJsonArray => {
                self.emit_legacy_json_array(rem.trim(), &mut out);
            }
            State::InJsonObj => {
                self.emit_legacy_json_object(rem.trim(), &mut out);
            }
            State::Detecting | State::InName | State::InCallId { .. } => {}
        }
        out
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        match prev {
            State::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            _ => Vec::new(),
        }
    }

    fn trim_buf_leading_ws(&mut self) {
        let ws = self.buf.len() - self.buf.trim_start().len();
        if ws > 0 {
            self.buf.drain(..ws);
        }
    }

    fn emit_call(
        &mut self,
        name: String,
        call_id: Option<String>,
        args_json: String,
        out: &mut Vec<ToolDelta>,
    ) {
        if name.is_empty() {
            return;
        }
        let index = self.next_index;
        self.next_index += 1;
        let id = call_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(make_tool_call_id);
        out.push(ToolDelta::Start { index, id, name });
        out.push(ToolDelta::ArgsDelta {
            index,
            delta: args_json,
        });
        out.push(ToolDelta::Complete { index });
    }

    fn emit_legacy_json_array(&mut self, raw: &str, out: &mut Vec<ToolDelta>) {
        let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        for item in &items {
            if let Some((name, call_id, args)) = parse_legacy_call_item(item) {
                self.emit_call(name, call_id, args, out);
            }
        }
    }

    fn emit_legacy_json_object(&mut self, raw: &str, out: &mut Vec<ToolDelta>) {
        let Ok(val) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        if let Some((name, call_id, args)) = parse_legacy_call_item(&val) {
            self.emit_call(name, call_id, args, out);
        }
    }
}

fn parse_legacy_call_item(item: &Value) -> Option<(String, Option<String>, String)> {
    let obj = item.as_object()?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let call_id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let args = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                trimmed.to_string()
            } else {
                serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    };
    Some((name, call_id, args))
}

/// Scans a JSON object (`{`/`}`) or array (`[`/`]`) respecting JSON string escapes, returning
/// the exclusive byte offset immediately after the matching closing delimiter.
pub(crate) fn find_balanced_json_end(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(open) {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// Returns `true` when `active` contains at least one complete Mistral tool call (either
/// Tekken v15 `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` or legacy `[TOOL_CALLS][...]`).
pub(crate) fn has_mistral_closed_call(active: &str) -> bool {
    let Some(pos) = active.find(TOOL_CALLS_TAG) else {
        return false;
    };
    let rest = &active[pos + TOOL_CALLS_TAG.len()..];
    let trimmed = rest.trim_start();
    if trimmed.starts_with('[') && !trimmed.starts_with(TOOL_CALLS_TAG) {
        return find_balanced_json_end(trimmed, b'[', b']').is_some();
    }
    if trimmed.starts_with('{') {
        return find_balanced_json_end(trimmed, b'{', b'}').is_some();
    }
    let Some(args_pos) = rest.find(ARGS_TAG) else {
        return false;
    };
    let args_rest = rest[args_pos + ARGS_TAG.len()..].trim_start();
    if args_rest.starts_with('{') {
        return find_balanced_json_end(args_rest, b'{', b'}').is_some();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsers::{
        OutputStreamParser, ParsedEvent, ParserFamily, parse_complete, parse_complete_with_finish,
    };
    use onecat_engine::FinishReason;
    use serde_json::json;

    #[test]
    fn mistral_v15_single_and_parallel_tool_calls_1char_streaming() {
        let full = concat!(
            "[THINK]Need weather and time.[/THINK]\n",
            "Checking now.",
            "[TOOL_CALLS]get_weather[CALL_ID]call_w01[ARGS]{\"city\":\"Tokyo\",\"code\":\"fn() { return \\\"[TOOL_CALLS]\\\"; }\"}",
            "[TOOL_CALLS]get_time[ARGS]{\"tz\":\"Asia/Tokyo\"}"
        );

        // Non-streaming parse
        let parsed = parse_complete(ParserFamily::Mistral5, full, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("Need weather and time."));
        assert_eq!(parsed.content, "Checking now.");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].id, "call_w01");
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"city": "Tokyo", "code": "fn() { return \"[TOOL_CALLS]\"; }"})
        );
        assert!(parsed.tool_calls[1].id.starts_with("call_"));
        assert_eq!(parsed.tool_calls[1].name, "get_time");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
            json!({"tz": "Asia/Tokyo"})
        );

        // 1-char streaming parity
        let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut evs = Vec::new();
        for ch in full.chars() {
            evs.extend(sp.push(&ch.to_string()));
        }
        evs.extend(sp.finish());
        let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, evs);
        assert_eq!(streamed.reasoning, parsed.reasoning);
        assert_eq!(streamed.content, parsed.content);
        assert_eq!(streamed.tool_calls.len(), 2);
        assert_eq!(streamed.tool_calls[0].id, "call_w01");
        assert_eq!(streamed.tool_calls[0].name, "get_weather");
        assert_eq!(
            streamed.tool_calls[0].arguments,
            parsed.tool_calls[0].arguments
        );
        assert_eq!(streamed.tool_calls[1].name, "get_time");
        assert_eq!(
            streamed.tool_calls[1].arguments,
            parsed.tool_calls[1].arguments
        );
    }

    #[test]
    fn mistral_legacy_json_array_tool_calls_sync_and_streaming() {
        let full = concat!(
            "Sure! ",
            "[TOOL_CALLS][{\"name\":\"lookup\",\"id\":\"abc123456\",\"arguments\":{\"q\":\"V100\"}},",
            "{\"name\":\"ping\",\"arguments\":\"{\\\"host\\\":\\\"localhost\\\"}\"}]"
        );
        let parsed = parse_complete(ParserFamily::Mistral5, full, false, true, true);
        assert!(parsed.reasoning.is_none());
        assert_eq!(parsed.content, "Sure! ");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].id, "abc123456");
        assert_eq!(parsed.tool_calls[0].name, "lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"q": "V100"})
        );
        assert!(parsed.tool_calls[1].id.starts_with("call_"));
        assert_eq!(parsed.tool_calls[1].name, "ping");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
            json!({"host": "localhost"})
        );

        let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut evs = Vec::new();
        for ch in full.chars() {
            evs.extend(sp.push(&ch.to_string()));
        }
        evs.extend(sp.finish());
        let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, evs);
        assert_eq!(streamed.content, "Sure! ");
        assert_eq!(streamed.tool_calls.len(), 2);
        assert_eq!(streamed.tool_calls[0].id, "abc123456");
        assert_eq!(streamed.tool_calls[1].name, "ping");
    }

    #[test]
    fn mistral_length_truncation_keeps_completed_call_and_drops_partial() {
        let trunc = concat!(
            "[THINK]Thinking.[/THINK]",
            "[TOOL_CALLS]first[CALL_ID]id1[ARGS]{\"ok\":true}",
            "[TOOL_CALLS]second[CALL_ID]id2[ARGS]{\"cut\":\"mid"
        );
        let parsed = parse_complete_with_finish(
            ParserFamily::Mistral5,
            trunc,
            false,
            true,
            true,
            FinishReason::Length,
        );
        assert_eq!(parsed.reasoning.as_deref(), Some("Thinking."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].id, "id1");
        assert_eq!(parsed.tool_calls[0].name, "first");

        // Partial single tool call truncated mid-name drops cleanly with zero leaked tool events.
        let mut sp = OutputStreamParser::new(ParserFamily::Mistral5, false, true, true);
        let mut evs = sp.push("[TOOL_CALLS]get_weath");
        evs.extend(sp.finish_with_reason(FinishReason::Length));
        assert!(evs.iter().all(|e| !matches!(
            e,
            ParsedEvent::ToolStart { .. }
                | ParsedEvent::ToolArgsDelta { .. }
                | ParsedEvent::ToolComplete { .. }
        )));
    }

    #[test]
    fn mistral_reasoning_implicit_close_and_disabled_strip_orphan_close() {
        // Implicit thinking closed by [/THINK].
        let imp = parse_complete(
            ParserFamily::Mistral5,
            "Step 1 + Step 2[/THINK]\n\nFinal answer.",
            true,
            true,
            true,
        );
        assert_eq!(imp.reasoning.as_deref(), Some("Step 1 + Step 2"));
        assert_eq!(imp.content, "Final answer.");

        // Implicit thinking closed directly by [TOOL_CALLS].
        let imp_tool = parse_complete(
            ParserFamily::Mistral5,
            "Need lookup[TOOL_CALLS]search[CALL_ID]c1[ARGS]{\"q\":\"rust\"}",
            true,
            true,
            true,
        );
        assert_eq!(imp_tool.reasoning.as_deref(), Some("Need lookup"));
        assert_eq!(imp_tool.tool_calls.len(), 1);
        assert_eq!(imp_tool.tool_calls[0].name, "search");

        // Disabled reasoning strips leading orphan [/THINK] when content follows.
        let dis = parse_complete(ParserFamily::Mistral5, "[/THINK]\n42", false, false, false);
        assert!(dis.reasoning.is_none());
        assert_eq!(dis.content, "42");

        // Closed-call helper distinguishes open vs closed Tekken v15 and legacy calls.
        assert!(!has_mistral_closed_call(
            "[TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1"
        ));
        assert!(has_mistral_closed_call(
            "[TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1}"
        ));
        assert!(!has_mistral_closed_call("[TOOL_CALLS][{\"name\":\"f\""));
        assert!(has_mistral_closed_call(
            "[TOOL_CALLS][{\"name\":\"f\",\"arguments\":{}}]"
        ));
    }
}
