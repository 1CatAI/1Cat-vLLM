// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Hermes / Qwen3 / Qwen3.5 / Qwen4 JSON & XML streaming tool-call parser.

use std::sync::Arc;

use serde_json::Value;

use super::hermes_xml::{
    TC_END, XML_FN_END, XML_FN_START, XML_PARAM_START, XmlCallState, emit_completed_xml_call,
    find_xml_close_tag_with_schema, step_xml_slice,
};
use super::reasoning::partial_tag_overlap;
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::{ToolDelta, make_tool_call_id};

const TC_START: &str = "<tool_call>";

enum HermesState {
    Outside,
    Inside(InsideCall),
}

#[derive(Default)]
struct JsonCallState {
    started: bool,
    tool_index: usize,
    args_start: usize,
    streaming_raw: bool,
    streaming_quoted: bool,
    scanned: usize,
    emitted: usize,
    emitted_any: bool,
    depth: i32,
    in_str: bool,
    escape: bool,
    args_done: bool,
}

enum CallDialect {
    Detecting,
    Json(JsonCallState),
    Xml(XmlCallState),
}

struct InsideCall {
    end_tag: &'static str,
    dialect: CallDialect,
}

pub(crate) struct HermesQwenStreamParser {
    state: HermesState,
    buf: String,
    next_index: usize,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl HermesQwenStreamParser {
    pub(crate) fn with_tool_schemas(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            state: HermesState::Outside,
            buf: String::new(),
            next_index: 0,
            tool_schemas,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        matches!(self.state, HermesState::Inside(_))
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let progressed = match &self.state {
                HermesState::Outside => self.step_outside(&mut out),
                HermesState::Inside(_) => self.step_inside(&mut out),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, HermesState::Outside);

        match prev {
            HermesState::Outside => {
                if !rem.is_empty() {
                    out.push(ToolDelta::Text(rem));
                }
            }
            HermesState::Inside(mut call) => {
                self.buf = rem;
                self.finalize_call(&mut call, self.buf.len(), false, &mut out);
                self.buf.clear();
            }
        }
        out
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, HermesState::Outside);
        match prev {
            HermesState::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            HermesState::Outside | HermesState::Inside(_) => Vec::new(),
        }
    }

    fn step_outside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let tc_pos = self.buf.find(TC_START);
        let fn_pos = self.buf.find(XML_FN_START);
        match (tc_pos, fn_pos) {
            (Some(p), None) => {
                if p > 0 {
                    out.push(ToolDelta::Text(self.buf[..p].to_string()));
                }
                self.buf.drain(..p + TC_START.len());
                self.state = HermesState::Inside(InsideCall {
                    end_tag: TC_END,
                    dialect: CallDialect::Detecting,
                });
                return !self.buf.is_empty();
            }
            (Some(p), Some(f)) if p <= f => {
                if p > 0 {
                    out.push(ToolDelta::Text(self.buf[..p].to_string()));
                }
                self.buf.drain(..p + TC_START.len());
                self.state = HermesState::Inside(InsideCall {
                    end_tag: TC_END,
                    dialect: CallDialect::Detecting,
                });
                return !self.buf.is_empty();
            }
            (_, Some(f)) => {
                if f > 0 {
                    out.push(ToolDelta::Text(self.buf[..f].to_string()));
                }
                self.buf.drain(..f);
                self.state = HermesState::Inside(InsideCall {
                    end_tag: XML_FN_END,
                    dialect: CallDialect::Xml(XmlCallState::default()),
                });
                return !self.buf.is_empty();
            }
            (None, None) => {}
        }
        let keep = partial_tag_overlap(&self.buf, TC_START)
            .max(partial_tag_overlap(&self.buf, XML_FN_START));
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_inside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let mut call = match std::mem::replace(&mut self.state, HermesState::Outside) {
            HermesState::Inside(c) => c,
            HermesState::Outside => return false,
        };

        if let Some(end_pos) =
            find_hermes_close_tag_with_schema(&self.buf, call.end_tag, self.tool_schemas.as_deref())
        {
            let fin_len = if call.end_tag == XML_FN_END {
                end_pos + XML_FN_END.len()
            } else {
                end_pos
            };
            self.finalize_call(&mut call, fin_len, true, out);
            self.buf.drain(..end_pos + call.end_tag.len());
            self.state = HermesState::Outside;
            return !self.buf.is_empty();
        }

        let overlap = partial_tag_overlap(&self.buf, call.end_tag);
        let live_end = self.buf.len() - overlap;
        self.process_live_call(&mut call, live_end, false, out);
        self.state = HermesState::Inside(call);
        false
    }

    fn process_live_call(
        &mut self,
        call: &mut InsideCall,
        live_end: usize,
        at_frame_end: bool,
        out: &mut Vec<ToolDelta>,
    ) {
        let live = &self.buf[..live_end];
        if matches!(call.dialect, CallDialect::Detecting) {
            if let Some(d) = detect_dialect(live) {
                call.dialect = d;
            } else {
                return;
            }
        }

        match &mut call.dialect {
            CallDialect::Detecting => {}
            CallDialect::Json(js) => {
                step_json_slice(live, &mut self.next_index, js, out);
            }
            CallDialect::Xml(xml) => {
                step_xml_slice(
                    live,
                    call.end_tag,
                    at_frame_end,
                    &mut self.next_index,
                    xml,
                    self.tool_schemas.as_deref(),
                    out,
                );
            }
        }
    }

    fn finalize_call(
        &mut self,
        call: &mut InsideCall,
        end_pos: usize,
        saw_close_tag: bool,
        out: &mut Vec<ToolDelta>,
    ) {
        self.process_live_call(call, end_pos, saw_close_tag, out);
        let wrapped_tc = call.end_tag == TC_END;
        match &mut call.dialect {
            CallDialect::Json(js) => {
                let raw = &self.buf[..end_pos];
                if js.started {
                    if saw_close_tag && js.args_done && extract_valid_json_call(raw).is_some() {
                        if js.streaming_quoted && !js.emitted_any {
                            out.push(ToolDelta::ArgsDelta {
                                index: js.tool_index,
                                delta: "{}".to_string(),
                            });
                        }
                        out.push(ToolDelta::Complete {
                            index: js.tool_index,
                        });
                    }
                } else if let Some((name, args_str)) = extract_valid_json_call(raw) {
                    let tool_index = self.next_index;
                    self.next_index += 1;
                    out.push(ToolDelta::Start {
                        index: tool_index,
                        id: make_tool_call_id(),
                        name,
                    });
                    out.push(ToolDelta::ArgsDelta {
                        index: tool_index,
                        delta: args_str,
                    });
                    out.push(ToolDelta::Complete { index: tool_index });
                } else if !looks_like_truncated_json_call(raw) {
                    let flushed = format_unparsed_raw(raw, wrapped_tc, saw_close_tag);
                    if !flushed.is_empty() {
                        out.push(ToolDelta::Text(flushed));
                    }
                }
            }
            CallDialect::Xml(xml) => {
                if xml.started {
                    let tail = self.buf.get(xml.consumed_pos..end_pos).unwrap_or("");
                    if saw_close_tag
                        && xml.active_param.is_none()
                        && !tail.contains(XML_PARAM_START)
                    {
                        emit_completed_xml_call(
                            xml,
                            &mut self.next_index,
                            self.tool_schemas.as_deref(),
                            out,
                        );
                    } else {
                        xml.started = false;
                        xml.tool_name.clear();
                        xml.raw_params.clear();
                        xml.streamed_index = None;
                        xml.active_param = None;
                    }
                } else if !xml.completed_any {
                    let raw = &self.buf[..end_pos];
                    if !raw.trim_start().starts_with(XML_FN_START) {
                        let flushed = format_unparsed_raw(raw, wrapped_tc, saw_close_tag);
                        if !flushed.is_empty() {
                            out.push(ToolDelta::Text(flushed));
                        }
                    }
                }
            }
            CallDialect::Detecting => {
                let flushed = format_unparsed_raw(&self.buf[..end_pos], wrapped_tc, saw_close_tag);
                if !flushed.is_empty() {
                    out.push(ToolDelta::Text(flushed));
                }
            }
        }
    }
}

/// Finds the real closing tag (`</tool_call>` or `</function>`) for a Hermes/Qwen tool frame,
/// ignoring occurrences embedded inside JSON string literals or XML `<parameter=...>` values.
pub(crate) fn find_hermes_close_tag(buf: &str, end_tag: &str) -> Option<usize> {
    find_hermes_close_tag_with_schema(buf, end_tag, None)
}

fn find_hermes_close_tag_with_schema(
    buf: &str,
    end_tag: &str,
    tool_schemas: Option<&ToolParamSchemaIndex>,
) -> Option<usize> {
    if end_tag == TC_END {
        let trimmed = buf.trim_start();
        let start = buf.len() - trimmed.len();
        if trimmed.starts_with('{') {
            return find_json_close_tag(buf, start, end_tag);
        }
        if trimmed.starts_with(XML_FN_START) {
            return find_xml_close_tag_with_schema(buf, end_tag, tool_schemas);
        }
        return buf.find(end_tag);
    }
    find_xml_close_tag_with_schema(buf, end_tag, tool_schemas)
}

pub(crate) fn find_json_close_tag(buf: &str, start: usize, end_tag: &str) -> Option<usize> {
    let bytes = buf.as_bytes();
    let end_bytes = end_tag.as_bytes();
    let mut i = start;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;

    while i < bytes.len() {
        if in_str {
            if escape {
                escape = false;
            } else if bytes[i] == b'\\' {
                escape = true;
            } else if bytes[i] == b'"' {
                in_str = false;
            }
            i += 1;
        } else {
            if bytes[i..].starts_with(end_bytes) {
                return Some(i);
            }
            match bytes[i] {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return buf[i + 1..].find(end_tag).map(|rel| i + 1 + rel);
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    None
}

fn extract_valid_json_call(raw: &str) -> Option<(String, String)> {
    let body = raw.trim();
    if !body.starts_with('{') {
        return None;
    }
    let val = serde_json::from_str::<Value>(body).ok()?;
    let obj = val.as_object()?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();

    let args_str = match obj.get("arguments") {
        None => "{}".to_string(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else {
                // Stringified arguments must themselves parse as complete valid JSON.
                serde_json::from_str::<Value>(trimmed).ok()?;
                trimmed.to_string()
            }
        }
        Some(other) => {
            // Preserve the exact raw JSON slice so large integers keep full wire precision.
            if let Some(args_start) = find_json_field_value_start(body, "arguments") {
                let args_slice = &body[args_start..];
                let scan = scan_json_value(args_slice);
                if !scan.is_quoted_string && scan.is_complete && scan.valid_len > 0 {
                    let candidate = &args_slice[..scan.valid_len];
                    if serde_json::from_str::<Value>(candidate).is_ok() {
                        return Some((name, candidate.to_string()));
                    }
                }
            }
            serde_json::to_string(other).ok()?
        }
    };
    Some((name, args_str))
}

fn looks_like_truncated_json_call(raw: &str) -> bool {
    let body = raw.trim();
    body.starts_with('{')
        && (extract_json_string_field(body, "name").is_some()
            || body.contains("\"name\"")
            || serde_json::from_str::<Value>(body).is_err())
}

fn format_unparsed_raw(raw: &str, wrapped_tc: bool, saw_close_tag: bool) -> String {
    match (wrapped_tc, saw_close_tag) {
        (true, true) => {
            if raw.trim().is_empty() {
                String::new()
            } else {
                format!("{TC_START}{raw}{TC_END}")
            }
        }
        (true, false) => format!("{TC_START}{raw}"),
        (false, _) => raw.to_string(),
    }
}

fn detect_dialect(live: &str) -> Option<CallDialect> {
    let trimmed = live.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        return Some(CallDialect::Json(JsonCallState::default()));
    }
    if trimmed.starts_with(XML_FN_START) {
        return Some(CallDialect::Xml(XmlCallState::default()));
    }
    if XML_FN_START.starts_with(trimmed) {
        return None;
    }
    Some(CallDialect::Json(JsonCallState::default()))
}

fn step_json_slice(
    live: &str,
    next_index: &mut usize,
    js: &mut JsonCallState,
    out: &mut Vec<ToolDelta>,
) {
    if !js.started {
        let Some(name) = extract_json_string_field(live, "name")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let Some(args_start) = find_json_field_value_start(live, "arguments") else {
            return;
        };
        let Some(&first) = live.as_bytes().get(args_start) else {
            return;
        };
        match first {
            b'{' | b'[' => {
                let idx = *next_index;
                *next_index += 1;
                js.started = true;
                js.tool_index = idx;
                js.args_start = args_start;
                js.streaming_raw = true;
                out.push(ToolDelta::Start {
                    index: idx,
                    id: make_tool_call_id(),
                    name,
                });
            }
            b'"' => {
                let idx = *next_index;
                *next_index += 1;
                js.started = true;
                js.tool_index = idx;
                js.args_start = args_start + 1;
                js.streaming_quoted = true;
                out.push(ToolDelta::Start {
                    index: idx,
                    id: make_tool_call_id(),
                    name,
                });
            }
            _ => return,
        }
    }

    if js.args_done {
        return;
    }
    if js.streaming_raw {
        let bytes = live.as_bytes();
        let mut i = js.args_start + js.scanned;
        while i < bytes.len() {
            let b = bytes[i];
            if js.in_str {
                if js.escape {
                    js.escape = false;
                } else if b == b'\\' {
                    js.escape = true;
                } else if b == b'"' {
                    js.in_str = false;
                }
            } else {
                match b {
                    b'"' => js.in_str = true,
                    b'{' | b'[' => js.depth += 1,
                    b'}' | b']' => {
                        js.depth -= 1;
                        if js.depth == 0 {
                            js.scanned = (i + 1) - js.args_start;
                            js.args_done = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        if !js.args_done {
            js.scanned = i - js.args_start;
        }
        if js.scanned > js.emitted {
            let delta = &live[js.args_start + js.emitted..js.args_start + js.scanned];
            if !delta.is_empty() {
                js.emitted_any = true;
                out.push(ToolDelta::ArgsDelta {
                    index: js.tool_index,
                    delta: delta.to_string(),
                });
            }
            js.emitted = js.scanned;
        }
    } else if js.streaming_quoted {
        let rest = &live[js.args_start + js.scanned..];
        let (unescaped, consumed, closed) = decode_partial_json_string_body(rest);
        js.scanned += consumed;
        if closed {
            js.args_done = true;
        }
        if !unescaped.is_empty() {
            js.emitted_any = true;
            out.push(ToolDelta::ArgsDelta {
                index: js.tool_index,
                delta: unescaped,
            });
        }
    }
}

/// Incrementally unescapes complete JSON string body bytes (after opening `"`) until an
/// unescaped closing `"` or an incomplete escape sequence at the tail.
fn decode_partial_json_string_body(src: &str) -> (String, usize, bool) {
    let bytes = src.as_bytes();
    let mut out = String::new();
    let mut i = 0usize;
    let mut plain_start = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                out.push_str(&src[plain_start..i]);
                return (out, i + 1, true);
            }
            b'\\' => {
                out.push_str(&src[plain_start..i]);
                if i + 1 >= bytes.len() {
                    return (out, i, false);
                }
                let esc = bytes[i + 1];
                let step = if esc == b'u' {
                    if i + 6 > bytes.len() {
                        return (out, i, false);
                    }
                    let hex_ok = u16::from_str_radix(&src[i + 2..i + 6], 16).ok();
                    if let Some(u) = hex_ok
                        && (0xD800..=0xDBFF).contains(&u)
                    {
                        if i + 12 > bytes.len() {
                            return (out, i, false);
                        }
                        12
                    } else {
                        6
                    }
                } else {
                    2
                };
                let quoted = format!("\"{}\"", &src[i..i + step]);
                if let Ok(decoded) = serde_json::from_str::<String>(&quoted) {
                    out.push_str(&decoded);
                }
                i += step;
                plain_start = i;
            }
            _ => i += 1,
        }
    }
    out.push_str(&src[plain_start..i]);
    (out, i, false)
}

fn find_json_field_value_start(src: &str, key: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;

    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            b'"' => {
                let (decoded, next_i) = parse_json_string_at(src, i)?;
                i = next_i;
                if depth == 1 && decoded == key {
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b':' {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        return if i < bytes.len() { Some(i) } else { None };
                    }
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn extract_json_string_field(src: &str, key: &str) -> Option<String> {
    let val_start = find_json_field_value_start(src, key)?;
    if src.as_bytes().get(val_start) != Some(&b'"') {
        return None;
    }
    let (val, _) = parse_json_string_at(src, val_start)?;
    Some(val)
}

fn parse_json_string_at(src: &str, quote_pos: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(quote_pos) != Some(&b'"') {
        return None;
    }
    let mut i = quote_pos + 1;
    let mut escape = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            let raw = &src[quote_pos..=i];
            let parsed = serde_json::from_str::<String>(raw).ok()?;
            return Some((parsed, i + 1));
        }
        i += 1;
    }
    None
}

struct JsonValueScan {
    valid_len: usize,
    is_complete: bool,
    is_quoted_string: bool,
}

fn scan_json_value(slice: &str) -> JsonValueScan {
    let bytes = slice.as_bytes();
    if bytes.is_empty() {
        return JsonValueScan {
            valid_len: 0,
            is_complete: false,
            is_quoted_string: false,
        };
    }

    match bytes[0] {
        b'{' | b'[' => {
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escape = false;
            for (i, &b) in bytes.iter().enumerate() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return JsonValueScan {
                                    valid_len: i + 1,
                                    is_complete: true,
                                    is_quoted_string: false,
                                };
                            }
                        }
                        _ => {}
                    }
                }
            }
            JsonValueScan {
                valid_len: slice.len(),
                is_complete: false,
                is_quoted_string: false,
            }
        }
        b'"' => match parse_json_string_at(slice, 0) {
            Some((_, end_i)) => JsonValueScan {
                valid_len: end_i,
                is_complete: true,
                is_quoted_string: true,
            },
            None => JsonValueScan {
                valid_len: 0,
                is_complete: false,
                is_quoted_string: true,
            },
        },
        _ => {
            for (i, &b) in bytes.iter().enumerate() {
                if matches!(b, b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    return JsonValueScan {
                        valid_len: i,
                        is_complete: true,
                        is_quoted_string: false,
                    };
                }
            }
            JsonValueScan {
                valid_len: 0,
                is_complete: false,
                is_quoted_string: false,
            }
        }
    }
}
