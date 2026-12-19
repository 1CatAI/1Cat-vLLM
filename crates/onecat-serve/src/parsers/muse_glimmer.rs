// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Streaming Muse-Glimmer 1.5 Harmony envelope + ATEM XML tool-call parser.
//
// Strips Harmony channel headers (`<|start|>assistant to=...<|message|>`, `to=...<|message|>`,
// `<|eom|>`, `<|eot|>`) and parses `<atem:function_calls><atem:invoke name="..."><atem:parameter
// name="...">...</atem:parameter></atem:invoke></atem:function_calls>` blocks into `ToolDelta`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::sync::Arc;

use serde_json::{Map, Value};

use super::reasoning::partial_tag_overlap;
use super::tool_schema::{ParamTypeHint, ToolParamSchemaIndex};
use super::tools::{ToolDelta, make_tool_call_id};

const ATEM_OPEN: &str = "<atem:function_calls>";
const ATEM_CLOSE: &str = "</atem:function_calls>";
const START_ASST: &str = "<|start|>assistant";
const MSG_END: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";

/// Returns `true` when `lower` identifies a Muse-Glimmer family/architecture/model name.
#[inline]
pub(crate) fn is_muse_glimmer_ident(lower: &str) -> bool {
    lower.contains("muse_glimmer")
        || lower.contains("muse-glimmer")
        || lower.contains("museglimmer")
}

/// Returns `true` when `text` contains a complete closed ATEM function-call block.
#[inline]
pub(crate) fn has_muse_glimmer_closed_call(text: &str) -> bool {
    text.contains(ATEM_CLOSE) || text.contains("</atem:invoke>")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Text,
    InAtem,
}

/// Streaming parser for Muse-Glimmer 1.5 Harmony envelopes and ATEM XML tool calls.
pub(crate) struct MuseGlimmerAtemStreamParser {
    parse_tools: bool,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
    mode: Mode,
    buf: String,
    at_stream_start: bool,
    next_index: usize,
}

impl MuseGlimmerAtemStreamParser {
    pub(crate) fn new(parse_tools: bool, schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            parse_tools,
            schemas,
            mode: Mode::Text,
            buf: String::new(),
            at_stream_start: true,
            next_index: 0,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.mode == Mode::InAtem
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        self.drain(false, &mut out);
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        self.drain(true, &mut out);
        out
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        self.drain(false, &mut out);
        if self.mode == Mode::Text && !self.buf.is_empty() {
            let clean = strip_complete_envelopes(&self.buf);
            if !clean.is_empty() {
                out.push(ToolDelta::Text(clean));
            }
        }
        self.buf.clear();
        self.mode = Mode::Text;
        out
    }

    fn drain(&mut self, eof: bool, out: &mut Vec<ToolDelta>) {
        loop {
            match self.mode {
                Mode::Text => {
                    if self.at_stream_start && !self.consume_leading_header(eof) {
                        return;
                    }
                    if self.strip_next_envelope_at_front(eof) == FrontStatus::NeedMore {
                        return;
                    }
                    let next_marker = find_earliest_marker(&self.buf, self.parse_tools);
                    if let Some((pos, kind)) = next_marker {
                        if pos > 0 {
                            let seg = self.buf[..pos].to_string();
                            self.buf.drain(..pos);
                            out.push(ToolDelta::Text(seg));
                            self.at_stream_start = false;
                        }
                        match kind {
                            Marker::Atem => {
                                self.buf.drain(..ATEM_OPEN.len());
                                self.mode = Mode::InAtem;
                                self.at_stream_start = false;
                            }
                            Marker::Eom => {
                                self.buf.drain(..EOM.len());
                            }
                            Marker::Eot => {
                                self.buf.drain(..EOT.len());
                            }
                            Marker::StartAsst => {
                                if let Some(msg_pos) = self.buf.find(MSG_END) {
                                    self.buf.drain(..msg_pos + MSG_END.len());
                                } else if eof || self.buf.len() > 256 {
                                    out.push(ToolDelta::Text(self.buf.clone()));
                                    self.buf.clear();
                                    return;
                                } else {
                                    return;
                                }
                            }
                        }
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() {
                            out.push(ToolDelta::Text(std::mem::take(&mut self.buf)));
                        }
                        return;
                    }
                    let keep = tail_overlap(&self.buf, self.parse_tools);
                    let emit = self.buf.len().saturating_sub(keep);
                    if emit > 0 {
                        let seg = self.buf[..emit].to_string();
                        self.buf.drain(..emit);
                        out.push(ToolDelta::Text(seg));
                        self.at_stream_start = false;
                    }
                    return;
                }
                Mode::InAtem => {
                    if let Some(close_pos) = self.buf.find(ATEM_CLOSE) {
                        let body = self.buf[..close_pos].to_string();
                        self.buf.drain(..close_pos + ATEM_CLOSE.len());
                        self.emit_atem_invokes(&body, out);
                        self.mode = Mode::Text;
                        continue;
                    }
                    if eof {
                        self.buf.clear();
                        self.mode = Mode::Text;
                    }
                    return;
                }
            }
        }
    }

    fn consume_leading_header(&mut self, eof: bool) -> bool {
        let trimmed = self.buf.trim_start_matches(' ');
        if trimmed.is_empty() {
            return eof;
        }
        if trimmed.starts_with("to=") {
            if let Some(pos) = self.buf.find(MSG_END) {
                self.buf.drain(..pos + MSG_END.len());
                self.at_stream_start = false;
                return true;
            }
            if !eof && self.buf.len() < 256 && !self.buf.contains('\n') {
                return false;
            }
        } else if !eof && ("to=".starts_with(trimmed) || trimmed.starts_with("<|")) {
            return false;
        }
        self.at_stream_start = false;
        true
    }

    fn strip_next_envelope_at_front(&mut self, eof: bool) -> FrontStatus {
        loop {
            if self.buf.starts_with(EOM) {
                self.buf.drain(..EOM.len());
                continue;
            }
            if self.buf.starts_with(EOT) {
                self.buf.drain(..EOT.len());
                continue;
            }
            if self.buf.starts_with(START_ASST) {
                if let Some(pos) = self.buf.find(MSG_END) {
                    self.buf.drain(..pos + MSG_END.len());
                    continue;
                }
                if !eof && self.buf.len() < 256 {
                    return FrontStatus::NeedMore;
                }
            }
            return FrontStatus::Ready;
        }
    }

    fn emit_atem_invokes(&mut self, body: &str, out: &mut Vec<ToolDelta>) {
        let mut cursor = body;
        while let Some(inv_start) = cursor.find("<atem:invoke") {
            let after_open = &cursor[inv_start + "<atem:invoke".len()..];
            let Some(tag_end) = after_open.find('>') else {
                break;
            };
            let attrs = &after_open[..tag_end];
            let rest = &after_open[tag_end + 1..];
            let Some(inv_end) = rest.find("</atem:invoke>") else {
                break;
            };
            let inner = &rest[..inv_end];
            cursor = &rest[inv_end + "</atem:invoke>".len()..];
            let Some(name) = extract_name_attr(attrs).map(unescape_xml) else {
                continue;
            };
            let args_json = parse_atem_params(&name, inner, self.schemas.as_deref());
            let idx = self.next_index;
            self.next_index += 1;
            out.push(ToolDelta::Start {
                index: idx,
                id: make_tool_call_id(),
                name,
            });
            out.push(ToolDelta::ArgsDelta {
                index: idx,
                delta: args_json,
            });
            out.push(ToolDelta::Complete { index: idx });
        }
    }
}

#[derive(PartialEq, Eq)]
enum FrontStatus {
    Ready,
    NeedMore,
}

#[derive(Clone, Copy)]
enum Marker {
    Atem,
    StartAsst,
    Eom,
    Eot,
}

fn find_earliest_marker(s: &str, parse_tools: bool) -> Option<(usize, Marker)> {
    let mut best: Option<(usize, Marker)> = None;
    let mut consider = |pat: &str, kind: Marker| {
        if let Some(p) = s.find(pat)
            && best.is_none_or(|(bp, _)| p < bp)
        {
            best = Some((p, kind));
        }
    };
    if parse_tools {
        consider(ATEM_OPEN, Marker::Atem);
    }
    consider(START_ASST, Marker::StartAsst);
    consider(EOM, Marker::Eom);
    consider(EOT, Marker::Eot);
    best
}

fn tail_overlap(s: &str, parse_tools: bool) -> usize {
    let mut keep = partial_tag_overlap(s, START_ASST)
        .max(partial_tag_overlap(s, EOM))
        .max(partial_tag_overlap(s, EOT));
    if parse_tools {
        keep = keep.max(partial_tag_overlap(s, ATEM_OPEN));
    }
    keep
}

fn strip_complete_envelopes(s: &str) -> String {
    let mut out = s.replace(EOM, "").replace(EOT, "");
    while let Some(a) = out.find(START_ASST) {
        let Some(rel) = out[a..].find(MSG_END) else {
            break;
        };
        out.replace_range(a..a + rel + MSG_END.len(), "");
    }
    out
}

fn extract_name_attr(attrs: &str) -> Option<&str> {
    let key_pos = attrs.find("name=")?;
    let after = attrs[key_pos + 5..].trim_start();
    let quote = after.as_bytes().first().copied()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let body = &after[1..];
    let end = body.find(quote as char)?;
    Some(&body[..end])
}

fn unescape_xml(raw: &str) -> String {
    raw.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_atem_params(
    tool_name: &str,
    inner: &str,
    schemas: Option<&ToolParamSchemaIndex>,
) -> String {
    let mut map = Map::new();
    let mut cursor = inner;
    while let Some(p_start) = cursor.find("<atem:parameter") {
        let after = &cursor[p_start + "<atem:parameter".len()..];
        let Some(tag_end) = after.find('>') else {
            break;
        };
        let attrs = &after[..tag_end];
        let rest = &after[tag_end + 1..];
        let Some(p_end) = rest.find("</atem:parameter>") else {
            break;
        };
        let val_raw = &rest[..p_end];
        cursor = &rest[p_end + "</atem:parameter>".len()..];
        let Some(pname) = extract_name_attr(attrs).map(unescape_xml) else {
            continue;
        };
        let hint = schemas.map(|s| s.param_hint(tool_name, &pname));
        let val = match hint {
            Some(ParamTypeHint::String) => Value::String(val_raw.to_string()),
            _ => match serde_json::from_str::<Value>(val_raw.trim()) {
                Ok(v) if !matches!(v, Value::String(_)) => v,
                _ => Value::String(val_raw.to_string()),
            },
        };
        map.insert(pname, val);
    }
    Value::Object(map).to_string()
}

#[cfg(test)]
mod tests {
    use crate::parsers::{OutputStreamParser, ParserFamily, collect_parsed_events, parse_complete};

    #[test]
    fn parses_harmony_reasoning_user_and_atem_tool_streaming_parity() {
        let full = " to=self<|message|>Need weather.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">San Francisco</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let sync = parse_complete(ParserFamily::MuseGlimmer, full, false, true, true);
        assert_eq!(sync.reasoning.as_deref(), Some("Need weather."));
        assert_eq!(sync.content, "Checking.");
        assert_eq!(sync.tool_calls.len(), 1);
        assert_eq!(sync.tool_calls[0].name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&sync.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "San Francisco");
        assert_eq!(args["days"], 3);

        let mut sp = OutputStreamParser::new(ParserFamily::MuseGlimmer, false, true, true);
        let mut evs = Vec::new();
        for ch in full.chars() {
            let mut b = [0u8; 4];
            evs.extend(sp.push(ch.encode_utf8(&mut b)));
        }
        evs.extend(sp.finish());
        let streamed = collect_parsed_events(ParserFamily::MuseGlimmer, evs);
        assert_eq!(streamed.reasoning, sync.reasoning);
        assert_eq!(streamed.content, sync.content);
        assert_eq!(streamed.tool_calls.len(), 1);
        assert_eq!(
            streamed.tool_calls[0].arguments,
            sync.tool_calls[0].arguments
        );
    }

    #[test]
    fn strips_user_channel_when_tools_disabled() {
        let raw = " to=user<|message|>Hello world!<|eot|>";
        let parsed = parse_complete(ParserFamily::MuseGlimmer, raw, false, true, false);
        assert!(parsed.reasoning.is_none());
        assert_eq!(parsed.content, "Hello world!");
    }
}
