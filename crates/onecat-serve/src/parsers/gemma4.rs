// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Streaming Gemma 4 tool-call parser (`<|tool_call>call:name{...}<tool_call|>`).

use std::fmt::Write as _;

use super::reasoning::partial_tag_overlap;
use super::tools::{ToolDelta, make_tool_call_id};

const OPEN_TAG: &str = "<|tool_call>";
const CLOSE_TAG: &str = "<tool_call|>";
const ESCAPE_QUOTE: &str = "<|\"|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Outside,
    Inside,
}

/// Streaming parser for Gemma 4 native `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>` blocks.
pub(crate) struct Gemma4ToolStreamParser {
    state: State,
    buf: String,
    next_index: usize,
}

impl Gemma4ToolStreamParser {
    pub(crate) fn new() -> Self {
        Self {
            state: State::Outside,
            buf: String::new(),
            next_index: 0,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.state == State::Inside
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            match self.state {
                State::Outside => {
                    if let Some(pos) = self.buf.find(OPEN_TAG) {
                        if pos > 0 {
                            out.push(ToolDelta::Text(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + OPEN_TAG.len());
                        self.state = State::Inside;
                    } else {
                        let keep = partial_tag_overlap(&self.buf, OPEN_TAG);
                        let emit = self.buf.len() - keep;
                        if emit > 0 {
                            out.push(ToolDelta::Text(self.buf[..emit].to_string()));
                            self.buf.drain(..emit);
                        }
                        break;
                    }
                }
                State::Inside => {
                    if let Some(pos) = find_gemma4_close_tag(&self.buf) {
                        let payload = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + CLOSE_TAG.len());
                        self.state = State::Outside;
                        if let Some((name, args_json)) = parse_gemma4_call(&payload) {
                            let index = self.next_index;
                            self.next_index += 1;
                            out.push(ToolDelta::Start {
                                index,
                                id: make_tool_call_id(),
                                name,
                            });
                            out.push(ToolDelta::ArgsDelta {
                                index,
                                delta: args_json,
                            });
                            out.push(ToolDelta::Complete { index });
                        } else if !payload.is_empty() && !payload.starts_with("call:") {
                            out.push(ToolDelta::Text(format!("{OPEN_TAG}{payload}{CLOSE_TAG}")));
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buf);
        match self.state {
            State::Outside => vec![ToolDelta::Text(rem)],
            State::Inside => {
                self.state = State::Outside;
                let trimmed = rem.trim();
                if let Some((name, args_json)) = parse_gemma4_call(trimmed) {
                    let index = self.next_index;
                    self.next_index += 1;
                    vec![
                        ToolDelta::Start {
                            index,
                            id: make_tool_call_id(),
                            name,
                        },
                        ToolDelta::ArgsDelta {
                            index,
                            delta: args_json,
                        },
                        ToolDelta::Complete { index },
                    ]
                } else if trimmed.starts_with("call:") {
                    Vec::new()
                } else {
                    vec![ToolDelta::Text(format!("{OPEN_TAG}{rem}"))]
                }
            }
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, State::Outside);
        match prev {
            State::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            State::Outside | State::Inside => Vec::new(),
        }
    }
}

pub(crate) fn find_gemma4_close_tag(buf: &str) -> Option<usize> {
    let bytes = buf.as_bytes();
    let close_bytes = CLOSE_TAG.as_bytes();
    let esc_bytes = ESCAPE_QUOTE.as_bytes();
    let mut i = 0usize;
    let mut mode = StrMode::None;
    let mut escape = false;

    while i < bytes.len() {
        match mode {
            StrMode::EscapeQuote => {
                if bytes[i..].starts_with(esc_bytes) {
                    mode = StrMode::None;
                    i += esc_bytes.len();
                } else {
                    i += 1;
                }
            }
            StrMode::DoubleQuote => {
                if escape {
                    escape = false;
                } else if bytes[i] == b'\\' {
                    escape = true;
                } else if bytes[i] == b'"' {
                    mode = StrMode::None;
                }
                i += 1;
            }
            StrMode::None => {
                if bytes[i..].starts_with(close_bytes) {
                    return Some(i);
                }
                if bytes[i..].starts_with(esc_bytes) {
                    mode = StrMode::EscapeQuote;
                    i += esc_bytes.len();
                } else if bytes[i] == b'"' {
                    mode = StrMode::DoubleQuote;
                    escape = false;
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    None
}

/// Parses `call:func_name{key:<|"|>val<|"|>,count:2}` into `(func_name, valid_json_args)`.
pub(crate) fn parse_gemma4_call(raw: &str) -> Option<(String, String)> {
    let body = raw.strip_prefix("call:")?.trim();
    let brace = body.find('{')?;
    let name = body[..brace].trim();
    if name.is_empty() {
        return None;
    }
    let args_src = body[brace..].trim();
    let args_json = gemma4_object_to_json(args_src)?;
    Some((name.to_string(), args_json))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrMode {
    None,
    EscapeQuote,
    DoubleQuote,
}

fn push_json_escaped_char(out: &mut String, ch: char) {
    match ch {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{0008}' => out.push_str("\\b"),
        '\u{000C}' => out.push_str("\\f"),
        c if (c as u32) < 0x20 => {
            let _ = write!(out, "\\u{:04x}", c as u32);
        }
        c => out.push(c),
    }
}

/// Converts Gemma 4's compact unquoted-key + `<|"|>`-delimited-string object literal into strict JSON.
/// Returns `None` when the object is truncated or syntactically invalid (never fabricates `"{}"`).
fn gemma4_object_to_json(src: &str) -> Option<String> {
    if serde_json::from_str::<serde_json::Value>(src).is_ok() {
        return Some(src.to_string());
    }
    let mut out = String::with_capacity(src.len() + 16);
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut mode = StrMode::None;
    while i < bytes.len() {
        match mode {
            StrMode::EscapeQuote => {
                if src[i..].starts_with(ESCAPE_QUOTE) {
                    out.push('"');
                    mode = StrMode::None;
                    i += ESCAPE_QUOTE.len();
                    continue;
                }
                let ch = src[i..].chars().next().unwrap_or('\0');
                push_json_escaped_char(&mut out, ch);
                i += ch.len_utf8();
                continue;
            }
            StrMode::DoubleQuote => {
                let ch = src[i..].chars().next().unwrap_or('\0');
                if ch == '\\' {
                    i += 1;
                    if let Some(esc) = src[i..].chars().next() {
                        out.push('\\');
                        out.push(esc);
                        i += esc.len_utf8();
                    } else {
                        out.push_str("\\\\");
                    }
                    continue;
                }
                if ch == '"' {
                    out.push('"');
                    mode = StrMode::None;
                    i += 1;
                    continue;
                }
                if (ch as u32) < 0x20 {
                    push_json_escaped_char(&mut out, ch);
                } else {
                    out.push(ch);
                }
                i += ch.len_utf8();
                continue;
            }
            StrMode::None => {}
        }
        if src[i..].starts_with(ESCAPE_QUOTE) {
            out.push('"');
            mode = StrMode::EscapeQuote;
            i += ESCAPE_QUOTE.len();
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or('\0');
        if ch == '"' {
            out.push('"');
            mode = StrMode::DoubleQuote;
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() {
                let c = bytes[i] as char;
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    i += 1;
                } else {
                    break;
                }
            }
            let ident = &src[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                out.push('"');
                out.push_str(ident);
                out.push('"');
            } else {
                out.push_str(ident);
            }
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    if mode == StrMode::None && serde_json::from_str::<serde_json::Value>(&out).is_ok() {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemma4_tool_parser_native_unquoted_and_escape_quotes() {
        let mut p = Gemma4ToolStreamParser::new();
        let raw = "Let me check.<|tool_call>call:get_weather{city:<|\"|>San Francisco<|\"|>,days:3,metric:true}<tool_call|>Done.";
        let mut text = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let s = ch.to_string();
            for ev in p.push(&s) {
                match ev {
                    ToolDelta::Text(t) => text.push_str(&t),
                    ToolDelta::Start { name, .. } => calls.push((name, String::new())),
                    ToolDelta::ArgsDelta { index, delta } => calls[index].1.push_str(&delta),
                    ToolDelta::Complete { .. } => {}
                }
            }
        }
        for ev in p.finish() {
            if let ToolDelta::Text(t) = ev {
                text.push_str(&t);
            }
        }
        assert_eq!(text, "Let me check.Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["city"], "San Francisco");
        assert_eq!(v["days"], 3);
        assert_eq!(v["metric"], true);
    }

    #[test]
    fn test_gemma4_standard_quotes_and_control_char_escaping() {
        let (_name, args_mixed) = parse_gemma4_call(
            "call:note{url:\"https://example.com:8080/x\",label:<|\"|>a\x07\x1bb<|\"|>}",
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&args_mixed).unwrap();
        assert_eq!(v["url"], "https://example.com:8080/x");
        assert_eq!(v["label"], "a\u{0007}\u{001b}b");
    }
}
