// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Qwen3.5 / Qwen4 XML `<function=...><parameter=...>...</parameter></function>`
// parameter-boundary scanner and incremental streaming call assembler (#1926).

use serde_json::Value;

use super::reasoning::partial_tag_overlap;
use super::tool_schema::{
    ParamTypeHint, ToolParamSchemaIndex, format_flat_xml_params, format_xml_param_value,
};
use super::tools::{ToolDelta, make_tool_call_id};

pub(super) const TC_END: &str = "</tool_call>";
pub(super) const XML_FN_START: &str = "<function=";
pub(super) const XML_FN_END: &str = "</function>";
pub(super) const XML_PARAM_START: &str = "<parameter=";
pub(super) const XML_PARAM_END: &str = "</parameter>";

pub(super) enum ActiveXmlParam {
    /// Streaming parameter bytes directly as JSON-escaped string contents (`"key":"...`).
    StringStream {
        val_start: usize,
        emitted_pos: usize,
        skipped_leading_nl: bool,
    },
    /// Waiting for `</parameter>` (or disambiguation from JSON literals for `ParamTypeHint::Any`).
    Buffered {
        param_name: String,
        val_start: usize,
        hint: ParamTypeHint,
    },
}

#[derive(Default)]
pub(super) struct XmlCallState {
    pub(super) started: bool,
    pub(super) tool_name: String,
    pub(super) raw_params: Vec<(String, String)>,
    pub(super) consumed_pos: usize,
    pub(super) completed_any: bool,
    /// Assigned tool index when streaming incremental JSON deltas for this `<function=...>`.
    pub(super) streamed_index: Option<usize>,
    pub(super) streamed_param_count: usize,
    pub(super) active_param: Option<ActiveXmlParam>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum XmlParamEnd {
    Found(usize),
    /// Found a candidate `</parameter>` at `usize` whose trailing context is incomplete.
    NeedMore(usize),
    NotFound,
}

fn is_valid_xml_param_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn is_proper_prefix(s: &str, tag: &str) -> bool {
    s.len() < tag.len() && tag.starts_with(s)
}

/// Appends RFC 8259 JSON-escaped string contents (without outer quotes) into `out`.
fn json_escape_contents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Returns `true` when `s` cannot possibly parse as a non-string JSON literal/object/array,
/// allowing untyped (`ParamTypeHint::Any`) XML parameters to stream immediately as JSON strings.
fn definitely_plain_string(s: &str) -> bool {
    let trimmed = s.trim_start();
    let Some(&first) = trimmed.as_bytes().first() else {
        return false;
    };
    match first {
        b'{' | b'[' | b'"' => false,
        b't' => !("true".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "true")),
        b'f' => !("false".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "false")),
        b'n' => !("null".starts_with(trimmed) || is_keyword_followed_by_ws(trimmed, "null")),
        b'-' | b'0'..=b'9' => !trimmed.bytes().all(|b| {
            b.is_ascii_digit()
                || matches!(
                    b,
                    b'-' | b'+' | b'.' | b'e' | b'E' | b' ' | b'\t' | b'\r' | b'\n'
                )
        }),
        _ => true,
    }
}

fn is_keyword_followed_by_ws(s: &str, kw: &str) -> bool {
    s.strip_prefix(kw)
        .is_some_and(|rest| rest.bytes().all(|b| b.is_ascii_whitespace()))
}

fn emit_param_key_prefix(
    index: usize,
    param_count: &mut usize,
    param_name: &str,
    open_quote: bool,
    out: &mut Vec<ToolDelta>,
) {
    let mut delta = String::with_capacity(param_name.len() + 5);
    if *param_count > 0 {
        delta.push(',');
    }
    *param_count += 1;
    delta.push('"');
    delta.push_str(&json_escape_contents(param_name));
    delta.push_str(if open_quote { "\":\"" } else { "\":" });
    out.push(ToolDelta::ArgsDelta { index, delta });
}

/// Scans `val_slice` (immediately after `<parameter=NAME>`) for the structural closing
/// `</parameter>` delimiter. Literal `</parameter>` occurrences inside a parameter value are
/// skipped unless followed (after optional ASCII whitespace) by a sibling `<parameter=<ident>>`
/// (permitted by `tool_schemas`, when present) or `</function>` at a call boundary
/// (`</tool_call>`, `<function=`, or frame end).
pub(super) fn find_xml_param_end(
    val_slice: &str,
    tool_name: Option<&str>,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    end_tag: &str,
    at_frame_end: bool,
) -> XmlParamEnd {
    let mut scan = 0usize;
    while let Some(rel) = val_slice[scan..].find(XML_PARAM_END) {
        let close_pos = scan + rel;
        let trimmed = val_slice[close_pos + XML_PARAM_END.len()..].trim_start();
        if trimmed.is_empty() {
            return if at_frame_end {
                XmlParamEnd::Found(close_pos)
            } else {
                XmlParamEnd::NeedMore(close_pos)
            };
        }
        if let Some(rest_p) = trimmed.strip_prefix(XML_PARAM_START) {
            if let Some(gt) = rest_p.find('>') {
                let next = rest_p[..gt].trim();
                let ok = match (tool_name, tool_schemas) {
                    (Some(tn), Some(idx)) => idx.allows_param_name(tn, next),
                    _ => true,
                };
                if is_valid_xml_param_name(next) && ok {
                    return XmlParamEnd::Found(close_pos);
                }
            } else if !at_frame_end
                && rest_p.bytes().all(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b' ' | b'\t')
                })
            {
                return XmlParamEnd::NeedMore(close_pos);
            }
        } else if let Some(after_fn) = trimmed.strip_prefix(XML_FN_END) {
            if end_tag == XML_FN_END {
                return XmlParamEnd::Found(close_pos);
            }
            let after_fn = after_fn.trim_start();
            if after_fn.starts_with(TC_END)
                || after_fn.starts_with(XML_FN_START)
                || (at_frame_end && after_fn.is_empty())
            {
                return XmlParamEnd::Found(close_pos);
            }
            if !at_frame_end
                && (after_fn.is_empty()
                    || is_proper_prefix(after_fn, TC_END)
                    || is_proper_prefix(after_fn, XML_FN_START))
            {
                return XmlParamEnd::NeedMore(close_pos);
            }
        } else if !at_frame_end
            && (is_proper_prefix(trimmed, XML_PARAM_START) || is_proper_prefix(trimmed, XML_FN_END))
        {
            return XmlParamEnd::NeedMore(close_pos);
        }
        scan = close_pos + XML_PARAM_END.len();
    }
    XmlParamEnd::NotFound
}

pub(super) fn find_xml_close_tag_with_schema(
    buf: &str,
    end_tag: &str,
    tool_schemas: Option<&ToolParamSchemaIndex>,
) -> Option<usize> {
    let mut i = 0usize;
    let mut in_param = false;
    let mut cur_tool: Option<&str> = None;
    while i < buf.len() {
        let rest = &buf[i..];
        if in_param {
            match find_xml_param_end(rest, cur_tool, tool_schemas, end_tag, false) {
                XmlParamEnd::Found(rel) => {
                    i += rel + XML_PARAM_END.len();
                    in_param = false;
                }
                XmlParamEnd::NeedMore(_) | XmlParamEnd::NotFound => return None,
            }
        } else {
            let end_rel = rest.find(end_tag);
            let param_rel = rest.find(XML_PARAM_START);
            let fn_rel = rest.find(XML_FN_START);
            if let Some(fr) = fn_rel
                && end_rel.is_none_or(|er| fr < er)
                && param_rel.is_none_or(|pr| fr < pr)
            {
                let ns = fr + XML_FN_START.len();
                let gt = rest[ns..].find('>')?;
                cur_tool = Some(rest[ns..ns + gt].trim());
                i += ns + gt + 1;
                continue;
            }
            match (end_rel, param_rel) {
                (Some(er), Some(pr)) if er < pr => return Some(i + er),
                (Some(er), None) => return Some(i + er),
                (_, Some(pr)) => {
                    let name_start = pr + XML_PARAM_START.len();
                    let gt_rel = rest[name_start..].find('>')?;
                    i += name_start + gt_rel + 1;
                    in_param = true;
                }
                (None, None) => return None,
            }
        }
    }
    None
}

pub(super) fn emit_completed_xml_call(
    xml: &mut XmlCallState,
    next_index: &mut usize,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    out: &mut Vec<ToolDelta>,
) {
    let name = std::mem::take(&mut xml.tool_name);
    let raw_params = std::mem::take(&mut xml.raw_params);
    let streamed_idx = xml.streamed_index.take();
    xml.streamed_param_count = 0;
    xml.active_param = None;
    xml.started = false;
    if let Some(index) = streamed_idx {
        out.push(ToolDelta::ArgsDelta {
            index,
            delta: "}".to_string(),
        });
        out.push(ToolDelta::Complete { index });
        xml.completed_any = true;
        return;
    }
    if name.is_empty() {
        return;
    }
    let args = match tool_schemas {
        Some(idx) => match idx.format_xml_call_args(&name, &raw_params) {
            Ok(a) => a,
            Err(_) => return,
        },
        None => format_flat_xml_params(&raw_params, |_| ParamTypeHint::Any),
    };
    if serde_json::from_str::<Value>(&args).is_ok() {
        let index = *next_index;
        *next_index += 1;
        out.push(ToolDelta::Start {
            index,
            id: make_tool_call_id(),
            name,
        });
        out.push(ToolDelta::ArgsDelta { index, delta: args });
        out.push(ToolDelta::Complete { index });
        xml.completed_any = true;
    }
}

pub(super) fn step_xml_slice(
    live: &str,
    end_tag: &str,
    at_frame_end: bool,
    next_index: &mut usize,
    xml: &mut XmlCallState,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    out: &mut Vec<ToolDelta>,
) {
    loop {
        if let Some(index) = xml.streamed_index
            && xml.active_param.is_some()
        {
            if !step_active_streamed_param(
                live,
                index,
                end_tag,
                at_frame_end,
                xml,
                tool_schemas,
                out,
            ) {
                break;
            }
            continue;
        }
        if xml.consumed_pos >= live.len() {
            break;
        }
        let rest = &live[xml.consumed_pos..];
        if !xml.started {
            let Some(fn_rel) = rest.find(XML_FN_START) else {
                break;
            };
            let name_start = fn_rel + XML_FN_START.len();
            let Some(gt_rel) = rest[name_start..].find('>') else {
                break;
            };
            let name = rest[name_start..name_start + gt_rel].trim().to_string();
            xml.consumed_pos += name_start + gt_rel + 1;
            xml.started = true;
            xml.tool_name = name;
            xml.raw_params.clear();
            xml.active_param = None;
            xml.streamed_param_count = 0;
            let can_stream = !xml.tool_name.is_empty()
                && tool_schemas.is_none_or(|idx| idx.can_stream_xml_tool(&xml.tool_name));
            if can_stream {
                let idx = *next_index;
                *next_index += 1;
                xml.streamed_index = Some(idx);
                out.push(ToolDelta::Start {
                    index: idx,
                    id: make_tool_call_id(),
                    name: xml.tool_name.clone(),
                });
                out.push(ToolDelta::ArgsDelta {
                    index: idx,
                    delta: "{".to_string(),
                });
            } else {
                xml.streamed_index = None;
            }
            continue;
        }

        let p_rel = rest.find(XML_PARAM_START);
        let end_rel = rest.find(XML_FN_END);
        match (p_rel, end_rel) {
            (Some(pr), Some(er)) if pr < er => {
                if xml.streamed_index.is_some() {
                    if !open_streamed_xml_param(rest, pr, xml, tool_schemas, out) {
                        break;
                    }
                } else if !consume_xml_param(rest, pr, end_tag, at_frame_end, xml, tool_schemas) {
                    break;
                }
            }
            (Some(pr), None) => {
                if xml.streamed_index.is_some() {
                    if !open_streamed_xml_param(rest, pr, xml, tool_schemas, out) {
                        break;
                    }
                } else if !consume_xml_param(rest, pr, end_tag, at_frame_end, xml, tool_schemas) {
                    break;
                }
            }
            (_, Some(er)) => {
                xml.consumed_pos += er + XML_FN_END.len();
                emit_completed_xml_call(xml, next_index, tool_schemas, out);
            }
            (None, None) => break,
        }
    }
}

fn open_streamed_xml_param(
    rest: &str,
    param_rel: usize,
    xml: &mut XmlCallState,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    out: &mut Vec<ToolDelta>,
) -> bool {
    let name_start = param_rel + XML_PARAM_START.len();
    let Some(gt_rel) = rest[name_start..].find('>') else {
        return false;
    };
    let param_name = rest[name_start..name_start + gt_rel].trim().to_string();
    let val_start = xml.consumed_pos + name_start + gt_rel + 1;
    let hint = tool_schemas.map_or(ParamTypeHint::Any, |idx| {
        idx.param_hint(&xml.tool_name, &param_name)
    });
    let index = xml.streamed_index.unwrap_or(0);
    if hint == ParamTypeHint::String {
        emit_param_key_prefix(index, &mut xml.streamed_param_count, &param_name, true, out);
        xml.active_param = Some(ActiveXmlParam::StringStream {
            val_start,
            emitted_pos: val_start,
            skipped_leading_nl: false,
        });
    } else {
        xml.active_param = Some(ActiveXmlParam::Buffered {
            param_name,
            val_start,
            hint,
        });
    }
    true
}

fn step_active_streamed_param(
    live: &str,
    index: usize,
    end_tag: &str,
    at_frame_end: bool,
    xml: &mut XmlCallState,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    out: &mut Vec<ToolDelta>,
) -> bool {
    let Some(mut active) = xml.active_param.take() else {
        return false;
    };
    // Upgrade `ParamTypeHint::Any` to live `StringStream` as soon as content before any
    // `</parameter>` delimiter is definitely a plain string (not a JSON literal/object/array).
    if let ActiveXmlParam::Buffered {
        ref param_name,
        val_start,
        hint: ParamTypeHint::Any,
    } = active
    {
        let raw_tail = live.get(val_start..).unwrap_or("");
        if !raw_tail.contains(XML_PARAM_END) {
            let ov = partial_tag_overlap(raw_tail, XML_PARAM_END);
            let safe_prefix = &raw_tail[..raw_tail.len().saturating_sub(ov)];
            let after_nl = safe_prefix.strip_prefix('\n').unwrap_or(safe_prefix);
            if definitely_plain_string(after_nl) {
                let skipped_leading_nl = !raw_tail.is_empty();
                let adj_start = if raw_tail.starts_with('\n') {
                    val_start + 1
                } else {
                    val_start
                };
                emit_param_key_prefix(index, &mut xml.streamed_param_count, param_name, true, out);
                active = ActiveXmlParam::StringStream {
                    val_start: adj_start,
                    emitted_pos: adj_start,
                    skipped_leading_nl,
                };
            }
        }
    }

    match active {
        ActiveXmlParam::StringStream {
            mut val_start,
            mut emitted_pos,
            mut skipped_leading_nl,
        } => {
            if !skipped_leading_nl {
                if live.len() <= val_start {
                    if !at_frame_end {
                        xml.active_param = Some(ActiveXmlParam::StringStream {
                            val_start,
                            emitted_pos,
                            skipped_leading_nl,
                        });
                        return false;
                    }
                    skipped_leading_nl = true;
                } else {
                    if live.as_bytes()[val_start] == b'\n' {
                        val_start += 1;
                        emitted_pos = val_start;
                    }
                    skipped_leading_nl = true;
                }
            }
            let val_slice = live.get(val_start..).unwrap_or("");
            match find_xml_param_end(
                val_slice,
                Some(xml.tool_name.as_str()),
                tool_schemas,
                end_tag,
                at_frame_end,
            ) {
                XmlParamEnd::Found(close_rel) => {
                    let raw_end = val_start + close_rel;
                    let content_end =
                        if raw_end > val_start && live.as_bytes()[raw_end - 1] == b'\n' {
                            raw_end - 1
                        } else {
                            raw_end
                        };
                    let mut tail = if content_end > emitted_pos {
                        json_escape_contents(&live[emitted_pos..content_end])
                    } else {
                        String::new()
                    };
                    tail.push('"');
                    out.push(ToolDelta::ArgsDelta { index, delta: tail });
                    xml.consumed_pos = raw_end + XML_PARAM_END.len();
                    true
                }
                XmlParamEnd::NeedMore(ambig_rel) => {
                    let mut safe_end = val_start + ambig_rel;
                    if safe_end > val_start && live.as_bytes()[safe_end - 1] == b'\n' {
                        safe_end -= 1;
                    }
                    if safe_end > emitted_pos {
                        out.push(ToolDelta::ArgsDelta {
                            index,
                            delta: json_escape_contents(&live[emitted_pos..safe_end]),
                        });
                        emitted_pos = safe_end;
                    }
                    xml.active_param = Some(ActiveXmlParam::StringStream {
                        val_start,
                        emitted_pos,
                        skipped_leading_nl,
                    });
                    false
                }
                XmlParamEnd::NotFound => {
                    let overlap = partial_tag_overlap(val_slice, XML_PARAM_END);
                    let mut safe_end = live.len().saturating_sub(overlap);
                    if safe_end > val_start && live.as_bytes()[safe_end - 1] == b'\n' {
                        safe_end -= 1;
                    }
                    if safe_end > emitted_pos {
                        out.push(ToolDelta::ArgsDelta {
                            index,
                            delta: json_escape_contents(&live[emitted_pos..safe_end]),
                        });
                        emitted_pos = safe_end;
                    }
                    xml.active_param = Some(ActiveXmlParam::StringStream {
                        val_start,
                        emitted_pos,
                        skipped_leading_nl,
                    });
                    false
                }
            }
        }
        ActiveXmlParam::Buffered {
            param_name,
            val_start,
            hint,
        } => {
            let val_slice = live.get(val_start..).unwrap_or("");
            if let XmlParamEnd::Found(close_rel) = find_xml_param_end(
                val_slice,
                Some(xml.tool_name.as_str()),
                tool_schemas,
                end_tag,
                at_frame_end,
            ) {
                let mut raw_val = &val_slice[..close_rel];
                if let Some(s) = raw_val.strip_prefix('\n') {
                    raw_val = s;
                }
                if let Some(s) = raw_val.strip_suffix('\n') {
                    raw_val = s;
                }
                emit_param_key_prefix(
                    index,
                    &mut xml.streamed_param_count,
                    &param_name,
                    false,
                    out,
                );
                out.push(ToolDelta::ArgsDelta {
                    index,
                    delta: format_xml_param_value(raw_val, hint),
                });
                xml.consumed_pos = val_start + close_rel + XML_PARAM_END.len();
                true
            } else {
                xml.active_param = Some(ActiveXmlParam::Buffered {
                    param_name,
                    val_start,
                    hint,
                });
                false
            }
        }
    }
}

fn consume_xml_param(
    rest: &str,
    param_rel: usize,
    end_tag: &str,
    at_frame_end: bool,
    xml: &mut XmlCallState,
    tool_schemas: Option<&ToolParamSchemaIndex>,
) -> bool {
    let name_start = param_rel + XML_PARAM_START.len();
    let Some(gt_rel) = rest[name_start..].find('>') else {
        return false;
    };
    let val_start = name_start + gt_rel + 1;
    let XmlParamEnd::Found(close_rel) = find_xml_param_end(
        &rest[val_start..],
        Some(xml.tool_name.as_str()),
        tool_schemas,
        end_tag,
        at_frame_end,
    ) else {
        return false;
    };
    let param_name = rest[name_start..name_start + gt_rel].trim();
    let mut raw_val = &rest[val_start..val_start + close_rel];
    if let Some(s) = raw_val.strip_prefix('\n') {
        raw_val = s;
    }
    if let Some(s) = raw_val.strip_suffix('\n') {
        raw_val = s;
    }

    xml.raw_params
        .push((param_name.to_string(), raw_val.to_string()));
    xml.consumed_pos += val_start + close_rel + XML_PARAM_END.len();
    true
}
