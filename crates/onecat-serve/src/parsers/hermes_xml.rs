// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Qwen3.5 / Qwen4 XML `<function=...><parameter=...>...</parameter></function>`
// parameter-boundary scanner and streaming call assembler.

use serde_json::Value;

use super::tool_schema::{ParamTypeHint, ToolParamSchemaIndex, format_flat_xml_params};
use super::tools::{ToolDelta, make_tool_call_id};

pub(super) const TC_END: &str = "</tool_call>";
pub(super) const XML_FN_START: &str = "<function=";
pub(super) const XML_FN_END: &str = "</function>";
pub(super) const XML_PARAM_START: &str = "<parameter=";
pub(super) const XML_PARAM_END: &str = "</parameter>";

#[derive(Default)]
pub(super) struct XmlCallState {
    pub(super) started: bool,
    pub(super) tool_name: String,
    pub(super) raw_params: Vec<(String, String)>,
    pub(super) consumed_pos: usize,
    pub(super) completed_any: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum XmlParamEnd {
    Found(usize),
    NeedMore,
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
                XmlParamEnd::NeedMore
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
                return XmlParamEnd::NeedMore;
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
                return XmlParamEnd::NeedMore;
            }
        } else if !at_frame_end
            && (is_proper_prefix(trimmed, XML_PARAM_START) || is_proper_prefix(trimmed, XML_FN_END))
        {
            return XmlParamEnd::NeedMore;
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
                XmlParamEnd::NeedMore | XmlParamEnd::NotFound => return None,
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
    xml.started = false;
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
            continue;
        }

        let p_rel = rest.find(XML_PARAM_START);
        let end_rel = rest.find(XML_FN_END);
        match (p_rel, end_rel) {
            (Some(pr), Some(er)) if pr < er => {
                if !consume_xml_param(rest, pr, end_tag, at_frame_end, xml, tool_schemas) {
                    break;
                }
            }
            (Some(pr), None) => {
                if !consume_xml_param(rest, pr, end_tag, at_frame_end, xml, tool_schemas) {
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
