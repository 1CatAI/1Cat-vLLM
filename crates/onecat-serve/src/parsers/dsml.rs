// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 / V3.2 / V4 DSML & Inkling2 streaming tool-call parsers.

use std::sync::Arc;

use serde_json::Value;

use super::reasoning::{max_partial_tag_overlap, partial_tag_overlap};
use super::tool_schema::{ParamTypeHint, ToolParamSchemaIndex, format_flat_dsml_params};
use super::tools::{ToolDelta, make_tool_call_id};

#[derive(Debug, Clone, Copy)]
struct DsmlDialect {
    block_opens: &'static [&'static str],
    block_closes: &'static [&'static str],
    invoke_open_prefix: &'static str,
    invoke_close: &'static str,
    param_open_prefix: &'static str,
    param_close: &'static str,
}

const DSML_V41: DsmlDialect = DsmlDialect {
    block_opens: &["<｜DSML｜ calls>"],
    block_closes: &["</｜DSML｜ calls>"],
    invoke_open_prefix: "<｜DSML｜ invoke ",
    invoke_close: "</｜DSML｜ invoke>",
    param_open_prefix: "<｜DSML｜ parameter ",
    param_close: "</｜DSML｜ parameter>",
};

const DSML_V32_V4: DsmlDialect = DsmlDialect {
    block_opens: &[
        "<｜DSML｜function_calls>",
        "<｜DSML｜tool_calls>",
        "<｜DSML｜toolcalls>",
        "<｜DSML｜tool>",
    ],
    block_closes: &[
        "</｜DSML｜function_calls>",
        "</｜DSML｜tool_calls>",
        "</｜DSML｜toolcalls>",
        "</｜DSML｜tool>",
    ],
    invoke_open_prefix: "<｜DSML｜invoke ",
    invoke_close: "</｜DSML｜invoke>",
    param_open_prefix: "<｜DSML｜parameter ",
    param_close: "</｜DSML｜parameter>",
};

enum DsmlState {
    Outside,
    InBlock,
    InInvoke {
        name: String,
        raw_params: Vec<(String, String, bool)>,
    },
    InParam {
        name: String,
        raw_params: Vec<(String, String, bool)>,
        param_name: String,
        is_string: bool,
        value_buf: String,
    },
}

/// Stateful streaming parser for DeepSeek-V4.1 (`<｜DSML｜ calls>`) and
/// DeepSeek-V3.2/V4 (`<｜DSML｜function_calls>` / `<｜DSML｜tool_calls>`) tool calls.
pub(crate) struct DsmlStreamParser {
    dialect: DsmlDialect,
    state: DsmlState,
    buf: String,
    next_index: usize,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl DsmlStreamParser {
    pub(crate) fn new_v41(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self::with_dialect(DSML_V41, tool_schemas)
    }

    pub(crate) fn new_v32_v4(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self::with_dialect(DSML_V32_V4, tool_schemas)
    }

    fn with_dialect(dialect: DsmlDialect, tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            dialect,
            state: DsmlState::Outside,
            buf: String::new(),
            next_index: 0,
            tool_schemas,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        !matches!(self.state, DsmlState::Outside)
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            let progressed = match &self.state {
                DsmlState::Outside => self.step_outside(&mut out),
                DsmlState::InBlock => self.step_in_block(),
                DsmlState::InInvoke { .. } => self.step_in_invoke(&mut out),
                DsmlState::InParam { .. } => self.step_in_param(),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, DsmlState::Outside);
        match prev {
            DsmlState::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            // Unclosed DSML blocks/invokes/parameters are truncated: never fabricate `}` + Complete.
            _ => Vec::new(),
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, DsmlState::Outside);
        match prev {
            DsmlState::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            _ => Vec::new(),
        }
    }

    fn step_outside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let mut markers: Vec<&str> = Vec::with_capacity(self.dialect.block_opens.len() + 1);
        markers.extend_from_slice(self.dialect.block_opens);
        markers.push(self.dialect.invoke_open_prefix);

        let earliest = markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|pos| (pos, m)))
            .min_by_key(|(pos, _)| *pos);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            if marker == self.dialect.invoke_open_prefix {
                self.buf.drain(..pos);
            } else {
                self.buf.drain(..pos + marker.len());
            }
            self.state = DsmlState::InBlock;
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_block(&mut self) -> bool {
        let mut close_match: Option<(usize, &str)> = None;
        for &c in self.dialect.block_closes {
            if let Some(pos) = self.buf.find(c)
                && close_match.is_none_or(|(best, _)| pos < best)
            {
                close_match = Some((pos, c));
            }
        }
        let inv_pos = self.buf.find(self.dialect.invoke_open_prefix);

        match (close_match, inv_pos) {
            (Some((cpos, ctag)), Some(ipos)) if cpos < ipos => {
                self.buf.drain(..cpos + ctag.len());
                self.state = DsmlState::Outside;
                !self.buf.is_empty()
            }
            (Some((cpos, ctag)), None) => {
                self.buf.drain(..cpos + ctag.len());
                self.state = DsmlState::Outside;
                !self.buf.is_empty()
            }
            (_, Some(ipos)) => {
                let attr_start = ipos + self.dialect.invoke_open_prefix.len();
                let Some(rel_gt) = self.buf[attr_start..].find('>') else {
                    if ipos > 0 {
                        self.buf.drain(..ipos);
                    }
                    return false;
                };
                let gt_pos = attr_start + rel_gt;
                let attrs = &self.buf[attr_start..gt_pos];
                let name = extract_xml_attr(attrs, "name").unwrap_or_default();
                self.buf.drain(..gt_pos + 1);

                self.state = DsmlState::InInvoke {
                    name,
                    raw_params: Vec::new(),
                };
                !self.buf.is_empty()
            }
            (None, None) => {
                let mut markers: Vec<&str> =
                    Vec::with_capacity(self.dialect.block_closes.len() + 1);
                markers.extend_from_slice(self.dialect.block_closes);
                markers.push(self.dialect.invoke_open_prefix);
                let keep = max_partial_tag_overlap(&self.buf, &markers);
                let drop_len = self.buf.len() - keep;
                if drop_len > 0 {
                    self.buf.drain(..drop_len);
                }
                false
            }
        }
    }

    fn step_in_invoke(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        if !matches!(self.state, DsmlState::InInvoke { .. }) {
            return false;
        }

        let param_pos = self.buf.find(self.dialect.param_open_prefix);
        let inv_close_pos = self.buf.find(self.dialect.invoke_close);
        let block_close = self
            .dialect
            .block_closes
            .iter()
            .filter_map(|&c| self.buf.find(c).map(|p| (p, c)))
            .min_by_key(|(p, _)| *p);

        enum Hit {
            Param(usize),
            InvokeClose(usize),
            BlockClose(usize, &'static str),
        }

        let mut best: Option<(usize, Hit)> = None;
        if let Some(p) = param_pos {
            best = Some((p, Hit::Param(p)));
        }
        if let Some(p) = inv_close_pos
            && best.as_ref().is_none_or(|(bp, _)| p < *bp)
        {
            best = Some((p, Hit::InvokeClose(p)));
        }
        if let Some((p, c)) = block_close
            && best.as_ref().is_none_or(|(bp, _)| p < *bp)
        {
            best = Some((p, Hit::BlockClose(p, c)));
        }

        match best.map(|(_, h)| h) {
            Some(Hit::Param(ppos)) => {
                let attr_start = ppos + self.dialect.param_open_prefix.len();
                let Some(rel_gt) = self.buf[attr_start..].find('>') else {
                    if ppos > 0 {
                        self.buf.drain(..ppos);
                    }
                    return false;
                };
                let gt_pos = attr_start + rel_gt;
                let attrs = &self.buf[attr_start..gt_pos];
                let param_name = extract_xml_attr(attrs, "name").unwrap_or_default();
                let is_string = extract_xml_attr(attrs, "string").as_deref() == Some("true");
                self.buf.drain(..gt_pos + 1);
                if let DsmlState::InInvoke { name, raw_params } =
                    std::mem::replace(&mut self.state, DsmlState::InBlock)
                {
                    self.state = DsmlState::InParam {
                        name,
                        raw_params,
                        param_name,
                        is_string,
                        value_buf: String::new(),
                    };
                }
                !self.buf.is_empty()
            }
            Some(Hit::InvokeClose(pos)) => {
                self.buf.drain(..pos + self.dialect.invoke_close.len());
                if let DsmlState::InInvoke { name, raw_params } =
                    std::mem::replace(&mut self.state, DsmlState::InBlock)
                {
                    emit_completed_dsml_call(
                        name,
                        raw_params,
                        self.tool_schemas.as_deref(),
                        &mut self.next_index,
                        out,
                    );
                }
                !self.buf.is_empty()
            }
            Some(Hit::BlockClose(pos, ctag)) => {
                self.buf.drain(..pos + ctag.len());
                if let DsmlState::InInvoke { name, raw_params } =
                    std::mem::replace(&mut self.state, DsmlState::Outside)
                {
                    emit_completed_dsml_call(
                        name,
                        raw_params,
                        self.tool_schemas.as_deref(),
                        &mut self.next_index,
                        out,
                    );
                }
                !self.buf.is_empty()
            }
            None => {
                let mut markers: Vec<&str> =
                    Vec::with_capacity(self.dialect.block_closes.len() + 2);
                markers.push(self.dialect.param_open_prefix);
                markers.push(self.dialect.invoke_close);
                markers.extend_from_slice(self.dialect.block_closes);
                let keep = max_partial_tag_overlap(&self.buf, &markers);
                let drop_len = self.buf.len() - keep;
                if drop_len > 0 {
                    self.buf.drain(..drop_len);
                }
                false
            }
        }
    }

    fn step_in_param(&mut self) -> bool {
        let mut candidates: Vec<(&str, bool)> =
            Vec::with_capacity(self.dialect.block_closes.len() + 3);
        candidates.push((self.dialect.param_close, true));
        candidates.push((self.dialect.param_open_prefix, false));
        candidates.push((self.dialect.invoke_close, false));
        for &bc in self.dialect.block_closes {
            candidates.push((bc, false));
        }

        let earliest = candidates
            .iter()
            .filter_map(|&(tag, consume)| self.buf.find(tag).map(|p| (p, tag, consume)))
            .min_by_key(|(p, _, _)| *p);

        if let Some((pos, tag, consume)) = earliest {
            let tail_piece = self.buf[..pos].to_string();
            if consume {
                self.buf.drain(..pos + tag.len());
            } else {
                self.buf.drain(..pos);
            }

            let prev = std::mem::replace(&mut self.state, DsmlState::InBlock);
            if let DsmlState::InParam {
                name,
                mut raw_params,
                param_name,
                is_string,
                mut value_buf,
            } = prev
            {
                value_buf.push_str(&tail_piece);
                raw_params.push((param_name, value_buf, is_string));
                self.state = DsmlState::InInvoke { name, raw_params };
            }
            return !self.buf.is_empty();
        }

        let mut markers: Vec<&str> = Vec::with_capacity(self.dialect.block_closes.len() + 3);
        markers.push(self.dialect.param_close);
        markers.push(self.dialect.param_open_prefix);
        markers.push(self.dialect.invoke_close);
        markers.extend_from_slice(self.dialect.block_closes);
        let keep = max_partial_tag_overlap(&self.buf, &markers);
        let take_len = self.buf.len() - keep;
        if take_len > 0 {
            let chunk: String = self.buf.drain(..take_len).collect();
            if let DsmlState::InParam { value_buf, .. } = &mut self.state {
                value_buf.push_str(&chunk);
            }
        }
        false
    }
}

fn emit_completed_dsml_call(
    name: String,
    raw_params: Vec<(String, String, bool)>,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    next_index: &mut usize,
    out: &mut Vec<ToolDelta>,
) {
    if name.is_empty() {
        return;
    }
    let args = match tool_schemas {
        Some(idx) => match idx.format_dsml_call_args(&name, &raw_params) {
            Ok(a) => a,
            Err(_) => return,
        },
        None => format_flat_dsml_params(&raw_params, |_, is_str| {
            if is_str {
                ParamTypeHint::String
            } else {
                ParamTypeHint::Json
            }
        }),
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
    }
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

// ============================================================================
// Inkling2 Tool Call Parser:
//   <|message_model|><|content_text|>...<|end_message|>          (streamed live!)
//   <|message_model|>{name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
// ============================================================================

const INKLING_MSG_MODEL: &str = "<|message_model|>";
const INKLING_CONTENT_TEXT: &str = "<|content_text|>";
const INKLING_INVOKE_JSON: &str = "<|content_invoke_tool_json|>";
const INKLING_END_MESSAGE: &str = "<|end_message|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingState {
    Outside,
    Header,
    InText,
    InCall,
}

pub(crate) struct InklingToolStreamParser {
    buf: String,
    state: InklingState,
    next_index: usize,
    allow_tool_calls: bool,
}

impl InklingToolStreamParser {
    pub(crate) fn new(allow_tool_calls: bool) -> Self {
        Self {
            buf: String::new(),
            state: InklingState::Outside,
            next_index: 0,
            allow_tool_calls,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.allow_tool_calls && matches!(self.state, InklingState::InCall)
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            let progressed = match self.state {
                InklingState::Outside => self.step_outside(&mut out),
                InklingState::Header => self.step_header(&mut out),
                InklingState::InText => self.step_in_text(&mut out),
                InklingState::InCall => self.step_in_call(&mut out),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn step_outside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let start_markers = [INKLING_MSG_MODEL, INKLING_CONTENT_TEXT, INKLING_INVOKE_JSON];
        let earliest = start_markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|p| (p, m)))
            .min_by_key(|(p, _)| *p);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            if marker == INKLING_MSG_MODEL {
                self.buf.drain(..pos + INKLING_MSG_MODEL.len());
                self.state = InklingState::Header;
            } else if marker == INKLING_CONTENT_TEXT {
                self.buf.drain(..pos + INKLING_CONTENT_TEXT.len());
                self.state = InklingState::InText;
            } else {
                self.buf.drain(..pos);
                self.state = InklingState::InCall;
            }
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &start_markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_header(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(INKLING_MSG_MODEL) {
            self.buf.drain(..INKLING_MSG_MODEL.len());
            return !self.buf.is_empty();
        }
        if self.buf.starts_with(INKLING_CONTENT_TEXT) {
            self.buf.drain(..INKLING_CONTENT_TEXT.len());
            self.state = InklingState::InText;
            return !self.buf.is_empty();
        }
        if INKLING_CONTENT_TEXT.starts_with(&self.buf) || INKLING_MSG_MODEL.starts_with(&self.buf) {
            return false;
        }
        if self.buf.contains(INKLING_INVOKE_JSON) {
            self.state = InklingState::InCall;
            return true;
        }
        if let Some(end_pos) = self.buf.find(INKLING_END_MESSAGE) {
            let segment = self.buf[..end_pos].to_string();
            self.buf.drain(..end_pos + INKLING_END_MESSAGE.len());
            self.state = InklingState::Outside;
            if !segment.is_empty() {
                out.push(ToolDelta::Text(segment));
            }
            return !self.buf.is_empty();
        }
        false
    }

    fn step_in_text(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let end_markers = [INKLING_END_MESSAGE, INKLING_MSG_MODEL, INKLING_INVOKE_JSON];
        let earliest = end_markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|p| (p, m)))
            .min_by_key(|(p, _)| *p);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            if marker == INKLING_END_MESSAGE {
                self.buf.drain(..pos + INKLING_END_MESSAGE.len());
                self.state = InklingState::Outside;
            } else if marker == INKLING_MSG_MODEL {
                self.buf.drain(..pos + INKLING_MSG_MODEL.len());
                self.state = InklingState::Header;
            } else {
                self.buf.drain(..pos);
                self.state = InklingState::InCall;
            }
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &end_markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_call(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let end_pos = if let Some(inv_idx) = self.buf.find(INKLING_INVOKE_JSON) {
            let after_inv = inv_idx + INKLING_INVOKE_JSON.len();
            let trimmed = self.buf[after_inv..].trim_start();
            let json_start = self.buf.len() - trimmed.len();
            if trimmed.starts_with('{') {
                super::hermes::find_json_close_tag(&self.buf, json_start, INKLING_END_MESSAGE)
            } else {
                self.buf.find(INKLING_END_MESSAGE)
            }
        } else {
            self.buf.find(INKLING_END_MESSAGE)
        };
        let Some(end_pos) = end_pos else {
            return false;
        };
        let segment = self.buf[..end_pos].to_string();
        self.buf.drain(..end_pos + INKLING_END_MESSAGE.len());
        self.state = InklingState::Outside;
        self.emit_call_segment(&segment, true, out);
        !self.buf.is_empty()
    }

    fn emit_call_segment(&mut self, segment: &str, saw_end_marker: bool, out: &mut Vec<ToolDelta>) {
        if !self.allow_tool_calls {
            if !segment.is_empty() {
                out.push(ToolDelta::Text(segment.to_string()));
            }
            return;
        }
        if let Some(inv_idx) = segment.find(INKLING_INVOKE_JSON) {
            let body = segment[inv_idx + INKLING_INVOKE_JSON.len()..].trim();
            let header_name = segment[..inv_idx]
                .trim_start_matches(INKLING_MSG_MODEL)
                .trim();
            if let Ok(val) = serde_json::from_str::<Value>(body) {
                let name = val
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(header_name)
                    .trim()
                    .to_string();
                let args_val = val
                    .get("args")
                    .or_else(|| val.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                let args_opt = match args_val {
                    Value::String(s) => {
                        let t = s.trim();
                        if t.is_empty() {
                            Some("{}".to_string())
                        } else {
                            serde_json::from_str::<Value>(t).ok().map(|_| t.to_string())
                        }
                    }
                    other => serde_json::to_string(&other).ok(),
                };
                if !name.is_empty()
                    && let Some(args_str) = args_opt
                {
                    let idx = self.next_index;
                    self.next_index += 1;
                    out.push(ToolDelta::Start {
                        index: idx,
                        id: make_tool_call_id(),
                        name,
                    });
                    out.push(ToolDelta::ArgsDelta {
                        index: idx,
                        delta: args_str,
                    });
                    out.push(ToolDelta::Complete { index: idx });
                    return;
                }
            }
            if !saw_end_marker || body.starts_with('{') {
                return;
            }
        }
        if !segment.is_empty() {
            out.push(ToolDelta::Text(segment.to_string()));
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, InklingState::Outside);
        if rem.is_empty() {
            return Vec::new();
        }
        if prev == InklingState::InCall {
            let mut out = Vec::new();
            self.emit_call_segment(&rem, false, &mut out);
            return out;
        }
        // Only strip an incomplete multi-char `<|...` control marker on EOF; never strip a literal trailing `<`.
        let overlap = partial_tag_overlap(&rem, INKLING_END_MESSAGE);
        let cut = if overlap >= 2 {
            rem.len() - overlap
        } else {
            rem.len()
        };
        let cleaned = rem[..cut]
            .trim_start_matches(INKLING_MSG_MODEL)
            .trim_start_matches(INKLING_CONTENT_TEXT);
        if cleaned.is_empty() {
            Vec::new()
        } else {
            vec![ToolDelta::Text(cleaned.to_string())]
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, InklingState::Outside);
        if rem.is_empty() || matches!(prev, InklingState::InCall | InklingState::Header) {
            return Vec::new();
        }
        let overlap = partial_tag_overlap(&rem, INKLING_END_MESSAGE);
        let cut = if overlap >= 2 {
            rem.len() - overlap
        } else {
            rem.len()
        };
        let cleaned = rem[..cut]
            .trim_start_matches(INKLING_MSG_MODEL)
            .trim_start_matches(INKLING_CONTENT_TEXT);
        if cleaned.is_empty() {
            Vec::new()
        } else {
            vec![ToolDelta::Text(cleaned.to_string())]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dsml_param_closes_cleanly_on_block_close() {
        let mut p = DsmlStreamParser::new_v41(None);
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"fs::read\"><｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/a.txt</｜DSML｜ calls>done";
        let mut deltas = p.push(input);
        deltas.extend(p.finish());
        let has_call = deltas
            .iter()
            .any(|d| matches!(d, ToolDelta::Start { name, .. } if name == "fs::read"));
        let has_args = deltas.iter().any(|d| {
            matches!(d, ToolDelta::ArgsDelta { delta, .. } if delta == "{\"path\":\"/tmp/a.txt\"}")
        });
        let has_tail = deltas
            .iter()
            .any(|d| matches!(d, ToolDelta::Text(t) if t == "done"));
        assert!(has_call && has_args && has_tail, "deltas={deltas:?}");
    }

    #[test]
    fn dsml_strict_schema_rejects_invalid_arguments() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "calc",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": { "n": { "type": "integer" } },
                    "required": ["n"],
                    "additionalProperties": false
                }
            }
        })];
        let idx = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
        let mut p = DsmlStreamParser::new_v41(idx);
        let bad = "<｜DSML｜ calls><｜DSML｜ invoke name=\"calc\"><｜DSML｜ parameter name=\"n\" string=\"true\">not_an_int</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let deltas = p.push(bad);
        assert!(
            !deltas.iter().any(|d| matches!(d, ToolDelta::Start { .. })),
            "expected strict validation rejection, got {deltas:?}"
        );
    }
}
