// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified streaming Reasoning + Tool Call parser pipeline.

mod dsml;
mod gemma4;
mod hermes;
#[cfg(test)]
mod hermes_tests;
mod hermes_xml;
mod mistral_tools;
pub(crate) mod muse_glimmer;
pub mod reasoning;
#[cfg(test)]
mod stream_regression_tests;
pub mod tool_schema;
pub mod tools;
#[cfg(test)]
mod xml_param_boundary_tests;

use std::sync::Arc;

use onecat_engine::FinishReason;

use crate::chat_template::mistral_chat::is_mistral_ident;
use crate::chat_templates_deepseek::is_deepseek_v41_ident;

pub(crate) use gemma4::find_gemma4_close_tag;
pub(crate) use hermes::{find_hermes_close_tag, find_json_close_tag};
pub(crate) use mistral_tools::has_mistral_closed_call;
pub(crate) use muse_glimmer::{has_muse_glimmer_closed_call, is_muse_glimmer_ident};
pub use reasoning::{ReasoningDelta, ReasoningStreamParser, ReasoningStyle, partial_tag_overlap};
pub use tool_schema::{ParamTypeHint, ToolParamSchemaIndex};
pub use tools::{ToolCallStreamParser, ToolDelta, ToolParserKind};

/// Model-family parser preset auto-detected from `ModelConfig::family` & `served_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserFamily {
    Qwen,
    Qwen4,
    DeepSeekV41,
    DeepSeekV32,
    Inkling2,
    Gemma4,
    Mistral5,
    MuseGlimmer,
    Generic,
}

impl ParserFamily {
    fn from_identifier(ident: &str) -> Option<Self> {
        let s = ident.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if is_deepseek_v41_ident(&s) {
            Some(Self::DeepSeekV41)
        } else if s.contains("deepseek") {
            Some(Self::DeepSeekV32)
        } else if s.contains("gemma") {
            Some(Self::Gemma4)
        } else if s.contains("inkling") {
            Some(Self::Inkling2)
        } else if is_mistral_ident(&s) {
            Some(Self::Mistral5)
        } else if is_muse_glimmer_ident(&s) {
            Some(Self::MuseGlimmer)
        } else if s.contains("qwen4") {
            Some(Self::Qwen4)
        } else if s.contains("qwen") {
            Some(Self::Qwen)
        } else if s.contains("llama") {
            Some(Self::Generic)
        } else {
            None
        }
    }

    /// Auto-detects the appropriate reasoning + tool parser preset from the
    /// engine's model family/architecture string and served model name.
    /// Known architectures always take strict precedence over `served_name`.
    pub fn detect(model_family: &str, served_name: &str) -> Self {
        Self::from_identifier(model_family)
            .or_else(|| Self::from_identifier(served_name))
            .unwrap_or(Self::Generic)
    }

    /// Explicit parser override by CLI / API name.
    pub fn from_override(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "qwen4" => Some(Self::Qwen4),
            "qwen" | "qwen3" | "qwen35" | "hermes" => Some(Self::Qwen),
            "deepseek_v41" | "deepseek-v4.1" | "v41" => Some(Self::DeepSeekV41),
            "deepseek" | "deepseek_v32" | "deepseek_v4" => Some(Self::DeepSeekV32),
            "inkling" | "inkling2" => Some(Self::Inkling2),
            "gemma" | "gemma4" => Some(Self::Gemma4),
            "mistral" | "mistral5" | "nemochonk" | "tekken" => Some(Self::Mistral5),
            "muse_glimmer" | "muse-glimmer" | "museglimmer" | "atem" => Some(Self::MuseGlimmer),
            "generic" | "default" => Some(Self::Generic),
            _ => None,
        }
    }

    pub fn reasoning_style(self) -> ReasoningStyle {
        match self {
            Self::Qwen | Self::Qwen4 | Self::Generic => ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: true,
            },
            Self::DeepSeekV41 | Self::DeepSeekV32 => ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: false,
            },
            Self::Inkling2 => ReasoningStyle::Inkling,
            Self::Gemma4 => ReasoningStyle::Gemma4,
            Self::Mistral5 => ReasoningStyle::MistralThink,
            Self::MuseGlimmer => ReasoningStyle::MuseGlimmer,
        }
    }

    pub fn tool_parser_kind(self) -> ToolParserKind {
        match self {
            Self::Qwen | Self::Qwen4 | Self::Generic => ToolParserKind::HermesQwen,
            Self::DeepSeekV41 => ToolParserKind::DeepSeekV41,
            Self::DeepSeekV32 => ToolParserKind::DeepSeekV32V4,
            Self::Inkling2 => ToolParserKind::Inkling2,
            Self::Gemma4 => ToolParserKind::Gemma4,
            Self::Mistral5 => ToolParserKind::Mistral,
            Self::MuseGlimmer => ToolParserKind::MuseGlimmer,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Qwen4 => "qwen4",
            Self::DeepSeekV41 => "deepseek_v41",
            Self::DeepSeekV32 => "deepseek_v32",
            Self::Inkling2 => "inkling2",
            Self::Gemma4 => "gemma4",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
            Self::Generic => "generic",
        }
    }
}

/// Unified incremental event emitted by `OutputStreamParser`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    Reasoning(String),
    Content(String),
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgsDelta {
        index: usize,
        delta: String,
    },
    ToolComplete {
        index: usize,
    },
}

/// Fully assembled tool call for non-streaming responses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Fully assembled non-streaming parse output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<CompletedToolCall>,
}

/// Composed streaming pipeline: `ReasoningStreamParser` -> `ToolCallStreamParser`.
/// Buffers in-flight tool-call deltas until the frame closes (`ToolComplete`) with valid JSON
/// arguments so truncated outputs (`FinishReason::Length`, `Cancelled`, or matched stop
/// sequences) never leak broken or half-parsed tool calls.
pub struct OutputStreamParser {
    family: ParserFamily,
    reasoning: ReasoningStreamParser,
    tools: ToolCallStreamParser,
    pending_tool_events: Vec<ParsedEvent>,
    truncated_tool_call: bool,
}

impl OutputStreamParser {
    pub fn new(
        family: ParserFamily,
        implicit_thinking: bool,
        parse_reasoning: bool,
        parse_tools: bool,
    ) -> Self {
        Self::with_tool_schemas(
            family,
            implicit_thinking,
            parse_reasoning,
            parse_tools,
            None,
        )
    }

    pub fn with_tool_schemas(
        family: ParserFamily,
        implicit_thinking: bool,
        parse_reasoning: bool,
        parse_tools: bool,
        tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
    ) -> Self {
        let reasoning = if parse_reasoning {
            ReasoningStreamParser::with_style(family.reasoning_style(), implicit_thinking)
        } else if matches!(family.reasoning_style(), ReasoningStyle::ThinkTag { .. }) {
            ReasoningStreamParser::new_disabled_strip_leading_close()
        } else if family.reasoning_style() == ReasoningStyle::MistralThink {
            ReasoningStreamParser::new_disabled_strip_mistral_close()
        } else {
            ReasoningStreamParser::with_style(ReasoningStyle::Disabled, false)
        };
        let tools = if parse_tools {
            ToolCallStreamParser::with_tool_schemas(family.tool_parser_kind(), tool_schemas)
        } else if family == ParserFamily::Inkling2 {
            ToolCallStreamParser::new_inkling_text_only()
        } else if family == ParserFamily::MuseGlimmer {
            ToolCallStreamParser::new_muse_glimmer_text_only()
        } else {
            ToolCallStreamParser::new(ToolParserKind::None)
        };
        Self {
            family,
            reasoning,
            tools,
            pending_tool_events: Vec::new(),
            truncated_tool_call: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        for r_ev in self.reasoning.push(delta) {
            match r_ev {
                ReasoningDelta::Reasoning(r) => out.push(ParsedEvent::Reasoning(r)),
                ReasoningDelta::Content(c) => {
                    for t_ev in self.tools.push(&c) {
                        self.route_tool_delta(t_ev, &mut out);
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        for r_ev in self.reasoning.finish() {
            match r_ev {
                ReasoningDelta::Reasoning(r) => out.push(ParsedEvent::Reasoning(r)),
                ReasoningDelta::Content(c) => {
                    for t_ev in self.tools.push(&c) {
                        self.route_tool_delta(t_ev, &mut out);
                    }
                }
            }
        }
        let had_in_flight = self.tools.has_in_flight_tool_call();
        let before_tools = out.len();
        for t_ev in self.tools.finish() {
            self.route_tool_delta(t_ev, &mut out);
        }
        if !self.pending_tool_events.is_empty() {
            if self.pending_tool_events.iter().any(|ev| {
                matches!(
                    ev,
                    ParsedEvent::ToolStart { .. } | ParsedEvent::ToolArgsDelta { .. }
                )
            }) {
                self.truncated_tool_call = true;
            }
            self.pending_tool_events.clear();
        }
        if had_in_flight
            && !out[before_tools..].iter().any(|ev| {
                matches!(
                    ev,
                    ParsedEvent::ToolComplete { .. } | ParsedEvent::Content(_)
                )
            })
        {
            self.truncated_tool_call = true;
        }
        out
    }

    /// Flushes buffered reasoning and plain text on truncation (`FinishReason::Length`,
    /// `FinishReason::Cancelled`, or stop-sequence truncation), discarding any trailing unclosed
    /// tool-call frame while keeping already-closed calls.
    pub fn finish_truncated(&mut self) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        for r_ev in self.reasoning.finish() {
            match r_ev {
                ReasoningDelta::Reasoning(r) => out.push(ParsedEvent::Reasoning(r)),
                ReasoningDelta::Content(c) => {
                    for t_ev in self.tools.push(&c) {
                        self.route_tool_delta(t_ev, &mut out);
                    }
                }
            }
        }
        if self.tools.has_in_flight_tool_call() || !self.pending_tool_events.is_empty() {
            self.truncated_tool_call = true;
        }
        for t_ev in self.tools.finish_truncated() {
            self.route_tool_delta(t_ev, &mut out);
        }
        self.pending_tool_events.clear();
        out
    }

    /// Finishes the stream honoring both `finish_reason` and an optional `matched_stop` string.
    /// Any `Length`, `Cancelled`, or stop-sequence-terminated generation discards trailing
    /// unclosed tool frames while preserving cleanly closed earlier calls.
    pub fn finish_with_stop(
        &mut self,
        finish_reason: FinishReason,
        matched_stop: Option<&str>,
    ) -> Vec<ParsedEvent> {
        if finish_reason != FinishReason::Stop || matched_stop.is_some() {
            self.finish_truncated()
        } else {
            self.finish()
        }
    }

    pub fn finish_with_reason(&mut self, finish_reason: FinishReason) -> Vec<ParsedEvent> {
        self.finish_with_stop(finish_reason, None)
    }

    /// Returns `true` if a trailing unclosed or invalid tool-call frame was discarded.
    pub fn had_truncated_tool_call(&self) -> bool {
        self.truncated_tool_call
    }

    pub fn family(&self) -> ParserFamily {
        self.family
    }

    fn route_tool_delta(&mut self, ev: ToolDelta, out: &mut Vec<ParsedEvent>) {
        match ev {
            ToolDelta::Text(t) => {
                if self.pending_tool_events.is_empty() {
                    out.push(ParsedEvent::Content(t));
                } else {
                    self.pending_tool_events.push(ParsedEvent::Content(t));
                }
            }
            ToolDelta::Start { index, id, name } => {
                self.pending_tool_events
                    .push(ParsedEvent::ToolStart { index, id, name });
            }
            ToolDelta::ArgsDelta { index, delta } => {
                if let Some(ParsedEvent::ToolArgsDelta {
                    index: prev_idx,
                    delta: prev_delta,
                }) = self.pending_tool_events.last_mut()
                    && *prev_idx == index
                {
                    prev_delta.push_str(&delta);
                } else {
                    self.pending_tool_events
                        .push(ParsedEvent::ToolArgsDelta { index, delta });
                }
            }
            ToolDelta::Complete { index } => {
                let mut args = String::new();
                for pending in &self.pending_tool_events {
                    if let ParsedEvent::ToolArgsDelta { index: idx, delta } = pending
                        && *idx == index
                    {
                        args.push_str(delta);
                    }
                }
                if args.is_empty() || serde_json::from_str::<serde_json::Value>(&args).is_ok() {
                    out.append(&mut self.pending_tool_events);
                    out.push(ParsedEvent::ToolComplete { index });
                } else {
                    self.truncated_tool_call = true;
                    self.pending_tool_events.clear();
                }
            }
        }
    }
}

/// Convenience non-streaming full-output parser using the exact same state machines.
pub fn parse_complete(
    family: ParserFamily,
    text: &str,
    implicit_thinking: bool,
    parse_reasoning: bool,
    parse_tools: bool,
) -> ParsedOutput {
    parse_complete_with_finish(
        family,
        text,
        implicit_thinking,
        parse_reasoning,
        parse_tools,
        FinishReason::Stop,
    )
}

/// Non-streaming full-output parser honoring `finish_reason` (`FinishReason::Length` discards
/// any trailing unclosed tool-call frame while keeping all cleanly closed earlier calls).
pub fn parse_complete_with_finish(
    family: ParserFamily,
    text: &str,
    implicit_thinking: bool,
    parse_reasoning: bool,
    parse_tools: bool,
    finish_reason: FinishReason,
) -> ParsedOutput {
    parse_complete_with_finish_and_tools(
        family,
        text,
        implicit_thinking,
        parse_reasoning,
        parse_tools,
        finish_reason,
        None,
    )
}

/// Non-streaming full-output parser honoring `finish_reason` and per-tool parameter schemas.
pub fn parse_complete_with_finish_and_tools(
    family: ParserFamily,
    text: &str,
    implicit_thinking: bool,
    parse_reasoning: bool,
    parse_tools: bool,
    finish_reason: FinishReason,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
) -> ParsedOutput {
    parse_complete_with_finish_stop_and_tools(
        family,
        text,
        implicit_thinking,
        parse_reasoning,
        parse_tools,
        finish_reason,
        None,
        tool_schemas,
    )
}

/// Non-streaming full-output parser honoring `finish_reason`, optional `matched_stop`, and
/// per-tool parameter schemas.
#[allow(clippy::too_many_arguments)]
pub fn parse_complete_with_finish_stop_and_tools(
    family: ParserFamily,
    text: &str,
    implicit_thinking: bool,
    parse_reasoning: bool,
    parse_tools: bool,
    finish_reason: FinishReason,
    matched_stop: Option<&str>,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
) -> ParsedOutput {
    let effective_implicit = implicit_thinking
        || (parse_reasoning
            && matches!(family.reasoning_style(), ReasoningStyle::ThinkTag { .. })
            && !text.contains("<think>")
            && text.contains("</think>"))
        || (parse_reasoning
            && family.reasoning_style() == ReasoningStyle::MistralThink
            && !text.contains("[THINK]")
            && text.contains("[/THINK]"));
    let mut parser = OutputStreamParser::with_tool_schemas(
        family,
        effective_implicit,
        parse_reasoning,
        parse_tools,
        tool_schemas,
    );
    let mut events = parser.push(text);
    events.extend(parser.finish_with_stop(finish_reason, matched_stop));
    collect_parsed_events(family, events)
}

/// Folds a completed sequence of [`ParsedEvent`]s into a non-streaming [`ParsedOutput`].
pub fn collect_parsed_events(family: ParserFamily, events: Vec<ParsedEvent>) -> ParsedOutput {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<CompletedToolCall> = Vec::new();

    for ev in events {
        match ev {
            ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
            ParsedEvent::Content(c) => content.push_str(&c),
            ParsedEvent::ToolStart { index, id, name } => {
                while tool_calls.len() <= index {
                    tool_calls.push(CompletedToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                }
                tool_calls[index].id = id;
                tool_calls[index].name = name;
            }
            ParsedEvent::ToolArgsDelta { index, delta } => {
                if let Some(tc) = tool_calls.get_mut(index) {
                    tc.arguments.push_str(&delta);
                }
            }
            ParsedEvent::ToolComplete { .. } => {}
        }
    }

    // Match DeepSeek-V4.1's exact separator stripping before DSML tool_calls blocks.
    if family == ParserFamily::DeepSeekV41 && !tool_calls.is_empty() && content.ends_with("\n\n") {
        content.truncate(content.len() - 2);
    }

    ParsedOutput {
        reasoning: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
        content,
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parser_family_autodetect() {
        assert_eq!(
            ParserFamily::detect("qwen4_moe", "Qwen4-30B"),
            ParserFamily::Qwen4
        );
        assert_eq!(
            ParserFamily::detect("qwen3_moe", "Qwen3-30B"),
            ParserFamily::Qwen
        );
        assert_eq!(
            ParserFamily::detect("deepseek_v41", "DeepSeek-V4.1"),
            ParserFamily::DeepSeekV41
        );
        assert_eq!(
            ParserFamily::detect("inkling2", "inkling-2"),
            ParserFamily::Inkling2
        );
        assert_eq!(
            ParserFamily::from_override("deepseek-v4.1"),
            Some(ParserFamily::DeepSeekV41)
        );
        assert_eq!(
            ParserFamily::from_override("qwen4"),
            Some(ParserFamily::Qwen4)
        );
        // Known model families must take strict precedence over conflicting served aliases.
        assert_eq!(
            ParserFamily::detect("qwen35_dense", "deepseek-flash"),
            ParserFamily::Qwen
        );
        assert_eq!(
            ParserFamily::detect("qwen35_dense", "deepseek-v4.1"),
            ParserFamily::Qwen
        );
        assert_eq!(
            ParserFamily::detect("qwen4_moe", "deepseek-flash"),
            ParserFamily::Qwen4
        );
        assert_eq!(
            ParserFamily::detect("deepseek_v41", "rsi-qwen"),
            ParserFamily::DeepSeekV41
        );
        assert_eq!(
            ParserFamily::detect("deepseek_v32", "deepseek-v4.1"),
            ParserFamily::DeepSeekV32
        );
        assert_eq!(
            ParserFamily::detect("gemma4", "deepseek-flash"),
            ParserFamily::Gemma4
        );
        assert_eq!(
            ParserFamily::detect("inkling2", "deepseek-flash"),
            ParserFamily::Inkling2
        );
        assert_eq!(
            ParserFamily::detect("llama", "deepseek-flash"),
            ParserFamily::Generic
        );
        // Unknown / empty family falls back to served_name without false matching bare `v4.1`.
        assert_eq!(
            ParserFamily::detect("", "deepseek-v4.1"),
            ParserFamily::DeepSeekV41
        );
        assert_eq!(
            ParserFamily::detect("unknown", "deepseek-flash"),
            ParserFamily::DeepSeekV32
        );
        assert_eq!(
            ParserFamily::detect("", "claude-v4.1"),
            ParserFamily::Generic
        );
    }

    #[test]
    fn test_combined_reasoning_and_tool_pipeline() {
        let output = "<think>User wants Tokyo weather.</think>\n\nCalling tool.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>";
        let parsed = parse_complete(ParserFamily::Qwen, output, false, true, true);
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("User wants Tokyo weather.")
        );
        assert_eq!(parsed.content, "Calling tool.\n");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"city\":\"Tokyo\"}");
    }

    #[test]
    fn test_deepseek_v41_combined_parse_strips_separator() {
        let output = "<think>Think first.</think>\n\nChecking now.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">v100</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let parsed = parse_complete(ParserFamily::DeepSeekV41, output, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("Think first."));
        assert_eq!(parsed.content, "Checking now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "lookup");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"q\":\"v100\"}");
    }

    #[test]
    fn test_qwen4_implicit_think_without_opening_tag() {
        let output = "The user wants 2+2. Easy arithmetic.\n</think>\n\nThe answer is 4.";
        // Both explicit `implicit_thinking=true` (when prompt ends with `<think>\n`)
        // and fallback `implicit_thinking=false` cleanly split reasoning & content!
        let p1 = parse_complete(ParserFamily::Qwen, output, true, true, false);
        assert_eq!(
            p1.reasoning.as_deref(),
            Some("The user wants 2+2. Easy arithmetic.\n")
        );
        assert_eq!(p1.content, "The answer is 4.");

        let p2 = parse_complete(ParserFamily::Qwen, output, false, true, false);
        assert_eq!(
            p2.reasoning.as_deref(),
            Some("The user wants 2+2. Easy arithmetic.\n")
        );
        assert_eq!(p2.content, "The answer is 4.");

        // When reasoning parsing is explicitly disabled (`enable_thinking=false`), leave raw text untouched.
        let p3 = parse_complete(ParserFamily::Qwen, output, false, false, false);
        assert!(p3.reasoning.is_none());
        assert_eq!(p3.content, output);
    }

    #[test]
    fn test_gemma4_combined_reasoning_and_tool_parse() {
        assert_eq!(
            ParserFamily::detect("gemma4", "gemma-4-E2B-it"),
            ParserFamily::Gemma4
        );
        let raw = "<|channel>thought\n15 * 14 = 210.\n<channel|>The answer is 210.<|tool_call>call:lookup{city:<|\"|>Paris<|\"|>}<tool_call|>";
        let parsed = parse_complete(ParserFamily::Gemma4, raw, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("15 * 14 = 210.\n"));
        assert_eq!(parsed.content, "The answer is 210.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "lookup");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn test_length_truncation_drops_unclosed_tool_calls_across_families() {
        // 1. Qwen4 XML truncated mid-parameter: must NOT emit broken/empty tool_calls.
        let q4_trunc = concat!(
            "<think>Need order info.</think>\nChecking.\n",
            "<tool_call><function=get_order_details><parameter=order_id>\n#W123",
        );
        let p_q4 = parse_complete_with_finish(
            ParserFamily::Qwen4,
            q4_trunc,
            false,
            true,
            true,
            FinishReason::Length,
        );
        assert_eq!(p_q4.reasoning.as_deref(), Some("Need order info."));
        assert_eq!(p_q4.content, "Checking.\n");
        assert!(p_q4.tool_calls.is_empty());

        // 2. Qwen4 XML with 1 closed param + 1 truncated param before `</function>`: dropped.
        let q4_mid = concat!(
            "<tool_call>\n<function=get_order_details>\n",
            "<parameter=order_id>\n#W123\n</parameter>\n",
            "<parameter=include_items>\ntru",
        );
        let p_mid = parse_complete_with_finish(
            ParserFamily::Qwen4,
            q4_mid,
            false,
            true,
            true,
            FinishReason::Length,
        );
        assert!(p_mid.tool_calls.is_empty());

        // 3. Cleanly closed 1st call kept, trailing unclosed 2nd call dropped on Length.
        let one_ok_one_trunc = concat!(
            "<tool_call>\n<function=get_user>\n<parameter=id>\nu1\n</parameter>\n",
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=get_order_details>\n<parameter=order_id>\n#W123",
        );
        let p_keep = parse_complete_with_finish(
            ParserFamily::Qwen4,
            one_ok_one_trunc,
            false,
            true,
            true,
            FinishReason::Length,
        );
        assert_eq!(p_keep.tool_calls.len(), 1);
        assert_eq!(p_keep.tool_calls[0].name, "get_user");
        assert_eq!(p_keep.tool_calls[0].arguments, "{\"id\":\"u1\"}");

        // 4. Streaming 1-char splits never emit ToolStart/ArgsDelta for unclosed call on Length.
        let mut sp = OutputStreamParser::new(ParserFamily::Qwen4, false, true, true);
        let mut evs = Vec::new();
        for ch in q4_trunc.chars() {
            evs.extend(sp.push(&ch.to_string()));
        }
        evs.extend(sp.finish_with_reason(FinishReason::Length));
        assert!(evs.iter().all(|e| !matches!(
            e,
            ParsedEvent::ToolStart { .. }
                | ParsedEvent::ToolArgsDelta { .. }
                | ParsedEvent::ToolComplete { .. }
        )));

        // 5. Hermes JSON, DeepSeek DSML, Gemma4, and Inkling2 unclosed frames all drop cleanly.
        let family_cases = [
            (
                ParserFamily::Qwen,
                "<tool_call>{\"name\":\"get_order\",\"arguments\":{\"order_id\":\"#W123",
            ),
            (
                ParserFamily::DeepSeekV41,
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_order\">\n<｜DSML｜ parameter name=\"order_id\" string=\"true\">#W123",
            ),
            (
                ParserFamily::Gemma4,
                "<|tool_call>call:get_order{order_id:<|\"|>#W123",
            ),
            (
                ParserFamily::Inkling2,
                "<|message_model|>get_order<|content_invoke_tool_json|>{\"name\":\"get_order\",\"args\":{\"order_id\":\"#W123",
            ),
        ];
        for (fam, raw) in family_cases {
            let p = parse_complete_with_finish(fam, raw, false, true, true, FinishReason::Length);
            assert!(
                p.tool_calls.is_empty(),
                "family {} leaked truncated tool call",
                fam.as_str()
            );
        }
    }
}
