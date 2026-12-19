// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Stateful streaming reasoning parser (<think>...</think> & Inkling2).

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_CALL_START: &str = "<tool_call>";

const INKLING_MODEL_THINK_START: &str = "<|message_model|><|content_thinking|>";
const INKLING_THINK_START: &str = "<|content_thinking|>";
const INKLING_TEXT_START: &str = "<|content_text|>";
const INKLING_TOOL_START: &str = "<|content_invoke_tool_json|>";
const INKLING_END_MSG: &str = "<|end_message|>";

const GEMMA4_THINK_START: &str = "<|channel>thought\n";
const GEMMA4_THINK_END: &str = "<channel|>";
const GEMMA4_TOOL_START: &str = "<|tool_call>";

const MISTRAL_THINK_START: &str = "[THINK]";
const MISTRAL_THINK_END: &str = "[/THINK]";
const MISTRAL_TOOL_START: &str = "[TOOL_CALLS]";

const MUSE_SELF_START_FULL: &str = "<|start|>assistant to=self<|message|>";
const MUSE_SELF_START_SP: &str = " to=self<|message|>";
const MUSE_SELF_START: &str = "to=self<|message|>";
const MUSE_END_EOM: &str = "<|eom|>";
const MUSE_END_EOT: &str = "<|eot|>";

/// Incremental output produced by `ReasoningStreamParser`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningDelta {
    Reasoning(String),
    Content(String),
}

/// Tag dialect for reasoning extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningStyle {
    /// Standard `<think>...</think>` (Qwen3/3.5/4, DeepSeek-R1/V4.1).
    ThinkTag { allow_implicit_tool_end: bool },
    /// Inkling2 `<|message_model|><|content_thinking|>...<|end_message|>` / `<|content_text|>`.
    Inkling,
    /// Gemma 4 `<|channel>thought\n...<channel|>`.
    Gemma4,
    /// Mistral 5 / Tekken v15 `[THINK]...[/THINK]`.
    MistralThink,
    /// Muse-Glimmer 1.5 Harmony `to=self<|message|>...<|eom|>`.
    MuseGlimmer,
    /// Pass-through (all output emitted directly as `Content`).
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Before {
        at_start: bool,
    },
    /// Seen an orphan leading `</think>` (plus up to 2 optional `\n` separators) at byte
    /// offset 0 before any visible content. Dropped once real content arrives; flushed verbatim
    /// on EOF if nothing else follows so literal `"</think>"` replies stay intact.
    AfterLeadingClose {
        strip_newlines: u8,
    },
    Inside {
        at_think_start: bool,
        implicit: bool,
    },
    After {
        strip_newlines: u8,
    },
}

/// Returns the byte length of the longest proper suffix of `text` that matches
/// a prefix of `tag`. Always returns a valid UTF-8 char boundary offset from
/// the end of `text`.
pub fn partial_tag_overlap(text: &str, tag: &str) -> usize {
    let tb = text.as_bytes();
    let pb = tag.as_bytes();
    if tb.is_empty() || pb.len() <= 1 {
        return 0;
    }
    let max_len = tb.len().min(pb.len() - 1);
    for len in (1..=max_len).rev() {
        let start = tb.len() - len;
        if text.is_char_boundary(start) && tb[start..] == pb[..len] {
            return len;
        }
    }
    0
}

/// Returns the maximum `partial_tag_overlap` across multiple candidate markers.
pub fn max_partial_tag_overlap(text: &str, tags: &[&str]) -> usize {
    tags.iter()
        .map(|t| partial_tag_overlap(text, t))
        .max()
        .unwrap_or(0)
}

/// Stateful streaming reasoning parser that never leaks partial `<think>` / `</think>`
/// tags across arbitrary chunk boundaries (including 1-byte/1-char deltas).
pub struct ReasoningStreamParser {
    style: ReasoningStyle,
    state: State,
    buf: String,
    held_close: String,
    strip_leading_close: bool,
    leading_close_tag: &'static str,
}

impl ReasoningStreamParser {
    /// Creates a standard `<think>...</think>` parser.
    /// Set `implicit_thinking = true` when the rendered prompt already ended with `<think>`.
    pub fn new(implicit_thinking: bool) -> Self {
        Self::with_style(
            ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: true,
            },
            implicit_thinking,
        )
    }

    pub fn with_style(style: ReasoningStyle, implicit_thinking: bool) -> Self {
        let state = match style {
            ReasoningStyle::Disabled => State::After { strip_newlines: 0 },
            _ if implicit_thinking => State::Inside {
                at_think_start: true,
                implicit: true,
            },
            _ => State::Before { at_start: true },
        };
        Self {
            style,
            state,
            buf: String::new(),
            held_close: String::new(),
            strip_leading_close: false,
            leading_close_tag: THINK_END,
        }
    }

    /// Creates a pass-through parser for `enable_thinking=false` on `<think>`-family models
    /// that strips only a single orphan leading `</think>` at byte offset 0 when followed by
    /// visible content, while preserving lone literal `</think>`, mid-content tags, and code.
    pub(crate) fn new_disabled_strip_leading_close() -> Self {
        Self::new_disabled_strip_close_tag(THINK_END)
    }

    /// Creates a pass-through parser for `enable_thinking=false` on Mistral 5 models
    /// that strips only a single orphan leading `[/THINK]` at byte offset 0 when followed by content.
    pub(crate) fn new_disabled_strip_mistral_close() -> Self {
        Self::new_disabled_strip_close_tag(MISTRAL_THINK_END)
    }

    fn new_disabled_strip_close_tag(tag: &'static str) -> Self {
        Self {
            style: ReasoningStyle::Disabled,
            state: State::Before { at_start: true },
            buf: String::new(),
            held_close: String::new(),
            strip_leading_close: true,
            leading_close_tag: tag,
        }
    }

    /// Feeds the next text delta from the engine and returns zero or more
    /// cleanly separated `Reasoning` / `Content` chunks.
    pub fn push(&mut self, delta: &str) -> Vec<ReasoningDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        if self.style == ReasoningStyle::Disabled
            && (!self.strip_leading_close
                || (matches!(self.state, State::After { strip_newlines: 0 })
                    && self.buf.is_empty()))
        {
            return vec![ReasoningDelta::Content(delta.to_string())];
        }

        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            match self.state {
                State::Before { at_start } => {
                    if !self.step_before_think(at_start, &mut out) {
                        break;
                    }
                }
                State::AfterLeadingClose { strip_newlines } => {
                    if !self.step_after_leading_close(strip_newlines) {
                        break;
                    }
                }
                State::Inside {
                    at_think_start,
                    implicit,
                } => {
                    if !self.step_in_think(at_think_start, implicit, &mut out) {
                        break;
                    }
                }
                State::After { strip_newlines } => {
                    self.step_after_think(strip_newlines, &mut out);
                    break;
                }
            }
        }

        coalesce_deltas(out)
    }

    /// Flushes any remaining buffered text when generation ends.
    pub fn finish(&mut self) -> Vec<ReasoningDelta> {
        let rem = std::mem::take(&mut self.buf);
        let held = std::mem::take(&mut self.held_close);
        match self.state {
            State::Inside { .. } => {
                if rem.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Reasoning(rem)]
                }
            }
            State::AfterLeadingClose { .. } => {
                let mut combined = held;
                combined.push_str(&rem);
                if combined.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Content(combined)]
                }
            }
            State::Before { .. } | State::After { .. } => {
                if rem.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningDelta::Content(rem)]
                }
            }
        }
    }

    fn start_tags(&self) -> &'static [&'static str] {
        match self.style {
            ReasoningStyle::Inkling => &[INKLING_MODEL_THINK_START, INKLING_THINK_START],
            ReasoningStyle::Gemma4 => &[GEMMA4_THINK_START],
            ReasoningStyle::MistralThink => &[MISTRAL_THINK_START],
            ReasoningStyle::MuseGlimmer => {
                &[MUSE_SELF_START_FULL, MUSE_SELF_START_SP, MUSE_SELF_START]
            }
            ReasoningStyle::ThinkTag { .. } => &[THINK_START],
            ReasoningStyle::Disabled => &[],
        }
    }

    fn end_tags(&self, implicit: bool) -> &'static [&'static str] {
        match self.style {
            ReasoningStyle::ThinkTag {
                allow_implicit_tool_end: true,
            } if implicit => &[THINK_END, TOOL_CALL_START],
            ReasoningStyle::ThinkTag { .. } => &[THINK_END],
            ReasoningStyle::MistralThink if implicit => &[MISTRAL_THINK_END, MISTRAL_TOOL_START],
            ReasoningStyle::MistralThink => &[MISTRAL_THINK_END],
            ReasoningStyle::Inkling => &[INKLING_TEXT_START, INKLING_END_MSG, INKLING_TOOL_START],
            ReasoningStyle::Gemma4 => &[GEMMA4_THINK_END, GEMMA4_TOOL_START],
            ReasoningStyle::MuseGlimmer => &[MUSE_END_EOM, MUSE_END_EOT],
            ReasoningStyle::Disabled => &[],
        }
    }

    fn step_before_think(&mut self, at_start: bool, out: &mut Vec<ReasoningDelta>) -> bool {
        if self.style == ReasoningStyle::Disabled && self.strip_leading_close {
            let close_tag = self.leading_close_tag;
            if self.buf.starts_with(close_tag) {
                self.buf.drain(..close_tag.len());
                self.held_close.clear();
                self.held_close.push_str(close_tag);
                self.state = State::AfterLeadingClose { strip_newlines: 2 };
                return !self.buf.is_empty();
            }
            if close_tag.starts_with(&self.buf) {
                return false;
            }
            self.state = State::After { strip_newlines: 0 };
            return !self.buf.is_empty();
        }

        let starts = self.start_tags();

        if at_start {
            let trimmed_len = self.buf.len() - self.buf.trim_start().len();
            let rest = &self.buf[trimmed_len..];
            if rest.is_empty() {
                return false;
            }
            for &tag in starts {
                if rest.starts_with(tag) {
                    self.buf.drain(..trimmed_len + tag.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                    };
                    return !self.buf.is_empty();
                }
                if tag.starts_with(rest) {
                    return false;
                }
            }
            if matches!(
                self.style,
                ReasoningStyle::ThinkTag { .. } | ReasoningStyle::MistralThink
            ) {
                let close_tag = if self.style == ReasoningStyle::MistralThink {
                    MISTRAL_THINK_END
                } else {
                    THINK_END
                };
                if trimmed_len == 0 {
                    if self.buf.starts_with(close_tag) {
                        self.buf.drain(..close_tag.len());
                        self.held_close.clear();
                        self.held_close.push_str(close_tag);
                        self.state = State::AfterLeadingClose { strip_newlines: 2 };
                        return !self.buf.is_empty();
                    }
                    if close_tag.starts_with(&self.buf) {
                        return false;
                    }
                }
                self.state = State::After { strip_newlines: 0 };
                return !self.buf.is_empty();
            }
            self.state = State::Before { at_start: false };
        }

        // Find the earliest complete start tag in buf.
        let earliest = starts
            .iter()
            .filter_map(|&tag| self.buf.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|(pos, _)| *pos);

        if let Some((pos, tag)) = earliest {
            if pos > 0 {
                out.push(ReasoningDelta::Content(self.buf[..pos].to_string()));
            }
            self.buf.drain(..pos + tag.len());
            self.state = State::Inside {
                at_think_start: false,
                implicit: false,
            };
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, starts);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ReasoningDelta::Content(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_after_leading_close(&mut self, mut strip_newlines: u8) -> bool {
        let mut consumed = 0usize;
        while strip_newlines > 0 && consumed < self.buf.len() {
            if self.buf.as_bytes()[consumed] == b'\n' {
                consumed += 1;
                strip_newlines -= 1;
            } else {
                strip_newlines = 0;
                break;
            }
        }
        if consumed > 0 {
            self.held_close.push_str(&self.buf[..consumed]);
            self.buf.drain(..consumed);
        }
        if self.buf.is_empty() {
            self.state = State::AfterLeadingClose { strip_newlines };
            return false;
        }
        self.held_close.clear();
        self.state = State::After { strip_newlines: 0 };
        true
    }

    fn step_in_think(
        &mut self,
        at_think_start: bool,
        implicit: bool,
        out: &mut Vec<ReasoningDelta>,
    ) -> bool {
        // Guard against models duplicating `<think>` / `[THINK]` right at the start of implicit thinking.
        if at_think_start {
            if matches!(
                self.style,
                ReasoningStyle::ThinkTag { .. } | ReasoningStyle::MistralThink
            ) {
                let open_tag = if self.style == ReasoningStyle::MistralThink {
                    MISTRAL_THINK_START
                } else {
                    THINK_START
                };
                let trimmed_len = self.buf.len() - self.buf.trim_start().len();
                let rest = &self.buf[trimmed_len..];
                if rest.is_empty() {
                    return false;
                }
                if rest.starts_with(open_tag) {
                    self.buf.drain(..trimmed_len + open_tag.len());
                    self.state = State::Inside {
                        at_think_start: false,
                        implicit: false,
                    };
                    return !self.buf.is_empty();
                }
                if open_tag.starts_with(rest) {
                    return false;
                }
            }
            self.state = State::Inside {
                at_think_start: false,
                implicit,
            };
        }

        let end_tags = self.end_tags(implicit);
        let earliest = end_tags
            .iter()
            .filter_map(|&tag| self.buf.find(tag).map(|pos| (pos, tag)))
            .min_by_key(|(pos, _)| *pos);

        if let Some((pos, tag)) = earliest {
            if pos > 0 {
                out.push(ReasoningDelta::Reasoning(self.buf[..pos].to_string()));
            }
            // Implicit end tags (like `<tool_call>` or Inkling/Gemma4/Mistral tool start) are preserved for the tool parser.
            let preserve_tag = tag == TOOL_CALL_START
                || tag == INKLING_TOOL_START
                || tag == GEMMA4_TOOL_START
                || tag == MISTRAL_TOOL_START;
            if preserve_tag {
                self.buf.drain(..pos);
                self.state = State::After { strip_newlines: 0 };
            } else {
                self.buf.drain(..pos + tag.len());
                let strip_nl = if matches!(tag, THINK_END | GEMMA4_THINK_END | MISTRAL_THINK_END) {
                    2
                } else {
                    0
                };
                self.state = State::After {
                    strip_newlines: strip_nl,
                };
            }
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, end_tags);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ReasoningDelta::Reasoning(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_after_think(&mut self, mut strip_newlines: u8, out: &mut Vec<ReasoningDelta>) {
        let mut consumed = 0usize;
        while strip_newlines > 0 && consumed < self.buf.len() {
            if self.buf.as_bytes()[consumed] == b'\n' {
                consumed += 1;
                strip_newlines -= 1;
            } else {
                strip_newlines = 0;
                break;
            }
        }
        if consumed > 0 {
            self.buf.drain(..consumed);
        }
        self.state = State::After { strip_newlines };

        if !self.buf.is_empty() {
            let text = std::mem::take(&mut self.buf);
            out.push(ReasoningDelta::Content(text));
        }
    }
}

fn coalesce_deltas(items: Vec<ReasoningDelta>) -> Vec<ReasoningDelta> {
    let mut merged: Vec<ReasoningDelta> = Vec::with_capacity(items.len());
    for item in items {
        match (merged.last_mut(), item) {
            (Some(ReasoningDelta::Reasoning(prev)), ReasoningDelta::Reasoning(next)) => {
                prev.push_str(&next);
            }
            (Some(ReasoningDelta::Content(prev)), ReasoningDelta::Content(next)) => {
                prev.push_str(&next);
            }
            (_, other) => merged.push(other),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunks(chunks: &[&str], implicit: bool) -> (String, String) {
        let mut parser = ReasoningStreamParser::new(implicit);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in chunks {
            for ev in parser.push(ch) {
                match ev {
                    ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                    ReasoningDelta::Content(c) => content.push_str(&c),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
        (reasoning, content)
    }

    #[test]
    fn test_reasoning_arbitrary_chunk_splits() {
        let full = "<think>First step.\nSecond step.</think>\n\nThe answer is 42.";
        // 1-char splits
        let char_slices: Vec<String> = full.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = char_slices.iter().map(String::as_str).collect();
        let (r1, c1) = run_chunks(&refs, false);
        assert_eq!(r1, "First step.\nSecond step.");
        assert_eq!(c1, "The answer is 42.");

        // Awkward multi-char tag splits
        let (r2, c2) = run_chunks(
            &[
                "<th",
                "ink>",
                "First",
                " step.</",
                "thi",
                "nk>\n",
                "\nThe answer is 42.",
            ],
            false,
        );
        assert_eq!(r2, "First step.");
        assert_eq!(c2, "The answer is 42.");
    }

    #[test]
    fn test_reasoning_implicit_think_mode() {
        let (r, c) = run_chunks(&["Let me ", "calculate.</", "think>\n\nResult: 7"], true);
        assert_eq!(r, "Let me calculate.");
        assert_eq!(c, "Result: 7");
    }

    #[test]
    fn test_reasoning_implicit_tool_call_closes_think() {
        let (r, c) = run_chunks(
            &[
                "Need weather info.<tool_",
                "call>\n{\"name\":\"weather\"}\n</tool_call>",
            ],
            true,
        );
        assert_eq!(r, "Need weather info.");
        assert_eq!(c, "<tool_call>\n{\"name\":\"weather\"}\n</tool_call>");
    }

    #[test]
    fn test_reasoning_false_positive_angle_bracket_never_drops() {
        let (r, c) = run_chunks(&["x <", "think_not>", " and y <th", "ere"], false);
        assert!(r.is_empty());
        assert_eq!(c, "x <think_not> and y <there");
    }

    #[test]
    fn test_reasoning_inkling_style() {
        let mut p = ReasoningStreamParser::with_style(ReasoningStyle::Inkling, false);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in [
            "<|content_th",
            "inking|>deep thought<|con",
            "tent_text|>visible reply",
        ] {
            for ev in p.push(ch) {
                match ev {
                    ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                    ReasoningDelta::Content(c) => content.push_str(&c),
                }
            }
        }
        assert_eq!(reasoning, "deep thought");
        assert_eq!(content, "visible reply");
    }

    #[test]
    fn test_explicit_think_does_not_close_on_tool_call_mention() {
        let (r, c) = run_chunks(
            &["<think>I should not emit ", "<tool_call> yet.</think>\n42"],
            false,
        );
        assert_eq!(r, "I should not emit <tool_call> yet.");
        assert_eq!(c, "42");
    }

    #[test]
    fn test_mid_response_literal_think_tag_not_hijacked() {
        let (r, c) = run_chunks(
            &[
                "Use `<think>reasoning</think>` in XML examples.",
                " More <think>text</think>.",
            ],
            false,
        );
        assert!(r.is_empty());
        assert_eq!(
            c,
            "Use `<think>reasoning</think>` in XML examples. More <think>text</think>."
        );
    }

    #[test]
    fn test_gemma4_and_inkling_ignore_literal_think_tag() {
        for style in [ReasoningStyle::Gemma4, ReasoningStyle::Inkling] {
            let mut p = ReasoningStreamParser::with_style(style, false);
            let mut reasoning = String::new();
            let mut content = String::new();
            for ev in p
                .push("<think>literal</think> answer")
                .into_iter()
                .chain(p.finish())
            {
                match ev {
                    ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                    ReasoningDelta::Content(c) => content.push_str(&c),
                }
            }
            assert!(reasoning.is_empty());
            assert_eq!(content, "<think>literal</think> answer");
        }
    }

    fn run_disabled_strip(chunks: &[&str]) -> (String, String) {
        let mut p = ReasoningStreamParser::new_disabled_strip_leading_close();
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in chunks {
            for ev in p.push(ch) {
                match ev {
                    ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                    ReasoningDelta::Content(c) => content.push_str(&c),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ReasoningDelta::Reasoning(r) => reasoning.push_str(&r),
                ReasoningDelta::Content(c) => content.push_str(&c),
            }
        }
        (reasoning, content)
    }

    #[test]
    fn rsi_0033_disabled_strip_leading_close_only_at_offset_zero_when_content_follows() {
        // 1. Orphan leading `</think>` followed by visible reply is stripped across all chunkings.
        for chunks in [
            vec!["</think>RETRY-2"],
            vec!["</think>", "RE", "TRY", "-", "2"],
            vec!["</th", "ink>", "RETRY-2"],
            vec!["</think>\n\n", "RETRY-2"],
            vec!["</", "think", ">\n", "\nRETRY", "-2"],
        ] {
            let (r, c) = run_disabled_strip(&chunks);
            assert!(r.is_empty(), "chunks={chunks:?}");
            assert_eq!(c, "RETRY-2", "chunks={chunks:?}");
        }
        let chars: Vec<String> = "</think>RETRY-2".chars().map(|ch| ch.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(run_disabled_strip(&refs), (String::new(), "RETRY-2".into()));

        // 2. Lone literal `</think>` (e.g. user asked to echo `</think>`) is preserved at EOF.
        assert_eq!(
            run_disabled_strip(&["</think>"]),
            (String::new(), "</think>".into())
        );
        assert_eq!(
            run_disabled_strip(&["</", "think", ">"]),
            (String::new(), "</think>".into())
        );
        assert_eq!(
            run_disabled_strip(&["</think>\n"]),
            (String::new(), "</think>\n".into())
        );

        // 3. Duplicate `</think></think>` strips ONLY the single leading orphan close tag.
        assert_eq!(
            run_disabled_strip(&["</think></think>"]),
            (String::new(), "</think>".into())
        );

        // 4. Mid-content `</think>`, fenced code blocks, and `<think>...</think>` stay verbatim.
        for verbatim in [
            "RETRY-0",
            "left </think> right",
            "```xml\n</think>\n```",
            "<think>literal</think> reply",
            " </think>leading-space-stays",
        ] {
            let (r, c) = run_disabled_strip(&[verbatim]);
            assert!(r.is_empty(), "verbatim={verbatim:?}");
            assert_eq!(c, verbatim);
        }

        // 5. Orphan leading `</think>` strips only the first tag, preserving mid-content tag.
        assert_eq!(
            run_disabled_strip(&["</think>left </think> right"]),
            (String::new(), "left </think> right".into())
        );

        // 6. Normal text not starting with `<` streams immediately with zero buffering latency.
        let mut p = ReasoningStreamParser::new_disabled_strip_leading_close();
        assert_eq!(p.push("R"), vec![ReasoningDelta::Content("R".to_string())]);
        assert_eq!(
            p.push("</think>"),
            vec![ReasoningDelta::Content("</think>".to_string())]
        );
        assert!(p.finish().is_empty());

        // 7. Streaming `parse_reasoning=true, implicit=false` matches non-streaming parity.
        let (r, c) = run_chunks(&["</think>", "RE", "TRY-2"], false);
        assert!(r.is_empty());
        assert_eq!(c, "RETRY-2");
        assert_eq!(
            run_chunks(&["</think>"], false),
            (String::new(), "</think>".into())
        );
    }
}
