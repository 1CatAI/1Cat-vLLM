// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Anthropic /v1/messages SSE state machine & streaming adapter.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::anthropic::{AnthropicMessagesResponse, AnthropicOutBlock, AnthropicUsage};
use crate::metrics::ActiveRequestGuard;
use crate::otel::ActiveRequestSpan;
use crate::parsers::{OutputStreamParser, ParsedEvent, ParsedOutput};

pub fn build_anthropic_response(
    msg_id: String,
    model: String,
    finish: FinishReason,
    parsed: ParsedOutput,
    input_tokens: usize,
    output_tokens: usize,
) -> AnthropicMessagesResponse {
    build_anthropic_response_with_stop(
        msg_id,
        model,
        finish,
        None,
        parsed,
        input_tokens,
        0,
        output_tokens,
    )
}

pub fn build_anthropic_response_with_cache(
    msg_id: String,
    model: String,
    finish: FinishReason,
    parsed: ParsedOutput,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> AnthropicMessagesResponse {
    build_anthropic_response_with_stop(
        msg_id,
        model,
        finish,
        None,
        parsed,
        input_tokens,
        cached_tokens,
        output_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_anthropic_response_with_stop(
    msg_id: String,
    model: String,
    finish: FinishReason,
    matched_stop: Option<String>,
    parsed: ParsedOutput,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> AnthropicMessagesResponse {
    let mut blocks = Vec::new();
    if let Some(thinking) = parsed.reasoning {
        blocks.push(AnthropicOutBlock::Thinking {
            thinking,
            signature: Uuid::new_v4().simple().to_string(),
        });
    }
    if !parsed.content.is_empty() || (parsed.tool_calls.is_empty() && blocks.is_empty()) {
        blocks.push(AnthropicOutBlock::Text {
            text: parsed.content,
        });
    }
    let mut valid_tools = 0usize;
    for tc in parsed.tool_calls {
        let Ok(val) = serde_json::from_str::<Value>(&tc.arguments) else {
            continue;
        };
        let input = match val {
            Value::Object(m) => Value::Object(m),
            other => json!({ "value": other }),
        };
        blocks.push(AnthropicOutBlock::ToolUse {
            id: tc.id,
            name: tc.name,
            input,
        });
        valid_tools += 1;
    }
    let has_tools = valid_tools > 0;
    if blocks.is_empty() {
        blocks.push(AnthropicOutBlock::Text {
            text: String::new(),
        });
    }

    let stop_reason = if has_tools && finish == FinishReason::Stop {
        "tool_use"
    } else if finish == FinishReason::Length {
        "max_tokens"
    } else if matched_stop.is_some() && finish == FinishReason::Stop {
        "stop_sequence"
    } else {
        "end_turn"
    };
    let stop_sequence = (stop_reason == "stop_sequence")
        .then_some(matched_stop)
        .flatten();

    AnthropicMessagesResponse {
        id: msg_id,
        kind: "message",
        role: "assistant",
        content: blocks,
        model,
        stop_reason,
        stop_sequence,
        usage: AnthropicUsage::with_cache(input_tokens, cached_tokens, output_tokens),
    }
}

enum ActiveBlock {
    None,
    Thinking { index: usize, signature: String },
    Text { index: usize },
    ToolUse { index: usize },
}

/// Pure Anthropic SSE protocol state machine (unit-testable without GPU).
/// Translates `ParsedEvent::Reasoning` -> `thinking` block (`thinking_delta` + `signature_delta`),
/// `ParsedEvent::Content` -> `text` block (`text_delta`), and
/// `ParsedEvent::ToolStart/ToolArgsDelta/ToolComplete` -> `tool_use` block (`input_json_delta`).
pub struct AnthropicStreamDriver {
    msg_id: String,
    model: String,
    parser: OutputStreamParser,
    next_block_index: usize,
    active: ActiveBlock,
    saw_tool_use: bool,
    started: bool,
    finished: bool,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    matched_stop: Option<String>,
}

impl AnthropicStreamDriver {
    pub fn new(
        msg_id: String,
        model: String,
        input_tokens: usize,
        parser: OutputStreamParser,
    ) -> Self {
        Self {
            msg_id,
            model,
            parser,
            next_block_index: 0,
            active: ActiveBlock::None,
            saw_tool_use: false,
            started: false,
            finished: false,
            input_tokens,
            cached_tokens: 0,
            output_tokens: 0,
            matched_stop: None,
        }
    }

    pub fn ensure_started(&mut self) -> Vec<(&'static str, String)> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let cached = self.cached_tokens.min(self.input_tokens);
        let uncached = self.input_tokens.saturating_sub(cached);
        let payload = json!({
            "type": "message_start",
            "message": {
                "id": self.msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": uncached,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached,
                    "output_tokens": 0
                }
            }
        });
        vec![("message_start", payload.to_string())]
    }

    pub fn push_token(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        input_tokens: usize,
        output_tokens: usize,
    ) -> Vec<(&'static str, String)> {
        self.push_token_with_cache(text_delta, finish_reason, input_tokens, 0, output_tokens)
    }

    pub fn push_token_with_cache(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    ) -> Vec<(&'static str, String)> {
        self.push_token_with_stop(
            text_delta,
            finish_reason,
            None,
            input_tokens,
            cached_tokens,
            output_tokens,
        )
    }

    pub fn push_token_with_stop(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        matched_stop: Option<&str>,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
    ) -> Vec<(&'static str, String)> {
        self.input_tokens = input_tokens;
        self.cached_tokens = self.cached_tokens.max(cached_tokens);
        self.output_tokens = output_tokens;
        if let Some(s) = matched_stop {
            self.matched_stop = Some(s.to_string());
        }
        let mut out = self.ensure_started();

        for ev in self.parser.push(text_delta) {
            self.handle_event(ev, &mut out);
        }
        if let Some(fr) = finish_reason {
            if let Some((_, err_type, err_msg)) =
                crate::openai::openai_prompt::finish_reason_error_spec(fr)
            {
                out.extend(self.finish_error(err_type, err_msg));
                return out;
            }
            for ev in self
                .parser
                .finish_with_stop(fr, self.matched_stop.as_deref())
            {
                self.handle_event(ev, &mut out);
            }
            self.emit_message_end(fr, &mut out);
            self.finished = true;
        }
        out
    }

    pub fn finish_eof(&mut self) -> Vec<(&'static str, String)> {
        self.finish_error(
            "stream_eof",
            "generation stream ended unexpectedly before completion",
        )
    }

    pub fn finish_error(&mut self, err_type: &str, message: &str) -> Vec<(&'static str, String)> {
        let mut out = self.ensure_started();
        if !self.finished {
            for ev in self.parser.finish_truncated() {
                self.handle_event(ev, &mut out);
            }
            self.close_active_block(&mut out);
            let err = json!({
                "type": "error",
                "error": {
                    "type": err_type,
                    "message": message
                }
            });
            out.push(("error", err.to_string()));
            self.finished = true;
        }
        out
    }

    fn close_active_block(&mut self, out: &mut Vec<(&'static str, String)>) {
        let prev = std::mem::replace(&mut self.active, ActiveBlock::None);
        match prev {
            ActiveBlock::None => {}
            ActiveBlock::Thinking { index, signature } => {
                let sig = json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "signature_delta",
                        "signature": signature
                    }
                });
                out.push(("content_block_delta", sig.to_string()));
                let stop = json!({
                    "type": "content_block_stop",
                    "index": index
                });
                out.push(("content_block_stop", stop.to_string()));
            }
            ActiveBlock::Text { index } | ActiveBlock::ToolUse { index } => {
                let stop = json!({
                    "type": "content_block_stop",
                    "index": index
                });
                out.push(("content_block_stop", stop.to_string()));
            }
        }
    }

    fn handle_event(&mut self, ev: ParsedEvent, out: &mut Vec<(&'static str, String)>) {
        match ev {
            ParsedEvent::Reasoning(thinking) => {
                if !matches!(self.active, ActiveBlock::Thinking { .. }) {
                    self.close_active_block(out);
                    let idx = self.next_block_index;
                    self.next_block_index += 1;
                    let start = json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "thinking",
                            "thinking": ""
                        }
                    });
                    out.push(("content_block_start", start.to_string()));
                    self.active = ActiveBlock::Thinking {
                        index: idx,
                        signature: Uuid::new_v4().simple().to_string(),
                    };
                }
                if let ActiveBlock::Thinking { index, .. } = &self.active {
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": *index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": thinking
                        }
                    });
                    out.push(("content_block_delta", delta.to_string()));
                }
            }
            ParsedEvent::Content(text) => {
                if !matches!(self.active, ActiveBlock::Text { .. }) {
                    self.close_active_block(out);
                    let idx = self.next_block_index;
                    self.next_block_index += 1;
                    let start = json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "text",
                            "text": ""
                        }
                    });
                    out.push(("content_block_start", start.to_string()));
                    self.active = ActiveBlock::Text { index: idx };
                }
                if let ActiveBlock::Text { index } = &self.active {
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": *index,
                        "delta": {
                            "type": "text_delta",
                            "text": text
                        }
                    });
                    out.push(("content_block_delta", delta.to_string()));
                }
            }
            ParsedEvent::ToolStart { id, name, .. } => {
                self.close_active_block(out);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                let start = json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": {}
                    }
                });
                out.push(("content_block_start", start.to_string()));
                self.active = ActiveBlock::ToolUse { index: idx };
            }
            ParsedEvent::ToolArgsDelta { delta, .. } => {
                if let ActiveBlock::ToolUse { index } = &self.active {
                    let ev_json = json!({
                        "type": "content_block_delta",
                        "index": *index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": delta
                        }
                    });
                    out.push(("content_block_delta", ev_json.to_string()));
                }
            }
            ParsedEvent::ToolComplete { .. } => {
                self.saw_tool_use = true;
                if matches!(self.active, ActiveBlock::ToolUse { .. }) {
                    self.close_active_block(out);
                }
            }
        }
    }

    fn emit_message_end(&mut self, finish: FinishReason, out: &mut Vec<(&'static str, String)>) {
        self.close_active_block(out);
        let stop_reason = if self.saw_tool_use && finish == FinishReason::Stop {
            "tool_use"
        } else if finish == FinishReason::Length {
            "max_tokens"
        } else if self.matched_stop.is_some() && finish == FinishReason::Stop {
            "stop_sequence"
        } else {
            "end_turn"
        };
        let stop_seq = if stop_reason == "stop_sequence" {
            self.matched_stop
                .as_deref()
                .map_or(Value::Null, |s| Value::String(s.to_string()))
        } else {
            Value::Null
        };
        let cached = self.cached_tokens.min(self.input_tokens);
        let uncached = self.input_tokens.saturating_sub(cached);
        let msg_delta = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": stop_seq
            },
            "usage": {
                "input_tokens": uncached,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached,
                "output_tokens": self.output_tokens
            }
        });
        out.push(("message_delta", msg_delta.to_string()));
        out.push(("message_stop", json!({"type": "message_stop"}).to_string()));
    }
}

pub(crate) fn stream_anthropic_sse(
    handle: GenerationHandle,
    guard: ActiveRequestGuard,
    driver: AnthropicStreamDriver,
    t_submit: Instant,
    prompt_len: usize,
    request_timeout: Duration,
    span: ActiveRequestSpan,
) -> Response {
    struct SseAnthropicState {
        handle: GenerationHandle,
        guard: ActiveRequestGuard,
        driver: AnthropicStreamDriver,
        pending: VecDeque<Event>,
        t_submit: Instant,
        deadline: tokio::time::Instant,
        first_tok_t: Option<Instant>,
        last_tok_t: Option<Instant>,
        done: bool,
        prompt_tokens: usize,
        completion_tokens: usize,
        span: ActiveRequestSpan,
    }

    // Defer `message_start` until the first `TokenOutput` arrives so `cache_read_input_tokens`
    // reflects the real engine RadixCache hit count.
    let init = SseAnthropicState {
        handle,
        guard,
        driver,
        pending: VecDeque::new(),
        t_submit,
        deadline: tokio::time::Instant::now() + request_timeout,
        first_tok_t: None,
        last_tok_t: None,
        done: false,
        prompt_tokens: prompt_len,
        completion_tokens: 0,
        span,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            match tokio::time::timeout_at(st.deadline, st.handle.next_token()).await {
                Ok(Some(tok)) => {
                    let now = Instant::now();
                    match st.last_tok_t {
                        None => {
                            st.first_tok_t = Some(now);
                            let ttft = now.duration_since(st.t_submit);
                            st.guard.metrics().observe_ttft(ttft);
                            st.span.record_prefill(ttft);
                        }
                        Some(prev) => {
                            let tpot = now.duration_since(prev);
                            st.guard.metrics().observe_tpot(tpot);
                            st.span.record_decode(tpot);
                        }
                    }
                    st.last_tok_t = Some(now);
                    st.prompt_tokens = tok.prompt_tokens;
                    st.completion_tokens = tok.completion_tokens;
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    let is_end = tok.finish_reason.is_some();
                    for (ev_name, data) in st.driver.push_token_with_stop(
                        &tok.text_delta,
                        tok.finish_reason,
                        tok.matched_stop.as_deref(),
                        tok.prompt_tokens,
                        tok.cached_tokens,
                        tok.completion_tokens,
                    ) {
                        st.pending
                            .push_back(Event::default().event(ev_name).data(data));
                    }
                    if is_end {
                        if let Some(ft) = st.first_tok_t {
                            let pf = ft.duration_since(st.t_submit);
                            let dec = st
                                .last_tok_t
                                .map_or(Duration::ZERO, |lt| lt.saturating_duration_since(ft));
                            st.guard.metrics().record_request_timing(pf, dec);
                        }
                        st.guard
                            .metrics()
                            .record_tokens(st.prompt_tokens, st.completion_tokens);
                        if tok.finish_reason.is_some_and(FinishReason::is_error) {
                            st.guard.mark_err();
                        } else {
                            st.guard.mark_ok();
                        }
                        st.done = true;
                    }
                }
                Ok(None) => {
                    for (ev_name, data) in st.driver.finish_eof() {
                        st.pending
                            .push_back(Event::default().event(ev_name).data(data));
                    }
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    st.done = true;
                }
                Err(_) => {
                    st.handle.cancel();
                    for (ev_name, data) in st
                        .driver
                        .finish_error("timeout_error", "request exceeded configured timeout")
                    {
                        st.pending
                            .push_back(Event::default().event(ev_name).data(data));
                    }
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    st.done = true;
                }
            }
        }
    });

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsers::ParserFamily;

    #[test]
    fn test_anthropic_sse_thinking_text_and_tool_use_lifecycle() {
        let parser = OutputStreamParser::new(ParserFamily::Qwen, false, true, true);
        let mut driver =
            AnthropicStreamDriver::new("msg_abc".to_string(), "qwen4".to_string(), 30, parser);

        let mut events = driver.ensure_started();
        events.extend(driver.push_token("<think>check city</think>\n\n", None, 30, 3));
        events.extend(driver.push_token("Calling tool.", None, 30, 5));
        events.extend(driver.push_token(
            "<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>",
            Some(FinishReason::Stop),
            30,
            12,
        ));

        let ev_types: Vec<&str> = events.iter().map(|(t, _)| *t).collect();
        assert_eq!(ev_types[0], "message_start");
        assert_eq!(ev_types[ev_types.len() - 2], "message_delta");
        assert_eq!(ev_types[ev_types.len() - 1], "message_stop");

        let parsed_events: Vec<Value> = events
            .iter()
            .map(|(_, d)| serde_json::from_str::<Value>(d).unwrap())
            .collect();

        assert!(
            parsed_events
                .iter()
                .any(|v| v["delta"]["type"] == "thinking_delta"
                    && v["delta"]["thinking"] == "check city")
        );
        assert!(
            parsed_events
                .iter()
                .any(|v| v["delta"]["type"] == "signature_delta")
        );
        assert!(
            parsed_events.iter().any(
                |v| v["delta"]["type"] == "text_delta" && v["delta"]["text"] == "Calling tool."
            )
        );
        assert!(
            parsed_events
                .iter()
                .any(|v| v["content_block"]["type"] == "tool_use"
                    && v["content_block"]["name"] == "weather")
        );
        assert!(
            parsed_events
                .iter()
                .any(|v| v["delta"]["type"] == "input_json_delta")
        );

        let msg_delta = &parsed_events[parsed_events.len() - 2];
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
        assert_eq!(msg_delta["usage"]["output_tokens"], 12);
    }

    #[test]
    fn test_anthropic_sse_eof_emits_error_not_end_turn() {
        let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
        let mut driver =
            AnthropicStreamDriver::new("msg_eof".to_string(), "qwen4".to_string(), 10, parser);
        let _ = driver.push_token("partial", None, 10, 1);
        let eof = driver.finish_eof();
        assert_eq!(eof.last().unwrap().0, "error");
        assert!(eof.iter().all(|(n, _)| *n != "message_delta"));
        let err: Value = serde_json::from_str(&eof.last().unwrap().1).unwrap();
        assert_eq!(err["error"]["type"], "stream_eof");
    }

    #[test]
    fn test_anthropic_sse_length_drops_unclosed_tool_call() {
        let parser = OutputStreamParser::new(ParserFamily::Qwen4, false, true, true);
        let mut driver =
            AnthropicStreamDriver::new("msg_len_tc".to_string(), "qwen4".to_string(), 10, parser);
        let events = driver.push_token(
            "<tool_call><function=get_order_details><parameter=order_id>\n#W123",
            Some(FinishReason::Length),
            10,
            4,
        );
        // Incremental streaming (#1926) may open the tool_use block, but truncation MUST report
        // `stop_reason = "max_tokens"` (never `"tool_use"`) and never leak raw XML into text.
        assert!(events.iter().all(|(name, data)| {
            *name != "content_block_delta" || !data.contains("\"text_delta\"")
        }));
        let delta_ev = events.iter().find(|(k, _)| *k == "message_delta").unwrap();
        let delta: Value = serde_json::from_str(&delta_ev.1).unwrap();
        assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    }
}
