// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — OpenAI Chat Completions & Completions SSE streaming drivers.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine};
use serde_json::{Value, json};

use crate::metrics::ActiveRequestGuard;
use crate::openai::openai_prompt::finish_reason_error_spec;
pub(crate) use crate::openai_completion_stream::{CompletionSseMeta, stream_completion_sse};
use crate::openai_types::{
    ChatChunkChoice, ChatCompletionChunk, ChatDelta, OpenAiFunctionCallDelta, OpenAiToolCallDelta,
    Usage, format_chat_token_logprob,
};
use crate::otel::ActiveRequestSpan;
use crate::parsers::{OutputStreamParser, ParsedEvent};
use crate::unix_now;

/// Pure SSE state machine for `/v1/chat/completions` streaming (unit-testable without GPU).
pub struct ChatSseDriver {
    req_id: String,
    model: String,
    /// Request-start timestamp, used only for the FIRST chunk of the response
    /// (OpenAI contract: one `created` per completion). Subsequent chunks are
    /// stamped with the wall-clock time at emission so clients computing
    /// decode throughput from per-chunk `created` deltas see real token
    /// arrival times (issue #1948).
    created: u64,
    include_usage: bool,
    continuous_usage_stats: bool,
    return_token_ids: bool,
    parser: OutputStreamParser,
    sent_role: bool,
    saw_tool_call: bool,
    finished: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    pending_logprobs: Vec<Value>,
    pending_token_ids: Vec<i32>,
}

impl ChatSseDriver {
    pub fn new(
        req_id: String,
        model: String,
        created: u64,
        include_usage: bool,
        prompt_tokens: usize,
        parser: OutputStreamParser,
    ) -> Self {
        Self {
            req_id,
            model,
            created,
            include_usage,
            continuous_usage_stats: false,
            return_token_ids: false,
            parser,
            sent_role: false,
            saw_tool_call: false,
            finished: false,
            prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            pending_logprobs: Vec::new(),
            pending_token_ids: Vec::new(),
        }
    }

    pub fn with_return_token_ids(mut self, enabled: bool) -> Self {
        self.return_token_ids = enabled;
        self
    }

    pub fn with_continuous_usage_stats(mut self, enabled: bool) -> Self {
        self.continuous_usage_stats = enabled;
        self
    }

    fn usage_if(&self, enabled: bool) -> Option<Usage> {
        enabled.then(|| {
            Usage::with_cache(
                self.prompt_tokens,
                self.cached_tokens,
                self.completion_tokens,
            )
        })
    }

    pub fn push_token(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Vec<String> {
        self.push_token_full(
            text_delta,
            finish_reason,
            prompt_tokens,
            0,
            completion_tokens,
            None,
            None,
        )
    }

    pub fn push_token_with_logprob(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        prompt_tokens: usize,
        completion_tokens: usize,
        token_logprob: Option<Value>,
    ) -> Vec<String> {
        self.push_token_full(
            text_delta,
            finish_reason,
            prompt_tokens,
            0,
            completion_tokens,
            token_logprob,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_token_full(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        token_logprob: Option<Value>,
        token_id: Option<i32>,
    ) -> Vec<String> {
        self.push_token_with_stop(
            text_delta,
            finish_reason,
            None,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            token_logprob,
            token_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_token_with_stop(
        &mut self,
        text_delta: &str,
        finish_reason: Option<FinishReason>,
        matched_stop: Option<&str>,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        token_logprob: Option<Value>,
        token_id: Option<i32>,
    ) -> Vec<String> {
        self.prompt_tokens = prompt_tokens;
        self.cached_tokens = self.cached_tokens.max(cached_tokens);
        self.completion_tokens = completion_tokens;
        if let Some(lp) = token_logprob {
            self.pending_logprobs.push(lp);
        }
        if self.return_token_ids
            && let Some(tid) = token_id
            && tid >= 0
        {
            self.pending_token_ids.push(tid);
        }
        let mut frames = Vec::new();

        for ev in self.parser.push(text_delta) {
            self.emit_parsed_event(ev, &mut frames);
        }

        if let Some(fr) = finish_reason {
            if let Some((_, err_type, err_msg)) = finish_reason_error_spec(fr) {
                frames.extend(self.finish_error(err_type, err_msg));
                return frames;
            }
            for ev in self.parser.finish_with_stop(fr, matched_stop) {
                self.emit_parsed_event(ev, &mut frames);
            }
            self.emit_final_chunk(fr, &mut frames);
            self.finished = true;
        }
        frames
    }

    /// Terminates the stream on unexpected channel EOF without fabricating `finish_reason: "stop"`.
    pub fn finish_eof(&mut self) -> Vec<String> {
        self.finish_error(
            "stream_eof",
            "generation stream ended unexpectedly before completion",
        )
    }

    /// Flushes any buffered partial content and emits a structured error payload with
    /// `finish_reason: None` (never fabricates `finish_reason: "stop"` on timeout/EOF).
    pub fn finish_error(&mut self, err_type: &str, message: &str) -> Vec<String> {
        let mut frames = Vec::new();
        if !self.finished {
            self.flush_truncated(&mut frames);
            let err_chunk = json!({
                "error": {
                    "type": err_type,
                    "message": message
                }
            });
            if let Ok(s) = serde_json::to_string(&err_chunk) {
                frames.push(s);
            }
            self.finished = true;
        }
        frames
    }

    /// Flushes buffered partial content, logprobs, and token_ids on abrupt termination without
    /// emitting an error payload (used by multi-choice fan-in which emits one unified terminal
    /// error frame after all choices settle).
    pub fn finish_truncated_frames(&mut self) -> Vec<String> {
        let mut frames = Vec::new();
        if !self.finished {
            self.flush_truncated(&mut frames);
            self.finished = true;
        }
        frames
    }

    /// Emission timestamp for a chunk (#1948): the first chunk of the response
    /// carries the request-start `created` (OpenAI contract — one timestamp per
    /// completion), every later chunk is stamped at emission time so per-chunk
    /// `created` deltas reflect real token arrival.
    fn chunk_created(&self) -> u64 {
        if self.sent_role {
            unix_now()
        } else {
            self.created
        }
    }

    fn emit_usage_chunk(&self, out: &mut Vec<String>) {
        if !self.include_usage || self.continuous_usage_stats {
            return;
        }
        let chunk = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk",
            created: self.chunk_created(),
            model: self.model.clone(),
            choices: Vec::new(),
            usage: Some(Usage::with_cache(
                self.prompt_tokens,
                self.cached_tokens,
                self.completion_tokens,
            )),
        };
        if let Ok(s) = serde_json::to_string(&chunk) {
            out.push(s);
        }
    }

    fn flush_truncated(&mut self, frames: &mut Vec<String>) {
        for ev in self.parser.finish_truncated() {
            self.emit_parsed_event(ev, frames);
        }
        let logprobs = self.take_pending_logprobs();
        let token_ids = self.take_pending_token_ids();
        if self.continuous_usage_stats || logprobs.is_some() || token_ids.is_some() {
            let chunk = ChatCompletionChunk {
                id: self.req_id.clone(),
                object: "chat.completion.chunk",
                created: self.chunk_created(),
                model: self.model.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: self.take_role(),
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    logprobs,
                    token_ids,
                    finish_reason: None,
                }],
                usage: self.usage_if(self.continuous_usage_stats),
            };
            if let Ok(s) = serde_json::to_string(&chunk) {
                frames.push(s);
            }
        }
        self.emit_usage_chunk(frames);
    }

    fn take_pending_logprobs(&mut self) -> Option<Value> {
        if self.pending_logprobs.is_empty() {
            None
        } else {
            let content = std::mem::take(&mut self.pending_logprobs);
            Some(json!({ "content": content }))
        }
    }

    fn take_pending_token_ids(&mut self) -> Option<Vec<i32>> {
        if self.pending_token_ids.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.pending_token_ids))
        }
    }

    fn take_role(&mut self) -> Option<&'static str> {
        if !self.sent_role {
            self.sent_role = true;
            Some("assistant")
        } else {
            None
        }
    }

    fn emit_parsed_event(&mut self, ev: ParsedEvent, out: &mut Vec<String>) {
        // Snapshot the emission timestamp BEFORE the delta construction below
        // consumes the first-chunk role marker (take_role() flips `sent_role`).
        let created = self.chunk_created();
        let delta = match ev {
            ParsedEvent::Reasoning(r) => ChatDelta {
                role: self.take_role(),
                content: None,
                reasoning_content: Some(r),
                tool_calls: None,
            },
            ParsedEvent::Content(c) => ChatDelta {
                role: self.take_role(),
                content: Some(c),
                reasoning_content: None,
                tool_calls: None,
            },
            ParsedEvent::ToolStart { index, id, name } => {
                self.saw_tool_call = true;
                ChatDelta {
                    role: self.take_role(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAiToolCallDelta {
                        index,
                        id: Some(id),
                        kind: Some("function"),
                        function: OpenAiFunctionCallDelta {
                            name: Some(name),
                            arguments: Some(String::new()),
                        },
                    }]),
                }
            }
            ParsedEvent::ToolArgsDelta { index, delta } => {
                self.saw_tool_call = true;
                ChatDelta {
                    role: self.take_role(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAiToolCallDelta {
                        index,
                        id: None,
                        kind: None,
                        function: OpenAiFunctionCallDelta {
                            name: None,
                            arguments: Some(delta),
                        },
                    }]),
                }
            }
            ParsedEvent::ToolComplete { .. } => return,
        };

        let logprobs = self.take_pending_logprobs();
        let token_ids = self.take_pending_token_ids();
        let chunk = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: self.model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta,
                logprobs,
                token_ids,
                finish_reason: None,
            }],
            usage: self.usage_if(self.continuous_usage_stats),
        };
        if let Ok(s) = serde_json::to_string(&chunk) {
            out.push(s);
        }
    }

    fn emit_final_chunk(&mut self, finish: FinishReason, out: &mut Vec<String>) {
        let finish_str = if self.saw_tool_call && finish == FinishReason::Stop {
            "tool_calls"
        } else {
            finish.as_openai_str()
        };
        let usage = self.usage_if(self.continuous_usage_stats);
        let logprobs = self.take_pending_logprobs();
        let token_ids = self.take_pending_token_ids();
        let chunk = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk",
            created: self.chunk_created(),
            model: self.model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: self.take_role(),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                logprobs,
                token_ids,
                finish_reason: Some(finish_str),
            }],
            usage,
        };
        if let Ok(s) = serde_json::to_string(&chunk) {
            out.push(s);
        }
        self.emit_usage_chunk(out);
    }
}

pub(crate) struct ChatSseMeta {
    pub(crate) engine: Arc<OnecatEngine>,
    pub(crate) want_logprobs: bool,
    pub(crate) t_submit: Instant,
    pub(crate) prompt_len: usize,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn stream_chat_sse(
    handle: GenerationHandle,
    guard: ActiveRequestGuard,
    driver: ChatSseDriver,
    meta: ChatSseMeta,
) -> Response {
    struct SseChatState {
        handle: GenerationHandle,
        guard: ActiveRequestGuard,
        driver: ChatSseDriver,
        engine: Arc<OnecatEngine>,
        want_logprobs: bool,
        pending: VecDeque<Event>,
        t_submit: Instant,
        deadline: tokio::time::Instant,
        first_tok_t: Option<Instant>,
        last_tok_t: Option<Instant>,
        sent_done: bool,
        completion_tokens: usize,
        prompt_tokens: usize,
        span: ActiveRequestSpan,
    }

    let init = SseChatState {
        handle,
        guard,
        driver,
        engine: meta.engine,
        want_logprobs: meta.want_logprobs,
        pending: VecDeque::new(),
        t_submit: meta.t_submit,
        deadline: tokio::time::Instant::now() + meta.request_timeout,
        first_tok_t: None,
        last_tok_t: None,
        sent_done: false,
        completion_tokens: 0,
        prompt_tokens: meta.prompt_len,
        span: meta.span,
    };

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.sent_done {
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
                    let lp = st
                        .want_logprobs
                        .then(|| format_chat_token_logprob(&st.engine, &tok))
                        .flatten();
                    for payload in st.driver.push_token_with_stop(
                        &tok.text_delta,
                        tok.finish_reason,
                        tok.matched_stop.as_deref(),
                        tok.prompt_tokens,
                        tok.cached_tokens,
                        tok.completion_tokens,
                        lp,
                        Some(tok.token_id),
                    ) {
                        st.pending.push_back(Event::default().data(payload));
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
                        st.pending.push_back(Event::default().data("[DONE]"));
                        st.sent_done = true;
                    }
                }
                Ok(None) => {
                    for payload in st.driver.finish_eof() {
                        st.pending.push_back(Event::default().data(payload));
                    }
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.sent_done = true;
                }
                Err(_) => {
                    st.handle.cancel();
                    for payload in st
                        .driver
                        .finish_error("timeout_error", "request exceeded configured timeout")
                    {
                        st.pending.push_back(Event::default().data(payload));
                    }
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.sent_done = true;
                }
            }
        }
    });

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

#[cfg(test)]
#[path = "openai_stream_tests.rs"]
mod tests;
