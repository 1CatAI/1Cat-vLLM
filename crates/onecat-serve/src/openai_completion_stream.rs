// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Single-choice OpenAI `/v1/completions` SSE streaming driver with `echo`.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine};
use serde_json::json;

use crate::metrics::ActiveRequestGuard;
use crate::openai::openai_prompt::{KV_CAPACITY_ERR_MSG, KV_CAPACITY_ERR_TYPE};
use crate::openai_multi_stream::{
    CompletionOffsetTracker, format_completion_token_logprob_tracked,
};
use crate::openai_types::{CompletionChoice, CompletionResponse, Usage};
use crate::otel::ActiveRequestSpan;

pub(crate) struct CompletionSseMeta {
    pub(crate) engine: Arc<OnecatEngine>,
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) include_usage: bool,
    pub(crate) continuous_usage_stats: bool,
    pub(crate) want_logprobs: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) echo_prefix: Option<String>,
    pub(crate) t_submit: Instant,
    pub(crate) prompt_len: usize,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn stream_completion_sse(
    handle: GenerationHandle,
    guard: ActiveRequestGuard,
    meta: CompletionSseMeta,
) -> Response {
    let CompletionSseMeta {
        engine,
        req_id,
        model,
        created,
        include_usage,
        continuous_usage_stats,
        want_logprobs,
        return_token_ids,
        echo_prefix,
        t_submit,
        prompt_len,
        request_timeout,
        span,
    } = meta;
    let initial_offset = echo_prefix.as_deref().map_or(0, |s| s.chars().count());
    struct SseCompState {
        handle: GenerationHandle,
        engine: Arc<OnecatEngine>,
        guard: ActiveRequestGuard,
        req_id: String,
        model: String,
        created: u64,
        include_usage: bool,
        continuous_usage_stats: bool,
        want_logprobs: bool,
        return_token_ids: bool,
        pending_echo: Option<String>,
        offset_tracker: CompletionOffsetTracker,
        pending: VecDeque<Event>,
        t_submit: Instant,
        deadline: tokio::time::Instant,
        first_tok_t: Option<Instant>,
        last_tok_t: Option<Instant>,
        sent_done: bool,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        span: ActiveRequestSpan,
    }

    let init = SseCompState {
        handle,
        engine,
        guard,
        req_id,
        model,
        created,
        include_usage,
        continuous_usage_stats,
        want_logprobs,
        return_token_ids,
        pending_echo: echo_prefix.filter(|s| !s.is_empty()),
        offset_tracker: CompletionOffsetTracker::with_initial_offset(initial_offset),
        pending: VecDeque::new(),
        t_submit,
        deadline: tokio::time::Instant::now() + request_timeout,
        first_tok_t: None,
        last_tok_t: None,
        sent_done: false,
        prompt_tokens: prompt_len,
        cached_tokens: 0,
        completion_tokens: 0,
        span,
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
                    st.cached_tokens = st.cached_tokens.max(tok.cached_tokens);
                    st.completion_tokens = tok.completion_tokens;
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);

                    if tok
                        .finish_reason
                        .is_some_and(FinishReason::is_capacity_error)
                    {
                        st.guard
                            .metrics()
                            .record_tokens(st.prompt_tokens, st.completion_tokens);
                        st.guard.mark_err();
                        let err = json!({"error":{"type":KV_CAPACITY_ERR_TYPE,"message":KV_CAPACITY_ERR_MSG}}).to_string();
                        st.pending.push_back(Event::default().data(err));
                        st.pending.push_back(Event::default().data("[DONE]"));
                        st.sent_done = true;
                        continue;
                    }
                    if let Some(prefix) = st.pending_echo.take() {
                        let echo_chunk = CompletionResponse {
                            id: st.req_id.clone(),
                            object: "text_completion",
                            created: st.created,
                            model: st.model.clone(),
                            choices: vec![CompletionChoice {
                                text: prefix,
                                index: 0,
                                logprobs: None,
                                token_ids: None,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if let Ok(payload) = serde_json::to_string(&echo_chunk) {
                            st.pending.push_back(Event::default().data(payload));
                        }
                    }
                    let finish_str = tok.finish_reason.map(FinishReason::as_openai_str);
                    let logprobs = st
                        .want_logprobs
                        .then(|| {
                            format_completion_token_logprob_tracked(
                                &st.engine,
                                &tok,
                                &mut st.offset_tracker,
                            )
                        })
                        .flatten();
                    let token_ids =
                        (st.return_token_ids && tok.token_id >= 0).then(|| vec![tok.token_id]);
                    let chunk = CompletionResponse {
                        id: st.req_id.clone(),
                        object: "text_completion",
                        created: st.created,
                        model: st.model.clone(),
                        choices: vec![CompletionChoice {
                            text: tok.text_delta,
                            index: 0,
                            logprobs,
                            token_ids,
                            finish_reason: finish_str,
                        }],
                        usage: st.continuous_usage_stats.then(|| {
                            Usage::with_cache(
                                st.prompt_tokens,
                                st.cached_tokens,
                                st.completion_tokens,
                            )
                        }),
                    };
                    if let Ok(payload) = serde_json::to_string(&chunk) {
                        st.pending.push_back(Event::default().data(payload));
                    }
                    if finish_str.is_some() {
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
                        st.guard.mark_ok();
                        if st.include_usage && !st.continuous_usage_stats {
                            let usage_chunk = CompletionResponse {
                                id: st.req_id.clone(),
                                object: "text_completion",
                                created: st.created,
                                model: st.model.clone(),
                                choices: Vec::new(),
                                usage: Some(Usage::with_cache(
                                    st.prompt_tokens,
                                    st.cached_tokens,
                                    st.completion_tokens,
                                )),
                            };
                            if let Ok(payload) = serde_json::to_string(&usage_chunk) {
                                st.pending.push_back(Event::default().data(payload));
                            }
                        }
                        st.pending.push_back(Event::default().data("[DONE]"));
                        st.sent_done = true;
                    }
                }
                Ok(None) => {
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    let err = json!({
                        "error": {
                            "type": "stream_eof",
                            "message": "generation stream ended unexpectedly before completion"
                        }
                    })
                    .to_string();
                    st.pending.push_back(Event::default().data(err));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.sent_done = true;
                }
                Err(_) => {
                    st.handle.cancel();
                    st.span
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_tokens, st.completion_tokens);
                    st.guard.mark_err();
                    let err = json!({
                        "error": {
                            "type": "timeout_error",
                            "message": "request exceeded configured timeout"
                        }
                    })
                    .to_string();
                    st.pending.push_back(Event::default().data(err));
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
