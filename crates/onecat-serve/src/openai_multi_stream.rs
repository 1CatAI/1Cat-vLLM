// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — OpenAI n > 1 multi-choice SSE fan-in streaming with immediate disconnect cancel.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine, TokenOutput};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use crate::metrics::{ActiveRequestGuard, ServeMetrics};
use crate::openai_stream::ChatSseDriver;
use crate::openai_types::{
    ChatCompletionChunk, CompletionChoice, CompletionResponse, Usage, format_chat_token_logprob,
    format_completion_top_logprobs_with,
};
use crate::otel::ActiveRequestSpan;
use crate::parsers::{OutputStreamParser, ParserFamily, ToolParamSchemaIndex};

/// Tracks per-token character offsets for `/v1/completions` logprobs independently of
/// stop-string holdback and truncation in `TokenOutput.text_delta`.
#[derive(Debug, Default)]
pub(crate) struct CompletionOffsetTracker {
    text_offset: usize,
    pending_utf8_ids: Vec<i32>,
}

impl CompletionOffsetTracker {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_initial_offset(text_offset: usize) -> Self {
        Self {
            text_offset,
            pending_utf8_ids: Vec::new(),
        }
    }

    pub(crate) fn next_token_label_and_offset(
        &mut self,
        tok: &TokenOutput,
        mut decode_raw: impl FnMut(i32) -> String,
        mut decode_slice: impl FnMut(&[i32]) -> String,
    ) -> (String, usize) {
        let offset = self.text_offset;
        if tok.token_id < 0 {
            let label = tok.text_delta.clone();
            self.text_offset += label.chars().count();
            return (label, offset);
        }
        let label = decode_raw(tok.token_id);
        let advance = if !self.pending_utf8_ids.is_empty() || label.contains('\u{FFFD}') {
            self.pending_utf8_ids.push(tok.token_id);
            let combined = decode_slice(&self.pending_utf8_ids);
            if !combined.ends_with('\u{FFFD}')
                || tok.finish_reason.is_some()
                || self.pending_utf8_ids.len() >= 4
            {
                self.pending_utf8_ids.clear();
                combined.chars().count()
            } else {
                0
            }
        } else {
            label.chars().count()
        };
        self.text_offset += advance;
        (label, offset)
    }
}

pub(crate) fn format_completion_token_logprob_tracked_with(
    tok: &TokenOutput,
    tracker: &mut CompletionOffsetTracker,
    mut decode_raw: impl FnMut(i32) -> String,
    decode_slice: impl FnMut(&[i32]) -> String,
) -> Option<Value> {
    let lp = tok.logprob_info.as_ref()?;
    let (token_str, text_offset) =
        tracker.next_token_label_and_offset(tok, &mut decode_raw, decode_slice);
    let top_map = format_completion_top_logprobs_with(lp, decode_raw);
    Some(json!({
        "text_offset": [text_offset],
        "tokens": [token_str],
        "token_logprobs": [lp.logprob],
        "top_logprobs": [Value::Object(top_map)],
    }))
}

pub(crate) fn format_completion_token_logprob_tracked(
    engine: &OnecatEngine,
    tok: &TokenOutput,
    tracker: &mut CompletionOffsetTracker,
) -> Option<Value> {
    format_completion_token_logprob_tracked_with(
        tok,
        tracker,
        |tid| engine.decode_raw(&[tid]).unwrap_or_default(),
        |ids| engine.decode(ids).unwrap_or_default(),
    )
}

/// RAII broadcast guard held by the SSE stream; dropping it on client disconnect wakes every
/// spawned `n > 1` choice task immediately so all remaining `GenerationHandle`s cancel at once.
pub(crate) struct MultiSseCancelGuard(pub(crate) watch::Sender<bool>);

impl Drop for MultiSseCancelGuard {
    fn drop(&mut self) {
        let _ = self.0.send(true);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MultiChoiceError {
    pub(crate) err_type: &'static str,
    pub(crate) message: &'static str,
}

impl MultiChoiceError {
    pub(crate) const TIMEOUT: Self = Self {
        err_type: "timeout_error",
        message: "request exceeded configured timeout",
    };

    pub(crate) const STREAM_EOF: Self = Self {
        err_type: "stream_eof",
        message: "generation stream ended unexpectedly before completion",
    };

    pub(crate) fn from_finish_reason(reason: FinishReason) -> Option<Self> {
        crate::openai::openai_prompt::finish_reason_error_spec(reason)
            .map(|(_, err_type, message)| Self { err_type, message })
    }
}

pub(crate) enum MultiSseMsg {
    Payload(String),
    Done {
        choice_idx: usize,
        prompt_idx: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        error: Option<MultiChoiceError>,
    },
}

fn build_multi_error_payload(failed: &mut Vec<(usize, MultiChoiceError)>) -> Option<String> {
    if failed.is_empty() {
        return None;
    }
    failed.sort_unstable_by_key(|(idx, _)| *idx);
    failed.dedup_by_key(|(idx, _)| *idx);
    let failed_indices: Vec<usize> = failed.iter().map(|(idx, _)| *idx).collect();
    let primary = failed
        .iter()
        .find(|(_, e)| e.err_type == MultiChoiceError::TIMEOUT.err_type)
        .or_else(|| failed.first())
        .map(|(_, e)| *e)?;
    serde_json::to_string(&json!({
        "error": {
            "type": primary.err_type,
            "message": primary.message,
            "failed_indices": failed_indices,
        }
    }))
    .ok()
}

pub(crate) struct MultiUsageMeta {
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) is_completion: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unfold_multi_sse(
    rx: mpsc::UnboundedReceiver<MultiSseMsg>,
    cancel_guard: MultiSseCancelGuard,
    guard: ActiveRequestGuard,
    prompt_len: usize,
    prompt_count: usize,
    t_submit: Instant,
    span: ActiveRequestSpan,
    usage_meta: Option<MultiUsageMeta>,
) -> Response {
    struct State {
        rx: mpsc::UnboundedReceiver<MultiSseMsg>,
        _cancel_guard: MultiSseCancelGuard,
        guard: ActiveRequestGuard,
        prompt_len: usize,
        cached_by_prompt: Vec<Option<usize>>,
        t_submit: Instant,
        last_payload_t: Option<Instant>,
        span: ActiveRequestSpan,
        usage_meta: Option<MultiUsageMeta>,
        total_completion: usize,
        failed_choices: Vec<(usize, MultiChoiceError)>,
        pending_tail: VecDeque<Event>,
        finished: bool,
    }
    let init = State {
        rx,
        _cancel_guard: cancel_guard,
        guard,
        prompt_len,
        cached_by_prompt: vec![None; prompt_count.max(1)],
        t_submit,
        last_payload_t: None,
        span,
        usage_meta,
        total_completion: 0,
        failed_choices: Vec::new(),
        pending_tail: VecDeque::new(),
        finished: false,
    };
    let sse = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.pending_tail.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.finished {
                return None;
            }
            match st.rx.recv().await {
                Some(MultiSseMsg::Payload(p)) => {
                    let now = Instant::now();
                    match st.last_payload_t {
                        None => st.span.record_prefill(now.duration_since(st.t_submit)),
                        Some(prev) => st.span.record_decode(now.duration_since(prev)),
                    }
                    st.last_payload_t = Some(now);
                    return Some((Ok::<Event, Infallible>(Event::default().data(p)), st));
                }
                Some(MultiSseMsg::Done {
                    choice_idx,
                    prompt_idx,
                    completion_tokens,
                    cached_tokens,
                    error,
                }) => {
                    st.total_completion += completion_tokens;
                    if let Some(slot) = st.cached_by_prompt.get_mut(prompt_idx)
                        && (error.is_none() || completion_tokens > 0 || cached_tokens > 0)
                    {
                        *slot = Some(slot.map_or(cached_tokens, |prev| prev.min(cached_tokens)));
                    }
                    if let Some(err) = error {
                        st.failed_choices.push((choice_idx, err));
                    }
                    st.span.record_tokens(st.prompt_len, st.total_completion);
                }
                None => {
                    st.span.record_tokens(st.prompt_len, st.total_completion);
                    st.guard
                        .metrics()
                        .record_tokens(st.prompt_len, st.total_completion);
                    if st.failed_choices.is_empty() {
                        st.guard.mark_ok();
                    } else {
                        st.guard.mark_err();
                    }
                    if let Some(ref u) = st.usage_meta {
                        let total_cached = st
                            .cached_by_prompt
                            .iter()
                            .copied()
                            .flatten()
                            .sum::<usize>()
                            .min(st.prompt_len);
                        let usage =
                            Usage::with_cache(st.prompt_len, total_cached, st.total_completion);
                        let serialized = if u.is_completion {
                            serde_json::to_string(&CompletionResponse {
                                id: u.req_id.clone(),
                                object: "text_completion",
                                created: u.created,
                                model: u.model.clone(),
                                choices: Vec::new(),
                                usage: Some(usage),
                            })
                        } else {
                            serde_json::to_string(&ChatCompletionChunk {
                                id: u.req_id.clone(),
                                object: "chat.completion.chunk",
                                created: u.created,
                                model: u.model.clone(),
                                choices: Vec::new(),
                                usage: Some(usage),
                                metrics: None,
                            })
                        };
                        if let Ok(p) = serialized {
                            st.pending_tail.push_back(Event::default().data(p));
                        }
                    }
                    if let Some(err_payload) = build_multi_error_payload(&mut st.failed_choices) {
                        st.pending_tail
                            .push_back(Event::default().data(err_payload));
                    }
                    st.pending_tail.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
            }
        }
    });
    Sse::new(sse)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

pub(crate) struct MultiChatMeta {
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) include_usage: bool,
    pub(crate) prompt_len: usize,
    pub(crate) parser_family: ParserFamily,
    pub(crate) implicit_thinking: bool,
    pub(crate) parse_reasoning: bool,
    pub(crate) parse_tools: bool,
    pub(crate) tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
    pub(crate) want_logprobs: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) t_submit: Instant,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn reindex_sse_chunk(payload: String, choice_idx: usize) -> String {
    if choice_idx == 0 {
        return payload;
    }
    if let Ok(mut val) = serde_json::from_str::<Value>(&payload)
        && let Some(first) = val
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.first_mut())
        && let Some(obj) = first.as_object_mut()
    {
        obj.insert("index".to_string(), Value::from(choice_idx));
        if let Ok(s) = serde_json::to_string(&val) {
            return s;
        }
    }
    payload
}

pub(crate) fn stream_multi_chat_sse(
    handles: Vec<GenerationHandle>,
    guard: ActiveRequestGuard,
    engine: Arc<OnecatEngine>,
    metrics: Arc<ServeMetrics>,
    meta: MultiChatMeta,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, cancel_rx_root) = watch::channel(false);
    let deadline = tokio::time::Instant::now() + meta.request_timeout;
    for (choice_idx, mut handle) in handles.into_iter().enumerate() {
        let tx_c = tx.clone();
        let mut cancel_rx = cancel_rx_root.clone();
        let engine_c = Arc::clone(&engine);
        let metrics_c = Arc::clone(&metrics);
        let t_submit = meta.t_submit;
        let want_logprobs = meta.want_logprobs;
        let mut driver = ChatSseDriver::new(
            meta.req_id.clone(),
            meta.model.clone(),
            meta.created,
            false,
            meta.prompt_len,
            OutputStreamParser::with_tool_schemas(
                meta.parser_family,
                meta.implicit_thinking,
                meta.parse_reasoning,
                meta.parse_tools,
                meta.tool_schemas.clone(),
            ),
        )
        .with_return_token_ids(meta.return_token_ids);
        tokio::spawn(async move {
            let mut last_tok_t: Option<Instant> = None;
            let mut completion_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut error: Option<MultiChoiceError> = None;
            let sleep = tokio::time::sleep_until(deadline);
            tokio::pin!(sleep);
            loop {
                let step = tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|&c| c) => {
                        handle.cancel();
                        return;
                    }
                    _ = &mut sleep => Err(()),
                    res = handle.next_token() => Ok(res),
                };
                match step {
                    Ok(Some(tok)) => {
                        let now = Instant::now();
                        match last_tok_t {
                            None => metrics_c.observe_ttft(now.duration_since(t_submit)),
                            Some(prev) => metrics_c.observe_tpot(now.duration_since(prev)),
                        }
                        last_tok_t = Some(now);
                        completion_tokens = tok.completion_tokens;
                        cached_tokens = cached_tokens.max(tok.cached_tokens);
                        let is_end = tok.finish_reason.is_some();
                        if let Some(err) = tok
                            .finish_reason
                            .and_then(MultiChoiceError::from_finish_reason)
                        {
                            error = Some(err);
                            for p in driver.finish_truncated_frames() {
                                if tx_c
                                    .send(MultiSseMsg::Payload(reindex_sse_chunk(p, choice_idx)))
                                    .is_err()
                                {
                                    return;
                                }
                            }
                            break;
                        }
                        let lp = want_logprobs
                            .then(|| format_chat_token_logprob(&engine_c, &tok))
                            .flatten();
                        for p in driver.push_token_with_stop(
                            &tok.text_delta,
                            tok.finish_reason,
                            tok.matched_stop.as_deref(),
                            tok.prompt_tokens,
                            tok.cached_tokens,
                            tok.completion_tokens,
                            lp,
                            Some(tok.token_id),
                        ) {
                            if tx_c
                                .send(MultiSseMsg::Payload(reindex_sse_chunk(p, choice_idx)))
                                .is_err()
                            {
                                handle.cancel();
                                return;
                            }
                        }
                        if is_end {
                            break;
                        }
                    }
                    Ok(None) => {
                        error = Some(MultiChoiceError::STREAM_EOF);
                        for p in driver.finish_truncated_frames() {
                            if tx_c
                                .send(MultiSseMsg::Payload(reindex_sse_chunk(p, choice_idx)))
                                .is_err()
                            {
                                return;
                            }
                        }
                        break;
                    }
                    Err(()) => {
                        handle.cancel();
                        error = Some(MultiChoiceError::TIMEOUT);
                        for p in driver.finish_truncated_frames() {
                            if tx_c
                                .send(MultiSseMsg::Payload(reindex_sse_chunk(p, choice_idx)))
                                .is_err()
                            {
                                return;
                            }
                        }
                        break;
                    }
                }
            }
            let _ = tx_c.send(MultiSseMsg::Done {
                choice_idx,
                prompt_idx: 0,
                completion_tokens,
                cached_tokens,
                error,
            });
        });
    }
    drop(tx);
    let usage_meta = meta.include_usage.then_some(MultiUsageMeta {
        req_id: meta.req_id,
        model: meta.model,
        created: meta.created,
        is_completion: false,
    });
    unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        meta.prompt_len,
        1,
        meta.t_submit,
        meta.span,
        usage_meta,
    )
}

pub(crate) struct MultiCompletionMeta {
    pub(crate) engine: Arc<OnecatEngine>,
    pub(crate) req_id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
    pub(crate) include_usage: bool,
    pub(crate) prompt_len: usize,
    pub(crate) prompt_count: usize,
    pub(crate) n_per_prompt: usize,
    pub(crate) want_logprobs: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) echo_prefixes: Vec<String>,
    pub(crate) t_submit: Instant,
    pub(crate) request_timeout: Duration,
    pub(crate) span: ActiveRequestSpan,
}

pub(crate) fn stream_multi_completion_sse(
    handles: Vec<GenerationHandle>,
    guard: ActiveRequestGuard,
    metrics: Arc<ServeMetrics>,
    meta: MultiCompletionMeta,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, cancel_rx_root) = watch::channel(false);
    let deadline = tokio::time::Instant::now() + meta.request_timeout;
    let n_per = meta.n_per_prompt.max(1);
    for (choice_idx, mut handle) in handles.into_iter().enumerate() {
        let prompt_idx = choice_idx / n_per;
        let tx_c = tx.clone();
        let mut cancel_rx = cancel_rx_root.clone();
        let engine_c = Arc::clone(&meta.engine);
        let metrics_c = Arc::clone(&metrics);
        let req_id_c = meta.req_id.clone();
        let model_c = meta.model.clone();
        let created = meta.created;
        let want_logprobs = meta.want_logprobs;
        let return_token_ids = meta.return_token_ids;
        let echo_prefix = meta
            .echo_prefixes
            .get(prompt_idx)
            .cloned()
            .filter(|s| !s.is_empty());
        let initial_offset = echo_prefix.as_deref().map_or(0, |s| s.chars().count());
        let t_submit = meta.t_submit;
        tokio::spawn(async move {
            let mut last_tok_t: Option<Instant> = None;
            let mut pending_echo = echo_prefix;
            let mut offset_tracker = CompletionOffsetTracker::with_initial_offset(initial_offset);
            let mut completion_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut error: Option<MultiChoiceError> = None;
            let sleep = tokio::time::sleep_until(deadline);
            tokio::pin!(sleep);
            loop {
                let step = tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|&c| c) => {
                        handle.cancel();
                        return;
                    }
                    _ = &mut sleep => Err(()),
                    res = handle.next_token() => Ok(res),
                };
                match step {
                    Ok(Some(tok)) => {
                        let now = Instant::now();
                        match last_tok_t {
                            None => metrics_c.observe_ttft(now.duration_since(t_submit)),
                            Some(prev) => metrics_c.observe_tpot(now.duration_since(prev)),
                        }
                        last_tok_t = Some(now);
                        completion_tokens = tok.completion_tokens;
                        cached_tokens = cached_tokens.max(tok.cached_tokens);
                        if let Some(err) = tok
                            .finish_reason
                            .and_then(MultiChoiceError::from_finish_reason)
                        {
                            error = Some(err);
                            break;
                        }
                        if let Some(prefix) = pending_echo.take() {
                            let echo_chunk = CompletionResponse {
                                id: req_id_c.clone(),
                                object: "text_completion",
                                created,
                                model: model_c.clone(),
                                choices: vec![CompletionChoice {
                                    text: prefix,
                                    index: choice_idx,
                                    logprobs: None,
                                    token_ids: None,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(p) = serde_json::to_string(&echo_chunk)
                                && tx_c.send(MultiSseMsg::Payload(p)).is_err()
                            {
                                handle.cancel();
                                return;
                            }
                        }
                        let finish_str = tok.finish_reason.map(FinishReason::as_openai_str);
                        let logprobs = want_logprobs
                            .then(|| {
                                format_completion_token_logprob_tracked(
                                    &engine_c,
                                    &tok,
                                    &mut offset_tracker,
                                )
                            })
                            .flatten();
                        let token_ids =
                            (return_token_ids && tok.token_id >= 0).then(|| vec![tok.token_id]);
                        let chunk = CompletionResponse {
                            id: req_id_c.clone(),
                            object: "text_completion",
                            created,
                            model: model_c.clone(),
                            choices: vec![CompletionChoice {
                                text: tok.text_delta,
                                index: choice_idx,
                                logprobs,
                                token_ids,
                                finish_reason: finish_str,
                            }],
                            usage: None,
                        };
                        if let Ok(p) = serde_json::to_string(&chunk)
                            && tx_c.send(MultiSseMsg::Payload(p)).is_err()
                        {
                            handle.cancel();
                            return;
                        }
                        if finish_str.is_some() {
                            break;
                        }
                    }
                    Ok(None) => {
                        error = Some(MultiChoiceError::STREAM_EOF);
                        break;
                    }
                    Err(()) => {
                        handle.cancel();
                        error = Some(MultiChoiceError::TIMEOUT);
                        break;
                    }
                }
            }
            let _ = tx_c.send(MultiSseMsg::Done {
                choice_idx,
                prompt_idx,
                completion_tokens,
                cached_tokens,
                error,
            });
        });
    }
    drop(tx);
    let usage_meta = meta.include_usage.then_some(MultiUsageMeta {
        req_id: meta.req_id,
        model: meta.model,
        created: meta.created,
        is_completion: true,
    });
    unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        meta.prompt_len,
        meta.prompt_count,
        meta.t_submit,
        meta.span,
        usage_meta,
    )
}

#[cfg(test)]
#[path = "openai_multi_stream_tests.rs"]
mod tests;
