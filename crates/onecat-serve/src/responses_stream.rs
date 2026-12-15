// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — OpenAI Responses API (/v1/responses) SSE state machine & streaming adapter.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::{Duration, Instant};

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream;
use onecat_engine::{FinishReason, GenerationHandle};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::chat_template::TemplateMessage;
use crate::grammar::{StructuredConstraint, validate_json_response};
use crate::metrics::ActiveRequestGuard;
use crate::otel::ActiveRequestSpan;
use crate::parsers::{OutputStreamParser, ParsedEvent};
use crate::responses::responses_store::{
    ResponseStoreCommit, ResponsesStore, assistant_message_from_output_items,
    global_responses_store,
};
use crate::responses::{ResponseUsage, ResponsesResponse};

enum ActiveResponseItem {
    None,
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
    FunctionCall {
        item_id: String,
        call_id: String,
        name: String,
        output_index: usize,
        arguments: String,
    },
}

pub(crate) struct PendingResponseTerminal {
    incomplete_reason: Option<&'static str>,
}

/// Pure SSE state machine for `/v1/responses` (unit-testable without GPU).
pub struct ResponsesStreamDriver {
    resp_id: String,
    previous_response_id: Option<String>,
    model: String,
    created_at: u64,
    store: bool,
    parser: OutputStreamParser,
    seq: usize,
    next_output_index: usize,
    active: ActiveResponseItem,
    completed_items: Vec<Value>,
    full_output_text: String,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    strict_constraint: Option<StructuredConstraint>,
    matched_stop: Option<String>,
    started: bool,
    finished: bool,
}

impl ResponsesStreamDriver {
    pub fn new(
        resp_id: String,
        model: String,
        created_at: u64,
        input_tokens: usize,
        parser: OutputStreamParser,
    ) -> Self {
        Self {
            resp_id,
            previous_response_id: None,
            model,
            created_at,
            store: true,
            parser,
            seq: 0,
            next_output_index: 0,
            active: ActiveResponseItem::None,
            completed_items: Vec::new(),
            full_output_text: String::new(),
            input_tokens,
            cached_tokens: 0,
            output_tokens: 0,
            strict_constraint: None,
            matched_stop: None,
            started: false,
            finished: false,
        }
    }

    pub fn with_previous_response_id(mut self, previous_response_id: Option<String>) -> Self {
        self.previous_response_id = previous_response_id;
        self
    }

    pub fn with_store(mut self, store: bool) -> Self {
        self.store = store;
        self
    }

    pub fn with_strict_constraint(mut self, constraint: Option<StructuredConstraint>) -> Self {
        self.strict_constraint = constraint.filter(StructuredConstraint::is_strict);
        self
    }

    pub(crate) fn to_assistant_message(&self) -> TemplateMessage {
        assistant_message_from_output_items(&self.completed_items)
    }

    pub fn ensure_started(&mut self) -> Vec<(&'static str, String)> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let base_resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "store": self.store,
            "model": self.model,
            "output": [],
            "output_text": ""
        });
        let mut out = Vec::with_capacity(2);
        // SDKs validate the response metadata on both lifecycle events.
        for kind in ["response.created", "response.in_progress"] {
            self.push_ev(&mut out, kind, json!({ "response": base_resp }));
        }
        out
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

    pub(crate) fn push_delta_only(
        &mut self,
        text_delta: &str,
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
            self.handle_parsed_event(ev, &mut out);
        }
        out
    }

    pub(crate) fn finish_items(
        &mut self,
        finish: FinishReason,
    ) -> (Vec<(&'static str, String)>, PendingResponseTerminal) {
        let mut out = self.ensure_started();
        for ev in self
            .parser
            .finish_with_stop(finish, self.matched_stop.as_deref())
        {
            self.handle_parsed_event(ev, &mut out);
        }
        let stop_truncated_strict = self.matched_stop.is_some()
            && self
                .strict_constraint
                .as_ref()
                .is_some_and(|c| validate_json_response(c, &self.full_output_text).is_err());
        let stop_truncated = self.parser.had_truncated_tool_call() || stop_truncated_strict;
        let incomplete_reason = if finish == FinishReason::Length {
            Some("max_output_tokens")
        } else if stop_truncated {
            Some("stop_sequence")
        } else {
            None
        };
        let close_status = if incomplete_reason.is_some() {
            "incomplete"
        } else {
            "completed"
        };
        self.close_active(close_status, &mut out);
        (out, PendingResponseTerminal { incomplete_reason })
    }

    pub(crate) fn emit_terminal(
        &mut self,
        pending: PendingResponseTerminal,
    ) -> Vec<(&'static str, String)> {
        let mut out = Vec::with_capacity(1);
        if self.finished {
            return out;
        }
        let (status, incomplete_details, event_name) = match pending.incomplete_reason {
            Some(reason) => (
                "incomplete",
                Some(json!({ "reason": reason })),
                "response.incomplete",
            ),
            None => ("completed", None, "response.completed"),
        };
        let resp = ResponsesResponse {
            id: self.resp_id.clone(),
            object: "response",
            created_at: self.created_at,
            status,
            store: self.store,
            incomplete_details,
            previous_response_id: self.previous_response_id.clone(),
            model: self.model.clone(),
            output: self.completed_items.clone(),
            output_text: self.full_output_text.clone(),
            usage: ResponseUsage::with_cache(
                self.input_tokens,
                self.cached_tokens,
                self.output_tokens,
            ),
        };
        self.push_ev(&mut out, event_name, json!({ "response": resp }));
        self.finished = true;
        out
    }

    pub(crate) fn emit_failed_after_items(
        &mut self,
        code: &str,
        message: &str,
    ) -> Vec<(&'static str, String)> {
        let mut out = Vec::with_capacity(1);
        if self.finished {
            return out;
        }
        self.push_failed_event(code, message, &mut out);
        self.finished = true;
        out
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
        let mut out = self.push_delta_only(
            text_delta,
            matched_stop,
            input_tokens,
            cached_tokens,
            output_tokens,
        );
        if let Some(fr) = finish_reason {
            let (item_evs, pending) = self.finish_items(fr);
            out.extend(item_evs);
            out.extend(self.emit_terminal(pending));
        }
        out
    }

    pub fn finish_eof(&mut self) -> Vec<(&'static str, String)> {
        self.finish_error(
            "stream_eof",
            "generation stream ended unexpectedly before completion",
        )
    }

    pub fn finish_error(&mut self, code: &str, message: &str) -> Vec<(&'static str, String)> {
        let mut out = self.ensure_started();
        if !self.finished {
            for ev in self.parser.finish_truncated() {
                self.handle_parsed_event(ev, &mut out);
            }
            self.close_active("incomplete", &mut out);
            self.push_failed_event(code, message, &mut out);
            self.finished = true;
        }
        out
    }

    fn push_failed_event(
        &mut self,
        code: &str,
        message: &str,
        out: &mut Vec<(&'static str, String)>,
    ) {
        let mut resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "failed",
            "store": false,
            "model": self.model,
            "error": { "code": code, "message": message },
            "output": self.completed_items,
            "output_text": self.full_output_text,
            "usage": ResponseUsage::with_cache(
                self.input_tokens,
                self.cached_tokens,
                self.output_tokens,
            ),
        });
        if let Some(ref prev_id) = self.previous_response_id
            && let Some(map) = resp.as_object_mut()
        {
            map.insert(
                "previous_response_id".to_string(),
                Value::String(prev_id.clone()),
            );
        }
        self.push_ev(out, "response.failed", json!({ "response": resp }));
    }

    fn push_ev(
        &mut self,
        out: &mut Vec<(&'static str, String)>,
        kind: &'static str,
        mut body: Value,
    ) {
        if let Some(map) = body.as_object_mut() {
            map.insert("type".to_string(), Value::String(kind.to_string()));
            map.insert("sequence_number".to_string(), json!(self.seq));
        }
        self.seq += 1;
        if let Ok(s) = serde_json::to_string(&body) {
            out.push((kind, s));
        }
    }

    fn close_active(&mut self, item_status: &'static str, out: &mut Vec<(&'static str, String)>) {
        let prev = std::mem::replace(&mut self.active, ActiveResponseItem::None);
        match prev {
            ActiveResponseItem::None => {}
            ActiveResponseItem::Reasoning {
                item_id,
                output_index,
                text,
            } => {
                self.push_ev(
                    out,
                    "response.reasoning_text.done",
                    json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "text": text }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": item_status,
                    "summary": [],
                    "content": [{ "type": "reasoning_text", "text": text }]
                });
                self.completed_items.push(item.clone());
                self.push_ev(
                    out,
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item }),
                );
            }
            ActiveResponseItem::Message {
                item_id,
                output_index,
                text,
            } => {
                self.push_ev(
                    out,
                    "response.output_text.done",
                    json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "text": text }),
                );
                let part = json!({ "type": "output_text", "text": text, "annotations": [] });
                self.push_ev(
                    out,
                    "response.content_part.done",
                    json!({ "item_id": item_id, "output_index": output_index, "content_index": 0, "part": part }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": item_status,
                    "role": "assistant",
                    "content": [part]
                });
                self.completed_items.push(item.clone());
                self.push_ev(
                    out,
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item }),
                );
            }
            ActiveResponseItem::FunctionCall {
                item_id,
                call_id,
                name,
                output_index,
                arguments,
            } => {
                self.push_ev(
                    out,
                    "response.function_call_arguments.done",
                    json!({ "item_id": item_id, "output_index": output_index, "arguments": arguments }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                    "status": item_status
                });
                self.completed_items.push(item.clone());
                self.push_ev(
                    out,
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item }),
                );
            }
        }
    }

    fn handle_parsed_event(&mut self, ev: ParsedEvent, out: &mut Vec<(&'static str, String)>) {
        match ev {
            ParsedEvent::Reasoning(r) => {
                if !matches!(self.active, ActiveResponseItem::Reasoning { .. }) {
                    self.close_active("completed", out);
                    let item_id = format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    self.push_ev(
                        out,
                        "response.output_item.added",
                        json!({
                            "output_index": output_index,
                            "item": { "id": item_id, "type": "reasoning", "status": "in_progress", "summary": [], "content": [] }
                        }),
                    );
                    self.active = ActiveResponseItem::Reasoning {
                        item_id,
                        output_index,
                        text: String::new(),
                    };
                }
                let meta = if let ActiveResponseItem::Reasoning {
                    item_id,
                    output_index,
                    text,
                } = &mut self.active
                {
                    text.push_str(&r);
                    Some((item_id.clone(), *output_index))
                } else {
                    None
                };
                if let Some((id_c, idx_c)) = meta {
                    self.push_ev(
                        out,
                        "response.reasoning_text.delta",
                        json!({ "item_id": id_c, "output_index": idx_c, "content_index": 0, "delta": r }),
                    );
                }
            }
            ParsedEvent::Content(c) => {
                if !matches!(self.active, ActiveResponseItem::Message { .. }) {
                    self.close_active("completed", out);
                    let item_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    self.push_ev(
                        out,
                        "response.output_item.added",
                        json!({
                            "output_index": output_index,
                            "item": { "id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": [] }
                        }),
                    );
                    self.push_ev(
                        out,
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "part": { "type": "output_text", "text": "", "annotations": [] }
                        }),
                    );
                    self.active = ActiveResponseItem::Message {
                        item_id,
                        output_index,
                        text: String::new(),
                    };
                }
                let meta = if let ActiveResponseItem::Message {
                    item_id,
                    output_index,
                    text,
                } = &mut self.active
                {
                    text.push_str(&c);
                    self.full_output_text.push_str(&c);
                    Some((item_id.clone(), *output_index))
                } else {
                    None
                };
                if let Some((id_c, idx_c)) = meta {
                    self.push_ev(
                        out,
                        "response.output_text.delta",
                        json!({ "item_id": id_c, "output_index": idx_c, "content_index": 0, "delta": c }),
                    );
                }
            }
            ParsedEvent::ToolStart { id, name, .. } => {
                self.close_active("completed", out);
                let item_id = format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                self.push_ev(
                    out,
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": { "id": item_id, "type": "function_call", "call_id": id, "name": name, "arguments": "", "status": "in_progress" }
                    }),
                );
                self.active = ActiveResponseItem::FunctionCall {
                    item_id,
                    call_id: id,
                    name,
                    output_index,
                    arguments: String::new(),
                };
            }
            ParsedEvent::ToolArgsDelta { delta, .. } => {
                let meta = if let ActiveResponseItem::FunctionCall {
                    item_id,
                    output_index,
                    arguments,
                    ..
                } = &mut self.active
                {
                    arguments.push_str(&delta);
                    Some((item_id.clone(), *output_index))
                } else {
                    None
                };
                if let Some((id_c, idx_c)) = meta {
                    self.push_ev(
                        out,
                        "response.function_call_arguments.delta",
                        json!({ "item_id": id_c, "output_index": idx_c, "delta": delta }),
                    );
                }
            }
            ParsedEvent::ToolComplete { .. } => {
                if matches!(self.active, ActiveResponseItem::FunctionCall { .. }) {
                    self.close_active("completed", out);
                }
            }
        }
    }
}

/// Finalizes active streaming output items, attempts persistence when `store_commit` is present,
/// and emits the terminal SSE event (`response.completed`/`response.incomplete` on success, or
/// `response.failed` with `code = "response_store_limit_exceeded"` if persistence fails).
/// Returns `(events, ok)` so callers never report `completed` for a silently dropped session.
pub(crate) fn finalize_responses_stream_turn(
    driver: &mut ResponsesStreamDriver,
    finish: FinishReason,
    store_commit: Option<ResponseStoreCommit>,
    store: &ResponsesStore,
) -> (Vec<(&'static str, String)>, bool) {
    if finish.is_capacity_error() {
        let p = crate::openai::openai_prompt::KV_CAPACITY_ERR_TYPE;
        let m = crate::openai::openai_prompt::KV_CAPACITY_ERR_MSG;
        return (driver.finish_error(p, m), false);
    }
    let (mut out, pending) = driver.finish_items(finish);
    if let Some(commit) = store_commit {
        let assistant_msg = driver.to_assistant_message();
        if let Err(err) = commit.commit_into(store, assistant_msg) {
            out.extend(
                driver.emit_failed_after_items("response_store_limit_exceeded", &err.to_string()),
            );
            return (out, false);
        }
    }
    out.extend(driver.emit_terminal(pending));
    (out, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_responses_sse(
    handle: GenerationHandle,
    guard: ActiveRequestGuard,
    mut driver: ResponsesStreamDriver,
    t_submit: Instant,
    prompt_len: usize,
    request_timeout: Duration,
    span: ActiveRequestSpan,
    store_commit: Option<ResponseStoreCommit>,
) -> Response {
    struct SseRespState {
        handle: GenerationHandle,
        guard: ActiveRequestGuard,
        driver: ResponsesStreamDriver,
        pending: VecDeque<Event>,
        t_submit: Instant,
        deadline: tokio::time::Instant,
        first_tok_t: Option<Instant>,
        last_tok_t: Option<Instant>,
        done: bool,
        prompt_tokens: usize,
        completion_tokens: usize,
        span: ActiveRequestSpan,
        store_commit: Option<ResponseStoreCommit>,
    }

    let mut pending = VecDeque::new();
    for (ev_name, data) in driver.ensure_started() {
        pending.push_back(Event::default().event(ev_name).data(data));
    }

    let init = SseRespState {
        handle,
        guard,
        driver,
        pending,
        t_submit,
        deadline: tokio::time::Instant::now() + request_timeout,
        first_tok_t: None,
        last_tok_t: None,
        done: false,
        prompt_tokens: prompt_len,
        completion_tokens: 0,
        span,
        store_commit,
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
                    for (ev_name, data) in st.driver.push_delta_only(
                        &tok.text_delta,
                        tok.matched_stop.as_deref(),
                        tok.prompt_tokens,
                        tok.cached_tokens,
                        tok.completion_tokens,
                    ) {
                        st.pending
                            .push_back(Event::default().event(ev_name).data(data));
                    }
                    if let Some(fr) = tok.finish_reason {
                        let (terminal_evs, ok) = finalize_responses_stream_turn(
                            &mut st.driver,
                            fr,
                            st.store_commit.take(),
                            global_responses_store(),
                        );
                        for (ev_name, data) in terminal_evs {
                            st.pending
                                .push_back(Event::default().event(ev_name).data(data));
                        }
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
                        if ok {
                            st.guard.mark_ok();
                        } else {
                            st.guard.mark_err();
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
#[path = "responses_stream_tests.rs"]
mod tests;
