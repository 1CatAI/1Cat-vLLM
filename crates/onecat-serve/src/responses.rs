// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — OpenAI Responses API (/v1/responses) DTOs & HTTP handler.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::json_extract::ApiJson;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use onecat_engine::{FinishReason, GenerationHandle};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

#[path = "responses_store.rs"]
pub(crate) mod responses_store;

use self::responses_store::{
    ResolvedResponsesConversation, ResponseStoreCommit, ResponsesStore, StoreInsertError,
    assistant_message_from_output_items, derive_response_scope, global_responses_store,
    resolve_responses_conversation,
};
use crate::ServeState;
use crate::chat_template::{RenderOptions, validate_tool_result_references_with_mode};
use crate::grammar::{
    JsonSchemaCompiler, ResponseFormat, ToolChoice, ToolGrammarOptions, compile_tool_grammar,
    parse_openai_tool_choice, resolve_active_mask_constraint, validate_json_response,
};
use crate::lora_api::resolve_requested_lora;
use crate::metrics::{ActiveRequestGuard, EndpointKind};
use crate::openai::openai_prompt::{openai_finish_reason_error, validate_kv_capacity};
use crate::openai::{
    SamplingInput, SamplingValidationInput, build_sampling_params_with_defaults,
    resolve_openai_thinking_controls, validate_sampling_input, wrap_thinking_budget,
};
use crate::openai_types::{
    StopParam, inject_constraint_instruction, openai_error, openai_stream_eof_error,
};
use crate::ops_middleware::gateway_timeout_error;
use crate::otel::ActiveRequestSpan;
use crate::parsers::{
    OutputStreamParser, ParsedOutput, ParserFamily, ReasoningStyle, ToolParamSchemaIndex,
    collect_parsed_events,
};
use crate::responses_stream::stream_responses_sse;
use crate::sampling_defaults::hash_session_key;
use crate::status::{finalize_structured_content, resolve_context_budget};
use crate::unix_now;
use crate::vision_input;

pub use self::responses_store::{
    normalize_responses_tools, responses_input_to_messages, try_responses_input_to_messages,
};
pub use crate::responses_stream::ResponsesStreamDriver;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseTextConfig {
    #[serde(default)]
    pub format: Option<ResponseFormat>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub input: ResponseInput,
    pub instructions: Option<String>,
    pub previous_response_id: Option<String>,
    pub store: Option<bool>,
    pub user: Option<String>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub max_output_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: bool,
    pub reasoning: Option<ResponseReasoningConfig>,
    #[serde(default, alias = "thinking_budget", alias = "max_thinking_tokens")]
    pub thinking_token_budget: Option<usize>,
    pub text: Option<ResponseTextConfig>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InputTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponseUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<InputTokensDetails>,
}

impl ResponseUsage {
    pub fn with_cache(input_tokens: usize, cached_tokens: usize, output_tokens: usize) -> Self {
        Self {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens + output_tokens,
            input_tokens_details: Some(InputTokensDetails {
                cached_tokens: cached_tokens.min(input_tokens),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: &'static str,
    pub created_at: u64,
    pub status: &'static str,
    pub store: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    pub model: String,
    pub output: Vec<Value>,
    pub output_text: String,
    pub usage: ResponseUsage,
}

pub fn build_responses_body(
    resp_id: String,
    model: String,
    created_at: u64,
    finish: FinishReason,
    parsed: ParsedOutput,
    input_tokens: usize,
    output_tokens: usize,
) -> ResponsesResponse {
    build_responses_body_with_cache(
        resp_id,
        model,
        created_at,
        finish,
        parsed,
        input_tokens,
        0,
        output_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_responses_body_with_cache(
    resp_id: String,
    model: String,
    created_at: u64,
    finish: FinishReason,
    parsed: ParsedOutput,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> ResponsesResponse {
    build_responses_body_with_incomplete(
        resp_id,
        model,
        created_at,
        finish,
        None,
        parsed,
        input_tokens,
        cached_tokens,
        output_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_responses_body_with_incomplete(
    resp_id: String,
    model: String,
    created_at: u64,
    finish: FinishReason,
    stop_incomplete_reason: Option<&'static str>,
    parsed: ParsedOutput,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> ResponsesResponse {
    let incomplete_reason = if finish == FinishReason::Length {
        Some("max_output_tokens")
    } else {
        stop_incomplete_reason
    };
    let truncated = incomplete_reason.is_some();
    let reasoning_status = if truncated && parsed.content.is_empty() && parsed.tool_calls.is_empty()
    {
        "incomplete"
    } else {
        "completed"
    };
    let message_status = if truncated && parsed.tool_calls.is_empty() {
        "incomplete"
    } else {
        "completed"
    };
    let mut output = Vec::new();
    if let Some(ref reasoning) = parsed.reasoning {
        output.push(json!({
            "id": format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
            "type": "reasoning",
            "status": reasoning_status,
            "summary": [],
            "content": [{ "type": "reasoning_text", "text": reasoning }]
        }));
    }
    if !parsed.content.is_empty()
        || (parsed.tool_calls.is_empty() && stop_incomplete_reason.is_none())
    {
        output.push(json!({
            "id": format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
            "type": "message",
            "status": message_status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": parsed.content,
                "annotations": []
            }]
        }));
    }
    for tc in parsed.tool_calls {
        output.push(json!({
            "id": format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
            "type": "function_call",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
            "status": "completed"
        }));
    }

    let (status, incomplete_details) = match incomplete_reason {
        Some(reason) => ("incomplete", Some(json!({ "reason": reason }))),
        None => ("completed", None),
    };
    ResponsesResponse {
        id: resp_id,
        object: "response",
        created_at,
        status,
        store: true,
        incomplete_details,
        previous_response_id: None,
        model,
        output,
        output_text: parsed.content,
        usage: ResponseUsage::with_cache(input_tokens, cached_tokens, output_tokens),
    }
}

pub(crate) fn response_store_limit_error(err: &StoreInsertError) -> Response {
    openai_error(
        StatusCode::PAYLOAD_TOO_LARGE,
        "response_store_limit_exceeded",
        err.to_string(),
    )
}

pub(crate) fn finalize_responses_nonstream(
    mut body: ResponsesResponse,
    should_store: bool,
    commit: Option<ResponseStoreCommit>,
    store: &ResponsesStore,
) -> Result<ResponsesResponse, StoreInsertError> {
    if should_store && let Some(commit) = commit {
        let assistant_msg = assistant_message_from_output_items(&body.output);
        commit.commit_into(store, assistant_msg)?;
    }
    body.store = should_store;
    Ok(body)
}

pub async fn responses_handler(
    State(state): State<ServeState>,
    headers: HeaderMap,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<ResponsesRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let guard = state.metrics.start_request(EndpointKind::Responses);
    let model = req.model.unwrap_or_else(|| state.served_name.clone());
    let lora_adapter = match resolve_requested_lora(&state, &model) {
        Ok(a) => a,
        Err(resp) => return *resp,
    };
    if let Err(err) = validate_sampling_input(&SamplingValidationInput {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        max_tokens: req.max_output_tokens,
        ..SamplingValidationInput::default()
    }) {
        guard.finish_err();
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
    }

    let constraint = match req.text.as_ref().and_then(|t| t.format.as_ref()) {
        Some(fmt) => match JsonSchemaCompiler::compile(fmt) {
            Ok(c) => c,
            Err(err) => {
                guard.finish_err();
                return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
            }
        },
        None => None,
    };

    let tool_choice = match parse_openai_tool_choice(req.tool_choice.as_ref()) {
        Ok(tc) => tc,
        Err(err) => {
            guard.finish_err();
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };
    let parallel_tool_calls = req.parallel_tool_calls.unwrap_or(true);
    let normalized_tools = req.tools.as_deref().map(normalize_responses_tools);
    let tools_slice = normalized_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let parse_tools = has_tools && tool_choice != ToolChoice::None;

    let scope = derive_response_scope(
        Arc::as_ptr(&state.ops) as usize,
        state.created_unix,
        &state.served_name,
        &headers,
        req.user.as_deref(),
    );
    let should_store = req.store.unwrap_or(true);
    let ResolvedResponsesConversation {
        previous_response_id: resolved_prev_id,
        prompt_messages: mut msgs,
        storable_turns: conversation_turns,
        storable_items,
    } = match resolve_responses_conversation(
        global_responses_store(),
        &scope,
        req.previous_response_id.as_deref(),
        req.instructions.as_deref(),
        req.input,
        should_store,
    ) {
        Ok(res) => res,
        Err(err) => {
            guard.finish_err();
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };
    if let Err(err) = validate_tool_result_references_with_mode(&msgs, resolved_prev_id.is_some()) {
        guard.finish_err();
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
    }
    if should_store
        && let Err(err) = global_responses_store()
            .validate_preflight_capacity(&conversation_turns, &storable_items)
    {
        guard.finish_err();
        return response_store_limit_error(&err);
    }
    if let Some(ref c) = constraint {
        inject_constraint_instruction(&mut msgs, &c.system_instruction());
    }
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel_tool_calls)
    {
        inject_constraint_instruction(&mut msgs, &inst);
    }

    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let (enable_thinking, thinking_budget) = resolve_openai_thinking_controls(
        reasoning_effort.map(|e| !e.eq_ignore_ascii_case("none") && !e.eq_ignore_ascii_case("off")),
        req.thinking_token_budget,
        None,
    );
    let parse_reasoning = enable_thinking != Some(false)
        || matches!(
            state.parser_family,
            ParserFamily::Gemma4 | ParserFamily::Inkling2
        );

    let rendered = state.chat_renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort,
            tools: tool_choice.template_tools(tools_slice),
            extra_kwargs: None,
        },
    );
    let implicit_thinking = enable_thinking != Some(false)
        && (rendered.implicit_thinking || rendered.text.trim_end().ends_with("<think>"));
    let constraint = constraint.map(|c| {
        if parse_reasoning && !implicit_thinking && c.kind.is_json() {
            c.with_optional_thinking(state.parser_family)
        } else {
            c
        }
    });
    let tool_constraint = match compile_tool_grammar(
        tools_slice,
        &tool_choice,
        ToolGrammarOptions {
            family: state.parser_family,
            parallel_tool_calls,
            allow_optional_think: parse_reasoning && !implicit_thinking,
        },
    ) {
        Ok(c) => c,
        Err(err) => {
            guard.finish_err();
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };

    let request_bounds = vision_input::VisionPixelBounds {
        min_pixels: req.min_pixels,
        max_pixels: req.max_pixels,
    };
    let (prompt_tokens, vision_images, mrope_positions, mrope_position_delta) =
        if vision_input::has_media(&msgs) {
            let t_media = Instant::now();
            let media_parts = vision_input::collect_message_media_ordered(
                &msgs,
                rendered.message_order.as_deref(),
            );
            match vision_input::prepare_media_prompt_async(
                &state,
                &media_parts,
                &rendered.text,
                request_bounds,
            )
            .await
            {
                Ok(p) => {
                    span.record_vision_decode(t_media.elapsed());
                    (
                        p.prompt_tokens,
                        p.vision_images,
                        (!p.mrope_positions.is_empty()).then_some(p.mrope_positions),
                        p.mrope_position_delta,
                    )
                }
                Err(e) => {
                    guard.finish_err();
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        e.to_string(),
                    );
                }
            }
        } else {
            let t_tok = Instant::now();
            match state.engine.encode(&rendered.text) {
                Ok(toks) => {
                    span.record_tokenize(t_tok.elapsed());
                    (toks, Vec::new(), None, 0)
                }
                Err(e) => {
                    guard.finish_err();
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        e.to_string(),
                    );
                }
            }
        };
    let prompt_len = prompt_tokens.len();
    span.record_tokens(prompt_len, 0);
    state.metrics.observe_prompt_prefix(&prompt_tokens);

    let max_tokens = match resolve_context_budget(
        prompt_len,
        req.max_output_tokens,
        state.engine.plan().max_context,
        state.ops.config.default_max_tokens,
    ) {
        Ok(n) => n,
        Err(err) => {
            guard.finish_err();
            return err.into_openai_response();
        }
    };
    if let Err(msg) = validate_kv_capacity(&state, prompt_len) {
        guard.finish_err();
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }
    let sampling = build_sampling_params_with_defaults(
        &state.default_sampling,
        SamplingInput {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            max_tokens,
            stop_strings: req.stop.map_or_else(Vec::new, StopParam::into_vec),
            seed: req.seed,
            session_id: hash_session_key(req.user.as_deref()),
            ..Default::default()
        },
    );

    let active_mask_constraint =
        resolve_active_mask_constraint(&tool_choice, tool_constraint.as_ref(), constraint.as_ref());
    let base_mask = match state.prepare_request_token_mask(
        active_mask_constraint,
        has_tools,
        &tool_choice,
        parallel_tool_calls,
        implicit_thinking,
    ) {
        Ok(m) => m,
        Err(err) => {
            guard.finish_err();
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };
    let token_mask = wrap_thinking_budget(
        base_mask,
        thinking_budget,
        state.close_think_token,
        state.open_think_token,
        implicit_thinking,
    );

    let t_submit = Instant::now();
    let req_timeout = state.ops.request_timeout();
    let handle = state.engine.submit_with_lora(
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
        sampling,
        token_mask,
        lora_adapter,
    );
    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_now();
    let parser_family = state.parser_family;
    let tool_schemas = parse_tools
        .then(|| ToolParamSchemaIndex::from_raw_tools(tools_slice))
        .flatten();

    if req.stream {
        let store_commit = should_store.then(|| {
            ResponseStoreCommit::new(scope, resp_id.clone(), conversation_turns)
                .with_items(storable_items)
        });
        let driver = ResponsesStreamDriver::new(
            resp_id,
            model,
            created_at,
            prompt_len,
            OutputStreamParser::with_tool_schemas(
                parser_family,
                implicit_thinking,
                parse_reasoning,
                parse_tools,
                tool_schemas,
            ),
        )
        .with_previous_response_id(resolved_prev_id)
        .with_store(should_store)
        .with_strict_constraint(constraint);
        return stream_responses_sse(
            handle,
            guard,
            driver,
            t_submit,
            prompt_len,
            req_timeout,
            span,
            store_commit,
        );
    }

    let (guard, collected) = match collect_responses_nonstream(
        handle,
        guard,
        &span,
        prompt_len,
        t_submit,
        (req_timeout, state.ops.config.request_timeout_secs),
    )
    .await
    {
        Ok(v) => v,
        Err(resp) => return *resp,
    };
    let CollectedResponse {
        full_text,
        finish,
        matched_stop,
        completion_tokens,
        cached_tokens,
    } = collected;
    let effective_implicit = implicit_thinking
        || (parse_reasoning
            && matches!(
                parser_family.reasoning_style(),
                ReasoningStyle::ThinkTag { .. }
            )
            && !full_text.contains("<think>")
            && full_text.contains("</think>"));
    let mut parser = OutputStreamParser::with_tool_schemas(
        parser_family,
        effective_implicit,
        parse_reasoning,
        parse_tools,
        tool_schemas,
    );
    let mut events = parser.push(&full_text);
    events.extend(parser.finish_with_stop(finish, matched_stop.as_deref()));
    let had_truncated_tool_call = parser.had_truncated_tool_call();
    let mut parsed = collect_parsed_events(parser_family, events);
    let stop_truncated_strict = matched_stop.is_some()
        && constraint
            .as_ref()
            .is_some_and(|c| c.is_strict() && validate_json_response(c, &parsed.content).is_err());
    if let Some(ref c) = constraint {
        finalize_structured_content(
            c,
            &mut parsed.content,
            "responses text.format validation warning",
        );
    }
    let stop_incomplete =
        (had_truncated_tool_call || stop_truncated_strict).then_some("stop_sequence");
    let mut body = build_responses_body_with_incomplete(
        resp_id.clone(),
        model,
        created_at,
        finish,
        stop_incomplete,
        parsed,
        prompt_len,
        cached_tokens,
        completion_tokens,
    );
    body.previous_response_id = resolved_prev_id;
    let commit = should_store.then(|| {
        ResponseStoreCommit::new(scope, resp_id, conversation_turns).with_items(storable_items)
    });
    let body =
        match finalize_responses_nonstream(body, should_store, commit, global_responses_store()) {
            Ok(b) => b,
            Err(err) => {
                guard.finish_err();
                return response_store_limit_error(&err);
            }
        };
    guard.finish_ok();
    Json(body).into_response()
}

pub(crate) struct CollectedResponse {
    pub full_text: String,
    pub finish: FinishReason,
    pub matched_stop: Option<String>,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

pub(crate) async fn collect_responses_nonstream(
    mut handle: GenerationHandle,
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    t_submit: Instant,
    timeout: (Duration, u64),
) -> Result<(ActiveRequestGuard, CollectedResponse), Box<Response>> {
    let mut full_text = String::new();
    let mut finish: Option<FinishReason> = None;
    let mut matched_stop: Option<String> = None;
    let mut completion_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut first_tok_t: Option<Instant> = None;
    let mut last_tok_t: Option<Instant> = None;

    let collect_res = tokio::time::timeout(timeout.0, async {
        while let Some(tok) = handle.next_token().await {
            let now = Instant::now();
            match last_tok_t {
                None => {
                    first_tok_t = Some(now);
                    let ttft = now.duration_since(t_submit);
                    guard.metrics().observe_ttft(ttft);
                    span.record_prefill(ttft);
                }
                Some(prev) => {
                    let tpot = now.duration_since(prev);
                    guard.metrics().observe_tpot(tpot);
                    span.record_decode(tpot);
                }
            }
            last_tok_t = Some(now);
            cached_tokens = cached_tokens.max(tok.cached_tokens);
            full_text.push_str(&tok.text_delta);
            completion_tokens = tok.completion_tokens;
            if tok.matched_stop.is_some() {
                matched_stop = tok.matched_stop;
            }
            if let Some(fr) = tok.finish_reason {
                finish = Some(fr);
                break;
            }
        }
    })
    .await;

    if collect_res.is_err() {
        handle.cancel();
        span.record_tokens(prompt_len, completion_tokens);
        guard.metrics().record_tokens(prompt_len, completion_tokens);
        guard.finish_err();
        return Err(Box::new(gateway_timeout_error(timeout.1)));
    }

    let Some(finish) = finish else {
        return Err(Box::new(openai_stream_eof_error(
            guard,
            span,
            prompt_len,
            completion_tokens,
        )));
    };
    if finish.is_error() {
        return Err(Box::new(openai_finish_reason_error(
            finish,
            guard,
            span,
            prompt_len,
            completion_tokens,
        )));
    }

    if let Some(ft) = first_tok_t {
        let pf = ft.duration_since(t_submit);
        let dec = last_tok_t.map_or(Duration::ZERO, |lt| lt.saturating_duration_since(ft));
        guard.metrics().record_request_timing(pf, dec);
    }
    span.record_tokens(prompt_len, completion_tokens);
    guard.metrics().record_tokens(prompt_len, completion_tokens);
    Ok((
        guard,
        CollectedResponse {
            full_text,
            finish,
            matched_stop,
            completion_tokens,
            cached_tokens,
        },
    ))
}

#[cfg(test)]
#[path = "responses_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "responses_item_ref_tests.rs"]
mod item_ref_tests;
