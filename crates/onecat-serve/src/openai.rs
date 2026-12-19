// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — OpenAI /v1/chat/completions, /v1/completions & /tokenize handlers.

use std::sync::Arc;
use std::time::Instant;

use crate::json_extract::ApiJson;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures::future::join_all;
use onecat_engine::FinishReason;
use uuid::Uuid;

#[path = "openai_prompt.rs"]
pub(crate) mod openai_prompt;

use self::openai_prompt::{
    ChatPromptInput, EncodedChatPrompt, PreparedChatPrompt, encode_chat_prompt,
    openai_finish_reason_error, prepare_chat_prompt, validate_kv_capacity,
};
use crate::ServeState;
use crate::grammar::resolve_active_mask_constraint;
use crate::lora_api::resolve_requested_lora;
use crate::metrics::{ActiveRequestGuard, EndpointKind};
use crate::openai_multi_stream::{
    MultiChatMeta, MultiCompletionMeta, stream_multi_chat_sse, stream_multi_completion_sse,
};
use crate::openai_stream::{
    ChatSseMeta, CompletionSseMeta, stream_chat_sse, stream_completion_sse,
};
use crate::ops_middleware::gateway_timeout_error;
use crate::otel::ActiveRequestSpan;
use crate::parsers::{
    OutputStreamParser, ToolParamSchemaIndex, parse_complete_with_finish_stop_and_tools,
};
pub(crate) use crate::sampling_defaults::{
    SamplingInput, SamplingValidationInput, build_sampling_params_with_defaults, hash_session_key,
    resolve_openai_thinking_controls, validate_completion_compat, validate_sampling_input,
    wrap_thinking_budget,
};
use crate::status::{finalize_structured_content, resolve_context_budget};
use crate::unix_now;

pub use self::openai_prompt::tokenize_handler;
pub use crate::openai_stream::ChatSseDriver;
pub use crate::openai_types::*;

pub async fn chat_completions_handler(
    State(state): State<ServeState>,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<ChatCompletionRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let guard = state.metrics.start_request(EndpointKind::ChatCompletions);
    let model = req.model.unwrap_or_else(|| state.served_name.clone());
    let lora_adapter = match resolve_requested_lora(&state, &model) {
        Ok(a) => a,
        Err(resp) => return *resp,
    };
    let validated_max_tokens = if req.max_completion_tokens == Some(0) || req.max_tokens == Some(0)
    {
        Some(0)
    } else {
        req.max_completion_tokens.or(req.max_tokens)
    };
    if let Err(err) = validate_sampling_input(&SamplingValidationInput {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        logit_bias: req.logit_bias.as_ref(),
        max_tokens: validated_max_tokens,
        n: req.n,
        top_logprobs: req.top_logprobs,
        logprobs_count: None,
        vocab_size: Some(state.engine.model_config().vocab_size),
    }) {
        return bad_request(guard, err);
    }

    let (enable_thinking, thinking_budget) = resolve_openai_thinking_controls(
        req.enable_thinking,
        req.thinking_token_budget,
        req.thinking.as_ref(),
    );
    let prepared = match prepare_chat_prompt(
        &state.chat_renderer,
        state.parser_family,
        ChatPromptInput {
            messages: req.messages,
            tools: req.tools,
            tool_choice: req.tool_choice,
            parallel_tool_calls: req.parallel_tool_calls,
            response_format: req.response_format,
            enable_thinking,
            reasoning_effort: req.reasoning_effort.clone(),
            chat_template_kwargs: openai_prompt::merge_chat_template_kwargs(
                state.ops.config.default_chat_template_kwargs.as_ref(),
                req.chat_template_kwargs,
                enable_thinking.is_some(),
                req.reasoning_effort.is_some(),
            ),
            add_generation_prompt: true,
            min_pixels: req.min_pixels,
            max_pixels: req.max_pixels,
        },
    ) {
        Ok(p) => p,
        Err(err) => return bad_request(guard, err),
    };
    let PreparedChatPrompt {
        tmpl_msgs,
        rendered,
        constraint,
        tool_constraint,
        tools,
        tool_choice,
        parallel_tool_calls,
        has_tools,
        parse_tools,
        parse_reasoning,
        implicit_thinking,
        request_bounds,
    } = prepared;
    let tools_slice = tools.as_deref();

    let EncodedChatPrompt {
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
    } = match encode_chat_prompt(&state, &span, &tmpl_msgs, &rendered, request_bounds).await {
        Ok(e) => e,
        Err(err) => return bad_request(guard, err),
    };

    let prompt_len = prompt_tokens.len();
    span.record_tokens(prompt_len, 0);
    state.metrics.observe_prompt_prefix(&prompt_tokens);

    let max_tokens = match resolve_context_budget(
        prompt_len,
        req.max_completion_tokens.or(req.max_tokens),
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
        return bad_request(guard, msg);
    }
    let return_token_ids = req.return_token_ids.unwrap_or(false);
    let sampling = build_sampling_params_with_defaults(
        &state.default_sampling,
        SamplingInput {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            max_tokens,
            stop_strings: req.stop.map_or_else(Vec::new, StopParam::into_vec),
            seed: req.seed,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            min_p: req.min_p,
            logit_bias: req.logit_bias.as_ref(),
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            n: req.n,
            session_id: hash_session_key(req.session_id.as_deref().or(req.user.as_deref())),
        },
    );
    let seeds = derive_choice_seeds(req.seed, sampling.n);
    let active_mask_constraint =
        resolve_active_mask_constraint(&tool_choice, tool_constraint.as_ref(), constraint.as_ref());

    let want_logprobs = sampling.logprobs || sampling.top_logprobs > 0;
    let t_submit = Instant::now();
    let req_timeout = state.ops.request_timeout();
    let mut choice_specs = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut choice_sampling = sampling.clone();
        choice_sampling.n = 1;
        choice_sampling.seed = seed;
        let base_mask = match state.prepare_request_token_mask(
            active_mask_constraint,
            has_tools,
            &tool_choice,
            parallel_tool_calls,
            implicit_thinking,
        ) {
            Ok(m) => m,
            Err(err) => return bad_request(guard, err),
        };
        let token_mask = wrap_thinking_budget(
            base_mask,
            thinking_budget,
            state.close_think_token,
            state.open_think_token,
            implicit_thinking,
        );
        choice_specs.push((choice_sampling, token_mask));
    }
    let mut handles = state.engine.submit_choices_with_lora(
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
        lora_adapter,
        choice_specs,
    );

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let continuous_usage_stats = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.continuous_usage_stats);
    let parser_family = state.parser_family;
    let tool_schemas = parse_tools
        .then(|| ToolParamSchemaIndex::from_raw_tools(tools_slice))
        .flatten();

    if req.stream {
        if handles.len() == 1 {
            let parser = OutputStreamParser::with_tool_schemas(
                parser_family,
                implicit_thinking,
                parse_reasoning,
                parse_tools,
                tool_schemas,
            );
            let driver =
                ChatSseDriver::new(req_id, model, created, include_usage, prompt_len, parser)
                    .with_return_token_ids(return_token_ids)
                    .with_continuous_usage_stats(continuous_usage_stats);
            return stream_chat_sse(
                handles.remove(0),
                guard,
                driver,
                ChatSseMeta {
                    engine: Arc::clone(&state.engine),
                    want_logprobs,
                    t_submit,
                    prompt_len,
                    request_timeout: req_timeout,
                    span,
                },
            );
        }
        return stream_multi_chat_sse(
            handles,
            guard,
            Arc::clone(&state.engine),
            Arc::clone(&state.metrics),
            MultiChatMeta {
                req_id,
                model,
                created,
                include_usage,
                prompt_len,
                parser_family,
                implicit_thinking,
                parse_reasoning,
                parse_tools,
                tool_schemas,
                want_logprobs,
                return_token_ids,
                t_submit,
                request_timeout: req_timeout,
                span,
            },
        );
    }

    let futs = handles.into_iter().map(|h| {
        collect_chat_handle(
            h,
            Arc::clone(&state.engine),
            Arc::clone(&state.metrics),
            want_logprobs,
            return_token_ids,
            t_submit,
        )
    });
    let Ok(collected) = tokio::time::timeout(req_timeout, join_all(futs)).await else {
        guard.metrics().record_tokens(prompt_len, 0);
        guard.finish_err();
        return gateway_timeout_error(state.ops.config.request_timeout_secs);
    };

    let comp_tokens: usize = collected.iter().map(|i| i.completion_tokens).sum();
    if let Some(err_reason) = collected
        .iter()
        .filter_map(|i| i.finish)
        .find(|fr| fr.is_error())
    {
        return openai_finish_reason_error(err_reason, guard, &span, prompt_len, comp_tokens);
    }
    if collected.iter().any(|i| i.finish.is_none()) {
        return openai_stream_eof_error(guard, &span, prompt_len, comp_tokens);
    }
    let timing = (
        collected.iter().filter_map(|i| i.first_tok_t).min(),
        collected.iter().filter_map(|i| i.last_tok_t).max(),
    );
    let single_telemetry = (collected.len() == 1).then(|| {
        collected[0].telemetry.clone().unwrap_or_else(|| {
            let pf = timing
                .0
                .map_or(0.0, |ft| ft.duration_since(t_submit).as_secs_f64());
            let dec = match timing {
                (Some(ft), Some(lt)) => lt.saturating_duration_since(ft).as_secs_f64(),
                _ => 0.0,
            };
            onecat_engine::RequestTelemetry {
                queue_s: 0.0,
                prefill_s: pf,
                decode_s: dec,
                inference_s: pf + dec,
                ttft_s: pf,
                num_spec_steps: 0,
                num_draft_tokens: 0,
                num_accepted_draft_tokens: 0,
            }
        })
    });
    let max_cached_tokens = collected.iter().map(|i| i.cached_tokens).min().unwrap_or(0);
    let mut choices = Vec::with_capacity(collected.len());
    for (index, item) in collected.into_iter().enumerate() {
        let Some(finish) = item.finish else {
            return openai_stream_eof_error(guard, &span, prompt_len, comp_tokens);
        };
        let mut parsed = parse_complete_with_finish_stop_and_tools(
            parser_family,
            &item.full_text,
            implicit_thinking,
            parse_reasoning,
            parse_tools,
            finish,
            item.matched_stop.as_deref(),
            tool_schemas.clone(),
        );
        if let Some(ref c) = constraint {
            finalize_structured_content(
                c,
                &mut parsed.content,
                "response_format structured output validation warning",
            );
        }
        let has_tc = !parsed.tool_calls.is_empty();
        let finish_str = if has_tc && finish == FinishReason::Stop {
            "tool_calls"
        } else {
            finish.as_openai_str()
        };
        let tool_calls = has_tc.then(|| {
            parsed
                .tool_calls
                .into_iter()
                .map(|tc| OpenAiToolCall {
                    id: tc.id,
                    kind: "function",
                    function: OpenAiFunctionCall {
                        name: tc.name,
                        arguments: tc.arguments,
                    },
                })
                .collect()
        });
        let content_opt = (!(has_tc && parsed.content.is_empty())).then_some(parsed.content);
        let logprobs_val = (want_logprobs && !item.logprobs_content.is_empty())
            .then(|| serde_json::json!({ "content": item.logprobs_content }));
        let token_ids = (return_token_ids && !item.token_ids.is_empty()).then_some(item.token_ids);
        choices.push(ChatChoice {
            index,
            message: ChatChoiceMessage {
                role: "assistant",
                content: content_opt,
                reasoning_content: parsed.reasoning,
                tool_calls,
            },
            logprobs: logprobs_val,
            token_ids,
            finish_reason: finish_str,
        });
    }

    finish_nonstream_metrics(&guard, &span, t_submit, timing, prompt_len, comp_tokens);
    let usage = Usage::with_cache(prompt_len, max_cached_tokens, comp_tokens).with_timings(
        single_telemetry
            .as_ref()
            .and_then(crate::openai_types::UsageTimings::from_telemetry),
    );
    let metrics = single_telemetry
        .as_ref()
        .and_then(crate::openai_types::ResponseMetrics::from_telemetry);
    let resp = ChatCompletionResponse {
        id: req_id,
        object: "chat.completion",
        created,
        model,
        choices,
        usage,
        metrics,
    };
    guard.finish_ok();
    Json(resp).into_response()
}

pub async fn completions_handler(
    State(state): State<ServeState>,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<CompletionRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let guard = state.metrics.start_request(EndpointKind::Completions);
    let model = req.model.unwrap_or_else(|| state.served_name.clone());
    let lora_adapter = match resolve_requested_lora(&state, &model) {
        Ok(a) => a,
        Err(resp) => return *resp,
    };
    let vocab_size = state.engine.model_config().vocab_size;
    let logprobs_count = match req.logprobs {
        Some(CompletionLogprobsParam::Count(c)) => Some(c),
        _ => None,
    };
    if let Err(err) = validate_sampling_input(&SamplingValidationInput {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        logit_bias: req.logit_bias.as_ref(),
        max_tokens: req.max_tokens,
        n: req.n,
        top_logprobs: req.top_logprobs,
        logprobs_count,
        vocab_size: Some(vocab_size),
    }) {
        return bad_request(guard, err);
    }
    if let Err(err) = validate_completion_compat(req.suffix.as_deref(), req.best_of, req.n) {
        return bad_request(guard, err);
    }
    let raw_prompts = match req.prompt.resolve_all() {
        Ok(p) => p,
        Err(msg) => return bad_request(guard, msg),
    };
    let echo = req.echo.unwrap_or(false);
    let max_ctx = state.engine.plan().max_context;
    let default_max_toks = state.ops.config.default_max_tokens;
    let mut prompt_entries: Vec<(Vec<i32>, usize)> = Vec::with_capacity(raw_prompts.len());
    let mut echo_prefixes: Vec<String> = if echo {
        Vec::with_capacity(raw_prompts.len())
    } else {
        Vec::new()
    };
    for (p_idx, item) in raw_prompts.into_iter().enumerate() {
        let (toks, echo_text) = match item {
            crate::openai_types::ResolvedPrompt::Text(prompt_text) => {
                let t_tok = Instant::now();
                let toks = match state.engine.encode(&prompt_text) {
                    Ok(t) => {
                        span.record_tokenize(t_tok.elapsed());
                        t
                    }
                    Err(e) => return bad_request(guard, e.to_string()),
                };
                (toks, echo.then_some(prompt_text))
            }
            crate::openai_types::ResolvedPrompt::TokenIds(ids) => {
                if let Some(&bad) = ids.iter().find(|&&t| t < 0 || (t as usize) >= vocab_size) {
                    return bad_request(
                        guard,
                        format!("prompt[{p_idx}] token id {bad} is out of range [0, {vocab_size})"),
                    );
                }
                let decoded = echo.then(|| state.engine.decode_raw(&ids).unwrap_or_default());
                (ids, decoded)
            }
        };
        if toks.is_empty() {
            return bad_request(guard, format!("prompt[{p_idx}] must not be empty"));
        }
        let max_toks =
            match resolve_context_budget(toks.len(), req.max_tokens, max_ctx, default_max_toks) {
                Ok(n) => n,
                Err(err) => {
                    guard.finish_err();
                    return err.into_openai_response();
                }
            };
        if let Err(msg) = validate_kv_capacity(&state, toks.len()) {
            return bad_request(guard, format!("prompt[{p_idx}]: {msg}"));
        }
        state.metrics.observe_prompt_prefix(&toks);
        prompt_entries.push((toks, max_toks));
        if let Some(prefix) = echo_text {
            echo_prefixes.push(prefix);
        }
    }

    let prompt_count = prompt_entries.len();
    let prompt_lens: Vec<usize> = prompt_entries.iter().map(|(t, _)| t.len()).collect();
    let prompt_len: usize = prompt_lens.iter().sum();
    span.record_tokens(prompt_len, 0);

    let return_token_ids = req.return_token_ids.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let continuous_usage_stats = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.continuous_usage_stats);
    let (req_logprobs, req_top_logprobs) = match req.logprobs {
        Some(lp) => lp.resolve(req.top_logprobs),
        None => (None, req.top_logprobs),
    };
    let sampling = build_sampling_params_with_defaults(
        &state.default_sampling,
        SamplingInput {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            max_tokens: prompt_entries[0].1,
            stop_strings: req.stop.map_or_else(Vec::new, StopParam::into_vec),
            seed: req.seed,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            min_p: req.min_p,
            logit_bias: req.logit_bias.as_ref(),
            logprobs: req_logprobs,
            top_logprobs: req_top_logprobs,
            n: req.n,
            session_id: hash_session_key(req.session_id.as_deref().or(req.user.as_deref())),
        },
    );
    let n_per_prompt = sampling.n.max(1);

    let want_logprobs = sampling.logprobs || sampling.top_logprobs > 0;
    let t_submit = Instant::now();
    let req_timeout = state.ops.request_timeout();
    let prompt_batch = prompt_entries
        .into_iter()
        .map(|(prompt_tokens, max_toks)| {
            let seeds = derive_choice_seeds(req.seed, n_per_prompt);
            let choice_specs = seeds
                .into_iter()
                .map(|seed| {
                    let mut s = sampling.clone();
                    s.max_tokens = max_toks;
                    s.n = 1;
                    s.seed = seed;
                    (s, None)
                })
                .collect();
            (prompt_tokens, choice_specs)
        })
        .collect();
    let mut handles = state
        .engine
        .submit_prompt_batch_with_lora(prompt_batch, lora_adapter);
    let req_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();

    if req.stream {
        if handles.len() == 1 {
            return stream_completion_sse(
                handles.remove(0),
                guard,
                CompletionSseMeta {
                    engine: Arc::clone(&state.engine),
                    req_id,
                    model,
                    created,
                    include_usage,
                    continuous_usage_stats,
                    want_logprobs,
                    return_token_ids,
                    echo_prefix: echo_prefixes.into_iter().next(),
                    t_submit,
                    prompt_len,
                    request_timeout: req_timeout,
                    span,
                },
            );
        }
        return stream_multi_completion_sse(
            handles,
            guard,
            Arc::clone(&state.metrics),
            MultiCompletionMeta {
                engine: Arc::clone(&state.engine),
                req_id,
                model,
                created,
                include_usage,
                prompt_len,
                prompt_count,
                n_per_prompt,
                want_logprobs,
                return_token_ids,
                echo_prefixes,
                t_submit,
                request_timeout: req_timeout,
                span,
            },
        );
    }

    let futs = handles.into_iter().enumerate().map(|(choice_idx, h)| {
        let p_idx = choice_idx / n_per_prompt;
        let initial_offset = echo_prefixes
            .get(p_idx)
            .map_or(0, |prefix| prefix.chars().count());
        collect_completion_handle(
            h,
            Arc::clone(&state.engine),
            Arc::clone(&state.metrics),
            want_logprobs,
            return_token_ids,
            initial_offset,
            t_submit,
        )
    });
    let Ok(collected) = tokio::time::timeout(req_timeout, join_all(futs)).await else {
        guard.metrics().record_tokens(prompt_len, 0);
        guard.finish_err();
        return gateway_timeout_error(state.ops.config.request_timeout_secs);
    };

    let comp_tokens: usize = collected.iter().map(|i| i.completion_tokens).sum();
    if let Some(err_reason) = collected
        .iter()
        .filter_map(|i| i.finish)
        .find(|fr| fr.is_error())
    {
        return openai_finish_reason_error(err_reason, guard, &span, prompt_len, comp_tokens);
    }
    if collected.iter().any(|i| i.finish.is_none()) {
        return openai_stream_eof_error(guard, &span, prompt_len, comp_tokens);
    }
    let timing = (
        collected.iter().filter_map(|i| i.first_tok_t).min(),
        collected.iter().filter_map(|i| i.last_tok_t).max(),
    );
    let mut cached_by_prompt: Vec<Option<usize>> = vec![None; prompt_count];
    let mut choices = Vec::with_capacity(collected.len());
    for (index, item) in collected.into_iter().enumerate() {
        let Some(finish) = item.finish else {
            return openai_stream_eof_error(guard, &span, prompt_len, comp_tokens);
        };
        let p_idx = index / n_per_prompt;
        if let Some(slot) = cached_by_prompt.get_mut(p_idx) {
            let c = item
                .cached_tokens
                .min(prompt_lens.get(p_idx).copied().unwrap_or(0));
            *slot = Some(slot.map_or(c, |prev| prev.min(c)));
        }
        let comp_logprobs = want_logprobs
            .then(|| {
                build_completion_logprobs(
                    &item.lp_tokens,
                    &item.lp_vals,
                    &item.lp_top_logprobs,
                    &item.lp_text_offsets,
                )
            })
            .flatten();
        let text = match echo_prefixes.get(p_idx) {
            Some(prefix) => format!("{prefix}{}", item.full_text),
            None => item.full_text,
        };
        let token_ids = (return_token_ids && !item.token_ids.is_empty()).then_some(item.token_ids);
        choices.push(CompletionChoice {
            text,
            index,
            logprobs: comp_logprobs,
            token_ids,
            finish_reason: Some(finish.as_openai_str()),
        });
    }
    let total_cached_tokens: usize = cached_by_prompt.into_iter().flatten().sum();
    finish_nonstream_metrics(&guard, &span, t_submit, timing, prompt_len, comp_tokens);
    let resp = CompletionResponse {
        id: req_id,
        object: "text_completion",
        created,
        model,
        choices,
        usage: Some(Usage::with_cache(
            prompt_len,
            total_cached_tokens,
            comp_tokens,
        )),
    };
    guard.finish_ok();
    Json(resp).into_response()
}

fn finish_nonstream_metrics(
    guard: &ActiveRequestGuard,
    span: &ActiveRequestSpan,
    t_submit: Instant,
    timing: (Option<Instant>, Option<Instant>),
    prompt_len: usize,
    total_completion: usize,
) {
    if let Some(ft) = timing.0 {
        let pf = ft.duration_since(t_submit);
        span.record_prefill(pf);
        let dec = timing
            .1
            .filter(|&lt| lt >= ft)
            .map_or(std::time::Duration::ZERO, |lt| lt.duration_since(ft));
        if !dec.is_zero() {
            span.record_decode(dec);
        }
        guard.metrics().record_request_timing(pf, dec);
    }
    span.record_tokens(prompt_len, total_completion);
    guard.metrics().record_tokens(prompt_len, total_completion);
}

fn bad_request(guard: ActiveRequestGuard, msg: impl Into<String>) -> Response {
    guard.finish_err();
    openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

#[cfg(test)]
#[path = "openai_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "openai_protocol_compat_tests.rs"]
mod protocol_compat_tests;
