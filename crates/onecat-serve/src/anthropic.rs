// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Anthropic Messages API (/v1/messages) HTTP handler.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::json_extract::ApiJson;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use onecat_engine::request::TokenMaskProvider;
use onecat_engine::{FinishReason, GenerationHandle};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::ServeState;
use crate::anthropic_stream::stream_anthropic_sse;
use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, RenderedPrompt, TemplateMessage,
    validate_tool_result_references,
};
use crate::grammar::{
    JsonSchemaCompiler, StructuredConstraint, ToolChoice, ToolGrammarOptions, compile_tool_grammar,
    parse_anthropic_tool_choice, resolve_active_mask_constraint,
};
use crate::lora_api::resolve_requested_lora;
use crate::metrics::{ActiveRequestGuard, EndpointKind};
use crate::openai::openai_prompt::{finish_reason_error_spec, validate_kv_capacity};
use crate::openai::{
    SamplingInput, SamplingValidationInput, build_sampling_params_with_defaults,
    validate_sampling_input,
};
use crate::openai_types::inject_constraint_instruction;
use crate::otel::ActiveRequestSpan;
use crate::parsers::{
    OutputStreamParser, ParserFamily, ToolParamSchemaIndex,
    parse_complete_with_finish_stop_and_tools,
};
use crate::sampling_defaults::{hash_session_key, wrap_thinking_budget};
use crate::status::{finalize_structured_content, resolve_context_budget};
use crate::vision_input;

pub use crate::anthropic_stream::{
    AnthropicStreamDriver, build_anthropic_response, build_anthropic_response_with_cache,
    build_anthropic_response_with_stop,
};
pub use crate::anthropic_types::*;

pub(crate) fn resolve_anthropic_thinking(
    thinking: Option<&AnthropicThinkingConfig>,
    effort: Option<&str>,
) -> (Option<bool>, Option<String>) {
    let eff = effort
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if let Some(th) = thinking {
        let enabled = !th.kind.eq_ignore_ascii_case("disabled");
        let resolved_eff = if enabled { eff } else { None };
        return (Some(enabled), resolved_eff);
    }
    if let Some(ref e) = eff {
        let enabled = !e.eq_ignore_ascii_case("none") && !e.eq_ignore_ascii_case("off");
        return (Some(enabled), eff);
    }
    (None, None)
}

pub(crate) fn anthropic_error(
    status: StatusCode,
    err_type: &str,
    msg: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg.into()
            }
        })),
    )
        .into_response()
}

/// Prompt-affecting fields shared verbatim between `/v1/messages` and `/v1/messages/count_tokens`
/// so pre-flight token counts match actual generation prompts bit-for-bit.
pub(crate) struct AnthropicPromptInput {
    pub messages: Vec<AnthropicMessage>,
    pub system: Option<AnthropicSystem>,
    pub tools: Option<Vec<AnthropicTool>>,
    pub tool_choice: Option<AnthropicToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub output_config: Option<AnthropicOutputConfig>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

pub(crate) struct PreparedAnthropicPrompt {
    pub tmpl_msgs: Vec<TemplateMessage>,
    pub rendered: RenderedPrompt,
    pub constraint: Option<StructuredConstraint>,
    pub tool_constraint: Option<StructuredConstraint>,
    pub openai_tools: Option<Vec<Value>>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub has_tools: bool,
    pub parse_tools: bool,
    pub parse_reasoning: bool,
    pub implicit_thinking: bool,
    pub request_bounds: vision_input::VisionPixelBounds,
}

pub(crate) fn prepare_anthropic_prompt(
    chat_renderer: &ChatTemplateRenderer,
    parser_family: ParserFamily,
    input: AnthropicPromptInput,
) -> Result<PreparedAnthropicPrompt, String> {
    let constraint = match input.output_config.as_ref().and_then(|c| c.format.as_ref()) {
        Some(fmt) => JsonSchemaCompiler::compile(fmt)?,
        None => None,
    };

    let openai_tools = input.tools.as_deref().map(anthropic_tools_to_openai);
    let tools_slice = openai_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let tool_choice = match input.tool_choice.as_ref() {
        Some(tc) => parse_anthropic_tool_choice(&tc.kind, tc.name.as_deref())?,
        None => ToolChoice::Auto,
    };
    let parallel_tool_calls = !input
        .tool_choice
        .as_ref()
        .and_then(|tc| tc.disable_parallel_tool_use)
        .unwrap_or(false)
        && input.parallel_tool_calls.unwrap_or(true);
    let parse_tools = has_tools && tool_choice != ToolChoice::None;

    let mut tmpl_msgs = try_anthropic_to_template_messages(input.system, input.messages)?;
    validate_tool_result_references(&tmpl_msgs)?;
    if let Some(ref c) = constraint {
        inject_constraint_instruction(&mut tmpl_msgs, &c.system_instruction());
    }
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel_tool_calls)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &inst);
    }

    let (mut enable_thinking, reasoning_effort) = resolve_anthropic_thinking(
        input.thinking.as_ref(),
        input
            .output_config
            .as_ref()
            .and_then(|c| c.effort.as_deref()),
    );
    if enable_thinking.is_none() {
        enable_thinking = input
            .chat_template_kwargs
            .as_ref()
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool);
    }
    let parse_reasoning = enable_thinking != Some(false)
        || matches!(
            parser_family,
            ParserFamily::Gemma4 | ParserFamily::Inkling2 | ParserFamily::Mistral5
        );

    let rendered = chat_renderer.render(
        &tmpl_msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort: reasoning_effort.as_deref(),
            tools: tool_choice.template_tools(tools_slice),
            extra_kwargs: input.chat_template_kwargs.as_ref(),
        },
    );
    let implicit_thinking = enable_thinking != Some(false)
        && (rendered.implicit_thinking || rendered.text.trim_end().ends_with("<think>"));
    let constraint = constraint.map(|c| {
        if parse_reasoning && !implicit_thinking && c.kind.is_json() {
            c.with_optional_thinking(parser_family)
        } else {
            c
        }
    });
    let tool_constraint = compile_tool_grammar(
        tools_slice,
        &tool_choice,
        ToolGrammarOptions {
            family: parser_family,
            parallel_tool_calls,
            allow_optional_think: parse_reasoning && !implicit_thinking,
        },
    )?;

    Ok(PreparedAnthropicPrompt {
        tmpl_msgs,
        rendered,
        constraint,
        tool_constraint,
        openai_tools,
        tool_choice,
        parallel_tool_calls,
        has_tools,
        parse_tools,
        parse_reasoning,
        implicit_thinking,
        request_bounds: vision_input::VisionPixelBounds {
            min_pixels: input.min_pixels,
            max_pixels: input.max_pixels,
        },
    })
}

pub async fn anthropic_messages_handler(
    State(state): State<ServeState>,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<AnthropicMessagesRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let guard = state.metrics.start_request(EndpointKind::AnthropicMessages);
    if let Err(err) = validate_sampling_input(&SamplingValidationInput {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        max_tokens: req.max_tokens,
        ..SamplingValidationInput::default()
    }) {
        guard.finish_err();
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
    }

    let model = req.model.unwrap_or_else(|| state.served_name.clone());
    let lora_adapter = match resolve_requested_lora(&state, &model) {
        Ok(a) => a,
        Err(resp) => return *resp,
    };
    let thinking_budget = req
        .thinking
        .as_ref()
        .filter(|th| !th.kind.eq_ignore_ascii_case("disabled"))
        .and_then(|th| th.budget_tokens)
        .filter(|&b| b > 0);
    let has_thinking = req.thinking.is_some();
    let has_effort = req
        .output_config
        .as_ref()
        .and_then(|c| c.effort.as_deref())
        .is_some();
    let prepared = match prepare_anthropic_prompt(
        &state.chat_renderer,
        state.parser_family,
        AnthropicPromptInput {
            messages: req.messages,
            system: req.system,
            tools: req.tools,
            tool_choice: req.tool_choice,
            parallel_tool_calls: req.parallel_tool_calls,
            thinking: req.thinking,
            output_config: req.output_config,
            chat_template_kwargs: crate::openai::openai_prompt::merge_chat_template_kwargs(
                state.ops.config.default_chat_template_kwargs.as_ref(),
                req.chat_template_kwargs,
                has_thinking,
                has_effort,
            ),
            min_pixels: req.min_pixels,
            max_pixels: req.max_pixels,
        },
    ) {
        Ok(p) => p,
        Err(err) => {
            guard.finish_err();
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };
    let PreparedAnthropicPrompt {
        tmpl_msgs,
        rendered,
        constraint,
        tool_constraint,
        openai_tools,
        tool_choice,
        parallel_tool_calls,
        has_tools,
        parse_tools,
        parse_reasoning,
        implicit_thinking,
        request_bounds,
    } = prepared;
    let tools_slice = openai_tools.as_deref();
    let (prompt_tokens, vision_images, mrope_positions, mrope_position_delta) =
        if vision_input::has_media(&tmpl_msgs) {
            let t_media = Instant::now();
            let media_parts = vision_input::collect_message_media_ordered(
                &tmpl_msgs,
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
                    return anthropic_error(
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
                    return anthropic_error(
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
        req.max_tokens,
        state.engine.plan().max_context,
        state.ops.config.default_max_tokens,
    ) {
        Ok(n) => n,
        Err(err) => {
            guard.finish_err();
            return err.into_anthropic_response();
        }
    };
    if let Err(msg) = validate_kv_capacity(&state, prompt_len) {
        guard.finish_err();
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }
    let anthropic_session = req
        .metadata
        .as_ref()
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str);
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
            stop_strings: req.stop_sequences.unwrap_or_default(),
            session_id: hash_session_key(anthropic_session),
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
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err);
        }
    };
    let token_mask: Option<Arc<dyn TokenMaskProvider>> = wrap_thinking_budget(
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
    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    let parser_family = state.parser_family;
    let tool_schemas = parse_tools
        .then(|| ToolParamSchemaIndex::from_raw_tools(tools_slice))
        .flatten();

    if req.stream {
        let driver = AnthropicStreamDriver::new(
            msg_id,
            model,
            prompt_len,
            OutputStreamParser::with_tool_schemas(
                parser_family,
                implicit_thinking,
                parse_reasoning,
                parse_tools,
                tool_schemas,
            ),
        );
        return stream_anthropic_sse(
            handle,
            guard,
            driver,
            t_submit,
            prompt_len,
            req_timeout,
            span,
        );
    }

    let (guard, collected) = match collect_anthropic_nonstream(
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
    let CollectedAnthropic {
        full_text,
        finish,
        matched_stop,
        completion_tokens,
        cached_tokens,
    } = collected;
    let mut parsed = parse_complete_with_finish_stop_and_tools(
        parser_family,
        &full_text,
        implicit_thinking,
        parse_reasoning,
        parse_tools,
        finish,
        matched_stop.as_deref(),
        tool_schemas,
    );
    if let Some(ref c) = constraint {
        finalize_structured_content(
            c,
            &mut parsed.content,
            "anthropic output_config.format validation warning",
        );
    }
    let resp = build_anthropic_response_with_stop(
        msg_id,
        model,
        finish,
        matched_stop,
        parsed,
        prompt_len,
        cached_tokens,
        completion_tokens,
    );
    guard.finish_ok();
    Json(resp).into_response()
}

pub(crate) struct CollectedAnthropic {
    pub full_text: String,
    pub finish: FinishReason,
    pub matched_stop: Option<String>,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

pub(crate) async fn collect_anthropic_nonstream(
    mut handle: GenerationHandle,
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    t_submit: Instant,
    timeout: (Duration, u64),
) -> Result<(ActiveRequestGuard, CollectedAnthropic), Box<Response>> {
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
        return Err(Box::new(anthropic_error(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout_error",
            format!("request exceeded configured timeout of {}s", timeout.1),
        )));
    }

    let Some(finish) = finish else {
        span.record_tokens(prompt_len, completion_tokens);
        guard.metrics().record_tokens(prompt_len, completion_tokens);
        guard.finish_err();
        return Err(Box::new(anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "stream_eof",
            "generation ended unexpectedly before completion",
        )));
    };
    if let Some((status, err_type, err_msg)) = finish_reason_error_spec(finish) {
        span.record_tokens(prompt_len, completion_tokens);
        guard.metrics().record_tokens(prompt_len, completion_tokens);
        guard.finish_err();
        return Err(Box::new(anthropic_error(status, err_type, err_msg)));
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
        CollectedAnthropic {
            full_text,
            finish,
            matched_stop,
            completion_tokens,
            cached_tokens,
        },
    ))
}

#[cfg(test)]
#[path = "anthropic_tests.rs"]
mod tests;
