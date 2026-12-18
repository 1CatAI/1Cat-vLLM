// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — OpenAI Chat Completions, Completions & Tokenize request/response DTOs.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use onecat_engine::{FinishReason, GenerationHandle, OnecatEngine, TokenLogprobInfo, TokenOutput};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::chat_template::{
    TemplateFunctionCall, TemplateMessage, TemplateToolCall, media_to_images,
    try_extract_content_and_media,
};
use crate::grammar::ResponseFormat;
use crate::metrics::{ActiveRequestGuard, ServeMetrics};
use crate::openai_multi_stream::CompletionOffsetTracker;
use crate::otel::ActiveRequestSpan;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
    #[serde(default)]
    pub continuous_usage_stats: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<Value>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Option<Vec<Value>>,
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn into_template_message(self) -> TemplateMessage {
        self.try_into_template_message()
            .unwrap_or_else(|_| TemplateMessage::simple("user", ""))
    }

    pub fn try_into_template_messages(
        msgs: Vec<ChatMessage>,
    ) -> Result<Vec<TemplateMessage>, String> {
        msgs.into_iter()
            .map(Self::try_into_template_message)
            .collect()
    }

    pub fn try_into_template_message(self) -> Result<TemplateMessage, String> {
        let (text, media) = try_extract_content_and_media(self.content.as_ref())?;
        let images = media_to_images(&media);
        let tool_calls = self.tool_calls.map(|calls| {
            calls
                .into_iter()
                .filter_map(|c| {
                    let id = c
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("call_0")
                        .to_string();
                    let fn_obj = c.get("function")?;
                    let name = fn_obj.get("name").and_then(Value::as_str)?.to_string();
                    let raw_args = fn_obj
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(Map::new()));
                    let arguments = match raw_args {
                        Value::String(s) => {
                            serde_json::from_str::<Value>(&s).unwrap_or(Value::String(s))
                        }
                        other => other,
                    };
                    Some(TemplateToolCall {
                        id,
                        kind: "function".to_string(),
                        function: TemplateFunctionCall { name, arguments },
                    })
                })
                .collect::<Vec<_>>()
        });
        let role = if self.role == "developer" {
            "system".to_string()
        } else {
            self.role
        };
        Ok(TemplateMessage {
            role,
            content: text,
            name: self.name,
            tool_call_id: self.tool_call_id,
            tool_calls: tool_calls.filter(|v| !v.is_empty()),
            reasoning_content: self.reasoning_content,
            images,
            media,
            response_items: Vec::new(),
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    pub stop: Option<StopParam>,
    pub seed: Option<u64>,
    pub stream_options: Option<StreamOptions>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<ResponseFormat>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    #[serde(default, alias = "thinking_budget", alias = "max_thinking_tokens")]
    pub thinking_token_budget: Option<usize>,
    #[serde(default)]
    pub thinking: Option<crate::anthropic_types::AnthropicThinkingConfig>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub n: Option<usize>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub return_token_ids: Option<bool>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    pub priority: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    List(Vec<String>),
    TokenIds(Vec<i32>),
    TokenIdLists(Vec<Vec<i32>>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedPrompt {
    Text(String),
    TokenIds(Vec<i32>),
}

impl PromptInput {
    /// Resolves any OpenAI `/v1/completions` `prompt` form into a non-empty ordered batch.
    /// Explicitly rejects empty prompt arrays (`[]`) or empty inner token lists (`[[]]`) instead
    /// of silently truncating to the first element.
    pub fn resolve_all(self) -> Result<Vec<ResolvedPrompt>, &'static str> {
        match self {
            Self::Text(s) => Ok(vec![ResolvedPrompt::Text(s)]),
            Self::List(v) => {
                if v.is_empty() {
                    return Err("prompt list must not be empty");
                }
                Ok(v.into_iter().map(ResolvedPrompt::Text).collect())
            }
            Self::TokenIds(ids) => {
                if ids.is_empty() {
                    return Err("prompt token_ids must not be empty");
                }
                Ok(vec![ResolvedPrompt::TokenIds(ids)])
            }
            Self::TokenIdLists(v) => {
                if v.is_empty() {
                    return Err("prompt list must not be empty");
                }
                if v.iter().any(Vec::is_empty) {
                    return Err("prompt token_ids element must not be empty");
                }
                Ok(v.into_iter().map(ResolvedPrompt::TokenIds).collect())
            }
        }
    }
}

/// OpenAI `/v1/completions` accepts either an integer count (`"logprobs": 5`) or a boolean
/// (`"logprobs": true` paired with optional `"top_logprobs"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum CompletionLogprobsParam {
    Bool(bool),
    Count(usize),
}

impl CompletionLogprobsParam {
    pub fn resolve(self, top_logprobs: Option<usize>) -> (Option<bool>, Option<usize>) {
        match self {
            Self::Bool(b) => (Some(b), top_logprobs),
            Self::Count(n) => (Some(true), Some(top_logprobs.unwrap_or(n).max(n))),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: PromptInput,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub stop: Option<StopParam>,
    pub seed: Option<u64>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub logprobs: Option<CompletionLogprobsParam>,
    pub top_logprobs: Option<usize>,
    pub n: Option<usize>,
    pub echo: Option<bool>,
    pub suffix: Option<String>,
    pub best_of: Option<usize>,
    pub return_token_ids: Option<bool>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    pub priority: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<ResponseFormat>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub add_generation_prompt: Option<bool>,
    pub return_token_strs: Option<bool>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizeResponse {
    pub count: usize,
    pub max_model_len: usize,
    pub tokens: Vec<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_strs: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

impl Usage {
    pub fn with_cache(
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    ) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: cached_tokens.min(prompt_tokens),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OpenAiFunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OpenAiToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: OpenAiFunctionCallDelta,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoiceMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatChoiceMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<i32>>,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<i32>>,
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub logprobs: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<i32>>,
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub max_model_len: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub ready_secs: f64,
    pub model: String,
    pub plan_summary: String,
    pub kv_blocks_free: usize,
    pub kv_blocks_total: usize,
    pub running_reqs: usize,
    pub waiting_reqs: usize,
}

/// Legacy helper retained for compatibility: formats OpenAI messages in Qwen ChatML.
pub fn format_qwen_chatml(messages: Vec<ChatMessage>) -> String {
    let mut out = String::new();
    for msg in messages {
        let tm = msg.into_template_message();
        out.push_str("<|im_start|>");
        out.push_str(&tm.role);
        out.push('\n');
        out.push_str(&tm.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub(crate) fn openai_error(
    status: StatusCode,
    err_type: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": status.as_u16()
            }
        })),
    )
        .into_response()
}

pub(crate) fn openai_stream_eof_error(
    guard: ActiveRequestGuard,
    span: &ActiveRequestSpan,
    prompt_len: usize,
    completion_tokens: usize,
) -> Response {
    span.record_tokens(prompt_len, completion_tokens);
    guard.metrics().record_tokens(prompt_len, completion_tokens);
    guard.finish_err();
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "stream_eof",
        "generation ended unexpectedly before completion",
    )
}

pub(crate) fn inject_constraint_instruction(
    messages: &mut Vec<TemplateMessage>,
    instruction: &str,
) {
    if let Some(first) = messages.first_mut()
        && first.role == "system"
    {
        if !first.content.is_empty() {
            first.content.push_str("\n\n");
        }
        first.content.push_str(instruction);
        return;
    }
    messages.insert(0, TemplateMessage::simple("system", instruction));
}

/// Derives per-choice seeds (`base + choice_idx`) for `n >= 1` choices.
/// Uses the caller's explicit `base_seed` deterministically, or a fresh random base when omitted.
pub fn derive_choice_seeds(base_seed: Option<u64>, n: usize) -> Vec<u64> {
    let count = n.clamp(1, crate::sampling_defaults::MAX_CHOICES_N);
    let base = base_seed.unwrap_or_else(crate::sampling_defaults::random_request_seed);
    (0..count).map(|i| base.wrapping_add(i as u64)).collect()
}

/// Formats a single sampled token's logprobs entry for OpenAI Chat Completions using a caller
/// decoder that yields `(raw_label, raw_content_bytes)` (`None` bytes for special tokens).
pub(crate) fn format_chat_token_logprob_with(
    tok: &TokenOutput,
    mut decode_token: impl FnMut(i32) -> (String, Option<Vec<u8>>),
) -> Option<Value> {
    let lp = tok.logprob_info.as_ref()?;
    let top_list: Vec<Value> = lp
        .top_logprobs
        .iter()
        .map(|&(tid, v)| {
            let (s, bytes) = decode_token(tid);
            json!({ "token": s, "logprob": v, "bytes": bytes })
        })
        .collect();
    let (chosen_tok, chosen_bytes) = if tok.token_id >= 0 {
        decode_token(tok.token_id)
    } else {
        (
            tok.text_delta.clone(),
            Some(tok.text_delta.as_bytes().to_vec()),
        )
    };
    Some(json!({
        "token": chosen_tok,
        "logprob": lp.logprob,
        "bytes": chosen_bytes,
        "top_logprobs": top_list,
    }))
}

/// Formats a single sampled token's logprobs entry for OpenAI Chat Completions (sync & SSE).
pub(crate) fn format_chat_token_logprob(engine: &OnecatEngine, tok: &TokenOutput) -> Option<Value> {
    format_chat_token_logprob_with(tok, |tid| engine.decode_token_with_raw_bytes(tid))
}

/// Builds the per-token `{ token_str: logprob }` map for OpenAI `/v1/completions` `top_logprobs`.
/// When multiple byte-level BPE tokens decode to the same string (e.g. U+FFFD for split UTF-8
/// fragments), preserves the highest logprob rather than letting a lower-ranked tail token clobber it.
pub(crate) fn format_completion_top_logprobs_with(
    lp: &TokenLogprobInfo,
    mut decode_token: impl FnMut(i32) -> String,
) -> Map<String, Value> {
    let mut top_map = Map::with_capacity(lp.top_logprobs.len());
    for &(tid, v) in &lp.top_logprobs {
        let s = decode_token(tid);
        match top_map.get(&s).and_then(Value::as_f64) {
            Some(prev) if prev >= f64::from(v) => {}
            _ => {
                top_map.insert(s, json!(v));
            }
        }
    }
    top_map
}

/// Formats a single sampled token's logprobs payload for OpenAI Completions SSE chunks
/// using a caller-supplied token decoder.
#[cfg(test)]
pub(crate) fn format_completion_token_logprob_with(
    tok: &TokenOutput,
    text_offset: usize,
    mut decode_token: impl FnMut(i32) -> String,
) -> Option<Value> {
    let lp = tok.logprob_info.as_ref()?;
    let token_str = if tok.token_id >= 0 {
        decode_token(tok.token_id)
    } else {
        tok.text_delta.clone()
    };
    let top_map = format_completion_top_logprobs_with(lp, decode_token);
    Some(json!({
        "text_offset": [text_offset],
        "tokens": [token_str],
        "token_logprobs": [lp.logprob],
        "top_logprobs": [Value::Object(top_map)],
    }))
}

/// Builds the aggregated OpenAI `/v1/completions` `logprobs` JSON object for non-streaming choices.
pub(crate) fn build_completion_logprobs(
    tokens: &[String],
    token_logprobs: &[f32],
    top_logprobs: &[Map<String, Value>],
    text_offsets: &[usize],
) -> Option<Value> {
    (!tokens.is_empty()).then(|| {
        let top_values: Vec<Value> = top_logprobs.iter().cloned().map(Value::Object).collect();
        json!({
            "text_offset": text_offsets,
            "tokens": tokens,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_values,
        })
    })
}

fn observe_tok_timing(
    metrics: &ServeMetrics,
    t_submit: Instant,
    first_tok_t: &mut Option<Instant>,
    last_tok_t: &mut Option<Instant>,
) {
    let now = Instant::now();
    match *last_tok_t {
        None => {
            *first_tok_t = Some(now);
            metrics.observe_ttft(now.duration_since(t_submit));
        }
        Some(prev) => metrics.observe_tpot(now.duration_since(prev)),
    }
    *last_tok_t = Some(now);
}

#[derive(Default)]
pub(crate) struct CollectedChatChoice {
    pub full_text: String,
    pub finish: Option<FinishReason>,
    pub matched_stop: Option<String>,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub token_ids: Vec<i32>,
    pub logprobs_content: Vec<Value>,
    pub first_tok_t: Option<Instant>,
    pub last_tok_t: Option<Instant>,
}

pub(crate) async fn collect_chat_handle(
    handle: GenerationHandle,
    engine: Arc<OnecatEngine>,
    metrics: Arc<ServeMetrics>,
    want_logprobs: bool,
    want_token_ids: bool,
    t_submit: Instant,
) -> CollectedChatChoice {
    collect_chat_handle_with(
        handle,
        metrics,
        want_logprobs,
        want_token_ids,
        t_submit,
        |tid| engine.decode_token_with_raw_bytes(tid),
    )
    .await
}

pub(crate) async fn collect_chat_handle_with(
    mut handle: GenerationHandle,
    metrics: Arc<ServeMetrics>,
    want_logprobs: bool,
    want_token_ids: bool,
    t_submit: Instant,
    mut decode: impl FnMut(i32) -> (String, Option<Vec<u8>>),
) -> CollectedChatChoice {
    let mut out = CollectedChatChoice::default();
    while let Some(tok) = handle.next_token().await {
        observe_tok_timing(
            &metrics,
            t_submit,
            &mut out.first_tok_t,
            &mut out.last_tok_t,
        );
        out.cached_tokens = out.cached_tokens.max(tok.cached_tokens);
        if want_token_ids && tok.token_id >= 0 {
            out.token_ids.push(tok.token_id);
        }
        if want_logprobs && let Some(entry) = format_chat_token_logprob_with(&tok, &mut decode) {
            out.logprobs_content.push(entry);
        }
        out.full_text.push_str(&tok.text_delta);
        out.completion_tokens = tok.completion_tokens;
        if tok.matched_stop.is_some() {
            out.matched_stop = tok.matched_stop;
        }
        if let Some(fr) = tok.finish_reason {
            out.finish = Some(fr);
            break;
        }
    }
    out
}

#[derive(Default)]
pub(crate) struct CollectedCompletionChoice {
    pub full_text: String,
    pub finish: Option<FinishReason>,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub token_ids: Vec<i32>,
    pub lp_tokens: Vec<String>,
    pub lp_vals: Vec<f32>,
    pub lp_top_logprobs: Vec<Map<String, Value>>,
    pub lp_text_offsets: Vec<usize>,
    pub first_tok_t: Option<Instant>,
    pub last_tok_t: Option<Instant>,
}

pub(crate) async fn collect_completion_handle(
    handle: GenerationHandle,
    engine: Arc<OnecatEngine>,
    metrics: Arc<ServeMetrics>,
    want_logprobs: bool,
    want_token_ids: bool,
    initial_offset: usize,
    t_submit: Instant,
) -> CollectedCompletionChoice {
    collect_completion_handle_with(
        handle,
        metrics,
        want_logprobs,
        want_token_ids,
        initial_offset,
        t_submit,
        |tid| engine.decode_raw(&[tid]).unwrap_or_default(),
        |ids| engine.decode(ids).unwrap_or_default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn collect_completion_handle_with(
    mut handle: GenerationHandle,
    metrics: Arc<ServeMetrics>,
    want_logprobs: bool,
    want_token_ids: bool,
    initial_offset: usize,
    t_submit: Instant,
    mut raw: impl FnMut(i32) -> String,
    mut slice: impl FnMut(&[i32]) -> String,
) -> CollectedCompletionChoice {
    let mut out = CollectedCompletionChoice::default();
    let mut offset_tracker = CompletionOffsetTracker::with_initial_offset(initial_offset);
    while let Some(tok) = handle.next_token().await {
        observe_tok_timing(
            &metrics,
            t_submit,
            &mut out.first_tok_t,
            &mut out.last_tok_t,
        );
        out.cached_tokens = out.cached_tokens.max(tok.cached_tokens);
        if want_token_ids && tok.token_id >= 0 {
            out.token_ids.push(tok.token_id);
        }
        if want_logprobs && let Some(ref lp) = tok.logprob_info {
            let (chosen_tok, tok_offset) =
                offset_tracker.next_token_label_and_offset(&tok, &mut raw, &mut slice);
            out.lp_tokens.push(chosen_tok);
            out.lp_vals.push(lp.logprob);
            out.lp_top_logprobs
                .push(format_completion_top_logprobs_with(lp, &mut raw));
            out.lp_text_offsets.push(tok_offset);
        }
        out.full_text.push_str(&tok.text_delta);
        out.completion_tokens = tok.completion_tokens;
        if let Some(fr) = tok.finish_reason {
            out.finish = Some(fr);
            break;
        }
    }
    out
}
