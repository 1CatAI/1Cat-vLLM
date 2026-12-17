// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Production Axum HTTP/SSE server (OpenAI, Responses, Anthropic, Tokenize, Prometheus, Router).

pub mod anthropic;
mod anthropic_stream;
mod anthropic_types;
pub mod chat_template;
mod chat_template_pycompat;
mod chat_templates_builtin;
mod chat_templates_deepseek;
pub mod embeddings;
pub mod grammar;
mod grammar_tok;
mod json_extract;
pub mod lora_api;
mod media_parse;
pub mod media_policy;
pub mod metrics;
mod metrics_spec;
pub mod openai;
mod openai_completion_stream;
mod openai_multi_stream;
mod openai_stream;
mod openai_types;
pub mod ops_middleware;
pub mod otel;
pub mod parsers;
pub mod responses;
mod responses_stream;
pub mod router;
mod router_hash;
mod router_proxy;
pub mod sampling_defaults;
pub mod status;
pub mod vision_input;

use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use llguidance::ParserFactory;
use onecat_engine::OnecatEngine;
use onecat_engine::engine::RadixDigestInfo;
use onecat_engine::request::TokenMaskProvider;
use onecat_vision::VisionModelMetadata;
use serde_json::json;
use tokio::net::TcpListener;
use tracing::info;

use crate::anthropic::anthropic_messages_handler;
use crate::chat_template::ChatTemplateRenderer;
use crate::chat_templates_deepseek::is_deepseek_v41_ident;
use crate::embeddings::embeddings_handler;
use crate::grammar::{
    SingleToolStopMask, StructuredConstraint, ToolChoice, should_use_single_tool_stop_mask,
};
use crate::grammar_tok::build_parser_factory_for_mask;
use crate::metrics::ServeMetrics;
use crate::openai::{
    HealthResponse, ModelCard, ModelListResponse, chat_completions_handler, completions_handler,
    tokenize_handler,
};
use crate::openai_types::openai_error;
use crate::ops_middleware::{
    OpsState, apply_ops_layers, health_status, ready_response, shutdown_signal_with_drain,
};
use crate::parsers::ParserFamily;
use crate::responses::responses_handler;
use crate::sampling_defaults::{
    DefaultSamplingConfig, find_close_think_token_for_family, find_open_think_token_for_family,
};

pub use crate::media_policy::MediaSecurityPolicy;
pub use crate::ops_middleware::ServeOpsConfig;
pub use crate::otel::{
    ActiveRequestSpan, OtelConfig, OtelExporter, RequestSpanRecorder, TraceContext,
};
pub use crate::router::RouterConfig;

type CachedGrammarFactory = Result<(Arc<ParserFactory>, usize, bool), String>;

/// Shared immutable HTTP serving state cloned across Axum handlers.
#[derive(Clone)]
pub struct ServeState {
    pub engine: Arc<OnecatEngine>,
    pub served_name: String,
    pub chat_renderer: Arc<ChatTemplateRenderer>,
    pub parser_family: ParserFamily,
    pub metrics: Arc<ServeMetrics>,
    pub ops: Arc<OpsState>,
    pub vision_meta: VisionModelMetadata,
    pub http_client: reqwest::Client,
    pub created_unix: u64,
    pub default_sampling: DefaultSamplingConfig,
    pub close_think_token: Option<(i32, &'static str)>,
    pub open_think_token: Option<i32>,
    vocab_pieces: Arc<Vec<String>>,
    eos_token_ids: Vec<u32>,
    grammar_factory: Arc<OnceLock<CachedGrammarFactory>>,
    qwen4_tool_factory: Arc<OnceLock<CachedGrammarFactory>>,
}

/// Backwards-compatible alias for `ServeState`.
pub type AppState = ServeState;

impl ServeState {
    pub fn new(engine: Arc<OnecatEngine>, served_name: String) -> Self {
        Self::with_ops(engine, served_name, ServeOpsConfig::default())
    }

    pub fn with_ops(
        engine: Arc<OnecatEngine>,
        served_name: String,
        ops_cfg: ServeOpsConfig,
    ) -> Self {
        let model_cfg = engine.model_config();
        let family_str = model_cfg.family.as_str();
        let arch_hint =
            resolve_arch_family_hint(family_str, &model_cfg.architecture, &model_cfg.model_type);
        let cfg = engine.config();
        let chat_renderer = Arc::new(ChatTemplateRenderer::from_model_paths(
            &cfg.model_path,
            &cfg.pack_dir,
            arch_hint,
            &served_name,
        ));
        let parser_family = ParserFamily::detect(arch_hint, &served_name);
        let vision_meta = VisionModelMetadata::from_model_dirs(&cfg.model_path, &cfg.pack_dir);
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_default();
        let default_sampling = DefaultSamplingConfig::from_model_dirs_for_family(
            &cfg.model_path,
            &cfg.pack_dir,
            arch_hint,
            ops_cfg.default_greedy,
        );
        let vocab_pieces = Arc::new(engine.vocab_pieces());
        let eos_token_ids: Vec<u32> = engine
            .eos_token_ids()
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        let close_think_token = find_close_think_token_for_family(&vocab_pieces, parser_family);
        let open_think_token = find_open_think_token_for_family(&vocab_pieces, parser_family);
        let metrics = Arc::new(ServeMetrics::new());
        let engine_weak = Arc::downgrade(&engine);
        let alive_probe = Arc::new(move || engine_weak.upgrade().is_some_and(|e| e.is_alive()));
        let ops = Arc::new(
            OpsState::new(ops_cfg, Arc::clone(&metrics)).with_engine_alive_probe(alive_probe),
        );
        ops.set_sleeping(engine.is_sleeping());
        info!(
            model = %served_name,
            family = family_str,
            arch_hint,
            template_family = chat_renderer.fallback_family().as_str(),
            parser = parser_family.as_str(),
            hf_chat_template = chat_renderer.has_hf_template(),
            default_temperature = ?default_sampling.temperature,
            default_top_p = ?default_sampling.top_p,
            auth_enabled = ops.config.api_key.is_some(),
            max_body_bytes = ops.config.max_body_bytes,
            max_queue_depth = ops.config.max_queue_depth,
            request_timeout_secs = ops.config.request_timeout_secs,
            "initialized onecat-serve state"
        );
        Self {
            engine,
            served_name,
            chat_renderer,
            parser_family,
            metrics,
            ops,
            vision_meta,
            http_client,
            created_unix: unix_now(),
            default_sampling,
            close_think_token,
            open_think_token,
            vocab_pieces,
            eos_token_ids,
            grammar_factory: Arc::new(OnceLock::new()),
            qwen4_tool_factory: Arc::new(OnceLock::new()),
        }
    }

    pub fn with_parser_family(mut self, parser_family: ParserFamily) -> Self {
        self.close_think_token =
            find_close_think_token_for_family(&self.vocab_pieces, parser_family);
        self.open_think_token = find_open_think_token_for_family(&self.vocab_pieces, parser_family);
        self.parser_family = parser_family;
        self
    }

    /// Lazily initializes a shared `llguidance::ParserFactory` per token policy and compiles
    /// a per-request `LlGuidanceConstraint` ready for `OnecatEngine::submit_constrained`.
    pub fn prepare_token_mask(
        &self,
        constraint: &StructuredConstraint,
        implicit_thinking: bool,
    ) -> Result<Arc<dyn TokenMaskProvider>, String> {
        // User-supplied grammars must never inherit the XML tool token policy.
        let cache = if constraint.qwen4_tool_tokens {
            &self.qwen4_tool_factory
        } else {
            &self.grammar_factory
        };
        let cached = cache.get_or_init(|| {
            let cfg = self.engine.config();
            let factory = build_parser_factory_for_mask(
                &cfg.model_path,
                &cfg.pack_dir,
                &self.vocab_pieces,
                &self.eos_token_ids,
                constraint.qwen4_tool_tokens,
            )?;
            Ok((
                factory,
                self.vocab_pieces.len(),
                !self.eos_token_ids.is_empty(),
            ))
        });
        let (factory, vocab_size, has_eos) = cached.as_ref().map_err(Clone::clone)?;
        let llg = constraint.instantiate(factory, *vocab_size, *has_eos, implicit_thinking)?;
        Ok(Arc::new(llg))
    }

    /// Builds a lightweight, zero-BPE-distortion `SingleToolStopMask` enforcing
    /// `parallel_tool_calls: false` under `tool_choice: "auto"`.
    pub fn prepare_single_tool_stop_mask(
        &self,
        implicit_thinking: bool,
    ) -> Arc<dyn TokenMaskProvider> {
        Arc::new(SingleToolStopMask::new(
            self.parser_family,
            self.eos_token_ids.clone(),
            Arc::clone(&self.vocab_pieces),
            implicit_thinking,
        ))
    }

    /// Resolves the active per-request `TokenMaskProvider`, using `llguidance` for explicit
    /// `response_format` or mandatory `tool_choice` and `SingleToolStopMask` for
    /// `tool_choice: "auto"` + `parallel_tool_calls: false`.
    pub fn prepare_request_token_mask(
        &self,
        active_constraint: Option<&StructuredConstraint>,
        has_tools: bool,
        tool_choice: &ToolChoice,
        parallel_tool_calls: bool,
        implicit_thinking: bool,
    ) -> Result<Option<Arc<dyn TokenMaskProvider>>, String> {
        if let Some(c) = active_constraint {
            return self.prepare_token_mask(c, implicit_thinking).map(Some);
        }
        if should_use_single_tool_stop_mask(has_tools, tool_choice, parallel_tool_calls, false) {
            return Ok(Some(self.prepare_single_tool_stop_mask(implicit_thinking)));
        }
        Ok(None)
    }
}

pub fn build_router_from_state(state: ServeState) -> Router {
    let ops = Arc::clone(&state.ops);
    let router = Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(status::anthropic_count_tokens_handler),
        )
        .route("/v1/1cat/status", get(status::onecat_status_handler))
        .route(
            "/v1/sm70/acceleration",
            get(status::sm70_acceleration_handler),
        )
        .route("/v1/radix_digest", get(radix_digest_handler))
        .route("/v1/sleep", post(sleep_handler))
        .route("/v1/wake", post(wake_handler))
        .route("/v1/sleep_status", get(sleep_status_handler))
        .route(
            "/v1/load_lora_adapter",
            post(lora_api::load_lora_adapter_handler),
        )
        .route(
            "/v1/unload_lora_adapter",
            post(lora_api::unload_lora_adapter_handler),
        )
        .route("/tokenize", post(tokenize_handler))
        .route("/metrics", get(metrics_handler))
        .with_state(state);
    apply_ops_layers(router, ops)
}

pub fn build_router_with_name(engine: Arc<OnecatEngine>, served_name: String) -> Router {
    let state = ServeState::new(engine, served_name);
    build_router_from_state(state)
}

pub fn build_router(engine: Arc<OnecatEngine>) -> Router {
    let served_name = engine.served_name();
    build_router_with_name(engine, served_name)
}

/// Launches the HTTP/SSE API server using `engine.served_name()` and default ops settings.
pub async fn serve(engine: Arc<OnecatEngine>, host: &str, port: u16) -> Result<()> {
    serve_with_ops(engine, host, port, ServeOpsConfig::default()).await
}

/// Launches the HTTP/SSE API server with explicit production ops settings.
pub async fn serve_with_ops(
    engine: Arc<OnecatEngine>,
    host: &str,
    port: u16,
    ops_cfg: ServeOpsConfig,
) -> Result<()> {
    let served_name = engine.served_name();
    serve_http_with_ops(engine, served_name, host, port, ops_cfg).await
}

/// Launches the HTTP/SSE API server with an explicit `served_name` and default ops settings.
pub async fn serve_http(
    engine: Arc<OnecatEngine>,
    served_name: String,
    host: &str,
    port: u16,
) -> Result<()> {
    serve_http_with_ops(engine, served_name, host, port, ServeOpsConfig::default()).await
}

/// Launches the HTTP/SSE API server with explicit `served_name` and production ops middleware.
pub async fn serve_http_with_ops(
    engine: Arc<OnecatEngine>,
    served_name: String,
    host: &str,
    port: u16,
    ops_cfg: ServeOpsConfig,
) -> Result<()> {
    let state = ServeState::with_ops(engine, served_name.clone(), ops_cfg);
    let ops = Arc::clone(&state.ops);
    let app = build_router_from_state(state);
    let listener = TcpListener::bind((host, port)).await?;
    let addr = listener.local_addr()?;
    info!(%addr, model = %served_name, version = env!("CARGO_PKG_VERSION"), "1Cat-vLLM API server listening");
    println!(
        concat!(
            "[1Cat-vLLM ",
            env!("CARGO_PKG_VERSION"),
            " SERVE] listening on http://{} (model={}, endpoints: /health, /ready, /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/responses, /v1/messages, /v1/messages/count_tokens, /v1/1cat/status, /v1/sm70/acceleration, /v1/radix_digest, /v1/sleep, /v1/wake, /v1/sleep_status, /v1/load_lora_adapter, /v1/unload_lora_adapter, /tokenize, /metrics)"
        ),
        addr, served_name
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal_with_drain(ops))
        .await?;
    Ok(())
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

async fn health_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        state.ops.set_engine_unavailable(true);
    }
    let (code, status) = health_status(&state.ops);
    let st = state.engine.stats();
    let plan = state.engine.plan();
    let plan_summary = format!(
        "TP{} {} {} kv={}({} blk) graphs={:?}",
        plan.tp_size,
        plan.sm_version,
        plan.kernels.gemm,
        plan.kernels.kv_codec,
        st.kv_blocks_total,
        state.engine.startup().captured_buckets
    );
    let body = HealthResponse {
        status,
        ready_secs: st.ready_secs,
        model: state.served_name.clone(),
        plan_summary,
        kv_blocks_free: st.kv_blocks_free,
        kv_blocks_total: st.kv_blocks_total,
        running_reqs: st.running_reqs,
        waiting_reqs: st.waiting_reqs,
    };
    (code, Json(body)).into_response()
}

async fn ready_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        state.ops.set_engine_unavailable(true);
    } else {
        state.ops.set_sleeping(state.engine.is_sleeping());
    }
    ready_response(&state.ops, &state.served_name)
}

async fn sleep_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    // Immediately mark sleeping so /ready and inference endpoints return 503 while in-flight
    // requests drain cleanly inside `OnecatEngine::sleep()`.
    state.ops.set_sleeping(true);
    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.sleep()).await {
        Ok(Ok(report)) => {
            state.ops.set_sleeping(report.sleeping);
            (StatusCode::OK, Json(report)).into_response()
        }
        Ok(Err(e)) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sleep_error",
                format!("failed to enter sleep mode: {e}"),
            )
        }
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sleep_error",
                format!("sleep task failed: {e}"),
            )
        }
    }
}

async fn wake_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.wake()).await {
        Ok(Ok(report)) => {
            state.ops.set_sleeping(report.sleeping);
            (StatusCode::OK, Json(report)).into_response()
        }
        Ok(Err(e)) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "wake_error",
                format!("failed to wake from sleep mode: {e}"),
            )
        }
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "wake_error",
                format!("wake task failed: {e}"),
            )
        }
    }
}

async fn radix_digest_handler(State(state): State<ServeState>) -> Json<RadixDigestInfo> {
    Json(state.engine.radix_digest_info())
}

async fn sleep_status_handler(State(state): State<ServeState>) -> Response {
    let sleeping = state.engine.is_sleeping();
    state.ops.set_sleeping(sleeping);
    (StatusCode::OK, Json(json!({ "sleeping": sleeping }))).into_response()
}

async fn models_handler(State(state): State<ServeState>) -> Json<ModelListResponse> {
    let max_model_len = state.engine.plan().max_context;
    let adapters = state.engine.list_lora_adapters();
    let mut data = Vec::with_capacity(1 + adapters.len());
    data.push(ModelCard {
        id: state.served_name.clone(),
        object: "model",
        created: state.created_unix,
        owned_by: "1cat-vllm",
        max_model_len,
    });
    for adapter in adapters {
        data.push(ModelCard {
            id: adapter.name,
            object: "model",
            created: state.created_unix,
            owned_by: "1cat-lora",
            max_model_len,
        });
    }
    Json(ModelListResponse {
        object: "list",
        data,
    })
}

async fn metrics_handler(State(state): State<ServeState>) -> Response {
    let st = state.engine.stats();
    let plan = state.engine.plan();
    let spec = metrics::SpecDecodeMetricInfo {
        method: plan.accel.spec.policy.method(),
        policy: plan.accel.spec.policy.as_str(),
        dynamic: plan.spec_dynamic,
        active: plan.accel.spec.active,
    };
    let moe = metrics::MoeAccelMetricInfo {
        quant: plan.quant_scheme.as_str(),
        policy: plan.accel.moe.policy.as_str(),
        kernel: &plan.kernels.moe,
        active: plan.accel.moe.active,
    };
    let body = metrics::render_prometheus_with_accel(
        &st,
        Some(&state.metrics),
        Some(spec),
        Some(moe),
        &state.served_name,
    );
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

/// Resolves the authoritative architecture/family identifier from `ModelConfig` metadata so
/// known architectures always lock template, reasoning, and tool parsing regardless of
/// `--served-name`, while refining shared runner families (`qwen35_dense` -> `llama`/unknown,
/// `deepseek_v41` -> `deepseek_v32` for explicit V3/V3.2/V4 checkpoints).
pub(crate) fn resolve_arch_family_hint<'a>(
    family_str: &'a str,
    architecture: &'a str,
    model_type: &'a str,
) -> &'a str {
    let arch_l = architecture.trim().to_ascii_lowercase();
    let mtype_l = model_type.trim().to_ascii_lowercase();
    let fam_l = family_str.trim().to_ascii_lowercase();

    if fam_l.contains("deepseek") {
        if is_deepseek_v41_ident(&arch_l) || is_deepseek_v41_ident(&mtype_l) {
            return "deepseek_v41";
        }
        let explicit_non_v41_ds = (arch_l.contains("deepseek") || mtype_l.contains("deepseek"))
            && (arch_l.contains("v3")
                || mtype_l.contains("v3")
                || arch_l.contains("v4")
                || mtype_l.contains("v4")
                || arch_l.contains("v2")
                || mtype_l.contains("v2"));
        if explicit_non_v41_ds {
            return "deepseek_v32";
        }
        return family_str;
    }

    if fam_l == "qwen35_dense" {
        if arch_l.is_empty() && mtype_l.is_empty() {
            return family_str;
        }
        if arch_l.contains("qwen") || mtype_l.contains("qwen") {
            return family_str;
        }
        if arch_l.contains("llama") || mtype_l.contains("llama") {
            return "llama";
        }
        if !model_type.trim().is_empty() {
            return model_type.trim();
        }
        return architecture.trim();
    }

    family_str
}

#[cfg(test)]
mod vision_validation_tests;

#[cfg(test)]
mod family_priority_tests {
    use super::resolve_arch_family_hint;
    use crate::chat_template::TemplateFamily;
    use crate::parsers::{ParserFamily, ReasoningStyle, ToolParserKind};

    #[test]
    fn known_architectures_ignore_conflicting_served_aliases() {
        let cases = [
            // Qwen3.8-27B / Qwen3.5 / Qwen2.5 under adversarial DeepSeek / Gemma / Inkling / Qwen4 aliases
            (
                "qwen35_dense",
                "Qwen3_5ForConditionalGeneration",
                "qwen3_5",
                "deepseek-flash",
                TemplateFamily::QwenChatMl,
                ParserFamily::Qwen,
                ToolParserKind::HermesQwen,
            ),
            (
                "qwen35_dense",
                "Qwen3_5ForConditionalGeneration",
                "qwen3_5",
                "deepseek-v4.1",
                TemplateFamily::QwenChatMl,
                ParserFamily::Qwen,
                ToolParserKind::HermesQwen,
            ),
            (
                "qwen35_dense",
                "Qwen3_5ForConditionalGeneration",
                "qwen3_5",
                "rsi-qwen",
                TemplateFamily::QwenChatMl,
                ParserFamily::Qwen,
                ToolParserKind::HermesQwen,
            ),
            (
                "qwen35_dense",
                "Qwen2ForCausalLM",
                "qwen2",
                "gemma-4-compat",
                TemplateFamily::QwenChatMl,
                ParserFamily::Qwen,
                ToolParserKind::HermesQwen,
            ),
            (
                "qwen35_dense",
                "Qwen3_5ForConditionalGeneration",
                "qwen3_5",
                "qwen4-compat",
                TemplateFamily::QwenChatMl,
                ParserFamily::Qwen,
                ToolParserKind::HermesQwen,
            ),
            // Qwen4 MoE under DeepSeek / Qwen3 aliases
            (
                "qwen4_moe",
                "Qwen4MoeForConditionalGeneration",
                "qwen4_moe",
                "deepseek-flash",
                TemplateFamily::Qwen4,
                ParserFamily::Qwen4,
                ToolParserKind::HermesQwen,
            ),
            // Real DeepSeek-V4.1 under Qwen / neutral / Claude aliases
            (
                "deepseek_v41",
                "DeepseekV41ForCausalLM",
                "deepseek_v41",
                "rsi-qwen",
                TemplateFamily::DeepSeekV41,
                ParserFamily::DeepSeekV41,
                ToolParserKind::DeepSeekV41,
            ),
            (
                "deepseek_v41",
                "DSparkDeepseekV41ForCausalLM",
                "deepseek_v41_text",
                "claude-sonnet-4-5",
                TemplateFamily::DeepSeekV41,
                ParserFamily::DeepSeekV41,
                ToolParserKind::DeepSeekV41,
            ),
            // Real DeepSeek-V3 / V3.2 under Qwen / V4.1 aliases
            (
                "deepseek_v41",
                "DeepseekV3ForCausalLM",
                "deepseek_v3",
                "rsi-qwen",
                TemplateFamily::DeepSeekV32,
                ParserFamily::DeepSeekV32,
                ToolParserKind::DeepSeekV32V4,
            ),
            (
                "deepseek_v41",
                "DeepseekV3ForCausalLM",
                "deepseek_v32",
                "deepseek-v4.1",
                TemplateFamily::DeepSeekV32,
                ParserFamily::DeepSeekV32,
                ToolParserKind::DeepSeekV32V4,
            ),
            // Gemma4 / Inkling2 / Llama3 under DeepSeek alias
            (
                "gemma4",
                "Gemma4ForConditionalGeneration",
                "gemma4",
                "deepseek-flash",
                TemplateFamily::Gemma4,
                ParserFamily::Gemma4,
                ToolParserKind::Gemma4,
            ),
            (
                "inkling2",
                "Inkling2LoopForConditionalGeneration",
                "inkling2_loop",
                "deepseek-flash",
                TemplateFamily::Inkling2,
                ParserFamily::Inkling2,
                ToolParserKind::Inkling2,
            ),
            (
                "qwen35_dense",
                "LlamaForCausalLM",
                "llama",
                "deepseek-flash",
                TemplateFamily::Llama3,
                ParserFamily::Generic,
                ToolParserKind::HermesQwen,
            ),
            // Unknown architecture falls back cleanly to served_name
            (
                "qwen35_dense",
                "CustomForCausalLM",
                "custom",
                "deepseek-v4.1",
                TemplateFamily::DeepSeekV41,
                ParserFamily::DeepSeekV41,
                ToolParserKind::DeepSeekV41,
            ),
            (
                "qwen35_dense",
                "CustomForCausalLM",
                "custom",
                "deepseek-flash",
                TemplateFamily::DeepSeekV32,
                ParserFamily::DeepSeekV32,
                ToolParserKind::DeepSeekV32V4,
            ),
            (
                "qwen35_dense",
                "CustomForCausalLM",
                "custom",
                "claude-v4.1",
                TemplateFamily::QwenChatMl,
                ParserFamily::Generic,
                ToolParserKind::HermesQwen,
            ),
        ];

        for (fam, arch, mtype, alias, exp_tpl, exp_parser, exp_tool) in cases {
            let hint = resolve_arch_family_hint(fam, arch, mtype);
            let tpl = TemplateFamily::detect(hint, alias);
            let parser = ParserFamily::detect(hint, alias);
            assert_eq!(
                tpl, exp_tpl,
                "template mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
            );
            assert_eq!(
                parser, exp_parser,
                "parser mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
            );
            assert_eq!(
                parser.tool_parser_kind(),
                exp_tool,
                "tool parser mismatch for ({fam}, {arch}, {mtype}, alias={alias})"
            );
            if matches!(
                parser,
                ParserFamily::DeepSeekV41 | ParserFamily::DeepSeekV32
            ) {
                assert_eq!(
                    parser.reasoning_style(),
                    ReasoningStyle::ThinkTag {
                        allow_implicit_tool_end: false
                    }
                );
            }
        }
    }
}
