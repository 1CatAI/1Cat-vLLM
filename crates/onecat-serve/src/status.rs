// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Studio-compatible /v1/1cat/status, /v1/sm70/acceleration & shared context budgeting.

use crate::json_extract::ApiJson;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use onecat_engine::{
    EngineStats, PleWarmupSnapshot, SchedulerPolicyConfig, StartupBreakdown, ple_warmup_status,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tracing::warn;

use crate::ServeState;
use crate::anthropic::{
    AnthropicMessage, AnthropicOutputConfig, AnthropicPromptInput, AnthropicSystem,
    AnthropicThinkingConfig, AnthropicTool, AnthropicToolChoice, prepare_anthropic_prompt,
};
use crate::grammar::{StructuredConstraint, validate_json_response};
use crate::metrics::ServeMetrics;
use crate::vision_input;

/// Structured context-length validation failure returned before engine admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextBudgetError {
    pub prompt_tokens: usize,
    pub max_context: usize,
}

impl ContextBudgetError {
    pub fn message(&self) -> String {
        format!(
            "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages.",
            self.max_context, self.prompt_tokens
        )
    }

    pub fn into_openai_response(&self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": self.message(),
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "context_length_exceeded"
                }
            })),
        )
            .into_response()
    }

    pub fn into_anthropic_response(&self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": self.message()
                }
            })),
        )
            .into_response()
    }
}

/// Validates `prompt_tokens < max_context` and resolves effective `max_tokens`:
/// - When `requested_max_tokens` is `None`: uses full remaining context (`max_context - prompt_tokens`),
///   optionally bounded by `default_cap` if configured.
/// - When `requested_max_tokens` is `Some(req)`: clamps cleanly to remaining context (`>= 1`).
pub fn resolve_context_budget(
    prompt_tokens: usize,
    requested_max_tokens: Option<usize>,
    max_context: usize,
    default_cap: Option<usize>,
) -> Result<usize, ContextBudgetError> {
    let limit = max_context.max(1);
    if prompt_tokens >= limit {
        return Err(ContextBudgetError {
            prompt_tokens,
            max_context: limit,
        });
    }
    let remaining = limit - prompt_tokens;
    let resolved = match requested_max_tokens {
        Some(n) => n.max(1).min(remaining),
        None => match default_cap {
            Some(cap) if cap > 0 => remaining.min(cap),
            _ => remaining,
        },
    };
    Ok(resolved.max(1))
}

/// Builds the `/v1/1cat/status` `throughput` payload, preserving legacy engine counters
/// (`total_prompt_tokens`, `total_completion_tokens`) while explicitly distinguishing engine
/// decode-phase steps (excluding each choice's prefill-emitted first token) from HTTP-served
/// output totals (including the first token, matching `usage.completion_tokens` / `output_tokens`).
pub(crate) fn build_throughput_status(st: &EngineStats, metrics: &ServeMetrics) -> Value {
    let http_prompt_tokens = metrics.served_prompt_tokens();
    let http_completion_tokens = metrics.served_completion_tokens();
    json!({
        "last_prefill_tps": st.last_prefill_tps,
        "last_decode_tps": st.last_decode_tps,
        "total_prompt_tokens": st.total_prompt_tokens,
        "total_completion_tokens": st.total_completion_tokens,
        "total_prefill_tokens": st.total_prompt_tokens,
        "total_decode_tokens": st.total_completion_tokens,
        "http_prompt_tokens": http_prompt_tokens,
        "http_completion_tokens": http_completion_tokens,
        "total_prompt_tokens_scope": "engine_uncached_prefill_tokens",
        "total_completion_tokens_scope": "engine_decode_steps_excluding_prefill_first_token",
        "http_prompt_tokens_scope": "http_served_logical_prompt_tokens",
        "http_completion_tokens_scope": "http_served_output_tokens_including_prefill_first_token",
        "accounting": {
            "engine_prefill_tokens": {
                "field": "total_prompt_tokens",
                "alias": "total_prefill_tokens",
                "prometheus_metric": "onecat_prompt_tokens_total",
                "includes_cached_prefix": false,
                "on_cancel_or_timeout": "counts committed GPU prefill chunks (aborted in-flight chunks commit 0)",
            },
            "engine_decode_tokens": {
                "field": "total_completion_tokens",
                "alias": "total_decode_tokens",
                "prometheus_metric": "onecat_generation_tokens_total",
                "includes_prefill_first_token": false,
                "on_cancel_or_timeout": "counts committed GPU decode steps before cancellation or timeout",
            },
            "http_prompt_tokens": {
                "field": "http_prompt_tokens",
                "prometheus_metric": "onecat_http_served_prompt_tokens_total",
                "includes_cached_prefix": true,
            },
            "http_completion_tokens": {
                "field": "http_completion_tokens",
                "prometheus_metric": "onecat_http_served_completion_tokens_total",
                "includes_prefill_first_token": true,
                "on_cancel_or_timeout": "records emitted tokens on SSE/Anthropic/Responses timeout or EOF; 0 on non-streaming OpenAI 504 timeout; unrecorded on abrupt SSE client disconnect",
            },
        },
    })
}

/// Builds the `/v1/1cat/status` `startup` payload, preserving all existing timing/bucket fields
/// while surfacing asynchronous PLE page-cache warm-up observability for routers/load balancers.
pub(crate) fn build_startup_status(
    startup: &StartupBreakdown,
    ple_warmup: Option<PleWarmupSnapshot>,
) -> Value {
    let pending = ple_warmup.is_some_and(|w| w.active);
    let mut val = json!({
        "total_ready_s": startup.total_ready_s,
        "pread_h2d_s": startup.pread_h2d_s,
        "graph_s": startup.graph_s,
        "captured_buckets": startup.captured_buckets,
        "mtp_captured_buckets": startup.mtp_captured_buckets,
        "ple_warmup_pending": pending,
    });
    if let (Some(map), Some(w)) = (val.as_object_mut(), ple_warmup) {
        let pct = w.progress_pct();
        map.insert("ple_warmup_progress_pct".to_string(), json!(pct));
        map.insert("ple_warmup_bytes_done".to_string(), json!(w.bytes_done));
        map.insert("ple_warmup_bytes_total".to_string(), json!(w.bytes_total));
    }
    val
}

/// Builds the `/v1/1cat/status` `kv` payload (preserving all legacy keys while surfacing
/// post-load resident vs pre-load estimated KV capacity and effective concurrency ceilings).
pub(crate) fn build_kv_status(
    st: &EngineStats,
    startup: &StartupBreakdown,
    block_size: usize,
    max_context: usize,
    max_concurrency: usize,
) -> Value {
    let kv_capacity_tokens = st.kv_blocks_total.saturating_mul(block_size);
    json!({
        "block_size": block_size,
        "blocks_free": st.kv_blocks_free,
        "blocks_total": st.kv_blocks_total,
        "capacity_tokens": kv_capacity_tokens,
        "planned_blocks_est": startup.kv_resident.planned_kv_blocks,
        "planned_capacity_tokens_est": startup.kv_resident.planned_kv_capacity_tokens,
        "limiting_rank": startup.kv_resident.limiting_rank,
        "graph_padding_blocks_excluded": startup.kv_resident.graph_padding_blocks_excluded,
        "effective_max_context": max_context,
        "configured_max_concurrency": max_concurrency,
        "kv_full_ctx_slots": kv_capacity_tokens.checked_div(max_context).unwrap_or(0),
        "usable_gdn_slots": startup.kv_resident.usable_gdn_slots,
        "prefix_gdn_slots": startup.kv_resident.prefix_gdn_slots,
        "prefix_state_slots": startup.kv_resident.prefix_gdn_slots,
        "warm_prefix_streams": startup.kv_resident.warm_prefix_streams(),
        "warm_prefix_limited_by": startup.kv_resident.warm_prefix_limited_by(),
        "utilization": st.kv_util,
        "hicache_l2_blocks": st.hicache_l2_blocks,
    })
}

/// Builds the `/v1/1cat/status` `model.speculative` payload (preserving all legacy fields while
/// exposing true draft acceptance rate, pre/post-truncation counts, active-K distribution, and
/// regular non-speculative decode separation).
pub(crate) fn build_speculative_status(
    spec_method: Option<&str>,
    spec_dynamic: bool,
    st: &EngineStats,
) -> Option<Value> {
    spec_method.filter(|_| st.mtp_steps > 0).map(|method| {
        json!({
            "method": method,
            "num_speculative_tokens": st.mtp_steps,
            "dynamic": spec_dynamic && st.mtp_steps > 1,
            "rounds": st.mtp_rounds,
            "spec_batch_rounds": st.spec.spec_batch_rounds,
            "cost_samples_by_k": st.spec_cost_samples_by_k,
            "cost_overrides": st.spec_cost_overrides,
            "accepted_tokens": st.mtp_accepted_tokens,
            "avg_accept_len": st.avg_accept_len,
            "draft_proposed": st.spec.draft_proposed,
            "draft_accepted": st.spec.draft_accepted,
            "draft_delivered": st.spec.draft_delivered,
            "verified_tokens": st.spec.verified_tokens,
            "trimmed_tokens": st.spec.trimmed_tokens,
            "draft_accept_rate": st.spec.draft_accept_rate(),
            "draft_delivered_rate": st.spec.draft_delivered_rate(),
            "rounds_by_k": st.spec.rounds_by_k,
            "regular_decode_steps": st.spec.regular_decode_steps,
            "regular_decode_tokens": st.spec.regular_decode_tokens,
        })
    })
}

/// Builds the `/v1/1cat/status` `scheduler` payload exposing SGLang-aligned policy, phase,
/// time split, preemption count, and rolling queue-wait / ITL latency percentiles.
pub(crate) fn build_scheduler_status(st: &EngineStats, cfg: &SchedulerPolicyConfig) -> Value {
    let sc = &st.scheduler;
    json!({
        "policy": sc.policy,
        "phase": sc.phase,
        "conservativeness": sc.conservativeness,
        "radix_eviction_policy": cfg.radix_eviction_policy.as_str(),
        "hybrid_checkpoints_level": cfg.hybrid_checkpoints_level.as_str(),
        "prefix_state_vram_ratio": cfg.prefix_state_vram_ratio,
        "prefill_time_share_pct": sc.prefill_time_share_pct,
        "decode_time_share_pct": sc.decode_time_share_pct,
        "prefill_yields": sc.prefill_yields,
        "preemptions_total": sc.preemptions_total,
        "queue_wait_p50_ms": sc.queue_wait_p50_ms,
        "queue_wait_p95_ms": sc.queue_wait_p95_ms,
        "itl_p50_ms": sc.itl_p50_ms,
        "itl_p95_ms": sc.itl_p95_ms,
        "itl_p99_ms": sc.itl_p99_ms,
        "itl_max_ms": sc.itl_max_ms,
        "itl_samples": sc.itl_samples,
    })
}

/// `GET /v1/1cat/status` — Live 1Cat-vLLM V2 status adhering to `1cat-status/v1` for 1Cat Studio 0.8+.
pub async fn onecat_status_handler(State(state): State<ServeState>) -> Json<Value> {
    let st = state.engine.stats();
    let plan = state.engine.plan();
    let cfg = state.engine.config();
    let mcfg = state.engine.model_config();
    let startup = state.engine.startup();

    let prefix_hit_rate = if st.prefix_cache_total_prompt_tokens > 0 {
        st.prefix_cache_hit_tokens as f64 / st.prefix_cache_total_prompt_tokens as f64
    } else {
        0.0
    };
    let spec_method = if plan.accel.spec.active {
        plan.accel.spec.policy.method()
    } else {
        None
    };
    let speculative = build_speculative_status(spec_method, plan.spec_dynamic, &st);
    let kv_status = build_kv_status(
        &st,
        startup,
        plan.block_size,
        plan.max_context,
        plan.max_concurrency,
    );

    let (expected, paths) = acceleration_paths(&state, st.mtp_steps);
    let accel_total = expected.len();
    let accel_enabled = expected
        .iter()
        .filter(|&&name| paths[name]["enabled"] == true)
        .count();

    Json(json!({
        "schema_version": "1cat-status/v1",
        "runtime": "1cat-vllm-v2",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "sleeping": state.engine.is_sleeping(),
        "ready_secs": st.ready_secs,
        "devices": plan.devices,
        "gpu_name": plan.gpu_name,
        "sm_version": plan.sm_version,
        "nvlink_full_mesh": plan.nvlink_full_mesh,
        "inference": {
            "prefill_tps": st.last_prefill_tps,
            "prefill_yields": st.prefill_yields,
            "decode_tps": st.last_decode_tps,
            "gpu_step_in_flight": st.gpu_step_in_flight,
            "gpu_step_tokens": st.gpu_step_tokens,
        },
        "acceleration": {
            "overall": if accel_enabled == accel_total { "ok" } else { "degraded" },
            "enabled_count": accel_enabled,
            "total_paths": accel_total,
        },
        "model": {
            "model": cfg.model_path.to_string_lossy(),
            "pack_dir": cfg.pack_dir.to_string_lossy(),
            "served_model_name": state.served_name,
            "architecture": plan.architecture,
            "family": plan.model_family.as_str(),
            "quantization": plan.quant_scheme.as_str(),
            "tensor_parallel_size": plan.tp_size,
            "pipeline_parallel_size": plan.pp_size,
            "dcp_size": plan.dcp_size,
            "max_model_len": plan.max_context,
            "native_max_position_embeddings": mcfg.max_position_embeddings,
            "kv_cache_dtype": plan.kv_codec.as_str(),
            "enable_prefix_caching": plan.enable_prefix_cache,
            "enable_cudagraph": plan.enable_cudagraph,
            "speculative": speculative,
            "parser_family": state.parser_family.as_str(),
        },
        "kv": kv_status,
        "requests": {
            "running": st.running_reqs,
            "waiting": st.waiting_reqs,
            "inflight": state.ops.inflight(),
        },
        "scheduler": build_scheduler_status(&st, &plan.scheduler),
        "pd": state.engine.pd_status(),
        "prefix_cache": {
            "enabled": plan.enable_prefix_cache,
            "hit_tokens": st.prefix_cache_hit_tokens,
            "total_prompt_tokens": st.prefix_cache_total_prompt_tokens,
            "hit_rate": prefix_hit_rate,
            "hits": st.prefix_cache_hits,
            "lookups": st.prefix_cache_lookups,
            "unit_evictions": st.prefix_unit_eviction.unit_evictions,
            "unit_kv_blocks_reclaimed": st.prefix_unit_eviction.unit_kv_blocks_reclaimed,
            "orphan_kv_blocks_reclaimed": st.prefix_unit_eviction.orphan_kv_blocks_reclaimed,
            "state_slots": st.prefix_state_tiers.map(|t| json!({
                "capacity": t.capacity,
                "free": t.free_slots,
                "endpoints": t.endpoint_count,
                "forks": t.fork_count,
                "periodic": t.periodic_count,
                "superseded": t.superseded_count,
                "periodic_reserve": t.periodic_reserve,
                "evictions": t.evictions,
                "eviction_policy": t.eviction_policy.as_str(),
                "checkpoint_level": t.checkpoint_level.as_str(),
            })),
        },
        "throughput": build_throughput_status(&st, &state.metrics),
        "startup": build_startup_status(startup, ple_warmup_status()),
    }))
}

/// `GET /v1/sm70/acceleration` — Audited SM70 acceleration path report consumed by 1Cat Studio.
pub async fn sm70_acceleration_handler(State(state): State<ServeState>) -> Json<Value> {
    let (expected, paths) = acceleration_paths(&state, state.engine.stats().mtp_steps);
    Json(json!({
        "schema_version": "sm70-acceleration/v2",
        "runtime": "1cat-vllm-v2",
        "expected_acceleration": expected,
        "paths": paths,
    }))
}

pub(crate) fn build_speculative_accel_path(
    spec_active: bool,
    spec_method: Option<&str>,
    spec_policy: &str,
    spec_reason: &str,
    spec_dynamic: bool,
    steps: usize,
) -> (bool, Value) {
    let method = if spec_active { spec_method } else { None };
    let has_spec = steps > 0 && method.is_some();
    let val = json!({
        "enabled": has_spec,
        "reason": if has_spec { "active" } else { "not_applicable" },
        "detail": spec_reason,
        "policy": if has_spec { spec_policy } else { "none" },
        "steps": if has_spec { steps } else { 0 },
        "method": method.filter(|_| has_spec),
        "dynamic": has_spec && spec_dynamic && steps > 1,
    });
    (has_spec, val)
}

pub(crate) fn build_moe_accel_path(
    moe_active: bool,
    moe_policy: &str,
    moe_reason: &str,
    moe_kernel: &str,
    quant: &str,
) -> (bool, Value) {
    let has_moe = moe_kernel != "none (dense)";
    let val = json!({
        "enabled": has_moe && moe_active,
        "policy": moe_policy,
        "reason": moe_reason,
        "kernel": moe_kernel,
        "quantization": quant,
    });
    (has_moe, val)
}

fn acceleration_paths(state: &ServeState, steps: usize) -> (Vec<&'static str>, Value) {
    let plan = state.engine.plan();
    let (has_moe, moe_path) = build_moe_accel_path(
        plan.accel.moe.active,
        plan.accel.moe.policy.as_str(),
        &plan.accel.moe.reason,
        &plan.kernels.moe,
        plan.quant_scheme.as_str(),
    );
    let has_ssm = plan.kernels.ssm != "none";
    let has_tp = plan.tp_size > 1;
    let (has_spec, spec_path) = build_speculative_accel_path(
        plan.accel.spec.active,
        plan.accel.spec.policy.method(),
        plan.accel.spec.policy.as_str(),
        &plan.accel.spec.reason,
        plan.spec_dynamic,
        steps,
    );

    let mut expected = vec!["gemm", "attention", "cudagraph", "prefix_cache"];
    if has_moe {
        expected.push("moe");
    }
    if has_ssm {
        expected.push("ssm");
    }
    if has_tp {
        expected.push("comm");
    }
    if has_spec {
        expected.push("speculative");
    }

    let paths = json!({
            "gemm": {
                "enabled": plan.accel.gemm.active,
                "reason": plan.accel.gemm.reason,
                "kernel": plan.kernels.gemm,
                "quantization": plan.quant_scheme.as_str(),
            },
            "attention": {
                "enabled": true,
                "kernel": plan.kernels.attention,
                "kv_codec": plan.kv_codec.as_str(),
                "dcp_size": plan.dcp_size,
            },
            "moe": moe_path,
            "ssm": {
                "enabled": has_ssm,
                "reason": if has_ssm { "active" } else { "not_applicable" },
                "kernel": plan.kernels.ssm,
            },
            "comm": {
                "enabled": has_tp,
                "reason": if !has_tp {
                    "not_applicable"
                } else if plan.nvlink_full_mesh {
                    "nvlink_p2p"
                } else {
                    "pcie_host_mapped_ll"
                },
                "kernel": plan.kernels.comm,
            },
            "cudagraph": {
                "enabled": plan.enable_cudagraph && !state.engine.startup().captured_buckets.is_empty(),
                "buckets": state.engine.startup().captured_buckets,
            },
            "prefix_cache": {
                "enabled": plan.enable_prefix_cache,
                "hicache_gb": plan.hicache_cpu_gb,
            },
            "speculative": spec_path,
            "lm_head": {
                "enabled": plan.accel.lm_head.active,
                "policy": plan.accel.lm_head.policy.as_str(),
                "reason": plan.accel.lm_head.reason,
            },
            "compile_cache": {
                "enabled": true,
                "reason": "native_aot_sm70_binary",
            }
    });
    (expected, paths)
}

/// Extracts the raw JSON payload from a validated non-strict response, stripping only optional
/// surrounding whitespace or markdown code fences without round-tripping numbers through `f64`.
pub(crate) fn extract_validated_non_strict_json(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let after_lang = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
    }
    trimmed
}

/// Validates structured output against `constraint` while preserving exact generated numeric
/// precision (integers > `u64::MAX`, integers < `i64::MIN`, high-precision decimals, exponents).
pub(crate) fn finalize_structured_content(
    constraint: &StructuredConstraint,
    content: &mut String,
    warn_context: &'static str,
) {
    match validate_json_response(constraint, content) {
        Ok(_) if constraint.kind.is_json() && !constraint.is_strict() => {
            let clean = extract_validated_non_strict_json(content);
            if clean.len() != content.len() {
                *content = clean.to_string();
            }
        }
        Ok(_) => {}
        Err(e) => warn!(error = %e, "{warn_context}"),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCountTokensRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    pub min_pixels: Option<usize>,
    #[serde(default)]
    pub max_pixels: Option<usize>,
}

impl From<AnthropicCountTokensRequest> for AnthropicPromptInput {
    fn from(req: AnthropicCountTokensRequest) -> Self {
        Self {
            messages: req.messages,
            system: req.system,
            tools: req.tools,
            tool_choice: req.tool_choice,
            parallel_tool_calls: req.parallel_tool_calls,
            thinking: req.thinking,
            output_config: req.output_config,
            chat_template_kwargs: req.chat_template_kwargs,
            min_pixels: req.min_pixels,
            max_pixels: req.max_pixels,
        }
    }
}

/// `POST /v1/messages/count_tokens` — Anthropic-compatible prompt token counting (used by Claude Code).
pub async fn anthropic_count_tokens_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<AnthropicCountTokensRequest>,
) -> Response {
    let mut input = AnthropicPromptInput::from(req);
    input.chat_template_kwargs = crate::openai::openai_prompt::merge_chat_template_kwargs(
        state.ops.config.default_chat_template_kwargs.as_ref(),
        input.chat_template_kwargs,
        input.thinking.is_some(),
        input
            .output_config
            .as_ref()
            .and_then(|c| c.effort.as_deref())
            .is_some(),
    );
    let prepared = match prepare_anthropic_prompt(&state.chat_renderer, state.parser_family, input)
    {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": err }
                })),
            )
                .into_response();
        }
    };
    let count_res = if vision_input::has_media(&prepared.tmpl_msgs) {
        let media_parts = vision_input::collect_message_media_ordered(
            &prepared.tmpl_msgs,
            prepared.rendered.message_order.as_deref(),
        );
        vision_input::prepare_media_prompt_async(
            &state,
            &media_parts,
            &prepared.rendered.text,
            prepared.request_bounds,
        )
        .await
        .map(|p| p.prompt_tokens.len())
    } else {
        state
            .engine
            .encode(&prepared.rendered.text)
            .map(|toks| toks.len())
    };
    match count_res {
        Ok(input_tokens) => (
            StatusCode::OK,
            Json(json!({ "input_tokens": input_tokens })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": { "type": "invalid_request_error", "message": e.to_string() }
            })),
        )
            .into_response(),
    }
}

#[cfg(test)]
#[path = "status_tests.rs"]
mod status_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_budget_uses_remaining_context_by_default() {
        assert_eq!(
            resolve_context_budget(2000, None, 262_144, None).unwrap(),
            260_144
        );
        assert_eq!(
            resolve_context_budget(2000, None, 262_144, Some(8192)).unwrap(),
            8192
        );
        assert_eq!(
            resolve_context_budget(260_000, Some(8192), 262_144, None).unwrap(),
            2144
        );
        assert_eq!(
            resolve_context_budget(100, Some(512), 262_144, None).unwrap(),
            512
        );
    }

    #[test]
    fn context_budget_rejects_prompt_at_or_above_limit() {
        let err = resolve_context_budget(32_768, Some(16), 32_768, None).unwrap_err();
        assert_eq!(err.prompt_tokens, 32_768);
        assert_eq!(err.max_context, 32_768);
        assert!(err.message().contains("32768"));
        assert_eq!(err.into_openai_response().status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            err.into_anthropic_response().status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_rsi0030_structured_json_preserves_high_precision_numbers() {
        use crate::grammar::{JsonSchemaCompiler, JsonSchemaSpec, ResponseFormat};

        let json_obj = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let loose_int = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
            json_schema: Some(Box::new(JsonSchemaSpec {
                name: "ledger".to_string(),
                description: None,
                schema: json!({
                    "type": "object",
                    "properties": {"ref": {"type": "integer"}},
                    "required": ["ref"],
                    "additionalProperties": false
                }),
                strict: false,
            })),
            name: None,
            description: None,
            schema: None,
            strict: None,
        })
        .unwrap()
        .unwrap();
        let strict_int = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
            json_schema: Some(Box::new(JsonSchemaSpec {
                name: "ledger".to_string(),
                description: None,
                schema: json!({
                    "type": "object",
                    "properties": {"ref": {"type": "integer"}},
                    "required": ["ref"],
                    "additionalProperties": false
                }),
                strict: true,
            })),
            name: None,
            description: None,
            schema: None,
            strict: None,
        })
        .unwrap()
        .unwrap();
        let loose_num = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
            json_schema: Some(Box::new(JsonSchemaSpec {
                name: "ledger".to_string(),
                description: None,
                schema: json!({
                    "type": "object",
                    "properties": {"ref": {"type": "number"}},
                    "required": ["ref"],
                    "additionalProperties": false
                }),
                strict: false,
            })),
            name: None,
            description: None,
            schema: None,
            strict: None,
        })
        .unwrap()
        .unwrap();

        // > u64::MAX, < i64::MIN, and > 2^53 integers stay byte-for-byte exact.
        for raw in [
            r#"{"ref":18446744073709551617}"#,
            r#"{"ref":-9223372036854775809}"#,
            r#"{"ref":9007199254740993}"#,
        ] {
            for c in [&json_obj, &loose_int, &strict_int] {
                let mut content = raw.to_string();
                finalize_structured_content(c, &mut content, "test");
                assert_eq!(content, raw);
            }
        }

        // High-precision decimals, exponents, and nested arrays/objects stay byte-for-byte exact.
        let long_dec = r#"{"ref":392767522107398.7500031}"#;
        for c in [&json_obj, &loose_num] {
            let mut content = long_dec.to_string();
            finalize_structured_content(c, &mut content, "test");
            assert_eq!(content, long_dec);
        }

        let nested = r#"{"outer":{"ids":[18446744073709551617,-9223372036854775809],"vals":[392767522107398.7500031,1.234567890123456789e-25],"quoted":"73194681231709123344"}}"#;
        let mut nested_out = nested.to_string();
        finalize_structured_content(&json_obj, &mut nested_out, "test");
        assert_eq!(nested_out, nested);

        // Non-strict markdown fence is stripped while still preserving all numeric digits.
        let mut fenced = "```json\n{\"ref\":18446744073709551617}\n```".to_string();
        finalize_structured_content(&json_obj, &mut fenced, "test");
        assert_eq!(fenced, r#"{"ref":18446744073709551617}"#);

        // Invalid/truncated JSON is left untouched cleanly.
        let mut bad = r#"{"ref":18446744073709551617"#.to_string();
        finalize_structured_content(&json_obj, &mut bad, "test");
        assert_eq!(bad, r#"{"ref":18446744073709551617"#);
    }
}
