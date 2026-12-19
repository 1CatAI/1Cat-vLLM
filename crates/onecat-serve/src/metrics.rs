// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prometheus metrics exposition & lock-free HTTP serving telemetry.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use onecat_engine::EngineStats;

/// Endpoint category for per-route request counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointKind {
    ChatCompletions,
    Completions,
    Responses,
    AnthropicMessages,
    Tokenize,
}

/// Lock-free HTTP serving metrics combined with engine stats on `/metrics`.
pub struct ServeMetrics {
    active_requests: AtomicUsize,
    inflight_requests: AtomicUsize,
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    rejected_429: AtomicU64,
    auth_failed: AtomicU64,
    chat_requests: AtomicU64,
    comp_requests: AtomicU64,
    responses_requests: AtomicU64,
    anthropic_requests: AtomicU64,
    tokenize_requests: AtomicU64,
    served_prompt_tokens: AtomicU64,
    served_completion_tokens: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_cache_lookups: AtomicU64,
    hicache_l2_hits: AtomicU64,
    hicache_l2_evicts: AtomicU64,
    hicache_l2_bytes: AtomicU64,
    ttft_sum_us: AtomicU64,
    ttft_count: AtomicU64,
    ttft_max_us: AtomicU64,
    tpot_sum_us: AtomicU64,
    tpot_count: AtomicU64,
    tpot_max_us: AtomicU64,
    req_prefill_time_sum_us: AtomicU64,
    req_prefill_time_count: AtomicU64,
    req_decode_time_sum_us: AtomicU64,
    req_decode_time_count: AtomicU64,
    req_summary_count: AtomicU64,
    recent_prefixes: Mutex<VecDeque<u64>>,
}

impl Default for ServeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServeMetrics {
    pub fn new() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            inflight_requests: AtomicUsize::new(0),
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
            rejected_429: AtomicU64::new(0),
            auth_failed: AtomicU64::new(0),
            chat_requests: AtomicU64::new(0),
            comp_requests: AtomicU64::new(0),
            responses_requests: AtomicU64::new(0),
            anthropic_requests: AtomicU64::new(0),
            tokenize_requests: AtomicU64::new(0),
            served_prompt_tokens: AtomicU64::new(0),
            served_completion_tokens: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_lookups: AtomicU64::new(0),
            hicache_l2_hits: AtomicU64::new(0),
            hicache_l2_evicts: AtomicU64::new(0),
            hicache_l2_bytes: AtomicU64::new(0),
            ttft_sum_us: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            ttft_max_us: AtomicU64::new(0),
            tpot_sum_us: AtomicU64::new(0),
            tpot_count: AtomicU64::new(0),
            tpot_max_us: AtomicU64::new(0),
            req_prefill_time_sum_us: AtomicU64::new(0),
            req_prefill_time_count: AtomicU64::new(0),
            req_decode_time_sum_us: AtomicU64::new(0),
            req_decode_time_count: AtomicU64::new(0),
            req_summary_count: AtomicU64::new(0),
            recent_prefixes: Mutex::new(VecDeque::with_capacity(256)),
        }
    }

    /// Marks the start of an HTTP request and returns an RAII guard that
    /// decrements `active_requests` even if an SSE client disconnects mid-stream.
    pub fn start_request(
        self: &std::sync::Arc<Self>,
        endpoint: EndpointKind,
    ) -> ActiveRequestGuard {
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        match endpoint {
            EndpointKind::ChatCompletions => {
                self.chat_requests.fetch_add(1, Ordering::Relaxed);
            }
            EndpointKind::Completions => {
                self.comp_requests.fetch_add(1, Ordering::Relaxed);
            }
            EndpointKind::Responses => {
                self.responses_requests.fetch_add(1, Ordering::Relaxed);
            }
            EndpointKind::AnthropicMessages => {
                self.anthropic_requests.fetch_add(1, Ordering::Relaxed);
            }
            EndpointKind::Tokenize => {
                self.tokenize_requests.fetch_add(1, Ordering::Relaxed);
            }
        }
        ActiveRequestGuard {
            metrics: std::sync::Arc::clone(self),
            completed: false,
        }
    }

    pub fn record_error(&self) {
        self.requests_err.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_ok(&self) {
        self.requests_ok.fetch_add(1, Ordering::Relaxed);
    }

    pub fn requests_ok(&self) -> u64 {
        self.requests_ok.load(Ordering::Relaxed)
    }

    pub fn requests_err(&self) -> u64 {
        self.requests_err.load(Ordering::Relaxed)
    }

    pub fn record_rejected_429(&self) {
        self.rejected_429.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_auth_failed(&self) {
        self.auth_failed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn rejected_429(&self) -> u64 {
        self.rejected_429.load(Ordering::Relaxed)
    }

    pub fn auth_failed(&self) -> u64 {
        self.auth_failed.load(Ordering::Relaxed)
    }

    pub fn inflight_requests(&self) -> usize {
        self.inflight_requests.load(Ordering::Acquire)
    }

    /// Atomically reserves an in-flight admission slot if `inflight < max_depth`.
    pub fn try_acquire_inflight(&self, max_depth: usize) -> bool {
        let mut cur = self.inflight_requests.load(Ordering::Acquire);
        loop {
            if cur >= max_depth {
                return false;
            }
            match self.inflight_requests.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Releases an in-flight admission slot and returns the remaining in-flight count.
    pub fn release_inflight(&self) -> usize {
        let prev = self.inflight_requests.fetch_sub(1, Ordering::AcqRel);
        prev.saturating_sub(1)
    }

    pub fn record_tokens(&self, prompt_tokens: usize, completion_tokens: usize) {
        self.served_prompt_tokens
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.served_completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    }

    pub fn served_prompt_tokens(&self) -> u64 {
        self.served_prompt_tokens.load(Ordering::Relaxed)
    }

    pub fn served_completion_tokens(&self) -> u64 {
        self.served_completion_tokens.load(Ordering::Relaxed)
    }

    pub fn observe_ttft(&self, dur: Duration) {
        let us = dur.as_micros().min(u64::MAX as u128) as u64;
        self.ttft_sum_us.fetch_add(us, Ordering::Relaxed);
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        self.ttft_max_us.fetch_max(us, Ordering::Relaxed);
    }

    pub fn observe_tpot(&self, dur: Duration) {
        let us = dur.as_micros().min(u64::MAX as u128) as u64;
        self.tpot_sum_us.fetch_add(us, Ordering::Relaxed);
        self.tpot_count.fetch_add(1, Ordering::Relaxed);
        self.tpot_max_us.fetch_max(us, Ordering::Relaxed);
    }

    /// Records completed request-level prefill/decode duration totals for `vllm:` Studio metrics.
    pub fn record_request_timing(&self, prefill_dur: Duration, decode_dur: Duration) {
        let pf_us = prefill_dur.as_micros().min(u64::MAX as u128) as u64;
        let dec_us = decode_dur.as_micros().min(u64::MAX as u128) as u64;
        self.req_prefill_time_sum_us
            .fetch_add(pf_us, Ordering::Relaxed);
        self.req_prefill_time_count.fetch_add(1, Ordering::Relaxed);
        self.req_decode_time_sum_us
            .fetch_add(dec_us, Ordering::Relaxed);
        self.req_decode_time_count.fetch_add(1, Ordering::Relaxed);
        self.req_summary_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Tracks prompt prefix reuse on block-aligned (16-token) prefix chunks.
    pub fn observe_prompt_prefix(&self, prompt_tokens: &[i32]) {
        const PREFIX_BLOCK: usize = 16;
        if prompt_tokens.len() < PREFIX_BLOCK {
            return;
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        prompt_tokens[..PREFIX_BLOCK].hash(&mut hasher);
        let fp = hasher.finish();
        self.prefix_cache_lookups.fetch_add(1, Ordering::Relaxed);

        if let Ok(mut ring) = self.recent_prefixes.lock() {
            if ring.contains(&fp) {
                self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                if ring.len() >= 256 {
                    ring.pop_front();
                }
                ring.push_back(fp);
            }
        }
    }

    pub fn prefix_cache_hit_rate(&self) -> f64 {
        let lookups = self.prefix_cache_lookups.load(Ordering::Relaxed);
        if lookups == 0 {
            return 0.0;
        }
        self.prefix_cache_hits.load(Ordering::Relaxed) as f64 / lookups as f64
    }

    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
    }

    pub fn record_hicache_l2_hit(&self, count: u64) {
        self.hicache_l2_hits.fetch_add(count, Ordering::Relaxed);
    }

    pub fn record_hicache_l2_evict(&self, count: u64) {
        self.hicache_l2_evicts.fetch_add(count, Ordering::Relaxed);
    }

    pub fn set_hicache_l2_bytes(&self, bytes: u64) {
        self.hicache_l2_bytes.store(bytes, Ordering::Relaxed);
    }

    pub fn sync_hicache_metrics(&self, l2_hits: u64, l2_evicts: u64, l2_bytes: u64) {
        self.hicache_l2_hits.store(l2_hits, Ordering::Relaxed);
        self.hicache_l2_evicts.store(l2_evicts, Ordering::Relaxed);
        self.hicache_l2_bytes.store(l2_bytes, Ordering::Relaxed);
    }

    pub fn hicache_l2_hits(&self) -> u64 {
        self.hicache_l2_hits.load(Ordering::Relaxed)
    }

    pub fn hicache_l2_evicts(&self) -> u64 {
        self.hicache_l2_evicts.load(Ordering::Relaxed)
    }

    pub fn hicache_l2_bytes(&self) -> u64 {
        self.hicache_l2_bytes.load(Ordering::Relaxed)
    }

    pub fn requests_total(&self) -> u64 {
        self.chat_requests.load(Ordering::Relaxed)
            + self.comp_requests.load(Ordering::Relaxed)
            + self.responses_requests.load(Ordering::Relaxed)
            + self.anthropic_requests.load(Ordering::Relaxed)
            + self.tokenize_requests.load(Ordering::Relaxed)
    }
}

/// RAII guard that tracks in-flight request count and marks completion status.
pub struct ActiveRequestGuard {
    metrics: std::sync::Arc<ServeMetrics>,
    completed: bool,
}

impl ActiveRequestGuard {
    /// Idempotently marks this request as completed successfully (recorded at most once).
    pub fn mark_ok(&mut self) {
        if !self.completed {
            self.completed = true;
            self.metrics.record_ok();
        }
    }

    /// Idempotently marks this request as failed/aborted (recorded at most once).
    pub fn mark_err(&mut self) {
        if !self.completed {
            self.completed = true;
            self.metrics.record_error();
        }
    }

    pub fn finish_ok(mut self) {
        self.mark_ok();
    }

    pub fn finish_err(mut self) {
        self.mark_err();
    }

    pub fn metrics(&self) -> &ServeMetrics {
        &self.metrics
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
        if !self.completed {
            // Stream or handler dropped before normal completion (e.g. client disconnect);
            // record a single error without ever double-counting ok + err.
            self.completed = true;
            self.metrics.record_error();
        }
    }
}

/// Active speculative decoding route metadata for Prometheus `/metrics` exposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecDecodeMetricInfo<'a> {
    pub method: Option<&'a str>,
    pub policy: &'a str,
    pub dynamic: bool,
    pub active: bool,
}

/// Active MoE quantization & acceleration path metadata for Prometheus `/metrics` exposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeAccelMetricInfo<'a> {
    pub quant: &'a str,
    pub policy: &'a str,
    pub kernel: &'a str,
    pub active: bool,
}

pub fn render_prometheus(stats: &EngineStats, model_name: &str) -> String {
    render_prometheus_with_serve(stats, None, model_name)
}

pub fn render_prometheus_with_spec(
    stats: &EngineStats,
    serve: Option<&ServeMetrics>,
    spec: Option<SpecDecodeMetricInfo<'_>>,
    model_name: &str,
) -> String {
    render_prometheus_with_accel(stats, serve, spec, None, model_name)
}

pub fn render_prometheus_with_accel(
    stats: &EngineStats,
    serve: Option<&ServeMetrics>,
    spec: Option<SpecDecodeMetricInfo<'_>>,
    moe: Option<MoeAccelMetricInfo<'_>>,
    model_name: &str,
) -> String {
    let mut out = render_prometheus_with_serve(stats, serve, model_name);
    let escaped = model_name.replace('\\', "\\\\").replace('"', "\\\"");
    if let Some(info) = spec {
        let is_active = info.active && stats.mtp_steps > 0 && info.method.is_some();
        let method = if is_active {
            info.method.unwrap_or("none")
        } else {
            "none"
        };
        let policy = if is_active { info.policy } else { "none" };
        let dynamic = is_active && info.dynamic && stats.mtp_steps > 1;
        let _ = writeln!(
            out,
            "# HELP onecat_spec_decode_info Active speculative decoding route metadata (1=active, 0=inactive).\n\
             # TYPE onecat_spec_decode_info gauge\n\
             onecat_spec_decode_info{{model=\"{escaped}\",method=\"{method}\",policy=\"{policy}\",dynamic=\"{dynamic}\"}} {}",
            usize::from(is_active),
        );
    }
    if let Some(info) = moe {
        let is_active = info.active && info.kernel != "none (dense)";
        let _ = writeln!(
            out,
            "# HELP onecat_moe_accel_info Active MoE quantization and SM70 acceleration route metadata (1=active, 0=fallback/dense).\n\
             # TYPE onecat_moe_accel_info gauge\n\
             onecat_moe_accel_info{{model=\"{escaped}\",quant=\"{}\",policy=\"{}\",kernel=\"{}\"}} {}",
            info.quant,
            info.policy,
            info.kernel,
            usize::from(is_active),
        );
    }
    out
}

pub fn render_prometheus_with_serve(
    stats: &EngineStats,
    serve: Option<&ServeMetrics>,
    model_name: &str,
) -> String {
    let escaped = model_name.replace('\\', "\\\\").replace('"', "\\\"");
    let mut out = String::with_capacity(2048);
    let prefix_hit_ratio = if stats.prefix_cache_total_prompt_tokens > 0 {
        stats.prefix_cache_hit_tokens as f64 / stats.prefix_cache_total_prompt_tokens as f64
    } else {
        0.0
    };

    let _ = writeln!(
        out,
        "# HELP onecat_ready_seconds Time from process start to engine ready.\n\
         # TYPE onecat_ready_seconds gauge\n\
         onecat_ready_seconds{{model=\"{escaped}\"}} {:.4}\n\
         # HELP onecat_requests_running Currently executing engine requests.\n\
         # TYPE onecat_requests_running gauge\n\
         onecat_requests_running{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_requests_waiting Queued waiting engine requests.\n\
         # TYPE onecat_requests_waiting gauge\n\
         onecat_requests_waiting{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_gpu_step_in_flight Whether GPU workers are currently executing a forward step (0 or 1).\n\
         # TYPE onecat_gpu_step_in_flight gauge\n\
         onecat_gpu_step_in_flight{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_gpu_step_tokens Tokens in the currently executing GPU forward step.\n\
         # TYPE onecat_gpu_step_tokens gauge\n\
         onecat_gpu_step_tokens{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_kv_cache_blocks_free Free KV cache blocks.\n\
         # TYPE onecat_kv_cache_blocks_free gauge\n\
         onecat_kv_cache_blocks_free{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_kv_cache_blocks_total Total usable KV cache blocks.\n\
         # TYPE onecat_kv_cache_blocks_total gauge\n\
         onecat_kv_cache_blocks_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_kv_cache_utilization KV cache utilization ratio [0..1].\n\
         # TYPE onecat_kv_cache_utilization gauge\n\
         onecat_kv_cache_utilization{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_prompt_tokens_total Cumulative uncached prompt tokens executed in engine prefill steps (excludes prefix-cache hits; counts committed GPU chunks even if later cancelled or timed out).\n\
         # TYPE onecat_prompt_tokens_total counter\n\
         onecat_prompt_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_generation_tokens_total Cumulative post-first-token decode-phase tokens executed in engine decode/MTP steps (excludes the prefill-emitted first token per choice; matches decode TPS numerator and counts committed GPU decode steps before cancel or timeout).\n\
         # TYPE onecat_generation_tokens_total counter\n\
         onecat_generation_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefill_tokens_per_second Last measured prefill throughput.\n\
         # TYPE onecat_prefill_tokens_per_second gauge\n\
         onecat_prefill_tokens_per_second{{model=\"{escaped}\"}} {:.2}\n\
         # HELP onecat_decode_tokens_per_second Last measured decode throughput.\n\
         # TYPE onecat_decode_tokens_per_second gauge\n\
         onecat_decode_tokens_per_second{{model=\"{escaped}\"}} {:.2}\n\
         # HELP onecat_spec_decode_mtp_steps Configured speculative draft steps.\n\
         # TYPE onecat_spec_decode_mtp_steps gauge\n\
         onecat_spec_decode_mtp_steps{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_rounds_total Cumulative speculative verification rounds.\n\
         # TYPE onecat_spec_decode_rounds_total counter\n\
         onecat_spec_decode_rounds_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_accepted_tokens_total Cumulative accepted speculative tokens.\n\
         # TYPE onecat_spec_decode_accepted_tokens_total counter\n\
         onecat_spec_decode_accepted_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_avg_accept_length Mean accepted tokens per speculative round.\n\
         # TYPE onecat_spec_decode_avg_accept_length gauge\n\
         onecat_spec_decode_avg_accept_length{{model=\"{escaped}\"}} {:.4}\n\
         # HELP onecat_prefix_cache_hit_ratio Engine KV+GDN prefix cache token hit ratio [0..1].\n\
         # TYPE onecat_prefix_cache_hit_ratio gauge\n\
         onecat_prefix_cache_hit_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_prefix_cache_cached_tokens_total Cumulative prompt tokens served from prefix cache.\n\
         # TYPE onecat_prefix_cache_cached_tokens_total counter\n\
         onecat_prefix_cache_cached_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_cache_hits_total Cumulative requests hitting the engine prefix cache.\n\
         # TYPE onecat_prefix_cache_hits_total counter\n\
         onecat_prefix_cache_hits_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_cache_lookups_total Cumulative engine prefix cache lookups.\n\
         # TYPE onecat_prefix_cache_lookups_total counter\n\
         onecat_prefix_cache_lookups_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_cache_unit_evictions_total Cumulative FlashStates Unit Evictions reclaiming state+KV pairs.\n\
         # TYPE onecat_prefix_cache_unit_evictions_total counter\n\
         onecat_prefix_cache_unit_evictions_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_cache_unit_kv_blocks_reclaimed_total Cumulative KV blocks immediately reclaimed by FlashStates Unit Eviction.\n\
         # TYPE onecat_prefix_cache_unit_kv_blocks_reclaimed_total counter\n\
         onecat_prefix_cache_unit_kv_blocks_reclaimed_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_prefix_cache_orphan_kv_blocks_reclaimed_total Cumulative orphan KV blocks reclaimed before live state leaves.\n\
         # TYPE onecat_prefix_cache_orphan_kv_blocks_reclaimed_total counter\n\
         onecat_prefix_cache_orphan_kv_blocks_reclaimed_total{{model=\"{escaped}\"}} {}",
        stats.ready_secs,
        stats.running_reqs,
        stats.waiting_reqs,
        usize::from(stats.gpu_step_in_flight),
        stats.gpu_step_tokens,
        stats.kv_blocks_free,
        stats.kv_blocks_total,
        stats.kv_util,
        stats.total_prompt_tokens,
        stats.total_completion_tokens,
        stats.last_prefill_tps,
        stats.last_decode_tps,
        stats.mtp_steps,
        stats.mtp_rounds,
        stats.mtp_accepted_tokens,
        stats.avg_accept_len,
        prefix_hit_ratio,
        stats.prefix_cache_hit_tokens,
        stats.prefix_cache_hits,
        stats.prefix_cache_lookups,
        stats.prefix_unit_eviction.unit_evictions,
        stats.prefix_unit_eviction.unit_kv_blocks_reclaimed,
        stats.prefix_unit_eviction.orphan_kv_blocks_reclaimed,
    );
    let sx = &stats.spec.suffix;
    let _ = writeln!(
        out,
        "# HELP onecat_spec_suffix_rounds_total Cumulative sequence-rounds verified from model-free suffix drafts (--spec-suffix; included in the speculative totals).\n\
         # TYPE onecat_spec_suffix_rounds_total counter\n\
         onecat_spec_suffix_rounds_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_suffix_draft_proposed_total Cumulative suffix draft tokens proposed.\n\
         # TYPE onecat_spec_suffix_draft_proposed_total counter\n\
         onecat_spec_suffix_draft_proposed_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_suffix_draft_accepted_total Cumulative suffix draft tokens accepted by the target.\n\
         # TYPE onecat_spec_suffix_draft_accepted_total counter\n\
         onecat_spec_suffix_draft_accepted_total{{model=\"{escaped}\"}} {}",
        sx.seq_rounds, sx.draft_proposed, sx.draft_accepted,
    );
    if let Some(tiers) = stats.prefix_state_tiers {
        let _ = writeln!(
            out,
            "# HELP onecat_prefix_state_slots_capacity Total dedicated hybrid/SWA prefix state snapshot slots.\n\
             # TYPE onecat_prefix_state_slots_capacity gauge\n\
             onecat_prefix_state_slots_capacity{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_prefix_state_slots_free Free hybrid/SWA prefix state snapshot slots.\n\
             # TYPE onecat_prefix_state_slots_free gauge\n\
             onecat_prefix_state_slots_free{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_prefix_state_slots_tier Occupied prefix state snapshot slots by FlashStates tier.\n\
             # TYPE onecat_prefix_state_slots_tier gauge\n\
             onecat_prefix_state_slots_tier{{model=\"{escaped}\",tier=\"endpoint\"}} {}\n\
             onecat_prefix_state_slots_tier{{model=\"{escaped}\",tier=\"fork\"}} {}\n\
             onecat_prefix_state_slots_tier{{model=\"{escaped}\",tier=\"periodic\"}} {}\n\
             onecat_prefix_state_slots_tier{{model=\"{escaped}\",tier=\"superseded\"}} {}",
            tiers.capacity,
            tiers.free_slots,
            tiers.endpoint_count,
            tiers.fork_count,
            tiers.periodic_count,
            tiers.superseded_count,
        );
    }

    let (serve_l2_hits, serve_l2_evicts, hicache_l2_bytes) = serve.map_or((0, 0, 0), |m| {
        (
            m.hicache_l2_hits(),
            m.hicache_l2_evicts(),
            m.hicache_l2_bytes(),
        )
    });
    let hicache_l2_hits = stats.hicache_hits.max(serve_l2_hits);
    let hicache_l2_evicts = stats.hicache_evictions.max(serve_l2_evicts);

    let _ = writeln!(
        out,
        "# HELP onecat_hicache_l2_blocks Current resident KV blocks stored in L2 host HiCache.\n\
         # TYPE onecat_hicache_l2_blocks gauge\n\
         onecat_hicache_l2_blocks{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_hicache_l2_hits_total Cumulative L2 host HiCache prefix prefetch hits.\n\
         # TYPE onecat_hicache_l2_hits_total counter\n\
         onecat_hicache_l2_hits_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_hicache_l2_misses_total Cumulative L2 host HiCache prefix lookup misses.\n\
         # TYPE onecat_hicache_l2_misses_total counter\n\
         onecat_hicache_l2_misses_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_hicache_l2_evicts_total Cumulative L1-to-L2 host HiCache eviction writes.\n\
         # TYPE onecat_hicache_l2_evicts_total counter\n\
         onecat_hicache_l2_evicts_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_hicache_l2_prefetches_total Cumulative L2-to-L1 host HiCache block prefetches.\n\
         # TYPE onecat_hicache_l2_prefetches_total counter\n\
         onecat_hicache_l2_prefetches_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_hicache_l2_bytes Current bytes stored in L2 host HiCache.\n\
         # TYPE onecat_hicache_l2_bytes gauge\n\
         onecat_hicache_l2_bytes{{model=\"{escaped}\"}} {}",
        stats.hicache_l2_blocks,
        hicache_l2_hits,
        stats.hicache_misses,
        hicache_l2_evicts,
        stats.hicache_prefetches,
        hicache_l2_bytes,
    );

    super::metrics_spec::append_spec_telemetry(&mut out, &escaped, &stats.spec);

    if let Some(m) = serve {
        let ttft_cnt = m.ttft_count.load(Ordering::Relaxed);
        let ttft_sum_s = m.ttft_sum_us.load(Ordering::Relaxed) as f64 / 1e6;
        let ttft_max_s = m.ttft_max_us.load(Ordering::Relaxed) as f64 / 1e6;
        let ttft_mean_s = if ttft_cnt > 0 {
            ttft_sum_s / ttft_cnt as f64
        } else {
            0.0
        };

        let tpot_cnt = m.tpot_count.load(Ordering::Relaxed);
        let tpot_sum_s = m.tpot_sum_us.load(Ordering::Relaxed) as f64 / 1e6;
        let tpot_max_s = m.tpot_max_us.load(Ordering::Relaxed) as f64 / 1e6;
        let tpot_mean_s = if tpot_cnt > 0 {
            tpot_sum_s / tpot_cnt as f64
        } else {
            0.0
        };

        let _ = writeln!(
            out,
            "# HELP onecat_http_requests_active Currently active HTTP requests.\n\
             # TYPE onecat_http_requests_active gauge\n\
             onecat_http_requests_active{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_http_inflight_requests Currently admitted in-flight HTTP requests.\n\
             # TYPE onecat_http_inflight_requests gauge\n\
             onecat_http_inflight_requests{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_http_rejected_429_total HTTP requests rejected due to queue backpressure (429).\n\
             # TYPE onecat_http_rejected_429_total counter\n\
             onecat_http_rejected_429_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_http_auth_failed_total HTTP requests rejected due to authentication failure (401).\n\
             # TYPE onecat_http_auth_failed_total counter\n\
             onecat_http_auth_failed_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_http_requests_total Total HTTP requests by endpoint.\n\
             # TYPE onecat_http_requests_total counter\n\
             onecat_http_requests_total{{model=\"{escaped}\",endpoint=\"chat_completions\"}} {}\n\
             onecat_http_requests_total{{model=\"{escaped}\",endpoint=\"completions\"}} {}\n\
             onecat_http_requests_total{{model=\"{escaped}\",endpoint=\"responses\"}} {}\n\
             onecat_http_requests_total{{model=\"{escaped}\",endpoint=\"anthropic_messages\"}} {}\n\
             onecat_http_requests_total{{model=\"{escaped}\",endpoint=\"tokenize\"}} {}\n\
             # HELP onecat_http_requests_status_total HTTP requests by outcome.\n\
             # TYPE onecat_http_requests_status_total counter\n\
             onecat_http_requests_status_total{{model=\"{escaped}\",status=\"ok\"}} {}\n\
             onecat_http_requests_status_total{{model=\"{escaped}\",status=\"error\"}} {}\n\
             # HELP onecat_http_served_prompt_tokens_total Cumulative logical prompt tokens recorded at HTTP layer (includes prefix-cache hits; matches usage.prompt_tokens / input_tokens sum).\n\
             # TYPE onecat_http_served_prompt_tokens_total counter\n\
             onecat_http_served_prompt_tokens_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_http_served_completion_tokens_total Cumulative output completion tokens recorded at HTTP layer across streaming and non-streaming endpoints (includes the prefill-emitted first token per choice; matches usage.completion_tokens / output_tokens sum; records emitted tokens on SSE/Anthropic/Responses timeout or EOF, 0 on non-streaming OpenAI 504 timeout, and skips abrupt uncompleted SSE client disconnects).\n\
             # TYPE onecat_http_served_completion_tokens_total counter\n\
             onecat_http_served_completion_tokens_total{{model=\"{escaped}\"}} {}\n\
             # HELP onecat_prefix_cache_hit_rate Observed prompt prefix cache hit rate [0..1].\n\
             # TYPE onecat_prefix_cache_hit_rate gauge\n\
             onecat_prefix_cache_hit_rate{{model=\"{escaped}\"}} {:.6}\n\
             # HELP onecat_time_to_first_token_seconds Time to first token latency summary.\n\
             # TYPE onecat_time_to_first_token_seconds summary\n\
             onecat_time_to_first_token_seconds_sum{{model=\"{escaped}\"}} {:.6}\n\
             onecat_time_to_first_token_seconds_count{{model=\"{escaped}\"}} {}\n\
             onecat_time_to_first_token_seconds_mean{{model=\"{escaped}\"}} {:.6}\n\
             onecat_time_to_first_token_seconds_max{{model=\"{escaped}\"}} {:.6}\n\
             # HELP onecat_time_per_output_token_seconds Inter-token decode latency summary.\n\
             # TYPE onecat_time_per_output_token_seconds summary\n\
             onecat_time_per_output_token_seconds_sum{{model=\"{escaped}\"}} {:.6}\n\
             onecat_time_per_output_token_seconds_count{{model=\"{escaped}\"}} {}\n\
             onecat_time_per_output_token_seconds_mean{{model=\"{escaped}\"}} {:.6}\n\
             onecat_time_per_output_token_seconds_max{{model=\"{escaped}\"}} {:.6}",
            m.active_requests.load(Ordering::Relaxed),
            m.inflight_requests.load(Ordering::Relaxed),
            m.rejected_429.load(Ordering::Relaxed),
            m.auth_failed.load(Ordering::Relaxed),
            m.chat_requests.load(Ordering::Relaxed),
            m.comp_requests.load(Ordering::Relaxed),
            m.responses_requests.load(Ordering::Relaxed),
            m.anthropic_requests.load(Ordering::Relaxed),
            m.tokenize_requests.load(Ordering::Relaxed),
            m.requests_ok.load(Ordering::Relaxed),
            m.requests_err.load(Ordering::Relaxed),
            m.served_prompt_tokens.load(Ordering::Relaxed),
            m.served_completion_tokens.load(Ordering::Relaxed),
            m.prefix_cache_hit_rate(),
            ttft_sum_s,
            ttft_cnt,
            ttft_mean_s,
            ttft_max_s,
            tpot_sum_s,
            tpot_cnt,
            tpot_mean_s,
            tpot_max_s,
        );

        let pf_sum_s = m.req_prefill_time_sum_us.load(Ordering::Relaxed) as f64 / 1e6;
        let pf_cnt = m.req_prefill_time_count.load(Ordering::Relaxed);
        let dec_sum_s = m.req_decode_time_sum_us.load(Ordering::Relaxed) as f64 / 1e6;
        let dec_cnt = m.req_decode_time_count.load(Ordering::Relaxed);
        let req_cnt = m.req_summary_count.load(Ordering::Relaxed).max(ttft_cnt);
        let eff_pf_sum = if pf_cnt > 0 { pf_sum_s } else { ttft_sum_s };
        let eff_pf_cnt = if pf_cnt > 0 { pf_cnt } else { ttft_cnt };
        let eff_dec_sum = if dec_cnt > 0 { dec_sum_s } else { tpot_sum_s };
        let eff_dec_cnt = if dec_cnt > 0 { dec_cnt } else { req_cnt };
        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_running Number of requests currently running (Studio compat).\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:num_requests_waiting Number of requests waiting in queue (Studio compat).\n\
             # TYPE vllm:num_requests_waiting gauge\n\
             vllm:num_requests_waiting{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:kv_cache_usage_perc KV cache utilization ratio [0..1] (Studio/gateway compat).\n\
             # TYPE vllm:kv_cache_usage_perc gauge\n\
             vllm:kv_cache_usage_perc{{model_name=\"{escaped}\"}} {:.6}\n\
             # HELP vllm:time_to_first_token_seconds TTFT histogram summary (Studio compat).\n\
             # TYPE vllm:time_to_first_token_seconds summary\n\
             vllm:time_to_first_token_seconds_sum{{model_name=\"{escaped}\"}} {:.6}\n\
             vllm:time_to_first_token_seconds_count{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:request_prefill_time_seconds Request prefill duration (Studio compat).\n\
             # TYPE vllm:request_prefill_time_seconds summary\n\
             vllm:request_prefill_time_seconds_sum{{model_name=\"{escaped}\"}} {:.6}\n\
             vllm:request_prefill_time_seconds_count{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:request_decode_time_seconds Request decode duration (Studio compat).\n\
             # TYPE vllm:request_decode_time_seconds summary\n\
             vllm:request_decode_time_seconds_sum{{model_name=\"{escaped}\"}} {:.6}\n\
             vllm:request_decode_time_seconds_count{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:request_prompt_tokens Prompt tokens summary (Studio compat).\n\
             # TYPE vllm:request_prompt_tokens summary\n\
             vllm:request_prompt_tokens_sum{{model_name=\"{escaped}\"}} {}\n\
             vllm:request_prompt_tokens_count{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:request_generation_tokens Generated tokens summary (Studio compat).\n\
             # TYPE vllm:request_generation_tokens summary\n\
             vllm:request_generation_tokens_sum{{model_name=\"{escaped}\"}} {}\n\
             vllm:request_generation_tokens_count{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:prefix_cache_hits_total Prefix cache hit tokens (Studio compat).\n\
             # TYPE vllm:prefix_cache_hits_total counter\n\
             vllm:prefix_cache_hits_total{{model_name=\"{escaped}\"}} {}\n\
             # HELP vllm:prefix_cache_queries_total Prefix cache queried prompt tokens (Studio compat).\n\
             # TYPE vllm:prefix_cache_queries_total counter\n\
             vllm:prefix_cache_queries_total{{model_name=\"{escaped}\"}} {}",
            stats.running_reqs,
            stats.waiting_reqs,
            stats.kv_util,
            ttft_sum_s,
            ttft_cnt,
            eff_pf_sum,
            eff_pf_cnt,
            eff_dec_sum,
            eff_dec_cnt,
            m.served_prompt_tokens.load(Ordering::Relaxed),
            req_cnt,
            m.served_completion_tokens.load(Ordering::Relaxed),
            req_cnt,
            stats.prefix_cache_hit_tokens,
            stats.prefix_cache_total_prompt_tokens,
        );
    }
    super::metrics_spec::append_scheduler_telemetry(&mut out, &escaped, &stats.scheduler);

    out
}

#[cfg(test)]
#[path = "metrics_tests.rs"]
mod tests;
