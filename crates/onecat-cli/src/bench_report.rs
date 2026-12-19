// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Benchmark reporting helpers for RSI-0048 (resident vs estimated KV)
// and RSI-0049 (per-tier draft acceptance rate, regular vs speculative decode breakdown,
// decode-only active batch-width histograms, stream overlap, and optional GPU stage timing).

use std::time::Instant;

use onecat_engine::{
    EngineStats, ResidentKvSummary, SpecGpuTimingSummary, SpecSteadySummary, SpecTelemetryStats,
};
use onecat_plan::SM70ExecutionPlan;

/// Client-side decode interval overlap metrics across concurrent benchmark streams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StreamOverlapStats {
    /// Duration (ms) where all `concurrency` streams were simultaneously decoding
    /// (`max(0, min(last) - max(first))`). Zero means no full-width steady-state window existed.
    pub(crate) full_width_overlap_ms: f64,
    /// Peak number of streams simultaneously inside their `(first_token, last_token)` interval.
    pub(crate) max_concurrent_streams: usize,
}

/// Computes exact full-width overlap window and sweep-line peak concurrent decoding streams.
pub(crate) fn compute_stream_overlap(intervals: &[(Instant, Instant)]) -> StreamOverlapStats {
    if intervals.is_empty() {
        return StreamOverlapStats {
            full_width_overlap_ms: 0.0,
            max_concurrent_streams: 0,
        };
    }
    let Some(max_first) = intervals.iter().map(|&(f, _)| f).max() else {
        return StreamOverlapStats {
            full_width_overlap_ms: 0.0,
            max_concurrent_streams: 0,
        };
    };
    let Some(min_last) = intervals.iter().map(|&(_, l)| l).min() else {
        return StreamOverlapStats {
            full_width_overlap_ms: 0.0,
            max_concurrent_streams: 0,
        };
    };
    let full_width_overlap_ms = if min_last > max_first {
        min_last.duration_since(max_first).as_secs_f64() * 1000.0
    } else {
        0.0
    };

    // Sweep-line peak overlap: sort by timestamp, breaking ties with ends (-1) before starts (+1)
    // so touching intervals `[a, b]` and `[b, c]` do not falsely count as overlapping.
    // Ignore zero-width intervals (`last == first`) so an end (-1) never precedes its own start.
    let mut events: Vec<(Instant, i8)> = Vec::with_capacity(intervals.len() * 2);
    for &(first, last) in intervals {
        if last > first {
            events.push((first, 1));
            events.push((last, -1));
        }
    }
    events.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut active = 0isize;
    let mut peak = 0usize;
    for (_, delta) in events {
        active += delta as isize;
        if active > peak as isize {
            peak = active as usize;
        }
    }
    StreamOverlapStats {
        full_width_overlap_ms,
        max_concurrent_streams: peak.max(1),
    }
}

fn fmt_opt_pct(rate: Option<f64>) -> String {
    match rate {
        Some(r) => format!("{:.2}%", r * 100.0),
        None => "n/a".to_string(),
    }
}

fn fmt_opt_f64(val: Option<f64>, suffix: &str) -> String {
    match val {
        Some(v) => format!("{v:.2}{suffix}"),
        None => "n/a".to_string(),
    }
}

pub(crate) fn format_kv_startup_lines(kv: &ResidentKvSummary) -> (String, String) {
    let line1 = format!(
        "  kv_resident     : {} usable blocks = {} tokens (block={}, limiting_rank={}, excl_graph_padding={}; pre_load_est={} blocks = {} tokens)",
        kv.usable_kv_blocks,
        kv.usable_kv_capacity_tokens,
        kv.block_size,
        kv.limiting_rank,
        kv.graph_padding_blocks_excluded,
        kv.planned_kv_blocks,
        kv.planned_kv_capacity_tokens,
    );
    let gdn_note = if kv.usable_gdn_slots > 0 {
        format!(
            " prefix_gdn_slots={} warm_prefix_streams={} (limited_by={})",
            kv.prefix_gdn_slots,
            kv.warm_prefix_streams(),
            kv.warm_prefix_limited_by(),
        )
    } else {
        String::new()
    };
    let line2 = format!(
        "  kv_limits       : effective_max_ctx={} configured_max_conc={} kv_full_ctx_slots={}{gdn_note}",
        kv.effective_max_context, kv.configured_max_concurrency, kv.kv_full_ctx_slots,
    );
    (line1, line2)
}

pub(crate) fn format_bench_concurrency_line(
    workload_concurrency: usize,
    resource_max_concurrency: usize,
    explicit_cap: bool,
) -> String {
    let source = if explicit_cap {
        "explicit"
    } else {
        "default=max(concurrency,16)"
    };
    format!(
        "  concurrency     : workload_concurrency={workload_concurrency} resource_max_concurrency={resource_max_concurrency} ({source})"
    )
}

pub(crate) fn format_bench_spec_tag(plan: &SM70ExecutionPlan, active_steps: usize) -> String {
    if active_steps == 0 || !plan.accel.spec.active {
        return "off".to_string();
    }
    let Some(method) = plan.accel.spec.policy.method() else {
        return "off".to_string();
    };
    let mode = if plan.spec_dynamic && active_steps > 1 {
        "dynamic"
    } else {
        "fixed"
    };
    format!("{method}(k={active_steps},{mode})")
}

pub(crate) fn format_bench_spec_line(plan: &SM70ExecutionPlan, active_steps: usize) -> String {
    if active_steps == 0 || !plan.accel.spec.active {
        return "  speculative     : off (method=none policy=none steps=0)".to_string();
    }
    let Some(method) = plan.accel.spec.policy.method() else {
        return "  speculative     : off (method=none policy=none steps=0)".to_string();
    };
    let mode = if plan.spec_dynamic && active_steps > 1 {
        "dynamic"
    } else {
        "fixed"
    };
    format!(
        "  speculative     : method={method} policy={} steps={active_steps} mode={mode}",
        plan.accel.spec.policy.as_str(),
    )
}

pub(crate) fn format_spec_detail_line(
    spec: &SpecTelemetryStats,
    end_to_end_round_ms: Option<f64>,
) -> String {
    format!(
        "  -> spec seq_rounds={} batch_rounds={} proposed={} accepted={} delivered_drafts={} draft_accept_rate={} draft_delivered_rate={} pre_trunc_tokens={} delivered_tokens={} trimmed={} avg_pre_trunc={} avg_delivered={} k_dist={} end_to_end_round_ms={} spec_round_wall_ms={}",
        spec.spec_seq_rounds,
        spec.spec_batch_rounds,
        spec.draft_proposed,
        spec.draft_accepted,
        spec.draft_delivered,
        fmt_opt_pct(spec.draft_accept_rate()),
        fmt_opt_pct(spec.draft_delivered_rate()),
        spec.verified_tokens,
        spec.delivered_tokens,
        spec.trimmed_tokens,
        fmt_opt_f64(spec.avg_verified_len(), ""),
        fmt_opt_f64(spec.avg_delivered_len(), ""),
        spec.format_k_dist(),
        fmt_opt_f64(end_to_end_round_ms, ""),
        fmt_opt_f64(spec.spec_batch_wall_ms(), ""),
    )
}

pub(crate) fn format_decode_breakdown_line(spec: &SpecTelemetryStats) -> String {
    let spec_wall_ms = spec.spec_round_wall_us as f64 / 1000.0;
    let reg_wall_ms = spec.regular_decode_wall_us as f64 / 1000.0;
    format!(
        "  -> decode spec_batch_rounds={} spec_delivered={} spec_wall_ms={:.2} reg_steps={} reg_delivered={} reg_wall_ms={:.2} active_batch_hist={{spec:{},reg:{}}}",
        spec.spec_batch_rounds,
        spec.delivered_tokens,
        spec_wall_ms,
        spec.regular_decode_steps,
        spec.regular_decode_tokens,
        reg_wall_ms,
        SpecTelemetryStats::format_batch_hist(&spec.spec_active_batch_hist),
        SpecTelemetryStats::format_batch_hist(&spec.regular_decode_batch_hist),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_stream_concurrency_line(
    concurrency: usize,
    ttft_min_ms: f64,
    ttft_p50_ms: f64,
    ttft_max_ms: f64,
    wall_ms: f64,
    overlap: StreamOverlapStats,
    full_width_primary_rounds: u64,
    full_width_reg_rounds: u64,
) -> String {
    let spread_ms = ttft_max_ms - ttft_min_ms;
    let steady_note = if overlap.full_width_overlap_ms <= 0.0 || full_width_primary_rounds == 0 {
        format!(" (no C{concurrency} steady-state window)")
    } else {
        String::new()
    };
    format!(
        "  -> streams={concurrency} ttft_min={ttft_min_ms:.2}ms ttft_p50={ttft_p50_ms:.2}ms ttft_max={ttft_max_ms:.2}ms spread={spread_ms:.2}ms wall={wall_ms:.2}ms full_width_overlap={:.2}ms{steady_note} max_stream_overlap={} full_width_decode_rounds(B>={concurrency})={full_width_primary_rounds} full_width_reg_rounds(B>={concurrency})={full_width_reg_rounds}",
        overlap.full_width_overlap_ms, overlap.max_concurrent_streams,
    )
}

/// Formats always-on zero-CUDA-overhead clean full-width steady-state speculative wall-clock &
/// acceptance metrics (`width>=C`, optional fixed `K`, zero lane overlap, zero trim) (RSI-0049).
pub(crate) fn format_spec_steady_line(
    steady: &SpecSteadySummary,
    meta: SteadyTimingMeta,
    full_width_spec_rounds: u64,
    full_width_reg_rounds: u64,
) -> String {
    let k_tag = meta
        .expected_k
        .map_or_else(|| "any".to_string(), |k| k.to_string());
    format!(
        "  -> spec_steady width>={} k={k_tag} eligible={}/{} full_width_spec={full_width_spec_rounds} full_width_reg={full_width_reg_rounds} lane_overlap={} trimmed_rounds={} accept_rate={} avg_delivered={} wall_p50={} wall_p95={} wall_mean={} early_stop={}",
        meta.target_width,
        steady.eligible_rounds,
        meta.total_spec_rounds,
        steady.lane_overlap_rounds,
        steady.trimmed_rounds,
        fmt_opt_pct(steady.clean_accept_rate()),
        fmt_opt_f64(steady.clean_avg_delivered(), ""),
        fmt_opt_f64(steady.wall_p50_ms, "ms"),
        fmt_opt_f64(steady.wall_p95_ms, "ms"),
        fmt_opt_f64(steady.wall_mean_ms, "ms"),
        meta.early_stop,
    )
}

pub(crate) fn format_spec_gpu_timing_line(
    summary: &SpecGpuTimingSummary,
    spec: &SpecTelemetryStats,
) -> String {
    format!(
        "  -> spec_gpu_timing samples={} split={} fused={} lane_overlap={} draft_p50={} draft_p95={} verify_p50={} verify_p95={} gpu_round_p50={} gpu_round_p95={} full_round_wall_ms={}",
        summary.samples,
        summary.split_samples,
        summary.fused_samples,
        summary.lane_overlap_samples,
        fmt_opt_f64(summary.draft_p50_ms, "ms"),
        fmt_opt_f64(summary.draft_p95_ms, "ms"),
        fmt_opt_f64(summary.verify_p50_ms, "ms"),
        fmt_opt_f64(summary.verify_p95_ms, "ms"),
        fmt_opt_f64(summary.gpu_round_p50_ms, "ms"),
        fmt_opt_f64(summary.gpu_round_p95_ms, "ms"),
        fmt_opt_f64(spec.spec_batch_wall_ms(), "ms"),
    )
}

/// Metadata describing wave-level compliance gates for `format_spec_gpu_steady_line` (RSI-0049).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SteadyTimingMeta {
    pub(crate) target_width: usize,
    pub(crate) expected_k: Option<usize>,
    pub(crate) total_spec_rounds: u64,
    pub(crate) missing_samples: u64,
    pub(crate) regular_decode_steps: u64,
    pub(crate) early_stop: bool,
}

/// Formats the clean full-width (`B >= target_width`, optional fixed `K`, zero trim, zero lane
/// overlap) steady-state subset directly from per-round GPU timing samples (RSI-0049).
pub(crate) fn format_spec_gpu_steady_line(
    steady: &SpecGpuTimingSummary,
    meta: SteadyTimingMeta,
) -> String {
    let k_tag = meta
        .expected_k
        .map_or_else(|| "any".to_string(), |k| k.to_string());
    format!(
        "  -> spec_gpu_steady width>={} k={k_tag} eligible={}/{} missing={} reg_steps={} early_stop={} split={} draft_p50={} draft_p95={} verify_p50={} verify_p95={} gpu_round_p50={} gpu_round_p95={} wall_p50={} wall_p95={} wall_mean={}",
        meta.target_width,
        steady.samples,
        meta.total_spec_rounds,
        meta.missing_samples,
        meta.regular_decode_steps,
        meta.early_stop,
        steady.split_samples,
        fmt_opt_f64(steady.draft_p50_ms, "ms"),
        fmt_opt_f64(steady.draft_p95_ms, "ms"),
        fmt_opt_f64(steady.verify_p50_ms, "ms"),
        fmt_opt_f64(steady.verify_p95_ms, "ms"),
        fmt_opt_f64(steady.gpu_round_p50_ms, "ms"),
        fmt_opt_f64(steady.gpu_round_p95_ms, "ms"),
        fmt_opt_f64(steady.wall_p50_ms, "ms"),
        fmt_opt_f64(steady.wall_p95_ms, "ms"),
        fmt_opt_f64(steady.wall_mean_ms, "ms"),
    )
}

pub(crate) fn format_mtp_summary_line(final_stats: &EngineStats) -> String {
    let s = &final_stats.spec;
    format!(
        "\nMTP Summary: mtp_steps={} total_rounds={} total_accepted={} avg_accept_len={:.2} draft_proposed={} draft_accepted={} draft_accept_rate={} draft_delivered={} pre_trunc_tokens={} trimmed={} k_dist={} spec_batch_rounds={} reg_decode_steps={} reg_decode_tokens={}",
        final_stats.mtp_steps,
        final_stats.mtp_rounds,
        final_stats.mtp_accepted_tokens,
        final_stats.avg_accept_len,
        s.draft_proposed,
        s.draft_accepted,
        fmt_opt_pct(s.draft_accept_rate()),
        s.draft_delivered,
        s.verified_tokens,
        s.trimmed_tokens,
        s.format_k_dist(),
        s.spec_batch_rounds,
        s.regular_decode_steps,
        s.regular_decode_tokens,
    ) + &format_suffix_suffix(&s.suffix)
}

/// ` suffix_rounds=.. suffix_draft_accept_rate=..` when suffix drafts ran (`--spec-suffix`), else empty.
fn format_suffix_suffix(sx: &onecat_engine::engine::telemetry::SuffixTelemetry) -> String {
    if sx.seq_rounds == 0 {
        return String::new();
    }
    format!(
        " suffix_rounds={} suffix_draft_proposed={} suffix_draft_accepted={} suffix_draft_accept_rate={}",
        sx.seq_rounds,
        sx.draft_proposed,
        sx.draft_accepted,
        fmt_opt_pct(sx.accept_rate())
    )
}

#[cfg(test)]
#[path = "bench_report_tests.rs"]
mod tests;
