// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Post-load resident KV capacity summary (RSI-0048), per-tier speculative vs
// regular decode accounting, active batch-width histograms, and optional GPU stage timing (RSI-0049).

use anyhow::Result;
use onecat_models::{ModelRunner, SpecGpuTiming};
use onecat_ops::{Event, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;
use serde::Serialize;
use tracing::info;

use super::types::RankInitReport;

/// Summary of RadixCache / HiCache block residency exposed on `GET /v1/radix_digest`.
#[derive(Debug, Clone, Serialize)]
pub struct RadixDigestInfo {
    pub worker_id: String,
    pub block_size: usize,
    pub hash_kind: String,
    pub l1_blocks: usize,
    pub l2_blocks: usize,
    pub hot_hashes: Vec<u64>,
}

/// Maximum optional per-round GPU timing samples retained per engine session before oldest-drop.
pub const MAX_SPEC_GPU_TIMING_SAMPLES: usize = 16_384;

#[derive(Debug, Clone, Default)]
pub struct StartupBreakdown {
    pub boot_s: f64,
    pub pread_h2d_s: f64,
    pub broadcast_s: f64,
    pub repack_s: f64,
    pub graph_s: f64,
    pub total_ready_s: f64,
    pub total_file_bytes: u64,
    pub aggregate_gb_per_s: f64,
    pub captured_buckets: Vec<usize>,
    pub mtp_steps: usize,
    pub mtp_captured_buckets: Vec<usize>,
    /// Post-load resident KV cache capacity reconciled across all ranks (RSI-0048).
    pub kv_resident: ResidentKvSummary,
    /// Post-load reconciled LM-head policy name and detail (RSI-0083).
    pub lm_head_policy: String,
    pub lm_head_reason: String,
}

impl StartupBreakdown {
    pub fn summary_line(&self) -> String {
        let lm_suffix = if self.lm_head_policy.is_empty() {
            String::new()
        } else {
            format!(" lm_head={}", self.lm_head_policy)
        };
        format!(
            "boot_s={:.3} pread_h2d_s={:.3} gb_per_s={:.2} broadcast_s={:.3} repack_s={:.3} graph_s={:.3} total_ready_s={:.3} buckets={:?} mtp_k={} mtp_buckets={:?}{lm_suffix}",
            self.boot_s,
            self.pread_h2d_s,
            self.aggregate_gb_per_s,
            self.broadcast_s,
            self.repack_s,
            self.graph_s,
            self.total_ready_s,
            self.captured_buckets,
            self.mtp_steps,
            self.mtp_captured_buckets
        )
    }
}

/// Post-load resident KV cache capacity reconciled across all participating ranks (excludes
/// CUDA Graph padding block), paired with the pre-load plan estimate and concurrency ceiling.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidentKvSummary {
    pub block_size: usize,
    pub planned_kv_blocks: usize,
    pub planned_kv_capacity_tokens: usize,
    pub usable_kv_blocks: usize,
    pub usable_kv_capacity_tokens: usize,
    pub limiting_rank: usize,
    pub graph_padding_blocks_excluded: usize,
    pub effective_max_context: usize,
    pub configured_max_concurrency: usize,
    pub kv_full_ctx_slots: usize,
    pub usable_gdn_slots: usize,
    pub prefix_gdn_slots: usize,
    pub per_rank_usable_kv_blocks: Vec<usize>,
}

impl ResidentKvSummary {
    pub fn from_post_load(
        plan: &SM70ExecutionPlan,
        usable_kv_blocks: usize,
        limiting_rank: usize,
        per_rank_usable_kv_blocks: Vec<usize>,
        usable_gdn_slots: usize,
        prefix_gdn_slots: usize,
    ) -> Self {
        let usable_kv_capacity_tokens = usable_kv_blocks.saturating_mul(plan.block_size);
        let kv_full_ctx_slots = usable_kv_capacity_tokens
            .checked_div(plan.max_context)
            .unwrap_or(0);
        Self {
            block_size: plan.block_size,
            planned_kv_blocks: plan.vram.num_kv_blocks,
            planned_kv_capacity_tokens: plan.vram.kv_capacity_tokens,
            usable_kv_blocks,
            usable_kv_capacity_tokens,
            limiting_rank,
            graph_padding_blocks_excluded: 1,
            effective_max_context: plan.max_context,
            configured_max_concurrency: plan.max_concurrency,
            kv_full_ctx_slots,
            usable_gdn_slots,
            prefix_gdn_slots,
            per_rank_usable_kv_blocks,
        }
    }

    /// Sustainable concurrent independent warm-prefix streams (capped by dedicated GDN prefix
    /// snapshot slots on hybrid GDN models, or by `configured_max_concurrency` on pure-attention).
    #[inline]
    pub fn warm_prefix_streams(&self) -> usize {
        if self.usable_gdn_slots > 0 {
            self.prefix_gdn_slots.min(self.configured_max_concurrency)
        } else {
            self.configured_max_concurrency
        }
    }

    /// Names the binding constraint on concurrent independent warm-prefix retention (RSI-0073).
    #[inline]
    pub fn warm_prefix_limited_by(&self) -> &'static str {
        if self.usable_gdn_slots > 0 && self.prefix_gdn_slots < self.configured_max_concurrency {
            "gdn_prefix_slots"
        } else {
            "configured_max_conc"
        }
    }

    pub fn summary_line(&self) -> String {
        let gdn_suffix = if self.usable_gdn_slots > 0 {
            format!(
                " | prefix_gdn_slots={} | warm_prefix_streams={} ({})",
                self.prefix_gdn_slots,
                self.warm_prefix_streams(),
                self.warm_prefix_limited_by(),
            )
        } else {
            String::new()
        };
        format!(
            "resident usable_blocks={} capacity_tokens={} (block={}, limiting_rank={}, excl_graph_padding_blocks={}) | pre_load_est={} blocks ({} tokens) | effective_max_ctx={} | configured_max_conc={} | kv_full_ctx_slots={}{gdn_suffix}",
            self.usable_kv_blocks,
            self.usable_kv_capacity_tokens,
            self.block_size,
            self.limiting_rank,
            self.graph_padding_blocks_excluded,
            self.planned_kv_blocks,
            self.planned_kv_capacity_tokens,
            self.effective_max_context,
            self.configured_max_concurrency,
            self.kv_full_ctx_slots,
        )
    }
}

/// Aggregates single-node rank startup timings and post-load resident KV capacity.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_single_node_startup(
    reports: &[RankInitReport],
    plan: &SM70ExecutionPlan,
    boot_s: f64,
    total_ready_s: f64,
    active_mtp_steps: usize,
    usable_kv_blocks: usize,
    limiting_rank: usize,
    usable_gdn_slots: usize,
    num_gdn_prefix_slots: usize,
) -> StartupBreakdown {
    let pread_h2d_s = reports
        .iter()
        .map(|r| r.timings.pread_h2d_s)
        .fold(0.0_f64, f64::max);
    let broadcast_s = reports
        .iter()
        .map(|r| r.timings.broadcast_s)
        .fold(0.0_f64, f64::max);
    let repack_s = reports
        .iter()
        .map(|r| r.timings.repack_s)
        .fold(0.0_f64, f64::max);
    let graph_s = reports.iter().map(|r| r.graph_s).fold(0.0_f64, f64::max);
    let total_file_bytes: u64 = reports.iter().map(|r| r.timings.file_bytes_read).sum();
    let aggregate_gb_per_s = if pread_h2d_s > 0.0 {
        (total_file_bytes as f64) / 1e9 / pread_h2d_s
    } else {
        0.0
    };
    let captured_buckets = reports[0].captured_buckets.clone();
    let mtp_captured_buckets = if active_mtp_steps > 0 {
        reports[0].mtp_captured_buckets.clone()
    } else {
        Vec::new()
    };
    let per_rank_usable_kv: Vec<usize> = reports.iter().map(|r| r.usable_kv_blocks).collect();
    StartupBreakdown {
        boot_s,
        pread_h2d_s,
        broadcast_s,
        repack_s,
        graph_s,
        total_ready_s,
        total_file_bytes,
        aggregate_gb_per_s,
        captured_buckets,
        mtp_steps: active_mtp_steps,
        mtp_captured_buckets,
        kv_resident: ResidentKvSummary::from_post_load(
            plan,
            usable_kv_blocks,
            limiting_rank,
            per_rank_usable_kv,
            usable_gdn_slots,
            num_gdn_prefix_slots,
        ),
        lm_head_policy: plan.accel.lm_head.policy.as_str().to_string(),
        lm_head_reason: plan.accel.lm_head.reason.clone(),
    }
}

/// Completes optional rank-0 GPU timing (prefers runner's split draft/verify events, falls back
/// to the rank worker's whole-round CUDA Event pair).
pub(super) fn finish_rank_spec_timing(
    want_timing: bool,
    runner: &mut dyn ModelRunner,
    rank_gpu_timer: &mut RankGpuTimer,
    stream: OnecatStream,
) -> Option<SpecGpuTiming> {
    if !want_timing {
        return None;
    }
    runner
        .finish_spec_gpu_timing()
        .or_else(|| rank_gpu_timer.finish_fallback(stream))
}

/// Emits both the READY startup breakdown and the post-load resident KV capacity line.
pub(super) fn print_ready_and_kv_banner(startup: &StartupBreakdown) {
    let ver = env!("CARGO_PKG_VERSION");
    println!("[1Cat-vLLM {ver} READY] {}", startup.summary_line());
    println!(
        "[1Cat-vLLM {ver} KV] {}",
        startup.kv_resident.summary_line()
    );
    if !startup.lm_head_policy.is_empty() {
        println!(
            "[1Cat-vLLM {ver} LM-HEAD] policy={} ({})",
            startup.lm_head_policy, startup.lm_head_reason
        );
    }
    let kv = &startup.kv_resident;
    info!(
        usable_kv_blocks = kv.usable_kv_blocks,
        usable_kv_capacity_tokens = kv.usable_kv_capacity_tokens,
        block_size = kv.block_size,
        limiting_rank = kv.limiting_rank,
        graph_padding_blocks_excluded = kv.graph_padding_blocks_excluded,
        planned_kv_blocks_est = kv.planned_kv_blocks,
        planned_kv_capacity_tokens_est = kv.planned_kv_capacity_tokens,
        effective_max_context = kv.effective_max_context,
        configured_max_concurrency = kv.configured_max_concurrency,
        kv_full_ctx_slots = kv.kv_full_ctx_slots,
        "reconciled post-load resident GPU KV capacity"
    );
}

/// Monotonic speculative & regular-decode accounting counters snapshotted inside `EngineStats`.
/// Every field is strictly monotonic so per-tier bench deltas are exact (`after.delta(&before)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecTelemetryStats {
    /// Total speculative GPU batch dispatches (`+1` per `MtpRound` GPU step).
    pub spec_batch_rounds: u64,
    /// Total speculative sequence-rounds (`+1` per sequence in each `MtpRound`).
    pub spec_seq_rounds: u64,
    /// Exact number of draft tokens proposed by the drafter (`sum(k)` per seq-round).
    pub draft_proposed: u64,
    /// Exact number of draft tokens accepted by the target BEFORE tail truncation (`sum(j)`).
    pub draft_accepted: u64,
    /// Exact number of accepted drafts actually delivered to users AFTER EOS/stop/budget trimming.
    pub draft_delivered: u64,
    /// Pre-truncation verified tokens (`sum(j + 1)`, i.e. accepted drafts + 1 bonus/correction).
    pub verified_tokens: u64,
    /// User-delivered speculative tokens (`sum(emitted)`, preserves `RSI-0019`).
    pub delivered_tokens: u64,
    /// Tail tokens trimmed by EOS, stop tokens/strings, `max_tokens`, or `max_context`.
    pub trimmed_tokens: u64,
    /// Sequence-rounds bucketed by active draft width `k` (`index = k - 1` for `k in 1..=8`).
    pub rounds_by_k: [u64; 8],
    /// Speculative GPU batch rounds bucketed by active draft width `k` (`index = k - 1`).
    pub batch_rounds_by_k: [u64; 8],
    /// Active sequence-count histogram for speculative GPU rounds (`1..=64`; index `0` = `>64`).
    pub spec_active_batch_hist: [u64; 65],
    /// Summed coordinator wall time (microseconds) across speculative GPU batch rounds only.
    pub spec_round_wall_us: u64,
    /// Pure non-speculative regular decode GPU steps (`prefill_tokens == 0 && decode_tokens > 0`).
    pub regular_decode_steps: u64,
    /// Tokens delivered by pure non-speculative regular decode steps.
    pub regular_decode_tokens: u64,
    /// Summed coordinator wall time (microseconds) across pure regular decode GPU steps.
    pub regular_decode_wall_us: u64,
    /// Active sequence-count histogram for pure regular decode GPU steps (`1..=64`; `0` = `>64`).
    pub regular_decode_batch_hist: [u64; 65],
}

impl Default for SpecTelemetryStats {
    fn default() -> Self {
        Self {
            spec_batch_rounds: 0,
            spec_seq_rounds: 0,
            draft_proposed: 0,
            draft_accepted: 0,
            draft_delivered: 0,
            verified_tokens: 0,
            delivered_tokens: 0,
            trimmed_tokens: 0,
            rounds_by_k: [0; 8],
            batch_rounds_by_k: [0; 8],
            spec_active_batch_hist: [0; 65],
            spec_round_wall_us: 0,
            regular_decode_steps: 0,
            regular_decode_tokens: 0,
            regular_decode_wall_us: 0,
            regular_decode_batch_hist: [0; 65],
        }
    }
}

#[inline]
fn batch_hist_bin(active_seqs: usize) -> usize {
    if active_seqs <= 64 { active_seqs } else { 0 }
}

impl SpecTelemetryStats {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_spec_batch(
        &mut self,
        active_seqs: usize,
        active_k: usize,
        seq_rounds: usize,
        draft_proposed: usize,
        draft_accepted: usize,
        draft_delivered: usize,
        verified_tokens: usize,
        delivered_tokens: usize,
        wall_us: u64,
    ) {
        if active_seqs > 0 {
            self.spec_batch_rounds += 1;
            self.spec_active_batch_hist[batch_hist_bin(active_seqs)] += 1;
            self.spec_round_wall_us = self.spec_round_wall_us.saturating_add(wall_us);
            if (1..=8).contains(&active_k) {
                self.batch_rounds_by_k[active_k - 1] += 1;
                self.rounds_by_k[active_k - 1] += seq_rounds as u64;
            }
        }
        self.spec_seq_rounds += seq_rounds as u64;
        self.draft_proposed += draft_proposed as u64;
        self.draft_accepted += draft_accepted as u64;
        self.draft_delivered += draft_delivered as u64;
        self.verified_tokens += verified_tokens as u64;
        self.delivered_tokens += delivered_tokens as u64;
        self.trimmed_tokens += verified_tokens.saturating_sub(delivered_tokens) as u64;
    }

    pub(super) fn record_regular_decode_step(
        &mut self,
        active_seqs: usize,
        decode_tokens: usize,
        wall_us: u64,
    ) {
        if active_seqs == 0 || decode_tokens == 0 {
            return;
        }
        self.regular_decode_steps += 1;
        self.regular_decode_tokens += decode_tokens as u64;
        self.regular_decode_wall_us = self.regular_decode_wall_us.saturating_add(wall_us);
        self.regular_decode_batch_hist[batch_hist_bin(active_seqs)] += 1;
    }

    /// Computes exact per-tier delta (`self - before`) with saturating arithmetic.
    pub fn delta(&self, before: &Self) -> Self {
        let mut out = Self {
            spec_batch_rounds: self
                .spec_batch_rounds
                .saturating_sub(before.spec_batch_rounds),
            spec_seq_rounds: self.spec_seq_rounds.saturating_sub(before.spec_seq_rounds),
            draft_proposed: self.draft_proposed.saturating_sub(before.draft_proposed),
            draft_accepted: self.draft_accepted.saturating_sub(before.draft_accepted),
            draft_delivered: self.draft_delivered.saturating_sub(before.draft_delivered),
            verified_tokens: self.verified_tokens.saturating_sub(before.verified_tokens),
            delivered_tokens: self
                .delivered_tokens
                .saturating_sub(before.delivered_tokens),
            trimmed_tokens: self.trimmed_tokens.saturating_sub(before.trimmed_tokens),
            rounds_by_k: [0; 8],
            batch_rounds_by_k: [0; 8],
            spec_active_batch_hist: [0; 65],
            spec_round_wall_us: self
                .spec_round_wall_us
                .saturating_sub(before.spec_round_wall_us),
            regular_decode_steps: self
                .regular_decode_steps
                .saturating_sub(before.regular_decode_steps),
            regular_decode_tokens: self
                .regular_decode_tokens
                .saturating_sub(before.regular_decode_tokens),
            regular_decode_wall_us: self
                .regular_decode_wall_us
                .saturating_sub(before.regular_decode_wall_us),
            regular_decode_batch_hist: [0; 65],
        };
        for i in 0..8 {
            out.rounds_by_k[i] = self.rounds_by_k[i].saturating_sub(before.rounds_by_k[i]);
            out.batch_rounds_by_k[i] =
                self.batch_rounds_by_k[i].saturating_sub(before.batch_rounds_by_k[i]);
        }
        for i in 0..65 {
            out.spec_active_batch_hist[i] =
                self.spec_active_batch_hist[i].saturating_sub(before.spec_active_batch_hist[i]);
            out.regular_decode_batch_hist[i] = self.regular_decode_batch_hist[i]
                .saturating_sub(before.regular_decode_batch_hist[i]);
        }
        out
    }

    /// True draft acceptance rate `total_draft_accepted / total_draft_proposed` (`None` when 0 proposed).
    pub fn draft_accept_rate(&self) -> Option<f64> {
        (self.draft_proposed > 0).then(|| self.draft_accepted as f64 / self.draft_proposed as f64)
    }

    /// Post-truncation user-delivered draft rate `total_draft_delivered / total_draft_proposed`.
    pub fn draft_delivered_rate(&self) -> Option<f64> {
        (self.draft_proposed > 0).then(|| self.draft_delivered as f64 / self.draft_proposed as f64)
    }

    /// Mean verified tokens per sequence-round BEFORE EOS/stop/budget truncation (`(j + 1)`).
    pub fn avg_verified_len(&self) -> Option<f64> {
        (self.spec_seq_rounds > 0)
            .then(|| self.verified_tokens as f64 / self.spec_seq_rounds as f64)
    }

    /// Mean user-delivered tokens per sequence-round AFTER truncation (matches `avg_accept_len`).
    pub fn avg_delivered_len(&self) -> Option<f64> {
        (self.spec_seq_rounds > 0)
            .then(|| self.delivered_tokens as f64 / self.spec_seq_rounds as f64)
    }

    /// Mean coordinator wall time (ms) per speculative GPU batch round (excludes prefill wait).
    pub fn spec_batch_wall_ms(&self) -> Option<f64> {
        (self.spec_batch_rounds > 0)
            .then(|| (self.spec_round_wall_us as f64 / 1000.0) / self.spec_batch_rounds as f64)
    }

    /// Mean coordinator wall time (ms) per regular decode GPU step.
    pub fn regular_step_wall_ms(&self) -> Option<f64> {
        (self.regular_decode_steps > 0).then(|| {
            (self.regular_decode_wall_us as f64 / 1000.0) / self.regular_decode_steps as f64
        })
    }

    /// Speculative-only GPU rounds that executed at active batch width `>= target_width` (RSI-0049).
    pub fn full_width_spec_rounds(&self, target_width: usize) -> u64 {
        if target_width == 0 {
            return 0;
        }
        let mut sum = self.spec_active_batch_hist[0];
        if target_width <= 64 {
            sum += self.spec_active_batch_hist[target_width..]
                .iter()
                .sum::<u64>();
        }
        sum
    }

    /// Regular (non-speculative) decode GPU steps at active batch width `>= target_width` (RSI-0049).
    pub fn full_width_reg_rounds(&self, target_width: usize) -> u64 {
        if target_width == 0 {
            return 0;
        }
        let mut sum = self.regular_decode_batch_hist[0];
        if target_width <= 64 {
            sum += self.regular_decode_batch_hist[target_width..]
                .iter()
                .sum::<u64>();
        }
        sum
    }

    /// Total decode-only GPU rounds (speculative + regular) that executed at width `>= target_width`.
    pub fn full_width_decode_rounds(&self, target_width: usize) -> u64 {
        self.full_width_spec_rounds(target_width) + self.full_width_reg_rounds(target_width)
    }

    /// Formats non-zero active-K distribution as `{k:rounds,...}`.
    pub fn format_k_dist(&self) -> String {
        let mut parts = Vec::new();
        for (i, &n) in self.rounds_by_k.iter().enumerate() {
            if n > 0 {
                parts.push(format!("{}:{n}", i + 1));
            }
        }
        format!("{{{}}}", parts.join(","))
    }

    /// Formats non-zero active batch-width histogram as `{b:steps,...}`.
    pub fn format_batch_hist(hist: &[u64; 65]) -> String {
        let mut parts = Vec::new();
        for (b, &n) in hist.iter().enumerate().skip(1) {
            if n > 0 {
                parts.push(format!("{b}:{n}"));
            }
        }
        if hist[0] > 0 {
            parts.push(format!(">64:{}", hist[0]));
        }
        format!("{{{}}}", parts.join(","))
    }
}

/// Always-on zero-CUDA-overhead CPU sample recorded for every speculative batch round (RSI-0049),
/// enabling per-width clean steady-state wall/acceptance filtering even when GPU events are off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecRoundSample {
    pub wall_us: f32,
    pub active_batch: u16,
    pub active_k: u8,
    pub overlapped_with_lane: bool,
    pub had_trim: bool,
    pub proposed: u16,
    pub accepted: u16,
    pub delivered: u16,
}

/// Aggregated clean full-width steady-state speculative metrics (zero GPU event overhead).
#[derive(Debug, Clone, PartialEq)]
pub struct SpecSteadySummary {
    pub total_samples: usize,
    pub eligible_rounds: usize,
    pub lane_overlap_rounds: usize,
    pub trimmed_rounds: usize,
    pub clean_seq_rounds: u64,
    pub clean_proposed: u64,
    pub clean_accepted: u64,
    pub clean_delivered: u64,
    pub wall_p50_ms: Option<f64>,
    pub wall_p95_ms: Option<f64>,
    pub wall_mean_ms: Option<f64>,
}

impl SpecSteadySummary {
    pub fn from_clean_full_width(
        samples: &[SpecRoundSample],
        min_batch: usize,
        expected_k: Option<usize>,
    ) -> Self {
        let mut wall_ms = Vec::new();
        let (mut lane_overlap_rounds, mut trimmed_rounds) = (0usize, 0usize);
        let (mut clean_seq_rounds, mut clean_proposed, mut clean_accepted, mut clean_delivered) =
            (0u64, 0u64, 0u64, 0u64);
        for s in samples {
            lane_overlap_rounds += usize::from(s.overlapped_with_lane);
            trimmed_rounds += usize::from(s.had_trim);
            if (s.active_batch as usize) >= min_batch.max(1)
                && expected_k.is_none_or(|k| (s.active_k as usize) == k)
                && !s.overlapped_with_lane
                && !s.had_trim
            {
                if s.wall_us.is_finite() && s.wall_us > 0.0 {
                    wall_ms.push(s.wall_us as f64 / 1000.0);
                }
                clean_seq_rounds += s.active_batch as u64;
                clean_proposed += s.proposed as u64;
                clean_accepted += s.accepted as u64;
                clean_delivered += s.delivered as u64;
            }
        }
        wall_ms.sort_by(f64::total_cmp);
        let wall_mean_ms =
            (!wall_ms.is_empty()).then(|| wall_ms.iter().sum::<f64>() / wall_ms.len() as f64);
        Self {
            total_samples: samples.len(),
            eligible_rounds: wall_ms.len(),
            lane_overlap_rounds,
            trimmed_rounds,
            clean_seq_rounds,
            clean_proposed,
            clean_accepted,
            clean_delivered,
            wall_p50_ms: percentile_sorted(&wall_ms, 0.50),
            wall_p95_ms: percentile_sorted(&wall_ms, 0.95),
            wall_mean_ms,
        }
    }

    pub fn clean_accept_rate(&self) -> Option<f64> {
        (self.clean_proposed > 0).then(|| self.clean_accepted as f64 / self.clean_proposed as f64)
    }

    pub fn clean_avg_delivered(&self) -> Option<f64> {
        (self.clean_seq_rounds > 0)
            .then(|| self.clean_delivered as f64 / self.clean_seq_rounds as f64)
    }
}

pub(super) fn push_bounded_sample<T>(q: &mut Vec<T>, sample: T) {
    if q.len() >= MAX_SPEC_GPU_TIMING_SAMPLES {
        let drain_n = (q.len() / 4).max(1);
        q.drain(..drain_n);
    }
    q.push(sample);
}

/// One optional low-overhead GPU timing sample recorded on rank 0 during an `MtpRound`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecGpuTimingSample {
    pub draft_us: Option<f32>,
    pub verify_us: Option<f32>,
    pub total_gpu_us: f32,
    pub wall_us: f32,
    pub active_batch: u16,
    pub active_k: u8,
    pub overlapped_with_lane: bool,
    pub had_trim: bool,
    pub fused_super_graph: bool,
}

/// Aggregated P50/P95 GPU stage timing report for one benchmark tier (or filtered steady subset).
#[derive(Debug, Clone, PartialEq)]
pub struct SpecGpuTimingSummary {
    pub samples: usize,
    pub split_samples: usize,
    pub fused_samples: usize,
    pub lane_overlap_samples: usize,
    pub draft_p50_ms: Option<f64>,
    pub draft_p95_ms: Option<f64>,
    pub verify_p50_ms: Option<f64>,
    pub verify_p95_ms: Option<f64>,
    pub gpu_round_p50_ms: Option<f64>,
    pub gpu_round_p95_ms: Option<f64>,
    pub wall_p50_ms: Option<f64>,
    pub wall_p95_ms: Option<f64>,
    pub wall_mean_ms: Option<f64>,
}

pub fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = (((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    sorted.get(idx.min(sorted.len() - 1)).copied()
}

impl SpecGpuTimingSummary {
    pub fn from_samples(samples: &[SpecGpuTimingSample]) -> Self {
        let mut draft_ms = Vec::new();
        let mut verify_ms = Vec::new();
        let mut round_ms = Vec::with_capacity(samples.len());
        let mut wall_ms = Vec::with_capacity(samples.len());
        let mut fused_samples = 0usize;
        let mut lane_overlap_samples = 0usize;

        for s in samples {
            if s.fused_super_graph {
                fused_samples += 1;
            }
            if s.overlapped_with_lane {
                lane_overlap_samples += 1;
            }
            if s.total_gpu_us.is_finite() && s.total_gpu_us >= 0.0 {
                round_ms.push(s.total_gpu_us as f64 / 1000.0);
            }
            if s.wall_us.is_finite() && s.wall_us > 0.0 {
                wall_ms.push(s.wall_us as f64 / 1000.0);
            }
            if let (Some(d), Some(v)) = (s.draft_us, s.verify_us)
                && d.is_finite()
                && v.is_finite()
                && d >= 0.0
                && v >= 0.0
            {
                draft_ms.push(d as f64 / 1000.0);
                verify_ms.push(v as f64 / 1000.0);
            }
        }
        draft_ms.sort_by(f64::total_cmp);
        verify_ms.sort_by(f64::total_cmp);
        round_ms.sort_by(f64::total_cmp);
        wall_ms.sort_by(f64::total_cmp);
        let wall_mean_ms =
            (!wall_ms.is_empty()).then(|| wall_ms.iter().sum::<f64>() / wall_ms.len() as f64);

        Self {
            samples: samples.len(),
            split_samples: draft_ms.len(),
            fused_samples,
            lane_overlap_samples,
            draft_p50_ms: percentile_sorted(&draft_ms, 0.50),
            draft_p95_ms: percentile_sorted(&draft_ms, 0.95),
            verify_p50_ms: percentile_sorted(&verify_ms, 0.50),
            verify_p95_ms: percentile_sorted(&verify_ms, 0.95),
            gpu_round_p50_ms: percentile_sorted(&round_ms, 0.50),
            gpu_round_p95_ms: percentile_sorted(&round_ms, 0.95),
            wall_p50_ms: percentile_sorted(&wall_ms, 0.50),
            wall_p95_ms: percentile_sorted(&wall_ms, 0.95),
            wall_mean_ms,
        }
    }

    /// Aggregates ONLY clean full-width speculative rounds (`active_batch >= min_batch`, matching
    /// optional `expected_k`, zero in-flight lane overlap, zero budget/EOS truncation) directly at
    /// the per-round sample source (RSI-0049 steady-state filter).
    pub fn from_clean_full_width_samples(
        samples: &[SpecGpuTimingSample],
        min_batch: usize,
        expected_k: Option<usize>,
    ) -> Self {
        let filtered: Vec<SpecGpuTimingSample> = samples
            .iter()
            .copied()
            .filter(|s| {
                (s.active_batch as usize) >= min_batch.max(1)
                    && expected_k.is_none_or(|k| (s.active_k as usize) == k)
                    && !s.overlapped_with_lane
                    && !s.had_trim
            })
            .collect();
        Self::from_samples(&filtered)
    }
}

/// Fallback per-rank whole-round CUDA Event pair for speculative runners without internal split events.
#[derive(Default)]
pub(super) struct RankGpuTimer {
    events: Option<(Event, Event)>,
    armed: bool,
}

impl RankGpuTimer {
    pub(super) fn mark_start(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if self.events.is_none() {
            self.events = Some((Event::new(sess, true)?, Event::new(sess, true)?));
        }
        self.armed = false;
        if let Some((ref start, _)) = self.events {
            start.record(stream)?;
            self.armed = true;
        }
        Ok(())
    }

    pub(super) fn finish_fallback(&mut self, stream: OnecatStream) -> Option<SpecGpuTiming> {
        if !self.armed {
            return None;
        }
        self.armed = false;
        let (start, end) = self.events.as_ref()?;
        end.record(stream).ok()?;
        end.sync().ok()?;
        let us = Event::elapsed_us(start, end).ok()?;
        (us.is_finite() && us >= 0.0).then_some(SpecGpuTiming {
            draft_us: None,
            verify_us: None,
            total_gpu_us: us,
            fused_super_graph: false,
        })
    }
}

#[cfg(test)]
#[path = "telemetry_tests.rs"]
mod tests;
