// SPDX-License-Identifier: Apache-2.0
// onecat-loc-exempt: Cohesive SGLang-aligned scheduling policy, AdmissionWatermark, unified StepBudgetController, and ITL telemetry
//! Unified SGLang-aligned scheduling policy, admission memory watermark, PP1/PP4 phase budget
//! controller, Aging-SRPT prefill ordering, and bounded rolling ITL/queue-wait telemetry.
//!
//! Choose members before reserving state. Every dispatched GPU step remains strictly pure
//! (Pure FULL-Graph Decode / SpecDecode vs Pure Prefill) to preserve V100 SM70 CUDA Graphs.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use onecat_plan::SchedulePolicyKind;

use super::{ActiveSequence, ContinuousScheduler, GenerateRequest, ScheduledWork};

/// Waiting-queue request ordering policy (`--schedule-policy lpm|fcfs|priority`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulePolicy {
    /// SGLang Longest Prefix Match (L1 > L2 warm > cold, shorter uncached tie-break, anti-starvation).
    #[default]
    Lpm,
    /// Strict First-Come First-Served ordering (skips RadixTree LPM reordering).
    Fcfs,
    /// Per-request integer `priority` ordering (lower value = higher precedence).
    Priority,
}

impl SchedulePolicy {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lpm => "lpm",
            Self::Fcfs => "fcfs",
            Self::Priority => "priority",
        }
    }
}

impl From<SchedulePolicyKind> for SchedulePolicy {
    fn from(kind: SchedulePolicyKind) -> Self {
        match kind {
            SchedulePolicyKind::Lpm => Self::Lpm,
            SchedulePolicyKind::Fcfs => Self::Fcfs,
            SchedulePolicyKind::Priority => Self::Priority,
        }
    }
}

/// High-level scheduler phase surfaced via `/v1/1cat/status` and `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulerPhase {
    #[default]
    Idle,
    Decode,
    DecodeCoalescing,
    PrefillBurst,
    DecodeYield,
}

impl SchedulerPhase {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Decode => "decode",
            Self::DecodeCoalescing => "decode_coalescing",
            Self::PrefillBurst => "prefill_burst",
            Self::DecodeYield => "decode_yield",
        }
    }
}

/// SGLang-style admission KV watermark (`--schedule-conservativeness`).
///
/// Reserves KV blocks proportional to active decoding sequences when the engine is non-idle so
/// admitting a fresh batch of long prompts cannot exhaust decode headroom and trigger cascading
/// KV OOM preemption storms.
#[derive(Debug, Clone, Copy)]
pub struct AdmissionWatermark {
    conservativeness: f32,
}

impl Default for AdmissionWatermark {
    fn default() -> Self {
        Self {
            conservativeness: 1.0,
        }
    }
}

impl AdmissionWatermark {
    /// Minimum total KV block count before watermark reservation activates (avoids perturbing
    /// tiny synthetic unit-test pools that intentionally force exact 1-block OOM preemption).
    pub const MIN_POOL_BLOCKS: usize = 32;

    pub fn new(conservativeness: f32) -> Self {
        let clamped = if conservativeness.is_finite() {
            conservativeness.clamp(0.0, 4.0)
        } else {
            1.0
        };
        Self {
            conservativeness: clamped,
        }
    }

    #[inline]
    pub fn conservativeness(&self) -> f32 {
        self.conservativeness
    }

    #[inline]
    pub fn set_conservativeness(&mut self, conservativeness: f32) {
        if conservativeness.is_finite() {
            self.conservativeness = conservativeness.clamp(0.0, 4.0);
        }
    }

    /// Returns extra KV blocks reserved for active decoders (`0` when idle, disabled, or tiny pool).
    #[inline]
    pub fn reserved_blocks(&self, active_decoders: usize, total_blocks: usize) -> usize {
        if active_decoders == 0
            || self.conservativeness <= 0.0
            || total_blocks < Self::MIN_POOL_BLOCKS
        {
            return 0;
        }
        let raw = ((active_decoders as f32) * self.conservativeness * 2.0).ceil() as usize;
        raw.min(total_blocks / 8)
    }
}

/// Bounded O(1)-push rolling latency sample window for ITL and queue-wait percentiles.
#[derive(Debug, Clone)]
struct RollingLatencyWindow {
    samples: VecDeque<f64>,
    capacity: usize,
    total_samples: u64,
    max_ms: f64,
}

impl RollingLatencyWindow {
    const DEFAULT_CAP: usize = 256;

    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            total_samples: 0,
            max_ms: 0.0,
        }
    }

    #[inline]
    fn record(&mut self, value_ms: f64) {
        if !value_ms.is_finite() || value_ms < 0.0 {
            return;
        }
        if self.samples.len() >= self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(value_ms);
        self.total_samples = self.total_samples.saturating_add(1);
        if value_ms > self.max_ms {
            self.max_ms = value_ms;
        }
    }

    /// Computes `(p50, p95, p99)` over the current bounded window (`(0, 0, 0)` when empty).
    fn percentiles(&self) -> (f64, f64, f64) {
        if self.samples.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| -> f64 {
            let n = sorted.len();
            let idx = ((q * (n.saturating_sub(1) as f64)).round() as usize).min(n - 1);
            sorted[idx]
        };
        (at(0.50), at(0.95), at(0.99))
    }

    #[inline]
    fn total_samples(&self) -> u64 {
        self.total_samples
    }

    #[inline]
    fn max_ms(&self) -> f64 {
        self.max_ms
    }
}

impl Default for RollingLatencyWindow {
    fn default() -> Self {
        Self::new(Self::DEFAULT_CAP)
    }
}

/// Live SGLang-style scheduler metrics snapshot published to `/v1/1cat/status` and `/metrics`.
#[derive(Debug, Clone)]
pub struct SchedulerMetricsSnapshot {
    pub policy: &'static str,
    pub phase: &'static str,
    pub conservativeness: f32,
    pub prefill_time_us: u64,
    pub decode_time_us: u64,
    pub prefill_time_share_pct: f64,
    pub decode_time_share_pct: f64,
    pub prefill_yields: u64,
    pub preemptions_total: u64,
    pub queue_wait_p50_ms: f64,
    pub queue_wait_p95_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub itl_max_ms: f64,
    pub itl_samples: u64,
}

impl Default for SchedulerMetricsSnapshot {
    fn default() -> Self {
        Self {
            policy: SchedulePolicy::Lpm.as_str(),
            phase: SchedulerPhase::Idle.as_str(),
            conservativeness: 1.0,
            prefill_time_us: 0,
            decode_time_us: 0,
            prefill_time_share_pct: 0.0,
            decode_time_share_pct: 0.0,
            prefill_yields: 0,
            preemptions_total: 0,
            queue_wait_p50_ms: 0.0,
            queue_wait_p95_ms: 0.0,
            itl_p50_ms: 0.0,
            itl_p95_ms: 0.0,
            itl_p99_ms: 0.0,
            itl_max_ms: 0.0,
            itl_samples: 0,
        }
    }
}

/// Unified phase-budget parameters covering both single-node (`PP=1`) and multi-node (`PP>1`)
/// Pure-Prefill / Pure-Decode phase scheduling under one state machine.
#[derive(Debug, Clone, Copy)]
pub(super) struct PhaseBudgetConfig {
    /// Minimum accumulated uncached prefill tokens to immediately interrupt active Decode (`PP>1`).
    coalesce_tokens: usize,
    /// Maximum time a small prefill waits while Decode runs before coalesced flush (`PP>1`).
    coalesce_max_wait: Duration,
    /// Maximum uninterrupted prefill chunks in a single mixed-load burst (`PP>1`: 8×4096 = 32K).
    max_burst_chunks: usize,
    /// Wall-clock ceiling on a mixed-load prefill burst (`PP>1`: 2500ms).
    max_burst_time: Duration,
    /// Minimum chunks before wall-clock yield triggers (`PP>1`: 2).
    min_chunks_before_time_yield: usize,
    /// Opportunistic zero-bubble yield threshold on `produces_output` (`PP>1`: 4 chunks / 1500ms).
    opportunistic_yield_chunks: usize,
    opportunistic_yield_time: Duration,
    /// Single-node (`PP=1`) mixed-load target stall ceiling (200ms) and tile alignment (256 tok).
    pp1_stall_seconds: f64,
    pp1_tile_granularity: usize,
}

impl PhaseBudgetConfig {
    pub(super) fn for_pp_stages(pp_stages: usize) -> Self {
        if pp_stages > 1 {
            Self {
                coalesce_tokens: 4096,
                coalesce_max_wait: Duration::from_millis(1500),
                max_burst_chunks: 8,
                max_burst_time: Duration::from_millis(2500),
                min_chunks_before_time_yield: 2,
                opportunistic_yield_chunks: 4,
                opportunistic_yield_time: Duration::from_millis(1500),
                pp1_stall_seconds: 0.0,
                pp1_tile_granularity: 4096,
            }
        } else {
            Self {
                coalesce_tokens: 0,
                coalesce_max_wait: Duration::ZERO,
                max_burst_chunks: 1,
                max_burst_time: Duration::ZERO,
                min_chunks_before_time_yield: 1,
                opportunistic_yield_chunks: 1,
                opportunistic_yield_time: Duration::ZERO,
                pp1_stall_seconds: 0.200,
                pp1_tile_granularity: 256,
            }
        }
    }
}

/// Aging half-life (seconds) for Uncached-Token Aging-SRPT inside multi-node PP prefill bursts.
const SRPT_AGING_HALF_LIFE_S: f64 = 8.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum BurstPhase {
    /// Running pure FULL-graph Decode while coalescing small incoming prefills (`PP>1`).
    #[default]
    DecodeCoalescing,
    /// Streaming full-chunk pipelined Prefill chunks until completion or bounded-quantum yield.
    PrefillBurst { started_at: Instant, chunks: usize },
    /// Dedicated Decode yield quantum between long Prefill bursts when mixed decoders are active.
    DecodeYield {
        rounds_done: usize,
        target_rounds: usize,
    },
}

/// Scales the PP>1 Decode yield quantum (`4..=8` DSpark-5 rounds ≈ 10-18 tokens/user in ~0.35-0.75s)
/// proportionally to active decoding streams (SGLang batch-fair scheduling).
#[inline]
pub(super) fn adaptive_decode_yield_rounds(active_decoders: usize) -> usize {
    match active_decoders {
        0 => 0,
        1..=2 => 4,
        3..=8 => 6,
        _ => 8,
    }
}

/// Unified SGLang-aligned step budget, phase transition, watermark, and latency controller.
pub(super) struct StepBudgetController {
    schedule_policy: SchedulePolicy,
    watermark: AdmissionWatermark,
    budget_cfg: PhaseBudgetConfig,
    seconds_per_token: Option<f64>,
    cost_from_full_step: bool,
    decode_due: bool,
    ordinary_due: bool,
    pp_stages: usize,
    burst_phase: BurstPhase,
    pp_tail_hold_steps: usize,
    pub(super) prefill_yields: u64,
    preemptions_total: u64,
    prefill_time_us: u64,
    decode_time_us: u64,
    queue_wait_window: RollingLatencyWindow,
    itl_window: RollingLatencyWindow,
}

impl Default for StepBudgetController {
    fn default() -> Self {
        Self {
            schedule_policy: SchedulePolicy::Lpm,
            watermark: AdmissionWatermark::default(),
            budget_cfg: PhaseBudgetConfig::for_pp_stages(1),
            seconds_per_token: None,
            cost_from_full_step: false,
            decode_due: false,
            ordinary_due: false,
            pp_stages: 0,
            burst_phase: BurstPhase::DecodeCoalescing,
            pp_tail_hold_steps: 0,
            prefill_yields: 0,
            preemptions_total: 0,
            prefill_time_us: 0,
            decode_time_us: 0,
            queue_wait_window: RollingLatencyWindow::default(),
            itl_window: RollingLatencyWindow::default(),
        }
    }
}

impl StepBudgetController {
    #[inline]
    pub(super) fn schedule_policy(&self) -> SchedulePolicy {
        self.schedule_policy
    }

    #[inline]
    pub(super) fn set_schedule_policy(&mut self, policy: SchedulePolicy) {
        self.schedule_policy = policy;
    }

    #[inline]
    pub(super) fn watermark(&self) -> AdmissionWatermark {
        self.watermark
    }

    #[inline]
    pub(super) fn set_conservativeness(&mut self, factor: f32) {
        self.watermark.set_conservativeness(factor);
    }

    pub(super) fn set_pp_stages(&mut self, stages: usize) {
        self.pp_stages = stages;
        self.budget_cfg = PhaseBudgetConfig::for_pp_stages(stages);
        self.burst_phase = BurstPhase::DecodeCoalescing;
    }

    #[inline]
    pub(super) fn pp_stages(&self) -> usize {
        self.pp_stages
    }

    pub(super) fn reset_turns(&mut self) {
        self.decode_due = false;
        self.ordinary_due = false;
        self.burst_phase = BurstPhase::DecodeCoalescing;
        self.pp_tail_hold_steps = 0;
    }

    pub(super) fn note_pp_tail_hold(&mut self) {
        self.pp_tail_hold_steps = self.pp_tail_hold_steps.saturating_add(1);
    }

    pub(super) fn clear_pp_tail_hold(&mut self) {
        self.pp_tail_hold_steps = 0;
    }

    pub(super) fn clear_prefill_turn(&mut self) {
        self.decode_due = false;
        self.burst_phase = BurstPhase::DecodeCoalescing;
    }

    #[inline]
    pub(super) fn record_preemption(&mut self) {
        self.preemptions_total = self.preemptions_total.saturating_add(1);
    }

    #[inline]
    pub(super) fn observe_queue_wait_ms(&mut self, wait_ms: f64) {
        self.queue_wait_window.record(wait_ms);
    }

    #[inline]
    pub(super) fn observe_itl_ms(&mut self, itl_ms: f64) {
        self.itl_window.record(itl_ms);
    }

    #[inline]
    pub(super) fn observe_step_timing(&mut self, is_decode: bool, step_us: u64) {
        if is_decode {
            self.decode_time_us = self.decode_time_us.saturating_add(step_us);
        } else {
            self.prefill_time_us = self.prefill_time_us.saturating_add(step_us);
        }
    }

    /// Returns the instantaneous scheduler execution phase for status observability.
    pub(super) fn current_phase(&self, running: &[ActiveSequence]) -> SchedulerPhase {
        if running.is_empty() {
            return SchedulerPhase::Idle;
        }
        let any_prefilling = running.iter().any(|s| s.is_prefilling());
        if !any_prefilling {
            return SchedulerPhase::Decode;
        }
        if self.pp_stages > 1 {
            match self.burst_phase {
                BurstPhase::DecodeCoalescing => SchedulerPhase::DecodeCoalescing,
                BurstPhase::PrefillBurst { .. } => SchedulerPhase::PrefillBurst,
                BurstPhase::DecodeYield { .. } => SchedulerPhase::DecodeYield,
            }
        } else if self.decode_due {
            SchedulerPhase::DecodeYield
        } else {
            SchedulerPhase::PrefillBurst
        }
    }

    /// Builds a zero-lock observability snapshot for `/v1/1cat/status` and `/metrics`.
    pub(super) fn telemetry_snapshot(
        &self,
        running: &[ActiveSequence],
    ) -> SchedulerMetricsSnapshot {
        let total_us = self.prefill_time_us.saturating_add(self.decode_time_us);
        let (pf_pct, dec_pct) = if total_us > 0 {
            let denom = total_us as f64;
            (
                (self.prefill_time_us as f64 / denom) * 100.0,
                (self.decode_time_us as f64 / denom) * 100.0,
            )
        } else {
            (0.0, 0.0)
        };
        let (qw_p50, qw_p95, _) = self.queue_wait_window.percentiles();
        let (itl_p50, itl_p95, itl_p99) = self.itl_window.percentiles();
        SchedulerMetricsSnapshot {
            policy: self.schedule_policy.as_str(),
            phase: self.current_phase(running).as_str(),
            conservativeness: self.watermark.conservativeness(),
            prefill_time_us: self.prefill_time_us,
            decode_time_us: self.decode_time_us,
            prefill_time_share_pct: pf_pct,
            decode_time_share_pct: dec_pct,
            prefill_yields: self.prefill_yields,
            preemptions_total: self.preemptions_total,
            queue_wait_p50_ms: qw_p50,
            queue_wait_p95_ms: qw_p95,
            itl_p50_ms: itl_p50,
            itl_p95_ms: itl_p95,
            itl_p99_ms: itl_p99,
            itl_max_ms: self.itl_window.max_ms(),
            itl_samples: self.itl_window.total_samples(),
        }
    }

    /// Decides whether active Decode should run this step vs dispatching a Prefill chunk.
    pub(super) fn decode_due(
        &mut self,
        running: &[ActiveSequence],
        configured_chunk: usize,
        now: Instant,
    ) -> bool {
        if self.pp_stages > 1 {
            let coalesce = self.should_coalesce_in_decode_pp(running, configured_chunk, now);
            self.decode_due = coalesce;
            return coalesce;
        }
        std::mem::take(&mut self.decode_due)
    }

    fn should_coalesce_in_decode_pp(
        &mut self,
        running: &[ActiveSequence],
        configured_chunk: usize,
        now: Instant,
    ) -> bool {
        let cfg = self.budget_cfg;
        match self.burst_phase {
            BurstPhase::DecodeYield {
                rounds_done,
                target_rounds,
            } => {
                let has_decoders = running.iter().any(|s| !s.is_prefilling());
                if has_decoders && rounds_done < target_rounds {
                    return true;
                }
                self.burst_phase = BurstPhase::PrefillBurst {
                    started_at: now,
                    chunks: 0,
                };
                false
            }
            BurstPhase::PrefillBurst { started_at, chunks } => {
                let active_decoders = running.iter().filter(|s| !s.is_prefilling()).count();
                let elapsed = now.saturating_duration_since(started_at);
                if active_decoders > 0
                    && (chunks >= cfg.max_burst_chunks
                        || (chunks >= cfg.min_chunks_before_time_yield
                            && elapsed >= cfg.max_burst_time))
                {
                    self.burst_phase = BurstPhase::DecodeYield {
                        rounds_done: 0,
                        target_rounds: adaptive_decode_yield_rounds(active_decoders),
                    };
                    return true;
                }
                false
            }
            BurstPhase::DecodeCoalescing => {
                let threshold = configured_chunk.clamp(1024, cfg.coalesce_tokens.max(1024));
                let mut total_uncached = 0usize;
                let mut oldest_wait = Duration::ZERO;
                for seq in running {
                    if !seq.is_prefilling() {
                        continue;
                    }
                    let rem = seq
                        .req
                        .prompt_tokens
                        .len()
                        .saturating_sub(seq.prompt_processed);
                    total_uncached = total_uncached.saturating_add(rem);
                    let waited = now.saturating_duration_since(seq.admitted_at);
                    if waited > oldest_wait {
                        oldest_wait = waited;
                    }
                }
                if total_uncached == 0 {
                    return true;
                }
                if total_uncached >= threshold || oldest_wait >= cfg.coalesce_max_wait {
                    self.burst_phase = BurstPhase::PrefillBurst {
                        started_at: now,
                        chunks: 0,
                    };
                    return false;
                }
                true
            }
        }
    }

    /// Records a dispatched Prefill chunk and transitions to `DecodeYield` if mixed decoders are
    /// active and the bounded Prefill quantum (or zero-bubble `produces_output` point) is hit.
    pub(super) fn after_prefill(
        &mut self,
        mixed: bool,
        produces_output: bool,
        active_decoders: usize,
        now: Instant,
    ) {
        if self.pp_stages <= 1 {
            self.decode_due = mixed;
            return;
        }
        let cfg = self.budget_cfg;
        let (started_at, chunks) = match self.burst_phase {
            BurstPhase::PrefillBurst { started_at, chunks } => {
                (started_at, chunks.saturating_add(1))
            }
            _ => (now, 1),
        };
        let elapsed = now.saturating_duration_since(started_at);
        let eff_decoders = if active_decoders > 0 {
            active_decoders
        } else if mixed && produces_output {
            1
        } else {
            0
        };
        let hit_hard_quantum = chunks >= cfg.max_burst_chunks
            || (chunks >= cfg.min_chunks_before_time_yield && elapsed >= cfg.max_burst_time);
        let hit_zero_bubble_yield = produces_output
            && (chunks >= cfg.opportunistic_yield_chunks
                || (chunks >= cfg.min_chunks_before_time_yield
                    && elapsed >= cfg.opportunistic_yield_time));
        if mixed && eff_decoders > 0 && (hit_hard_quantum || hit_zero_bubble_yield) {
            self.burst_phase = BurstPhase::DecodeYield {
                rounds_done: 0,
                target_rounds: adaptive_decode_yield_rounds(eff_decoders),
            };
        } else {
            self.burst_phase = BurstPhase::PrefillBurst { started_at, chunks };
        }
        self.decode_due = false;
    }

    /// Advances the `DecodeYield` round counter after one yielded Decode step completes.
    pub(super) fn after_decode_yield_at(&mut self, now: Instant) {
        if self.pp_stages <= 1 {
            return;
        }
        if let BurstPhase::DecodeYield {
            rounds_done,
            target_rounds,
        } = self.burst_phase
        {
            let next = rounds_done.saturating_add(1);
            if next >= target_rounds {
                self.burst_phase = BurstPhase::PrefillBurst {
                    started_at: now,
                    chunks: 0,
                };
            } else {
                self.burst_phase = BurstPhase::DecodeYield {
                    rounds_done: next,
                    target_rounds,
                };
            }
        }
    }

    pub(super) fn after_decode_yield(&mut self) {
        self.after_decode_yield_at(Instant::now());
    }

    pub(super) fn prefill_budget(&self, configured: usize, mixed: bool) -> usize {
        if self.pp_stages > 1 || !mixed {
            return configured;
        }
        // Single-node PP=1: bound mixed-load prefill stall to ~200ms without collapsing onto 512-tok cliffs.
        let predicted = self.seconds_per_token.map_or(512, |cost| {
            (self.budget_cfg.pp1_stall_seconds / cost) as usize
        });
        let tile = self.budget_cfg.pp1_tile_granularity.max(1);
        let tiled = (predicted / tile).max(2) * tile;
        configured.min(tiled)
    }
}

/// Computes Aging-SRPT priority score (lower = higher priority) on remaining uncached tokens.
#[inline]
pub(super) fn aging_srpt_score(remaining_uncached: usize, age_secs: f64) -> f64 {
    let clamped_age = if age_secs.is_finite() && age_secs > 0.0 {
        age_secs
    } else {
        0.0
    };
    let decay = 2.0_f64.powf((clamped_age / SRPT_AGING_HALF_LIFE_S).min(20.0));
    (remaining_uncached.max(1) as f64) / decay
}

/// Returns indices of prefilling sequences in scheduling priority order:
/// - Preserves FIFO order when `preserve_fifo` is true (`PP=1`, `FCFS`, or symmetric tail-pack).
/// - Otherwise orders by Uncached-Token Aging-SRPT so warm-cache / short deltas finish ahead of
///   cold long prompts with zero starvation.
pub(super) fn order_prefill_indices(
    running: &[ActiveSequence],
    now: Instant,
    preserve_fifo: bool,
) -> Vec<usize> {
    let mut indices: Vec<usize> = running
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| s.is_prefilling().then_some(idx))
        .collect();
    if preserve_fifo || indices.len() <= 1 {
        return indices;
    }
    indices.sort_by(|&a, &b| {
        let sa = &running[a];
        let sb = &running[b];
        let rem_a = sa
            .req
            .prompt_tokens
            .len()
            .saturating_sub(sa.prompt_processed);
        let rem_b = sb
            .req
            .prompt_tokens
            .len()
            .saturating_sub(sb.prompt_processed);
        let age_a = now.saturating_duration_since(sa.admitted_at).as_secs_f64();
        let age_b = now.saturating_duration_since(sb.admitted_at).as_secs_f64();
        aging_srpt_score(rem_a, age_a)
            .total_cmp(&aging_srpt_score(rem_b, age_b))
            .then_with(|| a.cmp(&b))
    });
    indices
}

/// Returns indices of prefilling sequences ordered by `(priority, arrival_cycle)` for
/// `--schedule-policy priority`: smaller `priority` values prefill first, ties keep first-enqueue
/// arrival order (`arrival_cycle`, then running-vec position), and Aging-SRPT reordering is
/// skipped.
pub(super) fn order_prefill_indices_by_priority(running: &[ActiveSequence]) -> Vec<usize> {
    let mut indices: Vec<usize> = running
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| s.is_prefilling().then_some(idx))
        .collect();
    indices.sort_by(|&a, &b| {
        let sa = &running[a];
        let sb = &running[b];
        sa.req
            .priority
            .cmp(&sb.req.priority)
            .then_with(|| sa.arrival_cycle.cmp(&sb.arrival_cycle))
            .then_with(|| a.cmp(&b))
    });
    indices
}

impl ContinuousScheduler {
    pub(super) fn pp_prefill_tail_reserve(&self, budget: usize) -> (usize, bool) {
        const MAX_PP_TAIL_PACK_SEQS: usize = 8;
        const MAX_PP_TAIL_HOLD_BODY_TOKENS: usize = 160_000;
        const MAX_PP_TAIL_HOLD_STEPS: usize = 36;
        if self.policy.pp_stages() <= 1 || self.policy.pp_tail_hold_steps >= MAX_PP_TAIL_HOLD_STEPS
        {
            return (0, false);
        }
        let mut long_cnt = 0usize;
        let mut has_short = false;
        for s in &self.running {
            if !s.is_prefilling() {
                continue;
            }
            if s.initial_uncached_tokens > budget {
                long_cnt += 1;
            } else {
                has_short = true;
            }
        }
        if has_short || !(2..=MAX_PP_TAIL_PACK_SEQS).contains(&long_cnt) {
            return (0, false);
        }
        let raw = (budget / long_cnt).min(budget / 2).max(1);
        let res = if raw >= 64 { (raw / 64) * 64 } else { raw };
        let mut total_body_rem = 0usize;
        for s in &self.running {
            if !s.is_prefilling() {
                continue;
            }
            let left = s.req.prompt_tokens.len().saturating_sub(s.prompt_processed);
            if left > res && self.can_ensure_kv(s.req.id, s.prompt_processed, 1) {
                total_body_rem = total_body_rem.saturating_add(left - res);
            }
        }
        if total_body_rem == 0 || total_body_rem > MAX_PP_TAIL_HOLD_BODY_TOKENS {
            return (0, false);
        }
        (res, true)
    }

    pub(crate) fn observe_prefill(&mut self, tokens: usize, seconds: f64) {
        if tokens < 128 || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let cost = seconds / tokens as f64;
        let is_full_step = tokens >= 1024;
        match (
            self.policy.seconds_per_token,
            self.policy.cost_from_full_step,
        ) {
            (None, _) => {
                self.policy.seconds_per_token = Some(cost);
                self.policy.cost_from_full_step = is_full_step;
            }
            (Some(_), false) if is_full_step => {
                // Replace warmup / short-prompt seed immediately once a full-width prefill step
                // is measured so tiny-step overhead cannot trap mixed prefill at 512 tokens.
                self.policy.seconds_per_token = Some(cost);
                self.policy.cost_from_full_step = true;
            }
            (Some(previous), true) if !is_full_step => {
                // Keep small-chunk overhead from dragging down an established full-width estimate.
                self.policy.seconds_per_token = Some(previous * 0.90 + cost * 0.10);
            }
            (Some(previous), _) => {
                self.policy.seconds_per_token = Some(previous * 0.75 + cost * 0.25);
            }
        }
    }

    pub(super) fn supports_spec_request(req: &GenerateRequest) -> bool {
        req.lora_adapter.is_none() && req.sampling.top_logprobs <= crate::request::MAX_TOP_LOGPROBS
    }

    fn can_draft(&self, seq: &ActiveSequence) -> bool {
        if self.mtp_steps == 0
            || !seq.mtp_ready
            || seq.mtp_slot < 0
            || seq.mtp_slot as usize >= self.mtp_max_batch
            || !Self::supports_spec_request(&seq.req)
        {
            return false;
        }
        if let Some(mask) = &seq.req.token_mask {
            let prefix = self
                .detok_states
                .get(&seq.req.id)
                .map_or("", |d| d.decoded_text.as_str());
            if !mask.supports_spec_verify(prefix) {
                return false;
            }
        }
        let min_width = if self.dynamic_spec_enabled() {
            self.adaptive_spec.min_possible_k()
        } else {
            self.mtp_steps
        };
        seq.kv_len.saturating_add(min_width + 1) <= self.max_context
            && seq
                .req
                .sampling
                .max_tokens
                .saturating_sub(seq.generated_tokens.len())
                >= 2
    }

    /// Never preempt a partly ingested prompt just to make an optional interleaved step.
    pub(super) fn decoders_fit(&self) -> bool {
        self.running
            .iter()
            .filter(|s| !s.is_prefilling())
            .map(|s| self.extra_kv_blocks_needed(s.req.id, s.kv_len, 1))
            .sum::<usize>()
            <= self.kv_pool.free_blocks()
    }

    fn draft_width(&mut self, rows: &[usize]) -> Option<usize> {
        if rows.is_empty() || rows.len() > self.mtp_max_batch {
            return None;
        }
        let allowed = self.adaptive_spec.allowed_ks_for_rows(rows.len())?;
        let dynamic = self.dynamic_spec_enabled();
        let width = if dynamic {
            let ids: Vec<_> = rows.iter().map(|&i| self.running[i].req.id).collect();
            let context = rows
                .iter()
                .map(|&i| self.running[i].kv_len)
                .max()
                .unwrap_or(0);
            let logits = rows
                .iter()
                .any(|&i| !self.running[i].req.sampling.is_pure_greedy());
            let all_greedy = rows
                .iter()
                .all(|&i| self.running[i].req.sampling.is_greedy());
            if rows
                .iter()
                .any(|&i| self.running[i].req.token_mask.is_some())
            {
                self.adaptive_spec.active_k_for_batch_in(&ids, &allowed)
            } else if all_greedy {
                self.adaptive_spec.deterministic_width_in(&ids, &allowed)
            } else {
                self.adaptive_spec
                    .priced_width_in(&ids, context, logits, &allowed)
            }
        } else if allowed.contains(&self.mtp_steps) {
            self.mtp_steps
        } else {
            return None;
        };
        // Resource checks use the chosen geometry, not the configured maximum.
        // Try a legal narrower captured width before giving up a synchronized draft frontier;
        // NEVER emit a width outside `allowed` (Hard Zero-Eager Invariant).
        let candidates: Vec<usize> = if dynamic {
            let mut c = Vec::with_capacity(allowed.len());
            if allowed.contains(&width) {
                c.push(width);
            }
            for &k in &allowed {
                if k < width {
                    c.push(k);
                }
            }
            c
        } else {
            vec![width]
        };
        candidates.into_iter().find(|&k| {
            if k == 0 || self.free_gdn_slots.len() < rows.len() * (k + 1) {
                return false;
            }
            let mut available = self.kv_pool.free_blocks();
            for &idx in rows {
                let seq = &self.running[idx];
                if seq.kv_len.saturating_add(k + 1) > self.max_context {
                    return false;
                }
                let need = self.extra_kv_blocks_needed(seq.req.id, seq.kv_len, k + 1);
                if need > available {
                    return false;
                }
                available -= need;
            }
            true
        })
    }

    pub(super) fn next_decode(&mut self) -> Option<ScheduledWork> {
        let mut draft = Vec::new();
        let mut ordinary = Vec::new();
        for (idx, seq) in self.running.iter().enumerate() {
            if seq.is_prefilling() {
                continue;
            }
            if self.can_draft(seq) {
                draft.push(idx);
            } else {
                ordinary.push(idx);
            }
        }
        // Do not advance ordinary tokens on synchronized rows alongside an incompatible
        // request: that would irreversibly invalidate their draft state.
        if !ordinary.is_empty() && self.policy.ordinary_due {
            self.policy.ordinary_due = false;
            return self
                .build_decode_step(&ordinary)
                .map(ScheduledWork::Standard);
        }
        if let Some(k) = self.draft_width(&draft)
            && let Some(round) = self.build_mtp_round(&draft, k)
        {
            tracing::debug!(
                target: "onecat_engine::spec_round",
                seq_ids = ?round.seq_ids,
                active_k = k,
                "scheduled speculative decode round"
            );
            self.policy.ordinary_due = !ordinary.is_empty();
            return Some(ScheduledWork::MtpRound(round));
        }
        self.policy.ordinary_due = false;
        if !draft.is_empty() {
            ordinary.extend(draft);
            ordinary.sort_unstable();
        }
        self.build_decode_step(&ordinary)
            .map(ScheduledWork::Standard)
    }

    /// Zero-overhead debug trace of every scheduled batch boundary (`RUST_LOG=onecat_engine::step_batch=debug`),
    /// recording active sequence IDs, GDN slots, batch width, K, and `materialize_logits` without
    /// altering execution paths or allocating when disabled.
    pub(super) fn trace_scheduled_work(work: &ScheduledWork) {
        if !tracing::enabled!(target: "onecat_engine::step_batch", tracing::Level::DEBUG) {
            return;
        }
        match work {
            ScheduledWork::Standard(step) => {
                let seq_ids: Vec<u64> = step.seqs.iter().map(|s| s.seq_id).collect();
                let phase = if step.input.is_pure_decode {
                    "decode"
                } else {
                    "prefill"
                };
                let pure_greedy = step.seqs.iter().all(|s| s.sampling.is_pure_greedy());
                tracing::debug!(
                    target: "onecat_engine::step_batch",
                    phase,
                    batch_width = step.seqs.len(),
                    num_tokens = step.input.num_tokens,
                    seq_ids = ?seq_ids,
                    gdn_slots = ?step.input.state_slots,
                    materialize_logits = !pure_greedy,
                    "scheduled standard step"
                );
            }
            ScheduledWork::MtpRound(round) => {
                tracing::debug!(
                    target: "onecat_engine::step_batch",
                    phase = "mtp_schedule",
                    batch_width = round.seq_ids.len(),
                    k = round.round.mtp_steps,
                    seq_ids = ?round.seq_ids,
                    gdn_slots = ?round.round.state_slots,
                    materialize_logits = round.round.materialize_logits,
                    "scheduled mtp round"
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod tests;
