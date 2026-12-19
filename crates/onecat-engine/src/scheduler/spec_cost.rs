// SPDX-License-Identifier: Apache-2.0
//! Online pricing of legal speculative widths. No synthetic requests or extra device fences.

use std::collections::HashMap;
use std::time::Instant;

use super::{ContinuousScheduler, ScheduledMtpRound};

/// Widest priced round: the verification ceiling, which suffix rounds may reach.
pub(super) const MAX_K: usize = onecat_plan::SPEC_VERIFY_K_CEIL;
/// Concurrency threshold where narrower tiers are probed after `HIGH_CONCURRENCY_FULL_SAMPLES`
/// whenever observed acceptance leaves room for a narrower tier to win (`< 68%` full yield).
const HIGH_CONCURRENCY_PROBE_ROWS: usize = 8;
const HIGH_CONCURRENCY_FULL_SAMPLES: usize = 4;
const HIGH_CONCURRENCY_MAX_YIELD_FRAC: f64 = 0.68;
/// Freeze online wall-clock price updates once steady latency is calibrated so long-running
/// non-greedy sessions cannot oscillate on host OS/PCIe jitter (RSI-0078).
const MAX_PRICE_UPDATE_SAMPLES: usize = 24;
/// Reject upward host-stall spikes (e.g. PLE page faults or OS preemption) once steady timing
/// has been established for a `(shape, k)` cell.
const SPIKE_REJECT_RATIO: f64 = 1.75;

/// Monotonic roofline relative round cost `cost(rows, k) / cost(rows, 1)` for deterministic
/// greedy dynamic-K selection (RSI-0078).
///
/// Captures the SM70 memory-bandwidth-to-compute transition: at `rows == 1` weight reads dominate
/// (~5.5% per extra verify token), rising smoothly to compute-bound GEMMs at `rows >= 8`
/// (~15.5–20% per extra token, matching measured V100 Qwen4 ratios `1.00 : 1.37 : 1.92` for
/// `k = 1, 3, 7`). Widths beyond the measured `k = 7` frontier (Stage 2: wide verification,
/// `k <= 15`) extend the same linear roofline per-row slope until online pricing calibrates a
/// `(shape, k)` cell. Pure function of `(rows, k)` — completely immune to wall-clock jitter,
/// host PLE page faults, and cross-request mutable probe state.
pub(super) fn deterministic_relative_cost(rows: usize, k: usize) -> f64 {
    let slope = match rows {
        0..=1 => 0.055,
        2 => 0.075,
        3..=4 => 0.105,
        5..=8 => 0.155,
        _ => 0.200,
    };
    1.0 + slope * k.saturating_sub(1) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Shape {
    rows: usize,
    context: usize,
    logits: bool,
}

impl Shape {
    pub(super) fn new(rows: usize, context: usize, logits: bool) -> Self {
        Self {
            rows,
            context: context.max(4096).ilog2() as usize,
            logits,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Price {
    seconds: f64,
    samples: usize,
}

#[derive(Debug, Default, Clone)]
pub(super) struct RoundCosts {
    pub(super) overrides: u64,
    samples: [u64; MAX_K],
    cells: HashMap<Shape, [Price; MAX_K + 1]>,
}

impl RoundCosts {
    pub(super) fn observe(&mut self, shape: Shape, k: usize, seconds: f64) {
        if !(1..=MAX_K).contains(&k) || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        self.samples[k - 1] += 1;
        let price = &mut self.cells.entry(shape).or_default()[k];
        if price.samples == 0
            || (price.samples == 1 && seconds < price.seconds * 0.85)
            || (price.samples <= 3 && seconds < price.seconds * 0.65)
        {
            // Replace a cold-start / lazy-graph-capture / initial PLE-fault spike once steady-state
            // CUDA Graph replay latency is observed.
            price.seconds = seconds;
            price.samples = price.samples.saturating_add(1);
            return;
        }
        if price.samples >= MAX_PRICE_UPDATE_SAMPLES
            || (price.samples >= 2 && seconds > price.seconds * SPIKE_REJECT_RATIO)
        {
            // Freeze steady-state prices once calibrated and ignore upward host-stall spikes
            // (e.g. PLE page faults or OS preemption) without poisoning EMA.
            return;
        }
        // Limit the influence of minor variance during calibration.
        price.seconds +=
            0.25 * (seconds.clamp(price.seconds * 0.5, price.seconds * 1.5) - price.seconds);
        price.samples = price.samples.saturating_add(1);
    }

    /// Pure deterministic width choice for greedy batches (`temperature <= 0 || top_k == 1`).
    /// Depends solely on `(rows, fallback, candidates, expected)` — never mutates or reads
    /// wall-clock timing state, ensuring identical serial greedy replays select identical `K`
    /// on every round under both cold PLE page faults and zero-fault steady execution (RSI-0078).
    pub(super) fn choose_deterministic(
        rows: usize,
        fallback: usize,
        candidates: &[usize],
        expected: &[f64; MAX_K + 1],
    ) -> usize {
        let Some(&full) = candidates.first() else {
            return fallback;
        };
        if !(1..=MAX_K).contains(&full) {
            return fallback;
        }
        let fallback = if candidates.contains(&fallback) {
            fallback
        } else {
            full
        };
        let fallback_score = expected[fallback] / deterministic_relative_cost(rows, fallback);
        let mut winner = fallback;
        let mut best = fallback_score;
        for &k in candidates {
            if !(1..=MAX_K).contains(&k) || k == fallback {
                continue;
            }
            let score = expected[k] / deterministic_relative_cost(rows, k);
            if score > fallback_score * 1.05 && score > best {
                winner = k;
                best = score;
            }
        }
        winner
    }

    pub(super) fn choose(
        &self,
        shape: Shape,
        fallback: usize,
        candidates: &[usize],
        expected: &[f64; MAX_K + 1],
    ) -> usize {
        let Some(&full) = candidates.first() else {
            return fallback;
        };
        if !(1..=MAX_K).contains(&full) {
            return fallback;
        }
        let fallback = if candidates.contains(&fallback) {
            fallback
        } else {
            full
        };
        let Some(row) = self.cells.get(&shape) else {
            return fallback;
        };
        // Concurrency-aware pricing prior: for C >= 8, wait for `HIGH_CONCURRENCY_FULL_SAMPLES`
        // steady samples of `full` (so cold survival priors & warmup jitter settle) and only probe
        // narrower captured tiers (`mid_k`, `min_k`) when observed yield is below the crossover
        // threshold (`1 + 0.68 * full` per row). High-acceptance workloads stay strictly on `full`
        // with zero wasteful mid-decode lazy graph captures, while realistic chat workloads
        // (`~40-65%` acceptance) converge to the fastest `(bucket, k)` within 4 rounds.
        if fallback == full
            && shape.rows >= HIGH_CONCURRENCY_PROBE_ROWS
            && row[full].samples >= HIGH_CONCURRENCY_FULL_SAMPLES
            && expected[full]
                < (1.0 + HIGH_CONCURRENCY_MAX_YIELD_FRAC * full as f64) * shape.rows as f64
            && let Some(&probe) = candidates[1..]
                .iter()
                .find(|&&k| (1..full).contains(&k) && row[k].samples < 2)
        {
            return probe;
        }
        // Low-concurrency (C < 8): probe a smaller captured tier only on sustained low yield.
        if fallback == full
            && row[full].samples >= 8
            && expected[full] < (1.0 + 0.48 * full as f64) * shape.rows as f64
            && let Some(&probe) = candidates[1..]
                .iter()
                .find(|&&k| (1..full).contains(&k) && row[k].samples < 2)
        {
            return probe;
        }
        if row[fallback].samples < 2 {
            return fallback;
        }
        let fallback_score = expected[fallback] / row[fallback].seconds;
        let mut winner = fallback;
        let mut best = fallback_score;
        for &k in candidates {
            if !(1..=MAX_K).contains(&k) || k == fallback || row[k].samples < 2 {
                continue;
            }
            let score = expected[k] / row[k].seconds;
            if score > fallback_score * 1.05 && score > best {
                winner = k;
                best = score;
            }
        }
        winner
    }
}

#[derive(Debug)]
pub(super) struct PendingCost {
    shape: Shape,
    k: usize,
    started: Instant,
}

impl ContinuousScheduler {
    /// Counters for this scheduler lifetime. Overrides include exploration before resource checks.
    pub(crate) fn policy_counts(&self) -> ([u64; MAX_K], u64, u64) {
        let costs = &self.adaptive_spec.costs;
        (costs.samples, costs.overrides, self.policy.prefill_yields)
    }

    /// The next worker barrier already drains all Sync acknowledgements. Retire the
    /// sample there instead of measuring just the verifier or synchronizing the stream.
    pub(crate) fn start_sync_sample(&mut self, scheduled: &ScheduledMtpRound, started: Instant) {
        // Suffix rounds skip the model draft forward, so their timing would underprice K.
        if !self.dynamic_spec_enabled()
            || scheduled.suffix_round
            || !scheduled.token_masks.is_empty()
            || !scheduled.hicache_prefetch_ops.is_empty()
            || !scheduled.hicache_evict_ops.is_empty()
        {
            return;
        }
        self.pending_cost = Some(PendingCost {
            shape: Shape::new(
                scheduled.seq_ids.len(),
                scheduled
                    .round
                    .base_kv_lens
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize,
                scheduled.round.materialize_logits,
            ),
            k: scheduled.round.mtp_steps as usize,
            started,
        });
    }

    pub(crate) fn retire_sync_sample(&mut self) {
        if let Some(sample) = self.pending_cost.take() {
            self.adaptive_spec.costs.observe(
                sample.shape,
                sample.k,
                sample.started.elapsed().as_secs_f64(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_width_only_when_benefit_is_measured_for_this_shape() {
        let shape = Shape::new(1, 1024, false);
        let mut costs = RoundCosts::default();
        let yields = [
            0., 1.5, 1.9, 2.2, 2.6, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        ];
        let pick = |c: &RoundCosts, s| c.choose(s, 4, &[4, 2], &yields);
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            costs.observe(shape, 2, bad);
        }
        for _ in 0..8 {
            costs.observe(shape, 4, 0.012);
        }
        assert_eq!(pick(&costs, shape), 2);
        for _ in 0..3 {
            costs.observe(shape, 2, 0.010);
        }
        assert_eq!(pick(&costs, shape), 4);
        for _ in 0..12 {
            costs.observe(shape, 2, 0.0076);
        }
        assert_eq!(pick(&costs, shape), 2);
        for other in [
            Shape::new(2, 1024, false),
            Shape::new(1, 32768, false),
            Shape::new(1, 1024, true),
        ] {
            assert_eq!(pick(&costs, other), 4);
        }
        assert_eq!(
            costs.samples,
            [0, 15, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        let high = [
            0., 2., 3., 4., 5., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        ];
        assert_eq!(costs.choose(shape, 4, &[4, 2], &high), 4);
    }

    #[test]
    fn high_concurrency_probes_narrower_captured_tiers_quickly_and_locks_fastest() {
        let shape = Shape::new(8, 1024, false);
        let mut costs = RoundCosts::default();
        // High acceptance where low-concurrency would NOT probe, yet C=8 probes after 2 samples!
        let yields = [
            0., 14.4, 20.0, 23.6, 26.0, 28.0, 30.0, 38.0, 0., 0., 0., 0., 0., 0., 0., 0.,
        ];
        let captured = [7, 3, 1];

        // First 4 rounds sample full k=7 (replacing a cold lazy-capture spike on sample 1).
        for (idx, dt) in [0.200, 0.060, 0.060, 0.060].into_iter().enumerate() {
            assert_eq!(costs.choose(shape, 7, &captured, &yields), 7, "round {idx}");
            costs.observe(shape, 7, dt);
        }

        // Round 5 probes captured mid_k=3 (no 8-round wait, realistic chat yield 38.0 < 46.08!).
        assert_eq!(costs.choose(shape, 7, &captured, &yields), 3);
        costs.observe(shape, 3, 0.030); // 23.6 / 0.030 = 786.7 tok/s
        assert_eq!(costs.choose(shape, 7, &captured, &yields), 3);
        costs.observe(shape, 3, 0.030);

        // Next 2 rounds probe captured min_k=1.
        assert_eq!(costs.choose(shape, 7, &captured, &yields), 1);
        costs.observe(shape, 1, 0.015); // 14.4 / 0.015 = 960.0 tok/s (fastest!)
        assert_eq!(costs.choose(shape, 7, &captured, &yields), 1);
        costs.observe(shape, 1, 0.015);

        // Converged: locks strictly onto the highest tokens/sec tier (k=1).
        assert_eq!(costs.choose(shape, 7, &captured, &yields), 1);

        // Uncaptured k=1 is NEVER selected when captured candidates are only [7, 3]!
        assert_eq!(costs.choose(shape, 7, &[7, 3], &yields), 3);
        // Only [7] captured -> NEVER leaves 7!
        assert_eq!(costs.choose(shape, 7, &[7], &yields), 7);
    }

    #[test]
    fn high_concurrency_skips_narrowing_probes_on_very_high_acceptance() {
        let shape = Shape::new(32, 1024, false);
        let mut costs = RoundCosts::default();
        // ~7.0 tokens/round/seq across C=32 -> 224.0 > (1 + 0.68 * 7) * 32 = 184.32.
        let yields = [
            0., 62.0, 92.0, 120.0, 146.0, 172.0, 198.0, 224.0, 0., 0., 0., 0., 0., 0., 0., 0.,
        ];
        let captured = [7, 3, 1];
        for _ in 0..10 {
            assert_eq!(costs.choose(shape, 7, &captured, &yields), 7);
            costs.observe(shape, 7, 0.038);
        }
        assert_eq!(costs.samples[0], 0);
        assert_eq!(costs.samples[2], 0);
    }

    #[test]
    fn deterministic_cost_narrows_low_accept_and_preserves_high_accept() {
        let captured = [7, 3, 1];
        // C=1 creative prose (~25% survival): expected[1]=1.25, [3]=1.33, [7]=1.33 -> narrows to 1.
        let low_c1 = [
            0.0, 1.25, 1.31, 1.33, 1.33, 1.33, 1.33, 1.33, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(
            RoundCosts::choose_deterministic(1, 7, &captured, &low_c1),
            1
        );
        // C=1 medium prose (~50% survival): expected[1]=1.50, [3]=1.875, [7]=1.992 -> narrows to 3.
        let med_c1 = [
            0.0, 1.50, 1.75, 1.875, 1.9375, 1.96875, 1.984, 1.992, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ];
        assert_eq!(
            RoundCosts::choose_deterministic(1, 7, &captured, &med_c1),
            3
        );
        // C=1 high-accept code (~80% survival): stays at full k=7.
        let high_c1 = [
            0.0, 1.80, 2.44, 2.952, 3.36, 3.69, 3.95, 4.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(
            RoundCosts::choose_deterministic(1, 7, &captured, &high_c1),
            7
        );
        // C=8 realistic chat (~55% survival, 8 rows): narrows below 7.
        let chat_c8 = [
            0.0, 12.4, 14.8, 16.2, 16.9, 17.3, 17.6, 17.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert!(RoundCosts::choose_deterministic(8, 7, &captured, &chat_c8) < 7);
        // C=16 high-accept bench (~90% survival, 16 rows): stays on full k=7.
        let high_c16 = [
            0.0, 30.4, 43.36, 55.02, 65.52, 74.97, 83.47, 91.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ];
        assert_eq!(
            RoundCosts::choose_deterministic(16, 7, &captured, &high_c16),
            7
        );
    }

    #[test]
    fn online_observe_rejects_ple_fault_spikes_and_freezes_after_calibration() {
        let shape = Shape::new(1, 1024, false);
        let mut costs = RoundCosts::default();
        // Two initial PLE page-fault stalls followed by steady GPU replay (10ms) snap cleanly.
        costs.observe(shape, 7, 0.220);
        costs.observe(shape, 7, 0.210);
        costs.observe(shape, 7, 0.010);
        let steady = costs.cells[&shape][7].seconds;
        assert!(
            (steady - 0.010).abs() < 1e-6,
            "expected snap to steady floor, got {steady}"
        );

        // Subsequent 20x host PLE page-fault spikes MUST NOT poison the steady price.
        for _ in 0..10 {
            costs.observe(shape, 7, 0.250);
        }
        assert!(
            (costs.cells[&shape][7].seconds - 0.010).abs() < 1e-6,
            "PLE spike poisoned steady price: {}",
            costs.cells[&shape][7].seconds
        );

        // Converge to MAX_PRICE_UPDATE_SAMPLES and verify subsequent wall-clock jitter is frozen.
        for _ in 0..MAX_PRICE_UPDATE_SAMPLES {
            costs.observe(shape, 7, 0.010);
        }
        let frozen = costs.cells[&shape][7].seconds;
        for dt in [0.013, 0.008, 0.014, 0.007, 0.012] {
            costs.observe(shape, 7, dt);
        }
        assert_eq!(
            costs.cells[&shape][7].seconds, frozen,
            "converged price must stay frozen against wall-clock jitter"
        );
    }
}
