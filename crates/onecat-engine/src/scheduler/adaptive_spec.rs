// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.2 — Hysteresis-Protected Graph-Friendly Adaptive Speculative Controller (`spec_dynamic`).

use std::collections::{BTreeMap, HashMap};

use onecat_plan::SPEC_VERIFY_K_CEIL;

use super::spec_cost::{MAX_K, RoundCosts, Shape};

const INIT_ACCEPT_EMA: f32 = 0.80;
const EMA_ALPHA: f32 = 0.25;
/// Consecutive rounds required below/above threshold before changing tier (prevents thrashing).
const HYSTERESIS_STREAK: u8 = 2;

/// Thresholds for 2-tier drafters (`max_k <= 2`): stay at `max_k` until acceptance is
/// genuinely collapsed (`< 0.25` sustained) and then jump directly to `min_k`.
const SHRINK_SMALL_K_THRESHOLD: f32 = 0.25;
const RECOVER_SMALL_K_THRESHOLD: f32 = 0.50;

/// Thresholds for 3-tier drafters (`max_k >= 3`, e.g. MTP-3 `[3, 2, 1]`, MTP-4 `[4, 2, 1]`,
/// DFlash2-7 `[7, 3, 1]`): step down only along graph-friendly widths (`max_k -> mid_k -> min_k`)
/// with hysteresis deadbands.
const SHRINK_WIDE_TO_MID_THRESHOLD: f32 = 0.35;
const RECOVER_WIDE_TO_MAX_THRESHOLD: f32 = 0.55;
const SHRINK_WIDE_TO_MIN_THRESHOLD: f32 = 0.20;
const RECOVER_WIDE_TO_MID_THRESHOLD: f32 = 0.40;

#[derive(Debug, Clone, Copy)]
struct SeqSpecState {
    ema: f32,
    survival: [f32; MAX_K],
    active_k: usize,
    low_streak: u8,
    high_streak: u8,
}

/// Dynamically adjusts active speculative draft width `k` in `min_k..=max_k` per batch based on
/// hysteresis-stabilized EMA draft acceptance rates when `enabled == true` (`plan.spec_dynamic`),
/// or holds exact fixed `max_k` when `enabled == false` (Track A regression benchmarks).
///
/// Shrinking `active_k` below `max_k` exits the captured Fixed-K CUDA Graph into eager execution,
/// so the controller protects graph hit-rate on normal prompts (`~0.40..0.70` acceptance) and only
/// steps down along coarse graph-friendly buckets (`max_k -> mid_k -> min_k`) when low acceptance
/// persists across multiple consecutive rounds.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecController {
    enabled: bool,
    max_k: usize,
    mid_k: usize,
    min_k: usize,
    ema_alpha: f32,
    seq_states: HashMap<u64, SeqSpecState>,
    captured_spec_ks: BTreeMap<usize, Vec<usize>>,
    pub(super) costs: RoundCosts,
}

#[inline]
fn snap_to_allowed(target: usize, allowed: &[usize]) -> usize {
    // `allowed` is sorted descending; choose the smallest allowed width >= target, or the widest
    // allowed width when target exceeds all entries.
    allowed
        .iter()
        .rev()
        .copied()
        .find(|&k| k >= target)
        .unwrap_or_else(|| allowed.first().copied().unwrap_or(0))
}

impl AdaptiveSpecController {
    /// Creates a controller with fixed upper bound `max_k` and dynamic adaptation toggle `enabled`.
    pub fn new(max_k: usize, enabled: bool) -> Self {
        let min_k = usize::from(max_k >= 1);
        let mid_k = if max_k >= 3 {
            (max_k / 2).max(2)
        } else {
            min_k
        };
        Self {
            enabled,
            max_k,
            mid_k,
            min_k,
            ema_alpha: EMA_ALPHA,
            seq_states: HashMap::new(),
            captured_spec_ks: BTreeMap::new(),
            costs: RoundCosts::default(),
        }
    }

    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn max_k(&self) -> usize {
        self.max_k
    }

    #[inline]
    pub fn min_k(&self) -> usize {
        self.min_k
    }

    /// Registers per-bucket captured speculative CUDA Graph widths (sorted descending per bucket).
    /// When non-empty, enforces the Hard Zero-Eager Invariant so no uncaptured `k` is ever picked.
    pub fn set_captured_spec_ks(&mut self, tiers: Vec<(usize, Vec<usize>)>) {
        self.captured_spec_ks.clear();
        for (bucket, ks) in tiers {
            if bucket == 0 {
                continue;
            }
            let mut clean: Vec<usize> = ks
                .into_iter()
                // Stage 2 (wide verification): captured tiers may include widths beyond the
                // model drafter's `max_k` (suffix-drafted rounds verify up to the ceiling).
                .filter(|&k| (1..=self.max_k.max(SPEC_VERIFY_K_CEIL)).contains(&k))
                .collect();
            clean.sort_unstable_by(|a, b| b.cmp(a));
            clean.dedup();
            if !clean.is_empty() {
                self.captured_spec_ks.insert(bucket, clean);
            }
        }
    }

    /// Builder helper for [`Self::set_captured_spec_ks`].
    pub fn with_captured_spec_ks(mut self, tiers: Vec<(usize, Vec<usize>)>) -> Self {
        self.set_captured_spec_ks(tiers);
        self
    }

    /// Returns the default descending tier list `[max_k, mid_k, min_k]` (deduped, non-zero).
    pub(super) fn default_tiers(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(3);
        for k in [self.max_k, self.mid_k, self.min_k] {
            if k > 0 && !out.contains(&k) {
                out.push(k);
            }
        }
        out
    }

    /// Returns the legal captured `k` list for active batch size `rows`.
    /// When `captured_spec_ks` is non-empty, strictly returns the smallest captured bucket `>= rows`
    /// (or `None` if no captured bucket fits `rows`). When empty (e.g. eager/unit tests), returns
    /// `[max_k, mid_k, min_k]`.
    pub(super) fn allowed_ks_for_rows(&self, rows: usize) -> Option<Vec<usize>> {
        if rows == 0 || self.max_k == 0 {
            return None;
        }
        if self.captured_spec_ks.is_empty() {
            let tiers = self.default_tiers();
            return (!tiers.is_empty()).then_some(tiers);
        }
        self.captured_spec_ks
            .range(rows..)
            .next()
            .map(|(_, ks)| ks.clone())
    }

    /// Smallest legal speculative draft width across all captured buckets (or `min_k` when empty).
    pub(super) fn min_possible_k(&self) -> usize {
        if self.captured_spec_ks.is_empty() {
            return self.min_k.max(1);
        }
        self.captured_spec_ks
            .values()
            .filter_map(|ks| ks.last().copied())
            .min()
            .unwrap_or_else(|| self.max_k.max(1))
    }

    #[inline]
    fn default_state(&self) -> SeqSpecState {
        SeqSpecState {
            ema: INIT_ACCEPT_EMA,
            survival: [INIT_ACCEPT_EMA; MAX_K],
            active_k: self.max_k,
            low_streak: 0,
            high_streak: 0,
        }
    }

    fn update_tier(&self, st: &mut SeqSpecState) {
        if self.max_k <= 1 {
            st.active_k = self.max_k;
            return;
        }
        if self.mid_k == self.min_k {
            if st.active_k == self.max_k {
                if st.ema < SHRINK_SMALL_K_THRESHOLD {
                    st.low_streak = st.low_streak.saturating_add(1);
                    st.high_streak = 0;
                    if st.low_streak >= HYSTERESIS_STREAK {
                        st.active_k = self.min_k;
                        st.low_streak = 0;
                    }
                } else {
                    st.low_streak = 0;
                }
            } else if st.ema >= RECOVER_SMALL_K_THRESHOLD {
                st.high_streak = st.high_streak.saturating_add(1);
                st.low_streak = 0;
                if st.high_streak >= HYSTERESIS_STREAK {
                    st.active_k = self.max_k;
                    st.high_streak = 0;
                }
            } else {
                st.high_streak = 0;
            }
            return;
        }

        // 3-tier drafters (`max_k >= 3`: DFlash2-7 `[7, 3, 1]`, MTP-4 `[4, 2, 1]`, MTP-3 `[3, 2, 1]`).
        if st.active_k >= self.max_k {
            if st.ema < SHRINK_WIDE_TO_MID_THRESHOLD {
                st.low_streak = st.low_streak.saturating_add(1);
                st.high_streak = 0;
                if st.low_streak >= HYSTERESIS_STREAK {
                    st.active_k = if st.ema < SHRINK_WIDE_TO_MIN_THRESHOLD {
                        self.min_k
                    } else {
                        self.mid_k
                    };
                    st.low_streak = 0;
                }
            } else {
                st.low_streak = 0;
            }
        } else if st.active_k > self.min_k {
            if st.ema >= RECOVER_WIDE_TO_MAX_THRESHOLD {
                st.high_streak = st.high_streak.saturating_add(1);
                st.low_streak = 0;
                if st.high_streak >= HYSTERESIS_STREAK {
                    st.active_k = self.max_k;
                    st.high_streak = 0;
                }
            } else if st.ema < SHRINK_WIDE_TO_MIN_THRESHOLD {
                st.low_streak = st.low_streak.saturating_add(1);
                st.high_streak = 0;
                if st.low_streak >= HYSTERESIS_STREAK {
                    st.active_k = self.min_k;
                    st.low_streak = 0;
                }
            } else {
                st.low_streak = 0;
                st.high_streak = 0;
            }
        } else if st.ema >= RECOVER_WIDE_TO_MAX_THRESHOLD {
            st.high_streak = st.high_streak.saturating_add(1);
            st.low_streak = 0;
            if st.high_streak >= HYSTERESIS_STREAK {
                st.active_k = self.max_k;
                st.high_streak = 0;
            }
        } else if st.ema >= RECOVER_WIDE_TO_MID_THRESHOLD {
            st.high_streak = st.high_streak.saturating_add(1);
            st.low_streak = 0;
            if st.high_streak >= HYSTERESIS_STREAK {
                st.active_k = self.mid_k;
                st.high_streak = 0;
            }
        } else {
            st.high_streak = 0;
        }
    }

    /// Updates per-sequence EMA draft acceptance rate & hysteresis tier after a speculative round.
    /// `accepted_drafts` is `j in 0..=drafted_k` (excluding the always-accepted target bonus token).
    pub fn observe_round(&mut self, seq_id: u64, accepted_drafts: usize, drafted_k: usize) {
        if !self.enabled || self.max_k == 0 || drafted_k == 0 {
            return;
        }
        let rate = (accepted_drafts.min(drafted_k) as f32) / (drafted_k as f32);
        let default = self.default_state();
        let mut st = self.seq_states.get(&seq_id).copied().unwrap_or(default);
        st.ema = st.ema * (1.0 - self.ema_alpha) + rate * self.ema_alpha;
        // Conditional acceptance at position i is observable only if i was reached.
        let capped_accept = accepted_drafts.min(drafted_k);
        for (i, p) in st
            .survival
            .iter_mut()
            .take(drafted_k.min(capped_accept.saturating_add(1)))
            .enumerate()
        {
            *p += self.ema_alpha * (f32::from(i < capped_accept) - *p);
        }
        // Right-censored tail symmetry:
        // 1) When a narrowed draft (`drafted_k < max_k`) achieves 100% acceptance, positions
        //    `drafted_k..max_k` were censored high — smoothly lift stale tail survival toward the
        //    observed frontier so `expected[max_k]` recovers and never locks onto `mid_k`.
        // 2) When a rejection occurs at `capped_accept < drafted_k`, unreached positions beyond
        //    the rejection point were censored low — smoothly decay stale optimistic priors toward
        //    the observed rejection frontier so a single lucky narrow accept cannot whiplash
        //    straight back to `max_k` on stale `INIT_ACCEPT_EMA` tails.
        let cap_max = self.max_k.min(MAX_K);
        let tail_alpha = self.ema_alpha * 0.5;
        if capped_accept == drafted_k && drafted_k < cap_max {
            let frontier_p = st.survival[drafted_k - 1];
            for p in st.survival[drafted_k..cap_max].iter_mut() {
                if *p < frontier_p {
                    *p += tail_alpha * (frontier_p - *p);
                }
            }
        } else if capped_accept < drafted_k && capped_accept + 1 < cap_max {
            let frontier_p = st.survival[capped_accept];
            for p in st.survival[(capped_accept + 1)..cap_max].iter_mut() {
                if *p > frontier_p {
                    *p += tail_alpha * (frontier_p - *p);
                }
            }
        }
        self.update_tier(&mut st);
        self.seq_states.insert(seq_id, st);
    }

    fn expected_yields(&self, ids: &[u64]) -> [f64; MAX_K + 1] {
        let mut expected = [0.0; MAX_K + 1];
        for id in ids {
            let state = self
                .seq_states
                .get(id)
                .copied()
                .unwrap_or_else(|| self.default_state());
            let mut probability = 1.0;
            let mut length = 1.0;
            for (j, p) in state.survival.iter().take(self.max_k).enumerate() {
                probability *= f64::from(*p);
                length += probability;
                expected[j + 1] += length;
            }
        }
        expected
    }

    /// Deterministic dynamic speculative width for greedy batches (RSI-0078): uses each
    /// sequence's own survival curve and the pure roofline cost ratio without reading or mutating
    /// wall-clock timing state, so identical greedy replays follow an identical `K` trajectory.
    pub(super) fn deterministic_width_in(&mut self, ids: &[u64], allowed: &[usize]) -> usize {
        let fallback = self.active_k_for_batch_in(ids, allowed);
        if !self.enabled
            || self.max_k <= 1
            || self.max_k > MAX_K
            || ids.is_empty()
            || allowed.len() <= 1
        {
            return fallback;
        }
        let expected = self.expected_yields(ids);
        let selected = RoundCosts::choose_deterministic(ids.len(), fallback, allowed, &expected);
        if selected != fallback {
            self.costs.overrides += 1;
        }
        selected
    }

    pub(super) fn priced_width_in(
        &mut self,
        ids: &[u64],
        context: usize,
        logits: bool,
        allowed: &[usize],
    ) -> usize {
        let fallback = self.active_k_for_batch_in(ids, allowed);
        if !self.enabled
            || self.max_k <= 1
            || self.max_k > MAX_K
            || ids.is_empty()
            || allowed.len() <= 1
        {
            return fallback;
        }
        let expected = self.expected_yields(ids);
        let selected = self.costs.choose(
            Shape::new(ids.len(), context, logits),
            fallback,
            allowed,
            &expected,
        );
        if selected != fallback {
            self.costs.overrides += 1;
        }
        selected
    }

    /// Evicts per-sequence EMA state when a sequence finishes, cancels, or is preempted.
    #[inline]
    pub fn remove_seq(&mut self, seq_id: u64) {
        self.seq_states.remove(&seq_id);
    }

    fn raw_active_k_for_batch(&self, seq_ids: &[u64]) -> usize {
        if !self.enabled || self.max_k <= 1 || seq_ids.is_empty() {
            return self.max_k;
        }
        if seq_ids.len() == 1 {
            return self
                .seq_states
                .get(&seq_ids[0])
                .map_or(self.max_k, |s| s.active_k);
        }

        let mut ema_sum = 0.0f32;
        let mut shrunk_count = 0usize;
        let mut min_count = 0usize;
        for &id in seq_ids {
            if let Some(st) = self.seq_states.get(&id) {
                ema_sum += st.ema;
                if st.active_k < self.max_k {
                    shrunk_count += 1;
                }
                if st.active_k <= self.min_k {
                    min_count += 1;
                }
            } else {
                ema_sum += INIT_ACCEPT_EMA;
            }
        }
        let n = seq_ids.len();
        let mean_ema = ema_sum / (n as f32);
        let shrink_thresh = if self.mid_k == self.min_k {
            SHRINK_SMALL_K_THRESHOLD
        } else {
            SHRINK_WIDE_TO_MID_THRESHOLD
        };
        // Keep the full batch in the widest captured tier unless the majority of sequences have
        // stepped down via hysteresis AND batch-mean acceptance is below threshold.
        if shrunk_count * 2 <= n || mean_ema >= shrink_thresh {
            return self.max_k;
        }
        if self.mid_k == self.min_k {
            return self.min_k;
        }
        if min_count * 2 > n && mean_ema < SHRINK_WIDE_TO_MIN_THRESHOLD {
            self.min_k
        } else {
            self.mid_k
        }
    }

    pub(super) fn active_k_for_batch_in(&self, seq_ids: &[u64], allowed: &[usize]) -> usize {
        snap_to_allowed(self.raw_active_k_for_batch(seq_ids), allowed)
    }

    /// Returns the active speculative draft width `k` in `min_k..=max_k` for `seq_ids`, strictly
    /// filtered to captured CUDA Graph tiers when `captured_spec_ks` is configured.
    pub fn active_k_for_batch(&self, seq_ids: &[u64]) -> usize {
        let raw = self.raw_active_k_for_batch(seq_ids);
        if self.captured_spec_ks.is_empty() {
            return raw;
        }
        let rows = seq_ids.len().max(1);
        match self.captured_spec_ks.range(rows..).next() {
            Some((_, allowed)) => snap_to_allowed(raw, allowed),
            None => raw,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_mode_always_returns_exact_max_k() {
        let mut ctrl = AdaptiveSpecController::new(4, false);
        for _ in 0..10 {
            ctrl.observe_round(1, 0, 4);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 4);
    }

    #[test]
    fn dynamic_mode_scales_draft_width_with_acceptance_ema() {
        let mut ctrl = AdaptiveSpecController::new(4, true);
        // Fresh sequence starts optimistic at full max_k=4; tiers are [4, 2, 1].
        assert_eq!(ctrl.default_tiers(), vec![4, 2, 1]);
        assert_eq!(ctrl.active_k_for_batch(&[1]), 4);

        // Sustained 0/4 rejections shrink active k down to mid_k=2 first, then min_k=1!
        for _ in 0..4 {
            ctrl.observe_round(1, 0, 4);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 2);
        for _ in 0..2 {
            ctrl.observe_round(1, 0, 2);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 1);

        // Subsequent full accepts recover k cleanly back up to max_k=4.
        for _ in 0..8 {
            ctrl.observe_round(1, 1, 1);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 4);

        ctrl.remove_seq(1);
        assert_eq!(ctrl.active_k_for_batch(&[1]), 4);
    }

    #[test]
    fn hysteresis_holds_graph_max_k_on_coding_ema_and_single_unlucky_round() {
        let mut ctrl = AdaptiveSpecController::new(4, true);
        // Typical coding prompt (~50-65% acceptance) + isolated unlucky 0/4 rounds must stay on
        // max_k=4 so the widest tier is never churned on isolated misses.
        for round in 0..12 {
            let acc = if round == 5 || round == 10 {
                0
            } else if round % 2 == 0 {
                2
            } else {
                3
            };
            ctrl.observe_round(42, acc, 4);
            assert_eq!(
                ctrl.active_k_for_batch(&[42]),
                4,
                "round {round} unexpectedly shrank width"
            );
        }

        // Single round below shrink threshold (0.35) must not thrash immediately (2-round streak).
        for _ in 0..3 {
            ctrl.observe_round(99, 0, 4);
        }
        assert_eq!(ctrl.active_k_for_batch(&[99]), 4);
        ctrl.observe_round(99, 0, 4);
        assert_eq!(ctrl.active_k_for_batch(&[99]), 2);

        // Single good round while shrunk must not oscillate back until recovery streak passes.
        ctrl.observe_round(99, 2, 2);
        assert_eq!(ctrl.active_k_for_batch(&[99]), 2);
    }

    #[test]
    fn wide_dflash2_steps_down_via_graph_friendly_buckets_with_hysteresis() {
        let mut ctrl = AdaptiveSpecController::new(7, true);
        assert_eq!(ctrl.default_tiers(), vec![7, 3, 1]);
        assert_eq!(ctrl.active_k_for_batch(&[1]), 7);

        // Moderate acceptance (~43% = 3/7) stays on captured DFlash2-7 CUDA Graph.
        for _ in 0..10 {
            ctrl.observe_round(1, 3, 7);
            assert_eq!(ctrl.active_k_for_batch(&[1]), 7);
        }

        // Sustained low acceptance (~14% = 1/7) steps cleanly down 7 -> 3 (never 6/5/4 thrash).
        for _ in 0..6 {
            ctrl.observe_round(1, 1, 7);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 3);

        // Total collapse (0/3) steps down 3 -> min_k=1.
        for _ in 0..6 {
            ctrl.observe_round(1, 0, 3);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 1);

        // Sustained full accepts recover back to full DFlash2-7.
        for _ in 0..8 {
            ctrl.observe_round(1, 1, 1);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 7);
    }

    #[test]
    fn batch_aggregation_protects_graph_from_single_outlier_sequence() {
        let mut ctrl = AdaptiveSpecController::new(4, true);
        for id in [1u64, 2, 3] {
            for _ in 0..4 {
                ctrl.observe_round(id, 3, 4);
            }
        }
        for _ in 0..6 {
            ctrl.observe_round(4, 0, 4);
        }
        assert_eq!(ctrl.active_k_for_batch(&[4]), 1);
        // Batch of 4 with only 1 struggling sequence stays at max_k=4.
        assert_eq!(ctrl.active_k_for_batch(&[1, 2, 3, 4]), 4);

        // If the majority collapses, the batch cleanly steps down to min_k=1.
        for id in [1u64, 2, 3] {
            for _ in 0..6 {
                ctrl.observe_round(id, 0, 4);
            }
        }
        assert_eq!(ctrl.active_k_for_batch(&[1, 2, 3, 4]), 1);
    }

    #[test]
    fn tier_tables_and_zero_eager_captured_spec_ks_never_pick_uncaptured_k() {
        assert_eq!(
            AdaptiveSpecController::new(7, true).default_tiers(),
            vec![7, 3, 1]
        );
        assert_eq!(
            AdaptiveSpecController::new(5, true).default_tiers(),
            vec![5, 2, 1]
        );
        assert_eq!(
            AdaptiveSpecController::new(4, true).default_tiers(),
            vec![4, 2, 1]
        );
        assert_eq!(
            AdaptiveSpecController::new(3, true).default_tiers(),
            vec![3, 2, 1]
        );

        // Captured graphs only have [7, 3] (NOT 1!) for buckets 1 and 4.
        let mut ctrl = AdaptiveSpecController::new(7, true)
            .with_captured_spec_ks(vec![(1, vec![7, 3]), (4, vec![7, 3])]);
        for _ in 0..12 {
            ctrl.observe_round(1, 0, 7);
        }
        // Raw controller wants min_k=1, yet Hard Zero-Eager Invariant clamps strictly to 3!
        assert_eq!(ctrl.active_k_for_batch(&[1]), 3);
        let allowed = ctrl.allowed_ks_for_rows(1).unwrap();
        assert_eq!(allowed, vec![7, 3]);
        assert_eq!(ctrl.priced_width_in(&[1], 1024, false, &allowed), 3);
        assert_eq!(ctrl.allowed_ks_for_rows(3), Some(vec![7, 3]));
        assert_eq!(ctrl.allowed_ks_for_rows(5), None);
    }

    #[test]
    fn right_censored_narrow_accepts_recover_tail_survival_and_return_to_full_k() {
        let mut ctrl =
            AdaptiveSpecController::new(7, true).with_captured_spec_ks(vec![(8, vec![7, 3, 1])]);
        let ids: Vec<u64> = (1..=8).collect();
        let shape = Shape::new(8, 1024, false);
        // Measured steady-state costs matching V100 Qwen4 C=8..32 ratios: K=7 is 1.41x K=3.
        for _ in 0..4 {
            ctrl.costs.observe(shape, 7, 0.0383);
            ctrl.costs.observe(shape, 3, 0.0272);
            ctrl.costs.observe(shape, 1, 0.0199);
        }
        // Phase 1: difficult creative intro collapses acceptance to ~1/7 -> K=3 wins.
        for _ in 0..5 {
            for &id in &ids {
                ctrl.observe_round(id, 1, 7);
            }
        }
        assert!(ctrl.priced_width_in(&ids, 1024, false, &[7, 3, 1]) < 7);

        // Phase 2: workload switches to predictable code/JSON where K=3 accepts 3/3 every round.
        // Right-censored tail survival recovers so K=7 cleanly reclaims the batch!
        for _ in 0..16 {
            for &id in &ids {
                ctrl.observe_round(id, 3, 3);
            }
        }
        assert_eq!(ctrl.priced_width_in(&ids, 1024, false, &[7, 3, 1]), 7);
    }

    #[test]
    fn deterministic_width_replays_identically_under_wall_clock_noise_and_recovers() {
        let mut ctrl =
            AdaptiveSpecController::new(7, true).with_captured_spec_ks(vec![(1, vec![7, 3, 1])]);
        let shape_plain = Shape::new(1, 4096, false);
        let shape_lp = Shape::new(1, 4096, true);
        let mut trajectories: Vec<Vec<usize>> = Vec::new();

        // Simulate 6 serial replays with wildly fluctuating wall-clock costs (including 25x PLE
        // fault spikes) observed into `ctrl.costs` between every round.
        // Phase 1 (rounds 0..11): low-accept creative prose -> narrows cleanly 7 -> 3/1.
        // Phase 2 (rounds 12..31): high-accept code/JSON -> recovers smoothly back to 7.
        let scripted_accepts = [
            0usize, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
            7, 7, 7, 7, 7,
        ];
        for run in 0..6u64 {
            let seq_id = 100 + run;
            let mut ks = Vec::with_capacity(scripted_accepts.len());
            for (round, &raw_acc) in scripted_accepts.iter().enumerate() {
                let k = ctrl.deterministic_width_in(&[seq_id], &[7, 3, 1]);
                ks.push(k);
                let acc = raw_acc.min(k);
                ctrl.observe_round(seq_id, acc, k);
                // Inject adversarial wall-clock jitter & PLE spikes into online cost cells.
                let noisy_dt = match (run as usize + round) % 4 {
                    0 => 0.008,
                    1 => 0.015,
                    2 => 0.240,
                    _ => 0.011,
                };
                ctrl.costs.observe(shape_plain, k, noisy_dt);
                ctrl.costs.observe(shape_lp, k, noisy_dt * 1.3);
            }
            ctrl.remove_seq(seq_id);
            trajectories.push(ks);
        }

        // 100% bit-identical per-round K across all 6 replays!
        for (idx, traj) in trajectories.iter().enumerate().skip(1) {
            assert_eq!(traj, &trajectories[0], "run {idx} diverged from run 0");
        }
        // Must genuinely exercise dynamic narrowing (7 -> 3/1) AND recover back to 7!
        assert_eq!(trajectories[0][0], 7);
        assert!(
            trajectories[0].iter().any(|&k| k < 7),
            "expected dynamic narrowing below k=7, got {:?}",
            trajectories[0]
        );
        assert_eq!(
            *trajectories[0].last().unwrap(),
            7,
            "expected recovery back to k=7 on sustained full accepts, got {:?}",
            trajectories[0]
        );
    }

    #[test]
    fn mtp3_steps_down_smoothly_via_k2_and_clamps_to_captured_tiers() {
        let mut ctrl =
            AdaptiveSpecController::new(3, true).with_captured_spec_ks(vec![(1, vec![3, 2, 1])]);
        assert_eq!(ctrl.default_tiers(), vec![3, 2, 1]);
        assert_eq!(ctrl.allowed_ks_for_rows(1), Some(vec![3, 2, 1]));
        assert_eq!(ctrl.active_k_for_batch(&[1]), 3);

        // Sustained 0/3 misses step down smoothly 3 -> 2 before collapsing to 1.
        for _ in 0..4 {
            ctrl.observe_round(1, 0, 3);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 2);
        for _ in 0..2 {
            ctrl.observe_round(1, 0, 2);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 1);

        // Sustained accepts recover cleanly back to k=3.
        for _ in 0..4 {
            ctrl.observe_round(1, 1, 1);
        }
        assert_eq!(ctrl.active_k_for_batch(&[1]), 3);

        // Hard Zero-Eager Invariant: when only [3, 1] are captured, raw k=2 clamps to 3.
        let mut clamped =
            AdaptiveSpecController::new(3, true).with_captured_spec_ks(vec![(1, vec![3, 1])]);
        for _ in 0..4 {
            clamped.observe_round(1, 0, 3);
        }
        assert_eq!(clamped.active_k_for_batch(&[1]), 3);
        for _ in 0..2 {
            clamped.observe_round(1, 0, 3);
        }
        assert_eq!(clamped.active_k_for_batch(&[1]), 1);
    }

    #[test]
    fn bucket_capped_spec_widths_narrow_at_high_concurrency_and_keep_track_a_fixed() {
        let tiers = vec![
            (1, vec![7, 4, 2, 1]),
            (2, vec![7, 4, 2, 1]),
            (4, vec![7, 4, 2, 1]),
            (8, vec![4, 2, 1]),
            (16, vec![3, 2, 1]),
        ];
        let dyn_ctrl = AdaptiveSpecController::new(7, true).with_captured_spec_ks(tiers.clone());
        let ids: Vec<u64> = (1..=16).collect();
        assert_eq!(dyn_ctrl.active_k_for_batch(&ids[..1]), 7);
        assert_eq!(dyn_ctrl.active_k_for_batch(&ids[..2]), 7);
        assert_eq!(dyn_ctrl.active_k_for_batch(&ids[..4]), 7);
        assert_eq!(dyn_ctrl.active_k_for_batch(&ids[..8]), 4);
        assert_eq!(dyn_ctrl.active_k_for_batch(&ids[..16]), 3);
        assert_eq!(dyn_ctrl.allowed_ks_for_rows(8), Some(vec![4, 2, 1]));
        assert_eq!(dyn_ctrl.allowed_ks_for_rows(16), Some(vec![3, 2, 1]));

        // Track A (`--no-spec-dynamic`) stays strictly fixed at `max_k` for all rows.
        let fixed = AdaptiveSpecController::new(7, false);
        assert_eq!(fixed.active_k_for_batch(&ids[..1]), 7);
        assert_eq!(fixed.active_k_for_batch(&ids[..8]), 7);
        assert_eq!(fixed.active_k_for_batch(&ids[..16]), 7);
    }
}
