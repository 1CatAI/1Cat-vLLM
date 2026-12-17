// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Dual-Profile Same-GPU Mini-PD Closed-Loop SLO Controller & Stream Disjointness.

use std::time::{Duration, Instant};

use onecat_ops::{Session, SmPartition};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tracing::warn;

pub(super) type DualSmPairs = (
    Vec<SmPartition>,
    Vec<SmPartition>,
    Vec<Option<SmPartition>>,
    Vec<Option<SmPartition>>,
);

/// Allocates per-rank hardware-disjoint SM partition pairs for Profile A (`restricted_sms`)
/// and optional Profile B (`decode_heavy_sms`), gracefully degrading Profile B if unavailable.
pub(super) fn create_dual_sm_pairs(
    sessions: &[Session],
    plan: &mut PrefillLanePlan,
) -> std::result::Result<DualSmPairs, String> {
    let mut lane_a = Vec::with_capacity(sessions.len());
    let mut main_a = Vec::with_capacity(sessions.len());
    for sess in sessions {
        let (lp, mp) = SmPartition::create_pair(sess, plan.restricted_sms)
            .map_err(|e| format!("disjoint SM pair init failed: {e}"))?;
        lane_a.push(lp);
        main_a.push(mp);
    }
    let mut lane_b = Vec::with_capacity(sessions.len());
    let mut main_b = Vec::with_capacity(sessions.len());
    if plan.has_decode_heavy_profile() {
        let mut b_ok = true;
        for sess in sessions {
            match SmPartition::create_pair(sess, plan.decode_heavy_sms) {
                Ok((lp, mp)) => {
                    lane_b.push(Some(lp));
                    main_b.push(Some(mp));
                }
                Err(e) => {
                    warn!(error = %e, "Mini-PD Profile B (DecodeHeavy) SM pair unavailable; using Profile A only");
                    b_ok = false;
                    break;
                }
            }
        }
        if !b_ok {
            lane_b.clear();
            main_b.clear();
            plan.decode_heavy_sms = 0;
        }
    }
    if lane_b.is_empty() {
        lane_b.resize_with(sessions.len(), || None);
        main_b.resize_with(sessions.len(), || None);
    }
    Ok((lane_a, main_a, lane_b, main_b))
}

/// Minimum dwell time between Profile A (`PrefillHeavy`) <-> Profile B (`DecodeHeavy`) switches,
/// preventing rapid oscillation under bursty arrivals while staying responsive to load shifts.
const PROFILE_DWELL: Duration = Duration::from_millis(200);
/// Extended dwell held after a live TPOT SLO guard trip so contention-triggered Profile B
/// never ping-pongs back into Profile A before the conflicting prefill wave settles.
const SLO_HOLD_DWELL: Duration = Duration::from_millis(2000);
const EMA_ALPHA_BASE: f64 = 0.15;
const EMA_ALPHA_DUAL: f64 = 0.25;
const MIN_BASE_SAMPLES: u32 = 3;
const MIN_DUAL_SAMPLES: u32 = 4;
/// Trigger Profile B via SLO guard only on severe HBM2/L2 Decode starvation (>2.50x idle
/// MainOnly step latency), allowing healthy Dual-Disjoint L2 sharing (~1.2-1.9x) to keep
/// Profile A's maximum concurrent Prefill throughput while `B >= 5` and `KV > 75%` proactively
/// shift to Profile B under high Decode concurrency or tight memory.
const SLO_TRIP_RATIO: f64 = 2.50;
const SLO_RECOVER_RATIO: f64 = 1.75;
const HIGH_DECODE_BATCH_TRIGGER: usize = 5;
const LOW_DECODE_BATCH_RECOVER: usize = 3;
const HIGH_KV_UTIL_TRIGGER: f64 = 0.75;
const LOW_KV_UTIL_RECOVER: f64 = 0.65;

/// Hardware GPU stream slot executing Main Path work on every TP rank.
/// - `Primary`: whole-GPU stream (`MainOnly` mode, 100% SMs, 0% overhead).
/// - `RestrictedA`: Profile A Decode complement (`full - restricted_sms`), hardware-disjoint
///   from `PrefillLaneTier::Restricted` (`restricted_sms`).
/// - `RestrictedB`: Profile B Decode-Heavy complement (`full - decode_heavy_sms`), hardware-disjoint
///   from `PrefillLaneTier::RestrictedDecodeHeavy` (`decode_heavy_sms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(super) enum MainStreamSlot {
    #[default]
    Primary,
    RestrictedA,
    RestrictedB,
}

impl MainStreamSlot {
    #[inline]
    pub(super) const fn is_primary(self) -> bool {
        matches!(self, Self::Primary)
    }

    #[inline]
    pub(super) const fn for_lane_tier(tier: PrefillLaneTier) -> Self {
        match tier {
            PrefillLaneTier::Full => Self::Primary,
            PrefillLaneTier::Restricted => Self::RestrictedA,
            PrefillLaneTier::RestrictedDecodeHeavy => Self::RestrictedB,
        }
    }

    #[inline]
    pub(super) const fn partition_index(self) -> Option<usize> {
        match self {
            Self::Primary => None,
            Self::RestrictedA => Some(0),
            Self::RestrictedB => Some(1),
        }
    }
}

/// Tracks un-synced Main Path GPU work across `Primary` (whole GPU), `RestrictedA` (Profile A
/// Decode complement), and `RestrictedB` (Profile B Decode-Heavy complement) so the coordinator
/// enforces strict SM disjointness on every mode or profile transition with zero steady-state syncs.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MainStreamDirty {
    pub(super) primary: bool,
    pub(super) restricted_a: bool,
    pub(super) restricted_b: bool,
}

impl MainStreamDirty {
    #[inline]
    pub(super) fn mark(&mut self, slot: MainStreamSlot) {
        match slot {
            MainStreamSlot::Primary => {
                self.primary = true;
                self.restricted_a = false;
                self.restricted_b = false;
            }
            MainStreamSlot::RestrictedA => {
                self.restricted_a = true;
            }
            MainStreamSlot::RestrictedB => {
                self.restricted_b = true;
            }
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.primary = false;
        self.restricted_a = false;
        self.restricted_b = false;
    }

    /// Returns `true` iff un-synced Main Path GPU streams share SMs with the target lane `tier`.
    /// - `Full` (80 SMs) overlaps ALL main streams (`primary`, `restricted_a`, `restricted_b`).
    /// - `Restricted` (Profile A lane) is disjoint from `restricted_a`, but overlaps `primary`
    ///   and `restricted_b`!
    /// - `RestrictedDecodeHeavy` (Profile B lane) is disjoint from `restricted_b`, but overlaps
    ///   `primary` and `restricted_a`!
    #[inline]
    pub(super) fn needs_drain(&self, tier: PrefillLaneTier) -> bool {
        match tier {
            PrefillLaneTier::Full => self.primary || self.restricted_a || self.restricted_b,
            PrefillLaneTier::Restricted => self.primary || self.restricted_b,
            PrefillLaneTier::RestrictedDecodeHeavy => self.primary || self.restricted_a,
        }
    }
}

/// Telemetry snapshot of the closed-loop Mini-PD SM profile controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MiniPdProfileTelemetry {
    pub active_profile: u8,
    pub active_lane_sms: i32,
    pub active_decode_sms: i32,
    pub profile_switches: u64,
    pub slo_guard_trips: u64,
}

/// Closed-loop MBU/MFU-aware Dual-Profile SM Partition controller.
///
/// Operates in Profile A (`PrefillHeavy`, e.g. `56P/24D` or `48P/32D`) by default whenever
/// Decode batch size is small (`B <= 4`), KV headroom is healthy (`<= 75%`), and live Decode
/// step latency stays within `1.18x` of its measured `MainOnly` EMA baseline. Automatically
/// shifts to Profile B (`DecodeHeavy`, e.g. `32P/48D` or `24P/56D`) when Decode concurrency,
/// KV pressure, or live TPOT SLO guard demands more Decode SMs, with `200 ms` dwell hysteresis.
pub(super) struct MiniPdController {
    has_profile_b: bool,
    full_sms: i32,
    profile_a_lane_sms: i32,
    profile_b_lane_sms: i32,
    active_restricted_tier: PrefillLaneTier,
    last_switch_at: Instant,
    last_switch_was_slo: bool,
    base_step_us_ema: [f64; 5],
    base_samples: [u32; 5],
    dual_step_us_ema: [f64; 5],
    dual_samples: [u32; 5],
    profile_switches: u64,
    slo_guard_trips: u64,
}

impl MiniPdController {
    pub(super) fn new(plan: Option<&PrefillLanePlan>) -> Self {
        let (has_b, full, a_sms, b_sms) = match plan.filter(|p| p.enabled) {
            Some(p) => (
                p.has_decode_heavy_profile(),
                p.full_sms,
                p.restricted_sms,
                p.decode_heavy_sms,
            ),
            None => (false, 0, 0, 0),
        };
        Self {
            has_profile_b: has_b,
            full_sms: full,
            profile_a_lane_sms: a_sms,
            profile_b_lane_sms: b_sms,
            active_restricted_tier: PrefillLaneTier::Restricted,
            last_switch_at: Instant::now() - PROFILE_DWELL,
            last_switch_was_slo: false,
            base_step_us_ema: [0.0; 5],
            base_samples: [0; 5],
            dual_step_us_ema: [0.0; 5],
            dual_samples: [0; 5],
            profile_switches: 0,
            slo_guard_trips: 0,
        }
    }

    #[inline]
    const fn bucket_class(batch_size: usize) -> usize {
        match batch_size {
            0 | 1 => 0,
            2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            _ => 4,
        }
    }

    /// Records a pure-decode or speculative-verify GPU step duration (in microseconds) for the
    /// active `MainStreamSlot` so the SLO guard compares live Dual-Disjoint latency directly
    /// against this host's own `MainOnly` baseline at the same batch bucket.
    pub(super) fn observe_decode_step(
        &mut self,
        slot: MainStreamSlot,
        batch_size: usize,
        elapsed_us: f64,
    ) {
        if !elapsed_us.is_finite() || elapsed_us <= 10.0 || batch_size == 0 {
            return;
        }
        let b = Self::bucket_class(batch_size);
        match slot {
            MainStreamSlot::Primary => {
                let n = self.base_samples[b];
                self.base_step_us_ema[b] = if n == 0 {
                    elapsed_us
                } else {
                    EMA_ALPHA_BASE * elapsed_us + (1.0 - EMA_ALPHA_BASE) * self.base_step_us_ema[b]
                };
                self.base_samples[b] = n.saturating_add(1);
            }
            MainStreamSlot::RestrictedA | MainStreamSlot::RestrictedB => {
                let n = self.dual_samples[b];
                self.dual_step_us_ema[b] = if n == 0 {
                    elapsed_us
                } else {
                    EMA_ALPHA_DUAL * elapsed_us + (1.0 - EMA_ALPHA_DUAL) * self.dual_step_us_ema[b]
                };
                self.dual_samples[b] = n.saturating_add(1);
            }
        }
    }

    #[inline]
    fn slo_ratio(&self, batch_size: usize) -> Option<f64> {
        let b = Self::bucket_class(batch_size);
        if self.base_samples[b] < MIN_BASE_SAMPLES
            || self.dual_samples[b] < MIN_DUAL_SAMPLES
            || self.base_step_us_ema[b] <= 10.0
        {
            return None;
        }
        Some(self.dual_step_us_ema[b] / self.base_step_us_ema[b])
    }

    /// Resets transient Profile B / SLO latches once the Prefill Lane drains completely idle
    /// so a completed burst never leaves the next independent workload stuck in Profile B.
    #[inline]
    pub(super) fn reset_on_idle(&mut self) {
        if self.active_restricted_tier != PrefillLaneTier::Restricted || self.last_switch_was_slo {
            self.active_restricted_tier = PrefillLaneTier::Restricted;
            self.last_switch_was_slo = false;
            self.dual_samples = [0; 5];
        }
    }

    /// Returns the currently active restricted lane tier (`Restricted` or `RestrictedDecodeHeavy`).
    #[inline]
    pub(super) const fn active_restricted_tier(&self) -> PrefillLaneTier {
        self.active_restricted_tier
    }

    /// Evaluates current Decode batch size, KV pressure, and live TPOT SLO ratio, switching
    /// between Profile A (`Restricted`) and Profile B (`RestrictedDecodeHeavy`) only after
    /// `PROFILE_DWELL` hysteresis.
    pub(super) fn select_restricted_tier(
        &mut self,
        active_decoders: usize,
        kv_util: f64,
        now: Instant,
    ) -> PrefillLaneTier {
        if !self.has_profile_b {
            self.active_restricted_tier = PrefillLaneTier::Restricted;
            return PrefillLaneTier::Restricted;
        }
        let required_dwell = if self.active_restricted_tier
            == PrefillLaneTier::RestrictedDecodeHeavy
            && self.last_switch_was_slo
        {
            SLO_HOLD_DWELL
        } else {
            PROFILE_DWELL
        };
        let dwell_ok = now.saturating_duration_since(self.last_switch_at) >= required_dwell;
        if !dwell_ok {
            return self.active_restricted_tier;
        }
        let ratio = self.slo_ratio(active_decoders.max(1));
        match self.active_restricted_tier {
            PrefillLaneTier::Restricted => {
                let slo_trip = ratio.is_some_and(|r| r > SLO_TRIP_RATIO);
                let need_b = active_decoders >= HIGH_DECODE_BATCH_TRIGGER
                    || kv_util > HIGH_KV_UTIL_TRIGGER
                    || slo_trip;
                if need_b {
                    self.active_restricted_tier = PrefillLaneTier::RestrictedDecodeHeavy;
                    self.last_switch_at = now;
                    self.last_switch_was_slo = slo_trip;
                    self.profile_switches = self.profile_switches.saturating_add(1);
                    if slo_trip {
                        self.slo_guard_trips = self.slo_guard_trips.saturating_add(1);
                    }
                    self.dual_samples = [0; 5];
                }
            }
            PrefillLaneTier::RestrictedDecodeHeavy | PrefillLaneTier::Full => {
                let slo_ok = if self.last_switch_was_slo {
                    ratio.is_some_and(|r| r < SLO_RECOVER_RATIO)
                } else {
                    ratio.is_none_or(|r| r < SLO_RECOVER_RATIO)
                };
                let can_recover_a = active_decoders <= LOW_DECODE_BATCH_RECOVER
                    && kv_util < LOW_KV_UTIL_RECOVER
                    && slo_ok;
                if can_recover_a {
                    self.active_restricted_tier = PrefillLaneTier::Restricted;
                    self.last_switch_at = now;
                    self.last_switch_was_slo = false;
                    self.profile_switches = self.profile_switches.saturating_add(1);
                    self.dual_samples = [0; 5];
                }
            }
        }
        self.active_restricted_tier
    }

    pub(super) fn telemetry(
        &self,
        lane_busy_tier: Option<PrefillLaneTier>,
        has_active_lane_jobs: bool,
    ) -> MiniPdProfileTelemetry {
        let (profile_code, lane_sms, decode_sms) = match lane_busy_tier {
            Some(PrefillLaneTier::Full) => (0u8, self.full_sms, 0),
            Some(PrefillLaneTier::Restricted) => (
                1u8,
                self.profile_a_lane_sms,
                self.full_sms.saturating_sub(self.profile_a_lane_sms),
            ),
            Some(PrefillLaneTier::RestrictedDecodeHeavy) => (
                2u8,
                self.profile_b_lane_sms,
                self.full_sms.saturating_sub(self.profile_b_lane_sms),
            ),
            None if has_active_lane_jobs => match self.active_restricted_tier {
                PrefillLaneTier::RestrictedDecodeHeavy => (
                    2u8,
                    self.profile_b_lane_sms,
                    self.full_sms.saturating_sub(self.profile_b_lane_sms),
                ),
                _ => (
                    1u8,
                    self.profile_a_lane_sms,
                    self.full_sms.saturating_sub(self.profile_a_lane_sms),
                ),
            },
            None => (0u8, 0, self.full_sms),
        };
        MiniPdProfileTelemetry {
            active_profile: profile_code,
            active_lane_sms: lane_sms,
            active_decode_sms: decode_sms,
            profile_switches: self.profile_switches,
            slo_guard_trips: self.slo_guard_trips,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn main_stream_dirty_enforces_cross_profile_disjointness() {
        let mut dirty = MainStreamDirty::default();
        assert!(!dirty.needs_drain(PrefillLaneTier::Full));
        assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(!dirty.needs_drain(PrefillLaneTier::RestrictedDecodeHeavy));

        // Dual-A (`RestrictedA`) needs NO sync before Profile A lane,
        // MUST drain before Profile B lane (overlapping SMs!) and Full (80 SMs).
        dirty.mark(MainStreamSlot::RestrictedA);
        assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(dirty.needs_drain(PrefillLaneTier::RestrictedDecodeHeavy));
        assert!(dirty.needs_drain(PrefillLaneTier::Full));

        // Dual-B (`RestrictedB`) needs NO sync before Profile B lane,
        // MUST drain before Profile A lane and Full.
        dirty.clear();
        dirty.mark(MainStreamSlot::RestrictedB);
        assert!(dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(!dirty.needs_drain(PrefillLaneTier::RestrictedDecodeHeavy));
        assert!(dirty.needs_drain(PrefillLaneTier::Full));

        // Primary (80 SMs) must drain before EVERY lane tier.
        dirty.mark(MainStreamSlot::Primary);
        assert!(dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(dirty.needs_drain(PrefillLaneTier::RestrictedDecodeHeavy));
        assert!(dirty.needs_drain(PrefillLaneTier::Full));
    }

    #[test]
    fn controller_switches_with_hysteresis_and_slo_guard() {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 16 * GIB, 4, true, 16, true);
        plan.restricted_sms = 56;
        plan.decode_heavy_sms = 32;
        let mut ctrl = MiniPdController::new(Some(&plan));
        let t0 = Instant::now();

        // Starts in Profile A (`Restricted`) under low batch & healthy KV.
        assert_eq!(
            ctrl.select_restricted_tier(2, 0.30, t0),
            PrefillLaneTier::Restricted
        );

        // Batch >= 5 triggers Profile B (`RestrictedDecodeHeavy`).
        let t1 = t0 + Duration::from_millis(250);
        assert_eq!(
            ctrl.select_restricted_tier(5, 0.30, t1),
            PrefillLaneTier::RestrictedDecodeHeavy
        );
        assert_eq!(ctrl.profile_switches, 1);

        // Within 200 ms dwell window, does NOT flap back even if batch drops to 1.
        let t2 = t1 + Duration::from_millis(50);
        assert_eq!(
            ctrl.select_restricted_tier(1, 0.20, t2),
            PrefillLaneTier::RestrictedDecodeHeavy
        );

        // After dwell with B=4 (inside hysteresis band [4..4]), stays in Profile B.
        let t3 = t1 + Duration::from_millis(250);
        assert_eq!(
            ctrl.select_restricted_tier(4, 0.20, t3),
            PrefillLaneTier::RestrictedDecodeHeavy
        );

        // Once B <= 3 and KV < 0.65 after dwell, recovers cleanly to Profile A.
        assert_eq!(
            ctrl.select_restricted_tier(3, 0.20, t3),
            PrefillLaneTier::Restricted
        );
        assert_eq!(ctrl.profile_switches, 2);

        // Live Decode SLO guard: baseline ~6000 us, Dual-A slows to 16000 us (>2.50x) -> trips B!
        for _ in 0..4 {
            ctrl.observe_decode_step(MainStreamSlot::Primary, 1, 6000.0);
        }
        for _ in 0..4 {
            ctrl.observe_decode_step(MainStreamSlot::RestrictedA, 1, 16000.0);
        }
        let t4 = t3 + Duration::from_millis(250);
        assert_eq!(
            ctrl.select_restricted_tier(1, 0.20, t4),
            PrefillLaneTier::RestrictedDecodeHeavy
        );
        assert_eq!(ctrl.slo_guard_trips, 1);
        // Within 2000ms SLO hold dwell, does NOT ping-pong back to Profile A.
        assert_eq!(
            ctrl.select_restricted_tier(1, 0.20, t4 + Duration::from_millis(500)),
            PrefillLaneTier::RestrictedDecodeHeavy
        );
        // Draining the lane completely idle resets cleanly back to Profile A for the next burst.
        ctrl.reset_on_idle();
        assert_eq!(ctrl.active_restricted_tier(), PrefillLaneTier::Restricted);
    }
}
