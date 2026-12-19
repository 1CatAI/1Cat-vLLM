// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure logical<->physical GDN slot allocator & zero-leak reclaimer.
//
// Decouples scheduler-visible speculative candidate slots (`logical_usable`) from physical
// GPU FP32 SSM slots (`phys_usable = max_batch + 4`), reclaiming 2–14 GB/GPU with zero
// scheduler protocol changes.

use anyhow::{Result, bail};
use tracing::warn;

/// Widest round token count (1 base + drafts) the 3-in-1 fused GDN verify path supports.
/// Must mirror `kGdnVerifyTMax` in `csrc/sm70/kernels/ssm/gdn_verify_common.cuh` and
/// `onecat_plan::SPEC_VERIFY_K_CEIL + 1`; rollback-buffer strides, conv-history strides,
/// eligibility, and VRAM budgeting are all keyed off it (Stage 2: wide verification).
pub const GDN_VERIFY_TMAX: usize = onecat_plan::SPEC_VERIFY_K_CEIL + 1;

/// Computes dedicated GDN prefix-cache snapshot slot count within `budget_bytes`.
pub fn compute_prefix_gdn_slots(
    enable_prefix_cache: bool,
    num_gdn_layers: usize,
    conv_slot_bytes: usize,
    ssm_slot_bytes: usize,
    budget_bytes: usize,
) -> usize {
    if !enable_prefix_cache || num_gdn_layers == 0 || budget_bytes == 0 {
        return 0;
    }
    let per_slot = num_gdn_layers.saturating_mul(conv_slot_bytes.saturating_add(ssm_slot_bytes));
    budget_bytes
        .checked_div(per_slot)
        .map_or(16, |slots| slots.min(256))
}

/// Dynamically sizes the dedicated GDN prefix-cache snapshot pool from available post-base VRAM.
///
/// Allocates 20% of `free_vram_after_base_bytes` (clamped to `[384 MiB, 4 GiB]`) as the baseline
/// target and, when that falls just short of covering `max_batch` concurrent warm streams plus 2
/// checkpoint slots (e.g. 31 vs 32 on 16 GiB 35B C32, RSI-0073), promotes safely up to
/// `min(free_vram_after_base_bytes / 4, free_vram_after_base_bytes - min_kv_bytes)` so `>= 75%`
/// of free VRAM AND `min_kv_bytes` always remain reserved for KV cache.
///
/// Returns `(prefix_slots, prefix_budget_bytes)` where `prefix_budget_bytes == prefix_slots * per_slot`.
pub fn compute_dynamic_prefix_gdn_slots_with_kv_floor(
    enable_prefix_cache: bool,
    num_gdn_layers: usize,
    conv_slot_bytes: usize,
    ssm_slot_bytes: usize,
    free_vram_after_base_bytes: usize,
    max_batch: usize,
    min_kv_bytes: usize,
) -> (usize, usize) {
    if !enable_prefix_cache || num_gdn_layers == 0 || free_vram_after_base_bytes == 0 {
        return (0, 0);
    }
    let per_slot = num_gdn_layers.saturating_mul(conv_slot_bytes.saturating_add(ssm_slot_bytes));
    if per_slot == 0 {
        return (0, 0);
    }
    const MIN_BUDGET: usize = 384 * 1024 * 1024;
    const MAX_BUDGET: usize = 4 * 1024 * 1024 * 1024;
    let kv_safe_cap = free_vram_after_base_bytes / 4;
    let ctx_safe_cap = if min_kv_bytes > 0 {
        free_vram_after_base_bytes.saturating_sub(min_kv_bytes)
    } else {
        kv_safe_cap
    };
    let hard_cap = kv_safe_cap.min(ctx_safe_cap);
    let base_budget = (free_vram_after_base_bytes / 5)
        .clamp(MIN_BUDGET, MAX_BUDGET)
        .min(hard_cap);
    // On tight post-base VRAM (< 6 GiB, e.g. Flash-Next DF7 on 32 GiB), cap prefix snapshots
    // proportionally to `max_batch` (2x, min 8) so low-concurrency runs do not spend hundreds of
    // MiB on unused GDN snapshots while KV cache falls short of `max_batch * 128K` / `max_context`.
    const TIGHT_POST_BASE_BYTES: usize = 6 * 1024 * 1024 * 1024;
    let max_slots = if free_vram_after_base_bytes < TIGHT_POST_BASE_BYTES {
        max_batch.saturating_mul(2).clamp(8, 256)
    } else {
        max_batch.saturating_mul(6).clamp(64, 256)
    };
    let base_slots = (base_budget / per_slot).min(max_slots);
    let desired_warm = max_batch.saturating_add(2).min(max_slots);
    let max_safe_slots = (hard_cap / per_slot).min(max_slots);
    let slots = if base_slots < desired_warm && max_safe_slots > base_slots {
        desired_warm.min(max_safe_slots)
    } else {
        base_slots
    };
    let exact_bytes = slots.saturating_mul(per_slot);
    (slots, exact_bytes)
}

/// Convenience wrapper without an explicit `min_kv_bytes` floor (retains `>= 75%` for KV).
pub fn compute_dynamic_prefix_gdn_slots(
    enable_prefix_cache: bool,
    num_gdn_layers: usize,
    conv_slot_bytes: usize,
    ssm_slot_bytes: usize,
    free_vram_after_base_bytes: usize,
    max_batch: usize,
) -> (usize, usize) {
    compute_dynamic_prefix_gdn_slots_with_kv_floor(
        enable_prefix_cache,
        num_gdn_layers,
        conv_slot_bytes,
        ssm_slot_bytes,
        free_vram_after_base_bytes,
        max_batch,
        0,
    )
}

/// Returns true iff GDN layer dimensions support 3-in-1 fused verify replay (`gdn_verify_3in1`),
/// allowing physical GPU slots to be decoupled from speculative candidate logical slots.
/// `k1` is the widest round token count (1 base + drafts) this build must support.
#[inline]
pub const fn verify_replay_dims_eligible(
    num_layers: usize,
    k_head_dim: i32,
    v_head_dim: i32,
    conv_kernel: i32,
    v_heads_local: i32,
    spec_max_batch: usize,
    k1: usize,
) -> bool {
    num_layers > 0
        && k_head_dim == 128
        && v_head_dim == 128
        && conv_kernel == 4
        && k1 <= GDN_VERIFY_TMAX
        && spec_max_batch > 0
        && spec_max_batch * (v_heads_local as usize) <= 4096
}

/// Pure logical<->physical GDN slot allocator and zero-leak reclaimer.
///
/// Logical space exposed to the scheduler:
///   - `0..logical_usable`: active sequences + speculative candidate slots
///   - `logical_usable`: CUDA-Graph padded logical dummy slot
///   - `logical_usable + 1 .. logical_total`: dedicated prefix-cache snapshot slots
///
/// Physical GPU space allocated in `conv_state` / `ssm_state`:
///   - `0..phys_usable`: dynamically mapped active physical slots (`<= logical_usable`)
///   - `phys_usable`: physical CUDA-Graph padded dummy slot
///   - `phys_usable + 1 .. phys_total`: physical prefix-cache snapshot slots (1:1 offset)
#[derive(Debug, Clone)]
pub struct GdnSlotMapper {
    logical_usable: usize,
    phys_usable: usize,
    prefix_slots: usize,
    log_to_phys: Vec<i32>,
    phys_to_log: Vec<i32>,
    free_phys: Vec<i32>,
    phys_epoch: Vec<u64>,
    phys_seen_decode: Vec<bool>,
    epoch: u64,
}

impl GdnSlotMapper {
    pub fn new(logical_usable: usize, phys_usable: usize, prefix_slots: usize) -> Self {
        let phys_usable = if phys_usable == 0 {
            logical_usable
        } else {
            phys_usable.min(logical_usable)
        };
        let decoupled = phys_usable < logical_usable;
        let (log_to_phys, phys_to_log, free_phys) = if decoupled {
            (
                vec![-1i32; logical_usable],
                vec![-1i32; phys_usable],
                (0..phys_usable as i32).rev().collect(),
            )
        } else {
            (
                (0..logical_usable as i32).collect(),
                (0..phys_usable as i32).collect(),
                Vec::new(),
            )
        };
        Self {
            logical_usable,
            phys_usable,
            prefix_slots,
            log_to_phys,
            phys_to_log,
            free_phys,
            phys_epoch: vec![0u64; phys_usable],
            phys_seen_decode: vec![false; phys_usable],
            epoch: 0,
        }
    }

    #[inline]
    pub fn is_decoupled(&self) -> bool {
        self.phys_usable < self.logical_usable
    }

    #[inline]
    pub fn logical_usable(&self) -> usize {
        self.logical_usable
    }

    #[inline]
    pub fn logical_dummy(&self) -> i32 {
        self.logical_usable as i32
    }

    #[inline]
    pub fn phys_dummy(&self) -> i32 {
        self.phys_usable as i32
    }

    #[inline]
    pub fn logical_prefix_start(&self) -> i32 {
        (self.logical_usable + 1) as i32
    }

    #[inline]
    pub fn phys_prefix_start(&self) -> i32 {
        (self.phys_usable + 1) as i32
    }

    #[inline]
    pub fn logical_total(&self) -> usize {
        self.logical_usable + 1 + self.prefix_slots
    }

    #[inline]
    pub fn phys_total(&self) -> usize {
        self.phys_usable + 1 + self.prefix_slots
    }

    #[inline]
    pub fn free_phys_count(&self) -> usize {
        self.free_phys.len()
    }

    #[inline]
    pub fn active_phys_count(&self) -> usize {
        self.phys_to_log.iter().filter(|&&l| l >= 0).count()
    }

    #[inline]
    fn touch(&mut self, phys: i32, seen_decode: bool) {
        if phys >= 0 && (phys as usize) < self.phys_usable {
            self.epoch = self.epoch.wrapping_add(1);
            self.phys_epoch[phys as usize] = self.epoch;
            if seen_decode {
                self.phys_seen_decode[phys as usize] = true;
            }
        }
    }

    /// Read-only translation from logical slot (active, dummy, or prefix) to physical GPU slot.
    #[inline]
    pub fn translate(&self, log_slot: i32) -> i32 {
        if log_slot < 0 {
            return log_slot;
        }
        let lu = log_slot as usize;
        if lu < self.logical_usable {
            return self.log_to_phys[lu];
        }
        if lu == self.logical_usable {
            return self.phys_dummy();
        }
        if lu < self.logical_total() {
            return self.phys_prefix_start() + (log_slot - self.logical_prefix_start());
        }
        -1
    }

    /// Acquires (or reuses) a physical slot for a newly initialized logical active slot.
    pub fn acquire_or_reset(&mut self, log_slot: i32) -> i32 {
        if log_slot < 0 {
            return log_slot;
        }
        let lu = log_slot as usize;
        if lu == self.logical_usable {
            return self.phys_dummy();
        }
        if lu > self.logical_usable && lu < self.logical_total() {
            return self.phys_prefix_start() + (log_slot - self.logical_prefix_start());
        }
        if lu >= self.logical_usable {
            return -1;
        }
        let existing = self.log_to_phys[lu];
        if existing >= 0 {
            self.phys_seen_decode[existing as usize] = false;
            self.touch(existing, false);
            return existing;
        }
        let phys = if let Some(p) = self.free_phys.pop() {
            p
        } else {
            // Defensive LRU fallback for consecutive prefill-only waves (`max_tokens=1`) with no
            // intervening decode or MTP commit step. Prefer evicting never-decoded slots first.
            let mut victim: Option<usize> = None;
            let mut best_epoch = u64::MAX;
            for p in 0..self.phys_usable {
                if !self.phys_seen_decode[p] && self.phys_epoch[p] < best_epoch {
                    best_epoch = self.phys_epoch[p];
                    victim = Some(p);
                }
            }
            let p = victim.unwrap_or_else(|| {
                let mut oldest = 0usize;
                let mut oldest_ep = u64::MAX;
                for (i, &ep) in self.phys_epoch.iter().enumerate().take(self.phys_usable) {
                    if ep < oldest_ep {
                        oldest_ep = ep;
                        oldest = i;
                    }
                }
                warn!(
                    logical_slot = log_slot,
                    evicted_phys = oldest,
                    phys_usable = self.phys_usable,
                    "GDN physical slot pool saturated; recycling oldest mapped slot"
                );
                oldest
            });
            let old_log = self.phys_to_log[p];
            if old_log >= 0 && (old_log as usize) < self.logical_usable {
                self.log_to_phys[old_log as usize] = -1;
            }
            p as i32
        };
        self.log_to_phys[lu] = phys;
        self.phys_to_log[phys as usize] = log_slot;
        self.phys_seen_decode[phys as usize] = false;
        self.touch(phys, false);
        phys
    }

    /// Releases any physical slot currently owned by `log_slot` back into `free_phys`.
    pub fn release_logical(&mut self, log_slot: i32) -> Option<i32> {
        if !self.is_decoupled() || log_slot < 0 || (log_slot as usize) >= self.logical_usable {
            return None;
        }
        let lu = log_slot as usize;
        let phys = self.log_to_phys[lu];
        if phys < 0 {
            return None;
        }
        self.log_to_phys[lu] = -1;
        let pu = phys as usize;
        if pu < self.phys_usable && self.phys_to_log[pu] == log_slot {
            self.phys_to_log[pu] = -1;
            self.phys_seen_decode[pu] = false;
            self.free_phys.push(phys);
        }
        Some(phys)
    }

    /// Releases every active physical mapping (used when an abandoned MTP round finishes all seqs).
    pub fn release_all_active(&mut self) -> Vec<i32> {
        if !self.is_decoupled() {
            return Vec::new();
        }
        let mut freed = Vec::new();
        for p in 0..self.phys_usable {
            let log_s = self.phys_to_log[p];
            if log_s >= 0 {
                if (log_s as usize) < self.logical_usable {
                    self.log_to_phys[log_s as usize] = -1;
                }
                self.phys_to_log[p] = -1;
                self.phys_seen_decode[p] = false;
                self.free_phys.push(p as i32);
                freed.push(p as i32);
            }
        }
        freed
    }

    /// Reconciles active physical slots against a complete live-set snapshot (pure-decode or MTP).
    /// Any physical slot mapped to a logical slot absent from `live_log_slots` is immediately freed.
    pub fn retain_live_logical(&mut self, live_log_slots: &[i32]) -> Vec<i32> {
        if !self.is_decoupled() {
            return Vec::new();
        }
        let mut freed = Vec::new();
        for p in 0..self.phys_usable {
            let log_s = self.phys_to_log[p];
            if log_s < 0 {
                continue;
            }
            if live_log_slots.contains(&log_s) {
                self.touch(p as i32, true);
            } else {
                if (log_s as usize) < self.logical_usable {
                    self.log_to_phys[log_s as usize] = -1;
                }
                self.phys_to_log[p] = -1;
                self.phys_seen_decode[p] = false;
                self.free_phys.push(p as i32);
                freed.push(p as i32);
            }
        }
        freed
    }

    /// Transfers ownership of `old_log`'s physical slot to winning verify candidate `chosen_log`.
    /// Returns `(phys_slot, optional_evicted_stale_phys)` for pending-replay bookkeeping.
    pub fn transfer_verify_winner(&mut self, old_log: i32, chosen_log: i32) -> (i32, Option<i32>) {
        if old_log < 0 || (old_log as usize) >= self.logical_usable {
            return (-1, None);
        }
        let old_u = old_log as usize;
        let phys_s = self.log_to_phys[old_u];
        if phys_s < 0 {
            return (-1, None);
        }
        if chosen_log < 0 || (chosen_log as usize) >= self.logical_usable || chosen_log == old_log {
            self.touch(phys_s, true);
            return (phys_s, None);
        }
        let ch_u = chosen_log as usize;
        if self.is_decoupled() {
            let evicted = self.release_logical(chosen_log);
            self.log_to_phys[old_u] = -1;
            self.log_to_phys[ch_u] = phys_s;
            self.phys_to_log[phys_s as usize] = chosen_log;
            self.touch(phys_s, true);
            (phys_s, evicted)
        } else {
            let other_phys = self.log_to_phys[ch_u];
            self.log_to_phys.swap(old_u, ch_u);
            self.phys_to_log[phys_s as usize] = chosen_log;
            if other_phys >= 0 && (other_phys as usize) < self.phys_usable {
                self.phys_to_log[other_phys as usize] = old_log;
            }
            self.touch(phys_s, true);
            (phys_s, None)
        }
    }

    /// Verifies bijection invariants in debug builds & unit tests.
    pub fn assert_invariants(&self) -> Result<()> {
        let mut seen_phys = vec![false; self.phys_usable];
        for (l, &p) in self.log_to_phys.iter().enumerate() {
            if p >= 0 {
                let pu = p as usize;
                if pu >= self.phys_usable {
                    bail!("log_to_phys[{l}] = {p} out of range {}", self.phys_usable);
                }
                if seen_phys[pu] {
                    bail!("duplicate physical slot {p} mapped by logical slot {l}");
                }
                seen_phys[pu] = true;
                if self.phys_to_log[pu] != l as i32 {
                    bail!(
                        "reverse map mismatch: phys_to_log[{pu}] = {}, expected {l}",
                        self.phys_to_log[pu]
                    );
                }
            }
        }
        for &p in &self.free_phys {
            let pu = p as usize;
            if p < 0 || pu >= self.phys_usable {
                bail!("free_phys contains out-of-range slot {p}");
            }
            if seen_phys[pu] {
                bail!("physical slot {p} is both mapped and in free_phys");
            }
            seen_phys[pu] = true;
            if self.phys_to_log[pu] != -1 {
                bail!(
                    "free physical slot {p} still has phys_to_log={}",
                    self.phys_to_log[pu]
                );
            }
        }
        let missing = seen_phys.iter().filter(|&&v| !v).count();
        if missing != 0 {
            bail!(
                "leaked {missing} physical GDN slots (total={})",
                self.phys_usable
            );
        }
        Ok(())
    }
}

/// Pure CPU bookkeeping for 3-in-1 GDN speculative verify & deferred replay rounds.
/// Kept decoupled from GPU device buffers so round-lifecycle and reclamation invariants
/// can be verified directly in unit tests.
#[derive(Debug, Clone)]
pub struct GdnReplayTracker {
    pub enabled: bool,
    pub phys_pending_len: Vec<i32>,
    pub phys_replay_slot: Vec<i32>,
    pub phys_replay_side: Vec<u8>,
    pub last_round_state_slots: Vec<i32>,
    pub last_round_out_state_slots: Vec<i32>,
    pub last_round_replay_slots: Vec<i32>,
    pub last_round_write_sides: Vec<u8>,
    pub last_round_k1: usize,
}

impl GdnReplayTracker {
    pub fn new(enabled: bool, phys_total_slots: usize, max_batch: usize, k1: usize) -> Self {
        Self {
            enabled,
            phys_pending_len: vec![0i32; phys_total_slots],
            phys_replay_slot: vec![-1i32; phys_total_slots],
            phys_replay_side: vec![0u8; phys_total_slots],
            last_round_state_slots: Vec::with_capacity(max_batch),
            last_round_out_state_slots: Vec::with_capacity(max_batch * k1),
            last_round_replay_slots: Vec::with_capacity(max_batch),
            last_round_write_sides: Vec::with_capacity(max_batch),
            last_round_k1: k1,
        }
    }

    #[inline]
    pub fn clear_pending_for(&mut self, freed: &[i32]) {
        for &p in freed {
            if p >= 0 && (p as usize) < self.phys_pending_len.len() {
                self.phys_pending_len[p as usize] = 0;
            }
        }
    }

    #[inline]
    pub fn clear_phys_pending(&mut self, phys: i32) {
        if self.enabled && phys >= 0 && (phys as usize) < self.phys_pending_len.len() {
            self.phys_pending_len[phys as usize] = 0;
        }
    }

    #[inline]
    pub fn has_uncommitted_round(&self) -> bool {
        !self.last_round_state_slots.is_empty()
    }

    /// Reclaims physical slots from a prior MTP round whose `commit_verify_accept` was skipped
    /// because every participating sequence finished on that round (`any_alive == false`).
    pub fn reclaim_abandoned_verify_round(&mut self, mapper: &mut GdnSlotMapper) -> bool {
        if self.last_round_state_slots.is_empty() {
            return false;
        }
        // A verification batch is only a subset of resident requests. Never drop
        // mappings or deferred replays of parked decode or partial prefill rows.
        for &slot in &self.last_round_state_slots {
            if let Some(phys) = mapper.release_logical(slot)
                && let Some(pending) = self.phys_pending_len.get_mut(phys as usize)
            {
                *pending = 0;
            }
        }
        self.last_round_state_slots.clear();
        self.last_round_out_state_slots.clear();
        self.last_round_replay_slots.clear();
        self.last_round_write_sides.clear();
        true
    }

    /// Extracts and clears any pending deferred replays for `log_slots` as `(phys, rlen, rmap)`.
    pub fn take_pending_replays(
        &mut self,
        mapper: &GdnSlotMapper,
        log_slots: &[i32],
    ) -> Vec<(i32, i32, i32)> {
        let mut pending = Vec::new();
        if !self.enabled {
            return pending;
        }
        for &log_s in log_slots {
            let phys = mapper.translate(log_s);
            if phys < 0 || (phys as usize) >= self.phys_pending_len.len() {
                continue;
            }
            let rlen = self.phys_pending_len[phys as usize];
            if rlen > 0 {
                let rs = self.phys_replay_slot[phys as usize];
                let prev_side = self.phys_replay_side[phys as usize];
                let cur_side = prev_side ^ 1;
                pending.push((phys, rlen, (rs << 1) | (cur_side as i32)));
                self.phys_pending_len[phys as usize] = 0;
            }
        }
        pending
    }

    /// Prepares the per-round replay bookkeeping vectors before filling verify metadata.
    pub fn begin_verify_round(&mut self, k1: usize) {
        self.last_round_state_slots.clear();
        self.last_round_out_state_slots.clear();
        self.last_round_replay_slots.clear();
        self.last_round_write_sides.clear();
        self.last_round_k1 = k1;
    }

    /// Resolves `(phys_slot, replay_len, rmap)` for one active verify sequence and records it.
    pub fn prepare_verify_seq(
        &mut self,
        mapper: &mut GdnSlotMapper,
        log_s: i32,
        mtp_seq_slot: i32,
        out_slots: &[i32],
        use_gdn_replay: bool,
    ) -> (i32, i32, i32) {
        let usable_slots = mapper.logical_usable();
        if !use_gdn_replay || !self.enabled || log_s < 0 || (log_s as usize) >= usable_slots {
            return (mapper.translate(log_s), 0, -1);
        }
        if mapper.is_decoupled() {
            for &cand in out_slots {
                if cand != log_s
                    && let Some(freed_p) = mapper.release_logical(cand)
                    && (freed_p as usize) < self.phys_pending_len.len()
                {
                    self.phys_pending_len[freed_p as usize] = 0;
                }
            }
        }
        let phys_s = mapper.translate(log_s);
        let phys_s = if phys_s < 0 {
            mapper.acquire_or_reset(log_s)
        } else {
            phys_s
        };
        if phys_s >= 0 && (phys_s as usize) < self.phys_pending_len.len() {
            let rlen = self.phys_pending_len[phys_s as usize];
            let prev_side = self.phys_replay_side[phys_s as usize];
            let write_side = if rlen > 0 { prev_side ^ 1 } else { 0 };
            self.phys_pending_len[phys_s as usize] = 0;
            self.last_round_state_slots.push(log_s);
            self.last_round_out_state_slots.extend_from_slice(out_slots);
            self.last_round_replay_slots.push(mtp_seq_slot);
            self.last_round_write_sides.push(write_side);
            return (phys_s, rlen, (mtp_seq_slot << 1) | (write_side as i32));
        }
        (phys_s, 0, -1)
    }

    /// Updates logical->physical ownership and deferred replay queue after verify acceptance.
    pub fn commit_verify_accept(
        &mut self,
        mapper: &mut GdnSlotMapper,
        accept_indices: &[i32],
        mtp_seq_slots: &[i32],
        actual_b: usize,
        clear_after: bool,
    ) {
        if !self.enabled || self.last_round_state_slots.len() != actual_b {
            return;
        }
        let usable_slots = mapper.logical_usable();
        let r_k1 = self.last_round_k1;
        for b in 0..actual_b {
            let old_log = self.last_round_state_slots[b];
            let j = accept_indices
                .get(b)
                .copied()
                .unwrap_or(0)
                .clamp(0, (r_k1 as i32) - 1) as usize;
            let chosen_log = self.last_round_out_state_slots[b * r_k1 + j];
            let replay_slot = self.last_round_replay_slots[b];
            let write_side = self.last_round_write_sides[b];
            if old_log < 0 || (old_log as usize) >= usable_slots {
                continue;
            }
            let surviving = mtp_seq_slots.get(b).copied().unwrap_or(-1) >= 0;
            if surviving {
                let (phys_s, evicted) = mapper.transfer_verify_winner(old_log, chosen_log);
                if let Some(ep) = evicted
                    && (ep as usize) < self.phys_pending_len.len()
                {
                    self.phys_pending_len[ep as usize] = 0;
                }
                if phys_s >= 0 && (phys_s as usize) < self.phys_pending_len.len() {
                    self.phys_pending_len[phys_s as usize] = (j + 1) as i32;
                    self.phys_replay_slot[phys_s as usize] = replay_slot;
                    self.phys_replay_side[phys_s as usize] = write_side;
                }
            } else {
                let freed = mapper.release_logical(old_log);
                let phys_s = freed.unwrap_or_else(|| mapper.translate(old_log));
                if phys_s >= 0 && (phys_s as usize) < self.phys_pending_len.len() {
                    self.phys_pending_len[phys_s as usize] = 0;
                }
            }
        }

        if clear_after {
            self.last_round_state_slots.clear();
            self.last_round_out_state_slots.clear();
            self.last_round_replay_slots.clear();
            self.last_round_write_sides.clear();
        }
    }
}
