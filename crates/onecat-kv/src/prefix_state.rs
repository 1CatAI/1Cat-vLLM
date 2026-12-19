// onecat-loc-exempt: Cohesive HybridPrefixCache FlashStates cost model, session protection, and state-slot lifecycle
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Lossless Hybrid Prefix Cache for recurrent/SWA checkpoints
// (Qwen4, Qwen3.8-27B, Inkling2, DeepSeek-V4.1) synchronized with `UnifiedRadixCache`
// via FlashStates `state_cost`, Unit Eviction, and optional session soft-protection.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::block_pool::PagedKvPool;
pub use crate::prefix_policy::{
    CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixEntry, HybridStateKind, PrefixCacheStats, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};
use crate::prefix_policy::{boundary_len, prefill_cost_units};

/// Maximum active endpoint checkpoints soft-protected per explicit `session_id` before older
/// turns in the same session are demoted to `CheckpointTier::Superseded`.
const SESSION_SOFT_PROTECT_TURNS: usize = 2;

/// Synchronized prefix checkpoint manager for hybrid GDN/SConv and SWA architectures.
///
/// Maps `PagedKvPool` `UnifiedRadixCache` block hashes (`u64`) to exact state snapshots so
/// prefix hits restore BOTH paged KV blocks and recurrent/SWA state bit-for-bit.
pub struct HybridPrefixCache {
    free_gdn_slots: VecDeque<i32>,
    gdn_slot_capacity: usize,
    periodic_reserve: usize,
    default_periodic_reserve: usize,
    max_entries: usize,
    max_boundary_bytes: usize,
    boundary_bytes_used: usize,
    entries: HashMap<u64, HybridPrefixEntry>,
    policy: SparseCheckpointPolicy,
    eviction_policy: RadixEvictionPolicy,
    checkpoint_level: HybridCheckpointLevel,
    session_history: HashMap<u64, VecDeque<u64>>,
    detached_evictions: Vec<DetachedStateEviction>,
    tick: u64,
    aging_clock: f64,
    evictions: u64,
    hits: AtomicU64,
    misses: AtomicU64,
    matched_tokens: AtomicU64,
}

impl HybridPrefixCache {
    /// Creates a cache managing dedicated GDN snapshot slots `[slot_start .. slot_start + n)`.
    pub fn new_gdn(slot_start: i32, num_checkpoint_slots: usize) -> Self {
        Self::new(slot_start, num_checkpoint_slots, num_checkpoint_slots, 0)
    }

    /// Creates a cache managing compact CPU boundary states bounded by entries & RAM bytes (`0` = unbounded).
    pub fn new_compact(max_entries: usize, max_boundary_bytes: usize) -> Self {
        Self::new(0, 0, max_entries, max_boundary_bytes)
    }

    pub fn new(
        gdn_slot_start: i32,
        gdn_checkpoint_slots: usize,
        max_entries: usize,
        max_boundary_bytes: usize,
    ) -> Self {
        let free_gdn_slots = (0..gdn_checkpoint_slots)
            .map(|o| gdn_slot_start + o as i32)
            .collect();
        // Reserve ~12.5% of large production GDN snapshot pools (`cap >= 64`) for interior
        // `Periodic` checkpoints so active `Endpoint` traffic never starves mid-prompt fallback
        // checkpoints to zero, while small/tight pools (`cap < 64`, e.g. `cap=17` at C=16) keep
        // full `Endpoint` capacity (`RSI-0076` / `RSI-0081`).
        let periodic_reserve = if gdn_checkpoint_slots >= 64 {
            (gdn_checkpoint_slots / 8).clamp(4, 256)
        } else {
            0
        };
        Self {
            free_gdn_slots,
            gdn_slot_capacity: gdn_checkpoint_slots,
            periodic_reserve,
            default_periodic_reserve: periodic_reserve,
            max_entries,
            max_boundary_bytes,
            boundary_bytes_used: 0,
            entries: HashMap::new(),
            policy: SparseCheckpointPolicy::default(),
            eviction_policy: RadixEvictionPolicy::default(),
            checkpoint_level: HybridCheckpointLevel::default(),
            session_history: HashMap::new(),
            detached_evictions: Vec::new(),
            tick: 0,
            aging_clock: 0.0,
            evictions: 0,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            matched_tokens: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn policy(&self) -> SparseCheckpointPolicy {
        self.policy
    }
    #[inline]
    pub fn set_policy(&mut self, policy: SparseCheckpointPolicy) {
        self.policy = policy;
        if self.checkpoint_level == HybridCheckpointLevel::Minimal {
            self.policy.retention_interval_tokens = 0;
        }
    }

    #[inline]
    pub fn eviction_policy(&self) -> RadixEvictionPolicy {
        self.eviction_policy
    }
    #[inline]
    pub fn set_eviction_policy(&mut self, policy: RadixEvictionPolicy) {
        self.eviction_policy = policy;
    }

    #[inline]
    pub fn checkpoint_level(&self) -> HybridCheckpointLevel {
        self.checkpoint_level
    }
    pub fn set_checkpoint_level(&mut self, level: HybridCheckpointLevel) {
        self.checkpoint_level = level;
        match level {
            HybridCheckpointLevel::Minimal => {
                self.periodic_reserve = 0;
                self.policy.retention_interval_tokens = 0;
            }
            HybridCheckpointLevel::ForkEndpoint | HybridCheckpointLevel::Chunked => {
                self.periodic_reserve = self.default_periodic_reserve;
            }
        }
    }

    /// Drains state checkpoints evicted by slot/memory pressure since the previous drain so
    /// `PagedKvPool` can immediately execute FlashStates Unit Eviction on their exclusive KV tail.
    pub fn drain_detached_evictions(&mut self) -> Vec<DetachedStateEviction> {
        std::mem::take(&mut self.detached_evictions)
    }

    /// Neutral state-slot capacity alias (`prefix_state_slots`).
    #[inline]
    pub fn state_slot_capacity(&self) -> usize {
        self.gdn_slot_capacity
    }

    /// Neutral free state-slot count alias.
    #[inline]
    pub fn free_state_slots(&self) -> usize {
        self.free_gdn_slots.len()
    }

    /// Neutral state-slot recycler alias.
    #[inline]
    pub fn recycle_state_slot(&mut self, slot: i32) {
        self.push_free_gdn_slot(slot);
    }

    /// Returns a structured snapshot of state-checkpoint tier occupancy and active policies.
    pub fn tier_metrics(&self) -> HybridCacheTierMetrics {
        let (mut endpoints, mut forks, mut periodic, mut superseded) = (0, 0, 0, 0);
        for e in self.entries.values() {
            match e.tier {
                CheckpointTier::Endpoint => endpoints += 1,
                CheckpointTier::Periodic => periodic += 1,
                CheckpointTier::Superseded => superseded += 1,
            }
            if e.is_fork {
                forks += 1;
            }
        }
        HybridCacheTierMetrics {
            capacity: self.gdn_slot_capacity,
            free_slots: self.free_gdn_slots.len(),
            endpoint_count: endpoints,
            fork_count: forks,
            periodic_count: periodic,
            superseded_count: superseded,
            periodic_reserve: self.periodic_reserve,
            evictions: self.evictions,
            eviction_policy: self.eviction_policy,
            checkpoint_level: self.checkpoint_level,
        }
    }

    /// Associates `block_hash` with logical `session_id` (SGLang `--enable-session-radix-cache`
    /// semantics): keeps up to the newest 2 active endpoint turns per session protected and
    /// demotes older non-fork unpinned turns in the same session to `CheckpointTier::Superseded`.
    pub fn record_session_checkpoint(&mut self, session_id: u64, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.session_id = Some(session_id);
        } else {
            return;
        }
        let clock = self.aging_clock;
        let hist = self.session_history.entry(session_id).or_default();
        hist.retain(|&h| h != block_hash && self.entries.contains_key(&h));
        hist.push_back(block_hash);
        while hist.len() > SESSION_SOFT_PROTECT_TURNS {
            let Some(old_hash) = hist.pop_front() else {
                break;
            };
            if self.checkpoint_level != HybridCheckpointLevel::Chunked
                && let Some(old) = self.entries.get_mut(&old_hash)
                && !old.is_fork
                && old.ref_count == 0
                && old.tier == CheckpointTier::Endpoint
            {
                old.tier = CheckpointTier::Superseded;
                old.cost_priority = clock;
            }
        }
    }

    /// Plans sparse recurrent-state checkpoint token offsets strictly within `(cached_tokens, prompt_len)`.
    pub fn plan_checkpoint_boundaries(
        &self,
        prompt_len: usize,
        block_size: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> Vec<usize> {
        self.policy
            .plan_boundaries(prompt_len, block_size, cached_tokens, split_boundaries)
    }

    #[inline]
    pub fn gdn_slot_capacity(&self) -> usize {
        self.gdn_slot_capacity
    }
    #[inline]
    pub fn free_gdn_slots(&self) -> usize {
        self.free_gdn_slots.len()
    }
    #[inline]
    pub fn boundary_bytes_used(&self) -> usize {
        self.boundary_bytes_used
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    pub fn contains(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }
    #[inline]
    pub fn get(&self, block_hash: u64) -> Option<&HybridPrefixEntry> {
        self.entries.get(&block_hash)
    }

    #[inline]
    pub fn endpoint_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Endpoint)
            .count()
    }
    #[inline]
    pub fn periodic_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Periodic)
            .count()
    }
    #[inline]
    pub fn superseded_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.tier == CheckpointTier::Superseded)
            .count()
    }
    #[inline]
    pub fn fork_count(&self) -> usize {
        self.entries.values().filter(|e| e.is_fork).count()
    }
    #[inline]
    pub fn periodic_reserve(&self) -> usize {
        self.periodic_reserve
    }
    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Allocates a free GDN checkpoint slot for an `Endpoint` checkpoint, reclaiming `Superseded`
    /// linear-parent turns first, then `Periodic` overflow above the reserve floor, then lowest
    /// `state_cost` unpinned `Endpoint` entries.
    pub fn alloc_checkpoint_slot(&mut self) -> Option<i32> {
        self.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
    }

    /// Allocates a free GDN checkpoint slot with SGLang FlashStates tier + `state_cost` eviction:
    /// 1. Free slot;
    /// 2. Lowest-cost unpinned `Superseded` linear-parent turn (always reclaimed first);
    /// 3. For `Endpoint`: lowest-cost unpinned `Periodic` above `periodic_reserve`, then lowest-cost
    ///    unpinned `Endpoint`, falling back to any unpinned `Periodic` only if all `Endpoint`s are pinned;
    /// 4. For `Periodic`: lowest-cost unpinned `Periodic` (when at/above reserve or reserve == 0),
    ///    or lowest-cost unpinned non-fork `Endpoint` when below `periodic_reserve` so mid-prompt
    ///    checkpoints are never permanently starved to zero in production pools.
    pub fn alloc_checkpoint_slot_with_tier(&mut self, tier: CheckpointTier) -> Option<i32> {
        if let Some(slot) = self.free_gdn_slots.pop_front() {
            return Some(slot);
        }
        if self
            .evict_one_by_cost(|_, e| {
                e.tier == CheckpointTier::Superseded
                    && matches!(e.state, HybridStateKind::GdnSlot(_))
            })
            .is_some()
        {
            return self.free_gdn_slots.pop_front();
        }
        let cur_periodic = self.periodic_count();
        match tier {
            CheckpointTier::Endpoint => {
                if cur_periodic > self.periodic_reserve
                    && self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::GdnSlot(_))
                        })
                        .is_some()
                {
                    return self.free_gdn_slots.pop_front();
                }
                if self
                    .evict_one_by_cost(|_, e| {
                        e.tier == CheckpointTier::Endpoint
                            && matches!(e.state, HybridStateKind::GdnSlot(_))
                    })
                    .is_some()
                {
                    return self.free_gdn_slots.pop_front();
                }
                // Fallback when all Endpoint entries are actively pinned: reclaim any unpinned slot.
                self.evict_one_by_cost(|_, e| matches!(e.state, HybridStateKind::GdnSlot(_)))?;
                self.free_gdn_slots.pop_front()
            }
            CheckpointTier::Periodic => {
                if (cur_periodic >= self.periodic_reserve || self.periodic_reserve == 0)
                    && self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::GdnSlot(_))
                        })
                        .is_some()
                {
                    return self.free_gdn_slots.pop_front();
                }
                if self.periodic_reserve > 0 && cur_periodic < self.periodic_reserve {
                    if self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Endpoint
                                && !e.is_fork
                                && matches!(e.state, HybridStateKind::GdnSlot(_))
                        })
                        .is_some()
                    {
                        return self.free_gdn_slots.pop_front();
                    }
                    if self
                        .evict_one_by_cost(|_, e| {
                            e.tier == CheckpointTier::Periodic
                                && matches!(e.state, HybridStateKind::GdnSlot(_))
                        })
                        .is_some()
                    {
                        return self.free_gdn_slots.pop_front();
                    }
                }
                None
            }
            CheckpointTier::Superseded => None,
        }
    }

    /// Returns an unused GDN checkpoint slot back to the checkpoint free-list.
    pub fn recycle_gdn_slot(&mut self, slot: i32) {
        self.push_free_gdn_slot(slot);
    }

    /// Pins a cached checkpoint so LRU eviction will not reclaim it while in flight.
    pub fn pin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_add(1);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// Releases one pin reference on a cached checkpoint.
    pub fn unpin(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.ref_count = e.ref_count.saturating_sub(1);
            e.lru_tick = t;
            true
        } else {
            false
        }
    }

    /// Refreshes LRU recency and `state_cost` priority for `block_hash` without modifying `ref_count`.
    pub fn touch(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.lru_tick = t;
            e.cost_priority = if e.tier == CheckpointTier::Superseded {
                clock
            } else {
                clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count)
            };
            true
        } else {
            false
        }
    }

    /// Promotes an existing checkpoint to a shared-prefix fork point (`is_fork = true`,
    /// `CheckpointTier::Endpoint`) so multi-session shared prompts are protected from demotion.
    pub fn mark_fork(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.is_fork = true;
            e.tier = CheckpointTier::Endpoint;
            e.lru_tick = t;
            e.hit_count = e.hit_count.saturating_add(1);
            e.cost_priority = clock + prefill_cost_units(e.rebuild_tokens, true, e.hit_count);
            true
        } else {
            false
        }
    }

    /// Records that `child_hash` extended `parent_hash` along a multi-turn continuation
    /// (SGLang `--hybrid-cache-checkpoints-level 2` / Issue #20144 semantics):
    /// - First linear extension of a non-fork unpinned `Endpoint` demotes `parent_hash` to
    ///   `CheckpointTier::Superseded` (reclaimed first under pressure, kept warm for retries).
    /// - A second distinct child or a concurrent sibling pin (`ref_count > 0`) proves
    ///   `parent_hash` is a shared branch point, promoting it to `is_fork = true` + `Endpoint`.
    pub fn mark_parent_extended(&mut self, parent_hash: u64, child_hash: u64) {
        if parent_hash == child_hash {
            return;
        }
        let t = self.next_tick();
        let clock = self.aging_clock;
        if let Some(parent) = self.entries.get_mut(&parent_hash) {
            match parent.last_child_hash {
                None => {
                    parent.last_child_hash = Some(child_hash);
                    if self.checkpoint_level != HybridCheckpointLevel::Chunked
                        && !parent.is_fork
                        && parent.ref_count == 0
                        && parent.tier == CheckpointTier::Endpoint
                    {
                        parent.tier = CheckpointTier::Superseded;
                        parent.cost_priority = clock;
                    } else if parent.ref_count > 0 {
                        parent.is_fork = true;
                        parent.tier = CheckpointTier::Endpoint;
                        parent.lru_tick = t;
                        parent.hit_count = parent.hit_count.saturating_add(1);
                        parent.cost_priority = clock
                            + prefill_cost_units(parent.rebuild_tokens, true, parent.hit_count);
                    }
                }
                Some(prev_child) if prev_child != child_hash => {
                    parent.is_fork = true;
                    parent.tier = CheckpointTier::Endpoint;
                    parent.lru_tick = t;
                    parent.hit_count = parent.hit_count.saturating_add(1);
                    parent.cost_priority =
                        clock + prefill_cost_units(parent.rebuild_tokens, true, parent.hit_count);
                }
                Some(_) => {}
            }
        }
    }

    /// O(`entries.len()`) refresh of all resident `Periodic` and `is_fork` ancestors strictly
    /// before `matched_blocks`, keeping both shared system-prompt split boundaries (arbitrary
    /// block offsets like `432`, `736`, `1936`) and mid-prompt periodic checkpoints hot even at
    /// 1M context, without refreshing obsolete `Superseded` linear-turn snapshots.
    pub fn touch_resident_ancestors_fast(
        &mut self,
        resident: &[u64],
        matched_blocks: usize,
        block_size: usize,
    ) {
        if self.entries.is_empty() || block_size == 0 || matched_blocks <= 1 {
            return;
        }
        let limit = matched_blocks.min(resident.len()).saturating_sub(1);
        let t = self.next_tick();
        let clock = self.aging_clock;
        for (&hash, entry) in &mut self.entries {
            if entry.tier == CheckpointTier::Superseded {
                continue;
            }
            if entry.token_count == 0 || !entry.token_count.is_multiple_of(block_size) {
                continue;
            }
            let blk = entry.token_count / block_size;
            if blk >= 1 && blk <= limit && resident[blk - 1] == hash {
                entry.lru_tick = t;
                if entry.is_fork {
                    entry.hit_count = entry.hit_count.saturating_add(1);
                }
                entry.cost_priority = clock
                    + prefill_cost_units(entry.rebuild_tokens, entry.is_fork, entry.hit_count);
            }
        }
    }

    /// Finds the longest prefix in `block_hashes` (contiguous resident KV hashes, e.g. from
    /// [`PagedKvPool::peek_prefix_hashes`]) that has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix(
        &self,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        for matched_blocks in (1..=block_hashes.len()).rev() {
            if let Some(entry) = self.entries.get(&block_hashes[matched_blocks - 1]) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.matched_tokens
                    .fetch_add(entry.token_count as u64, Ordering::Relaxed);
                return Some((matched_blocks, entry));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Finds the longest contiguous prefix whose KV blocks are ALL resident in `kv_pool`
    /// AND whose terminal block has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix_with_pool(
        &self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        self.lookup_longest_prefix(&block_hashes[..resident_len])
    }

    /// Mutable variant of [`Self::lookup_longest_prefix_with_pool`] that also refreshes
    /// `lru_tick`, `hit_count`, and FlashStates `cost_priority`. Uses O(`entries.len()`) direct
    /// probing when `resident_len` exceeds `2 * entries.len()` (sub-2 us even at 1M context).
    pub fn lookup_longest_prefix_mut(
        &mut self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        let bs = kv_pool.block_size();
        let found = if bs > 0 && resident_len > self.entries.len().saturating_mul(2) {
            let mut best: Option<(usize, u64)> = None;
            let mut all_aligned = true;
            for (&h, e) in &self.entries {
                if e.token_count == 0 || !e.token_count.is_multiple_of(bs) {
                    all_aligned = false;
                    break;
                }
                let m = e.token_count / bs;
                if m >= 1
                    && m <= resident_len
                    && block_hashes[m - 1] == h
                    && best.is_none_or(|(bm, _)| m > bm)
                {
                    best = Some((m, h));
                }
            }
            if all_aligned {
                best
            } else {
                (1..=resident_len).rev().find_map(|m| {
                    self.entries
                        .contains_key(&block_hashes[m - 1])
                        .then_some((m, block_hashes[m - 1]))
                })
            }
        } else {
            (1..=resident_len).rev().find_map(|m| {
                self.entries
                    .contains_key(&block_hashes[m - 1])
                    .then_some((m, block_hashes[m - 1]))
            })
        };
        let Some((matched_blocks, h)) = found else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let t = self.next_tick();
        let clock = self.aging_clock;
        let tok_count = {
            let e = self.entries.get_mut(&h)?;
            e.lru_tick = t;
            e.hit_count = e.hit_count.saturating_add(1);
            // Concurrent hit while already pinned proves a shared branch point!
            if e.ref_count > 0 {
                e.is_fork = true;
                e.tier = CheckpointTier::Endpoint;
            } else if e.tier == CheckpointTier::Superseded {
                // Retried historical turn: restore active Endpoint status so retries stay warm.
                e.tier = CheckpointTier::Endpoint;
            }
            e.cost_priority = clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count);
            e.token_count as u64
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.matched_tokens.fetch_add(tok_count, Ordering::Relaxed);
        Some((matched_blocks, self.entries.get(&h)?))
    }

    /// Inserts or replaces a hybrid checkpoint anchored at `block_hash` with `Endpoint` tier.
    pub fn insert_checkpoint(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
    ) -> Vec<HybridStateKind> {
        self.insert_checkpoint_with_tier(block_hash, token_count, state, CheckpointTier::Endpoint)
    }

    /// Inserts or replaces a hybrid checkpoint anchored at `block_hash` with explicit priority
    /// `tier`.
    pub fn insert_checkpoint_with_tier(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
        tier: CheckpointTier,
    ) -> Vec<HybridStateKind> {
        self.insert_checkpoint_with_meta(block_hash, token_count, state, tier, false, token_count)
    }

    /// Inserts or replaces a hybrid checkpoint with full SGLang FlashStates metadata (`is_fork`
    /// protection for shared-prefix split boundaries and `rebuild_tokens` for `state_cost` ranking).
    pub fn insert_checkpoint_with_meta(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
        tier: CheckpointTier,
        is_fork: bool,
        rebuild_tokens: usize,
    ) -> Vec<HybridStateKind> {
        if let HybridStateKind::GdnSlot(slot) = state
            && let Some(pos) = self.free_gdn_slots.iter().position(|&s| s == slot)
        {
            self.free_gdn_slots.remove(pos);
        }
        let new_bytes = boundary_len(&state);
        if self.max_entries == 0
            || (self.max_boundary_bytes > 0 && new_bytes > self.max_boundary_bytes)
        {
            self.recycle_if_gdn(&state);
            return Vec::new();
        }

        let effective_rebuild = rebuild_tokens.max(token_count.min(16));
        let mut evicted = Vec::new();
        if let Some((old_bytes, pinned)) = self
            .entries
            .get(&block_hash)
            .map(|e| (boundary_len(&e.state), e.ref_count > 0))
        {
            if pinned {
                let t = self.next_tick();
                let clock = self.aging_clock;
                let same = if let Some(e) = self.entries.get_mut(&block_hash) {
                    e.token_count = token_count;
                    e.lru_tick = t;
                    if is_fork {
                        e.is_fork = true;
                    }
                    if tier == CheckpointTier::Endpoint || e.is_fork {
                        e.tier = CheckpointTier::Endpoint;
                    }
                    e.rebuild_tokens = e.rebuild_tokens.max(effective_rebuild);
                    e.cost_priority = if e.tier == CheckpointTier::Superseded {
                        clock
                    } else {
                        clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count)
                    };
                    matches!(
                        (&e.state, &state),
                        (HybridStateKind::GdnSlot(a), HybridStateKind::GdnSlot(b)) if a == b
                    )
                } else {
                    false
                };
                if !same {
                    self.recycle_if_gdn(&state);
                }
                return evicted;
            }
            if !self.ensure_boundary_budget(
                new_bytes.saturating_sub(old_bytes),
                Some(block_hash),
                &mut evicted,
            ) {
                self.recycle_if_gdn(&state);
                return evicted;
            }
            let t = self.next_tick();
            let clock = self.aging_clock;
            let replaced = if let Some(e) = self.entries.get_mut(&block_hash) {
                let new_slot = match &state {
                    HybridStateKind::GdnSlot(s) => Some(*s),
                    _ => None,
                };
                let old = std::mem::replace(&mut e.state, state);
                e.token_count = token_count;
                e.lru_tick = t;
                if is_fork {
                    e.is_fork = true;
                }
                if tier == CheckpointTier::Endpoint || e.is_fork {
                    e.tier = CheckpointTier::Endpoint;
                }
                e.rebuild_tokens = e.rebuild_tokens.max(effective_rebuild);
                e.cost_priority = if e.tier == CheckpointTier::Superseded {
                    clock
                } else {
                    clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count)
                };
                let same = matches!(
                    (&old, new_slot),
                    (HybridStateKind::GdnSlot(a), Some(b)) if *a == b
                );
                Ok((old, same))
            } else {
                Err(state)
            };
            let (old_state, same_slot) = match replaced {
                Ok(pair) => pair,
                Err(state) => {
                    self.recycle_if_gdn(&state);
                    return evicted;
                }
            };
            self.boundary_bytes_used =
                self.boundary_bytes_used.saturating_sub(old_bytes) + new_bytes;
            if !same_slot {
                self.recycle_if_gdn(&old_state);
                evicted.push(old_state);
            }
            return evicted;
        }

        while self.entries.len() >= self.max_entries {
            let cur_periodic = self.periodic_count();
            let victim = self
                .evict_one_by_cost(|_, e| e.tier == CheckpointTier::Superseded)
                .or_else(|| {
                    (cur_periodic > self.periodic_reserve || tier == CheckpointTier::Periodic)
                        .then(|| self.evict_one_by_cost(|_, e| e.tier == CheckpointTier::Periodic))
                        .flatten()
                })
                .or_else(|| {
                    (tier == CheckpointTier::Endpoint)
                        .then(|| self.evict_one_by_cost(|_, _| true))
                        .flatten()
                })
                .or_else(|| {
                    (tier == CheckpointTier::Periodic
                        && self.periodic_reserve > 0
                        && cur_periodic < self.periodic_reserve)
                        .then(|| {
                            self.evict_one_by_cost(|_, e| {
                                e.tier == CheckpointTier::Endpoint && !e.is_fork
                            })
                        })
                        .flatten()
                });
            match victim {
                Some(st) => evicted.push(st),
                None => {
                    self.recycle_if_gdn(&state);
                    return evicted;
                }
            }
        }
        if !self.ensure_boundary_budget(new_bytes, None, &mut evicted) {
            self.recycle_if_gdn(&state);
            return evicted;
        }

        let t = self.next_tick();
        let eff_tier = if is_fork {
            CheckpointTier::Endpoint
        } else {
            tier
        };
        let cost_priority = if eff_tier == CheckpointTier::Superseded {
            self.aging_clock
        } else {
            self.aging_clock + prefill_cost_units(effective_rebuild, is_fork, 1)
        };
        self.boundary_bytes_used += new_bytes;
        self.entries.insert(
            block_hash,
            HybridPrefixEntry {
                state,
                token_count,
                lru_tick: t,
                ref_count: 0,
                tier: eff_tier,
                is_fork,
                hit_count: 1,
                rebuild_tokens: effective_rebuild,
                cost_priority,
                last_child_hash: None,
                session_id: None,
            },
        );
        evicted
    }

    /// Invalidates a checkpoint when `PagedKvPool` evicts its physical block, recycling any `GdnSlot`.
    pub fn invalidate_hash(&mut self, block_hash: u64) -> Option<HybridPrefixEntry> {
        let removed = self.entries.remove(&block_hash)?;
        if let Some(sid) = removed.session_id
            && let Some(hist) = self.session_history.get_mut(&sid)
        {
            hist.retain(|&h| h != block_hash);
            if hist.is_empty() {
                self.session_history.remove(&sid);
            }
        }
        match &removed.state {
            HybridStateKind::GdnSlot(slot) => self.push_free_gdn_slot(*slot),
            HybridStateKind::CompactBoundary(bytes) => {
                self.boundary_bytes_used = self.boundary_bytes_used.saturating_sub(bytes.len());
            }
        }
        Some(removed)
    }

    /// Drains all block hashes evicted by `kv_pool` and invalidates matching hybrid checkpoints.
    pub fn sync_evictions(&mut self, kv_pool: &mut PagedKvPool) -> usize {
        let mut invalidated = 0usize;
        for h in kv_pool.take_evicted_hashes() {
            if self.invalidate_hash(h).is_some() {
                invalidated += 1;
            }
        }
        invalidated
    }

    /// Removes any checkpoints whose KV block hash is no longer resident in `kv_pool`.
    pub fn prune_missing_from_pool(&mut self, kv_pool: &PagedKvPool) -> usize {
        let stale: Vec<u64> = self
            .entries
            .keys()
            .copied()
            .filter(|&h| !kv_pool.contains_prefix_hash(h))
            .collect();
        let n = stale.len();
        for h in stale {
            self.invalidate_hash(h);
        }
        n
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            cached_blocks: self.entries.len(),
            matched_tokens: self.matched_tokens.load(Ordering::Relaxed),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn push_free_gdn_slot(&mut self, slot: i32) {
        if !self.free_gdn_slots.contains(&slot) {
            self.free_gdn_slots.push_back(slot);
        }
    }

    fn recycle_if_gdn(&mut self, state: &HybridStateKind) {
        if let HybridStateKind::GdnSlot(slot) = *state {
            self.push_free_gdn_slot(slot);
        }
    }

    fn ensure_boundary_budget(
        &mut self,
        additional_bytes: usize,
        exclude_hash: Option<u64>,
        evicted: &mut Vec<HybridStateKind>,
    ) -> bool {
        if self.max_boundary_bytes == 0 || additional_bytes == 0 {
            return true;
        }
        while self.boundary_bytes_used + additional_bytes > self.max_boundary_bytes {
            match self.evict_one_by_cost(|k, e| {
                Some(k) != exclude_hash && matches!(e.state, HybridStateKind::CompactBoundary(_))
            }) {
                Some(st) => evicted.push(st),
                None => return false,
            }
        }
        true
    }

    fn evict_one_by_cost<F: Fn(u64, &HybridPrefixEntry) -> bool>(
        &mut self,
        pred: F,
    ) -> Option<HybridStateKind> {
        let (victim, victim_prio) = match self.eviction_policy {
            RadixEvictionPolicy::Lru => self
                .entries
                .iter()
                .filter(|&(&k, e)| e.ref_count == 0 && pred(k, e))
                .min_by_key(|(_, e)| e.lru_tick)
                .map(|(&k, e)| (k, e.cost_priority))?,
            RadixEvictionPolicy::StateCost => self
                .entries
                .iter()
                .filter(|&(&k, e)| e.ref_count == 0 && pred(k, e))
                .min_by(|(_, a), (_, b)| {
                    a.cost_priority
                        .total_cmp(&b.cost_priority)
                        .then_with(|| a.lru_tick.cmp(&b.lru_tick))
                })
                .map(|(&k, e)| (k, e.cost_priority))?,
        };
        if self.eviction_policy == RadixEvictionPolicy::StateCost && victim_prio.is_finite() {
            self.aging_clock = self.aging_clock.max(victim_prio);
        }
        self.evictions = self.evictions.saturating_add(1);
        let removed = self.invalidate_hash(victim)?;
        self.detached_evictions.push(DetachedStateEviction {
            block_hash: victim,
            state: removed.state.clone(),
        });
        Some(removed.state)
    }
}

#[cfg(test)]
#[path = "prefix_state_tests.rs"]
mod tests;
