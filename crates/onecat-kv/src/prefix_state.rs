// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Lossless Hybrid Prefix Cache for GDN recurrent checkpoints
// (Qwen4, Qwen3.8-27B) and compact CPU boundary snapshots (DeepSeek-V4.1 C2 + Engram),
// synchronized with `PagedKvPool` block hashes and LRU eviction.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::block_pool::PagedKvPool;

/// Cached non-KV hybrid state anchored at the end of a full KV prefix block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HybridStateKind {
    /// Dedicated checkpoint snapshot slot in the GPU GDN state pool (disjoint from active slots).
    GdnSlot(i32),
    /// Compact serialized CPU boundary state (DeepSeek-V4.1 `<= 128`-token C2 + Engram history).
    CompactBoundary(Vec<u8>),
}

/// Eviction priority tier for cached hybrid checkpoints (`RSI-0076`).
///
/// Terminal replay endpoints and shared-prefix split boundaries (`Endpoint`) are protected
/// from eviction by interior periodic mid-prompt checkpoints (`Periodic`), and `Endpoint`
/// allocations reclaim LRU `Periodic` slots before evicting any existing `Endpoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointTier {
    Endpoint,
    Periodic,
}

/// Metadata and payload for one cached hybrid prefix checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridPrefixEntry {
    pub state: HybridStateKind,
    pub token_count: usize,
    pub lru_tick: u64,
    pub ref_count: u32,
    pub tier: CheckpointTier,
}

/// Telemetry snapshot for [`HybridPrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_blocks: usize,
    pub matched_tokens: u64,
}

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Sparse recurrent-state checkpoint retention policy absorbed from V1 SM70 Flash-Next
/// (`sm70_flash_next_prefix_prefill.md` & `sm70_mamba_state_grid_decoupling.md`).
///
/// Decouples recurrent-state snapshots (GDN / QSA / PLE / DeepSeek-V4.1 boundary) from
/// per-16-token KV blocks so long prefills keep full `prefill_chunk` GEMM efficiency and
/// snapshot ONLY at:
/// 1. Detected shared-prefix RadixTree split boundaries,
/// 2. End-of-prompt replay boundaries (`((prompt_len - 1) / block_size) * block_size`), and
/// 3. Optional periodic retention intervals (`retention_interval_tokens > 0`, aligned to a
///    multiple of `block_size` per the V1 `grid % block_size == 0` invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCheckpointPolicy {
    /// Periodic checkpoint interval in tokens (`0` = disabled, retaining only split + replay).
    pub retention_interval_tokens: usize,
    /// Snapshot at detected shared-prefix RadixTree junction/split boundaries.
    pub retain_split_boundaries: bool,
    /// Snapshot at the end-of-prompt replay boundary (`last_full_block`) for repeat hits.
    pub retain_replay_boundary: bool,
}

impl Default for SparseCheckpointPolicy {
    fn default() -> Self {
        Self::sparse_default()
    }
}

impl SparseCheckpointPolicy {
    pub const fn sparse_default() -> Self {
        Self {
            retention_interval_tokens: 0,
            retain_split_boundaries: true,
            retain_replay_boundary: true,
        }
    }

    pub const fn with_retention_interval(mut self, interval_tokens: usize) -> Self {
        self.retention_interval_tokens = interval_tokens;
        self
    }

    /// Computes sorted, deduplicated token offsets strictly inside `(cached_tokens, prompt_len)`
    /// where a recurrent-state checkpoint should be materialized.
    pub fn plan_boundaries(
        &self,
        prompt_len: usize,
        block_size: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> Vec<usize> {
        if block_size == 0 || prompt_len <= block_size {
            return Vec::new();
        }
        let replay = ((prompt_len - 1) / block_size) * block_size;
        let mut targets = Vec::new();

        if self.retain_split_boundaries {
            // Require >= 2 blocks past `cached_tokens` so 1-block RadixTree leaf stubs (e.g. a
            // 16-token template header or a prior turn's 1-block completion past `replay`) never
            // chop prefill into a decode-path M=16 step or burn an extra GDN endpoint slot.
            let min_split_offset = cached_tokens.saturating_add(block_size.saturating_mul(2));
            for &b in split_boundaries {
                if b >= min_split_offset && b <= replay && b.is_multiple_of(block_size) {
                    targets.push(b);
                }
            }
        }
        if self.retain_replay_boundary && replay > cached_tokens && replay > 0 {
            targets.push(replay);
        }
        if self.retention_interval_tokens > 0 {
            // Enforce V1 grid alignment invariant (`grid % block_size == 0`).
            let grid = (self.retention_interval_tokens / block_size).max(1) * block_size;
            let mut pos = ((cached_tokens / grid) + 1) * grid;
            while pos <= replay {
                targets.push(pos);
                pos += grid;
            }
        }
        targets.sort_unstable();
        targets.dedup();
        targets
    }
}

/// Synchronized prefix checkpoint manager for hybrid GDN and C2+Engram architectures.
///
/// Maps `PagedKvPool` RadixTree block hashes (`u64`) to exact hybrid state snapshots so
/// prefix hits restore BOTH paged KV blocks and recurrent/boundary state bit-for-bit.
pub struct HybridPrefixCache {
    free_gdn_slots: VecDeque<i32>,
    gdn_slot_capacity: usize,
    max_entries: usize,
    max_boundary_bytes: usize,
    boundary_bytes_used: usize,
    entries: HashMap<u64, HybridPrefixEntry>,
    policy: SparseCheckpointPolicy,
    tick: u64,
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
        Self {
            free_gdn_slots,
            gdn_slot_capacity: gdn_checkpoint_slots,
            max_entries,
            max_boundary_bytes,
            boundary_bytes_used: 0,
            entries: HashMap::new(),
            policy: SparseCheckpointPolicy::default(),
            tick: 0,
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

    /// Allocates a free GDN checkpoint slot for an `Endpoint` checkpoint, evicting LRU
    /// `Periodic` checkpoints first before falling back to LRU `Endpoint` eviction.
    pub fn alloc_checkpoint_slot(&mut self) -> Option<i32> {
        self.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
    }

    /// Allocates a free GDN checkpoint slot with tier-aware eviction priority:
    /// - `Endpoint`: uses free slots, then evicts LRU unpinned `Periodic` GDN slots above
    ///   [`Self::periodic_reserve`], then LRU unpinned `Endpoint` GDN slots, then any unpinned one.
    /// - `Periodic`: uses free slots, or evicts an older unpinned `Periodic` GDN slot; it evicts an
    ///   LRU `Endpoint` only while fewer than `periodic_reserve` periodic checkpoints exist.
    pub fn alloc_checkpoint_slot_with_tier(&mut self, tier: CheckpointTier) -> Option<i32> {
        if let Some(slot) = self.free_gdn_slots.pop_front() {
            return Some(slot);
        }
        let (periodic, reserve) = (self.periodic_count(), self.periodic_reserve());
        let victims: &[CheckpointTier] = match tier {
            CheckpointTier::Endpoint if periodic > reserve || reserve == 0 => {
                &[CheckpointTier::Periodic, CheckpointTier::Endpoint]
            }
            CheckpointTier::Endpoint => &[CheckpointTier::Endpoint, CheckpointTier::Periodic],
            CheckpointTier::Periodic if periodic < reserve => {
                &[CheckpointTier::Endpoint, CheckpointTier::Periodic]
            }
            CheckpointTier::Periodic => &[CheckpointTier::Periodic],
        };
        victims.iter().find_map(|&victim| {
            self.evict_one_lru(|_, e| {
                e.tier == victim && matches!(e.state, HybridStateKind::GdnSlot(_))
            })
        })?;
        self.free_gdn_slots.pop_front()
    }

    /// Slots that stay available to interior periodic checkpoints once the pool is full of prompt
    /// endpoints; without them a busy pool never keeps a mid-prompt state. Small pools reserve none.
    #[inline]
    pub fn periodic_reserve(&self) -> usize {
        if self.gdn_slot_capacity < 64 {
            0
        } else {
            (self.gdn_slot_capacity / 8).min(128)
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

    /// Refreshes LRU recency for `block_hash` without modifying `ref_count`.
    pub fn touch(&mut self, block_hash: u64) -> bool {
        let t = self.next_tick();
        if let Some(e) = self.entries.get_mut(&block_hash) {
            e.lru_tick = t;
            true
        } else {
            false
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

    /// Mutable variant of [`Self::lookup_longest_prefix_with_pool`] that also refreshes `lru_tick`.
    pub fn lookup_longest_prefix_mut(
        &mut self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        let found = (1..=resident_len).rev().find_map(|m| {
            self.entries
                .contains_key(&block_hashes[m - 1])
                .then_some((m, block_hashes[m - 1]))
        });
        let Some((matched_blocks, h)) = found else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let t = self.next_tick();
        let tok_count = {
            let e = self.entries.get_mut(&h)?;
            e.lru_tick = t;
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
    /// `tier`, evicting LRU unpinned `Periodic` entries before `Endpoint` entries and preventing
    /// `Periodic` insertions from displacing existing `Endpoint` entries.
    pub fn insert_checkpoint_with_tier(
        &mut self,
        block_hash: u64,
        token_count: usize,
        state: HybridStateKind,
        tier: CheckpointTier,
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

        let mut evicted = Vec::new();
        if let Some(old_bytes) = self
            .entries
            .get(&block_hash)
            .map(|e| boundary_len(&e.state))
        {
            if !self.ensure_boundary_budget(
                new_bytes.saturating_sub(old_bytes),
                Some(block_hash),
                &mut evicted,
            ) {
                self.recycle_if_gdn(&state);
                return evicted;
            }
            let t = self.next_tick();
            let replaced = if let Some(e) = self.entries.get_mut(&block_hash) {
                let new_slot = match &state {
                    HybridStateKind::GdnSlot(s) => Some(*s),
                    _ => None,
                };
                let old = std::mem::replace(&mut e.state, state);
                e.token_count = token_count;
                e.lru_tick = t;
                if tier == CheckpointTier::Endpoint {
                    e.tier = CheckpointTier::Endpoint;
                }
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
            let victim = self
                .evict_one_lru(|_, e| e.tier == CheckpointTier::Periodic)
                .or_else(|| {
                    (tier == CheckpointTier::Endpoint)
                        .then(|| self.evict_one_lru(|_, _| true))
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
        self.boundary_bytes_used += new_bytes;
        self.entries.insert(
            block_hash,
            HybridPrefixEntry {
                state,
                token_count,
                lru_tick: t,
                ref_count: 0,
                tier,
            },
        );
        evicted
    }

    /// Invalidates a checkpoint when `PagedKvPool` evicts its physical block, recycling any `GdnSlot`.
    pub fn invalidate_hash(&mut self, block_hash: u64) -> Option<HybridPrefixEntry> {
        let removed = self.entries.remove(&block_hash)?;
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
            match self.evict_one_lru(|k, e| {
                Some(k) != exclude_hash && matches!(e.state, HybridStateKind::CompactBoundary(_))
            }) {
                Some(st) => evicted.push(st),
                None => return false,
            }
        }
        true
    }

    fn evict_one_lru<F: Fn(u64, &HybridPrefixEntry) -> bool>(
        &mut self,
        pred: F,
    ) -> Option<HybridStateKind> {
        let victim = self
            .entries
            .iter()
            .filter(|&(&k, e)| e.ref_count == 0 && pred(k, e))
            .min_by_key(|(_, e)| e.lru_tick)
            .map(|(&k, _)| k)?;
        self.invalidate_hash(victim).map(|r| r.state)
    }
}

#[inline]
fn boundary_len(state: &HybridStateKind) -> usize {
    match state {
        HybridStateKind::GdnSlot(_) => 0,
        HybridStateKind::CompactBoundary(b) => b.len(),
    }
}

#[cfg(test)]
#[path = "prefix_state_tests.rs"]
mod tests;
