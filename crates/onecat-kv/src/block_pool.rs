// onecat-loc-exempt: Cohesive PagedKvPool physical block allocator, DCP parity shards, and Unit Eviction reclaim
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unified Paged KV Block Pool backed by Pure-Rust UnifiedRadixCache.

use std::collections::{HashMap, VecDeque};

use anyhow::{Result, bail};

use crate::hicache::{HiCacheEvictOp, HiCachePrefetchOp, L2HostHiCache};
use crate::prefix_state::HybridStateKind;
use crate::unified_radix::{
    NodeId, PrefixKey, TextBlockHashIter, UnifiedRadixCache, hash_text_block, root_prefix_seed,
};

#[derive(Debug, Clone)]
pub(crate) struct PhysicalBlock {
    pub(crate) ref_count: u32,
    pub(crate) in_radix: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct SequenceKvState {
    pub(crate) block_table: Vec<i32>,
    /// Number of tokens already written into physical KV slots.
    pub(crate) committed_len: usize,
    /// Number of full blocks already registered in the RadixCache.
    pub(crate) hashed_blocks: usize,
    /// Running chained prefix hash up to `hashed_blocks` (seeded by `root_prefix_seed(lora_hash)`).
    pub(crate) last_block_hash: u64,
    /// Deepest pinned RadixTree node for this sequence (locks path to root).
    pub(crate) radix_leaf: Option<NodeId>,
    /// LoRA adapter namespace hash (`0` = base model, non-zero = isolated LoRA namespace).
    pub(crate) lora_adapter_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixMatch {
    pub cached_tokens: usize,
    pub cached_blocks: usize,
}

/// Manages physical paged KV blocks across all sequences with compressed RadixAttention
/// prefix sharing, strict leaf-first Tree-LRU eviction, and optional L2 CPU RAM HiCache.
pub struct PagedKvPool {
    pub(crate) num_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) enable_prefix_cache: bool,
    /// Decode Context Parallelism shard count (`1` when disabled; power-of-two `>= 2` when active).
    /// When `dcp_size > 1`, physical block ID `phys_id` resides on DCP rank `phys_id % dcp_size`.
    pub(crate) dcp_size: usize,
    pub(crate) blocks: Vec<PhysicalBlock>,
    /// Unhashed zero-ref physical blocks partitioned by `phys_id % dcp_size` so every logical
    /// block index `lp` deterministically prefers DCP shard `lp % dcp_size`.
    pub(crate) free_unhashed_shards: Vec<VecDeque<i32>>,
    /// O(1) total count across all `free_unhashed_shards`.
    pub(crate) free_unhashed_count: usize,
    /// Compressed UnifiedRadixCache owning all cached prefix blocks, state-anchor liveness,
    /// FlashStates Unit Eviction, and Orphan-First Leaf-LRU eviction.
    pub(crate) radix: UnifiedRadixCache,
    /// Optional L2 pinned CPU RAM HiCache storing evicted L1 blocks + GDN boundary snapshots.
    pub(crate) hicache: Option<L2HostHiCache>,
    /// Queued L1 -> L2 DMA eviction ops awaiting async D2H execution.
    pub(crate) pending_evict_ops: Vec<HiCacheEvictOp>,
    /// Queued L2 -> L1 DMA prefetch ops awaiting async H2D execution.
    pub(crate) pending_prefetch_ops: Vec<HiCachePrefetchOp>,
    /// Prefix block hashes evicted from `radix` since the last `take_evicted_hashes()` drain.
    pub(crate) evicted_hashes: Vec<u64>,
    pub(crate) seqs: HashMap<u64, SequenceKvState>,
    pub(crate) recycled_bt: Vec<i32>,
    pub(crate) prefix_hits: u64,
    pub(crate) prefix_lookups: u64,
}

impl PagedKvPool {
    pub fn new(num_blocks: usize, block_size: usize, enable_prefix_cache: bool) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_unhashed = VecDeque::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(PhysicalBlock {
                ref_count: 0,
                in_radix: false,
            });
            free_unhashed.push_back(id as i32);
        }
        Self {
            num_blocks,
            block_size,
            enable_prefix_cache,
            dcp_size: 1,
            blocks,
            free_unhashed_shards: vec![free_unhashed],
            free_unhashed_count: num_blocks,
            radix: UnifiedRadixCache::new(),
            hicache: None,
            pending_evict_ops: Vec::new(),
            pending_prefetch_ops: Vec::new(),
            evicted_hashes: Vec::new(),
            seqs: HashMap::new(),
            recycled_bt: Vec::new(),
            prefix_hits: 0,
            prefix_lookups: 0,
        }
    }

    /// Enables DCP-shard-aligned block allocation for `dcp_size > 1` so logical block `lp`
    /// deterministically maps to DCP rank `lp % dcp_size` regardless of request allocation history.
    pub fn with_dcp_size(mut self, dcp_size: usize) -> Self {
        let dcp_size = dcp_size.max(1);
        if dcp_size == self.dcp_size {
            return self;
        }
        let per_shard_cap = div_ceil(self.free_unhashed_count, dcp_size);
        let mut shards: Vec<VecDeque<i32>> = (0..dcp_size)
            .map(|_| VecDeque::with_capacity(per_shard_cap))
            .collect();
        for mut old in self.free_unhashed_shards.drain(..) {
            while let Some(id) = old.pop_front() {
                shards[(id as usize) % dcp_size].push_back(id);
            }
        }
        self.dcp_size = dcp_size;
        self.free_unhashed_shards = shards;
        if let Some(ref mut l2) = self.hicache {
            l2.set_dcp_size(dcp_size);
        }
        self
    }

    #[inline]
    pub fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Number of currently allocatable (free unhashed + evictable RadixTree) blocks in O(1).
    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free_unhashed_count + self.radix.evictable_blocks()
    }

    #[inline]
    pub fn used_blocks(&self) -> usize {
        self.num_blocks.saturating_sub(self.free_blocks())
    }

    #[inline]
    pub fn radix_cached_blocks(&self) -> usize {
        self.radix.total_cached_blocks()
    }

    #[inline]
    pub fn radix_evictable_blocks(&self) -> usize {
        self.radix.evictable_blocks()
    }

    #[inline]
    pub fn radix_node_count(&self) -> usize {
        self.radix.live_node_count()
    }

    /// Enables stateful/hybrid FlashStates Unit Eviction and Orphan-First KV eviction on the
    /// underlying [`UnifiedRadixCache`].
    pub fn enable_state_unit_eviction(&mut self) {
        self.radix.set_requires_state_component(true);
    }

    /// Marks `block_hash` as carrying a live hybrid/SWA state checkpoint in [`UnifiedRadixCache`].
    #[inline]
    pub fn attach_state_anchor(&mut self, block_hash: u64) -> bool {
        self.radix.attach_state_anchor(block_hash)
    }

    /// Executes SGLang FlashStates **Unit Eviction** when a state checkpoint at `block_hash` is
    /// evicted due to slot/memory pressure: detaches the anchor from [`UnifiedRadixCache`],
    /// immediately returns all exclusive trailing unpinned KV blocks to `free_unhashed_shards`
    /// (preserving DCP shard parity), and when `allow_l2_offload` is `true`, offloads those KV
    /// blocks + the evicted state snapshot together as one atomic unit into `L2HostHiCache`.
    pub fn reclaim_unit_evicted_state(
        &mut self,
        block_hash: u64,
        state: &HybridStateKind,
        allow_l2_offload: bool,
    ) -> usize {
        let evicted = self.radix.detach_state_anchor_and_reclaim_unit(block_hash);
        let reclaimed = evicted.block_ids.len();
        for (&ev_hash, &phys_id) in evicted.hashes.iter().zip(evicted.block_ids.iter()) {
            if allow_l2_offload
                && let Some(ref mut l2) = self.hicache
                && let Some(op) = l2.record_evict(ev_hash, phys_id as usize, None, None)
            {
                self.pending_evict_ops.push(op);
            }
            let blk = &mut self.blocks[phys_id as usize];
            debug_assert!(blk.ref_count == 0 && blk.in_radix);
            blk.in_radix = false;
            let shard = (phys_id as usize) % self.dcp_size;
            self.free_unhashed_shards[shard].push_back(phys_id);
            self.free_unhashed_count += 1;
        }
        if allow_l2_offload && self.hicache.is_some() {
            match state {
                HybridStateKind::GdnSlot(slot) if *slot >= 0 => {
                    self.attach_evicted_gdn_snapshot(block_hash, *slot as usize, None);
                }
                HybridStateKind::CompactBoundary(bytes) => {
                    self.attach_evicted_gdn_snapshot(block_hash, 0, Some(bytes.clone()));
                }
                _ => {}
            }
        }
        reclaimed
    }

    #[inline]
    pub fn unit_evictions(&self) -> u64 {
        self.radix.unit_evictions()
    }

    #[inline]
    pub fn unit_kv_blocks_reclaimed(&self) -> u64 {
        self.radix.unit_kv_blocks_reclaimed()
    }

    #[inline]
    pub fn orphan_kv_blocks_reclaimed(&self) -> u64 {
        self.radix.orphan_kv_blocks_reclaimed()
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> crate::unified_radix::UnitEvictionStats {
        self.radix.unit_eviction_stats()
    }

    pub fn utilization(&self) -> f64 {
        if self.num_blocks == 0 {
            0.0
        } else {
            self.used_blocks() as f64 / self.num_blocks as f64
        }
    }

    pub fn prefix_hit_rate(&self) -> f64 {
        if self.prefix_lookups == 0 {
            0.0
        } else {
            self.prefix_hits as f64 / self.prefix_lookups as f64
        }
    }

    /// Registers a new sequence, optionally reusing cached prefix blocks.
    /// Always leaves at least 1 uncached prompt token so logits are produced.
    pub fn register_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        allow_prefix_reuse: bool,
    ) -> Result<PrefixMatch> {
        self.register_sequence_for_lora(seq_id, prompt_tokens, allow_prefix_reuse, 0)
    }

    /// LoRA-isolated variant of [`Self::register_sequence`] (`lora_adapter_hash == 0` = base).
    pub fn register_sequence_for_lora(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        allow_prefix_reuse: bool,
        lora_adapter_hash: u64,
    ) -> Result<PrefixMatch> {
        let limit = if allow_prefix_reuse { usize::MAX } else { 0 };
        self.register_sequence_with_limit_for_lora(seq_id, prompt_tokens, limit, lora_adapter_hash)
    }

    /// Registers a new sequence, capping cached prefix block reuse to at most `max_prefix_blocks`
    /// (used by hybrid GDN / C2+Engram models to match the exact checkpointed hybrid state boundary).
    pub fn register_sequence_with_limit(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
    ) -> Result<PrefixMatch> {
        self.register_sequence_with_limit_for_lora(seq_id, prompt_tokens, max_prefix_blocks, 0)
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_limit`].
    pub fn register_sequence_with_limit_for_lora(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Result<PrefixMatch> {
        let max_match = if self.enable_prefix_cache
            && max_prefix_blocks > 0
            && prompt_tokens.len() > self.block_size
        {
            ((prompt_tokens.len() - 1) / self.block_size).min(max_prefix_blocks)
        } else {
            0
        };
        let key = if max_match > 0 {
            PrefixKey::from_tokens_for_lora(
                &prompt_tokens[..max_match * self.block_size],
                self.block_size,
                lora_adapter_hash,
            )
        } else {
            PrefixKey::default()
        };
        self.register_sequence_with_key_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            max_match,
            lora_adapter_hash,
        )
    }

    /// Registers a new sequence using a canonical [`PrefixKey`] (text or multimodal image+text).
    /// Always leaves at least 1 uncached token so logits are produced.
    pub fn register_sequence_with_key(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
    ) -> Result<PrefixMatch> {
        self.register_sequence_with_key_for_lora(seq_id, key, total_tokens, max_prefix_blocks, 0)
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_key`]. Seeds `last_block_hash` with
    /// `root_prefix_seed(lora_adapter_hash)` so subsequent `commit_prefix_blocks` calls stay
    /// strictly inside this adapter's namespace even after a 0-block cold miss.
    pub fn register_sequence_with_key_for_lora(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Result<PrefixMatch> {
        if self.seqs.contains_key(&seq_id) {
            bail!("sequence {seq_id} is already registered in PagedKvPool");
        }

        let mut block_table = Vec::new();
        let mut last_block_hash = root_prefix_seed(lora_adapter_hash);
        let mut matched_blocks = 0usize;
        let mut radix_leaf = None;

        if self.enable_prefix_cache && max_prefix_blocks > 0 && total_tokens > self.block_size {
            let max_match = ((total_tokens - 1) / self.block_size)
                .min(max_prefix_blocks)
                .min(key.len());
            if max_match > 0 {
                let m = self.radix.match_and_pin(key.as_slice(), max_match);
                matched_blocks = m.blocks.len();
                self.prefix_hits += matched_blocks as u64;
                self.prefix_lookups +=
                    matched_blocks as u64 + u64::from(matched_blocks < max_match);
                for &phys_id in &m.blocks {
                    self.blocks[phys_id as usize].ref_count += 1;
                }
                block_table = m.blocks;
                radix_leaf = m.last_node;
                if let Some(h) = m.last_hash {
                    last_block_hash = h;
                }
            }
        }

        let cached_tokens = matched_blocks * self.block_size;
        self.seqs.insert(
            seq_id,
            SequenceKvState {
                block_table,
                committed_len: cached_tokens,
                hashed_blocks: matched_blocks,
                last_block_hash,
                radix_leaf,
                lora_adapter_hash,
            },
        );

        Ok(PrefixMatch {
            cached_tokens,
            cached_blocks: matched_blocks,
        })
    }

    /// Fast read-only O(matched_prefix_blocks) prefix length query for LPM scheduler sorting.
    #[inline]
    pub fn match_prefix_len(&self, keys: &[u64]) -> usize {
        if !self.enable_prefix_cache {
            return 0;
        }
        self.radix.match_prefix_len(keys)
    }

    /// Zero-allocation streaming LPM query for text prompts, capped to leave >= 1 uncached token.
    #[inline]
    pub fn match_prompt_prefix_blocks(&self, prompt_tokens: &[i32]) -> usize {
        self.match_prompt_prefix_blocks_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated streaming LPM query for text prompts, capped to leave >= 1 uncached token.
    #[inline]
    pub fn match_prompt_prefix_blocks_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> usize {
        if !self.enable_prefix_cache || prompt_tokens.len() <= self.block_size {
            return 0;
        }
        let max_match = (prompt_tokens.len() - 1) / self.block_size;
        self.radix
            .match_prefix_iter(TextBlockHashIter::new_with_lora(
                prompt_tokens,
                self.block_size,
                max_match,
                lora_adapter_hash,
            ))
    }

    /// Detects shared-prefix RadixTree split boundaries (in **token offsets**) for a text prompt.
    pub fn detect_split_boundaries(&self, prompt_tokens: &[i32]) -> Vec<usize> {
        self.detect_split_boundaries_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::detect_split_boundaries`].
    pub fn detect_split_boundaries_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> Vec<usize> {
        if !self.enable_prefix_cache || prompt_tokens.len() <= self.block_size {
            return Vec::new();
        }
        let max_blocks = (prompt_tokens.len() - 1) / self.block_size;
        let key = PrefixKey::from_tokens_for_lora(
            &prompt_tokens[..max_blocks * self.block_size],
            self.block_size,
            lora_adapter_hash,
        );
        self.detect_split_boundaries_for_keys(key.as_slice())
    }

    /// Detects shared-prefix RadixTree split boundaries (in **token offsets**) for canonical keys.
    pub fn detect_split_boundaries_for_keys(&self, keys: &[u64]) -> Vec<usize> {
        if !self.enable_prefix_cache || keys.is_empty() {
            return Vec::new();
        }
        self.radix
            .detect_split_boundaries(keys)
            .into_iter()
            .map(|b| b * self.block_size)
            .collect()
    }

    /// Returns whether `block_hash` is currently resident in the RadixTree.
    #[inline]
    pub fn contains_prefix_hash(&self, block_hash: u64) -> bool {
        self.radix.contains_hash(block_hash)
    }

    /// Counts how many resident prefix blocks in `hashes` currently live in unpinned (`lock_ref == 0`)
    /// RadixTree nodes (i.e., would decrement `free_blocks()` when pinned by a new sequence).
    #[inline]
    pub fn count_unpinned_prefix_blocks(&self, hashes: &[u64]) -> usize {
        self.radix.count_unpinned_hashes(hashes)
    }

    /// Computes chained full-block hashes for every complete block in `tokens` in O(tokens).
    pub fn compute_block_hashes(&self, tokens: &[i32]) -> Vec<u64> {
        self.compute_block_hashes_for_lora(tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::compute_block_hashes`].
    pub fn compute_block_hashes_for_lora(
        &self,
        tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> Vec<u64> {
        PrefixKey::from_tokens_for_lora(tokens, self.block_size, lora_adapter_hash).block_hashes
    }

    /// Peeks the longest contiguous sequence of resident prefix block hashes for `prompt_tokens`
    /// in O(matched_prefix_blocks), always leaving at least 1 uncached token.
    pub fn peek_prefix_hashes(&self, prompt_tokens: &[i32]) -> Vec<u64> {
        self.peek_prefix_hashes_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::peek_prefix_hashes`].
    pub fn peek_prefix_hashes_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> Vec<u64> {
        if !self.enable_prefix_cache || prompt_tokens.len() <= self.block_size {
            return Vec::new();
        }
        let max_match = (prompt_tokens.len() - 1) / self.block_size;
        self.radix
            .peek_matched_hashes_iter(TextBlockHashIter::new_with_lora(
                prompt_tokens,
                self.block_size,
                max_match,
                lora_adapter_hash,
            ))
    }

    /// Returns `(hashed_blocks, last_block_hash)` for an active sequence if at least 1 full block
    /// has been committed into the RadixTree.
    pub fn sequence_last_block_hash(&self, seq_id: u64) -> Option<(usize, u64)> {
        let seq = self.seqs.get(&seq_id)?;
        if seq.hashed_blocks > 0 {
            Some((seq.hashed_blocks, seq.last_block_hash))
        } else {
            None
        }
    }

    /// Returns the LoRA adapter namespace hash (`0` = base model) bound to an active sequence.
    #[inline]
    pub fn sequence_lora_hash(&self, seq_id: u64) -> Option<u64> {
        self.seqs.get(&seq_id).map(|s| s.lora_adapter_hash)
    }

    /// Prefix block hashes evicted from `PagedKvPool` since the last [`Self::take_evicted_hashes`].
    #[inline]
    pub fn last_evicted_hashes(&self) -> &[u64] {
        &self.evicted_hashes
    }

    /// Drains and returns all prefix block hashes evicted since the previous drain.
    pub fn take_evicted_hashes(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.evicted_hashes)
    }

    /// Checks whether enough free/evictable blocks exist to append `num_new_tokens` to `seq_id`.
    pub fn can_append(&self, seq_id: u64, num_new_tokens: usize) -> bool {
        let Some(seq) = self.seqs.get(&seq_id) else {
            return false;
        };
        let target_len = seq.committed_len + num_new_tokens;
        let needed_blocks = div_ceil(target_len, self.block_size);
        let extra = needed_blocks.saturating_sub(seq.block_table.len());
        extra <= self.free_blocks()
    }

    /// Ensures blocks cover `start_pos..start_pos + count` (advancing `committed_len` when needed)
    /// and appends their physical KV slot indices directly into `out` with zero temporary `Vec`.
    pub fn ensure_slots_into(
        &mut self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
        out: &mut Vec<i32>,
    ) -> Result<()> {
        let Some(current_blocks) = self.seqs.get(&seq_id).map(|s| s.block_table.len()) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        let end_pos = start_pos + count;
        let extra = div_ceil(end_pos, self.block_size).saturating_sub(current_blocks);
        let mut new_blocks = Vec::with_capacity(extra);
        for offset in 0..extra {
            match self.alloc_block_for_logical(current_blocks + offset) {
                Ok(bid) => new_blocks.push(bid),
                Err(e) => {
                    new_blocks.into_iter().for_each(|id| self.release_block(id));
                    return Err(e);
                }
            }
        }
        let Some(seq) = self.seqs.get_mut(&seq_id) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        seq.block_table.extend(new_blocks);
        seq.committed_len = seq.committed_len.max(end_pos);
        let bs = self.block_size;
        out.extend(
            (start_pos..end_pos).map(|p| seq.block_table[p / bs] * bs as i32 + (p % bs) as i32),
        );
        Ok(())
    }

    /// Ensures blocks exist for `num_new_tokens` and returns their physical KV slot indices,
    /// advancing `committed_len` by `num_new_tokens`.
    pub fn append_slots(&mut self, seq_id: u64, num_new_tokens: usize) -> Result<Vec<i32>> {
        let Some(start_len) = self.seqs.get(&seq_id).map(|s| s.committed_len) else {
            bail!("unknown sequence {seq_id} in PagedKvPool");
        };
        let mut slots = Vec::with_capacity(num_new_tokens);
        self.ensure_slots_into(seq_id, start_len, num_new_tokens, &mut slots)?;
        Ok(slots)
    }

    /// Rolls back `seq_id`'s committed KV length to `new_len` (for example after a partial
    /// MTP/DFlash2 speculative accept where trailing draft KV slots were rejected), releasing
    /// any unhashed trailing physical blocks past `div_ceil(new_len, block_size)` back to the
    /// free list while keeping RadixTree invariants intact. Returns the number of freed blocks.
    pub fn rollback_seq_len(&mut self, seq_id: u64, new_len: usize) -> usize {
        let mut freed_blocks = Vec::new();
        if let Some(seq) = self.seqs.get_mut(&seq_id) {
            if new_len >= seq.committed_len {
                return 0;
            }
            let min_locked_len = seq.hashed_blocks * self.block_size;
            let clamped_len = new_len.max(min_locked_len);
            let needed_blocks = div_ceil(clamped_len, self.block_size).max(seq.hashed_blocks);
            if seq.block_table.len() > needed_blocks {
                freed_blocks.extend(seq.block_table.drain(needed_blocks..));
            }
            seq.committed_len = clamped_len;
        }
        let freed = freed_blocks.len();
        for phys_id in freed_blocks {
            self.release_block(phys_id);
        }
        freed
    }

    /// Registers newly completed full text blocks of `seq_id` into the compressed RadixTree.
    pub fn commit_prefix_blocks(&mut self, seq_id: u64, all_tokens: &[i32]) {
        if !self.enable_prefix_cache {
            return;
        }
        let Some((hashed_blocks, full_blocks, last_hash, radix_leaf, new_phys_blocks)) =
            self.seqs.get(&seq_id).map(|seq| {
                let full = seq.committed_len.min(all_tokens.len()) / self.block_size;
                let phys = if full > seq.hashed_blocks {
                    seq.block_table[seq.hashed_blocks..full].to_vec()
                } else {
                    Vec::new()
                };
                (
                    seq.hashed_blocks,
                    full,
                    seq.last_block_hash,
                    seq.radix_leaf,
                    phys,
                )
            })
        else {
            return;
        };
        if hashed_blocks >= full_blocks {
            return;
        }

        let mut new_keys = Vec::with_capacity(full_blocks - hashed_blocks);
        let mut parent = last_hash;
        for b in hashed_blocks..full_blocks {
            let slice = &all_tokens[b * self.block_size..(b + 1) * self.block_size];
            parent = hash_text_block(parent, slice);
            new_keys.push(parent);
        }
        self.commit_new_keys(seq_id, radix_leaf, full_blocks, &new_keys, &new_phys_blocks);
    }

    /// Registers newly completed full blocks of `seq_id` using a canonical [`PrefixKey`]
    /// (supports multimodal text + image-hash prompts).
    pub fn commit_prefix_key(&mut self, seq_id: u64, key: &PrefixKey) {
        if !self.enable_prefix_cache {
            return;
        }
        let Some((hashed_blocks, full_blocks, radix_leaf, new_phys_blocks)) =
            self.seqs.get(&seq_id).map(|seq| {
                let full = (seq.committed_len / self.block_size).min(key.len());
                let phys = if full > seq.hashed_blocks {
                    seq.block_table[seq.hashed_blocks..full].to_vec()
                } else {
                    Vec::new()
                };
                (seq.hashed_blocks, full, seq.radix_leaf, phys)
            })
        else {
            return;
        };
        if hashed_blocks >= full_blocks {
            return;
        }
        let new_keys = &key.as_slice()[hashed_blocks..full_blocks];
        self.commit_new_keys(seq_id, radix_leaf, full_blocks, new_keys, &new_phys_blocks);
    }

    fn commit_new_keys(
        &mut self,
        seq_id: u64,
        radix_leaf: Option<NodeId>,
        full_blocks: usize,
        new_keys: &[u64],
        new_phys_blocks: &[i32],
    ) {
        let (end_node, adopted, canonical) =
            self.radix
                .insert_from_canonical(radix_leaf, new_keys, new_phys_blocks, true);
        let old_hashed = full_blocks.saturating_sub(new_phys_blocks.len());
        let mut dup_to_release = Vec::new();
        for (offset, ((&phys_id, &was_adopted), &canon_id)) in new_phys_blocks
            .iter()
            .zip(adopted.iter())
            .zip(canonical.iter())
            .enumerate()
        {
            if was_adopted {
                self.blocks[phys_id as usize].in_radix = true;
            } else if canon_id != phys_id {
                // Canonicalize the sequence's block_table onto the already-resident RadixTree
                // physical block so subsequent chunks & hybrid checkpoints observe the exact same
                // KV tensor as future prefix-cache hits, and immediately reclaim the duplicate block.
                self.blocks[canon_id as usize].ref_count += 1;
                if let Some(seq) = self.seqs.get_mut(&seq_id)
                    && let Some(slot) = seq.block_table.get_mut(old_hashed + offset)
                {
                    *slot = canon_id;
                }
                dup_to_release.push(phys_id);
            }
        }
        if let Some(seq) = self.seqs.get_mut(&seq_id) {
            seq.radix_leaf = end_node;
            seq.hashed_blocks = full_blocks;
            if let Some(&last_h) = new_keys.last() {
                seq.last_block_hash = last_h;
            }
        }
        for dup_id in dup_to_release {
            self.release_block(dup_id);
        }
    }

    pub fn block_table(&self, seq_id: u64) -> Option<&[i32]> {
        self.seqs.get(&seq_id).map(|s| s.block_table.as_slice())
    }

    #[inline]
    pub fn recycle_block_table(&mut self, mut buf: Vec<i32>) {
        if buf.capacity() > self.recycled_bt.capacity() {
            buf.clear();
            self.recycled_bt = buf;
        }
    }

    #[inline]
    pub fn take_recycled_block_table(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.recycled_bt)
    }

    pub fn seq_len(&self, seq_id: u64) -> usize {
        self.seqs.get(&seq_id).map_or(0, |s| s.committed_len)
    }

    /// Releases all KV blocks owned by `seq_id` (RadixTree blocks remain cached until evicted).
    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(seq) = self.seqs.remove(&seq_id) {
            if let Some(leaf) = seq.radix_leaf {
                self.radix.dec_lock_ref(leaf);
            }
            for phys_id in seq.block_table {
                self.release_block(phys_id);
            }
        }
    }

    fn evict_one_radix_to_unhashed(&mut self) -> bool {
        let evicted = self.radix.evict_blocks(1);
        let Some(&id) = evicted.block_ids.first() else {
            return false;
        };
        if let Some(&ev_hash) = evicted.hashes.first()
            && let Some(ref mut l2) = self.hicache
            && let Some(op) = l2.record_evict(ev_hash, id as usize, None, None)
        {
            self.pending_evict_ops.push(op);
        }
        self.evicted_hashes.extend(evicted.hashes);
        let blk = &mut self.blocks[id as usize];
        debug_assert!(blk.ref_count == 0 && blk.in_radix);
        blk.in_radix = false;
        let shard = (id as usize) % self.dcp_size;
        self.free_unhashed_shards[shard].push_back(id);
        self.free_unhashed_count += 1;
        true
    }

    fn take_from_unhashed_shard(&mut self, shard: usize) -> Option<i32> {
        let id = self.free_unhashed_shards[shard].pop_front()?;
        self.free_unhashed_count -= 1;
        let blk = &mut self.blocks[id as usize];
        debug_assert!(blk.ref_count == 0 && !blk.in_radix);
        blk.ref_count = 1;
        Some(id)
    }

    /// Allocates a physical KV block strictly on DCP shard `shard % dcp_size`.
    ///
    /// Never falls back to a different DCP shard: if `free_unhashed_shards[shard]` is empty,
    /// verifies that at least one unpinned RadixCache block exists on `shard` before evicting LRU
    /// leaf blocks until `shard` yields a block, returning `None` cleanly when `shard` is pinned.
    pub(crate) fn alloc_block_for_dcp_shard(&mut self, shard: usize) -> Option<usize> {
        let dcp = self.dcp_size.max(1);
        let shard = shard % dcp;
        if let Some(id) = self.take_from_unhashed_shard(shard) {
            return Some(id as usize);
        }
        if self.radix.evictable_blocks() == 0 {
            return None;
        }
        let has_evictable_on_shard = (shard..self.blocks.len())
            .step_by(dcp)
            .any(|id| self.blocks[id].in_radix && self.blocks[id].ref_count == 0);
        if !has_evictable_on_shard {
            return None;
        }
        while self.free_unhashed_shards[shard].is_empty() {
            if !self.evict_one_radix_to_unhashed() {
                break;
            }
        }
        self.take_from_unhashed_shard(shard).map(|id| id as usize)
    }

    pub(crate) fn alloc_block_for_logical(&mut self, logical_block_idx: usize) -> Result<i32> {
        let preferred = logical_block_idx % self.dcp_size;
        // 1. Prefer unhashed free blocks on the matching DCP shard (`lp % dcp_size`).
        if let Some(id) = self.take_from_unhashed_shard(preferred) {
            return Ok(id);
        }
        // 2. When `dcp_size > 1`, evict from RadixCache into `free_unhashed_shards` until the
        //    requested parity shard has a block (preserving DCP parity instead of returning a
        //    single arbitrary-parity LRU leaf block), while avoiding un-drained HiCache evictions
        //    when other unhashed shards still have free blocks.
        if self.dcp_size > 1 && (self.hicache.is_none() || self.free_unhashed_count == 0) {
            while self.free_unhashed_shards[preferred].is_empty() {
                if !self.evict_one_radix_to_unhashed() {
                    break;
                }
            }
            if let Some(id) = self.take_from_unhashed_shard(preferred) {
                return Ok(id);
            }
        }
        // 3. Fall back across other unhashed shards only after matching-parity blocks are
        //    exhausted so total usable KV capacity is never reduced.
        if self.free_unhashed_count > 0 {
            for off in 1..self.dcp_size {
                let shard = (preferred + off) % self.dcp_size;
                if let Some(id) = self.take_from_unhashed_shard(shard) {
                    return Ok(id);
                }
            }
        }
        // 4. Single-shard (`dcp_size == 1`) or HiCache fallback eviction.
        if self.evict_one_radix_to_unhashed() {
            if let Some(id) = self.take_from_unhashed_shard(preferred) {
                return Ok(id);
            }
            for off in 1..self.dcp_size {
                let shard = (preferred + off) % self.dcp_size;
                if let Some(id) = self.take_from_unhashed_shard(shard) {
                    return Ok(id);
                }
            }
        }
        bail!(
            "PagedKvPool exhausted: all {} blocks ({} tokens) are pinned by active sequences",
            self.num_blocks,
            self.num_blocks * self.block_size
        )
    }

    pub(crate) fn release_block(&mut self, phys_id: i32) {
        let blk = &mut self.blocks[phys_id as usize];
        if blk.ref_count == 0 {
            return;
        }
        blk.ref_count -= 1;
        if blk.ref_count == 0 && !blk.in_radix {
            let shard = (phys_id as usize) % self.dcp_size;
            self.free_unhashed_shards[shard].push_back(phys_id);
            self.free_unhashed_count += 1;
        }
    }
}

#[inline]
fn div_ceil(a: usize, b: usize) -> usize {
    if a == 0 { 0 } else { a.div_ceil(b) }
}

#[cfg(test)]
#[path = "block_pool_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "block_pool_dcp_tests.rs"]
mod dcp_evict_tests;
