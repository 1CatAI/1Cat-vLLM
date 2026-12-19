// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 HiCache integration, two-tier L1+L2 prefix restore & live Radix digest
// for `PagedKvPool`.

use std::collections::HashSet;

use anyhow::{Result, bail};

use crate::block_pool::{PagedKvPool, PrefixMatch, SequenceKvState};
use crate::hicache::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp,
    L2HostHiCache, PrefixL2Match,
};
use crate::radix_cache::{PrefixKey, root_prefix_seed};

impl PagedKvPool {
    /// Enables the bounded L2 CPU host HiCache backing evicted L1 KV blocks & GDN snapshots.
    pub fn enable_hicache(&mut self, max_bytes: usize, bytes_per_block: usize) {
        if max_bytes > 0 && bytes_per_block > 0 {
            self.hicache =
                Some(L2HostHiCache::new(max_bytes, bytes_per_block).with_dcp_size(self.dcp_size));
        } else {
            self.hicache = None;
        }
    }

    #[inline]
    pub fn has_hicache(&self) -> bool {
        self.hicache.is_some()
    }

    #[inline]
    pub fn hicache(&self) -> Option<&L2HostHiCache> {
        self.hicache.as_ref()
    }

    #[inline]
    pub fn hicache_mut(&mut self) -> Option<&mut L2HostHiCache> {
        self.hicache.as_mut()
    }

    #[inline]
    pub fn l2_cached_blocks(&self) -> usize {
        self.hicache
            .as_ref()
            .map_or(0, L2HostHiCache::l2_blocks_stored)
    }

    #[inline]
    pub fn hicache_metrics(&self) -> HiCacheMetrics {
        self.hicache
            .as_ref()
            .map_or_else(HiCacheMetrics::default, L2HostHiCache::metrics)
    }

    /// Drains all queued L1 -> L2 DMA eviction ops accumulated since the previous drain.
    pub fn take_evict_ops(&mut self) -> Vec<HiCacheEvictOp> {
        std::mem::take(&mut self.pending_evict_ops)
    }

    /// Drains all queued L2 -> L1 DMA prefetch ops accumulated since the previous drain.
    pub fn take_prefetch_ops(&mut self) -> Vec<HiCachePrefetchOp> {
        std::mem::take(&mut self.pending_prefetch_ops)
    }

    /// Re-queues L1 -> L2 DMA eviction ops (ahead of any newer ops) when a scheduled step was
    /// consumed locally without dispatching a GPU step command.
    pub fn requeue_evict_ops(&mut self, ops: &[HiCacheEvictOp]) {
        if !ops.is_empty() {
            let mut restored = Vec::with_capacity(ops.len() + self.pending_evict_ops.len());
            restored.extend_from_slice(ops);
            restored.append(&mut self.pending_evict_ops);
            self.pending_evict_ops = restored;
        }
    }

    /// Releases in-flight L2 prefetch pins once the GPU step carrying `ops` has finished.
    pub fn unpin_hicache_prefetch_ops(&mut self, ops: &[HiCachePrefetchOp]) {
        if let Some(ref mut l2) = self.hicache {
            l2.unpin_prefetch_ops(ops);
        }
    }

    /// Attaches an evicted GPU GDN checkpoint slot (and optional serialized host payload) to a
    /// block hash recently promoted into L2, updating both the L2 index and pending evict op.
    pub fn attach_evicted_gdn_snapshot(
        &mut self,
        block_hash: u64,
        gdn_snapshot_slot: usize,
        gdn_payload: Option<Vec<u8>>,
    ) -> bool {
        let Some(ref mut l2) = self.hicache else {
            return false;
        };
        let had_gdn = l2.has_gdn_snapshot(block_hash);
        let is_gpu_slot = gdn_payload.is_none();
        if !l2.attach_gdn_snapshot(block_hash, gdn_snapshot_slot, gdn_payload) {
            return false;
        }
        let mut updated_existing = false;
        for op in self.pending_evict_ops.iter_mut().rev() {
            if op.block_hash == block_hash {
                op.gdn_snapshot_slot = Some(gdn_snapshot_slot);
                updated_existing = true;
                break;
            }
        }
        if !updated_existing
            && is_gpu_slot
            && !had_gdn
            && let Some(l2_slot_id) = l2.slot_of(block_hash)
        {
            // Block KV was already resident in L2 (skipped redundant KV overwrite), so emit a
            // GDN-only D2H op to materialize the newly attached GDN snapshot on host.
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id,
                gdn_snapshot_slot: Some(gdn_snapshot_slot),
            });
        }
        true
    }

    /// Returns whether `block_hash` is resident in either L1 GPU RadixCache or L2 CPU HiCache.
    #[inline]
    pub fn contains_prefix_hash_l1_or_l2(&self, block_hash: u64) -> bool {
        self.radix.contains_hash(block_hash)
            || self
                .hicache
                .as_ref()
                .is_some_and(|l2| l2.contains(block_hash))
    }

    /// Read-only two-tier prefix lookup across L1 GPU RadixCache followed by warm L2 CPU HiCache
    /// for canonical block hashes `keys`.
    pub fn peek_prefix_keys_with_l2(&self, keys: &[u64]) -> PrefixL2Match {
        if !self.enable_prefix_cache || keys.is_empty() {
            return PrefixL2Match::default();
        }
        let l1_blocks = self.radix.match_prefix_len(keys);
        let l2_blocks = if let Some(ref l2) = self.hicache {
            keys[l1_blocks..]
                .iter()
                .take_while(|&&h| l2.contains(h))
                .count()
        } else {
            0
        };
        let total = l1_blocks + l2_blocks;
        PrefixL2Match {
            l1_blocks,
            l2_blocks,
            hashes: keys[..total].to_vec(),
        }
    }

    /// Read-only two-tier prefix lookup across L1 GPU RadixCache + L2 CPU HiCache for text
    /// prompts, always leaving at least 1 uncached token so logits are produced.
    pub fn peek_prefix_with_l2(&self, prompt_tokens: &[i32]) -> PrefixL2Match {
        self.peek_prefix_with_l2_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::peek_prefix_with_l2`].
    pub fn peek_prefix_with_l2_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> PrefixL2Match {
        if !self.enable_prefix_cache || prompt_tokens.len() <= self.block_size {
            return PrefixL2Match::default();
        }
        let max_match = (prompt_tokens.len() - 1) / self.block_size;
        let key = PrefixKey::from_tokens_for_lora(
            &prompt_tokens[..max_match * self.block_size],
            self.block_size,
            lora_adapter_hash,
        );
        self.peek_prefix_keys_with_l2(key.as_slice())
    }

    /// Registers a text sequence reusing BOTH L1 resident blocks and L2 warm blocks, allocating
    /// L1 blocks and emitting [`HiCachePrefetchOp`]s for any L2-restored suffix.
    pub fn register_sequence_with_l2(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)> {
        self.register_sequence_with_l2_for_lora(seq_id, prompt_tokens, max_prefix_blocks, 0)
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_l2`].
    pub fn register_sequence_with_l2_for_lora(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)> {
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
        self.register_sequence_with_l2_key_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            max_match,
            lora_adapter_hash,
            |_| None,
        )
    }

    /// Registers a sequence using canonical [`PrefixKey`], reusing L1 blocks and restoring
    /// contiguous L2 warm blocks into L1 while emitting [`HiCachePrefetchOp`] DMA restore plans
    /// (invoking `gdn_dst_slot_for_hash` to assign destination GPU GDN checkpoint slots).
    pub fn register_sequence_with_l2_key<F>(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        self.register_sequence_with_l2_key_for_lora(
            seq_id,
            key,
            total_tokens,
            max_prefix_blocks,
            0,
            gdn_dst_slot_for_hash,
        )
    }

    /// LoRA-isolated variant of [`Self::register_sequence_with_l2_key`].
    pub fn register_sequence_with_l2_key_for_lora<F>(
        &mut self,
        seq_id: u64,
        key: &PrefixKey,
        total_tokens: usize,
        max_prefix_blocks: usize,
        lora_adapter_hash: u64,
        mut gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        if self.seqs.contains_key(&seq_id) {
            bail!("sequence {seq_id} is already registered in PagedKvPool");
        }

        let mut block_table = Vec::new();
        let mut last_block_hash = root_prefix_seed(lora_adapter_hash);
        let mut matched_blocks = 0usize;
        let mut radix_leaf = None;
        let mut prefetch_ops = Vec::new();

        if self.enable_prefix_cache && max_prefix_blocks > 0 && total_tokens > self.block_size {
            let max_match = ((total_tokens - 1) / self.block_size)
                .min(max_prefix_blocks)
                .min(key.len());
            if max_match > 0 {
                // 1. Match and pin any contiguous L1 GPU RadixCache prefix first.
                let m = self.radix.match_and_pin(key.as_slice(), max_match);
                let l1_matched = m.blocks.len();
                for &phys_id in &m.blocks {
                    self.blocks[phys_id as usize].ref_count += 1;
                }
                block_table = m.blocks;
                radix_leaf = m.last_node;
                if let Some(h) = m.last_hash {
                    last_block_hash = h;
                }

                // 2. Restore contiguous L2 warm tail blocks into freshly allocated L1 blocks.
                let mut restored_keys = Vec::new();
                let mut restored_blocks = Vec::new();
                let l2_candidates: Vec<u64> = if l1_matched < max_match
                    && let Some(ref mut l2) = self.hicache
                {
                    let mut cands = Vec::new();
                    for &h in &key.as_slice()[l1_matched..max_match] {
                        if l2.contains(h) {
                            l2.touch(h);
                            cands.push(h);
                        } else {
                            break;
                        }
                    }
                    cands
                } else {
                    Vec::new()
                };

                if !l2_candidates.is_empty() {
                    for h in l2_candidates {
                        // Leave at least 1 free L1 block for the uncached prompt tail token.
                        if self.free_blocks() <= 1 {
                            break;
                        }
                        let Some(req_shard) =
                            self.hicache.as_ref().and_then(|l2| l2.dcp_shard_of(h))
                        else {
                            break;
                        };
                        let dst_l1 = if self.dcp_size > 1 {
                            let shard = usize::from(req_shard);
                            let Some(id) = self.alloc_block_for_dcp_shard(shard) else {
                                break;
                            };
                            id as i32
                        } else {
                            let Ok(id) = self.alloc_block_for_logical(block_table.len()) else {
                                break;
                            };
                            id
                        };
                        let dst_gdn = gdn_dst_slot_for_hash(h);
                        let op_opt = self
                            .hicache
                            .as_mut()
                            .and_then(|l2| l2.plan_prefetch(h, dst_l1 as usize, dst_gdn));
                        if let Some(op) = op_opt {
                            restored_keys.push(h);
                            restored_blocks.push(dst_l1);
                            block_table.push(dst_l1);
                            prefetch_ops.push(op);
                        } else {
                            self.release_block(dst_l1);
                            break;
                        }
                    }

                    if !restored_keys.is_empty() {
                        let (end_node, adopted) = self.radix.insert_from(
                            radix_leaf,
                            &restored_keys,
                            &restored_blocks,
                            true,
                        );
                        for (&phys_id, &was_adopted) in restored_blocks.iter().zip(adopted.iter()) {
                            if was_adopted {
                                self.blocks[phys_id as usize].in_radix = true;
                            }
                        }
                        radix_leaf = end_node;
                        if let Some(&last_h) = restored_keys.last() {
                            last_block_hash = last_h;
                        }
                    }
                }

                matched_blocks = l1_matched + restored_blocks.len();
                self.prefix_hits += matched_blocks as u64;
                self.prefix_lookups +=
                    matched_blocks as u64 + u64::from(matched_blocks < max_match);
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

        Ok((
            PrefixMatch {
                cached_tokens,
                cached_blocks: matched_blocks,
            },
            prefetch_ops,
        ))
    }

    /// Returns up to `max_hashes` hottest resident L1 + L2 prefix block hashes ordered by
    /// recency and pin refcount (pinned L1 first, then recent L1, then warm L2).
    pub fn radix_digest(&self, max_hashes: usize) -> Vec<u64> {
        if max_hashes == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            max_hashes.min(self.radix.total_cached_blocks() + self.l2_cached_blocks()),
        );
        let mut seen = HashSet::with_capacity(out.capacity());
        for (h, _, _, _) in self.radix.hot_entries_top_k(max_hashes) {
            if seen.insert(h) {
                out.push(h);
                if out.len() >= max_hashes {
                    return out;
                }
            }
        }
        if let Some(ref l2) = self.hicache {
            for (h, _, _) in l2.hot_entries() {
                if seen.insert(h) {
                    out.push(h);
                    if out.len() >= max_hashes {
                        break;
                    }
                }
            }
        }
        out
    }
}
