// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Exact-Parity DCP Block Allocation & Remote PD Prefix Reservation.

use anyhow::{Result, bail};

use crate::block_pool::PagedKvPool;
use crate::radix_cache::PrefixKey;

/// Result of reserving local Decode KV blocks for an incoming remote Prefill sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteReserveResult {
    /// Full prefix blocks already resident in local `UnifiedRadixCache` (skipped during IB transfer).
    pub cached_blocks: usize,
    /// Exact cached prefix tokens (`cached_blocks * block_size`).
    pub cached_tokens: usize,
    /// Newly allocated destination virtual block IDs for `[cached_blocks..total_blocks)`,
    /// guaranteed to match `src_parities[cached_blocks..total_blocks]` modulo `dcp_size`.
    pub delta_block_ids: Vec<i32>,
    /// Complete sequence block table `[0..total_blocks)`.
    pub all_block_ids: Vec<i32>,
}

impl PagedKvPool {
    /// Allocates a physical block strictly residing on DCP shard `required_shard % dcp_size`.
    ///
    /// Used by disaggregated PD Decode reservation so every transferred logical block lands on the
    /// exact same DCP rank `r` that owns it on Prefill (16 parallel 1:1 IB lanes, zero cross-rank shuffle).
    pub fn alloc_block_with_exact_parity(&mut self, required_shard: usize) -> Result<i32> {
        let shard = required_shard % self.dcp_size.max(1);
        if let Some(id) = self.take_unhashed_for_shard(shard) {
            return Ok(id);
        }
        while self.free_unhashed_shards[shard].is_empty() {
            if !self.evict_one_radix_for_pd() {
                break;
            }
        }
        if let Some(id) = self.take_unhashed_for_shard(shard) {
            return Ok(id);
        }
        bail!(
            "PagedKvPool exhausted on DCP shard {shard}/{} (free_total={}, total={})",
            self.dcp_size,
            self.free_blocks(),
            self.num_blocks
        )
    }

    fn take_unhashed_for_shard(&mut self, shard: usize) -> Option<i32> {
        let id = self.free_unhashed_shards[shard].pop_front()?;
        self.free_unhashed_count -= 1;
        let blk = &mut self.blocks[id as usize];
        debug_assert!(blk.ref_count == 0 && !blk.in_radix);
        blk.ref_count = 1;
        Some(id)
    }

    fn evict_one_radix_for_pd(&mut self) -> bool {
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

    /// Reserves a Decode sequence for remote PD KV import:
    /// 1. Matches the longest resident full-block prefix in local `UnifiedRadixCache` (leaving at
    ///    least 1 trailing block to transfer alongside terminal window/C2 state).
    /// 2. Allocates delta blocks `[cached_blocks..total_blocks)` with exact DCP parity matching
    ///    `src_parities[lb]` so `P[stage, rank r] -> D[stage, rank r]` transfers directly.
    /// 3. Rolls back cleanly on any allocation error (zero leaked blocks or pinned radix nodes).
    pub fn reserve_remote_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        src_parities: &[u8],
        lora_adapter_hash: u64,
    ) -> Result<RemoteReserveResult> {
        if prompt_tokens.is_empty() {
            bail!("reserve_remote_sequence requires non-empty prompt_tokens");
        }
        let max_match = if self.enable_prefix_cache && prompt_tokens.len() > self.block_size {
            (prompt_tokens.len() - 1) / self.block_size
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
        self.reserve_remote_sequence_with_key(
            seq_id,
            prompt_tokens.len(),
            &key,
            src_parities,
            lora_adapter_hash,
        )
    }

    /// Multimodal/text-unified variant of [`Self::reserve_remote_sequence`] using a precomputed
    /// [`PrefixKey`] (supporting image/video content-hash isolation alongside LoRA isolation).
    pub fn reserve_remote_sequence_with_key(
        &mut self,
        seq_id: u64,
        prompt_len: usize,
        prefix_key: &PrefixKey,
        src_parities: &[u8],
        lora_adapter_hash: u64,
    ) -> Result<RemoteReserveResult> {
        if prompt_len == 0 {
            bail!("reserve_remote_sequence_with_key requires prompt_len > 0");
        }
        let total_blocks = prompt_len.div_ceil(self.block_size);
        if src_parities.len() != total_blocks {
            bail!(
                "reserve_remote_sequence parity count {} != total_blocks {} (prompt_len={}, block_size={})",
                src_parities.len(),
                total_blocks,
                prompt_len,
                self.block_size
            );
        }

        let max_match = if self.enable_prefix_cache {
            total_blocks
                .saturating_sub(1)
                .min(prefix_key.as_slice().len())
        } else {
            0
        };
        let pm = self.register_sequence_with_key_for_lora(
            seq_id,
            prefix_key,
            prompt_len,
            max_match,
            lora_adapter_hash,
        )?;
        let cached_blocks = pm.cached_blocks.min(total_blocks.saturating_sub(1));
        let delta_count = total_blocks - cached_blocks;

        let mut delta_blocks = Vec::with_capacity(delta_count);
        for &parity in &src_parities[cached_blocks..total_blocks] {
            match self.alloc_block_with_exact_parity(parity as usize) {
                Ok(bid) => delta_blocks.push(bid),
                Err(e) => {
                    for id in delta_blocks {
                        self.release_block(id);
                    }
                    self.free_sequence(seq_id);
                    return Err(e);
                }
            }
        }

        let all_block_ids = if let Some(seq) = self.seqs.get_mut(&seq_id) {
            seq.block_table.extend_from_slice(&delta_blocks);
            seq.committed_len = prompt_len;
            seq.block_table.clone()
        } else {
            for id in delta_blocks {
                self.release_block(id);
            }
            bail!("sequence {seq_id} disappeared during remote reservation");
        };

        Ok(RemoteReserveResult {
            cached_blocks,
            cached_tokens: cached_blocks * self.block_size,
            delta_block_ids: delta_blocks,
            all_block_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_remote_sequence_matches_exact_dcp_parities_and_reuses_prefix() {
        let mut pool = PagedKvPool::new(64, 16, true).with_dcp_size(4);
        let prompt1: Vec<i32> = (100..150).collect(); // 50 tokens -> 4 blocks (3 full + 1 partial)
        let parities1 = vec![2u8, 0, 3, 1];
        let res1 = pool
            .reserve_remote_sequence(1, &prompt1, &parities1, 0)
            .unwrap();
        assert_eq!(res1.cached_blocks, 0);
        assert_eq!(res1.delta_block_ids.len(), 4);
        for (&bid, &p) in res1.all_block_ids.iter().zip(parities1.iter()) {
            assert_eq!((bid as usize) % 4, p as usize);
        }
        pool.commit_prefix_blocks(1, &prompt1);
        pool.free_sequence(1);

        // Second turn shares all 3 full blocks (48 tokens) and extends to 70 tokens (5 blocks).
        let mut prompt2 = prompt1[..48].to_vec();
        prompt2.extend(500..522);
        let parities2 = vec![2u8, 0, 3, 3, 2];
        let res2 = pool
            .reserve_remote_sequence(2, &prompt2, &parities2, 0)
            .unwrap();
        assert_eq!(res2.cached_blocks, 3);
        assert_eq!(res2.cached_tokens, 48);
        assert_eq!(res2.delta_block_ids.len(), 2);
        assert_eq!((res2.delta_block_ids[0] as usize) % 4, 3);
        assert_eq!((res2.delta_block_ids[1] as usize) % 4, 2);
        assert_eq!(&res2.all_block_ids[..3], &res1.all_block_ids[..3]);
        pool.free_sequence(2);
    }

    #[test]
    fn reserve_remote_sequence_rolls_back_cleanly_on_shard_oom() {
        let mut pool = PagedKvPool::new(8, 16, true).with_dcp_size(4); // only 2 blocks per shard!
        let prompt: Vec<i32> = (1..50).collect(); // 4 blocks
        let parities = vec![1u8, 1, 1, 1]; // asks for 4 blocks on shard 1 (> 2 available!)
        let free_before = pool.free_blocks();
        assert!(
            pool.reserve_remote_sequence(99, &prompt, &parities, 0)
                .is_err()
        );
        assert_eq!(pool.free_blocks(), free_before);
        assert!(pool.block_table(99).is_none());
    }
}
