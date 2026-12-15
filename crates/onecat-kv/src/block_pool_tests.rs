// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for PagedKvPool, RadixCache splitting, rollback & LoRA isolation.

use super::*;
use crate::radix_cache::lora_adapter_hash;

fn scan_free(pool: &PagedKvPool) -> usize {
    pool.blocks.iter().filter(|b| b.ref_count == 0).count()
}

#[test]
fn o1_free_block_count_matches_scan_across_prefix_reuse_and_eviction() {
    let mut pool = PagedKvPool::new(4, 4, true);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    let prompt: Vec<i32> = (0..10).collect();
    pool.register_sequence(1, &prompt, true).unwrap();
    pool.append_slots(1, 10).unwrap(); // 3 blocks
    pool.commit_prefix_blocks(1, &prompt); // caches blocks 0, 1 in 1 compressed RadixNode
    assert_eq!(pool.radix_node_count(), 1);
    assert_eq!(pool.free_blocks(), 1);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();

    // Release seq 1 -> blocks 0, 1 stay cached in RadixTree (evictable); block 2 unhashed
    pool.free_sequence(1);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();

    // Seq 2 & 3 both reuse cached prefix blocks 0, 1 (lock_ref 0->1->2)
    let resident = pool.peek_prefix_hashes(&prompt);
    assert_eq!(pool.count_unpinned_prefix_blocks(&resident), 2);
    let m2 = pool.register_sequence(2, &prompt, true).unwrap();
    assert_eq!(m2.cached_blocks, 2);
    assert_eq!(pool.count_unpinned_prefix_blocks(&resident), 0);
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    let m3 = pool.register_sequence(3, &prompt, true).unwrap();
    assert_eq!(m3.cached_blocks, 2);
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    pool.free_sequence(2);
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Allocate all 4 blocks for a fresh prompt -> evicts cached zero-ref blocks leaf-first
    let other: Vec<i32> = (100..116).collect();
    pool.register_sequence(4, &other, true).unwrap();
    pool.append_slots(4, 16).unwrap();
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    assert_eq!(pool.take_evicted_hashes().len(), 2);
    pool.free_sequence(4);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn paged_pool_radix_split_multimodal_and_leaf_first_eviction() {
    let mut pool = PagedKvPool::new(6, 4, true);
    // Prompt A: 12 text tokens + image span [4..8) with hash 0xCAFE -> 3 blocks [0, 1, 2]
    let toks_a: Vec<i32> = vec![1, 2, 3, 4, 99, 99, 99, 99, 10, 11, 12, 13, 14];
    let key_a = PrefixKey::from_tokens_with_images(&toks_a, &[(4, 8, 0xCAFE)], 4);
    pool.register_sequence_with_key(1, &key_a, toks_a.len(), usize::MAX)
        .unwrap();
    pool.append_slots(1, toks_a.len()).unwrap(); // 4 blocks allocated, 3 full blocks committed
    pool.commit_prefix_key(1, &key_a);
    pool.free_sequence(1);
    assert_eq!(pool.radix_cached_blocks(), 3);
    assert_eq!(pool.radix_node_count(), 1);

    // Prompt B: same text prefix [0..4), DIFFERENT image hash 0xBEEF -> matches ONLY block 0!
    let toks_b: Vec<i32> = vec![1, 2, 3, 4, 99, 99, 99, 99, 20, 21, 22, 23, 24];
    let key_b = PrefixKey::from_tokens_with_images(&toks_b, &[(4, 8, 0xBEEF)], 4);
    assert_eq!(pool.match_prefix_len(key_b.as_slice()), 1);
    let mb = pool
        .register_sequence_with_key(2, &key_b, toks_b.len(), usize::MAX)
        .unwrap();
    assert_eq!(mb.cached_blocks, 1);
    assert_eq!(pool.radix_node_count(), 2); // edge split at block 1!
    pool.append_slots(2, toks_b.len() - mb.cached_tokens)
        .unwrap(); // needs 3 more blocks
    pool.commit_prefix_key(2, &key_b);
    assert_eq!(pool.radix_node_count(), 3);
    // Active seq 2 pins root block 0 + branch B (blocks 1,2); branch A's 2 suffix blocks remain evictable!
    assert_eq!(pool.radix_evictable_blocks(), 2);
    pool.radix.assert_invariants();

    // Allocate 2 blocks for seq 3 -> MUST evict branch A's suffix (2 blocks), never shared root!
    let other: Vec<i32> = (500..508).collect();
    pool.register_sequence(3, &other, true).unwrap();
    pool.append_slots(3, 8).unwrap();
    let evicted = pool.take_evicted_hashes();
    assert_eq!(evicted, vec![key_a.as_slice()[2], key_a.as_slice()[1]]);
    assert!(pool.contains_prefix_hash(key_a.as_slice()[0])); // shared root STILL resident!
    pool.free_sequence(2);
    pool.free_sequence(3);
    pool.radix.assert_invariants();
}

#[test]
fn rollback_seq_len_frees_rejected_draft_blocks_and_prevents_radix_commit() {
    let mut pool = PagedKvPool::new(4, 4, true);
    let prompt: Vec<i32> = vec![10, 11, 12];
    pool.register_sequence(1, &prompt, true).unwrap();
    // Prefill 3 tokens (block 0 partial), then speculative round allocates 5 slots across block 0 & 1.
    pool.append_slots(1, 3).unwrap();
    assert_eq!(pool.free_blocks(), 3);
    pool.append_slots(1, 5).unwrap();
    assert_eq!(pool.seq_len(1), 8);
    assert_eq!(pool.block_table(1).unwrap().len(), 2);
    assert_eq!(pool.free_blocks(), 2);

    // First test rollback across block boundary to 3 (partial block 0, block 1 completely rejected):
    pool.rollback_seq_len(1, 3);
    assert_eq!(pool.seq_len(1), 3);
    assert_eq!(pool.block_table(1).unwrap().len(), 1);
    assert_eq!(pool.free_blocks(), 3);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Attempting to commit 4 tokens while committed_len == 3 MUST NOT insert block 0 into RadixCache!
    pool.commit_prefix_blocks(1, &[10, 11, 12, 99]);
    assert_eq!(pool.radix_cached_blocks(), 0);
    pool.radix.assert_invariants();

    // Now accept slot 3 (committed_len == 4) and rollback a second draft spanning into block 1:
    pool.append_slots(1, 5).unwrap(); // 3 + 5 = 8 (blocks 0, 1)
    pool.rollback_seq_len(1, 4);
    assert_eq!(pool.seq_len(1), 4);
    assert_eq!(pool.block_table(1).unwrap().len(), 1);
    assert_eq!(pool.free_blocks(), 3);
    pool.commit_prefix_blocks(1, &[10, 11, 12, 13, 99, 99, 99, 99]);
    assert_eq!(pool.radix_cached_blocks(), 1); // ONLY block 0 committed, never rejected block 1!
    pool.free_sequence(1);
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn lora_multi_tenant_prefix_cache_isolation_and_same_adapter_hit() {
    let mut pool = PagedKvPool::new(16, 4, true);
    let prompt: Vec<i32> = (1..=13).collect(); // 13 tokens -> 3 full cached blocks + 1 tail token
    let lora_a = lora_adapter_hash("adapter_sql");
    let lora_b = lora_adapter_hash("adapter_code");
    assert_ne!(lora_a, 0);
    assert_ne!(lora_b, 0);
    assert_ne!(lora_a, lora_b);
    assert_eq!(lora_adapter_hash(""), 0);

    // 1. Seed KV blocks under LoRA A (cold miss -> 0 cached blocks, commits 3 blocks under LoRA A).
    let m1 = pool
        .register_sequence_for_lora(1, &prompt, true, lora_a)
        .unwrap();
    assert_eq!(m1.cached_blocks, 0);
    assert_eq!(pool.sequence_lora_hash(1), Some(lora_a));
    pool.append_slots(1, prompt.len()).unwrap();
    pool.commit_prefix_blocks(1, &prompt);
    pool.free_sequence(1);
    assert_eq!(pool.radix_cached_blocks(), 3);

    // 2. Same prompt + SAME LoRA A -> 100% prefix cache HIT (all 3 full blocks).
    assert_eq!(pool.match_prompt_prefix_blocks_for_lora(&prompt, lora_a), 3);
    assert_eq!(pool.peek_prefix_hashes_for_lora(&prompt, lora_a).len(), 3);
    let m2 = pool
        .register_sequence_for_lora(2, &prompt, true, lora_a)
        .unwrap();
    assert_eq!((m2.cached_blocks, m2.cached_tokens), (3, 12));
    pool.free_sequence(2);

    // 3. Same prompt + DIFFERENT LoRA B -> 0% hit (full isolation).
    assert_eq!(pool.match_prompt_prefix_blocks_for_lora(&prompt, lora_b), 0);
    assert!(pool.peek_prefix_hashes_for_lora(&prompt, lora_b).is_empty());
    let m3 = pool
        .register_sequence_for_lora(3, &prompt, true, lora_b)
        .unwrap();
    assert_eq!((m3.cached_blocks, m3.cached_tokens), (0, 0));
    pool.append_slots(3, prompt.len()).unwrap();
    pool.commit_prefix_blocks(3, &prompt);
    pool.free_sequence(3);
    assert_eq!(pool.radix_cached_blocks(), 6);

    // 4. Same prompt + BASE model (lora_hash == 0) -> 0% hit (full isolation from LoRA A & B).
    assert_eq!(pool.match_prompt_prefix_blocks(&prompt), 0);
    assert!(pool.peek_prefix_hashes(&prompt).is_empty());
    let m4 = pool.register_sequence(4, &prompt, true).unwrap();
    assert_eq!((m4.cached_blocks, m4.cached_tokens), (0, 0));
    pool.append_slots(4, prompt.len()).unwrap();
    pool.commit_prefix_blocks(4, &prompt);
    pool.free_sequence(4);
    assert_eq!(pool.radix_cached_blocks(), 9);

    // 5. All three namespaces independently hit 100% on their own blocks and never collide.
    assert_eq!(pool.match_prompt_prefix_blocks(&prompt), 3);
    assert_eq!(pool.match_prompt_prefix_blocks_for_lora(&prompt, lora_a), 3);
    assert_eq!(pool.match_prompt_prefix_blocks_for_lora(&prompt, lora_b), 3);
    assert_eq!(
        pool.compute_block_hashes(&prompt),
        pool.compute_block_hashes_for_lora(&prompt, 0)
    );
    assert_ne!(
        pool.compute_block_hashes(&prompt),
        pool.compute_block_hashes_for_lora(&prompt, lora_a)
    );
    assert_ne!(
        pool.compute_block_hashes_for_lora(&prompt, lora_a),
        pool.compute_block_hashes_for_lora(&prompt, lora_b)
    );
    pool.radix.assert_invariants();
}

#[test]
fn dcp_aligned_allocation_eliminates_prefix_split_and_repeat_parity_drift() {
    // Reproduces the exact RSI-0012 sequence under DCP=2:
    //   1. pre-1 (104 tok = 7 blocks: 6 committed + 1 unhashed tail) leaves an odd next-ID in a flat FIFO.
    //   2. pre-2 (48 tok) shares block 0 with pre-1, splits at block 1, commits block 1.
    //   3. hot-2 + 6 identical repeats (same-1..6) hit blocks 0..1 (32 tok) and allocate logical
    //      block 2 (+ block 3 during decode). Every logical block `lp` MUST map to `phys_id % 2 == lp % 2`.
    let mut pool = PagedKvPool::new(64, 16, true).with_dcp_size(2);
    assert_eq!(pool.dcp_size(), 2);

    let shared_blk0: Vec<i32> = (1..=16).collect();
    let mut pre1 = shared_blk0.clone();
    pre1.extend(100..188); // 104 tokens -> 7 blocks (6 full)
    pool.register_sequence(1, &pre1, true).unwrap();
    pool.append_slots(1, pre1.len()).unwrap();
    let bt_pre1 = pool.block_table(1).unwrap().to_vec();
    assert_eq!(bt_pre1.len(), 7);
    for (lp, &bid) in bt_pre1.iter().enumerate() {
        assert_eq!((bid as usize) % 2, lp % 2, "pre-1 lp={lp} bid={bid}");
    }
    pool.commit_prefix_blocks(1, &pre1);
    pool.free_sequence(1);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    let mut rec2 = shared_blk0;
    rec2.extend(200..232); // 48 tokens -> shares lp=0, splits at lp=1, tail at lp=2
    let m_pre2 = pool.register_sequence(2, &rec2, true).unwrap();
    assert_eq!(m_pre2.cached_blocks, 1);
    // Chunked prefill across split boundary [16]: 16 tokens (lp=1), then 16 tokens (lp=2)
    pool.append_slots(2, 16).unwrap();
    pool.commit_prefix_blocks(2, &rec2[..32]);
    pool.append_slots(2, 16).unwrap();
    let bt_pre2 = pool.block_table(2).unwrap().to_vec();
    assert_eq!(bt_pre2.len(), 3);
    for (lp, &bid) in bt_pre2.iter().enumerate() {
        assert_eq!((bid as usize) % 2, lp % 2, "pre-2 lp={lp} bid={bid}");
    }
    pool.free_sequence(2);

    // hot-2 and 6 identical repeats (same-1..6) hitting 32 cached tokens + 16 uncached + 16 decode:
    for rep in 0..7u64 {
        let sid = 10 + rep;
        let m = pool.register_sequence(sid, &rec2, true).unwrap();
        assert_eq!(m.cached_blocks, 2, "repeat {rep} must hit 2 prefix blocks");
        pool.append_slots(sid, 16).unwrap(); // lp=2 (prompt tail)
        pool.append_slots(sid, 16).unwrap(); // lp=3 (decode extension)
        let bt = pool.block_table(sid).unwrap();
        assert_eq!(bt.len(), 4);
        for (lp, &bid) in bt.iter().enumerate() {
            assert_eq!(
                (bid as usize) % 2,
                lp % 2,
                "repeat {rep} lp={lp} got bid={bid} (parity drift!)"
            );
        }
        pool.free_sequence(sid);
        assert_eq!(pool.free_blocks(), scan_free(&pool));
    }
    pool.radix.assert_invariants();
}

#[test]
fn dcp_aligned_allocation_falls_back_across_shards_at_full_capacity() {
    // 4 blocks total with DCP=2 -> shard 0 has [0, 2], shard 1 has [1, 3].
    // Allocate 4 separate 1-block sequences (all lp=0): first two get even [0, 2],
    // next two MUST seamlessly fall back to odd [1, 3] with zero capacity loss.
    let mut pool = PagedKvPool::new(4, 4, false).with_dcp_size(2);
    let mut assigned = Vec::new();
    for sid in 1..=4u64 {
        pool.register_sequence(sid, &[1, 2, 3], false).unwrap();
        pool.append_slots(sid, 3).unwrap();
        assigned.push(pool.block_table(sid).unwrap()[0]);
        assert_eq!(pool.free_blocks(), scan_free(&pool));
    }
    assert_eq!(assigned, vec![0, 2, 1, 3]);
    assert_eq!(pool.free_blocks(), 0);
    // Pool is truly full now
    pool.register_sequence(5, &[1], false).unwrap();
    assert!(pool.append_slots(5, 1).is_err());
    pool.free_sequence(5);
    // Release all and confirm O(1) count + shard restoration
    for sid in 1..=4u64 {
        pool.free_sequence(sid);
    }
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
}

#[test]
fn commit_prefix_blocks_canonicalizes_duplicate_radix_blocks_and_reclaims_them() {
    // Reproduces the hybrid split-boundary cold-miss case (RSI-0012):
    //   1. Seq 1 caches blocks [0, 1] in RadixTree (no hybrid checkpoint at block 1).
    //   2. Seq 2 shares block 0 but registers with max_prefix_blocks=0 (hybrid miss at block 1),
    //      prefills block 0 into a fresh physical block (e.g., 4), and commits block 0.
    //   3. commit_prefix_blocks MUST switch Seq 2's block_table[0] to canonical block 0,
    //      immediately release duplicate block 4, preserve free_blocks() == scan_free(),
    //      and produce the exact same block_table prefix [0, b1] that Seq 3 (hot hit) observes.
    let mut pool = PagedKvPool::new(16, 4, true).with_dcp_size(2);
    let p1: Vec<i32> = vec![1, 2, 3, 4, 10, 11, 12, 13, 14];
    pool.register_sequence(1, &p1, true).unwrap();
    pool.append_slots(1, p1.len()).unwrap();
    let p1_blk0 = pool.block_table(1).unwrap()[0];
    pool.commit_prefix_blocks(1, &p1);
    pool.free_sequence(1);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    let p2: Vec<i32> = vec![1, 2, 3, 4, 20, 21, 22, 23, 24];
    let m2 = pool.register_sequence_with_limit(2, &p2, 0).unwrap();
    assert_eq!(m2.cached_blocks, 0);
    // Chunk 1: [0..4)
    pool.append_slots(2, 4).unwrap();
    let dup_blk0 = pool.block_table(2).unwrap()[0];
    assert_ne!(dup_blk0, p1_blk0);
    pool.commit_prefix_blocks(2, &p2[..4]);
    // Immediately canonicalized onto p1_blk0 and duplicate block released!
    assert_eq!(pool.block_table(2).unwrap(), &[p1_blk0]);
    assert_eq!(pool.blocks[dup_blk0 as usize].ref_count, 0);
    assert!(!pool.blocks[dup_blk0 as usize].in_radix);
    assert_eq!(pool.blocks[p1_blk0 as usize].ref_count, 1);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Chunk 2: [4..8), commits block 1 under canonical p1_blk0; Chunk 3: [8..9)
    pool.append_slots(2, 4).unwrap();
    pool.commit_prefix_blocks(2, &p2[..8]);
    pool.append_slots(2, 1).unwrap();
    let p2_prefix = pool.block_table(2).unwrap()[..2].to_vec();
    pool.free_sequence(2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Seq 3 hot hit on p2 MUST observe the exact same canonical [p1_blk0, b1]!
    let m3 = pool.register_sequence(3, &p2, true).unwrap();
    assert_eq!(m3.cached_blocks, 2);
    assert_eq!(pool.block_table(3).unwrap(), p2_prefix.as_slice());
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 16);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}
