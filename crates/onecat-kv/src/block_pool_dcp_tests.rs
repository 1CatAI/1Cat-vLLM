// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for DCP2-parity-preserving RadixCache eviction.

use super::PagedKvPool;

fn scan_free(pool: &PagedKvPool) -> usize {
    pool.blocks.iter().filter(|b| b.ref_count == 0).count()
}

#[test]
fn dcp2_radix_eviction_preserves_exact_parity_when_lru_leaf_has_opposite_parity() {
    // 6 blocks total (`0..6`), block_size=4, DCP=2 -> shards {0, 2, 4} (even) and {1, 3, 5} (odd).
    let mut pool = PagedKvPool::new(6, 4, true).with_dcp_size(2);

    // Fill all 6 blocks across 3 distinct 2-block prefixes in RadixCache so `free_unhashed_count`
    // drops to 0. Each 2-block sequence takes [even, odd], so LRU leaf eviction pops an ODD block
    // first (`lp=1` leaf tail before `lp=0` root!).
    for seq in 1..=3u64 {
        let base = (seq as i32) * 100;
        let prompt: Vec<i32> = (0..8).map(|i| base + i).collect();
        pool.register_sequence(seq, &prompt, true).unwrap();
        pool.append_slots(seq, prompt.len()).unwrap();
        pool.commit_prefix_blocks(seq, &prompt);
        let bt = pool.block_table(seq).unwrap();
        assert_eq!(bt.len(), 2);
        assert_eq!((bt[0] as usize) % 2, 0);
        assert_eq!((bt[1] as usize) % 2, 1);
        pool.free_sequence(seq);
    }
    assert_eq!(pool.free_unhashed_count, 0);
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    // Allocate a new 4-block sequence (16 tokens): without parity-preserving eviction, `lp=0`
    // would receive the first evicted ODD leaf block (breaking DCP2 parity!). With the parity
    // loop, the evicted odd block lands in shard 1 and the next evicted even block satisfies
    // `lp=0`, then `lp=1` immediately reuses the parked odd block in shard 1.
    let new_prompt: Vec<i32> = (0..16).map(|i| 900 + i).collect();
    pool.register_sequence(10, &new_prompt, true).unwrap();
    pool.append_slots(10, new_prompt.len()).unwrap();
    let bt = pool.block_table(10).unwrap().to_vec();
    assert_eq!(bt.len(), 4);
    for (lp, &phys_id) in bt.iter().enumerate() {
        assert_eq!(
            (phys_id as usize) % 2,
            lp % 2,
            "DCP2 eviction parity broken at lp={lp}: got phys_id={phys_id}"
        );
    }
    assert_eq!(pool.free_blocks(), 2);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    pool.commit_prefix_blocks(10, &new_prompt);
    pool.free_sequence(10);
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}

#[test]
fn dcp2_eviction_falls_back_cleanly_when_only_opposite_parity_remains_evictable() {
    // 4 blocks total (`0..4`), DCP=2. Pin both EVEN blocks (`0`, `2`) in active sequences while
    // caching an ODD block (`1`) in RadixCache; verify a new `lp=0` allocation still succeeds by
    // falling back to an available odd block instead of falsely reporting OOM.
    let mut pool = PagedKvPool::new(4, 4, true).with_dcp_size(2);
    // Seq 1 takes [0, 1], commits [0, 1] to RadixCache, and keeps active pin on block 0 via Seq 2.
    let p1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
    pool.register_sequence(1, &p1, true).unwrap();
    pool.append_slots(1, p1.len()).unwrap();
    pool.commit_prefix_blocks(1, &p1);
    pool.free_sequence(1);

    // Pin even block 0 via Seq 2 (5 tokens -> hits block 0, allocates odd block 3 for lp=1),
    // and pin even block 2 via Seq 3 (3 tokens -> allocates even block 2 for lp=0).
    let p2 = vec![1, 2, 3, 4, 99];
    let m2 = pool.register_sequence(2, &p2, true).unwrap();
    assert_eq!(m2.cached_blocks, 1);
    pool.append_slots(2, 1).unwrap(); // takes odd block 3
    let p3 = vec![50, 51, 52];
    pool.register_sequence(3, &p3, true).unwrap();
    pool.append_slots(3, 3).unwrap(); // takes even block 2

    // Only odd block 1 remains (evictable in RadixCache); both even blocks (0, 2) are pinned!
    assert_eq!(pool.free_blocks(), 1);
    let p4 = vec![70, 71, 72];
    pool.register_sequence(4, &p4, true).unwrap();
    pool.append_slots(4, 3).unwrap();
    assert_eq!(pool.block_table(4).unwrap(), &[1]);
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.free_blocks(), scan_free(&pool));

    for sid in 2..=4u64 {
        pool.free_sequence(sid);
    }
    assert_eq!(pool.free_blocks(), 4);
    assert_eq!(pool.free_blocks(), scan_free(&pool));
    pool.radix.assert_invariants();
}
