// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for HybridPrefixCache, SparseCheckpointPolicy, and CheckpointTier.

use super::*;

#[test]
fn gdn_snapshot_slot_alloc_reuse_pin_and_lru_eviction() {
    let mut cache = HybridPrefixCache::new_gdn(16, 3);
    let (s0, s1, s2) = (
        cache.alloc_checkpoint_slot().unwrap(),
        cache.alloc_checkpoint_slot().unwrap(),
        cache.alloc_checkpoint_slot().unwrap(),
    );
    assert_eq!((s0, s1, s2, cache.free_gdn_slots()), (16, 17, 18, 0));
    assert!(
        cache
            .insert_checkpoint(0xA1, 16, HybridStateKind::GdnSlot(s0))
            .is_empty()
    );
    assert!(
        cache
            .insert_checkpoint(0xA2, 32, HybridStateKind::GdnSlot(s1))
            .is_empty()
    );
    assert!(
        cache
            .insert_checkpoint(0xA3, 48, HybridStateKind::GdnSlot(s2))
            .is_empty()
    );

    // Touch 0xA1 so 0xA2 becomes LRU; alloc reclaims slot 17 cleanly.
    assert!(cache.touch(0xA1));
    let reused = cache.alloc_checkpoint_slot().unwrap();
    assert_eq!(reused, 17);
    assert!(!cache.contains(0xA2));
    assert!(
        cache
            .insert_checkpoint(0xA4, 64, HybridStateKind::GdnSlot(reused))
            .is_empty()
    );

    // Pin 0xA3 (LRU) -> inserting 0xA5 must evict unpinned 0xA1 (slot 16) instead.
    assert!(cache.pin(0xA3) && cache.touch(0xA4));
    let evicted = cache.insert_checkpoint(0xA5, 80, HybridStateKind::GdnSlot(19));
    assert_eq!(evicted, vec![HybridStateKind::GdnSlot(16)]);
    assert!(cache.contains(0xA3) && !cache.contains(0xA1) && cache.free_gdn_slots() == 1);
    assert!(cache.unpin(0xA3));
}

#[test]
fn rsi0076_checkpoint_tier_evicts_periodic_before_endpoint_and_protects_endpoints() {
    let mut cache = HybridPrefixCache::new_gdn(10, 3);
    let s0 = cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
        .unwrap();
    cache.insert_checkpoint_with_tier(
        0xE1,
        24576,
        HybridStateKind::GdnSlot(s0),
        CheckpointTier::Endpoint,
    );
    let s1 = cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Periodic)
        .unwrap();
    cache.insert_checkpoint_with_tier(
        0xA1,
        8192,
        HybridStateKind::GdnSlot(s1),
        CheckpointTier::Periodic,
    );
    let s2 = cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
        .unwrap();
    cache.insert_checkpoint_with_tier(
        0xE2,
        24576,
        HybridStateKind::GdnSlot(s2),
        CheckpointTier::Endpoint,
    );
    assert_eq!((cache.endpoint_count(), cache.periodic_count()), (2, 1));

    // Even though 0xE1 is strictly older than 0xA1, a new Endpoint must evict 0xA1 first!
    let s3 = cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
        .unwrap();
    assert_eq!(s3, s1);
    assert!(cache.contains(0xE1) && cache.contains(0xE2) && !cache.contains(0xA1));
    cache.insert_checkpoint_with_tier(
        0xE3,
        24576,
        HybridStateKind::GdnSlot(s3),
        CheckpointTier::Endpoint,
    );
    assert_eq!((cache.endpoint_count(), cache.periodic_count()), (3, 0));

    // Pool is now full of Endpoints: Periodic allocation MUST return None (never displace an Endpoint).
    assert_eq!(
        cache.alloc_checkpoint_slot_with_tier(CheckpointTier::Periodic),
        None
    );
    assert!(cache.contains(0xE1) && cache.contains(0xE2) && cache.contains(0xE3));

    // Endpoint insertion on an existing Periodic hash upgrades its tier to Endpoint.
    let mut cache2 = HybridPrefixCache::new_gdn(20, 2);
    let a = cache2
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Periodic)
        .unwrap();
    cache2.insert_checkpoint_with_tier(
        0x55,
        8192,
        HybridStateKind::GdnSlot(a),
        CheckpointTier::Periodic,
    );
    assert_eq!((cache2.endpoint_count(), cache2.periodic_count()), (0, 1));
    cache2.insert_checkpoint_with_tier(
        0x55,
        8192,
        HybridStateKind::GdnSlot(a),
        CheckpointTier::Endpoint,
    );
    assert_eq!((cache2.endpoint_count(), cache2.periodic_count()), (1, 0));
}

#[test]
fn deepseek_v41_compact_boundary_hit_miss_and_byte_budget() {
    let mut cache = HybridPrefixCache::new_compact(8, 256);
    let (b1, b2, b3) = (vec![0x11u8; 100], vec![0x22u8; 100], vec![0x33u8; 100]);
    assert!(
        cache
            .insert_checkpoint(1001, 16, HybridStateKind::CompactBoundary(b1))
            .is_empty()
    );
    assert!(
        cache
            .insert_checkpoint(1002, 32, HybridStateKind::CompactBoundary(b2.clone()))
            .is_empty()
    );
    assert_eq!(cache.boundary_bytes_used(), 200);

    // 3rd 100B snapshot exceeds 256B cap -> evicts LRU 1001.
    assert_eq!(
        cache
            .insert_checkpoint(1003, 48, HybridStateKind::CompactBoundary(b3))
            .len(),
        1
    );
    assert!(!cache.contains(1001) && cache.boundary_bytes_used() == 200);

    let (matched, entry) = cache.lookup_longest_prefix(&[1001, 1002, 9999]).unwrap();
    assert_eq!((matched, entry.token_count), (2, 32));
    assert_eq!(entry.state, HybridStateKind::CompactBoundary(b2));
    assert!(cache.lookup_longest_prefix(&[7777, 8888]).is_none());

    let st = cache.stats();
    assert_eq!(
        (st.hits, st.misses, st.cached_blocks, st.matched_tokens),
        (1, 1, 2, 32)
    );
    assert!((st.hit_rate() - 0.5).abs() < 1e-12);
}

#[test]
fn synchronized_eviction_and_prefix_limit_with_paged_kv_pool() {
    let mut kv = PagedKvPool::new(4, 4, true);
    let mut hybrid = HybridPrefixCache::new_gdn(100, 4);

    let prompt1: Vec<i32> = (0..10).collect();
    kv.register_sequence(1, &prompt1, true).unwrap();
    kv.append_slots(1, 10).unwrap();
    kv.commit_prefix_blocks(1, &prompt1);
    let hashes = kv.compute_block_hashes(&prompt1);
    assert_eq!(kv.sequence_last_block_hash(1), Some((2, hashes[1])));

    let (s0, s1) = (
        hybrid.alloc_checkpoint_slot().unwrap(),
        hybrid.alloc_checkpoint_slot().unwrap(),
    );
    hybrid.insert_checkpoint(hashes[0], 4, HybridStateKind::GdnSlot(s0));
    hybrid.insert_checkpoint(hashes[1], 8, HybridStateKind::GdnSlot(s1));
    kv.free_sequence(1);

    let mut prompt2: Vec<i32> = (0..8).collect();
    prompt2.extend_from_slice(&[50, 51, 52]);
    let resident = kv.peek_prefix_hashes(&prompt2);
    assert_eq!(resident, hashes);
    let (m2, e2) = hybrid.lookup_longest_prefix_mut(&kv, &resident).unwrap();
    assert_eq!((m2, &e2.state), (2, &HybridStateKind::GdnSlot(s1)));
    assert_eq!(
        kv.register_sequence_with_limit(2, &prompt2, m2)
            .unwrap()
            .cached_tokens,
        8
    );
    kv.free_sequence(2);

    hybrid.invalidate_hash(hashes[1]);
    assert_eq!(hybrid.free_gdn_slots(), 3);
    let (m3, _) = hybrid.lookup_longest_prefix_mut(&kv, &resident).unwrap();
    assert_eq!(m3, 1);
    assert_eq!(
        kv.register_sequence_with_limit(3, &prompt2, m3)
            .unwrap()
            .cached_blocks,
        1
    );
    kv.free_sequence(3);

    let other: Vec<i32> = (200..216).collect();
    kv.register_sequence(4, &other, true).unwrap();
    kv.append_slots(4, 16).unwrap();
    assert!(!kv.last_evicted_hashes().is_empty());
    assert_eq!(hybrid.sync_evictions(&mut kv), 1);
    assert!(
        hybrid.is_empty() && hybrid.free_gdn_slots() == 4 && kv.last_evicted_hashes().is_empty()
    );

    assert!(
        hybrid
            .lookup_longest_prefix_with_pool(&kv, &hashes)
            .is_none()
    );
    let st = hybrid.stats();
    assert_eq!((st.hits, st.misses, st.matched_tokens), (2, 1, 12));
    assert!((st.hit_rate() - (2.0 / 3.0)).abs() < 1e-12);
}

#[test]
fn sparse_checkpoint_policy_plans_split_replay_and_grid_aligned_boundaries() {
    let policy = SparseCheckpointPolicy::default();

    // 32K cold prompt with 16-token KV blocks: ONLY end-of-prompt replay boundary (no 16-tok chop!).
    assert_eq!(policy.plan_boundaries(32768, 16, 0, &[]), vec![32752]);

    // Shared-prefix RadixTree split boundary at 1024 + replay at 1520 (ignores unaligned & <= cached).
    assert_eq!(
        policy.plan_boundaries(1536, 16, 0, &[1024, 513, 1520, 1536]),
        vec![1024, 1520]
    );
    assert_eq!(policy.plan_boundaries(1536, 16, 1024, &[1024]), vec![1520]);
    // Short prompt <= block_size produces no checkpoint boundaries.
    assert!(policy.plan_boundaries(16, 16, 0, &[]).is_empty());

    // Explicit periodic retention snaps to exact multiple of block_size (V1 grid % block == 0).
    let periodic = policy.with_retention_interval(8192);
    assert_eq!(
        periodic.plan_boundaries(20000, 16, 0, &[1024]),
        vec![1024, 8192, 16384, 19984]
    );
    let unaligned_grid = policy.with_retention_interval(50); // snaps down to 48 (3 * 16)
    assert_eq!(
        unaligned_grid.plan_boundaries(110, 16, 0, &[]),
        vec![48, 96]
    );

    // 1-block split stubs past `cached_tokens` (`< 2 * block_size`) are suppressed to avoid
    // spurious M=16 decode-path chops (`RSI-0060`, `RSI-0012`), while >= 2-block splits and the
    // prompt's own replay endpoint are preserved.
    assert_eq!(policy.plan_boundaries(1077, 16, 1008, &[1024]), vec![1072]);
    assert_eq!(policy.plan_boundaries(54, 16, 0, &[16]), vec![48]);
    assert_eq!(
        policy.plan_boundaries(1077, 16, 1008, &[1040]),
        vec![1040, 1072]
    );
    assert_eq!(policy.plan_boundaries(1025, 16, 1008, &[1024]), vec![1024]);
}
