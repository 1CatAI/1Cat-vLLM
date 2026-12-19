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

#[test]
fn sglang_superseded_parent_demotion_and_fork_auto_promotion() {
    let mut cache = HybridPrefixCache::new_gdn(100, 8);

    // Paused 195K session anchored at 0xLONG (slot 100).
    let s_long = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        0x1000,
        195_888,
        HybridStateKind::GdnSlot(s_long),
        CheckpointTier::Endpoint,
        false,
        195_888,
    );

    // Shared system prompt fork at 0xSYS (1,936 tokens, is_fork=true).
    let s_sys = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        0x2000,
        1_936,
        HybridStateKind::GdnSlot(s_sys),
        CheckpointTier::Endpoint,
        true,
        1_936,
    );

    // Fast multi-turn Agent runs 25 linear turns (3x pool capacity!) extending 0xA001 -> 0xA025.
    let mut prev_hash = 0x2000u64; // starts from shared system prompt fork!
    for turn in 1..=25u64 {
        let cur_hash = 0xA000 + turn;
        let slot = cache.alloc_checkpoint_slot().unwrap();
        let tok_cnt = 16_000 + (turn as usize) * 512;
        cache.insert_checkpoint_with_meta(
            cur_hash,
            tok_cnt,
            HybridStateKind::GdnSlot(slot),
            CheckpointTier::Endpoint,
            false,
            tok_cnt,
        );
        cache.mark_parent_extended(prev_hash, cur_hash);
        prev_hash = cur_hash;
    }

    // Shared system prompt fork (`is_fork=true`) MUST NEVER be demoted to Superseded!
    assert_eq!(cache.get(0x2000).unwrap().tier, CheckpointTier::Endpoint);
    assert!(cache.get(0x2000).unwrap().is_fork);
    // Paused 195K session MUST survive all 25 fast-agent turns because superseded turns yield first!
    assert!(
        cache.contains(0x1000),
        "paused 195K session must survive fast multi-turn linear churn"
    );
    assert!(cache.contains(0xA000 + 25));
    // Only 3 active Endpoints (0x1000, 0x2000, 0xA025); remaining 5 slots are Superseded history.
    assert_eq!(cache.endpoint_count(), 3);
    assert_eq!(cache.superseded_count(), 5);

    // Branching a second distinct child from an Endpoint auto-promotes it to a protected Fork!
    let s_b1 = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint(0xB001, 8_192, HybridStateKind::GdnSlot(s_b1));
    cache.mark_parent_extended(0xA000 + 25, 0xB001);
    assert_eq!(
        cache.get(0xA000 + 25).unwrap().tier,
        CheckpointTier::Superseded
    );
    let s_b2 = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint(0xB002, 8_192, HybridStateKind::GdnSlot(s_b2));
    cache.mark_parent_extended(0xA000 + 25, 0xB002);
    assert!(cache.get(0xA000 + 25).unwrap().is_fork);
    assert_eq!(
        cache.get(0xA000 + 25).unwrap().tier,
        CheckpointTier::Endpoint
    );
}

#[test]
fn sglang_flashstates_state_cost_protects_long_endpoint_and_periodic_reserve() {
    // Production-scale 64-slot pool reserves 8 slots (`64 / 8`) for Periodic mid-prompt fallback.
    let mut cache = HybridPrefixCache::new_gdn(10, 64);
    assert_eq!(cache.periodic_reserve(), 8);

    // Insert 1 paused 195K long session endpoint + 8 periodic checkpoints (8K..64K).
    let s_long = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        0x1950,
        195_888,
        HybridStateKind::GdnSlot(s_long),
        CheckpointTier::Endpoint,
        false,
        195_888,
    );
    for p in 1..=8usize {
        let sp = cache
            .alloc_checkpoint_slot_with_tier(CheckpointTier::Periodic)
            .unwrap();
        cache.insert_checkpoint_with_meta(
            0xF000 + p as u64,
            p * 8_192,
            HybridStateKind::GdnSlot(sp),
            CheckpointTier::Periodic,
            false,
            8_192,
        );
    }

    // Flood 120 short 2K independent prompts (nearly 2x pool capacity!):
    // - FlashStates `state_cost` keeps the 195K endpoint alive (evicts 2K low-cost entries first).
    // - Periodic reserve keeps all 8 Periodic mid-prompt checkpoints alive (never starved to 0!).
    for i in 1..=120u64 {
        let s = cache.alloc_checkpoint_slot().unwrap();
        cache.insert_checkpoint_with_meta(
            0x50000 + i,
            2_048,
            HybridStateKind::GdnSlot(s),
            CheckpointTier::Endpoint,
            false,
            2_048,
        );
    }
    assert!(
        cache.contains(0x1950),
        "FlashStates state_cost must protect paused 195K session from 2K short-prompt storm"
    );
    assert_eq!(
        cache.periodic_count(),
        8,
        "Periodic reserve floor must prevent Endpoint traffic from starving Periodic to zero"
    );
    assert_eq!(cache.len() + cache.free_gdn_slots(), 64);

    // Aging guarantee: truly abandoned 195K session still ages out once enough higher-cost work runs!
    for i in 1..=120u64 {
        let s = cache.alloc_checkpoint_slot().unwrap();
        cache.insert_checkpoint_with_meta(
            0x90000 + i,
            195_888,
            HybridStateKind::GdnSlot(s),
            CheckpointTier::Endpoint,
            false,
            195_888,
        );
    }
    assert!(
        !cache.contains(0x1950),
        "GDSF aging clock must eventually expire an abandoned 195K session"
    );
}

#[test]
fn touch_resident_ancestors_fast_refreshes_arbitrary_split_forks_and_skips_superseded() {
    let mut cache = HybridPrefixCache::new_gdn(0, 8);
    // Block hashes for a 1000-block prompt (block_size = 16 -> 16,000 tokens).
    let resident: Vec<u64> = (1..=1000u64).map(|b| b * 0x9E37).collect();

    // Shared system prompt fork at 1,936 tokens (block 121 -> index 120, NOT a multiple of 8192!).
    let s_fork = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        resident[120],
        121 * 16,
        HybridStateKind::GdnSlot(s_fork),
        CheckpointTier::Endpoint,
        true,
        121 * 16,
    );
    // Superseded linear parent at 4,096 tokens (block 256 -> index 255).
    let s_sup = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        resident[255],
        256 * 16,
        HybridStateKind::GdnSlot(s_sup),
        CheckpointTier::Superseded,
        false,
        256 * 16,
    );
    // Periodic midpoint at 8,192 tokens (block 512 -> index 511).
    let s_per = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint_with_meta(
        resident[511],
        512 * 16,
        HybridStateKind::GdnSlot(s_per),
        CheckpointTier::Periodic,
        false,
        8_192,
    );

    let fork_tick_before = cache.get(resident[120]).unwrap().lru_tick;
    let sup_tick_before = cache.get(resident[255]).unwrap().lru_tick;
    let per_tick_before = cache.get(resident[511]).unwrap().lru_tick;

    cache.touch_resident_ancestors_fast(&resident, 900, 16);

    assert!(cache.get(resident[120]).unwrap().lru_tick > fork_tick_before);
    assert_eq!(cache.get(resident[120]).unwrap().hit_count, 2);
    assert!(cache.get(resident[511]).unwrap().lru_tick > per_tick_before);
    assert_eq!(
        cache.get(resident[255]).unwrap().lru_tick,
        sup_tick_before,
        "Superseded turns must NOT be refreshed by ancestor touches"
    );
}

#[test]
fn eviction_policy_lru_vs_state_cost_and_checkpoint_levels() {
    // 1. Pure LRU policy evicts an older 195K entry strictly before newer 2K entries.
    let mut lru = HybridPrefixCache::new_gdn(0, 4);
    lru.set_eviction_policy(RadixEvictionPolicy::Lru);
    let s0 = lru.alloc_checkpoint_slot().unwrap();
    lru.insert_checkpoint_with_meta(
        0x1950,
        195_888,
        HybridStateKind::GdnSlot(s0),
        CheckpointTier::Endpoint,
        false,
        195_888,
    );
    for i in 1..=4u64 {
        let s = lru.alloc_checkpoint_slot().unwrap();
        lru.insert_checkpoint_with_meta(
            0x2000 + i,
            2_048,
            HybridStateKind::GdnSlot(s),
            CheckpointTier::Endpoint,
            false,
            2_048,
        );
    }
    assert!(
        !lru.contains(0x1950),
        "RadixEvictionPolicy::Lru must evict oldest entry regardless of token length"
    );
    let detached = lru.drain_detached_evictions();
    assert_eq!(detached.len(), 1);
    assert_eq!(detached[0].block_hash, 0x1950);

    // 2. HybridCheckpointLevel::Minimal zeroes periodic reserve and interval; Chunked skips Superseded demotion.
    let mut min_cache = HybridPrefixCache::new_gdn(0, 64);
    assert_eq!(min_cache.periodic_reserve(), 8);
    min_cache.set_checkpoint_level(HybridCheckpointLevel::Minimal);
    assert_eq!(min_cache.periodic_reserve(), 0);
    assert_eq!(min_cache.policy().retention_interval_tokens, 0);

    let mut chunked = HybridPrefixCache::new_gdn(0, 64);
    chunked.set_checkpoint_level(HybridCheckpointLevel::Chunked);
    let sc1 = chunked.alloc_checkpoint_slot().unwrap();
    chunked.insert_checkpoint(0xA1, 4096, HybridStateKind::GdnSlot(sc1));
    chunked.mark_parent_extended(0xA1, 0xA2);
    assert_eq!(
        chunked.get(0xA1).unwrap().tier,
        CheckpointTier::Endpoint,
        "Level 3 (Chunked) must retain linear parent as Endpoint without Superseded demotion"
    );
    // 2nd distinct child STILL promotes to Fork in Level 3!
    chunked.mark_parent_extended(0xA1, 0xA3);
    assert!(chunked.get(0xA1).unwrap().is_fork);

    // 3. Session soft-protection keeps latest 2 turns as Endpoint and demotes 3rd oldest to Superseded.
    let mut sess = HybridPrefixCache::new_gdn(0, 16);
    for (idx, h) in [0x5101u64, 0x5102, 0x5103].into_iter().enumerate() {
        let slot = sess.alloc_checkpoint_slot().unwrap();
        sess.insert_checkpoint(h, (idx + 1) * 4096, HybridStateKind::GdnSlot(slot));
        sess.record_session_checkpoint(42, h);
    }
    assert_eq!(sess.get(0x5101).unwrap().tier, CheckpointTier::Superseded);
    assert_eq!(sess.get(0x5102).unwrap().tier, CheckpointTier::Endpoint);
    assert_eq!(sess.get(0x5103).unwrap().tier, CheckpointTier::Endpoint);
    let tm = sess.tier_metrics();
    assert_eq!(
        (
            tm.capacity,
            tm.free_slots,
            tm.endpoint_count,
            tm.superseded_count
        ),
        (16, 13, 2, 1)
    );
}

#[test]
fn paged_kv_pool_and_hybrid_cache_unit_eviction_reclaims_exclusive_kv_and_offloads_to_l2() {
    let mut pool = PagedKvPool::new(16, 4, true);
    pool.enable_state_unit_eviction();
    pool.enable_hicache(1024 * 1024, 1024);
    let mut hc = HybridPrefixCache::new_gdn(10, 2);

    // Register 2 distinct 16-token prompts (4 KV blocks each) occupying both GDN slots.
    let p1: Vec<i32> = (1..=16).collect();
    let p2: Vec<i32> = (101..=116).collect();
    let p3: Vec<i32> = (201..=216).collect();

    for (seq_id, prompt) in [(1u64, &p1), (2u64, &p2)] {
        pool.register_sequence(seq_id, prompt, true).unwrap();
        pool.append_slots(seq_id, prompt.len()).unwrap();
        pool.commit_prefix_blocks(seq_id, prompt);
        let (_, last_h) = pool.sequence_last_block_hash(seq_id).unwrap();
        let slot = hc.alloc_checkpoint_slot().unwrap();
        hc.insert_checkpoint(last_h, prompt.len(), HybridStateKind::GdnSlot(slot));
        assert!(pool.attach_state_anchor(last_h));
        pool.free_sequence(seq_id);
    }
    assert_eq!(pool.radix_cached_blocks(), 8);

    // 3rd prompt forces slot eviction of p1 -> Unit Eviction MUST immediately reclaim all 4 KV
    // blocks of p1 back into unhashed free shards AND offload p1's KV+GDN snapshot atomically to L2!
    let _slot3 = hc.alloc_checkpoint_slot().unwrap();
    let detached = hc.drain_detached_evictions();
    assert_eq!(detached.len(), 1);
    let reclaimed =
        pool.reclaim_unit_evicted_state(detached[0].block_hash, &detached[0].state, true);
    assert_eq!(reclaimed, 4);
    assert_eq!(pool.radix_cached_blocks(), 4);
    assert_eq!(pool.unit_evictions(), 1);
    assert_eq!(pool.unit_kv_blocks_reclaimed(), 4);
    assert!(
        pool.hicache()
            .unwrap()
            .has_gdn_snapshot(detached[0].block_hash)
    );
    assert!(!pool.take_evict_ops().is_empty());

    // Confirm p3 registers cleanly with zero orphan KV remaining.
    pool.register_sequence(3, &p3, true).unwrap();
    pool.free_sequence(3);
}

#[test]
fn issue_1937_pinned_gdn_checkpoint_not_overwritten_by_duplicate_insert() {
    let mut hc = HybridPrefixCache::new_gdn(10, 4);
    let slot_a = hc.alloc_checkpoint_slot().unwrap();
    let slot_b = hc.alloc_checkpoint_slot().unwrap();
    hc.insert_checkpoint(0xBEEF, 64, HybridStateKind::GdnSlot(slot_a));
    assert!(hc.pin(0xBEEF));

    // Re-inserting a new GDN slot for the same pinned block hash must keep `slot_a` intact
    // (preventing in-flight restore UAF) and recycle the redundant `slot_b`.
    hc.insert_checkpoint(0xBEEF, 64, HybridStateKind::GdnSlot(slot_b));
    assert_eq!(
        hc.get(0xBEEF).unwrap().state,
        HybridStateKind::GdnSlot(slot_a)
    );
    assert_eq!(hc.free_gdn_slots(), 3);
    hc.unpin(0xBEEF);
}
