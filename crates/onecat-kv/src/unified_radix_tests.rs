// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests and invariant checker for UnifiedRadixCache & FlashStates Unit Eviction.

use std::collections::{BTreeSet, HashMap};

use super::*;

impl UnifiedRadixCache {
    pub(crate) fn assert_invariants(&self) {
        let (mut scanned_blocks, mut scanned_evict, mut scanned_nodes) = (0, 0, 0);
        let (mut expected_hashes, mut expected_leaves) = (HashMap::new(), BTreeSet::new());
        let mut total_node_states = 0usize;
        for (id, slot) in self.nodes.iter().enumerate() {
            let Some(node) = slot else {
                continue;
            };
            if id == ROOT_ID {
                assert!(
                    node.parent.is_none()
                        && node.keys.is_empty()
                        && node.blocks.is_empty()
                        && node.state_count == 0
                );
                continue;
            }
            scanned_nodes += 1;
            assert!(!node.keys.is_empty() && node.keys.len() == node.blocks.len());
            let pid = node.parent.expect("non-root must have parent");
            assert_eq!(
                self.node(pid)
                    .expect("parent node")
                    .children
                    .get(&node.keys[0]),
                Some(&id)
            );
            let actual_states = node
                .keys
                .iter()
                .filter(|k| self.state_anchors.contains(k))
                .count();
            assert_eq!(
                actual_states as u32, node.state_count,
                "node {id} state_count drift"
            );
            total_node_states += actual_states;

            scanned_blocks += node.blocks.len();
            if node.lock_ref == 0 {
                scanned_evict += node.blocks.len();
                if node.children.is_empty() {
                    let rank = self.leaf_evict_rank(node);
                    expected_leaves.insert((rank, node.last_access_tick, id));
                }
                for &cid in node.children.values() {
                    assert_eq!(
                        self.node(cid).expect("child node").lock_ref,
                        0,
                        "unpinned parent {id} has pinned child {cid}"
                    );
                }
            }
            for &k in &node.keys {
                assert!(expected_hashes.insert(k, id).is_none(), "duplicate key {k}");
            }
        }
        assert_eq!(
            (scanned_nodes, scanned_blocks, scanned_evict),
            (self.live_nodes, self.total_blocks, self.evictable_blocks)
        );
        assert_eq!(expected_hashes, self.hash_to_node);
        assert_eq!(expected_leaves, self.evictable_leaves);
        assert_eq!(total_node_states, self.state_anchors.len());
    }
}

#[test]
fn compressed_edge_split_and_match_prefix_len() {
    let mut tree = UnifiedRadixCache::new();
    let k1 = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4);
    let (leaf1, adopted) = tree.insert_from(None, k1.as_slice(), &[10, 11, 12], false);
    assert!(leaf1.is_some() && adopted == vec![true, true, true]);
    assert_eq!(
        (
            tree.live_node_count(),
            tree.total_cached_blocks(),
            tree.evictable_blocks()
        ),
        (1, 3, 3)
    );
    tree.assert_invariants();

    // Sequence 2 shares first 2 blocks then diverges -> splits compressed edge at 2.
    let k2 = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102], 4);
    assert_eq!(tree.match_prefix_len(k2.as_slice()), 2);
    assert_eq!(tree.detect_split_boundaries(k2.as_slice()), vec![2]);

    let m2 = tree.match_and_pin(k2.as_slice(), 3);
    assert_eq!(m2.blocks, vec![10, 11]);
    assert_eq!((tree.live_node_count(), tree.evictable_blocks()), (2, 1));
    tree.assert_invariants();

    let (leaf2, adopted2) = tree.insert_from(m2.last_node, &k2.as_slice()[2..], &[20], true);
    assert_eq!(adopted2, vec![true]);
    assert_eq!(
        (
            tree.live_node_count(),
            tree.total_cached_blocks(),
            tree.evictable_blocks()
        ),
        (3, 4, 1)
    );
    tree.assert_invariants();

    tree.dec_lock_ref(leaf2.unwrap());
    assert_eq!(tree.evictable_blocks(), 4);
    assert_eq!(tree.detect_split_boundaries(k1.as_slice()), vec![2]);
    tree.assert_invariants();
}

#[test]
fn leaf_first_tree_lru_never_evicts_parent_before_children() {
    let mut tree = UnifiedRadixCache::new();
    let ka = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8], 2);
    let kb = PrefixKey::from_tokens(&[1, 2, 3, 4, 50, 51, 52, 53], 2);
    tree.insert_from(None, ka.as_slice(), &[10, 11, 12, 13], false);
    tree.insert_from(None, kb.as_slice(), &[90, 91, 22, 23], false);
    assert_eq!(tree.live_node_count(), 3);
    tree.assert_invariants();

    let ev1 = tree.evict_blocks(1);
    assert_eq!(
        (ev1.block_ids, ev1.hashes),
        (vec![13], vec![ka.as_slice()[3]])
    );
    assert!(tree.contains_hash(ka.as_slice()[0]) && tree.contains_hash(ka.as_slice()[2]));
    assert!(!tree.contains_hash(ka.as_slice()[3]));
    tree.assert_invariants();

    let mb = tree.match_and_pin(kb.as_slice(), 4);
    assert_eq!(mb.blocks, vec![10, 11, 22, 23]);
    assert_eq!(tree.evict_blocks(4).block_ids, vec![12]);
    assert_eq!(tree.evictable_blocks(), 0);
    assert!(tree.contains_hash(ka.as_slice()[0]) && tree.contains_hash(ka.as_slice()[1]));
    tree.assert_invariants();

    tree.dec_lock_ref(mb.last_node.unwrap());
    assert_eq!(tree.evict_blocks(4).block_ids, vec![23, 22, 11, 10]);
    assert_eq!((tree.total_cached_blocks(), tree.live_node_count()), (0, 0));
    tree.assert_invariants();
}

#[test]
fn multimodal_image_hash_prefix_isolation() {
    let mut tree = UnifiedRadixCache::new();
    let tokens = [1, 2, 3, 4, 999, 999, 999, 999, 10, 11, 12, 13];
    let key_img_a = PrefixKey::from_tokens_with_images(&tokens, &[(4, 8, 0xAAAA_1111)], 4);
    let key_img_b = PrefixKey::from_tokens_with_images(&tokens, &[(4, 8, 0xBBBB_2222)], 4);
    let key_text = PrefixKey::from_tokens(&tokens, 4);

    assert_eq!(key_img_a.as_slice()[0], key_img_b.as_slice()[0]);
    assert_eq!(key_img_a.as_slice()[0], key_text.as_slice()[0]);
    assert_ne!(key_img_a.as_slice()[1], key_img_b.as_slice()[1]);
    assert_ne!(key_img_a.as_slice()[1], key_text.as_slice()[1]);

    let ptoks = [
        PrefixToken::Text(1),
        PrefixToken::Text(2),
        PrefixToken::Text(3),
        PrefixToken::Text(4),
        PrefixToken::ImageHash(mix_image_patch_hash(0xAAAA_1111, 4, 0)),
        PrefixToken::ImageHash(mix_image_patch_hash(0xAAAA_1111, 4, 1)),
        PrefixToken::ImageHash(mix_image_patch_hash(0xAAAA_1111, 4, 2)),
        PrefixToken::ImageHash(mix_image_patch_hash(0xAAAA_1111, 4, 3)),
        PrefixToken::Text(10),
        PrefixToken::Text(11),
        PrefixToken::Text(12),
        PrefixToken::Text(13),
    ];
    assert_eq!(PrefixKey::from_prefix_tokens(&ptoks, 4), key_img_a);

    let toks_r = [1, 2, 3, 4, 999, 999, 999, 999, 999, 999, 999, 999];
    let key_resized = PrefixKey::from_tokens_with_images(&toks_r, &[(4, 12, 0xAAAA_1111)], 4);
    assert_eq!(key_resized.as_slice()[0], key_img_a.as_slice()[0]);
    assert_ne!(key_resized.as_slice()[1], key_img_a.as_slice()[1]);

    let key_shifted = PrefixKey::from_tokens_with_images(&toks_r, &[(2, 10, 0xAAAA_1111)], 4);
    assert_ne!(key_shifted.as_slice()[1], key_resized.as_slice()[1]);

    tree.insert_from(None, key_img_a.as_slice(), &[1, 2, 3], false);
    assert_eq!(tree.match_prefix_len(key_img_b.as_slice()), 1);
    assert_eq!(tree.match_prefix_len(key_resized.as_slice()), 1);
    let tokens_a2 = [1, 2, 3, 4, 999, 999, 999, 999, 77, 78, 79, 80];
    let key_img_a2 = PrefixKey::from_tokens_with_images(&tokens_a2, &[(4, 8, 0xAAAA_1111)], 4);
    assert_eq!(tree.match_prefix_len(key_img_a2.as_slice()), 2);
    tree.assert_invariants();
}

#[test]
fn lora_namespace_isolates_base_and_distinct_adapters_in_radix_tree() {
    let mut tree = UnifiedRadixCache::new();
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let hash_a = lora_adapter_hash("lora_a");
    let hash_b = lora_adapter_hash("lora_b");
    assert_eq!(root_prefix_seed(0), PREFIX_HASH_SEED);
    assert_ne!(root_prefix_seed(hash_a), PREFIX_HASH_SEED);
    assert_ne!(root_prefix_seed(hash_a), root_prefix_seed(hash_b));

    let key_base = PrefixKey::from_tokens(&tokens, 4);
    let key_base_zero = PrefixKey::from_tokens_for_lora(&tokens, 4, 0);
    assert_eq!(key_base, key_base_zero);

    let key_a = PrefixKey::from_tokens_for_lora(&tokens, 4, hash_a);
    let key_b = PrefixKey::from_tokens_for_lora(&tokens, 4, hash_b);
    assert_ne!(key_base.as_slice()[0], key_a.as_slice()[0]);
    assert_ne!(key_a.as_slice()[0], key_b.as_slice()[0]);

    tree.insert_from(None, key_a.as_slice(), &[10, 11, 12], false);
    assert_eq!(tree.match_prefix_len(key_a.as_slice()), 3);
    assert_eq!(tree.match_prefix_len(key_b.as_slice()), 0);
    assert_eq!(tree.match_prefix_len(key_base.as_slice()), 0);

    tree.insert_from(None, key_base.as_slice(), &[20, 21, 22], false);
    tree.insert_from(None, key_b.as_slice(), &[30, 31, 32], false);
    assert_eq!(tree.match_prefix_len(key_a.as_slice()), 3);
    assert_eq!(tree.match_prefix_len(key_b.as_slice()), 3);
    assert_eq!(tree.match_prefix_len(key_base.as_slice()), 3);
    assert_eq!(tree.live_node_count(), 3);
    assert_eq!(tree.total_cached_blocks(), 9);
    tree.assert_invariants();
}

#[test]
fn hot_entries_top_k_matches_full_hot_entries_prefix() {
    let mut tree = UnifiedRadixCache::new();
    let keys_a: Vec<u64> = (1u64..=120)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let blks_a: Vec<i32> = (0..120).collect();
    let (leaf_a, _) = tree.insert_from(None, &keys_a, &blks_a, true);

    let mut keys_b = keys_a[..20].to_vec();
    keys_b.extend((121u64..=200).map(|i| i.wrapping_mul(0xBF58_476D_1CE4_E5B9)));
    let blks_b: Vec<i32> = (0..100).collect();
    let _leaf_b = tree.insert_from(None, &keys_b, &blks_b, false);

    let keys_c: Vec<u64> = (300u64..=340)
        .map(|i| i.wrapping_mul(0x94D0_49BB_1331_11EB))
        .collect();
    let blks_c: Vec<i32> = (200..241).collect();
    let _leaf_c = tree.insert_from(None, &keys_c, &blks_c, false);

    let full = tree.hot_entries();
    for k in [0, 1, 7, 20, 64, 150, full.len() + 10] {
        let fast = tree.hot_entries_top_k(k);
        let expected: Vec<_> = full.iter().copied().take(k).collect();
        assert_eq!(fast, expected, "mismatch at k={k}");
    }
    if let Some(id) = leaf_a {
        tree.dec_lock_ref(id);
    }
    let full2 = tree.hot_entries();
    assert_eq!(
        tree.hot_entries_top_k(64),
        full2.iter().copied().take(64).collect::<Vec<_>>()
    );
    tree.assert_invariants();
}

#[test]
fn flashstates_unit_eviction_reclaims_exclusive_tail_and_stops_at_surviving_periodic_anchor() {
    let mut tree = UnifiedRadixCache::new();
    tree.set_requires_state_component(true);

    // Single compressed 6-block edge: Periodic anchor at block 2 (index 1) + Endpoint at block 6 (index 5).
    let k = PrefixKey::from_tokens(&(0..24i32).collect::<Vec<_>>(), 4);
    let h = k.as_slice();
    tree.insert_from(None, h, &[10, 11, 12, 13, 14, 15], false);
    assert!(tree.attach_state_anchor(h[1])); // Periodic @ 8 tok
    assert!(tree.attach_state_anchor(h[5])); // Endpoint @ 24 tok
    assert_eq!(tree.state_anchor_count(), 2);
    tree.assert_invariants();

    // Detach Endpoint at h[5] -> Unit Eviction MUST immediately reclaim trailing blocks [15, 14, 13, 12]
    // and STOP cleanly at Periodic h[1] (preserving blocks [10, 11])!
    let ev1 = tree.detach_state_anchor_and_reclaim_unit(h[5]);
    assert_eq!(ev1.block_ids, vec![15, 14, 13, 12]);
    assert_eq!(tree.total_cached_blocks(), 2);
    assert_eq!(tree.unit_evictions(), 1);
    assert_eq!(tree.unit_kv_blocks_reclaimed(), 4);
    assert!(tree.contains_hash(h[1]) && !tree.contains_hash(h[2]));
    tree.assert_invariants();

    // Detach remaining Periodic at h[1] -> reclaims [11, 10] and removes empty leaf node!
    let ev2 = tree.detach_state_anchor_and_reclaim_unit(h[1]);
    assert_eq!(ev2.block_ids, vec![11, 10]);
    assert_eq!((tree.total_cached_blocks(), tree.live_node_count()), (0, 0));
    assert_eq!(tree.unit_evictions(), 2);
    assert_eq!(tree.unit_kv_blocks_reclaimed(), 6);
    tree.assert_invariants();
}

#[test]
fn unit_eviction_preserves_shared_parent_while_child_alive_then_walks_up_on_child_eviction() {
    let mut tree = UnifiedRadixCache::new();
    tree.set_requires_state_component(true);

    // Turn 1: [0..8) anchored at h1[1]. Insert child Turn 2 as a distinct child node (`lock_for_caller = false`)
    // so parent [10, 11] and child [12, 13] reside in two separate nodes (`live_node_count == 2`).
    let t1: Vec<i32> = (0..8).collect();
    let t2: Vec<i32> = (0..16).collect();
    let k1 = PrefixKey::from_tokens(&t1, 4);
    let k2 = PrefixKey::from_tokens(&t2, 4);

    let (leaf1, _) = tree.insert_from(None, k1.as_slice(), &[10, 11], false);
    assert!(leaf1.is_some());
    assert!(tree.attach_state_anchor(k1.as_slice()[1]));
    let (leaf2, _) = tree.insert_from(leaf1, &k2.as_slice()[2..], &[12, 13], false);
    assert!(leaf2.is_some());
    assert!(tree.attach_state_anchor(k2.as_slice()[3]));
    assert_eq!(tree.live_node_count(), 2);
    tree.assert_invariants();

    // Superseded parent h1[1] state slot is reclaimed while child Turn 2 is alive ->
    // MUST reclaim 0 KV blocks because child leaf2 depends on parent blocks [10, 11]!
    let ev_parent = tree.detach_state_anchor_and_reclaim_unit(k1.as_slice()[1]);
    assert!(ev_parent.block_ids.is_empty());
    assert_eq!(tree.total_cached_blocks(), 4);
    tree.assert_invariants();

    // Later child Turn 2 h2[3] state slot is evicted -> Unit Eviction removes leaf2 [13, 12]
    // AND walks up to unanchored parent [11, 10], reclaiming all 4 exclusive blocks in one sweep!
    let ev_child = tree.detach_state_anchor_and_reclaim_unit(k2.as_slice()[3]);
    assert_eq!(ev_child.block_ids, vec![13, 12, 11, 10]);
    assert_eq!((tree.total_cached_blocks(), tree.live_node_count()), (0, 0));
    tree.assert_invariants();
}

#[test]
fn orphan_first_kv_eviction_reclaims_unanchored_leaves_before_older_live_state_leaves() {
    let mut tree = UnifiedRadixCache::new();
    tree.set_requires_state_component(true);

    // Leaf A (older tick, LIVE state anchor at block 1).
    let ka = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    tree.insert_from(None, ka.as_slice(), &[10, 11], false);
    assert!(tree.attach_state_anchor(ka.as_slice()[1]));

    // Leaf B (NEWER tick, NO state anchor -> Orphan KV leaf!).
    let kb = PrefixKey::from_tokens(&[90, 91, 92, 93, 94, 95, 96, 97], 4);
    tree.insert_from(None, kb.as_slice(), &[20, 21], false);
    tree.assert_invariants();

    // Evicting 2 KV blocks MUST evict newer Orphan Leaf B [21, 20] BEFORE older Live Leaf A [10, 11]!
    let ev = tree.evict_blocks(2);
    assert_eq!(ev.block_ids, vec![21, 20]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 2);
    assert!(tree.contains_hash(ka.as_slice()[0]) && tree.contains_hash(ka.as_slice()[1]));
    tree.assert_invariants();

    // Edge-split invariant: extend Leaf A in-place to 3 blocks `[10, 11(state), 30]`, unpin,
    // then match only 2 blocks so `split_node` splits off unanchored suffix `[30]` as a rank-0
    // orphan leaf while keeping `mid = [10, 11(state)]` pinned!
    let kc = PrefixKey::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53], 4);
    let m = tree.match_and_pin(kc.as_slice(), 3);
    let (leaf_c, _) = tree.insert_from(m.last_node, &kc.as_slice()[2..], &[30], true);
    tree.dec_lock_ref(leaf_c.unwrap());
    let m_split = tree.match_and_pin(kc.as_slice(), 2);
    assert_eq!(tree.live_node_count(), 2);
    tree.assert_invariants();
    // Suffix block 30 is unanchored (rank 0 orphan) -> evicts cleanly leaving pinned [10, 11].
    let ev_suffix = tree.evict_blocks(1);
    assert_eq!(ev_suffix.block_ids, vec![30]);
    assert_eq!(tree.orphan_kv_blocks_reclaimed(), 3);
    tree.dec_lock_ref(m_split.last_node.unwrap());
    tree.assert_invariants();
}
