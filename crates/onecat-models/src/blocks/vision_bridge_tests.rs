// SPDX-License-Identifier: Apache-2.0
// Unit tests for VisionEmbedCache LRU behavior.

use super::*;

fn mk(content_hash: u64, grid_thw: [i32; 3]) -> VisionCacheKey {
    VisionCacheKey {
        content_hash,
        grid_thw,
    }
}

#[test]
fn vision_embed_cache_lru_hits_misses_and_eviction() {
    let mut cache = VisionEmbedCache::new(2, 32);
    let (k1, k2, k3) = (
        mk(0x1111, [1, 2, 2]),
        mk(0x2222, [1, 2, 2]),
        mk(0x3333, [2, 2, 2]),
    );
    assert!(cache.get(k1).is_none());
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (0, 1));

    assert!(cache.insert(k1, 2, 4, vec![1u16; 8]));
    assert!(cache.insert(k2, 2, 4, vec![2u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));

    // Touch k1 so k2 becomes LRU (even when system prompt changes, k1 hits!).
    assert_eq!(cache.get(k1), Some([1u16; 8].as_slice()));
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (1, 1));

    // Inserting k3 evicts k2 (LRU), preserving k1.
    assert!(cache.insert(k3, 2, 4, vec![3u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));
    assert!(cache.peek(k1).is_some() && cache.peek(k2).is_none());
    assert_eq!(cache.peek(k3), Some([3u16; 8].as_slice()));

    // Oversized entry (> max_bytes) is rejected; distinct grid_thw misses.
    assert!(!cache.insert(mk(0x4444, [4, 4, 4]), 4, 8, vec![9u16; 32]));
    assert_eq!(cache.len(), 2);
    assert!(cache.get(mk(0x1111, [1, 4, 4])).is_none());
    assert_eq!(cache.cache_misses(), 2);
}

#[test]
fn vision_embed_cache_byte_budget_evicts_multiple_small_entries() {
    let mut cache = VisionEmbedCache::new(8, 24);
    let (k1, k2, k3) = (mk(1, [1, 1, 2]), mk(2, [1, 1, 2]), mk(3, [1, 2, 2]));
    assert!(cache.insert(k1, 2, 2, vec![10u16; 4]));
    assert!(cache.insert(k2, 2, 2, vec![20u16; 4]));
    assert!(cache.insert(k3, 2, 5, vec![30u16; 10]));
    assert_eq!((cache.len(), cache.used_bytes()), (1, 20));
    assert!(cache.peek(k1).is_none() && cache.peek(k2).is_none() && cache.peek(k3).is_some());
}
