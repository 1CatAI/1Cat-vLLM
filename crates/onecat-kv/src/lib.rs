// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unified Paged KV Cache, UnifiedRadixCache (FlashStates Unit Eviction) & Hybrid State Pool.

pub mod block_pool;
pub mod hicache;
mod hicache_pool;
mod pd_reserve;
mod prefix_policy;
pub mod prefix_state;
pub mod ssm_pool;
pub mod unified_radix;

/// Backwards-compatible module path alias for [`unified_radix`].
pub use unified_radix as radix_cache;

pub use block_pool::{PagedKvPool, PrefixMatch};
pub use hicache::{
    DEFAULT_HICACHE_MAX_BYTES, HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCacheMetrics,
    HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
pub use pd_reserve::RemoteReserveResult;
pub use prefix_state::{
    CheckpointTier, DetachedStateEviction, HybridCacheTierMetrics, HybridCheckpointLevel,
    HybridPrefixCache, HybridPrefixEntry, HybridStateKind, PrefixCacheStats, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};
pub use ssm_pool::GdnStatePool;
pub use unified_radix::{
    EvictedBlocks, NodeId, PrefixKey, PrefixToken, RadixCache, RadixMatch, UnifiedRadixCache,
    UnitEvictionStats, lora_adapter_hash, mix_image_patch_hash, root_prefix_seed,
};
