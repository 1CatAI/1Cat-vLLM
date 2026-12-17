// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified Paged KV Cache, Compressed RadixCache & Hybrid Prefix State Pool.

pub mod block_pool;
pub mod hicache;
mod hicache_pool;
mod prefix_policy;
pub mod prefix_state;
pub mod radix_cache;
pub mod ssm_pool;

pub use block_pool::{PagedKvPool, PrefixMatch};
pub use hicache::{
    DEFAULT_HICACHE_MAX_BYTES, HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCacheMetrics,
    HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
pub use prefix_state::{
    CheckpointTier, HybridPrefixCache, HybridPrefixEntry, HybridStateKind, PrefixCacheStats,
    SparseCheckpointPolicy,
};
pub use radix_cache::{
    EvictedBlocks, NodeId, PrefixKey, PrefixToken, RadixCache, RadixMatch, lora_adapter_hash,
    mix_image_patch_hash, root_prefix_seed,
};
pub use ssm_pool::GdnStatePool;
