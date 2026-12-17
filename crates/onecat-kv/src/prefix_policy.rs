// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Hybrid Prefix Cache Types, Sparse Checkpoint Policy & FlashStates Cost Model.

/// Eviction ranking policy for hybrid/stateful prefix checkpoints (SGLang `--radix-eviction-policy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RadixEvictionPolicy {
    /// SGLang FlashStates GreedyDual-Size + Aging (`state_cost`, PR #50122): protects expensive
    /// long-context endpoints and high-fanout shared system forks against short-prompt storms.
    #[default]
    StateCost,
    /// Pure recency LRU ordering (`lru`).
    Lru,
}

impl RadixEvictionPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StateCost => "state_cost",
            Self::Lru => "lru",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "state_cost" | "cost" | "flashstates" => Ok(Self::StateCost),
            "lru" => Ok(Self::Lru),
            other => anyhow::bail!(
                "unsupported radix eviction policy '{other}' (expected state_cost or lru)"
            ),
        }
    }
}

/// Checkpoint retention level for hybrid/stateful prefix caching
/// (SGLang `--hybrid-cache-checkpoints-level 1|2|3`, PR #49886).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HybridCheckpointLevel {
    /// Level 1 (`minimal`): endpoints & shared forks only (disables periodic reserve, demotes
    /// linear-continuation parent turns to `Superseded`).
    Minimal,
    /// Level 2 (`fork_endpoint`, default): active endpoints + shared forks + bounded `Periodic`
    /// reserve floor with automatic linear-parent `Superseded` demotion.
    #[default]
    ForkEndpoint,
    /// Level 3 (`chunked`): keeps full linear-turn history and periodic checkpoints without
    /// demoting linear parents to `Superseded` (for heavy rewind / branching workloads).
    Chunked,
}

impl HybridCheckpointLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::ForkEndpoint => "fork_endpoint",
            Self::Chunked => "chunked",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "1" | "minimal" | "endpoint" => Ok(Self::Minimal),
            "2" | "fork_endpoint" | "fork" | "default" => Ok(Self::ForkEndpoint),
            "3" | "chunked" | "full" => Ok(Self::Chunked),
            other => anyhow::bail!(
                "unsupported hybrid checkpoint level '{other}' (expected minimal|1, fork_endpoint|2, or chunked|3)"
            ),
        }
    }
}

/// Evicted state checkpoint queued for FlashStates Unit Eviction in `UnifiedRadixCache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetachedStateEviction {
    pub block_hash: u64,
    pub state: HybridStateKind,
}

/// Snapshot of state-checkpoint tier occupancy, policy settings, and FlashStates eviction metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HybridCacheTierMetrics {
    pub capacity: usize,
    pub free_slots: usize,
    pub endpoint_count: usize,
    pub fork_count: usize,
    pub periodic_count: usize,
    pub superseded_count: usize,
    pub periodic_reserve: usize,
    pub evictions: u64,
    pub eviction_policy: RadixEvictionPolicy,
    pub checkpoint_level: HybridCheckpointLevel,
}

/// Cached non-KV hybrid state anchored at the end of a full KV prefix block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HybridStateKind {
    /// Dedicated checkpoint snapshot slot in the GPU GDN state pool (disjoint from active slots).
    GdnSlot(i32),
    /// Compact serialized CPU boundary state (DeepSeek-V4.1 `<= 128`-token C2 + Engram history).
    CompactBoundary(Vec<u8>),
}

/// Eviction priority tier for cached hybrid checkpoints (`RSI-0076` + SGLang FlashStates).
///
/// - `Endpoint`: Terminal replay endpoints and shared-prefix fork points (highest priority).
/// - `Periodic`: Interior periodic mid-prompt edit checkpoints (protected by a reserve floor
///   in production pools so `Endpoint` allocations cannot permanently starve them to zero).
/// - `Superseded`: Obsolete linear-continuation parent turn snapshots (SGLang
///   `--hybrid-cache-checkpoints-level 2` / Issue #20144 semantics): still reusable on retry
///   while free slots exist, but reclaimed FIRST under slot pressure before evicting any
///   `Periodic` or active `Endpoint` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointTier {
    Endpoint,
    Periodic,
    Superseded,
}

/// Metadata and payload for one cached hybrid prefix checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridPrefixEntry {
    pub state: HybridStateKind,
    pub token_count: usize,
    pub lru_tick: u64,
    pub ref_count: u32,
    pub tier: CheckpointTier,
    /// True when this checkpoint is a shared-prefix fork/split boundary (never demoted to `Superseded`).
    pub is_fork: bool,
    /// Total prefix hits and ancestor refreshes on this checkpoint (scales shared-fork retention value).
    pub hit_count: u32,
    /// Effective tokens saved by keeping this checkpoint (used by FlashStates `state_cost` eviction).
    pub rebuild_tokens: usize,
    /// GreedyDual-Size with Aging (`state_cost`) eviction priority (`aging_clock + prefill_cost`).
    pub cost_priority: f64,
    /// First child hash observed extending this checkpoint; a second distinct child proves a true fork.
    pub last_child_hash: Option<u64>,
    /// Optional logical session identifier for session-aware soft retention (`--enable-session-radix-cache`).
    pub session_id: Option<u64>,
}

/// Telemetry snapshot for [`crate::HybridPrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_blocks: usize,
    pub matched_tokens: u64,
}

impl PrefixCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Sparse recurrent-state checkpoint retention policy absorbed from V1 SM70 Flash-Next
/// (`sm70_flash_next_prefix_prefill.md` & `sm70_mamba_state_grid_decoupling.md`).
///
/// Decouples recurrent-state snapshots (GDN / QSA / PLE / DeepSeek-V4.1 boundary) from
/// per-16-token KV blocks so long prefills keep full `prefill_chunk` GEMM efficiency and
/// snapshot ONLY at:
/// 1. Detected shared-prefix RadixTree split boundaries,
/// 2. End-of-prompt replay boundaries (`((prompt_len - 1) / block_size) * block_size`), and
/// 3. Optional periodic retention intervals (`retention_interval_tokens > 0`, aligned to a
///    multiple of `block_size` per the V1 `grid % block_size == 0` invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseCheckpointPolicy {
    /// Periodic checkpoint interval in tokens (`0` = disabled, retaining only split + replay).
    pub retention_interval_tokens: usize,
    /// Snapshot at detected shared-prefix RadixTree junction/split boundaries.
    pub retain_split_boundaries: bool,
    /// Snapshot at the end-of-prompt replay boundary (`last_full_block`) for repeat hits.
    pub retain_replay_boundary: bool,
}

impl Default for SparseCheckpointPolicy {
    fn default() -> Self {
        Self::sparse_default()
    }
}

impl SparseCheckpointPolicy {
    pub const fn sparse_default() -> Self {
        Self {
            retention_interval_tokens: 0,
            retain_split_boundaries: true,
            retain_replay_boundary: true,
        }
    }

    pub const fn with_retention_interval(mut self, interval_tokens: usize) -> Self {
        self.retention_interval_tokens = interval_tokens;
        self
    }

    /// Computes sorted, deduplicated token offsets strictly inside `(cached_tokens, prompt_len)`
    /// where a recurrent-state checkpoint should be materialized.
    pub fn plan_boundaries(
        &self,
        prompt_len: usize,
        block_size: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> Vec<usize> {
        if block_size == 0 || prompt_len <= block_size {
            return Vec::new();
        }
        let replay = ((prompt_len - 1) / block_size) * block_size;
        let mut targets = Vec::new();

        if self.retain_split_boundaries {
            // Require >= 2 blocks past `cached_tokens` so 1-block RadixTree leaf stubs (e.g. a
            // 16-token template header or a prior turn's 1-block completion past `replay`) never
            // chop prefill into a decode-path M=16 step or burn an extra GDN endpoint slot.
            let min_split_offset = cached_tokens.saturating_add(block_size.saturating_mul(2));
            for &b in split_boundaries {
                if b >= min_split_offset && b <= replay && b.is_multiple_of(block_size) {
                    targets.push(b);
                }
            }
        }
        if self.retain_replay_boundary && replay > cached_tokens && replay > 0 {
            targets.push(replay);
        }
        if self.retention_interval_tokens > 0 {
            // Enforce V1 grid alignment invariant (`grid % block_size == 0`).
            let grid = (self.retention_interval_tokens / block_size).max(1) * block_size;
            let mut pos = ((cached_tokens / grid) + 1) * grid;
            while pos <= replay {
                targets.push(pos);
                pos += grid;
            }
        }
        targets.sort_unstable();
        targets.dedup();
        targets
    }
}

/// FlashStates `state_cost` rebuild utility (SGLang PR #50122): superlinear prefill rebuild
/// cost (linear projections + quadratic attention) weighted by shared-fork reuse fan-out.
/// Prompts under 1024 tokens quantize to 0 so tiny synthetic entries break ties strictly by LRU.
#[inline]
pub(crate) fn prefill_cost_units(rebuild_tokens: usize, is_fork: bool, hit_count: u32) -> f64 {
    let k = (rebuild_tokens / 1024) as f64;
    if k == 0.0 {
        return if is_fork {
            (hit_count.clamp(1, 32) as f64) * 0.5
        } else {
            0.0
        };
    }
    let base = k + 0.004 * k * k;
    if is_fork {
        base * (1.0 + (hit_count.clamp(1, 16) as f64).ln())
    } else {
        base
    }
}

#[inline]
pub(crate) fn boundary_len(state: &HybridStateKind) -> usize {
    match state {
        HybridStateKind::GdnSlot(_) => 0,
        HybridStateKind::CompactBoundary(b) => b.len(),
    }
}
