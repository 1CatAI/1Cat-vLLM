// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
pub mod config;
pub mod inkling2_layout;
pub mod lane;
pub mod mistral5_config;
pub mod model_config;
pub mod plan;
mod qwen4_budget;
pub mod scheduler_config;
mod vram_budget;

/// Widest speculative verification round, in draft tokens: a round verifies `k + 1` tokens
/// (1 base + up to `k` drafts) with `k <= SPEC_VERIFY_K_CEIL`. Stage 2 (wide verification):
/// the model drafter stays at its own depth (`mtp_steps`), while suffix-drafted rounds may
/// verify up to this width. Verification capacity is `SPEC_VERIFY_K_CEIL + 1` tokens; this
/// constant must mirror `kGdnVerifyTMax` in `csrc/sm70/kernels/ssm/gdn_verify_common.cuh` and the
/// `GDN_VERIFY_TMAX` mirror in `onecat-models` (rollback buffers, eligibility, and budget
/// sizing are all keyed off it).
pub const SPEC_VERIFY_K_CEIL: usize = 15;

pub use accel::{
    AccelDecision, AccelerationProfile, AccelerationRegistry, CommAccelPolicy, GemmAccelPolicy,
    LmHeadAccelPolicy, LmHeadTop1Policy, MoeAccelPolicy, SpecAccelPolicy, pack_has_dflash2,
};
pub use backend::{
    ArchBackend, BackendCapabilities, resolve_backend_library, resolve_backend_library_with_env,
};
pub use capabilities::ModelCapabilities;
pub use config::{EngineConfig, KvCodecKind};
pub use inkling2_layout::Inkling2CacheLayout;
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, KernelSelection, SM70ExecutionPlan, VramBudget,
};
pub use scheduler_config::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, DEFAULT_SCHEDULE_CONSERVATIVENESS, HybridCheckpointLevelKind,
    MAX_PREFIX_STATE_VRAM_RATIO, MAX_SCHEDULE_CONSERVATIVENESS, MIN_PREFIX_STATE_VRAM_RATIO,
    PdRole, RadixEvictionPolicyKind, SchedulePolicyKind, SchedulerPolicyConfig,
};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
