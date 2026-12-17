// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
pub mod config;
pub mod inkling2_layout;
pub mod interconnect;
pub mod lane;
pub mod model_config;
pub mod plan;
mod qwen4_budget;
mod vram_budget;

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
pub use interconnect::{CommBackendMode, InterconnectProfile, InterconnectTier};
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, KernelSelection, SM70ExecutionPlan, VramBudget,
};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
