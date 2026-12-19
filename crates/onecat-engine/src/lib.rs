// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Continuous Batching TP Engine crate.

pub mod engine;
#[cfg(test)]
mod gguf_tokenizer_tests;
mod pd_decode;
pub mod pd_disagg;
pub mod pd_wire;
pub mod pp_worker;
pub mod request;
pub mod scheduler;
pub mod tokenizer;

pub use engine::{
    EngineStats, OnecatEngine, ResidentKvSummary, SpecGpuTimingSample, SpecGpuTimingSummary,
    SpecRoundSample, SpecSteadySummary, SpecTelemetryStats, StartupBreakdown,
};
pub use onecat_models::{PleWarmupSnapshot, configure_ple_residency, ple_warmup_status};
pub use onecat_plan::{PdRole, PleResidencyPolicy, SchedulerPolicyConfig};
pub use pd_disagg::PdOrchestrator;
pub use pd_wire::{
    PdBoxFuture, PdHandshakeRequest, PdHandshakeResponse, PdPrefillRequest, PdPrefillResponse,
    PdPrefillTransport, PdReleaseRequest, PdSendRequest, PdSendResponse, PdStatusSnapshot,
    with_preferred_prefill_peer,
};
pub use request::{
    CancellationToken, FinishReason, GenerateRequest, GenerationHandle, MAX_TOP_LOGPROBS,
    RequestTelemetry, SamplingParams, TokenLogprobInfo, TokenOutput, VisionImageInput,
};
pub use scheduler::{
    ContinuousScheduler, SchedulePolicy, SchedulerMetricsSnapshot, SchedulerPhase,
    decode_token_with_raw_bytes,
};
pub use tokenizer::{OnecatTokenizer, TekkenTokenizer, TokenizerDecode};
