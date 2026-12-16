// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Continuous Batching TP Engine crate.

pub mod engine;
#[cfg(test)]
mod gguf_tokenizer_tests;
pub mod pp_worker;
pub mod request;
pub mod scheduler;

pub use engine::{
    EngineStats, MiniPdProfileTelemetry, OnecatEngine, ResidentKvSummary, SpecGpuTimingSample,
    SpecGpuTimingSummary, SpecRoundSample, SpecSteadySummary, SpecTelemetryStats, StartupBreakdown,
};
pub use onecat_models::{PleWarmupSnapshot, ple_warmup_status};
pub use request::{
    CancellationToken, FinishReason, GenerateRequest, GenerationHandle, MAX_TOP_LOGPROBS,
    SamplingParams, TokenLogprobInfo, TokenOutput, VisionImageInput,
};
pub use scheduler::{ContinuousScheduler, decode_token_with_raw_bytes};
