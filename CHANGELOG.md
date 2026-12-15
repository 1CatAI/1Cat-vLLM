# Changelog

All notable changes to **1Cat-vLLM V2** (Pure-Rust 2024 + AOT SM70 CUDA 12.8) are documented in this file.

> Legacy V1 (`v1.6.1`, Python/PyTorch) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## [2.3.0] — Pure-Rust + AOT SM70 Full-Parity Release (C ABI `20300`)

### Added

#### SM70 Kernels & Quantization (`csrc/sm70/`)
- **Gemma 4 FP8 / NVFP4 / WNA16 Native GeGLU MoE**: Added native GeGLU (`OnecatMoeActivation::GeluApprox`) fused MoE dispatch across FP8, NVFP4, and WNA16 quantization formats alongside zero-spill GPU `logit_softcap_mask_fp16`.
- **Inkling-2-Mini TensorCore Prefill**: Accelerated `rel_paged_attention` and `moe_softcap_swiglu` prefill with grouped cuBLAS and Volta HMMA884 TensorCore paths (`lmem == 0B`).
- **Native Dynamic Multi-Tenant LoRA Kernel**: Added `onecat_lora_bgmv_add_fp16` (`csrc/sm70/kernels/gemm/lora_bgmv.cu`) with 3-way C ABI layout verification and zero local memory spills.
- **GPU Sampler Parity**: Added true per-sequence independent `seeds` in batched decode/spec-verify and `top_k > 64` support with `min_p` filtering and exact `logprobs`/`top_logprobs`.
- **Multi-Architecture Backend Query C ABI**: Added `onecat_query_backend_info()` and `OnecatBackendCaps` bitmask reporting (`wmma_fp16`, `nvlink_p2p_ll`, `fp8_emulated`, `lora_bgmv`, `moe_geglu`, plus future `sm80`/`sm89`/`sm90` capability flags).

#### Engine, Recurrent L2 HiCache & Multi-Node PP4 (`crates/onecat-{engine,kv,models,plan}/`)
- **Dynamic Multi-Tenant LoRA Lifecycle & RadixCache Tenant Isolation**: Added `LoraAdapterInfo`, runtime `load_lora_adapter` / `unload_lora_adapter` / `list_lora_adapters` / `has_lora_adapter`, `submit_with_lora`, and per-adapter RadixCache tenant isolation so concurrent adapters never cross-contaminate cached prefixes.
- **Full Recurrent L2 HiCache (Qwen4 & Inkling-2)**: Added CPU pinned-RAM L2 HiCache state snapshot and restore for Qwen4 (`QSA+PLE` + GDN) and Inkling-2 (`SConv`) synchronized with paged KV blocks.
- **Multi-Node `PP4×TP4` Sampling & Grammar Parity**: Extended the PP4 coordinator and stage wire protocol with full `token_mask` (llguidance structured output), `logit_bias`, and `logprobs`/`top_logprobs` parity.
- **`v3.0`-Ready `ArchBackend` Plugin Boundary**: Added `onecat_plan::backend::{ArchBackend, BackendCapabilities, resolve_backend_library}` mapping compute capabilities to `lib1cat_sm70.so`, `lib1cat_sm80.so`, `lib1cat_sm89.so`, and `lib1cat_sm90.so`.

#### Serving, Multimodal & Elastic DP Router (`crates/onecat-{serve,vision}/`)
- **vLLM-Compatible Dynamic LoRA HTTP API**: Added `POST /v1/load_lora_adapter` and `POST /v1/unload_lora_adapter` (`crates/onecat-serve/src/lora_api.rs`), dynamic LoRA adapter cards on `GET /v1/models`, and per-request adapter routing across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`.
- **Pure-Rust Audio WAV / Log-Mel Frontend**: Added `#![forbid(unsafe_code)]` WAV decoding, resampling, and Log-Mel spectrogram extraction (`onecat-vision/src/audio*.rs`, `onecat-serve/src/audio_input.rs`) with SSRF and payload size hardening.
- **Elastic DP Router (`onecat router`)**: Added live KV-pressure telemetry scoring from `/v1/1cat/status` and hot worker administration endpoints (`GET /v1/router/workers`, `POST /v1/router/workers`, `DELETE /v1/router/workers` with graceful drain).

#### CLI, Docker & Nightly V100 CI (`crates/onecat-cli/`, `docker/`, `.github/workflows/`)
- **CLI `--lora name=path` Preloading**: Added repeatable `--lora NAME=PATH` flag to `onecat serve` (without expanding `EngineConfig`, which remains within its `<= 25` field cap).
- **Enhanced `onecat doctor` Backend Diagnostics**: Displays active native backend plugin identity, ABI version, SM range, capability flag list, resolved library path, and matching `v3.0` backend plugin target names for non-SM70 GPUs in both human-readable and `--json` outputs.
- **Nightly V100 CI Workflow**: Added `.github/workflows/v2-nightly-v100.yml` (`schedule` + `workflow_dispatch` on `[self-hosted, linux, v100]`) running AOT SM70 build, full CTests, `cargo fmt`/`clippy`/`test`/`build`, 20/20 hygiene + ELF audit, `shellcheck`, `onecat audit-ptx --strict`, and `onecat doctor --json`.
- **Hardened Lean Docker Runtime (`docker/Dockerfile.v2`)**: Multi-stage CUDA 12.8 + `rust-toolchain.toml` pinned Rust build with `test_abi_layout`, `audit-ptx --strict`, `/health` `HEALTHCHECK`, non-root `onecat` runtime user, and zero Python / zero `libtorch`.

### Changed & Hardened
- Upgraded C ABI lockstep to `20300` with 294/294 1:1 C ABI header ↔ Rust FFI symbol parity and automated `sizeof`/`offsetof` layout verification.
- Fenced Qwen4 Layer-1 PLE async `copy_stream` writes behind `compute_stream` via `d_emb_safe` to eliminate multi-chunk long-context races with zero decode overhead.
- Hardened 20/20 source, FFI, ELF, and internal leak hygiene gates in `tools/v2/check_v2_hygiene.sh`.

---

## [2.0.0 – 2.2.x] — Pure-Rust + AOT SM70 Rewrite

- Replaced legacy Python/PyTorch V1 runtime with the 6-layer acyclic Rust 2024 + AOT `sm_70` CUDA 12.8 architecture (`onecat` + `lib1cat_sm70.so`).
- Delivered 6 zero-`unsafe` modular model families (`qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `llama_qwen`, `inkling2`), pure-Rust `.1cw` streaming packer & cache, RadixCache prefix caching, adaptive speculative decoding (`MTP` / `DFlash2` / `DSpark5`), SM70 Vision Tower, OpenAI/Anthropic/Responses APIs, and Prefix-Aware DP Router.
