# Changelog

All notable changes to **1CatRT** (Pure-Rust 2024 + AOT SM70 CUDA 12.8, formerly 1Cat-vLLM V2) are documented in this file.

> Legacy Python/PyTorch V1 (`v1.6.1`) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## [Unreleased]

### Added

- **Priority Scheduling**: `--schedule-policy priority` waiting-queue ordering and the per-request `priority` field (lower value = higher precedence, arrival-order tie-break; `lpm`/`fcfs` behavior unchanged).

## [2.0.0] — 2026-12-18 · 1CatRT Native SM70 Release (C ABI `20302`)

First official release of the pure-Rust 2024 + ahead-of-time SM70 CUDA 12.8 engine (`onecat` + `lib1cat_sm70.so`, 335 C ABI symbols, 130 checked struct layouts, zero Python/PyTorch runtime).

### Added

#### SM70 Kernels & Quantization (`csrc/sm70/`)
- **AOT Volta Kernel Suite (`lmem == 0B`)**: Eight capability families (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`) compiled strictly AOT for `sm_70` and verified with `onecat audit-ptx --strict`.
- **Qwen4 / Qwen3.5 / Inkling-2 Kernels**: Fused GDN verify & chunk prefill, QSA sparse attention with TQ4-NC 4-bit KV + DCP=2, bounded 2048-token DFlash2 sliding ring, Inkling-2 fused SConv+TQ8, bounded SWA modulo-ring KV cache, TensorCore grouped cuBLAS / Volta HMMA884 prefill, and ViT-23L Vision kernels.
- **DeepSeek-V4.1 `PP4×TP4×DCP4` & Communication**: Wave-6 MXFP4 MoE + MLA + 4-stream mHC + Engram + DSpark-5 kernels, 1-RTT zero-barrier NVLink P2P-LL all-reduce/argmax, host-mapped PCIe LL comm, and dynamic-`dlopen` multi-node IB NCCL transport.
- **Gemma 4 & Dynamic LoRA**: Native GeGLU MoE across FP8/NVFP4/WNA16, zero-spill GPU `logit_softcap_mask_fp16`, and native `onecat_lora_bgmv_add_fp16` multi-tenant LoRA kernel.
- **GPU Sampler & Backend Discovery**: Per-sequence independent seeds, `top_k > 64` with `min_p` and exact `logprobs`/`top_logprobs`, plus `onecat_query_backend_info()` (`v3.0`-ready multi-architecture plugin boundary).

#### Engine, Prefix Caching & Multi-Node Disaggregation (`crates/onecat-{engine,kv,models,plan,weights}/`)
- **6 Modular `0 unsafe` Model Families**: `qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `llama_qwen`, and `inkling2` backed by shared `blocks/*` primitives.
- **UnifiedRadixCache & SGLang-Aligned Scheduler**: FlashStates Unit Eviction, LPM/FCFS waiting policies, `AdmissionWatermark`, session protection, bounded-quantum PP4 scheduling, Aging-SRPT, small-prefill coalescing, ITL telemetry, and CPU pinned-RAM L2 HiCache offload/restore.
- **Cross-Cluster PP4 IB RDMA PD Disaggregation**: Disaggregated `--pd-role prefill|decode`, binary PD prefill wire framing, pre-flight liveness probing with warm-handshake retry, and dual-pool PD routing.
- **Pure-Rust Streaming `.1cw` Packer & `onecat engram`**: Direct Safetensors / WNA16 / GGUF auto-packing into `~/.cache/1cat/packs` (`onecat pack`, `onecat cache ls|clear`, `onecat rebalance-pp`) and GPU-free DeepSeek-V4.1 Engram sidecar generation with read-back CRC32 verification.
- **Dynamic Multi-Tenant LoRA Lifecycle**: Runtime load/unload/list APIs with per-adapter RadixCache tenant isolation.

#### Serving, CLI & Release Distribution (`crates/onecat-{serve,vision,cli}/`, `docker/`, `tools/v2/`)
- **OpenAI & Anthropic HTTP/SSE Server**: `/v1/chat/completions`, `/v1/completions` (token-ID prompts, `echo`, raw byte `logprobs`), `/v1/responses` (`previous_response_id`, `item_reference`), `/v1/embeddings`, `/v1/messages`, `thinking_token_budget`, Hermes/Qwen/DSML/Gemma4/Inkling2 tool & reasoning parsers, `llguidance` structured output grammar, Prometheus `/metrics` (with speculative decode counters), `/v1/1cat/status`, and `onecat router`.
- **Single-Binary CLI (`onecat`)**: `doctor`, `plan`, `pack`, `engram`, `rebalance-pp`, `audit-ptx`, `verify`, `cache`, `bench`, `serve`, and `router`.
- **Zero-`LD_LIBRARY_PATH` Installers & Docker**: Prebuilt portable (`--bundle-cuda`) and pure Apache-2.0 (`--thin`) `.tar.gz` archives, Ubuntu/Debian `.deb` installer support (`package_release.sh --deb`), one-line installer (`tools/v2/install.sh`), and lean multi-stage `docker/Dockerfile.v2`.

### Security & Hardening
- Restricted `X-Onecat-Pd-Prefill` peer routing on Decode nodes strictly to the configured `--pd-prefill` allowlist (preventing SSRF and `--api-key` credential forwarding to untrusted hosts).
- Required `--api-key` (fail-closed HTTP 403 when unset) on mutating `/v1/sleep` and `/v1/wake` control endpoints, matching `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, and router `/v1/router/workers`.
- Added `ONECAT_RELEASE_BUILD=1` and `package_release.sh` RUNPATH verification so distributed binaries embed only `$ORIGIN` and `$ORIGIN/../lib` (zero build-host paths).
- Enforced 20/20 source, FFI, ELF, and internal path leak hygiene gates in `tools/v2/check_v2_hygiene.sh`.
