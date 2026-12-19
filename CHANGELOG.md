# Changelog

All notable changes to **1Cat-vLLM V2** (Pure-Rust 2024 + AOT SM70 CUDA 12.8) are documented in this file.

> Legacy V1 (`v1.6.1`, Python/PyTorch) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## [Unreleased]

### Added

#### Suffix drafts for sampled requests (`--spec-suffix`)
- Rounds where every request needs only its best tokens (`SamplingParams::candidate_rank`: greedy, or `top_k` 1..=32 without penalties, bias, logprobs or grammar) may verify suffix drafts; before, only greedy rounds did. Rejection sampling takes each draft as a point mass, so the output distribution is unchanged, but a fixed seed may give another text. No kernel or C ABI change.
- TP2 on V100-PCIE, INT8 KV, temperature 1.0, `top_k` 20, renaming a struct across a file, total tok/s: C=1 730 -> 1176, C=2 1038 -> 1293, C=4 1160 -> 1348. Greedy texts and speed are unchanged.
- Tests: `sampled_requests_take_suffix_drafts_while_their_best_tokens_are_enough`; `test_attn_ssm_spec` checks 16-token point-mass rounds with `top_k` and per-sequence seeds against the exact distribution.

#### Speculative-round graphs for three sequences
- `MTP_GRAPH_BUCKETS` and the boot-time priority buckets include 3, so three sequences no longer run the four-sequence graphs (decode buckets and the wide suffix tier are unchanged). TP2 on V100-PCIE, C=3: greedy code round p50 22.41 -> 19.08 ms (630 -> 770 tok/s), code at temperature 1.0 671 -> 747 tok/s, prose 458 -> 504 tok/s; C=1/2/4 rounds unchanged. About 100 MiB per GPU, same KV capacity.

#### Sampled Top-K without full FP16 logits (DFlash2 verify rounds)
- Rounds where every request samples among its 32 best tokens (`SamplingParams::candidate_rank`: `top_k` 1..=32, no penalties, bias, grammar or logprobs) take the packed Top-64 from `onecat_lm_head_int4_qpn4_sampled_topk_sm70`: INT4 logits shortlist up to 256 tokens and exact FP16-weight products rank them. Each shard reports a ceiling for the tokens it left out; if a row's `top_k`-th token does not beat it, all ranks sample the round again from full FP16 logits (`execute_sampled_topk_rejection`).
- `*_verify_l1_39_logit_graphs` no longer capture the FP16 LM head; each round queues the head it needs.
- `onecat_local_topk_fp16` splits rounds of up to 32 rows over vocabulary slices instead of one CTA per row; values and ids are identical.
- Head + selection on a V100-PCIE, split selection on both sides: 8 rows 772 -> 244 us, 16 rows 718 -> 411 us, 32 rows 900 -> 498 us. TP2, temperature 1.0, prose round p50: C=1 8.54 -> 7.90 ms, C=2 10.12 -> 8.94 ms, C=4 10.54 -> 9.99 ms. The full logits were needed in 0 of about 11600 sequence-rounds at temperature 1.0, and in 2 of 824 rounds with `--no-spec-dynamic`; there, seeded texts match the previous engine 16/16, also with the fallback forced on every round.
- Tests: `test_lm_head_sampled_topk_ceiling`, `sampled_topk_tests`.

#### Shared-prefix co-prefill for hybrid models
- Requests with one long prefix and different tails prefill it once (`shared_prefill.rs`): a waiting request that shares >= 2048 tokens with a prompt in flight makes it checkpoint its recurrent state at the fork and holds until it is there; a cancelled or overtaken prompt releases it.
- Fixed: the Prefill Lane skipped a fork checkpoint closer than 129 tokens to the replay boundary, so short distinct tails never reused anything. The lane now ends at the fork and the Main Path finishes the rest.
- `HybridPrefixCache` reserves 1/8 of pools of 64+ slots for periodic checkpoints, which a pool full of endpoints refused.
- TP2 on V100-PCIE, one shared context and distinct short tails: 4x16K 14.1 -> 3.5 s, 4x5K 3.7 -> 1.2 s, 3x64K 40.8 -> 13.6 s.

#### 16-row packed mHC kernels
- `hc_{down_silu_inj,up_mix}_m16_packed_kernel` (`hc_pack.cu`) read each packed weight once for 9..16 rows instead of once per 8 rows; bit-identical to the M8 kernels (`test_hc_packed_rows_match_m8`), `lmem == 0`. The C ABI is unchanged. Whole step at M=16 38.7 -> 26.7 us, M=32 74.8 -> 50.7 us; greedy code round p50 C=2 14.39 -> 13.32 ms (698.0 tok/s), C=4 24.67 -> 22.46 ms (845.4 tok/s).

#### Packed mHC path for verify rounds up to 32 tokens
- Speculative verify rounds keep the packed M8 hyper-connection kernels (`hc.rs`) up to 32 tokens as 8-row tiles instead of leaving them at 8; prefill and rounds of up to 8 tokens are unchanged. TP2 on V100-PCIE, greedy code, round p50: C=2 18.83 -> 14.39 ms (508.7 -> 651.9 tok/s), C=4 26.19 -> 24.67 ms, C=1 unchanged with identical text (6/6).

#### Stage 2: Wide Speculative Verification (verify > 8 tokens)
- **Wide Verification Ceiling**: Verification rounds may now verify up to `SPEC_VERIFY_K_CEIL + 1 = 16` tokens (1 base + up to 15 drafts), up from the 8-token frontier, so model-free suffix-drafted rounds can verify long repeated spans in a single round (#1685-style wide verify). The model drafter stays at its configured `--mtp-steps` depth; only suffix rounds use the wide tier, and model rounds never select a width beyond the drafter's step count.
- **Layer Coverage**: The fused GDN verify kernel (`kGdnVerifyTMax` 8 → 16, shared-memory verify/replay structs, rollback-buffer and conv-history strides), the runtime replay allocation and VRAM budget mirror (slot pool and step capacity sized for the widest legal round), `verify_replay_dims_eligible` (`k1 <= 16`), the DFlash2 verify slabs and external-draft upload target, the scheduler K limit (`MAX_K` 7 → 15) and online cost tables (roofline extrapolated to `k <= 15` until Track A calibrates), per-K telemetry (`rounds_by_k`, `spec_cost_samples_by_k`), and the CUDA Graph layer: wide tiers capture **verify+sync only** (the draft graph is never launched for host-proposed rounds — `upload_external_drafts` replaces it), with graph-key consistency between capture and execute sides.
- **VRAM Balance (RSI-0094 rebased)**: The 3-in-1 replay buffers are sized for the fixed 16-stride kernel layout, trimming pre-lane KV ~6% at auto concurrency (C=16: ~299K → ~282K tokens) and, at the extreme synthetic C=64 budget case, below the full-context guarantee (~174K tokens). Production C=4 is unaffected in practice (~100 MiB, ~8K tokens). Parameterizing the rollback-buffer stride through the C ABI is the follow-up that makes this cost pay-as-you-go.
- **Track A/B Preserved**: Track A (`--no-spec-dynamic`) still captures and runs exactly `[max_k]`; the wide tier is captured on eager buckets under Track B and degrades gracefully (model widths, then eager) when its capture fails.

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
