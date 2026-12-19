# Changelog

All notable changes to **1CatRT** (Pure-Rust 2024 + AOT SM70 CUDA 12.8, formerly 1Cat-vLLM V2) are documented in this file.

> Legacy Python/PyTorch V1 (`v1.6.1`) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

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

#### PLE RAM mode (`ONECAT_PLE_RAM_MODE`)
- `ONECAT_PLE_RAM_MODE=ram` (or `anon`) loads the Qwen4 PLE sidecar table into shared anonymous RAM instead of a file-backed page-cache `mmap`, and skips the page-cache warm-up prefetch that only applies to the file-backed path.
- `ONECAT_DISABLE_NATIVE_PLE=1` skips loading the Qwen4 PLE table and runs without its layer.

#### Direct P2P between PCIe V100s
- PCIe peers with direct access (`cudaDeviceCanAccessPeer`) use the P2P collectives again; 2.0.0 required native atomics (NVLink only) and sent them through host memory. The collectives only load and store peer memory, and every link still has to pass the write/readback probe at start. `ONECAT_DISABLE_NVLINK=1` forces the host-mapped path. TP2 on V100-PCIE, host-mapped -> P2P: 25K-token prefill 2906 -> 5268 tok/s, greedy code C=1 274 -> 362 tok/s, C=4 539 -> 772 tok/s. Host-mapped keeps more KV (no Prefill Lane reserve): 1.83M -> 1.35M tokens.

#### Foreign Engram bridge for Qwen4-MoE (`--foreign-engram-dir`, `--foreign-engram-adapter`)
- `onecat serve` can feed DeepSeek-V4.1 Engram rows to Qwen4-MoE through a trained adapter (layers 1 and 14). Both paths are required (or `ONECAT_FOREIGN_ENGRAM_DIR` / `ONECAT_FOREIGN_ENGRAM_ADAPTER`); without both, the bridge stays off and reserves no VRAM.

#### 16-row packed mHC kernels
- `hc_{down_silu_inj,up_mix}_m16_packed_kernel` (`hc_pack.cu`) read each packed weight once for 9..16 rows instead of once per 8 rows; bit-identical to the M8 kernels (`test_hc_packed_rows_match_m8`), `lmem == 0`. The C ABI is unchanged. Whole step at M=16 38.7 -> 26.7 us, M=32 74.8 -> 50.7 us; greedy code round p50 C=2 14.39 -> 13.32 ms (698.0 tok/s), C=4 24.67 -> 22.46 ms (845.4 tok/s).

#### Packed mHC path for verify rounds up to 32 tokens
- Speculative verify rounds keep the packed M8 hyper-connection kernels (`hc.rs`) up to 32 tokens as 8-row tiles instead of leaving them at 8; prefill and rounds of up to 8 tokens are unchanged. TP2 on V100-PCIE, greedy code, round p50: C=2 18.83 -> 14.39 ms (508.7 -> 651.9 tok/s), C=4 26.19 -> 24.67 ms, C=1 unchanged with identical text (6/6).

#### Stage 2: Wide Speculative Verification (verify > 8 tokens)
- **Wide Verification Ceiling**: Verification rounds may now verify up to `SPEC_VERIFY_K_CEIL + 1 = 16` tokens (1 base + up to 15 drafts), up from the 8-token frontier, so model-free suffix-drafted rounds can verify long repeated spans in a single round (#1685-style wide verify). The model drafter stays at its configured `--mtp-steps` depth; only suffix rounds use the wide tier, and model rounds never select a width beyond the drafter's step count.
- **Layer Coverage**: The fused GDN verify kernel (`kGdnVerifyTMax` 8 → 16, shared-memory verify/replay structs, rollback-buffer and conv-history strides), the runtime replay allocation and VRAM budget mirror (slot pool and step capacity sized for the widest legal round), `verify_replay_dims_eligible` (`k1 <= 16`), the DFlash2 verify slabs and external-draft upload target, the scheduler K limit (`MAX_K` 7 → 15) and online cost tables (roofline extrapolated to `k <= 15` until Track A calibrates), per-K telemetry (`rounds_by_k`, `spec_cost_samples_by_k`, `onecat_spec_decode_rounds_by_k` in `/metrics`, `onecat bench` tier deltas), and the CUDA Graph layer: wide tiers capture **verify+sync only** (the draft graph is never launched for host-proposed rounds — `upload_external_drafts` replaces it), with graph-key consistency between capture and execute sides.
- **VRAM Balance (RSI-0094 rebased)**: The 3-in-1 replay buffers are sized for the fixed 16-stride kernel layout, trimming pre-lane KV ~6% at auto concurrency (C=16: ~299K → ~282K tokens) and, at the extreme synthetic C=64 budget case, below the full-context guarantee (~174K tokens). Production C=4 is unaffected in practice (~100 MiB, ~8K tokens). Parameterizing the rollback-buffer stride through the C ABI is the follow-up that makes this cost pay-as-you-go.
- **Track A/B Preserved**: Track A (`--no-spec-dynamic`) still captures and runs exactly `[max_k]`; the wide tier is captured on eager buckets under Track B and degrades gracefully (model widths, then eager) when its capture fails.

---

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
