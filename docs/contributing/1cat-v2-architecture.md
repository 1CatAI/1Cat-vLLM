# 1Cat-LLM v2 Architecture, Operator & Model Engineering Constitution

> Canonical agent & developer contract for the **1Cat-LLM v2** native inference engine (`lib1cat_sm70.so` + pure-Rust 2024 `onecat` binary). Legacy V1 (PyTorch/Python) is preserved read-only on `release/v1.6` and tag `v1.6.1`.
>
> For the full codebase navigation map, reusable block catalog, step-by-step onboarding playbooks, and `v2.3–v3.0` roadmap, see [`docs/design/v2-codebase-guide-and-roadmap.md`](../design/v2-codebase-guide-and-roadmap.md).

---

## 1. Six-Layer Acyclic Stack (`v2.3.0` / ABI `20300` Baseline)

```text
[L5] crates/onecat-cli, onecat-serve          (Single binary CLI + Prefix-Aware DP Router; OpenAI /v1/{chat/completions,
       |                                       completions,responses,embeddings}, Anthropic /v1/messages, Tool Calling,
       |                                       Reasoning Parsers, llguidance Grammar, Vision Input, Sleep/Wake, /metrics)
[L4] crates/onecat-engine                     (Pure-Phase Continuous Batching + CPU-GPU Async Overlap Scheduler,
       |                                       Adaptive SpecDecode, Single-Node TP & Multi-Node PP4xTP4 IB, Graph Runner)
[L3] crates/onecat-plan, onecat-weights,      (Deterministic SM70ExecutionPlan, Pure-Rust HF/GGUF/WNA16/ViT .1cw Packer
     onecat-kv, onecat-vision, onecat-models   & Cache, SGLang RadixCache + Hybrid Snapshots, SM70 Vision Tower,
       |                                       Zero-Unsafe Modular Model Recipes (default <= 800 LOC) + Shared blocks/*)
[L2.5] crates/onecat-ops -> onecat-sys        (Safe typed GPU/Host/Pinned/P2P-LL wrappers; single-source FFI)
       |  pure C ABI: csrc/sm70/include/onecat/*.h (292 symbols, ABI 20300 layout-checked structs, zero CUDA/Torch headers)
[L2] csrc/sm70/kernels/{common,gemm,          (AOT sm_70 kernels across 8 capability families; max_lmem == 0B)
       attention,moe,norm_quant,ssm,spec_decode,vision}
       |
[L1] csrc/sm70/comm/{nvlink_*, nccl_comm}     (1-RTT Zero-Barrier LL AllReduce, DirectPush AR+RMSNorm,
       |                                       1-Hop P2P-LL Top1x Argmax, Multi-Node IB NCCL via dlopen)
[L0] csrc/sm70/runtime/*                      (DeviceSession, VramPool, PinnedRing, GraphCache, Abort, Trace)
```

Dependencies strictly flow top-down (`L5 -> L4 -> L3 -> L2.5 -> L2/L1/L0`). Never introduce reverse or lateral cyclic imports across layers.

---

## 2. Hard Invariants (CI-Enforced via `tools/v2/check_v2_hygiene.sh` [18 Source + ELF + Fmt/Clippy] & `onecat audit-ptx`)

1. **Zero Python / PyTorch / Runtime JIT**: Zero `.py` files under `csrc/`, `crates/`, `tools/v2/`, `docker/`, `.github/`; zero `libtorch*`/`libpython*` in `readelf -d` (`DT_NEEDED`).
2. **Capability-Family Kernel Taxonomy**: Every SM70 kernel lives under `csrc/sm70/kernels/<family>/` (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`). Never add model-named kernel directories or scattered build scripts.
3. **Generic C ABI Naming & 1:1 FFI Parity**: Never expose model- or shape-prefixed C ABI functions under `csrc/sm70/include/onecat/` (use capability names such as `onecat_rel_paged_attention`, `onecat_sconv_*`, `onecat_moe_nvfp4_*`). Every header declaration must match `crates/onecat-sys/src/ffi.rs` 1:1.
4. **Single-Source FFI & Zero `unsafe` in Upper Crates**: `extern "C"` lives exclusively in `crates/onecat-sys/`. `crates/onecat-ops/` wraps raw pointers into typed descriptors (zero `clippy::too_many_arguments` exemptions). `onecat-{models,engine,serve,vision}` must contain **zero `unsafe` blocks**.
5. **Cohesive-First Anti-Monolith LOC Caps**:
   - Non-`onecat-sys` Rust files: **`<= 800 LOC` default**; genuinely cohesive core engine state machines / data structures may be explicitly allowlisted in `tools/v2/loc_allowlist.txt` (with a `// onecat-loc-exempt: <reason>` header in the first 10 lines) up to a **hard ceiling of `1,600 LOC`**. Never use exemptions for helper bags or duplicated code.
   - CUDA `.cu` / `.cuh` files under `csrc/sm70/{kernels,comm}`: **`<= 1,500 LOC`**
   - Public C ABI headers under `csrc/sm70/include/onecat/*.h`: **`<= 800 LOC`**
6. **Zero Panic / Zero Env-Var Zoo**: Zero production `.unwrap()` / `.expect()` across `crates/onecat-{kv,weights,vision,plan,models,engine,serve,cli}/src/` (allowed inside `#[cfg(test)]`). Zero `getenv()` in `csrc/sm70/kernels/`. All runtime knobs flow through `onecat-plan::EngineConfig` (**`<= 25` typed fields**) into `SM70ExecutionPlan`.
7. **Compile-Time SM70 Silicon Hygiene**: `onecat audit-ptx --strict` requires `sms=['70']`, **`max_lmem == 0B`** (zero local/stack spill, even for allowlisted kernels), and `regs <= 128` outside explicitly allowlisted WMMA prefill/GDN kernels.
8. **Zero-Config Commercial Defaults & Dual-Track SpecDecode Benchmarking**:
   - `onecat serve` defaults to Vision ON (unlimited images), Tool Calling ON, Prefix Cache ON, Adaptive Speculative Decoding ON (`--spec-dynamic`).
   - Always benchmark speed regressions on **Track A (`--no-spec-dynamic`, fixed-K raw `ms/round`)** and report **Track B (default dynamic)** separately on real workloads. Never mask verify latency regressions behind high acceptance rates.
9. **Zero Internal Cluster / Host / NAS Leaks**: Never commit hardcoded internal cluster paths, hostnames, private ports, or NAS mount points in tracked code, scripts, Dockerfiles, workflows, or docs (enforced by Gate 18 of `tools/v2/check_v2_hygiene.sh`).

---

## 3. Operator Development Contract (`csrc/sm70/` → `onecat-sys` → `onecat-ops`)

Follow this exact order when adding or modifying an SM70 operator:

1. **Reuse First**: Search `csrc/sm70/include/onecat/ops_*.h` and `csrc/sm70/kernels/<family>/` before writing a new kernel. Extend an existing capability family or descriptor rather than duplicating a GEMM/MoE/Attention path.
2. **Pure-C Descriptor ABI**: Define a flat POD `Onecat*Desc` struct and `OnecatStatus onecat_<family>_<op>(...)` in the matching `csrc/sm70/include/onecat/ops_*.h` (no CUDA/C++/STL types in headers).
3. **3-Way ABI Layout Lockstep**: Register every new/modified struct in ALL THREE places:
   - `csrc/sm70/runtime/abi_layout.cpp`
   - `csrc/sm70/tests/test_abi_layout.cu`
   - `crates/onecat-sys/src/abi_layout_tests.rs`
4. **Multi-GPU & CUDA Graph Safety**:
   - Guard EVERY stream-only C ABI entry point with `ScopedDevice(unwrap_stream_device(stream))` so multi-GPU TP2/TP4 worker threads never launch on the wrong device.
   - Zero `cudaMalloc`, zero host sync, and zero dynamic allocations on graph-captured paths.
   - Any `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT_TENSOR_OP)` must fall back to `CUBLAS_GEMM_DEFAULT` on `CUBLAS_STATUS_NOT_SUPPORTED` for CUDA 12.0–12.8 compatibility.
   - Preload P2P/DirectPush kernel templates at init; guard all peer ring offsets (`kArM8TotalU4` vs `ar_m64`) and bounds (`slot < 0` in `MtpSync`).
5. **Safe Rust Binding**: Mirror the C ABI 1:1 in `crates/onecat-sys/src/ffi.rs` + `lib.rs`, then expose a safe descriptor wrapper in `crates/onecat-ops/src/<family>.rs`.
6. **Silicon & Numerical Verification**: Add a deterministic CTest under `csrc/sm70/tests/` checking interior + tail shapes, run `ctest`, and pass `onecat audit-ptx --strict` (`lmem == 0B`).

---

## 4. Model Integration Contract (`plan` → `weights` → `models` → `serve`)

Follow this exact order when onboarding a new model architecture or quantization:

1. **Extend Before Forking**: Map the model onto an existing `ModelFamily` (`llama_qwen`, `qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `inkling2`) whenever possible. Only add a new runner module when the forward topology fundamentally differs (e.g., looped transformer, MLA, 4-stream mHC).
2. **Reuse `crates/onecat-models/src/blocks/*`**: Never re-implement KV arenas (`PagedKvArena`), step staging (`StepDeviceStaging`), LM heads (`UnifiedLmHead`), GDN/state pools (`GdnPool`), speculative engines (`DFlash2`, `SpecDriver`), vision bridges (`VisionBridge`), or CUDA graph runners (`GraphRunner`).
3. **Audit Full `config.json` & Quant Metadata Up Front**: Inspect raw `config.json`, `hf_quant_config.json`, and `model.safetensors.index.json` for non-obvious features before coding: loop configs, `local_layer_ids` SWA masks, mixed per-layer quant (`NVFP4` + `MXFP8`), `unpadded_vocab_size`, logit/SwiGLU softcaps, dynamic convolutions, and special reasoning/tool tags.
4. **Pure-Rust Streaming `.1cw` Packer (`onecat-weights`)**: Wire detection in `auto_pack/detect.rs`, implement streaming TP/PP sharding with `--dedup-replicated` support, skip unused embedded MTP when `--dflash2-dir` is passed, and add synthetic unit tests covering TP1/TP2/TP4 shapes & dtypes.
5. **Tight-VRAM & SpecDecode Safety (`onecat-models`)**:
   - Share a single VRAM budget when main + draft KV arenas coexist; auto-step `mtp_max_batch` on tight VRAM (16 GB V100) rather than leaving starvation KV pools.
   - Gate draft loading strictly on `plan.mtp_steps > 0`.
   - Implement `ModelRunner` prefix-snapshot hooks for any recurrent/conv state so Radix Prefix Cache stays enabled.
   - Keep model files `<= 800 LOC` by default by splitting `weights.rs`, `forward.rs`, `moe.rs`, `mtp_round.rs`, etc. (only cohesive core state machines qualify for `tools/v2/loc_allowlist.txt` up to `1,600 LOC`).
6. **Serving Parity (`onecat-serve`)**: Wire chat template, reasoning parser (strip tags cleanly even when `enable_thinking=false`), tool parser, and embeddings without adding model-name hacks inside `onecat-engine`.
7. **Hardware Sign-Off Gate (L0–L4)**:
   - L0: 20/20 `check_v2_hygiene.sh`, `audit-ptx --strict`, `ctest`, `cargo test --workspace`.
   - L1/L2: Bit-exact greedy parity (`MTP=0 == MTP_K`, `TP=1 == TP=2 == TP=4`), Track A `C=1/2/4/8/16`, `8K` & `256K` INT8 KV, Track B real coding.
   - L3/L4: GSM8K/MATH/HumanEval/C-Eval, `T=0.7` retention, 4K+ Prefix Cache speedup, BFCL Tools, Strict JSON, Embeddings, and unlimited-image Vision (for VLMs).

---

## 5. Standard Verification Commands (SM70 V100 Host)

```bash
# 1. SM70 CUDA build & 8/8 CTests (ABI layout, comm, GEMM/MoE, attn/SSM, vision, WNA16, GGUF)
cmake --build /path/to/sm70-build -j 16
ctest --test-dir /path/to/sm70-build --output-on-failure

# 2. Rust format, clippy (-D warnings), workspace tests & release binary
(cd crates && cargo fmt --all -- --check)
(cd crates && cargo clippy --workspace --all-targets -- -D warnings)
(cd crates && cargo test --workspace)
(cd crates && cargo build --release --bin onecat)

# 3. Compile-time SM70 PTX spill audit (lmem == 0B) & 20/20 hygiene gate
onecat audit-ptx --strict /path/to/sm70-build/lib1cat_sm70.so
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . /path/to/sm70-build

# 4. Live Track A benchmark & Golden Matrix verification
onecat bench --model <pack_or_hf> --tp 4 --concurrency 1 --no-spec-dynamic
onecat verify --base-url http://127.0.0.1:18000 --model <name>
```
