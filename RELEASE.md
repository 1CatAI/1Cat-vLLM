# 1CatRT 2.0.0 Release Notes

**1CatRT 2.0.0** (formerly 1Cat-vLLM V2) is the first official release of the pure-Rust 2024 + zero-PyTorch ahead-of-time (AOT) CUDA 12.8 inference engine engineered specifically for **NVIDIA Tesla V100 (SM70)**. It pairs a single native executable (`onecat`) with a precompiled SM70 kernel library (`lib1cat_sm70.so`, C ABI `20302`) — eliminating Python runtime startup overhead, PyTorch/libtorch bloat, and runtime Triton/NVCC JIT compilation.

> Legacy Python/PyTorch V1 (`v1.6.1`, `pip install 1cat_vllm-*.whl`, `vllm serve`) remains archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## Highlights in 2.0.0

### 1. Native ABI `20302` Lockstep & Zero-Spill SM70 Kernels
- **Strict C ABI `20302`**: Both `onecat` and `lib1cat_sm70.so` enforce `ONECAT_ABI_VERSION == 20302` at process startup (`onecat_abi_version()`) alongside automated C ↔ Rust `sizeof`/`offsetof` verification (`test_abi_layout` + `onecat-sys` `abi_layout_tests`) across **335** 1:1 C ABI symbols and **130** checked descriptor structs.
- **Compile-Time Silicon Hygiene**: All AOT `sm_70` kernels are audited via `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`, zero local/stack spills).
- **Zero-`LD_LIBRARY_PATH` Distribution**: Embedded `$ORIGIN` and `$ORIGIN/../lib` RUNPATH allows installed `onecat` and `lib1cat_sm70.so` pairs (and optional bundled CUDA 12 runtime libs) to run out of the box without modifying `LD_LIBRARY_PATH`.

### 2. Six Modular `0 unsafe` Model Families & Native Quantization
- `qwen35_dense`: Qwen3.5 / Qwen3.8-27B (NVFP4 / FP8 / FP16, GDN hybrid attention, MTP-4 / DFlash2).
- `qwen4_moe`: Qwen4-35B-A3B & Qwen3.5-35B-A3B MoE (FP8 / NVFP4, GDN + QSA sparse attention + PLE + L2 HiCache, TQ4-NC 4-bit KV + DCP=2, bounded 2048-token DFlash2 sliding ring).
- `deepseek_v41`: DeepSeek-V4.1-Flash-1017 (MXFP4 + MLA + 4-stream mHC + per-instance/per-layer isolated Engram + exact full-vocab DSpark-5 multi-node `PP4×TP4×DCP4`, 512K commercial runtime, 2048-slot prefix state pool, pure-Rust `onecat engram` sidecar builder with CRC32 verification).
- `gemma4`: Gemma 4 (`E2B`, `E4B`, `26B-A4B` MoE, `31B` Dense, FP8/NVFP4/WNA16 native GeGLU MoE, GPU softcap, PLE, YOCO KV sharing, Vision, MTP).
- `llama_qwen`: Generic Llama / Qwen2.5 / Qwen3 / Qwen3.6 GQA Dense (Safetensors, WNA16 AWQ/GPTQ, GGUF, multi-image Qwen-VL Vision).
- `inkling2`: Inkling-2 / Inkling-2-Mini (fused SConv + TQ8, bounded SWA modulo-ring KV cache, ViT-23L Vision, Block AttnRes, mixed NVFP4/MXFP8).

### 3. Unified Radix Cache, SGLang-Aligned Scheduler & Cross-Cluster PD Disaggregation
- **UnifiedRadixCache & FlashStates Unit Eviction**: Configurable `--schedule-policy lpm|fcfs`, `--radix-eviction-policy state_cost|lru`, `--hybrid-checkpoints-level minimal|fork_endpoint|chunked`, `AdmissionWatermark`, session protection, and L2 CPU pinned-RAM HiCache (`--hicache-gb`).
- **Cross-Cluster PP4 IB RDMA PD Disaggregation (`--pd-role prefill|decode`)**: Binary PD prefill wire framing, pre-flight liveness probing with warm-handshake retry, and dual-pool PD routing via `onecat router --prefill ... --decode ...`.
- **Dynamic Multi-Tenant LoRA**: Native zero-spill SM70 `onecat_lora_bgmv_add_fp16` kernels, startup `--lora name=path`, hot-load/unload endpoints (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`), and per-adapter RadixCache tenant isolation.

### 4. Production Serving, Verification & Security Hardening
- **OpenAI & Anthropic API Parity**: `/v1/chat/completions`, `/v1/completions` (token-ID prompts, `echo`, `logprobs` raw bytes), `/v1/responses` (including `previous_response_id` & `item_reference`), `/v1/embeddings`, `/v1/messages` (streaming/non-streaming `thinking` & `tool_use`), `thinking_token_budget`, `/tokenize`, `/health`, `/ready`, `/metrics` (Prometheus including speculative decode counters), `/v1/1cat/status`, and `onecat router`.
- **Fail-Closed Control & SSRF Boundaries**: Mutating control endpoints (`/v1/sleep`, `/v1/wake`, `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, router `/v1/router/workers`) fail closed with HTTP 403 unless `--api-key` is configured; Decode nodes strictly allowlist `X-Onecat-Pd-Prefill` hints against configured `--pd-prefill` peers; local `file://` media and private-network media URLs are blocked by default.
- **20/20 Hygiene Gate & Prebuilt Installers**: Zero Python/PyTorch, zero hot-path `getenv()`, strict crate DAG, 335/335 FFI parity, and zero-`LD_LIBRARY_PATH` installers (`.tar.gz`, `.deb`, one-line `install.sh`, and `docker/Dockerfile.v2`).

---

## Breaking Changes & Migration from V1 (`v1.6.1`)

1CatRT 2.0.0 is a complete native rewrite. Python `.whl` packages, `pip install`, `vllm serve`, and `VLLM_SM70_*` environment variables are **removed** on `main` (preserved on `release/v1.6` / `v1.6.1`).

| V1 (`v1.6.1`, Python/PyTorch) | 1CatRT `2.0.0` (Rust + SM70 CUDA) | Notes |
| --- | --- | --- |
| `pip install 1cat_vllm-*.whl` | One-line `install.sh`, `.deb`, `.tar.gz`, or `docker/Dockerfile.v2` | Zero Python/PyTorch/CUDA Toolkit runtime required (bundled packages need only the NVIDIA driver) |
| `vllm serve <model> -tp 4` | `onecat serve --model <local_path> --tp 4` | `--model` takes a local Safetensors/GGUF/`.1cw` path (no online HF auto-download); first run auto-packs `.1cw` into `~/.cache/1cat/packs` |
| `--spec-model <draft_dir>` | `--dflash2-dir <dir>` or `--dspark-dir <dir>` | Explicit `--mtp-steps 0..7` overrides auto-detected draft width |
| `VLLM_SM70_*` env vars | Typed CLI flags (`onecat plan --model ... --json`) | Zero env-var zoo (`EngineConfig <= 25` fields) |
| `--kv-cache-dtype fp8_e5m2` | `--kv-codec fp16\|int8\|fp8\|nvfp4` | Inspect effective plan with `onecat plan --json` |
| Python pre-check / `nvidia-smi` | `onecat doctor --json` | Checks ABI `20302`, SM70 clocks, ECC, NVLink topology |
| DeepSeek Engram / DSpark scripts | `onecat engram --model <hf> --out <dir>` + `ONECAT_ENGRAM_DIR` / `ONECAT_DSPARK_DIR` | Pure-Rust sidecar builder with read-back CRC32 verification |

---

## Verification Status Matrix

| Component / Model Path | Status | Verification Method |
| --- | --- | --- |
| Source, FFI & Leak Hygiene (20/20 gates) | **Verified (`2.0.0` / ABI `20302`)** | `bash tools/v2/check_v2_hygiene.sh --check-source .` (335/335 C ABI ↔ Rust FFI parity) |
| C ABI `20302` Layout, AOT SM70 Build & PTX Zero-Spill | **Verified in CI & on V100** | `test_abi_layout`, `onecat-sys` layout tests, `--check-elf`, `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`) |
| Pure-Rust Workspace Clippy (`-D warnings`) & Unit Tests | **Verified (`2.0.0`)** | `cargo fmt --check`, `cargo clippy --workspace --locked --all-targets -- -D warnings`, `cargo test --workspace --locked` |
| `qwen35_dense` (`Qwen3.8-27B` NVFP4, `Qwen3.5-27B` FP8) | **Verified on V100** | Track A FP16 & `64K` INT8 KV bench, `onecat verify`, Short + `8K–64K` Long KL (`0.00011–0.00054 nats`, `100%` Top-1 on TP4) |
| `qwen4_moe` (`Qwen4-35B-A3B` NVFP4/FP8 + DFlash2-7, `Qwen3.5-35B-A3B`) | **Verified on V100** | 4×16GB & 4×32GB V100 benches, DFlash2 2048 ring A/B, TQ4-NC 4-bit KV, Short/Long KL |
| `deepseek_v41` (`DS-V4.1-Flash` `PP4×TP4×DCP4` + DSpark-5 + Engram) | **Verified on 16× V100** | 16× V100 512K commercial runtime, DSpark-5 exact full-vocab sampling, 148K prefix resume, IB RDMA PD disaggregation |
| `gemma4`, `inkling2`, `llama_qwen` (Safetensors / WNA16 / GGUF / Vision) | **Verified on V100** | Gemma 4 GPU softcap KL (`0.000153 nats`), Inkling-2 SWA modulo-ring & ViT-23L, Qwen2.5-7B 6-quant KL |
| Release Installers (`.tar.gz`, `.deb`, `install.sh`, `Dockerfile.v2`) | **Verified** | `package_release.sh --bundle-cuda --deb` & `--thin --deb`, zero build-host `RUNPATH` check, `onecat doctor` |

---

## Known Limitations

- **Local checkpoint paths only**: `--model` does not download Hugging Face repo IDs automatically; download checkpoints locally before running `onecat plan` or `onecat serve`.
- **Multi-node PP4 / PD dependency**: Single-node TP1/TP2/TP4 requires no NCCL; multi-node `PP > 1` and disaggregated PD require `libnccl.so.2` on the host (loaded lazily via `dlopen`).
- **Audio inference**: `onecat-vision` includes a pure-Rust WAV / Log-Mel frontend, while current model runners reject audio inference until an audio encoder is wired.
- **Hybrid multi-document tail-edit caching (`RSI-0095`)**: Under small recurrent prefix-state pools after many short requests, editing only the tail of a subsequent long document on hybrid GDN models can temporarily miss periodic checkpoints and trigger full prefill; increasing `--prefix-state-vram-ratio` or using `--hybrid-checkpoints-level chunked` mitigates this until the dedicated pool-budget fix lands.

---

## Installation, Packaging, Upgrade & Rollback

> **Always upgrade `onecat` and `lib1cat_sm70.so` together.** Mismatched pairs fail fast at startup when `onecat_abi_version()` does not match `20302`.

### 1. Install Prebuilt Release (Linux x86_64 + V100)

```bash
# Option A: One-line installer (portable CUDA 12 bundle; pass --user or --thin as needed)
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash

# Option B: Ubuntu / Debian .deb package
sudo apt install ./1catrt_2.0.0_amd64.deb

# Option C: Manual tarball verification & side-by-side install
sha256sum --check 1catrt-2.0.0-linux-x86_64-sm70.tar.gz.sha256
tar -xzf 1catrt-2.0.0-linux-x86_64-sm70.tar.gz
sudo bash 1catrt-2.0.0-linux-x86_64-sm70/install.sh /opt/1catrt-2.0.0

# Pre-flight validation
onecat --version
onecat doctor --json
```

### 2. Build Release Archives from Source (Recommended: Ubuntu 22.04 + CUDA 12.8)

```bash
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j"$(nproc)"
ONECAT_SM70_LIB_DIR="$PWD/build/cpp" ONECAT_RELEASE_BUILD=1 \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

# Portable bundle + .deb (includes CUDA 12 runtime libs; subject to NVIDIA CUDA EULA):
bash tools/v2/package_release.sh --bundle-cuda --deb crates/target/release/onecat build/cpp/lib1cat_sm70.so dist

# Pure Apache-2.0 thin archive + .deb (zero NVIDIA .so files; host provides CUDA 12 runtime):
bash tools/v2/package_release.sh --thin --deb crates/target/release/onecat build/cpp/lib1cat_sm70.so dist
```

### 3. Instant Rollback

1. Point your service unit / symlink back to the previous installation prefix — or check out tag `v1.6.1` if rolling back to legacy V1.
2. Restart the service and confirm `/health` and `/v1/1cat/status`.
3. If a pack format change requires repacking, pass a fresh `--cache-dir` so prior `.1cw` packs remain intact.

---

## License & Third-Party Notices

- Project license: [Apache-2.0](LICENSE)
- Third-party attributions (GGML/llama.cpp MIT lookup tables and optional NVIDIA CUDA Toolkit EULA notice): [NOTICE](NOTICE)
