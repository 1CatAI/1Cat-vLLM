# 1Cat-vLLM 2.3.0 Release Notes

**1Cat-vLLM 2.3.0** is the Pure-Rust 2024 + zero-PyTorch AOT CUDA 12.8 inference engine engineered specifically for **NVIDIA Tesla V100 (SM70)**. It pairs a single native executable (`onecat`) with a precompiled SM70 kernel library (`lib1cat_sm70.so`, C ABI `20300`) — eliminating Python runtime startup overhead, PyTorch/libtorch bloat, and runtime Triton/NVCC JIT compilation.

> Legacy V1 (`v1.6.1`, Python/PyTorch) remains archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## Highlights in 2.3.0

### 1. Native ABI `20300` Lockstep & Zero-Spill SM70 Kernels
- **Strict C ABI `20300`**: Both `onecat` and `lib1cat_sm70.so` enforce `ONECAT_ABI_VERSION == 20300` at process startup (`onecat_abi_version()`) alongside automated C ↔ Rust `sizeof`/`offsetof` verification (`test_abi_layout` + `onecat-sys` `abi_layout_tests`) across **292** 1:1 C ABI symbols.
- **Compile-Time Silicon Hygiene**: All AOT `sm_70` kernels are audited via `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`, zero local/stack spills).
- **Zero-`LD_LIBRARY_PATH` Execution**: Embedded `$ORIGIN` and `$ORIGIN/../lib` RUNPATH allows co-located `bin/onecat` and `lib/lib1cat_sm70.so` installs to run without modifying `LD_LIBRARY_PATH`.

### 2. Expanded Model & Quantization Support (6 Modular `0 unsafe` Recipes)
- `qwen35_dense`: Qwen3.5 / Qwen3.8-27B (NVFP4 / FP8 / FP16, GDN hybrid attention, MTP-4 / DFlash2).
- `qwen4_moe`: Qwen4-35B-A3B MoE (FP8 / NVFP4, GDN + QSA sparse attention + PLE + DFlash2-7).
- `deepseek_v41`: DeepSeek-V4.1-Flash-1017 (MXFP4 + MLA + 4-stream mHC + per-instance/per-layer isolated Engram + DSpark5 multi-node `PP4×TP4`).
- `gemma4`: Gemma 4 (`E2B`, `E4B`, `26B-A4B` MoE, `31B` Dense, PLE, YOCO KV sharing, SigLIP/Unified vision, Q-only MTP).
- `llama_qwen`: Generic Llama / Qwen2.5 / Qwen3 / Qwen3.6 GQA Dense (Safetensors, WNA16 AWQ/GPTQ, GGUF).
- `inkling2`: Inkling-2 (Short-Conv, Block AttnRes, relative paged attention, mixed NVFP4/MXFP8).

### 3. Fail-Closed Benchmarking, Verification & Pack Management
- **Unified `ms/round` Timing**: `onecat bench` measures end-to-end speculative round latency (draft, verify, synchronization, and scheduling) cleanly across Track A (`--no-spec-dynamic`) and Track B (default dynamic draft width).
- **Fail-Closed `onecat verify`**: Supports both HTTP end-to-end verification (`math`, `code`, `zh`, `niah` with baseline throughput gates) and local greedy token-prefix + decode throughput regression checks.
- **Multi-Rank `.1cw` Loader & Cache CLI**: Multi-rank `.1cw` header prechecks before allocating VRAM, transparent auto-packing into `~/.cache/1cat/packs` (or `--cache-dir`), and `onecat cache ls|clear`.
- **Auto-TP, Auto `max_context`, & KV OOM Graceful Finish**: Automatically resolves TP degree and VRAM-safe `max_context` when omitted, and finishes sequences gracefully under tight KV pressure.

### 4. Production Serving, Numerical Fidelity & Open-Source Hygiene Hardening
- **OpenAI & Anthropic Fidelity**: `/v1/chat/completions`, `/v1/completions` (including OpenAI/vLLM integer token-ID array prompts & exact `top_logprobs` deduplication), `/v1/responses`, `/v1/embeddings`, `/v1/messages` (streaming & non-streaming `thinking` and `tool_use` blocks), Prometheus `/metrics`, `/v1/1cat/status`, and Prefix-Aware DP `onecat router`.
- **KL-Audited Numerical Hardening**:
  - Gemma 4 `final_logit_softcapping` moved to zero-spill GPU `logit_softcap_mask_fp16` across unsharded TP=1, sharded TP>1, and speculative verify paths (reducing V100 KL vs official vLLM BF16 by 593× to `0.000153–0.000156 nats`).
  - Qwen4 Layer-1 PLE async `copy_stream` writes fenced behind `compute_stream` via `d_emb_safe` to eliminate multi-chunk (`>4K`) long-context PLE data races with zero decode/verify latency overhead.
  - Inkling-2 structural framing tags preserved in detokenizer and aligned with official chat/tool templates across OpenAI, Anthropic, and Responses endpoints.
- **20/20 Hygiene Gate**: `tools/v2/check_v2_hygiene.sh` enforces zero Python/PyTorch, zero hot-path `getenv()`, zero `unsafe` in upper crates, LOC caps, 1:1 FFI parity, zero production `.unwrap()/.expect()`, strict crate DAG, zero `ModelFamily::` branching in `onecat-engine`, and zero internal cluster/host/NAS path leaks.
- **Minimal Docker Runtime & Thin Packaging**: `docker/Dockerfile.v2` removes unnecessary `libnccl2` from the default single-node runtime stage; `tools/v2/package_release.sh` supports `--thin` (pure Apache-2.0 archive, zero NVIDIA `.so`s) and `--bundle-cuda` (portable bundle with explicit NVIDIA CUDA EULA notice in `NOTICE` and `CUDA_EULA_NOTICE.txt`).

---

## Breaking Changes & Migration from V1 (`v1.6.1`)

1Cat-vLLM 2.x is a complete native rewrite. Python `.whl` packages, `pip install`, `vllm serve`, and `VLLM_SM70_*` environment variables are **removed** on `main` (preserved on `release/v1.6` / `v1.6.1`).

| V1 (`v1.6.1`, Python/PyTorch) | V2 (`2.3.0`, Rust + SM70 CUDA) | Notes |
| --- | --- | --- |
| `pip install 1cat_vllm-*.whl` | Build from source, tarball (`install.sh`), or `docker/Dockerfile.v2` | Zero Python/PyTorch runtime required |
| `vllm serve <model> -tp 4` | `onecat serve --model <model> --tp 4` | Auto-packs HF Safetensors or GGUF into `.1cw` cache on first run |
| `--spec-model <draft_dir>` | `--dflash2-dir <dir>` or `--dspark-dir <dir>` | Explicit `--mtp-steps 0..7` overrides auto-detected draft width |
| `VLLM_SM70_*` env vars | Typed CLI flags (`onecat plan --model ... --json`) | Zero env-var zoo (`EngineConfig <= 25` fields) |
| `--kv-cache-dtype fp8_e5m2` | `--kv-codec fp16\|int8\|fp8\|nvfp4` | Inspect effective plan with `onecat plan --json` |
| Python pre-check / `nvidia-smi` | `onecat doctor --json` | Checks ABI `20300`, SM70 clocks, ECC, NVLink topology |
| DeepSeek Engram / DSpark paths | Local `<pack>/engram`, `<pack>/dspark`, or `ONECAT_ENGRAM_DIR` / `ONECAT_DSPARK_DIR` | Zero hardcoded cluster NAS/NVMe paths |

---

## Verification Status Matrix

All hardware and numerical fidelity rows below were executed directly on `2.3.0` (C ABI `20300`) on NVIDIA Tesla V100-SXM2-32GB hardware:

| Component / Model Path | Status on `2.3.0` (ABI `20300`) | Verification Method |
| --- | --- | --- |
| Source & Leak Hygiene (20/20 gates) | **Verified** | `bash tools/v2/check_v2_hygiene.sh --check-source .` |
| C ABI `20300` ↔ Rust FFI Parity (292 symbols) & Layout | **Verified on V100** | `test_abi_layout`, `cargo test -p onecat-sys abi_layout` |
| AOT `sm_70` Build, ELF Check & PTX Zero-Spill (`lmem == 0B`) | **Verified on V100** | `cmake --build`, `--check-elf`, `onecat audit-ptx --strict` |
| Pure-Rust Workspace Unit Tests & Clippy (`-D warnings`) | **Verified** | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` |
| `qwen35_dense` (`Qwen3.8-27B` NVFP4 TP4/TP2 MTP-4 & DFlash2-7, `Qwen3.5-27B` FP8) | **Verified on V100 (`2.3.0`)** | Track A FP16 & `64K` INT8 KV bench, `onecat verify`, Short + `8K–64K` Long KL (`0.00011–0.00054 nats`, `100%` Top-1 on TP4) |
| `qwen4_moe` (`Qwen4-35B-A3B` FP8 + DFlash2-7 TP4, `Qwen3.5-35B-A3B` FP8 TP4) | **Verified on V100 (`2.3.0`)** | Track A `1K–60K` (`C1–C16`) bench, `onecat verify`, `Qwen3.5-35B` Short/Long KL (`0.0022/0.00069 nats`, Long `100%` Top-1), `Qwen4` Short/Long KL (`0.018/0.082 nats`) |
| `deepseek_v41` (`DS-V4.1-Flash` `PP4×TP4` + DSpark5 + Engram) | **Verified on 16× V100 (`2.3.0` serve)** | 16× V100 `PP4×TP4` ABI `20300` live serving + DSpark5 `C1/C4/C8` (Track A `ms/rd` from `v2.0.0`) |
| `gemma4` (`E4B` TP1/TP2, `26B-A4B` MoE TP4, GPU softcap) | **Verified on V100 (`2.3.0`)** | Track A bench, TP1/TP2 official vLLM KL (`0.000153–0.000156 nats`, `100%` Top-5) |
| `inkling2` & `llama_qwen` (Safetensors / WNA16 / GGUF / Vision) | **Verified on V100 (`2.3.0`)** | 6-quant KL (`0.0085–0.0387 nats`), multi-image Vision, Inkling-2 20/20 math + 16K NIAH + `80×C16` soak |
| Release Tarballs (`--thin` / `--bundle-cuda`) & Dockerfile | **Tarballs Verified; Dockerfile Static** | `package_release.sh` verified on V100; `docker/Dockerfile.v2` statically reviewed (run `docker build` on a Docker host) |

---

## Packaging, Upgrade & Rollback

> **Always upgrade `onecat` and `lib1cat_sm70.so` together.** Mismatched pairs fail fast at startup when `onecat_abi_version()` does not match `20300`.

### 1. Build a Release Archive

```bash
# Pure Apache-2.0 thin archive (zero NVIDIA .so files; target host provides CUDA 12 runtime):
bash tools/v2/package_release.sh --thin crates/target/release/onecat build/cpp/lib1cat_sm70.so dist

# Portable archive bundling CUDA 12 runtime libs (subject to NVIDIA CUDA EULA; see NOTICE):
bash tools/v2/package_release.sh --bundle-cuda crates/target/release/onecat build/cpp/lib1cat_sm70.so dist
```

### 2. Side-by-Side Upgrade

```bash
# Verify archive checksum and install into a versioned prefix (keep the prior prefix intact!)
sha256sum --check dist/onecat-v2-2.3.0-linux-x86_64-sm70-thin.tar.gz.sha256
tar -xzf dist/onecat-v2-2.3.0-linux-x86_64-sm70-thin.tar.gz
bash onecat-v2-2.3.0-linux-x86_64-sm70-thin/install.sh /opt/onecat-2.3.0

# Pre-flight validation before switching traffic
/opt/onecat-2.3.0/bin/onecat doctor --json
/opt/onecat-2.3.0/bin/onecat verify --base-url http://127.0.0.1:18000 --model <served-name>
```

### 3. Instant Rollback

1. Point your service unit / symlink back to the previous installation prefix (e.g. `/opt/onecat-2.2.x/bin/onecat`) — or check out tag `v1.6.1` if rolling back to legacy V1.
2. Restart the service and confirm `/health` and `/v1/1cat/status`.
3. If cached `.1cw` packs need regeneration after a format change, run `onecat cache clear` (or pass a fresh `--cache-dir`).

---

## License & Third-Party Notices

- Project license: [Apache-2.0](LICENSE)
- Third-party attributions (GGML/llama.cpp MIT lookup tables and optional NVIDIA CUDA Toolkit EULA notice): [NOTICE](NOTICE)
