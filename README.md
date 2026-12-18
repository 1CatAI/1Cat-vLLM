```text
  ▄██▄      ▄██▄
 █▀  ▀█▄▄▄▄█▀  ▀█     ▄▄    ▄▄▄▄▄           ▄▄    ▄▄▄▄▄▄  ▄▄▄▄▄▄▄
█▀              ▀█  ▄███   ██▀▀▀██  ▄▄▄▄▄  ▄██▄▄▄ ██▀▀▀██ ▀▀███▀▀
█   ▀▄           █    ██   ██      ▀▀▀▀▀██ ▀██▀▀▀ ██▄▄▄██   ███
█    ▄▀          █    ██   ██      ▄█▀▀▀██  ██    ████▀▀    ███
█   ▀    ▀▀▀▀▀   █  ▄▄██▄▄ ██▄▄▄██ ██▄▄▄██  ██▄▄▄ ██ ▀█▄    ███
▀█▄            ▄█▀  ▀▀▀▀▀▀  ▀▀▀▀▀   ▀▀▀▀ ▀   ▀▀▀▀ ▀▀   ▀▀   ▀▀▀
  ▀▀▀▀▀▀▀▀▀▀▀▀▀▀
```

# 1CatRT

**English** · [简体中文](README.zh-CN.md)

<p align="center"><strong>Make Volta Fast Again.</strong></p>

<p align="center">
  <a href="crates/Cargo.toml"><img src="https://img.shields.io/badge/version-v2.0.0-2ea44f?style=flat-square" alt="1CatRT · v2.0.0"></a>
  <a href="#qwen-on-four-gpus"><img src="https://img.shields.io/badge/benchmarks-V100-ff8c00?style=flat-square" alt="V100 benchmarks"></a>
  <img src="https://img.shields.io/badge/GPU-Tesla%20V100%20%7C%20SM70-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Tesla V100 / SM70">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square" alt="CUDA 12.8">
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/1CatAI/1CatRT/stargazers"><img src="https://img.shields.io/github/stars/1CatAI/1CatRT?style=flat-square&logo=github" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases"><img src="https://img.shields.io/badge/Release-GitHub-24292f?style=flat-square&logo=github&logoColor=white" alt="GitHub releases"></a>
  <a href="#join-the-community"><img src="https://img.shields.io/badge/WeChat-YM__isi-07C160?style=flat-square&logo=wechat&logoColor=white" alt="WeChat community"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Join the official Discord"></a>
</p>

**Run Qwen on four GPUs or deploy DeepSeek across a single rack.**

1CatRT, formerly 1Cat-vLLM, is an open-source inference engine for NVIDIA Tesla V100 GPUs. V2 schedules requests, manages caches and runs models in Rust, using ahead-of-time CUDA kernels built for Volta. Inference requires no Python, PyTorch or vLLM installation.

| Deployment | Hardware | Common workloads | Demo |
| --- | --- | --- | --- |
| **[Qwen on four GPUs](#qwen-on-four-gpus)** | 4 × V100, 64 or 128 GB total | Code generation, file rewrites, shared coding assistants | [1Cat S4N](https://www.bilibili.com/video/BV1J4khz5EQd/) |
| **[DeepSeek rack](#deepseek-rack)** | 18U, 16 × V100, 512 GB total | Private API serving, long documents, multi-turn code review | [Rack tour](https://www.bilibili.com/video/BV1btkrzWE1h/) |

[Hardware demos](#hardware-demos) · [Join the community](#join-the-community) · [Architecture](#architecture) · [Qwen benchmarks](#qwen-on-four-gpus) · [DeepSeek benchmarks](#deepseek-rack) · [GPU scaling](#gpu-scaling) · [Quick start](#quick-start)

## Hardware demos

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1J4khz5EQd/"><img src="docs/assets/demo/bilibili-BV1J4khz5EQd-s4n-qwen4.jpg" alt="1Cat S4N · Qwen4 on four V100s" width="100%"></a><br>
<b>1Cat S4N · Qwen4 on four V100s</b><br>
<sub><a href="https://www.bilibili.com/video/BV1J4khz5EQd/">▶ Bilibili · 3:01</a></sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1yQk4z6Evw/"><img src="docs/assets/demo/bilibili-BV1yQk4z6Evw-qwen4-day0.jpg" alt="Qwen4 launch demo · Concurrent coding agents" width="100%"></a><br>
<b>Qwen4 launch demo · Concurrent coding agents</b><br>
<sub><a href="https://www.bilibili.com/video/BV1yQk4z6Evw/">▶ Bilibili · 5:41</a></sub>
</td>
</tr>
</table>

These videos show earlier builds. See the [V2 benchmarks](#qwen-on-four-gpus) for the test configurations and measured throughput.

## Join the community

Scan the WeChat code or [join the 1CatAI Discord](https://discord.gg/JXg75npf3e) to discuss V100 setups and model support. If the WeChat code expires, add `YM_isi` and mention **1CatRT** for a new invite.

<table align="center">
<tr>
<td align="center" width="50%" valign="top">
<b>1CatRT WeChat group 10</b><br>
<a href="docs/assets/wechat-group-qr-10-20261218.jpg"><img src="docs/assets/wechat-group-qr-10-20261218.jpg" alt="WeChat QR code for 1CatRT group 10" width="206"></a><br>
<sub>Scan before 25 December 2026</sub>
</td>
<td align="center" width="50%" valign="top">
<b>1CatAI Discord</b><br>
<a href="https://discord.gg/JXg75npf3e"><img src="docs/assets/discord-community-qr.jpg" alt="1CatAI Discord QR" width="304"></a><br>
<sub><a href="https://discord.gg/JXg75npf3e">Join Discord via the permanent invite</a></sub>
</td>
</tr>
</table>

## Architecture

**Rust chooses which requests to batch and which computations to reuse. CUDA handles GPU execution and communication.** The two layers share a C ABI. Deploy `onecat` and `lib1cat_sm70.so` from the same build.

### Two examples

**How does a four-GPU server free up memory?** Qwen4 splits matrix operations within a layer across four GPUs and combines results over NVLink. In the experiment below, the DFlash2 draft model only reads the most recent 2,048 tokens. A [ring buffer](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models/src/qwen4_moe/buffers.rs#L525-L550) reuses slots outside that window while the main model retains its long context.

In a [4 × 16 GB DFlash2 A/B test](https://github.com/1CatAI/1CatRT/pull/1900), draft KV memory fell from **1,156.6 to 96.9 MiB per GPU**. Usable KV capacity grew by **37.3%**, enough to hold two 512K contexts instead of one. The test used INT8 KV and compared builds with and without the ring buffer. The native MTP results below come from a separate test.

**How does a rack resume a long conversation?** Each node runs a group of layers across four GPUs and passes activations to the next node. The first pipeline stage sends cache allocation, prefix hit and eviction updates with its scheduling messages so that each stage can reuse its own state.

In a [16-GPU DeepSeek test](https://github.com/1CatAI/1CatRT/pull/1915), a paused session retained **148,720 of 148,743 tokens** after 84 intervening requests. Time to first token dropped from **19.24 seconds** on a cold read to **0.44 seconds** on resume. New documents and uncached suffixes still require prefill.

[![1CatRT architecture. Ten Rust crates connect through the C ABI to the native SM70 backend. Five stages trace a request from the gateway to a streamed response.](docs/assets/1catrt-architecture.en.png)](docs/assets/1catrt-architecture.en.png)

<details>
<summary>Expand the architecture notes and source links for Rust, the C ABI and CUDA</summary>

**Rust 2024 · 10 crates · 6 model families · native SM70 backend**

```text
Startup   onecat-cli → onecat-plan / onecat-weights → onecat-engine
Request   onecat-serve → onecat-engine ↔ onecat-kv
Forward   onecat-engine → onecat-models → onecat-ops
GPU call  onecat-ops → onecat-sys → C ABI → lib1cat_sm70.so
```

Startup prepares the execution plan and weights. The arrows show runtime data flow. The table groups the crates by responsibility.

| Role | Rust crate | Responsibility |
| --- | --- | --- |
| Gateway | [`onecat-serve`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-serve) | Parses OpenAI and Anthropic requests, applies templates and passes LoRA IDs and structured output constraints. |
| CLI | [`onecat-cli`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-cli) | Provides one command for diagnostics, memory planning, serving and benchmarking. |
| Scheduling | [`onecat-engine`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-engine) | Reserves KV headroom, chunks long prompts and coordinates continuous batching, sampling and multi-node execution. |
| Models | [`onecat-models`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models) | Implements model families through `ModelRunner`, sharing graph execution, MoE routing and speculative verification. |
| State | [`onecat-kv`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-kv) | Matches reusable KV blocks and hybrid state by prefix. Host RAM can serve as a second cache tier. |
| Multimodal | [`onecat-vision`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-vision) | Processes images, video frames and audio features. Produces visual embeddings and position IDs for supported models. |
| Planning | [`onecat-plan`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-plan) | Budgets weights, workspace, KV cache and concurrency for the model, device topology and available memory. |
| Weights | [`onecat-weights`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-weights) | Packs supported Safetensors and GGUF weights for a specific execution plan and reuses matching packs. |
| Operators | [`onecat-ops`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-ops) | Wraps GPU operations in typed tensor, device buffer and stream APIs so model code avoids raw pointers. |
| Bindings | [`onecat-sys`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-sys) | Centralizes native function declarations, struct layouts and ABI checks. |

**Shared model components** · `qwen4_moe`, `qwen35_dense`, `deepseek_v41`, `gemma4`, `llama_qwen` and `inkling2` reuse [common blocks](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models/src/blocks). Qwen4 combines GDN linear attention and QSA sparse attention. DeepSeek implements MLA and expert routing. The scheduler drives each family through `ModelRunner`.

**Rust and CUDA** · The crate dependency graph is acyclic. Only `onecat-ops` depends directly on `onecat-sys`. At startup the executable checks the library ABI version against the version expected by the [C headers](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/include/onecat/types.h#L15) and [Rust bindings](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-sys/src/ffi.rs#L8). A mismatch stops startup before weight loading.

| `csrc/sm70/` | Responsibility |
| --- | --- |
| [`kernels/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/kernels) | **SM70 kernels** · Matrix multiplication, attention, MoE, quantization and normalization, state space models, speculative decoding, vision and shared utilities. |
| [`comm/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/comm) | **Communication** · NVLink for local reductions and peer transfers, NCCL over InfiniBand for inter-node activations. |
| [`runtime/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/runtime) | **Runtime** · Device sessions, VRAM pools, pinned memory and CUDA Graph caches for repeat execution. |
| [`tests/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/tests) | **Validation** · Nine CTest targets covering ABI layout, communication, quantization, model kernels, vision and prefix numerics. |

SM70 kernels compile ahead of time. V100 handles low-precision weights with software decoding where needed. The [FP8 path](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-plan/src/backend.rs#L134-L142) uses emulation on Volta and does not require native FP8 Tensor Cores.

[Source snapshot 51488bc](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8) · 472 Rust files (263,433 lines) and 165 CUDA/C++ sources and headers (148,631 lines). Physical lines include tests, comments and blank lines.

</details>

### From request to response

1. **Parse** · The gateway applies the chat template, tokenizes the prompt and prepares any multimodal inputs, grammar constraints and adapter IDs.
2. **Schedule** · The scheduler matches the longest reusable prefix, allocates KV blocks and reserves headroom for active decoders. It splits long uncached inputs into chunks.
3. **Distribute** · The engine forms batches. A single node splits tensors across its GPUs. A rack passes microbatches through successive pipeline stages.
4. **Execute** · Rust wrappers call SM70 kernels through the C ABI. Matching shapes can replay CUDA Graphs to reduce CPU launch overhead.
5. **Verify and stream** · With speculative decoding enabled, the target model verifies draft tokens. The engine commits accepted tokens and updates the cache. The gateway streams the response.

**What happens when a long prompt arrives during generation?** The scheduler uses [phase budgets](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-engine/src/scheduler/policy.rs#L242-L269) to alternate between prefill and decode. A long document can progress in chunks while a coding assistant keeps generating. Monitor queue times and inter-token latency at `/v1/1cat/status` and `/metrics`.

## Qwen on four GPUs

**Qwen4-35B-A3B · NVFP4 · single-node tensor parallelism (TP4)**

### 4 × 32 GB · Code generation and concurrent requests

One stream generated code at **739 tok/s**. Eight simultaneous streams reached **1,869 tok/s** in total, or about **234 tok/s per stream** on average.

| Task | 1 stream | 4 streams total | 8 streams total |
| --- | ---: | ---: | ---: |
| Code generation | **739** | **1,426** | **1,869** |
| File rewrite | 882 | 1,694 | 2,300 |
| Prose | 378 | 908 | 1,318 |
| Long-input prose | 355 | 861 | 1,238 |

Rates are output tokens per second. The per-stream average divides aggregate throughput by concurrency. The [main-branch baseline in community PR #1911](https://github.com/1CatAI/1CatRT/pull/1911) used V2 2.3.0 (`9c1e46a`), V100-SXM2 GPUs, NVLink, DFlash2 and FP16 KV. These greedy decode measurements exclude queueing and prefill and cover only the period when all streams were generating.

### 4 × 16 GB · Long documents and concurrent chat

This configuration uses native MTP-4 and INT8 KV without a separate draft model.

| Workload | V2 client measurements |
| --- | --- |
| Short-context writing, 2,048 output tokens | **286–315 tok/s** |
| Two streams of 2,048 output tokens each, overlapping for 3.55 seconds | **About 280–300 tok/s per stream** |
| Cold 32K / 120K prompts | **2.2 / 8.4 seconds** to first token |

[Community issue #1903](https://github.com/1CatAI/1CatRT/issues/1903) and its [two-stream follow-up](https://github.com/1CatAI/1CatRT/issues/1903#issuecomment-7793519821) used four V100-SXM2 GPUs with full-mesh NVLink. The 16 GB and 32 GB configurations used different tasks and decoding methods, so their results are not directly comparable.

## DeepSeek rack

**DeepSeek-V4.1-Flash · 4 nodes · 16 × V100-SXM2 32 GB**

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U DeepSeek rack · Four Dell C4140 nodes and 16 V100 GPUs" width="720"></a><br>
  <sub><a href="https://www.bilibili.com/video/BV1btkrzWE1h/">▶ 18U DeepSeek rack · Four Dell C4140 nodes and 16 V100 GPUs · 1:02</a></sub>
</p>

The [18U reference rack](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133) connects four Dell PowerEdge C4140 servers over 56 Gb/s InfiniBand. Each server runs tensor parallelism across four GPUs. The four servers divide the model into pipeline stages (PP4 × TP4) and expose a single API.

| Scenario | Workload | V2 measurement |
| --- | --- | --- |
| Single stream | DSpark-5, default sampling | **83.4 tok/s** |
| Eight concurrent streams | DSpark-5, default sampling | **558.5 tok/s** total, 69.8 tok/s per stream on average |
| Document batch | 8 × 16K cold prompts | **12,919.8 input tok/s** |
| Resumed session | 148K context, 99.98% prefix hit | **0.569 seconds** to first token |

[Generation test #1921](https://github.com/1CatAI/1CatRT/pull/1921) used `temperature=1.0` and `top_p=1.0`. [Test #1918](https://github.com/1CatAI/1CatRT/pull/1918) measured cold prefill throughput and cached session latency separately. Reading an uncached document requires full prefill.

## GPU scaling

**Historical benchmark · 1Cat-vLLM v1.6.0**. This comparison used Qwen4-35B-A3B-NVFP4, MTP-4 and V100-SXM2 32 GB GPUs throughout.

| GPUs | Single-stream decode | 8K real-text prefill | Decode speedup |
| --- | ---: | ---: | ---: |
| 1 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

The [TP1 / TP2 / TP4 comparison](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230) used the legacy Python engine. These numbers only compare GPU counts within that version.

A separate [preliminary V2 test](https://github.com/1CatAI/1CatRT/issues/1879#issuecomment-7773593557) reported about **262 tok/s** after a short prompt with Qwen4-35B-A3B FP8 on two V100 PCIe 32 GB cards. It used a local communication change and did not test long contexts.

## Quick start

The Bash examples below start Qwen on one four-GPU host. For the DeepSeek rack, see the [multi-node guide](https://github.com/1CatAI/1CatRT/blob/main/docs/sm70_deployment_guide.md?plain=1#L109-L138) for Engram files, DSpark-5 weights and per-stage commands.

### 1. Install 1CatRT

1CatRT ships as a native Linux x86_64 binary (`onecat`) paired with ahead-of-time SM70 CUDA kernels (`lib1cat_sm70.so`). No Python, PyTorch, or CUDA Toolkit installation is required for the bundled release packages—only a CUDA 12–compatible NVIDIA driver.

**Prebuilt installer (recommended, Linux x86_64 + V100)**

```bash
# One-line install (portable bundle with CUDA 12 runtime; use `--user` for ~/.local or `--thin` for host CUDA):
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash
onecat doctor
```

**Ubuntu / Debian `.deb` package** (download from [GitHub Releases](https://github.com/1CatAI/1CatRT/releases)):

```bash
sudo apt install ./1catrt_2.0.0_amd64.deb
onecat doctor
```

**Docker (zero-Python runtime image)**

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.0.0 .
docker run --gpus all --ipc=host -p 18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.0.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4
```

<details>
<summary><strong>Build from source</strong> (CUDA Toolkit 12.8, CMake 3.20+, Ninja, GCC C++20, Rust 1.95.0)</summary>

Build `onecat` and `lib1cat_sm70.so` from the same source revision:

```bash
git clone --depth 1 https://github.com/1CatAI/1CatRT.git
cd 1CatRT

cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 8

export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
export PATH="$PWD/crates/target/release:$PATH"
onecat doctor
```

</details>

### 2. Start Qwen

`--model` expects a local checkpoint directory (Safetensors, GGUF, or pre-packed `.1cw`)—1CatRT does not auto-download Hugging Face repo IDs. Download the full [Qwen4-35B-A3B-NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) locally and adjust the paths below. The first run creates a `.1cw` cache in `~/.cache/1cat/packs`. Allow **the source weight size plus 2 GiB** of free space on that disk.

**4 × 16 GB · Use the model’s built-in MTP**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB · Use DFlash2** with the [draft checkpoint](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2). Choose one of the two launch configurations.

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### 3. Send a message

Open a second terminal on the same host. When the readiness endpoint returns `"ready": true`, send a request to the OpenAI-compatible endpoint.

```bash
curl -fsS http://127.0.0.1:18000/ready &&
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Explain tensor parallelism in one sentence."}],
    "max_tokens": 256
  }'
```

[Model validation](https://github.com/1CatAI/1CatRT/blob/main/RELEASE.md#verification-status-matrix) · [Architecture guide](https://github.com/1CatAI/1CatRT/blob/main/docs/design/v2-codebase-guide-and-roadmap.md) · [Changelog](https://github.com/1CatAI/1CatRT/blob/main/CHANGELOG.md) · [V1 archive](https://github.com/1CatAI/1CatRT/tree/release/v1.6)

## Community

For help sizing a four-GPU server or a DeepSeek rack, contact the community on WeChat at **`YM_isi`**. Include your target model, typical context length and expected concurrency.

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [Contributing](https://github.com/1CatAI/1CatRT/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/1CatAI/1CatRT/blob/main/LICENSE) · [Third-party notices](https://github.com/1CatAI/1CatRT/blob/main/NOTICE)
