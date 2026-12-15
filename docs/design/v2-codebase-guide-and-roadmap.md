# 1Cat-vLLM v2 代码库导航、算子与模型开发规范及演进规划

> **适用基线**：`1Cat-vLLM v2.3.0`（ABI `20301`，纯 Rust 2024 + SM70 CUDA C++20 零 PyTorch/零 Python 推理引擎）。
> **精简规则宪章（CI 强约束）**：[`docs/contributing/1cat-v2-architecture.md`](../contributing/1cat-v2-architecture.md)。
> **历史 V1 归档**：旧版 PyTorch/Python 实现只读保留于 `release/v1.6` 分支与 `v1.6.1` Tag，严禁向 V2 主干回流任何 `.py` / `libtorch` 依赖。

---

## 目录

1. [为什么定这套规范（防回退“屎山”红线）](#1-为什么定这套规范防回退屎山红线)
2. [整体分层架构与全仓库代码导航](#2-整体分层架构与全仓库代码导航)
3. [可复用资产目录（共享积木与 8 大算子族）](#3-可复用资产目录共享积木与-8-大算子族)
4. [算子开发规范（SM70 CUDA → C ABI → Rust Ops）](#4-算子开发规范sm70-cuda--c-abi--rust-ops)
5. [模型接入与量化扩展规范（Plan → Weights → Models → Serve）](#5-模型接入与量化扩展规范plan--weights--models--serve)
6. [20 道自动化防腐门禁与 L0–L5 验收标准](#6-20-道自动化防腐门禁与-l0l5-验收标准)
7. [工程演进规划（v2.3 → v2.4 → v3.0）](#7-工程演进规划v23--v24--v30)

---

## 1. 为什么定这套规范（防回退“屎山”红线）

V1 时期项目逐步演变为难以维护的“屎山”，根本原因只有五条：
1. **算子按模型/脚本散落**：到处是 `build.py`、私有 `.so`、复制粘贴的 kernel，改一处漏五处；
2. **环境变量动物园（Env-Var Zoo）**：热路径里随手 `getenv()`，启动行为不可复现、不同 shell 结果不同；
3. **巨石文件（Monolith）**：单文件数千行把权重解析、forward、投机解码、通信杂糅在一起；
4. **跳过抽象层写特判**：在调度器/服务层到处 `if model == "xxx"`，且模型直接耦合底层 CUDA 指针；
5. **只看接收率不看验证成本**：投机解码被高接受率掩盖了慢验证核，回归测试没有双轨隔离。

**V2 用“架构分层 + CI 机器强制执行（20/20 门禁）”彻底封死这五条退路**——凡是规范里能写成脚本检查的，全部已固化进 [`tools/v2/check_v2_hygiene.sh`](../../tools/v2/check_v2_hygiene.sh) 和 `onecat audit-ptx --strict`。

---

## 2. 整体分层架构与全仓库代码导航

```mermaid
flowchart TD
    L5["L5: onecat-cli / onecat-serve<br/>CLI · DP Router · OpenAI/Anthropic/Responses · Grammar · Parsers"]
    L4["L4: onecat-engine<br/>Pure-Phase Continuous Batching · Async Overlap · PP4xTP4 · AdaptiveSpec"]
    L3A["L3: onecat-models<br/>blocks/* 共享积木 + 6 大模型家族 (零 unsafe, <=800 LOC)"]
    L3B["L3: onecat-plan / onecat-weights / onecat-kv / onecat-vision<br/>SM70ExecutionPlan · 纯 Rust .1cw Packer · RadixCache · SM70 ViT"]
    L25["L2.5: onecat-ops -> onecat-sys<br/>类型安全包装器 -> 唯一 extern C FFI (294 符号, ABI 20301 布局校验)"]
    ABI["Pure C ABI: csrc/sm70/include/onecat/*.h (<=800 LOC, 零 CUDA/Torch 头文件)"]
    L2["L2: csrc/sm70/kernels/{common,gemm,attention,moe,norm_quant,ssm,spec_decode,vision}<br/>1,504 SM70 Kernel, max_lmem == 0B, <=1500 LOC"]
    L1["L1: csrc/sm70/comm/{nvlink_*, nccl_comm}<br/>1-RTT LL AllReduce · DirectPush · P2P-LL Top1x · IB NCCL"]
    L0["L0: csrc/sm70/runtime/*<br/>DeviceSession · VramPool · PinnedRing · GraphCache · Abort · Trace"]

    L5 --> L4
    L4 --> L3A
    L4 --> L3B
    L3A --> L3B
    L3A --> L25
    L3B --> L25
    L25 --> ABI
    ABI --> L2
    ABI --> L1
    ABI --> L0
    L2 --> L0
    L1 --> L0
```

> **依赖方向铁律**：严格单向无环（`L5 → L4 → L3 → L2.5 → C ABI → L2/L1/L0`）。严禁反向依赖或跨层跳过 `onecat-ops` 直接调用 `onecat-sys`。

### 2.1 C++/CUDA 层导航（`csrc/sm70/`）

| 目录 | 层级 | 职责 | 文件组织规则 |
|---|---|---|---|
| `csrc/sm70/include/onecat/` | **C ABI** | 唯一对外纯 C 契约：`types.h`, `runtime.h`, `comm.h`, `trace.h`, `ops.h` 及按能力拆分的 `ops_{gemm,attention,moe,norm_quant,ssm,spec_decode,vision}.h` | 100% 纯 C99（零 CUDA/C++/STL/Torch 头文件）；每文件 `<= 800 LOC`；**禁止模型名/形状前缀** |
| `csrc/sm70/runtime/` | **L0** | `device_session.cpp`, `vram_pool.cpp`, `pinned_ring.cpp`, `graph_cache.cpp`, `abort_coordinator.cpp`, `cuda_trace.cpp`, `error.cpp`, `abi_layout.cpp` | 管理 CUDA 上下文、显存池、Pinned Ring、CUDA Graph 缓存与 119 个 ABI struct 布局表 |
| `csrc/sm70/comm/` | **L1** | `nvlink_allreduce.cu`, `nvlink_direct_push.cu`, `nvlink_fused_norm.cu`, `nvlink_p2p_ll.cu`, `nvlink_comm_init.cu`, `nccl_comm.cpp` | 节点内 4×V100 NVLink 1-RTT LL 通信、DirectPush 融合 AllReduce+RMSNorm、跨节点 IB NCCL |
| `csrc/sm70/kernels/<family>/` | **L2** | 严格限定 **8 个能力族目录**：`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision` | 每文件 `<= 1,500 LOC`；零 `getenv()`；全 `sm_70` AOT 编译；`max_lmem == 0B` |
| `csrc/sm70/tests/` | **L0 CI** | 8 套独立 SM70 CTest：`test_abi_layout`, `test_runtime_comm`, `test_gemm_moe_norm`, `test_attn_ssm_spec`, `test_qwen4_v41_inkling`, `test_vision`, `test_wna16`, `test_gguf` | 新增算子必须进入对应能力族 CTest，并在 `test_abi_layout.cu` 注册新描述符 |

### 2.2 Rust 2024 工作空间导航（`crates/`，共 10 个 Crate）

| Crate | 层级 | 核心职责与关键模块 | 修改边界（什么该放这里 / 什么不该） |
|---|---|---|---|
| `onecat-sys` | **L2.5** | 唯一允许 `extern "C"` 的 crate：`ffi.rs`（294 符号，ABI `20301`）、`lib.rs`（C struct 定义）、`abi_layout_tests.rs`（结构体布局校验） | 只做 1:1 原始绑定，不写业务逻辑 |
| `onecat-ops` | **L2.5** | 将 `onecat-sys` 封装为类型安全 Rust API：`runtime.rs`（含 `query_backend_info`）、`linear.rs`（含 LoRA BGMV）、`attention.rs`, `moe.rs`, `norm_hc.rs`, `ssm.rs`, `spec.rs`, `vision.rs`, `comm.rs`, `mem.rs` | 吸收全部 `unsafe`；所有调用必须传 descriptor struct（禁止 `clippy::too_many_arguments` 例外） |
| `onecat-plan` | **L3** | `EngineConfig`（硬上限 `<= 25` 字段）、`ModelConfig` / `ModelFamily` 解析、`SM70ExecutionPlan` 显存/并发/分桶确定性规划、`backend.rs`（`ArchBackend` / `BackendCapabilities` / `resolve_backend_library` 多架构插件边界） | 唯一配置与策略事实来源；禁止在模型/引擎里私自读环境变量 |
| `onecat-kv` | **L3** | `PagedKvAllocator`、SGLang 风格 `RadixCache`（LPM 最长前缀匹配 + LoRA 多租户隔离 + LRU 驱逐）、`HybridPrefixCache`（Qwen4 QSA+PLE / Inkling-2 SConv 全量递归 L2 CPU HiCache） | 与具体模型解耦，只通过 block id 与 state slot id 交互 |
| `onecat-weights` | **L3** | `.1cw` 二进制格式、`auto_pack/{detect,mod,pack}.rs`、按家族/格式拆分的纯 Rust 流式打包器（`pack_{qwen4,dsv41,gemma4,inkling2,wna16,dflash2,dmtp,vision}*` + `gguf_pack/*`）、`PreadPool` 多线程并行加载 + 透明磁盘缓存（`cache.rs`） | 所有 Safetensors/GGUF 读取、反量化/重排、TP/PP 切分与权重去重（`--dedup-replicated`）都在这里完成，**模型运行时不直接读 HF 文件** |
| `onecat-vision` | **L3** | 纯 Rust 图像/音频解码预处理（含 WAV + Log-Mel 频谱 `audio*.rs`）+ SM70 ViT 编码器（支持 Qwen-VL / Gemma4-ViT 无限图批处理） | 零 `unsafe`；不绑定具体 HTTP 协议 |
| `onecat-models` | **L3** | `blocks/*`（共享模型积木）+ 6 个模型家族目录（`llama_qwen`, `qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `inkling2`） | **零 `unsafe`**；单文件 `<= 800 LOC`；只实现 `ModelRunner` trait，不写 HTTP 或请求队列 |
| `onecat-engine` | **L4** | `scheduler/*`（纯阶段 Continuous Batching、紧 KV 抢占防活锁、AdaptiveSpec 动态投机）、`engine/*`（单机 TP 异步重叠、动态多租户 LoRA、每序列独立 `seeds` 与 `top_k > 64` GPU 采样、Sleep/Wake）、`pp_worker/*`（多机 `PP4×TP4` 含 `token_mask`/`logit_bias`/`logprobs` 全功能对齐） | **零 `unsafe`**；**严禁出现 `if model == ...` 模型名硬编码**，仅通过 `ModelRunner` 能力方法交互 |
| `onecat-serve` | **L5** | HTTP/SSE 服务：`openai.rs`, `anthropic.rs`, `responses.rs`, `embeddings.rs`, `lora_api.rs`（`/v1/{load,unload}_lora_adapter`）, `audio_input.rs`；`parsers/*`；`grammar/*`；`router*.rs`（KV 压力感知路由 + 热扩缩容管理 API）；`ops_middleware.rs`, `metrics.rs`, `otel.rs` | **零 `unsafe`**；统一协议、模板、思考标签与工具解析 |
| `onecat-cli` | **L5** | 单一可执行文件 `onecat`：`doctor`（含 `ArchBackend` 插件与能力诊断）, `plan`, `pack`, `cache`, `bench`, `serve`（含 `--lora name=path`）, `router`, `rebalance-pp`, `audit-ptx`, `verify` | 所有商业默认参数（Vision ON / Tools ON / PrefixCache ON / AdaptiveSpec ON）在此声明并有单测锁定 |

### 2.3 工具链目录（`tools/v2/`）
- [`tools/v2/check_v2_hygiene.sh`](../../tools/v2/check_v2_hygiene.sh)：全自动源码（18 项，含内网/NAS 路径泄漏门禁）+ 格式 + Clippy + 符号对齐 + ELF 检查门禁。
- [`tools/v2/package_release.sh`](../../tools/v2/package_release.sh)：打包零 `LD_LIBRARY_PATH` 的 Linux SM70 发行包（支持 `--thin` 纯 Apache-2.0 包与 `--bundle-cuda` 便携包）。
- [`tools/v2/remote_build_sm70.sh`](../../tools/v2/remote_build_sm70.sh)：可选的远程 SSH V100 节点同步与增量编译脚本（路径全部支持 `ONECAT_REMOTE_*` 环境变量配置）。

---

## 3. 可复用资产目录（共享积木与 8 大算子族）

**新增任何模型或特性前，必须先查此表——能复用的一律复用，严禁重复造轮子！**

### 3.1 `crates/onecat-models/src/blocks/` 共享模型积木

| 模块 | 能力说明 | 适用模型 |
|---|---|---|
| `kv_arena.rs` | 统一 FP16 / FP8 / INT8 Paged KV Arena 分配与按层切片（含主/草稿共享显存预算） | 全部模型 |
| `step_io.rs`, `step_io_ring.rs` | Double-buffered Pinned H2D 元数据暂存与异步 CPU-GPU 重叠槽位 | 全部模型 |
| `lm_head.rs`, `lm_head_fast.rs`, `lm_head_quant.rs` | 统一 TP-sharded / Replicated LM Head（FP16 HMMA / FP8 / Bounded / Top1x P2P-LL Argmax） | 全部模型 |
| `dense_ops.rs` | 通用多态线性层分发（FP16 / BF16 / FP8 / NVFP4 / WNA16 AWQ·GPTQ / GGUF IQ·Q） | 全部 Dense / Linear 层 |
| `moe_dispatch.rs` | 通用多态 MoE 路由与专家执行封装 | 全部 MoE 模型 |
| `gdn_pool.rs` | 混合架构线性注意力 / 卷积状态池（含 Prefix Cache 状态快照槽 + Verify 回滚提交） | Qwen3.5 / Qwen4 / 混合 SSM |
| `dflash2/*` | 共享 DFlash2-7 块级并行草稿模型（权重加载、Context KV 同步、CUDA Graph 捕获与 Verify 轮次） | Qwen4 / Qwen3.8-27B / 未来 DFlash2 模型 |
| `spec_driver.rs` | 通用原生 MTP / Draft 驱动与验证状态机 | Qwen3.5 / Gemma4 / 通用 MTP |
| `graph_runner.rs` | 分桶 CUDA Graph 捕获、重放与验证形状管理 | 全部支持 Graph 模型 |
| `vision_bridge.rs` | 图像嵌入注入与 MRoPE 位置偏移桥接 | 全部多模态 VLM |
| `embed_pool.rs` | `/v1/embeddings` 隐藏态池化与 L2 归一化 | 全部模型 |

### 3.2 `csrc/sm70/kernels/` 8 大能力族矩阵

| 算子族 | 已有核心实现（可直接复用） |
|---|---|
| `gemm/` | `fp16_cublas`（含 cuBLASLt + 12.0 回退）、`fp16_hmma_decode`、`fp16_m8_packed`、`fp16_bounded_lm_head`、`bf16_linear`、`fp8_gemm_{decode,prefill}`、`fp8_qpn8_{gemm,splitk}`、`fp8_lm_head`、`nvfp4_{qpn2_sota,direct_push,repack_dequant}`、`wna16_{marlin_gemm,qpn_decode}`、`gguf_dp4a_decode`（含 `IQ1/IQ2/IQ3_S/Q4_K/Q8_0`）、`lora_bgmv`（动态多租户 FP16 BGMV LoRA） |
| `attention/` | `paged_attention`（FP16/FP8/INT8 KV）、`paged_attn_decode_{gqa,2cta}`、`paged_attn_prefill{,_d256}`、`rope_kv`（含 MRoPE/Partial RoPE）、`qsa_*`（Qwen4 稀疏注意力）、`mla_*`（DeepSeek-V4.1 MLA + Indexer + Engram）、`dflash2_ctx_attn`、`rel_paged_attention`（相对位置偏置 + L2-Clip + Gate·Sink + Volta HMMA884 TensorCore Prefill） |
| `moe/` | `moe_router`、`moe_fused_dispatch`、`skinny_moe_{fp8,qpn8,nvfp4,dispatch}`（含 DirectHcxPush 1-Hop 与 Gemma4 原生 GeGLU）、`moe_mxfp4_{decode,mid_prefill}`、`moe_wna16`（含原生 GeGLU）、`moe_gguf_dp4a`、`moe_softcap_swiglu`（grouped cuBLAS + HMMA884 Prefill） |
| `norm_quant/` | `rmsnorm`（标准 / Gemma `1+w` / 零参数 V-Norm）、`hc_{1hop_tp4,1hop_tp4_batch,dflash2,dflash2_fused,mix,pack,prefill_peer,dispatch}`（4-Stream mHC） |
| `ssm/` | `gdn_{decode,verify,chunk_prefill}`（Gated DeltaNet）、`inkling2_ops` + `sconv_attn_res`（静态/动态 Short-Conv、Block AttnRes、Loop Controller） |
| `spec_decode/` | `sampler`（GPU 每序列独立 `seeds`、`top_k > 64`、Top-P/Min-P/RepetitionPenalty/Logprobs/Grammar Bitmask）、`rejection_sampler`、`v41_markov_5step`、`markov_rnn_logit`（Markov RNN + Softcap/Tail Mask） |
| `vision/` | `vit_ops`（Patch 归一化、2D RoPE、Merger、ViT Attention/MLP） |
| `common/` | `sm70_common.cuh`（统一 warp/block reduce、FP8/E2M1/BF16 转换、WMMA 辅助原语） |

---

## 4. 算子开发规范（SM70 CUDA → C ABI → Rust Ops）

### 4.1 准入决策：什么时候才允许写新 Kernel？
只有在以下至少一条成立时才新增算子，否则必须复用/扩展现有算子：
1. **数学语义不同**（如相对位置偏置注意力、软上限 SwiGLU、新量化格式解码）；
2. **明确瓶颈证明**：有 `nsys`/微基准数据证明现有组合存在显著 DRAM 往返或 launch 开销，且新融合 Kernel 能带来可量化收益（如 `ms/round` 降低 `>= 3%`）。

### 4.2 标准 6 步开发流程（按顺序执行，一步不落）
1. **归类选址**：放入 `csrc/sm70/kernels/<family>/<capability>.cu`（`CMakeLists.txt` 通过 `GLOB_RECURSE CONFIGURE_DEPENDS` 自动发现，**严禁建新目录**，单文件硬上限 `<= 1,500 LOC`，共享 device helper 拆到同目录 `*_common.cuh`）。
2. **设计纯 C 描述符 ABI**：在对应 `csrc/sm70/include/onecat/ops_<family>.h` 添加：
   - 命名规范：`Onecat<Capability>Desc` + `OnecatStatus onecat_<capability>_<action>(...)`；**严禁出现模型名或硬编码维度前缀**（如 `qwen4_`、`dsv41_`、`inkling2_`、`k2048_` 等均会被 CI 门禁直接拒收）。
   - 头文件禁止 `#include <cuda_runtime.h>` / `<cuda_fp16.h>` / C++ 类型，设备指针统一 `const void*` / `void*` 或基本 C99 标量指针。
3. **三处同步 ABI 布局校验**（防止 Rust ↔ C 结构体对齐静默错位）：
   - `csrc/sm70/runtime/abi_layout.cpp`
   - `csrc/sm70/tests/test_abi_layout.cu`
   - `crates/onecat-sys/src/abi_layout_tests.rs`
4. **编写 SM70 硬件安全 Kernel**：
   - **多卡安全（铁律）**：每一个仅收 `OnecatStream` 的 C ABI 入口，必须在 launch 前加 `onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));`，否则 TP2/TP4 多线程会在错误 GPU 上发射核函数！
   - **零 Spill 铁律**：显式写 `__launch_bounds__(THREADS, MIN_BLOCKS)`，确保 `onecat audit-ptx --strict` 报告 **`lmem == 0B`**、`regs <= 128`（严禁未经评审新增 allowlist）。
   - **CUDA Graph 安全**：图捕获路径禁止 `cudaMalloc`、`cudaDeviceSynchronize`、首次懒加载未预热的 P2P 模板（所有 DirectPush 模板必须在 init 时显式 preload）；所有 `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT_TENSOR_OP)` 必须带 `CUBLAS_STATUS_NOT_SUPPORTED → CUBLAS_GEMM_DEFAULT` 回退（兼容 CUDA 12.0–12.8，`[BUG-HW-20]` 教训）。
   - **P2P 环形缓冲区偏移校验**：凡涉及 `bufs.ar` 的 `M<=8` 与 `M64` 区域，必须严格复用公共常量 `kArM8TotalU4` 与 `(rank * 64 + tile) * 256 + tok * 4 + lane` 布局（`[BUG-HW-21]` 教训）。
   - **边界与空输入安全**：`num_tokens == 0` 直接返回 `ONECAT_OK`；空指针检查返回 `ONECAT_ERR_INVALID_ARG`；严禁热路径 `getenv()`。
5. **1:1 Rust FFI 与安全封装**：
   - 在 `crates/onecat-sys/src/{ffi.rs,lib.rs}` 声明 1:1 C 符号与 `#[repr(C)]` 结构体；
   - 在 `crates/onecat-ops/src/<family>.rs` 暴露接受 `&Onecat*Desc` 的安全函数（禁止超长参数列表和 `#[allow(clippy::too_many_arguments)]`）。
6. **单测 + 硅片审计闭环**：在 `csrc/sm70/tests/` 补齐单元与数值精度测试（覆盖边界/尾块/TP 分片），通过 `ctest` + `onecat audit-ptx --strict` + `check_v2_hygiene.sh --all --strict-fmt`。

---

## 5. 模型接入与量化扩展规范（Plan → Weights → Models → Serve）

### 5.1 扩展决策树：复用现有家族 vs 新建模型家族

```text
新模型到来
  ├── 仅新增量化格式 (AWQ/GPTQ/FP8/NVFP4/GGUF)？
  │     └── 复用现有 ModelRunner！只扩展 onecat-weights 打包器 + LinearWeight/MoeExpertFormat 分发
  ├── 架构是现有家族的变体 (如 Qwen3.5/3.6/3.8/4, Llama/Qwen2.5, Gemma4 E2B/E4B/26B)？
  │     └── 扩展对应 ModelFamily 的 Config/Packer，复用 95%+ 代码（严禁复制整套 Runner！）
  └── 全新前向拓扑 (如 Looped Transformer / MLA / 新型状态空间)？
        └── 新建 crates/onecat-models/src/<family>/，但必须复用 blocks/* 全部共享积木
```

### 5.2 标准 6 阶段接入清单（含真机避坑检查项）

#### 阶段 1：原始权重与配置全景审计（写代码前必做！）
拿到真实模型目录后，必须先完整检查 `config.json`、`hf_quant_config.json`、`model.safetensors.index.json`、`chat_template.jinja`，逐项确认以下 **10 个高危隐蔽坑**（全部来自 `[BUG-HW-1..21]` 真实血泪经验）：
- [ ] 是否存在 `loop_config`（循环层、多 pass KV 层数与状态槽倍率、cross-pass controllers）？
- [ ] 是否存在 `local_layer_ids` / 混合 SWA 窗口（不能默认全 `FullAttention`）？
- [ ] 是否存在**混合逐层量化**（如 Inkling-2 前 20 层 NVFP4 + 后 4 层 MXFP8，且带 `outer_scale_denominator`）？
- [ ] 是否存在 `unpadded_vocab_size < vocab_size` 或 `final_logit_softcapping`？
- [ ] 是否存在 `mlp_gate_softcap` / `mlp_up_softcap`、QK/Rel L2-clip、无 gamma V-Norm、动态卷积？
- [ ] 权重尺度与布局：1D/2D `q_scale`、`r_scale`、`k_sconv` 在 TP2/TP4 下是否需要按 dim 0 / dim 1 切分？
- [ ] 是否有外置草稿模型（`--dflash2-dir` / `dspark` / `dmtp`）？若有外置 `--dflash2-dir`，必须自动跳过未使用的内嵌 `mtp` 权重以省显存（`[BUG-HW-15]`）。
- [ ] 视觉塔是否随模型附带？多图输入是否默认无上限？
- [ ] 思考/工具调用标签是什么（`<think>`, `<|channel>thought`, `<|content_thinking|>`, Hermes / DSML）？在 `enable_thinking=false` 时是否仍可能输出空标签需剥离（`[BUG-HW-8b]`）？
- [ ] 在 16GB V100（如 `Dev-4x16`）紧显存下，单卡权重 + GDN/状态槽 + 主/草稿双 KV Arena 是否能共享同一显存预算并自动降档 `mtp_max_batch`（`[BUG-HW-14a]`, `[BUG-HW-17]`）？

#### 阶段 2：`crates/onecat-plan`（配置与执行计划）
- 在 `model_config.rs` 注册 `ModelFamily` 解析与确定性字段；
- 若需新运行策略，优先复用 `EngineConfig` 现有字段（严守 `<= 25` 字段硬上限）。

#### 阶段 3：`crates/onecat-weights`（纯 Rust 流式 `.1cw` 打包器）
- 在 `auto_pack/detect.rs` 接入自动识别，保证用户可直接 `onecat serve --model <hf_or_gguf>` 零预处理启动；
- 按 `<family>.rs` + `<family>_layers.rs` + `<family>_tests.rs` 模块化拆分（每文件 `<= 800 LOC`）；
- 默认支持 `--dedup-replicated`（多卡共享 replicated 权重减少磁盘/IO）；
- 编写合成 Safetensors/GGUF 单元测试，覆盖 TP1/TP2/TP4 形状、dtype 与元数据断言。

#### 阶段 4：`crates/onecat-models`（零 `unsafe` 模块化 Runner）
- 目录内按职责拆分为清晰小文件（如 `mod.rs`, `types.rs`, `weights.rs`, `forward.rs`, `moe.rs`, `mtp_round.rs`, `runner.rs`，全部 `<= 800 LOC`）；
- 强制遵守 5 条运行时防呆规范：
  1. **严格响应 `--mtp-steps 0`**：为 0 时禁止加载草稿模型权重/KV（`[BUG-HW-18]` 教训）；
  2. **共享 KV 显存预算**：主模型与草稿模型的 KV Arena 统一从 `plan.vram.kv_cache_bytes` 扣减，禁止各自按全量 `num_kv_blocks` 重复分配（`[BUG-HW-17]`）；
  3. **负槽位防御**：`MtpSync` / Verify Commit 遇到 `mtp_seq_slots[b] < 0`（已结束序列）必须直接 `continue`（`[BUG-HW-19]`）；
  4. **Verify 状态生命周期成对调用**：每轮验证前调用 `begin_verify_round(k1)`，提交后清理跟踪缓冲（`[BUG-HW-16]`）；
  5. **支持 Prefix Cache 状态快照**：任何带 recurrent/conv 状态的模型均需实现 `ModelRunner` 的 prefix slot 读写钩子，严禁在 `onecat-engine` 中硬编码禁用某模型的前缀缓存。

#### 阶段 5：`crates/onecat-serve`（协议与解析对齐）
- 在 `parsers/` 补齐推理标签（`ReasoningStyle`）与工具调用解析，并补充流式跨 chunk 切分单测（`stream_regression_tests.rs`）；
- 保证 `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/embeddings` 与 `json_schema` 严格结构化输出全部可用。

#### 阶段 6：L0–L5 真机验收（缺一不可）
- **L0**：20/20 Hygiene + `audit-ptx --strict` + 8/8 CTest + `cargo test --workspace`；
- **L1（确定性）**：`MTP=0 == MTP_K` 逐字符一致、`TP=1 == TP=2 == TP=4` 一致、冷启动 vs Prefix Cache 命中一致；
- **L2（双轨性能）**：Track A（`--no-spec-dynamic`）`C=1/2/4/8/16` 原始 `ms/round` + `8K` Prefill + `256K` INT8 KV 零 OOM；Track B（默认动态投机）真实代码并发 `C=1/4/8/16`；
- **L3/L4（商用质量）**：GSM8K / MATH / HumanEval / C-Eval、`T=0.7` 零明显掉速、4K+ Prefix Cache 加速比、BFCL Tool、Strict JSON、Embeddings 余弦区分度、多图 Vision（VLM）；
- **L5（混沌韧性，大改动时跑）**：DP Router `kill -9` 故障转移、紧 KV 抢占防活锁、客户端断流取消。

---

## 6. 20 道自动化防腐门禁与日常命令

[`tools/v2/check_v2_hygiene.sh`](../../tools/v2/check_v2_hygiene.sh) 与 `onecat audit-ptx --strict` 共同守卫以下 20 道机器门禁：

| # | 门禁类别 | 检查内容 |
|---|---|---|
| 1–2 | 纯 C / 零 Torch | `include/onecat/*.h` 100% 纯 C；`csrc/sm70/` 零 Torch/ATen/c10/Python 头文件 |
| 3–5 | 零 Env / 分类学 / 精简配置 | `kernels/` 零 `getenv()`；仅允许 8 大能力族目录；`EngineConfig <= 25` 字段 |
| 6–8 | 单一 FFI / 零 `unsafe` | 零旧 `build.py`；`extern "C"` 仅限 `onecat-sys`；`models/engine/serve/vision` 零 `unsafe` |
| 9–11 | 反巨石文件上限 | 非 sys `.rs <= 800 LOC`；CUDA `.cu/.cuh <= 1,500 LOC`；C ABI `.h <= 800 LOC` |
| 12–15 | 零 Python / Rust 洁癖 | `csrc/crates/tools/v2/docker/.github` 零 `.py`；`onecat-ops` 零 `too_many_arguments` 例外；`cargo fmt --check`；`cargo clippy --all-targets -- -D warnings` |
| 16–18 | ABI 洁癖 / 零 Panic | C ABI 零模型名/形状前缀；C ABI ↔ Rust FFI 1:1 符号对齐（当前 294/294）；非测试生产代码零 `.unwrap()/.expect()` |
| 19–21 | 零历史垃圾 / 零内网泄漏 / ELF 纯净 | 零 V1 大 PNG 与僵尸 GitHub 配置；公开源码/脚本/文档零内网主机/NAS 路径泄漏（Gate 18）；`lib1cat_sm70.so` 与 `onecat` `DT_NEEDED` 零 `libtorch`/`libpython` |
| +PTX | SM70 硅片审计 | `onecat audit-ptx --strict`：`sms=['70']`、`max_lmem == 0B`、`fails == 0` |

**任何 PR 合并前必须在 V100 主机执行**：
```bash
cmake --build build/cpp -j"$(nproc)"
ctest --test-dir build/cpp --output-on-failure
(cd crates && cargo fmt --all -- --check && cargo clippy --workspace --locked --all-targets -- -D warnings && cargo test --workspace --locked)
(cd crates && cargo build --release --locked --bin onecat)
LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}" crates/target/release/onecat audit-ptx --strict build/cpp/lib1cat_sm70.so
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
```

---

## 7. 工程演进规划（`v2.3` → `v2.4` → `v3.0`）

| 阶段 | 核心目标 | 关键工程交付物 | 架构红线 |
|---|---|---|---|
| **`v2.3` 开发版（ABI 20301）** | 单独验证算子、模型和部署 | 新增 GeGLU 量化路径、Inkling-2 TensorCore prefill、QSA/PLE 与 SConv 的 L2 状态、按请求采样和 LoRA 缓存隔离。PP 已传递掩码、偏置和 logprobs，掩码或 logprobs 走普通解码。DP 路由支持 KV 压力和热增删。音频已接入 WAV/Log-Mel 前端，尚缺模型编码器。后端查询目前仅有 SM70 实现。 | 使用 `tools/v2/nightly_v100.sh` 区分固定步长基准和在线四题验证。多机 PP、新模型全量质量矩阵与 Docker 产物需分别验收。 |
| **`v2.4`（中期：多机 EP 与量化注册表）** | 面向大集群高吞吐部署与统一量化自校准 | 1. **跨节点 Expert Parallelism**：在 `onecat-engine/pp_worker` 补齐跨机 All-to-All EP 通信与大 MoE 路由均衡。<br/>2. **统一量化 GEMM 分发注册表**：在 `onecat-models/blocks/dense_ops.rs` 内统一管理 FP16/BF16/FP8/NVFP4/WNA16/GGUF 的 shape 选核表与离线自校准。<br/>3. **完整视频帧与实时音频流式多模态**：在 `onecat-vision` 零 `unsafe` 基础上扩展视频帧抽样与流式音频编码。 | 不做混批破坏吞吐下限；所有新策略统一进入 `SM70ExecutionPlan` |
| **`v3.0`（长期：多 GPU 架构平台化）** | 复用 100% Rust 引擎层扩展至 SM80/SM89/SM90 | 基于已落地的 `ArchBackend` / `BackendCapabilities` 插件契约与纯 C ABI，按需挂载 `lib1cat_sm70.so`、`lib1cat_sm80.so`、`lib1cat_sm89.so`、`lib1cat_sm90.so`（FP8 TensorCore / TMA / WGMMA），保持 10 个 Rust crate 100% 复用。 | C ABI 保持向后兼容与能力族命名；各架构后端互不污染 |
