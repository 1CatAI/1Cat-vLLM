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

[English](README.md) · **简体中文**

<p align="center"><strong>Make Volta Fast Again.</strong></p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/version-v2.0.0-2ea44f?style=flat-square" alt="1CatRT · v2.0.0"></a>
  <a href="https://1catai.com/results/2.0.0/"><img src="https://img.shields.io/badge/benchmarks-V100-ff8c00?style=flat-square" alt="V100 性能实测"></a>
  <img src="https://img.shields.io/badge/GPU-Tesla%20V100%20%7C%20SM70-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Tesla V100 / SM70">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square" alt="CUDA 12.8">
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/1CatAI/1CatRT/stargazers"><img src="https://img.shields.io/github/stars/1CatAI/1CatRT?style=flat-square&logo=github" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/Release-GitHub-24292f?style=flat-square&logo=github&logoColor=white" alt="发布版本"></a>
  <a href="#加入社区"><img src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1%E7%BE%A4-YM__isi-07C160?style=flat-square&logo=wechat&logoColor=white" alt="微信交流群"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-%E5%AE%98%E6%96%B9%E7%A4%BE%E5%8C%BA-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord 官方社区"></a>
</p>

**四卡跑千问，整柜部署 DeepSeek。**

1CatRT 2.0.0（原 1Cat-vLLM）是面向 NVIDIA Tesla V100（SM70）的开源推理引擎。Rust 2024 负责调度和缓存，GPU 计算由 **2,127 个为 Volta 预编译的 CUDA 内核**完成。推理无需 Python、PyTorch、vLLM 或 Triton JIT。

**[下载 v2.0.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0)** · **[性能白皮书](https://1catai.com/results/2.0.0/)** · **[按模型、显存和卡数生成启动命令](https://1catai.com/results/2.0.0/#sec-start)** · [离线报告](https://github.com/1CatAI/1CatRT/releases/download/v2.0.0/report-2.0.0.html)

| 部署方案 | V100 配置 | 实测表现 |
| --- | --- | --- |
| [千问四卡机](#千问四卡机) | 4 × 32 GB | Qwen4-35B-A3B NVFP4 搭配 DFlash2，上下文从 8K 增至 512K，解码从 **6.40 增至 7.06 毫秒/轮** |
| [千问四卡机](#千问四卡机) | 4 × 16 GB | Qwen4 环形缓存让每卡草稿 KV 占用减少 **91.6%**，总 KV 容量增加 **37.3%** |
| [18U DeepSeek 柜机](#deepseek-柜机) | 4 节点，16 × 32 GB | DeepSeek-V4.1-Flash 配置 512K 窗口，32 路并发合计输出 **1,347.9 tok/s** |

[快速开始](#快速开始) · [实机演示](#实机演示) · [引擎架构](#引擎架构) · [单卡与双卡](#单卡与双卡对照) · [质量验收](#质量验收) · [加入社区](#加入社区)

## 快速开始

**Ubuntu 22.04 / 24.04（x86_64）** 需要兼容 CUDA 12 的 NVIDIA 驱动。默认包自带 CUDA 运行库，安装脚本会校验压缩包的 SHA-256。

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.0.0
onecat --version
onecat doctor
```

**权重已缓存时的冷启动** · 单卡 Qwen2.5-7B 需 **4.4–4.6 秒**，四卡 Qwen3.8-27B 需 **7.0 秒**，四卡 Qwen4-35B 需 **9.3 秒**。首次使用请先下载权重，并为引擎首次打包预留时间。

[Ubuntu 安装包 .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.0.0/1catrt_2.0.0_amd64.deb) · [便携包 .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.0.0/1catrt-2.0.0-linux-x86_64-sm70.tar.gz) · [校验值](https://github.com/1CatAI/1CatRT/releases/download/v2.0.0/SHA256SUMS) · [柜机多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md?plain=1#L109-L138)

<details>
<summary><strong>在四张 V100 上启动千问 4，发送第一条消息</strong></summary>

### 启动千问

`--model` 需传入**本地权重路径**（Hugging Face Safetensors 目录、GGUF 文件或已打包 `.1cw` 目录），引擎不会自动从线上拉取仓库名。先下载 [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 完整权重，再修改下方路径。首次打包会在 `~/.cache/1cat/packs` 生成 `.1cw` 缓存，请预留 **源权重大小 + 2 GiB** 的磁盘空间。

**4 × 16 GB · 使用模型自带的 MTP，无需额外的草稿权重**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB 或 4 × 16 GB · 使用 DFlash2**，另行准备 [DFlash2 草稿权重](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)。两种启动方式任选其一。

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --kv-codec int8 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### 发送第一条消息

在同一台机器上打开另一个终端。就绪接口返回 `"ready": true` 后，即可通过 OpenAI 兼容接口对话。

```bash
curl -fsS http://127.0.0.1:18000/ready &&
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "用一句话解释张量并行。"}],
    "max_tokens": 256
  }'
```

</details>

<details>
<summary>免 root 安装、精简包、Docker 与源码构建</summary>

安装到用户目录时，将上面的 `sudo bash -s -- --version 2.0.0` 换成 `bash -s -- --version 2.0.0 --user`，并将 `~/.local/bin` 加入 `PATH`。已安装 CUDA 12 运行库的主机可追加 `--thin` 使用精简包。下载 Ubuntu 安装包后可执行 `sudo apt install ./1catrt_2.0.0_amd64.deb`。

**Docker** · 在 v2.0.0 源码根目录执行。

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.0.0 .
docker run --gpus all --ipc=host -p 127.0.0.1:18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.0.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4 --kv-codec int8
```

**源码构建** · 需要 CUDA Toolkit 12.8、CMake 3.20+、Ninja、GCC C++20 和 Rust 1.95.0。

```bash
git clone --depth 1 --branch v2.0.0 https://github.com/1CatAI/1CatRT.git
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

网关支持 OpenAI Chat Completions / Responses 和 Anthropic Messages，内置工具调用、MCP、动态 LoRA 与 Prometheus 监控（`/metrics`）。可接入 Claude Code、Cursor 和 Open WebUI。按上例启动后，OpenAI 兼容客户端的 API 地址为 `http://127.0.0.1:18000/v1`。

## 实机演示

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1J4khz5EQd/"><img src="docs/assets/demo/bilibili-BV1J4khz5EQd-s4n-qwen4.jpg" alt="一猫之下 S4N · 四卡 V100 本地运行千问 4" width="100%"></a><br>
<b>一猫之下 S4N · 四卡 V100 本地运行千问 4</b><br>
<sub><a href="https://www.bilibili.com/video/BV1J4khz5EQd/">▶ 哔哩哔哩 · 3:01</a></sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1yQk4z6Evw/"><img src="docs/assets/demo/bilibili-BV1yQk4z6Evw-qwen4-day0.jpg" alt="千问 4 首发适配 · 多路编程助手并发演示" width="100%"></a><br>
<b>千问 4 首发适配 · 多路编程助手并发演示</b><br>
<sub><a href="https://www.bilibili.com/video/BV1yQk4z6Evw/">▶ 哔哩哔哩 · 5:41</a></sub>
</td>
</tr>
</table>

以上视频为早期版本实机演示。当前文档的测试配置与吞吐数据见 [V2 四卡实测](#千问四卡机)。

## 引擎架构

**Rust 决定哪些请求一起算、哪些状态可以复用，CUDA 负责在 V100 上执行模型。** `onecat` 与 `lib1cat_sm70.so` 通过 C ABI `20302` 连接，升级时请成对替换。全部 **2,127 个 SM70 内核**通过 [`onecat audit-ptx --strict` 审计](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0)，`max_lmem = 0 B`。

[![1CatRT 引擎架构与模块分布。10 个 Rust 模块通过 C ABI 调用 V100 SM70 原生 CUDA 后端，底部展示请求从接入到流式返回的五个步骤。](docs/assets/1catrt-architecture.zh-CN.png)](docs/assets/1catrt-architecture.zh-CN.png)

- **四卡机**将每层矩阵运算分给四张卡，通过 NVLink 汇总。DFlash2 草稿模型用 [2,048 个 token 的环形缓存](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-models/src/qwen4_moe/buffers.rs#L530-L557)复用旧位置，主模型仍保留完整上下文。
- **柜机的四个节点**各自负责一段 DeepSeek 模型层。首个流水线阶段同步缓存块的分配、命中和回收信息，恢复长对话时各节点就能复用自己的状态。
- **跨集群预填充与解码分离**（PD）让一组节点读长文，另一组节点持续生成。[PD 路由器](https://github.com/1CatAI/1CatRT/pull/1923)支持 1P1D 和多组预填充、解码节点（mPnD），通过 16 路 InfiniBand RDMA 只传缺失的缓存块。两侧前缀命中率均超过 95%。解码端省去重复的状态快照，每卡释放约 3 GiB 显存。

<details>
<summary>展开架构文字版与源码索引 · Rust 模块、C ABI 和 CUDA 算子</summary>

**Rust 2024 · 10 个 crate · 6 个模型家族 · SM70 原生后端**

```text
启动    onecat-cli → onecat-plan / onecat-weights → onecat-engine
请求    onecat-serve → onecat-engine ↔ onecat-kv
前向    onecat-engine → onecat-models → onecat-ops
算子    onecat-ops → onecat-sys → C ABI → lib1cat_sm70.so
```

启动时先确定执行计划并准备权重。服务就绪后，每轮推理只需处理请求、缓存和算子执行。下表按职责分组，箭头表示运行时的数据流。

| 职责 | Rust 模块 | 关键工作 |
| --- | --- | --- |
| 入口与网关 | [`onecat-serve`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-serve) | 处理 OpenAI 与 Anthropic 请求，渲染模板，传递 LoRA 标识和结构化输出约束。 |
| 入口与网关 | [`onecat-cli`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-cli) | 用同一个命令检查设备、规划显存、启动服务和压测。 |
| 调度与执行 | [`onecat-engine`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-engine) | 为生成中的请求预留 KV 空间，按预算分块处理长输入，组织连续批处理、采样和多机流水线。 |
| 模型与状态 | [`onecat-models`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models) | 通过 ModelRunner 组织各家族的前向计算，按需复用图执行、MoE 路由与投机验证组件。 |
| 模型与状态 | [`onecat-kv`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-kv) | 按前缀查找可复用的 KV 块和混合模型状态。可选用主机内存作二级缓存。 |
| 模型与状态 | [`onecat-vision`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-vision) | 处理图像、视频帧与音频特征，为支持的模型生成视觉嵌入和位置编码。 |
| 规划与权重 | [`onecat-plan`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-plan) | 按模型、设备拓扑和可用显存估算权重、工作区、KV 缓存与并发预算。 |
| 规划与权重 | [`onecat-weights`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-weights) | 把适配的 Safetensors、GGUF 权重按执行配置打包。匹配已有缓存时跳过重打包。 |
| 算子接口 | [`onecat-ops`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-ops) | 用有类型的张量、设备缓冲区和流封装 GPU 操作，模型代码无需直接操作裸指针。 |
| 算子接口 | [`onecat-sys`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-sys) | 集中声明原生函数和结构体布局，提供 ABI 版本检查。 |

**模型复用** · `qwen4_moe`、`qwen35_dense`、`deepseek_v41`、`gemma4`、`llama_qwen`、`inkling2` 共用 [模型组件](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models/src/blocks)。例如，千问 4 在模型层组合 GDN 线性注意力与 QSA 稀疏注意力，DeepSeek 则实现 MLA 与专家路由。调度器通过 `ModelRunner` 接口驱动模型。

**Rust 与 CUDA 的边界** · 10 个模块的依赖单向无环，只有 `onecat-ops` 直接依赖 `onecat-sys`。启动时先核对动态库与程序的 ABI 版本，接口定义见 [C 头文件](https://github.com/1CatAI/1CatRT/blob/v2.0.0/csrc/sm70/include/onecat/types.h#L15)与 [Rust 绑定](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-sys/src/ffi.rs#L8)。版本不匹配时，在加载权重前报错。

| `csrc/sm70/` | 作用 |
| --- | --- |
| [`kernels/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/kernels) | **SM70 算子** · 矩阵乘法、注意力、MoE、量化与归一化、状态空间模型、投机解码、视觉及公共组件。 |
| [`comm/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/comm) | **多卡通信** · 机内用 NVLink 做归约和点对点传输，跨节点通过 NCCL 和 InfiniBand 传递中间结果。 |
| [`runtime/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/runtime) | **设备运行时** · 管理设备会话、显存池、锁页内存和 CUDA Graph 缓存，减少重复提交 GPU 指令的开销。 |
| [`tests/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/tests) | **验证** · 9 组 CTest 覆盖 ABI 布局、通信、量化、模型、视觉和前缀缓存数值等。 |

SM70 算子在构建时编译。V100 通过软件解码等方式处理低精度权重，FP8 走[模拟计算路径](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-plan/src/backend.rs#L134-L142)，不要求显卡具备原生 FP8 Tensor Core。

[发布源码 6a24bfa](https://github.com/1CatAI/1CatRT/tree/v2.0.0) · Rust 共 472 个文件、263,548 行。SM70 的 `.cu`、`.cuh` 和 `.h` 共 141,794 行，计入其余 C++ 文件后共 165 个文件、148,646 行。按物理行统计，含测试、注释和空行。

[SM70 算子实测](https://1catai.com/results/2.0.0/#sec-klab) · GDN 分块预填充使用 HMMA884 后，从 12.56 降至 0.98 毫秒（12.83×）。这是单个算子的加速比。

### 一条请求如何生成回答

1. **接入** · 网关把消息套入模型模板，生成 token 序列，并按需准备多模态输入、语法约束和适配器标识。
2. **调度** · 查找最长可复用前缀，分配 KV 块并给正在生成的请求预留空间。未命中的长输入分块处理。
3. **编排** · 引擎将请求组成批次。四卡机在同一节点切分张量，柜机把微批次送往不同流水线阶段。
4. **执行** · 模型通过 Rust 封装和 C ABI 调用 SM70 算子。形状匹配时重放 CUDA Graph，减少 CPU 逐个提交算子的开销。
5. **验证与返回** · 启用投机解码时，目标模型验证候选 token。引擎提交已接受的结果、更新缓存，再由网关流式返回。

[调度器](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-engine/src/scheduler/policy.rs#L242-L269)按阶段预算交替处理预填充和解码。UnifiedRadixCache 配合 2,048 个前缀状态槽，保留多轮会话的可复用状态。[1CPD 二进制协议](https://github.com/1CatAI/1CatRT/pull/1927)将测试中多模态请求的传输体积压缩到原来的 29% 以下。

</details>

## 千问四卡机

**4 × V100 32 GB**，采用 TP4。Qwen4-35B-A3B NVFP4 搭配 DFlash2，上下文从 8K 增至 512K，每轮解码仅多 **0.66 毫秒**。在另一组 [Rust 代码生成测试](https://1catai.com/results/2.0.0/#sec-agents)中，FP8 版本生成 192 个 token 端到端耗时 289 毫秒，输出速度为 **664 tok/s**。

| 模型与解码方式 | 上下文 | 单路解码，毫秒/轮 ↓ | 冷预填充，输入 tok/s ↑ |
| --- | --- | ---: | ---: |
| Qwen4-35B-A3B NVFP4 · DF7 | 8K → 512K | **6.40 → 7.06** | **18,812 → 15,608** |
| Qwen4-35B-A3B FP8 · DF7 | 8K → 512K | 7.00 → 7.55 | 18,250 → 15,885 |
| Qwen3.8-27B QUASAR NVFP4 · MTP4 | 1K → 256K | 9.37 → 14.70 | 2,870 → 2,672 |
| Flash-Next NVFP4 · DF7 | 128K → 256K | 12.01 → 12.08 | 10,117 → 9,738 |

[白皮书](https://1catai.com/results/2.0.0/#sec-v2v1)中的表格按上下文长度列出两组实测值。DF7 表示 DFlash2 的起草宽度为 7，MTP4 使用模型自带的预测器。投机解码每轮可能输出多个 token，不能直接用轮耗倒推出生成速度。

**与 v1.6.1 对照** · 两版都用 MTP4 时，Qwen3.8-27B 在 1K 上下文下从 12.42 降至 **9.37 毫秒/轮**（−24.6%）。两版都用 MTP5 时，Flash-Next 在 256K 上下文下从 16.36 降至 **12.80 毫秒/轮**（−21.8%）。

**显存与并发** · Qwen4 NVFP4 使用 INT8 KV 时，可在多个请求间容纳 **387 万个 token**。8K 上下文下，16 路和 32 路解码分别为 31.28 和 47.48 毫秒/轮。[换用 TQ4-NC](https://github.com/1CatAI/1CatRT/pull/1908) 后，可用 KV 块数比 INT8 增加 **30.8%**（NVLink，32 路）和 **65.3%**（模拟 PCIe，8 路，启用草稿环形缓存）。

**4 × V100 16 GB** 同样采用 TP4。[DFlash2 环形缓存实测](https://github.com/1CatAI/1CatRT/pull/1900)中，每卡草稿 KV 从 **1,156.6 MiB 降至 96.9 MiB**，节省 91.6%。总容量从 918,768 增至 1,261,376 个 token，可同时容纳 **两路 512K 上下文**。

<details>
<summary>展开早期 V2 社区实测 · 四卡 16 GB 与四卡 32 GB</summary>

### 4 × 32 GB · 代码生成与多人并发

| 任务 | 1 路 | 4 路合计 | 8 路合计 |
| --- | ---: | ---: | ---: |
| 代码生成 | **739** | **1,426** | **1,869** |
| 文件改写 | 882 | 1,694 | 2,300 |
| 正文写作 | 378 | 908 | 1,318 |
| 长文输入后续写 | 355 | 861 | 1,238 |

单位为输出 tok/s，多路为合计吞吐。[社区测试 #1911](https://github.com/1CatAI/1CatRT/pull/1911)使用开发版 `9c1e46a`、Qwen4-35B-A3B NVFP4、NVLink、DFlash2 和 FP16 KV。贪心解码只统计各路同时生成的阶段，不含排队与预填充。

### 4 × 16 GB · 长文档与双路对话

采用原生 MTP-4 和 INT8 KV 缓存，无需单独下载草稿模型。

| 使用场景 | V2 客户端实测 |
| --- | --- |
| 短上下文写作，生成 2,048 个 token | **286–315 tok/s** |
| 两路各生成 2,048 个 token，重叠 3.55 秒 | **每路约 280–300 tok/s** |
| 首次读取 32K / 120K 输入，无前缀命中 | 首个 token 分别用时 **2.2 / 8.4 秒** |

[社区测试 #1903](https://github.com/1CatAI/1CatRT/issues/1903) 与[双路补测](https://github.com/1CatAI/1CatRT/issues/1903#issuecomment-7793519821)使用四张通过 NVLink 全互联的 V100-SXM2。两组四卡测试的解码方式和任务不同，结果不能直接横比。

</details>

## DeepSeek 柜机

**DeepSeek-V4.1-Flash · 16 × V100-SXM2 32 GB · PP4 × TP4 × DCP4**

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100" width="720"></a><br>
  <sub><a href="https://www.bilibili.com/video/BV1btkrzWE1h/">▶ 18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100 · 1:02</a></sub>
</p>

[18U 参考方案](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133)采用 4 台 Dell PowerEdge C4140，每台 4 张卡，节点间通过 56 Gb/s InfiniBand 互联。512K 配置下，INT8 MLA 缓存池可在多个请求间容纳 **1,706 万个 token**。

| 测试项目 | 条件 | 实测结果 |
| --- | --- | --- |
| [单路解码](https://github.com/1CatAI/1CatRT/pull/1875) | 128K 配置，固定 K=5 | **22.85 毫秒/轮** |
| [32 路并发](https://github.com/1CatAI/1CatRT/pull/1875) | 512K 配置，动态 DSpark-5 | 合计输出 **1,347.9 tok/s**，48.99 毫秒/轮 |
| [批量冷预填充](https://github.com/1CatAI/1CatRT/pull/1875) | 8 路 × 16K，均未命中缓存 | 合计输入 **13,194 tok/s** |
| [默认采样](https://github.com/1CatAI/1CatRT/pull/1921) | DSpark-5，`temperature=1.0`，`top_p=1.0` | 单路 **83.4 tok/s**，8 路合计 **558.5 tok/s** |
| [恢复长对话](https://github.com/1CatAI/1CatRT/pull/1915) | 插入 84 个请求后，原会话命中 148,720 / 148,743 个 token | 首个 token 等待时间从 **19.24 秒降至 0.44 秒**（43.7×） |

512K 指配置的上下文上限。各项测试的输入长度和采样方式不同。[另一次续聊测试](https://github.com/1CatAI/1CatRT/pull/1918)插入了 100 个请求，前缀命中率为 99.98%，首个 token 用时 0.569 秒。

**长文档进入时，已有对话还能继续生成。** 引擎分块处理新输入。在 [8 路生成期间插入 300K 冷预填充](https://github.com/1CatAI/1CatRT/pull/1915)的测试中，最长输出间隔从 60.5 秒降到 **4.05 秒**。可通过 `/v1/1cat/status` 和 `/metrics` 观察排队时间和生成间隔。

[多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md?plain=1#L109-L138)需要在各节点安装 `libnccl.so.2`，准备 Engram 文件和 DSpark-5 权重。跨集群 PD 分离也需要 NCCL。

## 单卡与双卡对照

[单卡实测](https://1catai.com/results/2.0.0/#sec-512k)使用 **V100 32 GB**，启动前已准备好权重缓存。

| 模型与格式 | 服务启动 | 单路输出 |
| --- | ---: | ---: |
| Qwen2.5-7B AWQ INT4 | 4.6 秒 | 378.5 tok/s |
| Qwen2.5-7B GPTQ INT4 | 4.4 秒 | 374.8 tok/s |
| Qwen2.5-7B GGUF Q4_K_M | 4.5 秒 | 179.1 tok/s |
| Qwen2.5-VL-3B | 4.9 秒 | 418.9 tok/s |

**双卡实测** · 发行报告中 Inkling-2 使用 TP2 达到 **104.2 tok/s**。另有一项[千问 4 双卡初测](https://github.com/1CatAI/1CatRT/issues/1879#issuecomment-7773593557)，两张 V100 PCIe 32 GB 运行 Qwen4-35B-A3B FP8，短提示后约 **262 tok/s**。该测试修改了卡间通信代码，未验证长上下文。

<details>
<summary>展开千问 4 单卡、双卡、四卡同条件对照 · 1Cat-vLLM v1.6.0 历史数据</summary>

**历史基准 · 1Cat-vLLM v1.6.0**。同一款 Qwen4-35B-A3B-NVFP4、MTP-4 和 V100-SXM2 32 GB，比较不同卡数的表现。

| 卡数 | 单路生成 | 8K 真实文本预填充 | 单路生成相对单卡 |
| --- | ---: | ---: | ---: |
| 1 张 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 张 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4 张** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

[原始 TP1 / TP2 / TP4 测试](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230)使用旧版 Python 引擎。上表只比较同版本下的卡数差异。

</details>

## 质量验收

- [模型对齐](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B 的 NVFP4 与 FP8 两种格式各做 141 次对照，首选 token 均与官方 vLLM 一致。MultiPL-E 共 161 题，1CatRT 单路和 4 路均通过 **147 题**，对应的 vLLM 对照组通过 146 题和 147 题。
- [DeepSeek 工具调用](https://github.com/1CatAI/1CatRT/pull/1875) · 并发压测通过 **576/576** 次。[282K 与 378K 多轮代码审查](https://github.com/1CatAI/1CatRT/pull/1921)均找回全部预埋信息，未出现重复生成循环。
- [发行验收](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0) · 54 轮回归未发现 P0 故障。Ubuntu 24.04 实机通过 9 组 SM70 CTest，Ubuntu 22.04 容器完成安装与动态依赖检查。

## 加入社区

扫码加入 **1CatRT 开源交流群 10**，或[加入 1CatAI 官方 Discord](https://discord.gg/JXg75npf3e)，交流 V100 部署与模型适配。群码失效后，可添加微信 `YM_isi`，备注 **1CatRT** 获取邀请。

<table align="center">
<tr>
<td align="center" width="50%" valign="top">
<b>1CatRT 开源交流群 10</b><br>
<a href="docs/assets/wechat-group-qr-10-20261218.jpg"><img src="docs/assets/wechat-group-qr-10-20261218.jpg" alt="1CatRT 开源交流群 10 微信二维码" width="206"></a><br>
<sub>请在 2026 年 12 月 25 日前扫码</sub>
</td>
<td align="center" width="50%" valign="top">
<b>1CatAI 官方 Discord</b><br>
<a href="https://discord.gg/JXg75npf3e"><img src="docs/assets/discord-community-qr.jpg" alt="1CatAI 官方 Discord QR" width="304"></a><br>
<sub><a href="https://discord.gg/JXg75npf3e">通过长期邀请加入 Discord</a></sub>
</td>
</tr>
</table>

### 选型与社区

咨询选型时，请注明目标模型、常用上下文长度和预计并发数。商务合作请联系 **一猫issy**。

旧版 Python 引擎已归档至 [release/v1.6](https://github.com/1CatAI/1CatRT/tree/release/v1.6)，仍可下载 [v1.6.1](https://github.com/1CatAI/1CatRT/releases/tag/v1.6.1)。1Cat Studio 正在适配 V2，完成后将单独发布。

感谢 [@yangzhuxinyzx](https://github.com/yangzhuxinyzx)、[@TCat2003](https://github.com/TCat2003)、[@kabishou11](https://github.com/kabishou11)、[@youyoulyz](https://github.com/youyoulyz)、[@Jozkah](https://github.com/Jozkah) 和参与实测、排障与反馈的社区成员。

[模型支持与验收](RELEASE.md#verification-status-matrix) · [部署指南](docs/sm70_deployment_guide.md) · [架构与源码](docs/design/v2-codebase-guide-and-roadmap.md) · [更新日志](CHANGELOG.md)

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [贡献指南](https://github.com/1CatAI/1CatRT/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/1CatAI/1CatRT/blob/main/LICENSE) · [第三方声明](https://github.com/1CatAI/1CatRT/blob/main/NOTICE)
