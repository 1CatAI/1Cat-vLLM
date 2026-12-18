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
  <a href="crates/Cargo.toml"><img src="https://img.shields.io/badge/version-v2.0.0-2ea44f?style=flat-square" alt="1CatRT · v2.0.0"></a>
  <a href="#千问四卡机"><img src="https://img.shields.io/badge/benchmarks-V100-ff8c00?style=flat-square" alt="V100 性能实测"></a>
  <img src="https://img.shields.io/badge/GPU-Tesla%20V100%20%7C%20SM70-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Tesla V100 / SM70">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square" alt="CUDA 12.8">
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/1CatAI/1CatRT/stargazers"><img src="https://img.shields.io/github/stars/1CatAI/1CatRT?style=flat-square&logo=github" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases"><img src="https://img.shields.io/badge/Release-GitHub-24292f?style=flat-square&logo=github&logoColor=white" alt="发布版本"></a>
  <a href="#加入社区"><img src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1%E7%BE%A4-YM__isi-07C160?style=flat-square&logo=wechat&logoColor=white" alt="微信交流群"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-%E5%AE%98%E6%96%B9%E7%A4%BE%E5%8C%BA-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord 官方社区"></a>
</p>

**四卡跑千问，整柜部署 DeepSeek。**

1CatRT 是面向 NVIDIA Tesla V100 的开源大模型推理引擎，由 1Cat-vLLM 演进而来。V2 将请求调度、缓存管理和模型执行放在 Rust 引擎中，底层直接调用为 Volta 预编译的 CUDA 算子。运行时无需 Python、PyTorch 或 vLLM。

| 部署方案 | 硬件 | 典型用途 | 实机演示 |
| --- | --- | --- | --- |
| **[千问四卡机](#千问四卡机)** | 4 × V100，64 或 128 GB 总显存 | 代码生成、文件改写、团队编程助手 | [一猫之下 S4N](https://www.bilibili.com/video/BV1J4khz5EQd/) |
| **[DeepSeek 柜机](#deepseek-柜机)** | 18U，16 × V100，512 GB 总显存 | 内网模型服务、长文档分析、多轮代码审查 | [18U 整柜实拍](https://www.bilibili.com/video/BV1btkrzWE1h/) |

[实机演示](#实机演示) · [加入社区](#加入社区) · [引擎架构](#引擎架构) · [千问四卡实测](#千问四卡机) · [DeepSeek 柜机实测](#deepseek-柜机) · [单卡与双卡](#单卡与双卡对照) · [快速开始](#快速开始)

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

## 引擎架构

**Rust 决定哪些请求一起算、哪些结果可以复用。原生 CUDA 负责在 V100 上执行计算和卡间通信。** 两者通过 C ABI 连接，部署时使用配套的 `onecat` 和 `lib1cat_sm70.so`。

### 两个部署实例

**四卡机怎样腾出显存？** 千问 4 在同一层内切分矩阵，4 张卡并行计算，再通过 NVLink 汇总。在下述测试中，DFlash2 草稿模型每步只读取最近 2,048 个 token。引擎用[环形缓存](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models/src/qwen4_moe/buffers.rs#L525-L550)复用窗口外的空间，主模型仍能处理完整上下文。

在 [4 × 16 GB 的 DFlash2 对照实验](https://github.com/1CatAI/1CatRT/pull/1900)中，每卡草稿 KV 占用从 **1,156.6 MiB 降到 96.9 MiB**，可用 KV 容量增加 **37.3%**，能同时容纳的 512K 上下文从 1 路增到 2 路。该结果来自启用环形缓存的 INT8 KV 测试构建，与下文原生 MTP 测试分开统计。

**柜机怎样恢复一段长对话？** 每台服务器负责一段模型层，节点内 4 卡并行，节点间传递中间激活。第一阶段把缓存块的分配、命中和回收信息随调度消息发给后续阶段，各节点据此复用自己负责的状态。

在 [16 卡 DeepSeek 续聊测试](https://github.com/1CatAI/1CatRT/pull/1915)中，插入 84 个其他请求后，原会话仍命中 **148,720 / 148,743 个 token**。首个 token 等待时间从冷读的 **19.24 秒**降至续聊的 **0.44 秒**。新文档和已改写的内容仍要重新计算。

[![1CatRT 引擎架构与模块分布。10 个 Rust 模块通过 C ABI 调用 V100 SM70 原生 CUDA 后端，底部展示请求从接入到流式返回的五个步骤。](docs/assets/1catrt-architecture.zh-CN.png)](docs/assets/1catrt-architecture.zh-CN.png)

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
| 入口与网关 | [`onecat-serve`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-serve) | 处理 OpenAI 与 Anthropic 请求，渲染模板，传递 LoRA 标识和结构化输出约束。 |
| 入口与网关 | [`onecat-cli`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-cli) | 用同一个命令检查设备、规划显存、启动服务和压测。 |
| 调度与执行 | [`onecat-engine`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-engine) | 为生成中的请求预留 KV 空间，按预算分块处理长输入，组织连续批处理、采样和多机流水线。 |
| 模型与状态 | [`onecat-models`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models) | 通过 ModelRunner 组织各家族的前向计算，按需复用图执行、MoE 路由与投机验证组件。 |
| 模型与状态 | [`onecat-kv`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-kv) | 按前缀查找可复用的 KV 块和混合模型状态。可选用主机内存作二级缓存。 |
| 模型与状态 | [`onecat-vision`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-vision) | 处理图像、视频帧与音频特征，为支持的模型生成视觉嵌入和位置编码。 |
| 规划与权重 | [`onecat-plan`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-plan) | 按模型、设备拓扑和可用显存估算权重、工作区、KV 缓存与并发预算。 |
| 规划与权重 | [`onecat-weights`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-weights) | 把适配的 Safetensors、GGUF 权重按执行配置打包。匹配已有缓存时跳过重打包。 |
| 算子接口 | [`onecat-ops`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-ops) | 用有类型的张量、设备缓冲区和流封装 GPU 操作，模型代码无需直接操作裸指针。 |
| 算子接口 | [`onecat-sys`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-sys) | 集中声明原生函数和结构体布局，提供 ABI 版本检查。 |

**模型复用** · `qwen4_moe`、`qwen35_dense`、`deepseek_v41`、`gemma4`、`llama_qwen`、`inkling2` 共用 [模型组件](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-models/src/blocks)。例如，千问 4 在模型层组合 GDN 线性注意力与 QSA 稀疏注意力，DeepSeek 则实现 MLA 与专家路由。调度器通过 `ModelRunner` 接口驱动模型。

**Rust 与 CUDA 的边界** · 10 个模块的依赖单向无环，只有 `onecat-ops` 直接依赖 `onecat-sys`。启动时先核对动态库与程序的 ABI 版本，接口定义见 [C 头文件](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/include/onecat/types.h#L15)与 [Rust 绑定](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-sys/src/ffi.rs#L8)。版本不匹配时，在加载权重前报错。

| `csrc/sm70/` | 作用 |
| --- | --- |
| [`kernels/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/kernels) | **SM70 算子** · 矩阵乘法、注意力、MoE、量化与归一化、状态空间模型、投机解码、视觉及公共组件。 |
| [`comm/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/comm) | **多卡通信** · 机内用 NVLink 做归约和点对点传输，跨节点通过 NCCL 和 InfiniBand 传递中间结果。 |
| [`runtime/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/runtime) | **设备运行时** · 管理设备会话、显存池、锁页内存和 CUDA Graph 缓存，减少重复提交 GPU 指令的开销。 |
| [`tests/`](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8/csrc/sm70/tests) | **验证** · 9 组 CTest 覆盖 ABI 布局、通信、量化、模型、视觉和前缀缓存数值等。 |

SM70 算子在构建时编译。V100 通过软件解码等方式处理低精度权重，FP8 走[模拟计算路径](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-plan/src/backend.rs#L134-L142)，不要求显卡具备原生 FP8 Tensor Core。

[源码快照 51488bc](https://github.com/1CatAI/1CatRT/tree/51488bcca7efc195ff74455d462345e348cb94d8) · Rust 472 个文件、263,433 行 · CUDA/C++ 与头文件 165 个、148,631 行。按物理行统计，含测试、注释和空行。

</details>

### 一条请求如何生成回答

1. **接入** · 网关把消息套入模型模板，生成 token 序列，并按需准备多模态输入、语法约束和适配器标识。
2. **调度** · 查找最长可复用前缀，分配 KV 块并给正在生成的请求预留空间。未命中的长输入分块处理。
3. **编排** · 引擎将请求组成批次。四卡机在同一节点切分张量，柜机把微批次送往不同流水线阶段。
4. **执行** · 模型通过 Rust 封装和 C ABI 调用 SM70 算子。形状匹配时重放 CUDA Graph，减少 CPU 逐个提交算子的开销。
5. **验证与返回** · 启用投机解码时，目标模型验证候选 token。引擎提交已接受的结果、更新缓存，再由网关流式返回。

**连续批处理如何兼顾长短请求？** 当有人正在生成代码，另一个人提交长文档时，调度器按[阶段预算](https://github.com/1CatAI/1CatRT/blob/51488bcca7efc195ff74455d462345e348cb94d8/crates/onecat-engine/src/scheduler/policy.rs#L242-L269)交替安排输入预填充和输出解码。长文档可以分段推进，已有请求也能继续输出。繁忙时仍可能排队，可通过 `/v1/1cat/status` 和 `/metrics` 观察等待时间和生成间隔。

## 千问四卡机

**Qwen4-35B-A3B · NVFP4 · 单机四卡张量并行（TP4）**

### 4 × 32 GB · 代码生成与多人并发

生成代码时，单路达到 **739 tok/s**。8 路同时生成时，整机合计 **1,869 tok/s**，平均每路约 **234 tok/s**。

| 任务 | 1 路 | 4 路合计 | 8 路合计 |
| --- | ---: | ---: | ---: |
| 代码生成 | **739** | **1,426** | **1,869** |
| 文件改写 | 882 | 1,694 | 2,300 |
| 正文写作 | 378 | 908 | 1,318 |
| 长文输入后续写 | 355 | 861 | 1,238 |

单位为输出 tok/s，平均值按总吞吐除以并发数计算。[社区测试 #1911](https://github.com/1CatAI/1CatRT/pull/1911) 的主线对照组使用 V2 2.3.0（`9c1e46a`）、V100-SXM2、NVLink、DFlash2 和 FP16 KV 缓存。测试采用贪心解码，只统计所有请求都在生成的阶段，不含排队与预填充。

### 4 × 16 GB · 长文档与双路对话

采用原生 MTP-4 和 INT8 KV 缓存，无需单独下载草稿模型。

| 使用场景 | V2 客户端实测 |
| --- | --- |
| 短上下文写作，生成 2,048 个 token | **286–315 tok/s** |
| 两路各生成 2,048 个 token，重叠 3.55 秒 | **每路约 280–300 tok/s** |
| 首次读取 32K / 120K 输入，无前缀命中 | 首个 token 分别用时 **2.2 / 8.4 秒** |

[社区测试 #1903](https://github.com/1CatAI/1CatRT/issues/1903) 与[双路补测](https://github.com/1CatAI/1CatRT/issues/1903#issuecomment-7793519821)使用四张通过 NVLink 全互联的 V100-SXM2。两组四卡测试的解码方式和任务不同，结果不能直接横比。

## DeepSeek 柜机

**DeepSeek-V4.1-Flash · 4 节点 · 16 张 V100-SXM2 32 GB**

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100" width="720"></a><br>
  <sub><a href="https://www.bilibili.com/video/BV1btkrzWE1h/">▶ 18U DeepSeek 柜机 · 4 台 Dell C4140 与 16 张 V100 · 1:02</a></sub>
</p>

[18U 参考方案](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133)采用 4 台 Dell PowerEdge C4140，通过 56 Gb/s InfiniBand 互联。每台服务器上的 4 张卡协作计算，4 台服务器分担不同模型层（PP4 × TP4），对外提供统一的 API。

| 场景 | 测试负载 | V2 实测结果 |
| --- | --- | --- |
| 单人对话 | DSpark-5，默认采样 | **83.4 tok/s** |
| 8 路同时生成 | DSpark-5，默认采样 | 合计 **558.5 tok/s**，每路平均 69.8 tok/s |
| 批量读取长文档 | 8 路 × 16K，均未命中缓存 | 输入吞吐 **12,919.8 tok/s** |
| 恢复长对话 | 148K 上下文，前缀命中率 99.98% | 首个 token 用时 **0.569 秒** |

[生成测试 #1921](https://github.com/1CatAI/1CatRT/pull/1921)采用 `temperature=1.0`、`top_p=1.0`。[预填充与续聊测试 #1918](https://github.com/1CatAI/1CatRT/pull/1918)单独测量输入速度和缓存命中后的等待时间。首次读取新文档时仍需处理完整输入。

## 单卡与双卡对照

**历史基准 · 1Cat-vLLM v1.6.0**。同一款 Qwen4-35B-A3B-NVFP4、MTP-4 和 V100-SXM2 32 GB，比较不同卡数的表现。

| 卡数 | 单路生成 | 8K 真实文本预填充 | 单路生成相对单卡 |
| --- | ---: | ---: | ---: |
| 1 张 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 张 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4 张** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

[原始 TP1 / TP2 / TP4 测试](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230)使用旧版 Python 引擎。上表只比较同版本下的卡数差异。

另有一项 [V2 双卡初测](https://github.com/1CatAI/1CatRT/issues/1879#issuecomment-7773593557)在两张 V100 PCIe 32 GB 上运行 Qwen4-35B-A3B FP8，短提示后约 **262 tok/s**。该测试修改了卡间通信实现，且未验证长上下文。

## 快速开始

以下示例使用 Bash，在一台四卡机上启动千问。部署 DeepSeek 柜机请参阅[多机部署指南](https://github.com/1CatAI/1CatRT/blob/main/docs/sm70_deployment_guide.md?plain=1#L109-L138)，其中列出了 Engram 文件、DSpark-5 权重和各节点启动参数。

### 1. 安装 1CatRT

1CatRT 以原生 Linux x86_64 二进制（`onecat`）与预编译 SM70 算子库（`lib1cat_sm70.so`）形式发布。使用便携安装包时**无需 Python、无需 PyTorch、无需安装 CUDA Toolkit**，宿主机只需兼容 CUDA 12 的 NVIDIA 驱动即可运行。

**一键安装预编译包（推荐，Linux x86_64 + V100）**

```bash
# 默认下载便携包（含 CUDA 12 运行库）；非 root 可加 `--user`，使用宿主机 CUDA 可加 `--thin`
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash
onecat doctor
```

**Ubuntu / Debian `.deb` 安装包**（从 [GitHub Releases](https://github.com/1CatAI/1CatRT/releases) 下载）：

```bash
sudo apt install ./1catrt_2.0.0_amd64.deb
onecat doctor
```

**Docker（零 Python 运行镜像）**

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.0.0 .
docker run --gpus all --ipc=host -p 18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.0.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4
```

<details>
<summary><strong>从源码构建</strong>（需 CUDA Toolkit 12.8、CMake 3.20+、Ninja、GCC C++20、Rust 1.95.0）</summary>

使用同一份源码构建 `onecat` 和 `lib1cat_sm70.so`，避免 ABI 不匹配：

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

### 2. 启动千问

`--model` 需传入**本地权重路径**（Hugging Face Safetensors 目录、GGUF 文件或已打包 `.1cw` 目录），引擎不会自动从线上拉取仓库名。先下载 [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 完整权重，再修改下方路径。首次打包会在 `~/.cache/1cat/packs` 生成 `.1cw` 缓存，请预留 **源权重大小 + 2 GiB** 的磁盘空间。

**4 × 16 GB · 使用模型自带的 MTP**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB · 使用 DFlash2**，另行准备 [DFlash2 草稿权重](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)。两种启动方式任选其一。

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### 3. 发送第一条消息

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

[模型支持与验收](https://github.com/1CatAI/1CatRT/blob/main/RELEASE.md#verification-status-matrix) · [架构与源码](https://github.com/1CatAI/1CatRT/blob/main/docs/design/v2-codebase-guide-and-roadmap.md) · [更新日志](https://github.com/1CatAI/1CatRT/blob/main/CHANGELOG.md) · [V1 归档](https://github.com/1CatAI/1CatRT/tree/release/v1.6)

## 选型与社区

讨论四卡机或 DeepSeek 柜机选型，可添加社区微信 **`YM_isi`**，注明目标模型、常用上下文长度和预计并发数。

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [贡献指南](https://github.com/1CatAI/1CatRT/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/1CatAI/1CatRT/blob/main/LICENSE) · [第三方声明](https://github.com/1CatAI/1CatRT/blob/main/NOTICE)
