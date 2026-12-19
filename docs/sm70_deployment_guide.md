# 1CatRT 2.0.0 SM70 (Tesla V100) 部署指南

本文档面向 **1CatRT 2.0.0（ABI `20302`）**，覆盖基于纯 Rust 2024 单二进制 `onecat` 与预编译 AOT SM70 CUDA 算子库 `lib1cat_sm70.so` 的完整生产部署流程。

> 旧版 Python/PyTorch V1（`vllm serve`）已只读归档至 `release/v1.6` 分支与 `v1.6.1` Tag。V2 无需 Python 运行时、无需 PyTorch、无需配置 `VLLM_SM70_*` 环境变量。

---

## 一、环境要求与启动前体检

- **GPU**：NVIDIA Tesla V100（SM70，16GB / 32GB，SXM2 NVLink 或 PCIe），驱动支持 CUDA 12.x
- **构建依赖**（仅源码编译需要）：CUDA Toolkit 12.8（最低 12.0）、CMake >= 3.20、Ninja、Rust `1.95.0`（见 `rust-toolchain.toml`）
- **配对升级**：`onecat` 与 `lib1cat_sm70.so` 必须同版本配对部署（2.0.0 强制校验 ABI `20302`）

启动服务前先运行硬件体检（检查 SM70 型号、显存、ECC、时钟频率与 NVLink 拓扑）：

```bash
onecat doctor
# 供 1Cat Studio 或自动化脚本读取的机器可读 JSON：
onecat doctor --json
```

若 GPU 处于空闲 P8 低频（如 `135 MHz`），建议在生产主机锁定 SM 时钟以获得稳定低延迟：

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1380,1530
```

---

## 二、快速部署（单机 TP1 / TP2 / TP4）

`onecat serve` 默认自动探测 `--tp`、按显存规划上下文，并启用 Prefix Cache、Tool Calling、多图 Vision 和受支持的自适应投机解码。首次传入 Hugging Face Safetensors 或 GGUF 权重时，引擎会用 Rust 自动流式打包为 `.1cw` 并缓存至 `~/.cache/1cat/packs`（或 `--cache-dir`）。

### 1. 预检执行计划（不加载权重）

```bash
onecat plan --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --json
```

预检按所选设备的总显存、当前空闲量和 `--gpu-memory-util` 估算预算。权重加载后，各卡按实际权重占用和剩余显存复核预算。启动时以所有参与卡中最少的可用 KV 块数为准，扣除图执行保留块。共享 GPU 上其他任务仍可能在预检后占用显存。

省略 `--max-context` 可自动限制上下文。显式指定超过可用容量的值时，默认启动失败并报告上限。优先降低该值或让引擎自动选择。`--no-strict` 允许下调上限，也会放宽其他执行计划检查。服务就绪后用 `/v1/models` 的 `max_model_len` 确认单请求上限，所有并发请求共享 KV 池。

### 2. Qwen3.8-27B-NVFP4（内置 MTP-4，4×V100）

```bash
onecat serve \
  --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 \
  --tp 4 \
  --mtp-steps 4 \
  --host 0.0.0.0 \
  --port 18000
```

如需长上下文（如 64K–256K），可启用 INT8 KV 编码：

```bash
onecat serve \
  --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 \
  --tp 4 \
  --kv-codec int8 \
  --mtp-steps 4 \
  --port 18000
```

### 3. Qwen4-35B-A3B-FP8 + DFlash2-7（4×V100）

```bash
# 直启并挂载外置 DFlash2 草稿模型（自动打包缓存，默认启用最多 7 步草稿）
onecat serve \
  --model /path/to/models/Qwen4-35B-A3B-FP8 \
  --dflash2-dir /path/to/models/Qwen4-35B-A3B-DFlash2 \
  --tp 4 \
  --port 18000

# 若已提前通过 `onecat pack` 生成 .1cw 权重包，可直接指定 --pack-dir：
onecat serve \
  --model /path/to/models/Qwen4-35B-A3B-FP8 \
  --pack-dir /path/to/packs/qwen4_tp4 \
  --tp 4 \
  --mtp-steps 7 \
  --port 18000
```

### 4. Gemma 4（E2B / E4B / 26B-A4B MoE / 31B Dense）

```bash
onecat serve \
  --model /path/to/models/gemma-4-26b-a4b \
  --tp 4 \
  --port 18000
```

### 5. 离线打包与缓存管理

```bash
# 提前离线打包为 .1cw（支持 Safetensors 与 GGUF）
onecat pack --model /path/to/hf_or_gguf --out /path/to/packs/my_model_tp4 --tp 4

# 查看与清理透明自动打包缓存（默认 ~/.cache/1cat/packs）
onecat cache ls
onecat cache clear
```

---

## 三、多机流水线并行（DeepSeek-V4.1 `PP4×TP4` + Engram + DSpark5）

跨 4 台 4×V100 节点部署 `DeepSeek-V4.1-Flash` 时：

1. **Engram 侧车文件**：将 `engram_hash.safetensors`、`engram_small.safetensors` 以及对应 stage 的 `engram-01.rows` / `engram-14.rows`（及同名 `.json` 元数据）放在模型目录、权重包目录或其 `engram/` 子目录下，或通过环境变量 `ONECAT_ENGRAM_DIR=/path/to/engram` 指定。
   - **生成方法**：侧车集可以直接从 HuggingFace checkpoint 生成（无需 GPU）——
     `onecat engram --model /path/to/DeepSeek-V4.1-Flash --out /path/to/engram`。
     该命令会原样抽取 `engram_hash.safetensors`（`model.engram_token_map` / `engram_primes` / `engram_offsets` / `engram_multipliers` 四张量）与 `engram_small.safetensors`（各 Engram 层的 `q_weight` / `k_weight` / `wkv.weight` / `wkv.scale`），并按层把 `layers.<L>.engram.embed.weight` + `.scale` 重排为 264 字节/行的 `engram-<L>.rows`（E4M3 码 + E8M0 scale，逐行交错）与 `.json` 元数据；层号默认读 `config.json` 的 `engram_layer_ids`，亦可用 `--layers 1,14` 覆盖。写入完成后默认会把 `.rows` 文件完整读回并校验 CRC32（曾在 C4140 节点上出现 SATA 链路错位页导致 NaN 嵌入），加 `--no-verify` 可跳过。若 checkpoint 缺少上述张量，命令会逐一列出缺失项。
2. **DSpark5 草稿侧车**：将 DSpark `.1cw` 权重放在 `<pack_dir>/dspark`、`<pack_dir>/dsv41_dspark` 或同级 `../dspark` / `../dsv41_dspark` 目录，或在末级 stage 节点通过 `ONECAT_DSPARK_DIR=/path/to/dspark_pack` 显式指定。
3. **启动 Stage 0（Master）与 Stage 1..3（Workers）**：

```bash
# 节点 0 (Stage 0 / Master，提供 HTTP 服务)
onecat serve \
  --model /path/to/models/DeepSeek-V4.1-Flash \
  --pack-dir /path/to/packs/dsv41_stage0 \
  --tp 4 --pp 4 --pp-stage 0 \
  --pp-master 0.0.0.0:29500 \
  --host 0.0.0.0 --port 18000

# 节点 1..3 (Stage 1..3 / Workers；在 Stage 3 上可设置 ONECAT_DSPARK_DIR)
ONECAT_DSPARK_DIR=/path/to/packs/dsv41_dspark \
onecat serve \
  --model /path/to/models/DeepSeek-V4.1-Flash \
  --pack-dir /path/to/packs/dsv41_stage3 \
  --tp 4 --pp 4 --pp-stage 3 \
  --pp-master <stage0_ip>:29500
```

> 多机 InfiniBand 通信通过 `libnccl.so.2` 延迟动态加载（`dlopen`），仅多机 PP 部署需要在宿主机安装 NCCL 运行时。

---

## 四、多实例前缀感知负载均衡（`onecat router`）

当部署多个独立 `onecat serve` 实例（Data Parallel）时，可使用内置 SGLang 风格 Radix 前缀感知路由器统一对外暴露：

```bash
onecat router \
  --workers http://10.0.0.11:18000,http://10.0.0.12:18000 \
  --tokenizer /path/to/models/Qwen4-35B-A3B-FP8/tokenizer.json \
  --host 0.0.0.0 \
  --port 18000
```

---

## 五、Docker 生产容器部署

`docker/Dockerfile.v2` 构建零 PyTorch、零 Python 的极简 CUDA 12.8 运行时镜像：

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.0.0 .

docker run --gpus all --ipc=host \
  -p 18000:18000 \
  -v /path/to/models:/models:ro \
  -v /path/to/onecat-cache:/var/cache/onecat \
  1catrt:2.0.0 \
  serve --model /models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --mtp-steps 4 --port 18000
```

---

## 六、服务接口、安全加固与验收

### 常用端点

- **OpenAI 兼容 API**：`POST /v1/chat/completions`、`POST /v1/completions`、`POST /v1/responses`、`POST /v1/embeddings`、`GET /v1/models`、`POST /tokenize`
- **Anthropic Messages API**：`POST /v1/messages`（流式/非流式、`thinking`、`tool_use`）
- **运维与 1Cat Studio 遥测**：`GET /health`、`GET /ready`、`GET /metrics`（Prometheus）、`GET /v1/1cat/status`

### 排查流式停顿和投机宽度

单机 TP 下，长提示词与已开始输出的请求共存时，引擎按近期预填充耗时调整分块，块间允许解码。纯预填充仍使用配置的块大小。该策略会让长请求等待部分解码工作。评估时同时记录长请求首字时间、已有流的最大输出间隔和两者完成时间。

查看 `GET /v1/1cat/status` 的以下字段。调度器重建后计数重新开始。

| 字段 | 含义 |
|---|---|
| `kv.capacity_tokens` | 全部请求共享的 GPU KV 容量，已排除保留块 |
| `inference.prefill_yields` | 提示词尚未处理完时插入的解码轮数 |
| `model.speculative.cost_samples_by_k` | 按草稿宽度 1 到 15 排列的耗时样本数，后缀草稿轮次不计入。单次计时从派发到收齐同步回执，按整个批次计一次。掩码、缓存搬运和未发起同步的轮次不计入 |
| `model.speculative.cost_overrides` | 成本策略给出不同于接受率策略的宽度建议次数，含探测。实际调度还要检查上下文、KV 和状态槽 |

使用 `--no-spec-dynamic` 可固定投机宽度做回归对照。普通解码请求仍可与投机请求分组轮转。固定宽度基准无法反映在线混合负载的等待时间。

使用 `--spec-suffix`（`serve` 与 `bench`，默认关闭）可在一轮中所有请求都重复已有片段（自身上下文或近期输出）时，直接验证该片段的续写，跳过 DFlash2 起草。需要 `--dflash2-dir`、`--mtp-steps` 大于 0 和单机引擎。贪心输出不变；`top_k` 为 1 到 32 的采样输出分布不变，但固定种子可能得到不同文本。效果见 `/metrics` 的 `onecat_spec_suffix_*` 与 `onecat_spec_decode_rounds_by_k`，`width` 大于 `--mtp-steps` 的是宽后缀轮次。

### 生产安全参数

- `--api-key <SECRET>`：启用 `Authorization: Bearer` / `x-api-key` 鉴权（`/health`、`/ready`、`/metrics` 免鉴权）
- `--cors-allow-origin none`（或显式域名）：关闭默认 `*` CORS
- `--max-body-mb 32` / `--max-queue-depth 256` / `--request-timeout-s 600`：保护服务免受请求队列与内存耗尽
- 多模态媒体默认禁止本地 `file://` 读取与私网 SSRF（仅在受控目录下按需配置 `--allowed-local-media-path`）

### 上线前验收与基准测试

```bash
# Track A（关闭动态草稿宽度，固定 K 测真实 ms/round）
onecat bench --model /path/to/models/Qwen3.8-27B-QUASAR-NVFP4 --tp 4 --concurrency 1 --no-spec-dynamic

# 在线 HTTP 冒烟与基线回归验收
onecat verify --base-url http://127.0.0.1:18000 --model <served-name> --json-out verify.json
```
