# 1Cat-vLLM SM70 (Tesla V100) 零环境变量开箱部署指南

1Cat-vLLM 针对 NVIDIA Tesla V100（SM70，16GB / 32GB，NVLink SXM2 / PCIe）提供**零环境变量、默认即最优**的一键开箱部署体验，并与官方 **1Cat Studio** 深度协同（1+1 > 2）：

- **零环境变量自动预设**：自动识别 V100 显存规格（16G/32G）、互联拓扑（NVLink vs PCIe）、宿主机物理内存（严格排除 Swap 与 cgroup 上限）、驱动空载节能（≥580 自动 `CUDA_DISABLE_PERF_BOOST=1`）以及模型架构，自动开启最优算子、KV Cache 精度、`align` 前缀缓存、多卡 Spinloop 与并发吐字优先调度；**任何显式 CLI 参数或环境变量始终优先**。
- **启动前硬件准入防炸**：加载权重前 <1 秒完成卡数、真实可用显存、残留 GPU 进程（输出具体 PID 与 `kill` 建议）、物理内存与 cgroup 检查，放不下时立即给出清晰报错与修复命令。
- **内置 1Cat Studio 随行集成（方案 A）**：无需另造简陋 WebUI——当本机/环境中装有 `onecat-studio`（或设置了 `ONECAT_STUDIO_PATH`）时，`vllm serve` 启动完成后自动拉起官方 **`1Cat Studio`** 并**自动绑定当前运行中的模型实例**（免配置、免重复加载权重，打开 `/ui` 或 Studio 端口直接开聊、看实时 GPU 功耗/显存与 SM70 加速体检）；若已被 `1Cat Studio` 托管启动（`ONECAT_STUDIO_MANAGED=1`），自动跳过避免重复拉起。

---

## 一、推荐模型魔搭（ModelScope）下载直链

| 模型线 | 推荐权重 | 投机加速草稿模型 | 推荐配置 |
| --- | --- | --- | --- |
| **千问 4 主力 MoE（NVFP4）** | `Qwen4-35B-A3B-NVFP4` ([ModelScope 搜索](https://modelscope.cn/search?search=Qwen4-35B-A3B-NVFP4)) | `Qwen4-35B-A3B-DFlash2`（或免草稿内置 MTP4） | **4×V100-16GB** / 4×32GB（单卡 32GB 亦支持 TP1） |
| **千问 4 原生 FP8 MoE** | `Qwen4-35B-A3B-FP8` ([ModelScope 搜索](https://modelscope.cn/search?search=Qwen4-35B-A3B-FP8)) | `Qwen4-35B-A3B-DFlash2`（或免草稿内置 MTP4） | **4×V100-32GB**（权重约 12.4 GiB/卡，256K–1M 上下文） |
| **稠密长上下文旗舰** | `Qwen3.8-27B-NVFP4` ([ModelScope 搜索](https://modelscope.cn/search?search=Qwen3.8-27B-NVFP4)) | `incoai/Qwen3.8-27B-DFlash2` ([ModelScope](https://modelscope.cn/models/incoai/Qwen3.8-27B-DFlash2)) | 4×V100-32GB (或 2×32GB) |
| **稠密 FP8** | `Qwen3.8-27B-FP8` ([ModelScope 搜索](https://modelscope.cn/search?search=Qwen3.8-27B-FP8)) | `incoai/Qwen3.8-27B-DFlash2` | 4×V100-32GB |
| **大 MoE 旗舰** | `Qwen3.8-Flash-Next-NVFP4` ([ModelScope 搜索](https://modelscope.cn/search?search=Qwen3.8-Flash-Next-NVFP4)) | `Qwen3.8-Flash-Next-mtp` | 4×V100-32GB (或 4×16GB 紧凑档) |

---

## 二、零环境变量一键启动命令

无需任何 `export VLLM_SM70_*=...`，无需手写 13 项 `--kernel-config`：

### 1. Qwen4-35B-A3B-NVFP4 / FP8 + DFlash2-7（推荐 · 极限速度）

```bash
# NVFP4（4×16GB 与 4×32GB 均开箱即用；FP8 请将模型目录换为 Qwen4-35B-A3B-FP8，推荐 4×32GB）
vllm serve /path/to/Qwen4-35B-A3B-NVFP4 \
  --spec-model /path/to/Qwen4-35B-A3B-DFlash2 \
  -tp 4 \
  --trust-remote-code
```

> 自动生效：`--dtype half`、`--attention-backend FLASH_ATTN_V100`、`--kv-cache-dtype float16`、`--mamba-ssm-cache-dtype float32`、`--block-size 1024`、`--max-num-batched-tokens 8192`、`--max-num-seqs 8`、`--enable-prefix-caching` + `--partial-prefix-cache`、`--enable-auto-tool-choice`（`qwen3_coder`）、`--reasoning-parser qwen3`、多模态不限图数、`DFlash2 k=7 (block=8)` 概率采样、4×16GB 自动限幅 `131072` / 4×32GB 自动 `262144`、`SM70 HCX` + `Skinny NVFP4/FP8 MoE` 全套加速。
>
> 若不挂载外部 DFlash2 草稿模型，直接省略 `--spec-model` 即可自动启用权重内置的 **原生 MTP4**（4×32GB 默认开放 1M 上下文）：
>
> ```bash
> vllm serve /path/to/Qwen4-35B-A3B-FP8 -tp 4 --trust-remote-code
> ```

### 2. Qwen3.8-27B-NVFP4 + DFlash2（4×V100）

```bash
vllm serve /path/to/Qwen3.8-27B-NVFP4 \
  -tp 4 \
  --spec-model /path/to/Qwen3.8-27B-DFlash2
```

> 自动生效：`--dtype half`、`--attention-backend FLASH_ATTN_V100`、`--kv-cache-dtype int8_per_token_head`、`--enable-prefix-caching`、`--mamba-cache-mode align`、`--block-size 2048`、`--max-num-batched-tokens 4096`、`--reasoning-parser qwen3`、`DFlash2 k=7`、并发吐字优先相位分离与多卡 Spinloop。

### 3. Qwen3.8-Flash-Next-NVFP4 + MTP5（4×V100）

```bash
vllm serve /path/to/Qwen3.8-Flash-Next-NVFP4 \
  -tp 4 \
  --spec-model /path/to/Qwen3.8-Flash-Next-mtp
```

> 自动生效：`qsa_host_kv=True`（按宿主机真实物理内存自动分档）、`sm70_hcx` + `sharded HC`、`DCP=2`、`kv_cache_dtype=float16`、`mamba_ssm_cache_dtype=float32`、`align` 前缀缓存、`spawn` 多进程、`MTP k=5 greedy`。

### 4. 启动后访问入口

- **1Cat Studio 官方控制台（自动随行绑定）**：`http://127.0.0.1:8088`（或访问 `http://127.0.0.1:8000/ui` 自动 307 跳转）
- **OpenAI 兼容 API**：`http://127.0.0.1:8000/v1`
- **实时状态与硬件监控 JSON**：`GET http://127.0.0.1:8000/v1/1cat/status`
- **SM70 加速路径详情**：`GET http://127.0.0.1:8000/v1/sm70/acceleration`

---

## 三、常用可选开关（仅在需要覆盖默认行为时使用）

| 参数 / 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `--disable-studio` / `VLLM_1CAT_DISABLE_STUDIO=1` | 开启（检测到即随行拉起） | 关闭 `vllm serve` 自动附带拉起 1Cat Studio |
| `--studio-port <PORT>` | 自动（8088 起） | 指定随行 1Cat Studio 监听端口 |
| `ONECAT_STUDIO_PATH=/path/to/1cat-studio` | 自动探测 | 指定本地 1Cat Studio 源码/发行版目录 |
| `VLLM_SM70_AUTO_PROFILE=0` | `1` | 关闭零环境变量自动预设，恢复原生 vLLM 默认参数 |
| `VLLM_SM70_ADMISSION_MODE=warn\|off` | `enforce` | 启动前硬件准入模式（默认超限时立即报错拦截并给出修复命令） |

---

## 四、1Cat Studio × 1Cat-vLLM 双向协同（1+1 > 2）

1. **CLI 启动直达 Studio（`vllm serve` → `1Cat Studio`）**：直接跑 `vllm serve` 时自动发现并拉起 `1Cat Studio`，通过 `ONECAT_STUDIO_ATTACH_PORT` 自动绑定当前运行中的模型与 `/v1/1cat/status` 遥测，退出时同步优雅回收。
2. **Studio 托管拉起引擎（`1Cat Studio` → `1Cat-vLLM`）**：由 `1Cat Studio` 主动拉起引擎时自动注入 `ONECAT_STUDIO_MANAGED=1`，杜绝重复拉起；Studio 巡检运行时自动调用 `vllm.sm70_profiles.studio_capabilities()` 发现零环境变量能力，并通过 `/api/profiles/preflight` 调用 `preflight_estimate()` 在点击启动前 <100ms 预览显存与物理内存（排除 Swap）准入结果。
3. **统一实时遥测契约**：`GET /v1/1cat/status` 输出与 Studio 1:1 对齐的 `gpu_uuids`、`total_power_w`、60 秒预填充/吐字曲线与峰值、投机接受率/均长、KV/Prefix 命中率与加速体检，同时 100% 兼容 `GET /v1/sm70/acceleration`。

---

## 五、可直接复制给 AI 助手的标准部署规范指令

```text
请帮我部署 1Cat-vLLM（V100 SM70 专用优化版）并联动 1Cat Studio：
1. 先运行 nvidia-smi 与 free -h 确认 V100 卡数、单卡显存（16G/32G）及宿主机物理可用内存（不要计算 Swap），确认无残留占用显存的进程。
2. 禁止自行添加 VLLM_SM70_*、VLLM_USE_SPINLOOP_EXT 等内部环境变量，也不要手写冗长的 --kernel-config；1Cat-vLLM 默认参数即为 SM70 满血最优。
3. 使用最少参数启动服务，例如：
   vllm serve <模型目录> -tp <卡数> --host 0.0.0.0 --port 8000 --trust-remote-code [--spec-model <草稿模型目录>]
   （若本机已安装 1Cat Studio 或设置了 ONECAT_STUDIO_PATH，会自动拉起 1Cat Studio 并绑定当前模型；纯 API 部署可加 --disable-studio。）
4. 启动成功后检查日志中的 `1Cat-vLLM SM70 Ready` 摘要，并通过 `curl -s http://127.0.0.1:8000/v1/1cat/status` 确认 `acceleration.overall == "ok"` 与逐卡显存正常，然后把 OpenAI API 地址与 1Cat Studio 地址发给我。
```
