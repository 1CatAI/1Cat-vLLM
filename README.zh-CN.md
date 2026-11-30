<!-- markdownlint-disable MD041 -->

<p align="center">
  <img src="./assets/1cat-llm-logo.png" alt="1Cat-LLM" width="360">
</p>

# 1Cat-LLM

[English](README.md) · **简体中文**

1Cat-LLM 是面向 NVIDIA Tesla V100（Volta / SM70）优化的 vLLM 分支，用于在 V100 上部署现代大模型。仓库和安装包沿用 `1Cat-vLLM` 名称。

## 加入微信交流群

添加微信 **`YM_isi`**，获取 1Cat-LLM 开源社区的最新入群邀请。[查看群二维码](docs/assets/wechat-group-qr-8-20261005.png)

## 安装 v1.5.4

**1Cat Studio 用户**可以在 Studio 中安装 **1.5.4** 运行时，再到模型配置里选用该版本。[获取 1Cat Studio](https://github.com/1CatAI/1cat-studio)

**Linux 命令行安装**需要 x86_64、CPython 3.12 和支持 CUDA 12.8 的 NVIDIA 驱动。准备好 `uv`、`curl` 和 `sha256sum` 后，在新目录中执行以下命令。

```bash
release=https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.4
wheel=1cat_vllm-1.5.4+cu128-cp312-cp312-linux_x86_64.whl
curl -fL -o "$wheel" "$release/1cat_vllm-1.5.4%2Bcu128-cp312-cp312-linux_x86_64.whl" &&
  curl -fsSL "$release/SHA256SUMS" -o SHA256SUMS &&
  sha256sum --ignore-missing -c SHA256SUMS &&
  uv venv --python 3.12 .venv &&
  source .venv/bin/activate &&
  uv pip install "./$wheel" &&
  vllm --version
```

启动 Qwen3.8-27B 或 Flash-Next 时，请使用发布说明里的对应命令。其中 Flash-Next 命令启用了下表实测的 MTP5 和 DCP2 配置。[v1.5.4 启动命令](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4#安装与启动) · [Docker 安装步骤（v1.5.3 构建包）](docs/technical-guide.zh-CN.md#docker-153)

## v1.5.4 性能总结

发布测试使用 **4 张 Tesla V100-SXM2 32 GB**，通过 NVLink 互联，采用 TP4，显存频率为 877 MHz，每卡功耗上限为 300 W。三组配置均使用 NVFP4 权重。下表的 HumanEval 和解码单步耗时均在温度 0 下实测。

| 配置 | HumanEval 单请求（tok/s） | HumanEval 4 并发总吞吐（tok/s） | 8K 上下文、8 并发（ms/解码步） | KV 缓存容量（token） |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B + DFlash2 | 541 | 828 | 41.4 | 1,634,112 |
| Qwen3.8-27B + MTP4 | 367 | 675 | 24.1 | 1,991,511 |
| Qwen3.8-Flash-Next + MTP5 | 337 | 452 | 32.4 | 1,536,844 |

Flash-Next 启用主机 KV 缓存、DCP2 和动态 MTP5 后，8K 上下文、8 并发的总吞吐由 **496 提升至 810 tok/s**，按每步实际生成的 token 数计算。发布报告中两组 27B 的 8K 吞吐则按 70% 草稿接受率估算。[完整测试报告](http://156.226.174.161:48152/1.5.4/) · [v1.5.4 发布说明](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4)

## 技术指南

<a id="gguf-support"></a>

[阅读技术指南](docs/technical-guide.zh-CN.md)，了解模型支持、[GGUF 量化](docs/technical-guide.zh-CN.md#gguf-support)、FlashAttention-V100 与 Split-D256、投机解码、历代性能数据、质量验证和源码构建。[许可证](LICENSE)
