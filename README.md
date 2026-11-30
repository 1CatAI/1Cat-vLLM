<!-- markdownlint-disable MD041 -->

<p align="center">
  <img src="./assets/1cat-llm-logo.png" alt="1Cat-LLM" width="360">
</p>

# 1Cat-LLM

**English** · [简体中文](README.zh-CN.md)

1Cat-LLM is a vLLM fork for running modern language models on NVIDIA Tesla V100 (Volta / SM70). The repository and release packages still use the name `1Cat-vLLM`.

## Join the WeChat group

Add **`YM_isi`** on WeChat for a current invitation to the 1Cat-LLM open-source community. [Group QR code](docs/assets/wechat-group-qr-8-20261005.png)

## Install v1.5.4

**1Cat Studio** users can install the **1.5.4** runtime in Studio and select it in the model configuration. [Get 1Cat Studio](https://github.com/1CatAI/1cat-studio)

**Linux wheel** users need x86_64, CPython 3.12 and an NVIDIA driver compatible with CUDA 12.8. With `uv`, `curl` and `sha256sum` installed, run the following commands in a fresh directory.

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

Use the release launch commands for Qwen3.8-27B or Flash-Next. The Flash-Next command in the release enables the MTP5 and DCP2 configuration measured below. [v1.5.4 launch commands](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4#安装与启动) · [Docker instructions (v1.5.3 bundle)](docs/technical-guide.md#docker-153)

## v1.5.4 performance

The release benchmarks used **4 × Tesla V100-SXM2 32 GB** with NVLink and TP4, an 877 MHz memory clock and a 300 W limit per GPU. All three profiles use NVFP4 weights. The HumanEval and decode-step measurements below use temperature 0.

| Profile | HumanEval, 1 request (tok/s) | HumanEval, 4 requests total (tok/s) | 8K context, 8 requests (ms/decode step) | KV cache capacity (tokens) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B + DFlash2 | 541 | 828 | 41.4 | 1,634,112 |
| Qwen3.8-27B + MTP4 | 367 | 675 | 24.1 | 1,991,511 |
| Qwen3.8-Flash-Next + MTP5 | 337 | 452 | 32.4 | 1,536,844 |

With host KV, DCP2 and adaptive MTP5, Flash-Next went from **496 to 810 aggregate tok/s** at 8K with eight requests, using observed tokens per step. For the two 27B profiles, the release estimates 8K throughput at 70% draft acceptance. [Full benchmark report](http://156.226.174.161:48152/1.5.4/) · [v1.5.4 release notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4)

## Technical guide

<a id="gguf-support"></a>

The [technical guide](docs/technical-guide.md) covers supported models and [GGUF quantization](docs/technical-guide.md#gguf-support), FlashAttention-V100 and Split-D256, speculative decoding, historical benchmarks, quality checks and source builds. [License](LICENSE)
