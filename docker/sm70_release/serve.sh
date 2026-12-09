#!/bin/bash
# Serves a release model on V100 (SM70) with 1Cat-vLLM 1.6.1 production presets.
#   MODEL=qwen4-35b          Qwen4-35B-A3B-NVFP4 + native MTP4 (zero-config, 4x16GB / 4x32GB / TP1-4)
#   MODEL=qwen4-35b-dflash2  Qwen4-35B-A3B-NVFP4 + DFlash2-7 (block=8, ultra-low latency)
#   MODEL=qwen4-35b-fp8      Qwen4-35B-A3B-FP8 + DFlash2-7 (or native MTP4 if draft dir absent)
#   MODEL=27b                Qwen3.8-27B NVFP4 (QUASAR / DaisyRose) + DFlash2-7
#   MODEL=27b-mtp            Qwen3.8-27B NVFP4 + native MTP4 (no draft dir needed)
#   MODEL=flashnext          Qwen3.8-Flash-Next NVFP4 + DCP=2 + MTP5 (Adaptive EntMTP), Host-KV
#   MODEL=inkling2           Inkling-2-Mini (Loop architecture) + DSpark7, 256K
# Model directories live under MODEL_DIR. EXTRA_ARGS is appended to the command line.
set -euo pipefail

MODEL=${MODEL:-qwen4-35b}
MODEL_DIR=${MODEL_DIR:-/models}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-4}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
CACHE_DIR=${CACHE_DIR:-/cache}

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export VLLM_CACHE_ROOT=$CACHE_DIR/vllm TORCHINDUCTOR_CACHE_DIR=$CACHE_DIR/inductor TRITON_CACHE_DIR=$CACHE_DIR/triton TORCH_EXTENSIONS_DIR=$CACHE_DIR/extensions
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

thinking_on='{"enable_thinking":true}'
thinking_off='{"enable_thinking":false}'

args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --dtype half
  --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens 4096 --max-num-seqs "$MAX_NUM_SEQS"
  --attention-backend FLASH_ATTN_V100 --enable-prefix-caching --partial-prefix-cache
  --block-size 2048 --mamba-block-size 2048 --mixed-prefill-step-latency-ms 0
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --reasoning-parser qwen3 --trust-remote-code --seed 0)
[ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")

draft=""
case "$MODEL" in
  qwen4-35b)
    target=$MODEL_DIR/Qwen4-35B-A3B-NVFP4
    args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B-NVFP4}"
      --max-num-seqs "$MAX_NUM_SEQS"
      --trust-remote-code --disable-studio)
    [ -n "${QWEN4_MAX_MODEL_LEN:-}" ] && args+=(--max-model-len "$QWEN4_MAX_MODEL_LEN")
    [ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
    ;;
  qwen4-35b-dflash2)
    target=$MODEL_DIR/Qwen4-35B-A3B-NVFP4
    draft=$MODEL_DIR/Qwen4-35B-A3B-DFlash2
    args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B-NVFP4}"
      --spec-model "$draft"
      --max-num-seqs "$MAX_NUM_SEQS"
      --trust-remote-code --disable-studio)
    [ -n "${QWEN4_MAX_MODEL_LEN:-}" ] && args+=(--max-model-len "$QWEN4_MAX_MODEL_LEN")
    [ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
    ;;
  qwen4-35b-fp8)
    target=$MODEL_DIR/Qwen4-35B-A3B-FP8
    args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
      --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B-FP8}"
      --max-num-seqs "$MAX_NUM_SEQS"
      --trust-remote-code --disable-studio)
    if [ -d "$MODEL_DIR/Qwen4-35B-A3B-DFlash2" ]; then
      draft=$MODEL_DIR/Qwen4-35B-A3B-DFlash2
      args+=(--spec-model "$draft")
    fi
    [ -n "${QWEN4_MAX_MODEL_LEN:-}" ] && args+=(--max-model-len "$QWEN4_MAX_MODEL_LEN")
    [ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
    ;;
  27b)
    target=$MODEL_DIR/Qwen3.8-27B-NVFP4
    draft=$MODEL_DIR/Qwen3.8-27B-DFlash2
    args+=(--served-model-name "${SERVED_MODEL_NAME:-qwen3.8-27b-dflash2}"
      --kv-cache-dtype int8_per_token_head --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.83}"
      --mamba-cache-mode align --prefix-cache-retention-interval 8192
      --limit-mm-per-prompt '{"video": 0}'
      --default-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS:-$thinking_off}"
      --speculative-config "{\"method\": \"dflash\", \"model\": \"$draft\", \"revision\": \"dedf8df68adfb1afeaf7b7480c0a0243108177b4\", \"num_speculative_tokens\": 7, \"kv_cache_dtype\": \"auto\", \"attention_backend\": \"FLASH_ATTN_V100\", \"draft_sample_method\": \"probabilistic\", \"enforce_eager\": false}")
    ;;
  27b-mtp)
    target=$MODEL_DIR/Qwen3.8-27B-NVFP4
    args+=(--served-model-name "${SERVED_MODEL_NAME:-qwen3.8-27b-mtp}"
      --kv-cache-dtype int8_per_token_head --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.83}"
      --mamba-cache-mode align --prefix-cache-retention-interval 8192
      --limit-mm-per-prompt '{"video": 0, "audio": 0}'
      --default-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS:-$thinking_off}"
      --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}')
    ;;
  flashnext)
    target=$MODEL_DIR/Qwen3.8-Flash-Next-NVFP4
    # Separate MTP dir is optional: NVIDIA/RadixArk checkpoints bundle mtp.* (#1648).
    spec_draft_arg=""
    if [ -d "$MODEL_DIR/Qwen3.8-Flash-Next-mtp" ]; then
      draft=$MODEL_DIR/Qwen3.8-Flash-Next-mtp
      spec_draft_arg=", \"model\": \"$draft\""
    fi
    args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --dtype half
      --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}" --max-num-seqs "$MAX_NUM_SEQS"
      --attention-backend FLASH_ATTN_V100 --enable-prefix-caching --partial-prefix-cache
      --block-size 2048 --mamba-block-size 2048 --mixed-prefill-step-latency-ms 0
      --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --reasoning-parser qwen3 --trust-remote-code --seed 0
      --served-model-name "${SERVED_MODEL_NAME:-qwen3.8-flash-next-nvfp4}"
      --decode-context-parallel-size 2
      --kv-cache-dtype float16 --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.89}"
      --mamba-cache-mode align
      --limit-mm-per-prompt '{"video": 0, "audio": 0}' --mamba-ssm-cache-dtype float32
      --default-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS:-$thinking_off}"
      --kernel-config '{"sm70_hcx": true, "sm70_qsa_prep": true, "sm70_hcx_local_schedule": true, "hc_weight_storage": "sharded", "qsa_host_kv": true, "qsa_host_kv_dtype": "int8_per_token_head", "qsa_host_kv_draft_dtype": "int8_per_token_head", "qsa_host_kv_hot_dtype": "int8_per_token_head", "qsa_host_kv_hot_tokens": 262144, "qsa_host_kv_draft_hot_tokens": 65536, "qsa_host_kv_prefill_stage_tokens": 262144, "qsa_host_kv_trim_warmup_cache": true, "qsa_host_kv_state_blocks": 176, "qsa_host_kv_history_blocks": 768}'
      --speculative-config "{\"method\": \"mtp\"${spec_draft_arg}, \"num_speculative_tokens\": 5, \"draft_sample_method\": \"greedy\"}")
    [ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
    ;;
  inkling2)
    target=$MODEL_DIR/Inkling-2-Mini
    args=(--host "$HOST" --port "$PORT" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --dtype half
      --served-model-name "${SERVED_MODEL_NAME:-inkling-2-mini}"
      --kv-cache-dtype float16 --max-model-len "$MAX_MODEL_LEN"
      --max-num-batched-tokens 2048 --max-num-seqs "$MAX_NUM_SEQS"
      --enable-prefix-caching --enable-prompt-tokens-details
      --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
      --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
      --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
      --trust-remote-code --seed 0)
    [ -n "${VLLM_API_KEY:-}" ] && args+=(--api-key "$VLLM_API_KEY")
    ;;
  *)
    echo "Unknown MODEL=$MODEL (use qwen4-35b, qwen4-35b-dflash2, qwen4-35b-fp8, 27b, 27b-mtp, flashnext, or inkling2)" >&2
    exit 2
    ;;
esac

for path in "$target" ${draft:+"$draft"}; do
  [ -d "$path" ] || { echo "Model directory not found: $path" >&2; exit 3; }
done

# shellcheck disable=SC2086
exec python -m vllm.entrypoints.cli.main serve "$target" "${args[@]}" ${EXTRA_ARGS:-} "$@"
