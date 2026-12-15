// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — SM70 Logit Softcap + Unpadded Vocab Tail Mask, Multi-Tap
// Mix-RMSNorm, and Recurrent (`rnn_hidden`) Markov Head Kernels.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory spills (lmem == 0), regs <= 128, CUDA-Graph safe.

#include "../common/sm70_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::argmax_is_better;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_argmax;

constexpr int kMixThreads = 256;
constexpr int kMixWarps = kMixThreads / 32;
constexpr int kMaxMarkovRank = 512;
constexpr int kVocabChunkThreads = 128;
constexpr int kVocabChunkRows = 256;

// ============================================================================
// 1. Logit Softcap + Unpadded Vocabulary Tail Masking (-inf)
// ============================================================================

template <bool kFp32>
__global__ __launch_bounds__(256, 2) void logit_softcap_mask_kernel(
    void* __restrict__ logits, int32_t num_rows, int32_t local_vocab_size,
    int32_t vocab_offset, int32_t unpadded_vocab_size, float softcap) {
  const int64_t total =
      static_cast<int64_t>(num_rows) * static_cast<int64_t>(local_vocab_size);
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t col = static_cast<int32_t>(idx % local_vocab_size);
    const int32_t global_id = vocab_offset + col;
    if (unpadded_vocab_size > 0 && global_id >= unpadded_vocab_size) {
      if constexpr (kFp32) {
        static_cast<float*>(logits)[idx] = -INFINITY;
      } else {
        // IEEE FP16 -Inf = 0xFC00
        static_cast<half*>(logits)[idx] = __ushort_as_half(0xFC00u);
      }
    } else if (softcap > 0.0f) {
      if constexpr (kFp32) {
        auto* p = static_cast<float*>(logits);
        p[idx] = tanhf(p[idx] * inv_cap) * softcap;
      } else {
        auto* p = static_cast<half*>(logits);
        const float v = __half2float(p[idx]);
        p[idx] = __float2half_rn(tanhf(v * inv_cap) * softcap);
      }
    }
  }
}

// ============================================================================
// 2. Multi-Tap FP32 Mix + RMSNorm (exact v1.6.1 ops/dspark.py:_mix_rmsnorm)
// ============================================================================

__global__ __launch_bounds__(kMixThreads, 2) void spec_mix_rmsnorm_kernel(
    const half* __restrict__ taps, const int32_t* __restrict__ row_indices,
    const float* __restrict__ alpha_fp32, const half* __restrict__ norm_weight,
    half* __restrict__ output, int32_t num_rows, int32_t num_taps,
    int32_t tap_stride_tokens, int32_t hidden_size, float eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = threadIdx.x;
  if (row >= num_rows) {
    return;
  }

  __shared__ float s_alpha[32];
  __shared__ float s_warp[kMixWarps];
  if (tid < num_taps && tid < 32) {
    s_alpha[tid] = alpha_fp32[tid];
  }
  __syncthreads();

  const int32_t src_tok = (row_indices != nullptr) ? row_indices[row] : row;
  const int64_t tap_stride =
      static_cast<int64_t>(tap_stride_tokens) * hidden_size;
  const int64_t src_off = static_cast<int64_t>(src_tok) * hidden_size;

  float sum_sq = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += kMixThreads) {
    float mixed = 0.0f;
    for (int32_t k = 0; k < num_taps; ++k) {
      mixed = fmaf(__half2float(taps[k * tap_stride + src_off + d]), s_alpha[k],
                   mixed);
    }
    sum_sq = fmaf(mixed, mixed, sum_sq);
  }
  const float inv_rms =
      rsqrtf(block_reduce_sum<kMixWarps>(sum_sq, s_warp) /
                 static_cast<float>(hidden_size) +
             eps);

  half* out_row = output + static_cast<int64_t>(row) * hidden_size;
  for (int32_t d = tid; d < hidden_size; d += kMixThreads) {
    float mixed = 0.0f;
    for (int32_t k = 0; k < num_taps; ++k) {
      mixed = fmaf(__half2float(taps[k * tap_stride + src_off + d]), s_alpha[k],
                   mixed);
    }
    out_row[d] = __float2half_rn(mixed * inv_rms * __half2float(norm_weight[d]));
  }
}

// ============================================================================
// 3. Recurrent (`rnn_hidden`) Markov Head Recurrence Step + Shard Vocab Argmax
// ============================================================================

__global__ __launch_bounds__(128, 2) void spec_markov_rnn_step_kernel(
    const float* __restrict__ ctx_fp32, const half* __restrict__ w_state_fp16,
    const half* __restrict__ markov_w1_fp16,
    const int32_t* __restrict__ prev_tokens,
    float* __restrict__ state_inout_fp32, half* __restrict__ latent_out_fp16,
    int32_t num_seqs, int32_t rank_dim) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = threadIdx.x;
  if (b >= num_seqs) {
    return;
  }

  __shared__ float s_xs[kMaxMarkovRank];
  __shared__ float s_xp[kMaxMarkovRank];

  const int32_t raw_prev = prev_tokens[b];
  const int32_t prev = (raw_prev < 0) ? 0 : raw_prev;
  float* st_row = state_inout_fp32 + static_cast<int64_t>(b) * rank_dim;
  const half* w1_row = markov_w1_fp16 + static_cast<int64_t>(prev) * rank_dim;
  for (int32_t j = tid; j < rank_dim; j += 128) {
    // Matches v1.6.1 dspark_markov.py:193: state enters rnn_proj rounded to FP16.
    s_xs[j] = __half2float(__float2half_rn(st_row[j]));
    s_xp[j] = __half2float(w1_row[j]);
  }
  __syncthreads();

  const int64_t row_w = 2LL * rank_dim;
  const float* ctx_row = ctx_fp32 + static_cast<int64_t>(b) * (3LL * rank_dim);
  half* lat_row = latent_out_fp16 + static_cast<int64_t>(b) * rank_dim;

  for (int32_t u = tid; u < rank_dim; u += 128) {
    const half* wg = w_state_fp16 + static_cast<int64_t>(u) * row_w;
    const half* wc = w_state_fp16 + static_cast<int64_t>(rank_dim + u) * row_w;
    const half* wo =
        w_state_fp16 + static_cast<int64_t>(2 * rank_dim + u) * row_w;

    float raw_g = ctx_row[u];
    float raw_c = ctx_row[rank_dim + u];
    float raw_o = ctx_row[2 * rank_dim + u];
    for (int32_t j = 0; j < rank_dim; ++j) {
      const float xs = s_xs[j];
      const float xp = s_xp[j];
      raw_g = fmaf(__half2float(wg[j]), xs,
                   fmaf(__half2float(wg[rank_dim + j]), xp, raw_g));
      raw_c = fmaf(__half2float(wc[j]), xs,
                   fmaf(__half2float(wc[rank_dim + j]), xp, raw_c));
      raw_o = fmaf(__half2float(wo[j]), xs,
                   fmaf(__half2float(wo[rank_dim + j]), xp, raw_o));
    }

    const float gate = sigmoid_f32(raw_g);
    const float new_state =
        gate * st_row[u] + (1.0f - gate) * tanhf(raw_c);
    st_row[u] = new_state;
    lat_row[u] = __float2half_rn(tanhf(raw_o));
  }
}

template <bool kBaseFp32>
__global__ __launch_bounds__(kVocabChunkThreads, 2) void spec_markov_vocab_chunk_kernel(
    const void* __restrict__ base_logits, const half* __restrict__ fold_weight,
    const float* __restrict__ fold_bias, const half* __restrict__ latent_fp16,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids,
    int32_t num_seqs, int32_t rank_dim, int32_t local_vocab_size,
    int32_t vocab_offset, int32_t num_valid, int32_t base_row_stride,
    int32_t num_chunks, float softcap) {
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (chunk >= num_chunks || b >= num_seqs) {
    return;
  }

  __shared__ float s_lat[kMaxMarkovRank];
  __shared__ float s_wval[4];
  __shared__ int32_t s_wid[4];

  const half* lat_row = latent_fp16 + static_cast<int64_t>(b) * rank_dim;
  for (int32_t j = tid; j < rank_dim; j += kVocabChunkThreads) {
    s_lat[j] = __half2float(lat_row[j]);
  }
  __syncthreads();

  float best_val = -INFINITY;
  int32_t best_id = -1;
  const int32_t v_base = chunk * kVocabChunkRows;
  const int64_t base_off = static_cast<int64_t>(b) * base_row_stride;
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  for (int32_t off = tid; off < kVocabChunkRows; off += kVocabChunkThreads) {
    const int32_t v = v_base + off;
    if (v < num_valid && v < local_vocab_size) {
      const half* fw = fold_weight + static_cast<int64_t>(v) * rank_dim;
      float bias = fold_bias[v];
      for (int32_t j = 0; j < rank_dim; ++j) {
        bias = fmaf(__half2float(fw[j]), s_lat[j], bias);
      }
      float base_v;
      if constexpr (kBaseFp32) {
        base_v = static_cast<const float*>(base_logits)[base_off + v];
      } else {
        base_v =
            __half2float(static_cast<const half*>(base_logits)[base_off + v]);
      }
      float val = base_v + bias;
      if (softcap > 0.0f) {
        val = tanhf(val * inv_cap) * softcap;
      }
      const int32_t gid = vocab_offset + v;
      if (argmax_is_better(val, gid, best_val, best_id)) {
        best_val = val;
        best_id = gid;
      }
    }
  }

  warp_reduce_argmax(best_val, best_id);
  if (lane == 0) {
    s_wval[warp] = best_val;
    s_wid[warp] = best_id;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 4) ? s_wval[lane] : -INFINITY;
    int32_t id = (lane < 4) ? s_wid[lane] : -1;
    warp_reduce_argmax(v, id);
    if (lane == 0) {
      const int64_t p_idx = static_cast<int64_t>(b) * num_chunks + chunk;
      part_vals[p_idx] = v;
      part_ids[p_idx] = id;
    }
  }
}

__global__ __launch_bounds__(128, 2) void spec_markov_vocab_reduce_kernel(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    float* __restrict__ out_max_vals, int32_t* __restrict__ out_max_ids,
    int32_t num_seqs, int32_t num_chunks) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (b >= num_seqs) {
    return;
  }

  __shared__ float s_wval[4];
  __shared__ int32_t s_wid[4];

  float best_val = -INFINITY;
  int32_t best_id = -1;
  const int64_t row = static_cast<int64_t>(b) * num_chunks;
  for (int32_t c = tid; c < num_chunks; c += 128) {
    const float v = part_vals[row + c];
    const int32_t id = part_ids[row + c];
    if (argmax_is_better(v, id, best_val, best_id)) {
      best_val = v;
      best_id = id;
    }
  }

  warp_reduce_argmax(best_val, best_id);
  if (lane == 0) {
    s_wval[warp] = best_val;
    s_wid[warp] = best_id;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 4) ? s_wval[lane] : -INFINITY;
    int32_t id = (lane < 4) ? s_wid[lane] : -1;
    warp_reduce_argmax(v, id);
    if (lane == 0) {
      out_max_vals[b] = v;
      out_max_ids[b] = (id < 0) ? 0 : id;
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_logit_softcap_mask_fp16(const OnecatLogitSoftcapDesc* desc,
                                            OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_logit_softcap_mask_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->local_vocab_size == 0) {
    return ONECAT_OK;
  }
  if (desc->logits == nullptr || desc->num_rows < 0 ||
      desc->local_vocab_size < 0) {
    onecat::detail::set_last_error(
        "onecat_logit_softcap_mask_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->softcap <= 0.0f && desc->unpadded_vocab_size <= 0) {
    return ONECAT_OK;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_logit_softcap_mask_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total = static_cast<int64_t>(desc->num_rows) *
                        static_cast<int64_t>(desc->local_vocab_size);
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<int64_t>(ceil_div<int64_t>(total, 256LL), 65535LL));
  if (desc->logits_fp32) {
    logit_softcap_mask_kernel<true><<<blocks, 256, 0, cu_stream>>>(
        desc->logits, desc->num_rows, desc->local_vocab_size,
        desc->vocab_offset, desc->unpadded_vocab_size, desc->softcap);
  } else {
    logit_softcap_mask_kernel<false><<<blocks, 256, 0, cu_stream>>>(
        desc->logits, desc->num_rows, desc->local_vocab_size,
        desc->vocab_offset, desc->unpadded_vocab_size, desc->softcap);
  }
  return check_kernel_launch("logit_softcap_mask_kernel");
}

OnecatStatus onecat_spec_mix_rmsnorm_fp16(const OnecatSpecMixRmsNormDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_mix_rmsnorm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) {
    return ONECAT_OK;
  }
  if (desc->taps == nullptr || desc->alpha_fp32 == nullptr ||
      desc->norm_weight == nullptr || desc->output == nullptr ||
      desc->num_rows < 0 || desc->num_taps <= 0 || desc->num_taps > 32 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_mix_rmsnorm_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_mix_rmsnorm_fp16");
  }
  const int32_t tap_stride =
      (desc->tap_stride_tokens > 0) ? desc->tap_stride_tokens : desc->num_rows;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_mix_rmsnorm_kernel<<<static_cast<uint32_t>(desc->num_rows), kMixThreads,
                            0, cu_stream>>>(
      static_cast<const half*>(desc->taps), desc->row_indices, desc->alpha_fp32,
      static_cast<const half*>(desc->norm_weight),
      static_cast<half*>(desc->output), desc->num_rows, desc->num_taps,
      tap_stride, desc->hidden_size, desc->eps);
  return check_kernel_launch("spec_mix_rmsnorm_kernel");
}

OnecatStatus onecat_spec_markov_rnn_step(const OnecatSpecRnnMarkovDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_markov_rnn_step: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0) {
    return ONECAT_OK;
  }
  if (desc->ctx_fp32 == nullptr || desc->w_state_fp16 == nullptr ||
      desc->markov_w1_fp16 == nullptr || desc->prev_tokens == nullptr ||
      desc->state_inout_fp32 == nullptr || desc->latent_out_fp16 == nullptr ||
      desc->num_seqs < 0 || desc->rank_dim <= 0 ||
      desc->rank_dim > kMaxMarkovRank) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_rnn_step: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_markov_rnn_step");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_markov_rnn_step_kernel<<<static_cast<uint32_t>(desc->num_seqs), 128, 0,
                                cu_stream>>>(
      desc->ctx_fp32, static_cast<const half*>(desc->w_state_fp16),
      static_cast<const half*>(desc->markov_w1_fp16), desc->prev_tokens,
      desc->state_inout_fp32, static_cast<half*>(desc->latent_out_fp16),
      desc->num_seqs, desc->rank_dim);
  return check_kernel_launch("spec_markov_rnn_step_kernel");
}

OnecatStatus onecat_spec_markov_vocab_argmax(
    const OnecatSpecRnnMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_vocab_argmax: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0) {
    return ONECAT_OK;
  }
  if (desc->base_logits == nullptr || desc->fold_weight_fp16 == nullptr ||
      desc->fold_bias_fp32 == nullptr || desc->latent_out_fp16 == nullptr ||
      desc->out_max_vals == nullptr || desc->out_max_ids == nullptr ||
      desc->num_seqs < 0 || desc->rank_dim <= 0 ||
      desc->rank_dim > kMaxMarkovRank || desc->local_vocab_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_vocab_argmax: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t num_valid = desc->local_vocab_size;
  if (desc->unpadded_vocab_size > 0) {
    const int32_t rem = desc->unpadded_vocab_size - desc->vocab_offset;
    num_valid = (rem <= 0) ? 0 : std::min<int32_t>(num_valid, rem);
  }
  const int32_t num_chunks =
      std::max<int32_t>(1, ceil_div(desc->local_vocab_size, kVocabChunkRows));
  const size_t val_bytes = align_up_size(
      static_cast<size_t>(desc->num_seqs) * num_chunks * sizeof(float), 256u);
  const size_t id_bytes = align_up_size(
      static_cast<size_t>(desc->num_seqs) * num_chunks * sizeof(int32_t), 256u);
  if (desc->workspace == nullptr ||
      desc->workspace_bytes < val_bytes + id_bytes) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_vocab_argmax: workspace too small");
    return ONECAT_ERR_OOM;
  }

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* part_vals = reinterpret_cast<float*>(ws);
  auto* part_ids = reinterpret_cast<int32_t*>(ws + val_bytes);
  const int32_t stride = (desc->base_row_stride > 0) ? desc->base_row_stride
                                                     : desc->local_vocab_size;
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_markov_vocab_argmax");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<uint32_t>(num_chunks),
                  static_cast<uint32_t>(desc->num_seqs));

  if (desc->base_logits_fp32) {
    spec_markov_vocab_chunk_kernel<true>
        <<<grid, kVocabChunkThreads, 0, cu_stream>>>(
            desc->base_logits, static_cast<const half*>(desc->fold_weight_fp16),
            desc->fold_bias_fp32,
            static_cast<const half*>(desc->latent_out_fp16), part_vals,
            part_ids, desc->num_seqs, desc->rank_dim, desc->local_vocab_size,
            desc->vocab_offset, num_valid, stride, num_chunks, desc->softcap);
  } else {
    spec_markov_vocab_chunk_kernel<false>
        <<<grid, kVocabChunkThreads, 0, cu_stream>>>(
            desc->base_logits, static_cast<const half*>(desc->fold_weight_fp16),
            desc->fold_bias_fp32,
            static_cast<const half*>(desc->latent_out_fp16), part_vals,
            part_ids, desc->num_seqs, desc->rank_dim, desc->local_vocab_size,
            desc->vocab_offset, num_valid, stride, num_chunks, desc->softcap);
  }
  OnecatStatus st = check_kernel_launch("spec_markov_vocab_chunk_kernel");
  if (st != ONECAT_OK) {
    return st;
  }

  spec_markov_vocab_reduce_kernel<<<static_cast<uint32_t>(desc->num_seqs), 128,
                                    0, cu_stream>>>(
      part_vals, part_ids, desc->out_max_vals, desc->out_max_ids,
      desc->num_seqs, num_chunks);
  return check_kernel_launch("spec_markov_vocab_reduce_kernel");
}

}  // extern "C"
