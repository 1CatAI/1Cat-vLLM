// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — SM70 Short-Conv (Residual Static & Dynamic), Block AttnRes
// Stack Mix, and Loop Controller Pair-Norm / Blend-Norm Kernels.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory spills (lmem == 0), regs <= 128, CUDA-Graph safe.

#include "../common/sm70_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;

constexpr int kSconvThreads = 256;
constexpr int kAttnResThreads = 256;
constexpr int kAttnResWarps = kAttnResThreads / 32;
constexpr int kMaxAttnResSources = 64;

// ============================================================================
// 1. Static Short-Conv with Residual Identity + Output Scale (+ optional FP32
//    residual / addend fusion before FP16 store)
//
// Formula (matches v1.6.1 ops/sconv.py):
//   y = (sum_{k=0..W-1} w[c, k] * x[t - (W - 1) + k] + x[t]) * output_scale
//   if (residual) y += residual[t, c]
//   if (addend)   y += addend[t, c]
//   out[t, c] = fp16(y)
// ============================================================================

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_res_k4_decode_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    const half* __restrict__ residual, const half* __restrict__ addend,
    half* __restrict__ conv_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t channels, float output_scale) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (seq >= num_seqs || c >= channels) {
    return;
  }

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  if (q_end <= q_start) {
    return;
  }

  const int32_t slot = state_slots[seq];
  half* st =
      (slot >= 0)
          ? (conv_state +
             (static_cast<int64_t>(slot) * channels + c) * 3LL)
          : nullptr;

  const half* w_row = weight + static_cast<int64_t>(c) * 4LL;
  const float w0 = __half2float(w_row[0]);
  const float w1 = __half2float(w_row[1]);
  const float w2 = __half2float(w_row[2]);
  const float w3 = __half2float(w_row[3]);

  float s0 = (st != nullptr) ? __half2float(st[0]) : 0.0f;
  float s1 = (st != nullptr) ? __half2float(st[1]) : 0.0f;
  float s2 = (st != nullptr) ? __half2float(st[2]) : 0.0f;

  for (int32_t t = q_start; t < q_end; ++t) {
    const int64_t idx = static_cast<int64_t>(t) * channels + c;
    const float x = __half2float(input[idx]);
    float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    float y = (acc + x) * output_scale;
    if (residual != nullptr) {
      y += __half2float(residual[idx]);
    }
    if (addend != nullptr) {
      y += __half2float(addend[idx]);
    }
    output[idx] = __float2half_rn(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (out_state_slots != nullptr) {
      const int32_t oslot = out_state_slots[t];
      if (oslot >= 0) {
        half* ost =
            conv_state + (static_cast<int64_t>(oslot) * channels + c) * 3LL;
        ost[0] = __float2half_rn(s0);
        ost[1] = __float2half_rn(s1);
        ost[2] = __float2half_rn(s2);
      }
    }
  }

  if (out_state_slots == nullptr && st != nullptr) {
    st[0] = __float2half_rn(s0);
    st[1] = __float2half_rn(s1);
    st[2] = __float2half_rn(s2);
  }
}

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_res_k4_prefill_out_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    const half* __restrict__ residual, const half* __restrict__ addend,
    const half* __restrict__ conv_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_tokens, int32_t channels,
    float output_scale) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (tok >= num_tokens || c >= channels) {
    return;
  }

  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (query_start_loc[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t seq = lo;
  const int32_t q_start = query_start_loc[seq];
  const int32_t local_pos = tok - q_start;
  const int32_t slot = state_slots[seq];
  const half* st =
      (slot >= 0)
          ? (conv_state +
             (static_cast<int64_t>(slot) * channels + c) * 3LL)
          : nullptr;

  const auto load_tap = [&](int32_t lag) -> float {
    if (local_pos >= lag) {
      return __half2float(
          input[static_cast<int64_t>(tok - lag) * channels + c]);
    }
    if (st == nullptr) {
      return 0.0f;
    }
    const int32_t st_idx = 3 - (lag - local_pos);
    return __half2float(st[st_idx]);
  };

  const int64_t idx = static_cast<int64_t>(tok) * channels + c;
  const float x0 = __half2float(input[idx]);
  const float x1 = load_tap(1);
  const float x2 = load_tap(2);
  const float x3 = load_tap(3);

  const half* w_row = weight + static_cast<int64_t>(c) * 4LL;
  float acc = __half2float(w_row[0]) * x3 + __half2float(w_row[1]) * x2 +
              __half2float(w_row[2]) * x1 + __half2float(w_row[3]) * x0;
  float y = (acc + x0) * output_scale;
  if (residual != nullptr) {
    y += __half2float(residual[idx]);
  }
  if (addend != nullptr) {
    y += __half2float(addend[idx]);
  }
  output[idx] = __float2half_rn(y);
}

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_state_update_kernel(
    const half* __restrict__ input, half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t channels, int32_t state_len) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (seq >= num_seqs || c >= channels || state_len <= 0) {
    return;
  }

  const int32_t slot = state_slots[seq];
  if (slot < 0) {
    return;
  }
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  const int32_t q_len = q_end - q_start;
  if (q_len <= 0) {
    return;
  }

  half* st =
      conv_state +
      (static_cast<int64_t>(slot) * channels + c) * state_len;
  if (q_len >= state_len) {
    const int32_t base_t = q_end - state_len;
    for (int32_t s = 0; s < state_len; ++s) {
      st[s] = input[static_cast<int64_t>(base_t + s) * channels + c];
    }
  } else {
    const int32_t keep = state_len - q_len;
    for (int32_t s = 0; s < keep; ++s) {
      st[s] = st[s + q_len];
    }
    for (int32_t j = 0; j < q_len; ++j) {
      st[keep + j] = input[static_cast<int64_t>(q_start + j) * channels + c];
    }
  }
}

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_res_general_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    const half* __restrict__ residual, const half* __restrict__ addend,
    half* __restrict__ conv_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t channels, int32_t kernel_size,
    float output_scale) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (seq >= num_seqs || c >= channels) {
    return;
  }

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  const int32_t state_len = kernel_size - 1;
  const int32_t slot = state_slots[seq];
  half* st = (slot >= 0 && state_len > 0)
                 ? (conv_state +
                    (static_cast<int64_t>(slot) * channels + c) * state_len)
                 : nullptr;
  const half* w_row = weight + static_cast<int64_t>(c) * kernel_size;

  for (int32_t t = q_start; t < q_end; ++t) {
    const int64_t idx = static_cast<int64_t>(t) * channels + c;
    const float x = __half2float(input[idx]);
    float acc = 0.0f;
    for (int32_t k = 0; k < state_len; ++k) {
      const float sv = (st != nullptr) ? __half2float(st[k]) : 0.0f;
      acc += __half2float(w_row[k]) * sv;
    }
    acc += __half2float(w_row[state_len]) * x;
    float y = (acc + x) * output_scale;
    if (residual != nullptr) {
      y += __half2float(residual[idx]);
    }
    if (addend != nullptr) {
      y += __half2float(addend[idx]);
    }
    output[idx] = __float2half_rn(y);
    if (st != nullptr) {
      for (int32_t k = 0; k < state_len - 1; ++k) {
        st[k] = st[k + 1];
      }
      st[state_len - 1] = __float2half_rn(x);
    }
  }
}

// ============================================================================
// 2. Global Dynamic Short-Conv (newest tap first: l=0 -> x[t], l=1 -> x[t-1]...)
//
// Formula (matches v1.6.1 ops/sconv.py:20-23, 172-191):
//   y = (sum_{l=0..W-1} (static_w[l, c] + dyn[t, c / D, l]) * x[t - l] + x[t])
//       * rsqrt(2 * W + 1)
// ============================================================================

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_dyn_k4_decode_kernel(
    const half* __restrict__ input, const half* __restrict__ static_weight,
    const half* __restrict__ dyn_weight, half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_heads, int32_t head_dim, float output_scale) {
  const int32_t channels = num_heads * head_dim;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (seq >= num_seqs || c >= channels) {
    return;
  }

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  if (q_end <= q_start) {
    return;
  }

  const int32_t head = c / head_dim;
  const int32_t slot = state_slots[seq];
  half* st =
      (slot >= 0)
          ? (conv_state +
             (static_cast<int64_t>(slot) * channels + c) * 3LL)
          : nullptr;

  const float sw0 = __half2float(static_weight[0LL * channels + c]);
  const float sw1 = __half2float(static_weight[1LL * channels + c]);
  const float sw2 = __half2float(static_weight[2LL * channels + c]);
  const float sw3 = __half2float(static_weight[3LL * channels + c]);

  float s0 = (st != nullptr) ? __half2float(st[0]) : 0.0f;  // lag 3
  float s1 = (st != nullptr) ? __half2float(st[1]) : 0.0f;  // lag 2
  float s2 = (st != nullptr) ? __half2float(st[2]) : 0.0f;  // lag 1

  for (int32_t t = q_start; t < q_end; ++t) {
    const int64_t idx = static_cast<int64_t>(t) * channels + c;
    const float x = __half2float(input[idx]);
    const half* dyn =
        dyn_weight + (static_cast<int64_t>(t) * num_heads + head) * 4LL;
    const float acc = (sw0 + __half2float(dyn[0])) * x +
                      (sw1 + __half2float(dyn[1])) * s2 +
                      (sw2 + __half2float(dyn[2])) * s1 +
                      (sw3 + __half2float(dyn[3])) * s0;
    output[idx] = __float2half_rn((acc + x) * output_scale);
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (out_state_slots != nullptr) {
      const int32_t oslot = out_state_slots[t];
      if (oslot >= 0) {
        half* ost =
            conv_state + (static_cast<int64_t>(oslot) * channels + c) * 3LL;
        ost[0] = __float2half_rn(s0);
        ost[1] = __float2half_rn(s1);
        ost[2] = __float2half_rn(s2);
      }
    }
  }

  if (out_state_slots == nullptr && st != nullptr) {
    st[0] = __float2half_rn(s0);
    st[1] = __float2half_rn(s1);
    st[2] = __float2half_rn(s2);
  }
}

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_dyn_k4_prefill_out_kernel(
    const half* __restrict__ input, const half* __restrict__ static_weight,
    const half* __restrict__ dyn_weight, const half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_tokens, int32_t num_heads, int32_t head_dim,
    float output_scale) {
  const int32_t channels = num_heads * head_dim;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (tok >= num_tokens || c >= channels) {
    return;
  }

  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (query_start_loc[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t seq = lo;
  const int32_t q_start = query_start_loc[seq];
  const int32_t local_pos = tok - q_start;
  const int32_t head = c / head_dim;
  const int32_t slot = state_slots[seq];
  const half* st =
      (slot >= 0)
          ? (conv_state +
             (static_cast<int64_t>(slot) * channels + c) * 3LL)
          : nullptr;

  const auto load_tap = [&](int32_t lag) -> float {
    if (local_pos >= lag) {
      return __half2float(
          input[static_cast<int64_t>(tok - lag) * channels + c]);
    }
    if (st == nullptr) {
      return 0.0f;
    }
    const int32_t st_idx = 3 - (lag - local_pos);
    return __half2float(st[st_idx]);
  };

  const int64_t idx = static_cast<int64_t>(tok) * channels + c;
  const float x0 = __half2float(input[idx]);
  const float x1 = load_tap(1);
  const float x2 = load_tap(2);
  const float x3 = load_tap(3);

  const half* dyn =
      dyn_weight + (static_cast<int64_t>(tok) * num_heads + head) * 4LL;
  const float acc =
      (__half2float(static_weight[0LL * channels + c]) + __half2float(dyn[0])) *
          x0 +
      (__half2float(static_weight[1LL * channels + c]) + __half2float(dyn[1])) *
          x1 +
      (__half2float(static_weight[2LL * channels + c]) + __half2float(dyn[2])) *
          x2 +
      (__half2float(static_weight[3LL * channels + c]) + __half2float(dyn[3])) *
          x3;
  output[idx] = __float2half_rn((acc + x0) * output_scale);
}

__global__ __launch_bounds__(kSconvThreads, 2) void sconv_dyn_general_kernel(
    const half* __restrict__ input, const half* __restrict__ static_weight,
    const half* __restrict__ dyn_weight, half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_heads, int32_t head_dim, int32_t kernel_size,
    float output_scale) {
  const int32_t channels = num_heads * head_dim;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * kSconvThreads + threadIdx.x;
  if (seq >= num_seqs || c >= channels) {
    return;
  }

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  const int32_t state_len = kernel_size - 1;
  const int32_t head = c / head_dim;
  const int32_t slot = state_slots[seq];
  half* st = (slot >= 0 && state_len > 0)
                 ? (conv_state +
                    (static_cast<int64_t>(slot) * channels + c) * state_len)
                 : nullptr;

  for (int32_t t = q_start; t < q_end; ++t) {
    const int64_t idx = static_cast<int64_t>(t) * channels + c;
    const float x = __half2float(input[idx]);
    const half* dyn = dyn_weight +
                      (static_cast<int64_t>(t) * num_heads + head) *
                          kernel_size;
    float acc = (__half2float(static_weight[c]) + __half2float(dyn[0])) * x;
    for (int32_t l = 1; l < kernel_size; ++l) {
      const float sv =
          (st != nullptr) ? __half2float(st[state_len - l]) : 0.0f;
      const float sw =
          __half2float(static_weight[static_cast<int64_t>(l) * channels + c]);
      acc += (sw + __half2float(dyn[l])) * sv;
    }
    output[idx] = __float2half_rn((acc + x) * output_scale);
    if (st != nullptr) {
      for (int32_t k = 0; k < state_len - 1; ++k) {
        st[k] = st[k + 1];
      }
      st[state_len - 1] = __float2half_rn(x);
    }
  }
}

// ============================================================================
// 3. Block Attention-Residual Stack Mix (exact v1.6.1 ops/attn_res.py)
// ============================================================================

template <bool kApplyNorm, bool kNormalizeValues>
__global__ __launch_bounds__(kAttnResThreads, 2) void attn_res_stack_mix_kernel(
    const half* __restrict__ stack, const half* __restrict__ last,
    const half* __restrict__ addend, const float* __restrict__ queries_fp32,
    const half* __restrict__ norm_weight, void* __restrict__ output,
    int32_t num_tokens, int32_t num_stack, int32_t num_queries,
    int32_t hidden_size, int32_t stack_stride_tokens, float eps,
    float norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  if (q_idx >= num_queries || tok >= num_tokens) {
    return;
  }

  const int32_t total_src = num_stack + 1;
  __shared__ float s_logits[kMaxAttnResSources];
  __shared__ float s_inv_rms[kMaxAttnResSources];
  __shared__ float s_probs[kMaxAttnResSources];
  __shared__ float s_warp[kAttnResWarps];

  const float* q_row =
      queries_fp32 + static_cast<int64_t>(q_idx) * hidden_size;
  const int64_t row_off = static_cast<int64_t>(tok) * hidden_size;
  const int64_t stack_block_stride =
      static_cast<int64_t>(stack_stride_tokens) * hidden_size;
  const float inv_h = 1.0f / static_cast<float>(hidden_size);

  // Pass 1: per-source RMS and pre-scaled query dot product.
  for (int32_t n = 0; n < total_src; ++n) {
    float sum_sq = 0.0f;
    float dot = 0.0f;
    if (n < num_stack) {
      const half* src_row = stack + n * stack_block_stride + row_off;
      for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
        const float x = __half2float(src_row[d]);
        sum_sq = fmaf(x, x, sum_sq);
        dot = fmaf(q_row[d], x, dot);
      }
    } else {
      const half* last_row = last + row_off;
      const half* add_row = (addend != nullptr) ? (addend + row_off) : nullptr;
      for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
        float x = __half2float(last_row[d]);
        if (add_row != nullptr) {
          x += __half2float(add_row[d]);
        }
        sum_sq = fmaf(x, x, sum_sq);
        dot = fmaf(q_row[d], x, dot);
      }
    }
    const float total_sq = block_reduce_sum<kAttnResWarps>(sum_sq, s_warp);
    const float total_dot = block_reduce_sum<kAttnResWarps>(dot, s_warp);
    if (tid == 0) {
      const float rstd = rsqrtf(fmaf(total_sq, inv_h, eps));
      s_inv_rms[n] = rstd;
      s_logits[n] = total_dot * rstd;
    }
    __syncthreads();
  }

  // Exact FP32 softmax over the source blocks.
  if (tid == 0) {
    float max_l = -INFINITY;
    for (int32_t n = 0; n < total_src; ++n) {
      max_l = fmaxf(max_l, s_logits[n]);
    }
    float sum_p = 0.0f;
    for (int32_t n = 0; n < total_src; ++n) {
      const float p = expf(s_logits[n] - max_l);
      s_probs[n] = p;
      sum_p += p;
    }
    const float inv_sum = 1.0f / sum_p;
    for (int32_t n = 0; n < total_src; ++n) {
      float w = s_probs[n] * inv_sum;
      if constexpr (kNormalizeValues) {
        w *= s_inv_rms[n];
      }
      s_probs[n] = w;
    }
  }
  __syncthreads();

  const int64_t out_row_off =
      (static_cast<int64_t>(q_idx) * num_tokens + tok) * hidden_size;

  if constexpr (!kApplyNorm) {
    auto* out_f32 = static_cast<float*>(output) + out_row_off;
    for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
      float acc = 0.0f;
      for (int32_t n = 0; n < num_stack; ++n) {
        const float x =
            __half2float(stack[n * stack_block_stride + row_off + d]);
        acc = fmaf(s_probs[n], x, acc);
      }
      float x_last = __half2float(last[row_off + d]);
      if (addend != nullptr) {
        x_last += __half2float(addend[row_off + d]);
      }
      acc = fmaf(s_probs[num_stack], x_last, acc);
      out_f32[d] = acc;
    }
  } else {
    // Pass 2: RMS of the weighted sum.
    float out_sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
      float acc = 0.0f;
      for (int32_t n = 0; n < num_stack; ++n) {
        const float x =
            __half2float(stack[n * stack_block_stride + row_off + d]);
        acc = fmaf(s_probs[n], x, acc);
      }
      float x_last = __half2float(last[row_off + d]);
      if (addend != nullptr) {
        x_last += __half2float(addend[row_off + d]);
      }
      acc = fmaf(s_probs[num_stack], x_last, acc);
      out_sq = fmaf(acc, acc, out_sq);
    }
    const float total_out_sq = block_reduce_sum<kAttnResWarps>(out_sq, s_warp);
    const float out_rstd = rsqrtf(fmaf(total_out_sq, inv_h, norm_eps));

    // Pass 3: normalize and write FP16.
    const half* nw_row =
        norm_weight + static_cast<int64_t>(q_idx) * hidden_size;
    auto* out_f16 = static_cast<half*>(output) + out_row_off;
    for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
      float acc = 0.0f;
      for (int32_t n = 0; n < num_stack; ++n) {
        const float x =
            __half2float(stack[n * stack_block_stride + row_off + d]);
        acc = fmaf(s_probs[n], x, acc);
      }
      float x_last = __half2float(last[row_off + d]);
      if (addend != nullptr) {
        x_last += __half2float(addend[row_off + d]);
      }
      acc = fmaf(s_probs[num_stack], x_last, acc);
      out_f16[d] =
          __float2half_rn((acc * out_rstd) * __half2float(nw_row[d]));
    }
  }
}

// ============================================================================
// 4. Loop Controller Pair-RMSNorm & Unfused Tanh Blend + RMSNorm
// ============================================================================

__global__ __launch_bounds__(kAttnResThreads, 2) void loop_ctrl_pair_norm_kernel(
    const float* __restrict__ dest_fp32, const float* __restrict__ msg_fp32,
    half* __restrict__ out_fp16, int32_t num_streams, int32_t num_dest_streams,
    int32_t num_tokens, int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  if (s >= num_streams || tok >= num_tokens) {
    return;
  }

  __shared__ float s_warp[kAttnResWarps];
  const int32_t ds = (num_dest_streams == 1) ? 0 : s;
  const float* d_row =
      dest_fp32 + (static_cast<int64_t>(ds) * num_tokens + tok) * hidden_size;
  const float* m_row =
      msg_fp32 + (static_cast<int64_t>(s) * num_tokens + tok) * hidden_size;

  float d_sq = 0.0f;
  float m_sq = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
    const float dv = d_row[d];
    const float mv = m_row[d];
    d_sq += dv * dv;
    m_sq += mv * mv;
  }
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const float d_rstd =
      rsqrtf(block_reduce_sum<kAttnResWarps>(d_sq, s_warp) * inv_h + eps);
  const float m_rstd =
      rsqrtf(block_reduce_sum<kAttnResWarps>(m_sq, s_warp) * inv_h + eps);

  half* out_row =
      out_fp16 +
      (static_cast<int64_t>(s) * num_tokens + tok) * (2LL * hidden_size);
  for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
    out_row[d] = __float2half_rn(d_row[d] * d_rstd);
    out_row[hidden_size + d] = __float2half_rn(m_row[d] * m_rstd);
  }
}

__global__ __launch_bounds__(kAttnResThreads, 2) void loop_ctrl_blend_norm_kernel(
    const float* __restrict__ dest_fp32, const float* __restrict__ msg_fp32,
    const float* __restrict__ gain_forget_fp32,
    const half* __restrict__ norm_weight, half* __restrict__ out_fp16,
    int32_t num_streams, int32_t num_dest_streams, int32_t num_norm_streams,
    int32_t num_tokens, int32_t hidden_size, float norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  if (s >= num_streams || tok >= num_tokens) {
    return;
  }

  __shared__ float s_warp[kAttnResWarps];
  const int32_t ds = (num_dest_streams == 1) ? 0 : s;
  const int32_t ns = (num_norm_streams == 1) ? 0 : s;
  const int64_t row = static_cast<int64_t>(s) * num_tokens + tok;
  const float* d_row =
      dest_fp32 + (static_cast<int64_t>(ds) * num_tokens + tok) * hidden_size;
  const float* m_row = msg_fp32 + row * hidden_size;
  const float* gf_row = gain_forget_fp32 + row * (2LL * hidden_size);
  const half* nw_row = norm_weight + static_cast<int64_t>(ns) * hidden_size;

  // Pass 1: unfused blend RMS (matches v1.6.1 ops/loop.py enable_fp_fusion=False).
  float sum_sq = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
    const float gain = tanhf(gf_row[d]);
    const float forget = tanhf(gf_row[hidden_size + d]);
    const float x = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, forget), d_row[d]),
                              __fmul_rn(gain, m_row[d]));
    sum_sq += x * x;
  }
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const float rstd =
      rsqrtf(block_reduce_sum<kAttnResWarps>(sum_sq, s_warp) * inv_h +
             norm_eps);

  // Pass 2: normalize and write FP16.
  half* out_row = out_fp16 + row * hidden_size;
  for (int32_t d = tid; d < hidden_size; d += kAttnResThreads) {
    const float gain = tanhf(gf_row[d]);
    const float forget = tanhf(gf_row[hidden_size + d]);
    const float x = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, forget), d_row[d]),
                              __fmul_rn(gain, m_row[d]));
    const float y = (x * rstd) * __half2float(nw_row[d]);
    out_row[d] = __float2half_rn(y);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_sconv_residual_forward(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_sconv_residual_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->channels <= 0 ||
      desc->kernel_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_sconv_residual_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->conv_state == nullptr || desc->state_slots == nullptr ||
      desc->query_start_loc == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_residual_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_sconv_residual_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float scale =
      (desc->output_scale > 0.0f)
          ? desc->output_scale
          : (1.0f / std::sqrt(static_cast<float>(desc->kernel_size + 1)));

  const auto* in_h = static_cast<const half*>(desc->input);
  const auto* w_h = static_cast<const half*>(desc->weight);
  const auto* res_h = static_cast<const half*>(desc->residual);
  const auto* add_h = static_cast<const half*>(desc->addend);
  auto* st_h = static_cast<half*>(desc->conv_state);
  auto* out_h = static_cast<half*>(desc->output);
  const uint32_t c_blocks =
      static_cast<uint32_t>(ceil_div(desc->channels, kSconvThreads));

  if (desc->kernel_size == 4) {
    if (desc->num_tokens > desc->num_seqs && desc->input != desc->output) {
      const dim3 grid_out(static_cast<uint32_t>(desc->num_tokens), c_blocks);
      sconv_res_k4_prefill_out_kernel<<<grid_out, kSconvThreads, 0,
                                        cu_stream>>>(
          in_h, w_h, res_h, add_h, st_h, desc->state_slots,
          desc->query_start_loc, out_h, desc->num_seqs, desc->num_tokens,
          desc->channels, scale);
      OnecatStatus st =
          check_kernel_launch("sconv_res_k4_prefill_out_kernel");
      if (st != ONECAT_OK) {
        return st;
      }
      const dim3 grid_st(static_cast<uint32_t>(desc->num_seqs), c_blocks);
      sconv_state_update_kernel<<<grid_st, kSconvThreads, 0, cu_stream>>>(
          in_h, st_h, desc->state_slots, desc->query_start_loc, desc->num_seqs,
          desc->channels, 3);
      return check_kernel_launch("sconv_state_update_kernel(res)");
    }
    const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
    sconv_res_k4_decode_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
        in_h, w_h, res_h, add_h, st_h, desc->state_slots, nullptr,
        desc->query_start_loc, out_h, desc->num_seqs, desc->channels, scale);
    return check_kernel_launch("sconv_res_k4_decode_kernel");
  }

  const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
  sconv_res_general_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
      in_h, w_h, res_h, add_h, st_h, desc->state_slots, desc->query_start_loc,
      out_h, desc->num_seqs, desc->channels, desc->kernel_size, scale);
  return check_kernel_launch("sconv_res_general_kernel");
}

OnecatStatus onecat_sconv_residual_verify(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    const int32_t* out_state_slots, OnecatStream stream) {
  if (desc == nullptr || out_state_slots == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_residual_verify: null desc or out_state_slots");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->kernel_size != 4 || desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->channels <= 0) {
    onecat::detail::set_last_error(
        "onecat_sconv_residual_verify: requires kernel_size==4 and valid dims");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->conv_state == nullptr || desc->state_slots == nullptr ||
      desc->query_start_loc == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_residual_verify: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_sconv_residual_verify");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float scale =
      (desc->output_scale > 0.0f)
          ? desc->output_scale
          : (1.0f / std::sqrt(static_cast<float>(desc->kernel_size + 1)));
  const uint32_t c_blocks =
      static_cast<uint32_t>(ceil_div(desc->channels, kSconvThreads));
  const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
  sconv_res_k4_decode_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->weight),
      static_cast<const half*>(desc->residual),
      static_cast<const half*>(desc->addend),
      static_cast<half*>(desc->conv_state), desc->state_slots, out_state_slots,
      desc->query_start_loc, static_cast<half*>(desc->output), desc->num_seqs,
      desc->channels, scale);
  return check_kernel_launch("sconv_res_k4_verify_kernel");
}

OnecatStatus onecat_sconv_dynamic_forward(OnecatSession sess,
                                          const OnecatSconvDynamicDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_sconv_dynamic_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->num_heads <= 0 ||
      desc->head_dim <= 0 || desc->kernel_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_sconv_dynamic_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->input == nullptr || desc->static_weight == nullptr ||
      desc->dyn_weight == nullptr || desc->conv_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_dynamic_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_sconv_dynamic_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t channels = desc->num_heads * desc->head_dim;
  const float scale =
      (desc->output_scale > 0.0f)
          ? desc->output_scale
          : (1.0f / std::sqrt(static_cast<float>(2 * desc->kernel_size + 1)));

  const auto* in_h = static_cast<const half*>(desc->input);
  const auto* sw_h = static_cast<const half*>(desc->static_weight);
  const auto* dw_h = static_cast<const half*>(desc->dyn_weight);
  auto* st_h = static_cast<half*>(desc->conv_state);
  auto* out_h = static_cast<half*>(desc->output);
  const uint32_t c_blocks =
      static_cast<uint32_t>(ceil_div(channels, kSconvThreads));

  if (desc->kernel_size == 4) {
    if (desc->num_tokens > desc->num_seqs && desc->input != desc->output) {
      const dim3 grid_out(static_cast<uint32_t>(desc->num_tokens), c_blocks);
      sconv_dyn_k4_prefill_out_kernel<<<grid_out, kSconvThreads, 0,
                                        cu_stream>>>(
          in_h, sw_h, dw_h, st_h, desc->state_slots, desc->query_start_loc,
          out_h, desc->num_seqs, desc->num_tokens, desc->num_heads,
          desc->head_dim, scale);
      OnecatStatus st =
          check_kernel_launch("sconv_dyn_k4_prefill_out_kernel");
      if (st != ONECAT_OK) {
        return st;
      }
      const dim3 grid_st(static_cast<uint32_t>(desc->num_seqs), c_blocks);
      sconv_state_update_kernel<<<grid_st, kSconvThreads, 0, cu_stream>>>(
          in_h, st_h, desc->state_slots, desc->query_start_loc, desc->num_seqs,
          channels, 3);
      return check_kernel_launch("sconv_state_update_kernel(dyn)");
    }
    const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
    sconv_dyn_k4_decode_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
        in_h, sw_h, dw_h, st_h, desc->state_slots, nullptr,
        desc->query_start_loc, out_h, desc->num_seqs, desc->num_heads,
        desc->head_dim, scale);
    return check_kernel_launch("sconv_dyn_k4_decode_kernel");
  }

  const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
  sconv_dyn_general_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
      in_h, sw_h, dw_h, st_h, desc->state_slots, desc->query_start_loc, out_h,
      desc->num_seqs, desc->num_heads, desc->head_dim, desc->kernel_size,
      scale);
  return check_kernel_launch("sconv_dyn_general_kernel");
}

OnecatStatus onecat_sconv_dynamic_verify(OnecatSession sess,
                                         const OnecatSconvDynamicDesc* desc,
                                         const int32_t* out_state_slots,
                                         OnecatStream stream) {
  if (desc == nullptr || out_state_slots == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_dynamic_verify: null desc or out_state_slots");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->kernel_size != 4 || desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->num_heads <= 0 || desc->head_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_sconv_dynamic_verify: requires kernel_size==4 and valid dims");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->input == nullptr || desc->static_weight == nullptr ||
      desc->dyn_weight == nullptr || desc->conv_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sconv_dynamic_verify: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_sconv_dynamic_verify");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t channels = desc->num_heads * desc->head_dim;
  const float scale =
      (desc->output_scale > 0.0f)
          ? desc->output_scale
          : (1.0f / std::sqrt(static_cast<float>(2 * desc->kernel_size + 1)));
  const uint32_t c_blocks =
      static_cast<uint32_t>(ceil_div(channels, kSconvThreads));
  const dim3 grid(static_cast<uint32_t>(desc->num_seqs), c_blocks);
  sconv_dyn_k4_decode_kernel<<<grid, kSconvThreads, 0, cu_stream>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->static_weight),
      static_cast<const half*>(desc->dyn_weight),
      static_cast<half*>(desc->conv_state), desc->state_slots, out_state_slots,
      desc->query_start_loc, static_cast<half*>(desc->output), desc->num_seqs,
      desc->num_heads, desc->head_dim, scale);
  return check_kernel_launch("sconv_dyn_k4_verify_kernel");
}

OnecatStatus onecat_attn_res_stack_mix(const OnecatAttnResStackDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_res_stack_mix: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->num_queries == 0) {
    return ONECAT_OK;
  }
  if (desc->num_tokens < 0 || desc->num_stack < 0 ||
      desc->num_stack + 1 > kMaxAttnResSources || desc->num_queries < 0 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_res_stack_mix: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((desc->num_stack > 0 && desc->stack == nullptr) ||
      desc->last == nullptr || desc->queries_fp32 == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_res_stack_mix: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_res_stack_mix");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* stack_h = static_cast<const half*>(desc->stack);
  const auto* last_h = static_cast<const half*>(desc->last);
  const auto* add_h = static_cast<const half*>(desc->addend);
  const auto* nw_h = static_cast<const half*>(desc->norm_weight);
  const int32_t stride_tok =
      (desc->stack_stride_tokens > 0) ? desc->stack_stride_tokens
                                      : desc->num_tokens;
  const dim3 grid(static_cast<uint32_t>(desc->num_tokens),
                  static_cast<uint32_t>(desc->num_queries));

  if (nw_h != nullptr) {
    if (desc->normalize_values) {
      attn_res_stack_mix_kernel<true, true>
          <<<grid, kAttnResThreads, 0, cu_stream>>>(
              stack_h, last_h, add_h, desc->queries_fp32, nw_h, desc->output,
              desc->num_tokens, desc->num_stack, desc->num_queries,
              desc->hidden_size, stride_tok, desc->eps, desc->norm_eps);
    } else {
      attn_res_stack_mix_kernel<true, false>
          <<<grid, kAttnResThreads, 0, cu_stream>>>(
              stack_h, last_h, add_h, desc->queries_fp32, nw_h, desc->output,
              desc->num_tokens, desc->num_stack, desc->num_queries,
              desc->hidden_size, stride_tok, desc->eps, desc->norm_eps);
    }
  } else {
    if (desc->normalize_values) {
      attn_res_stack_mix_kernel<false, true>
          <<<grid, kAttnResThreads, 0, cu_stream>>>(
              stack_h, last_h, add_h, desc->queries_fp32, nullptr, desc->output,
              desc->num_tokens, desc->num_stack, desc->num_queries,
              desc->hidden_size, stride_tok, desc->eps, desc->norm_eps);
    } else {
      attn_res_stack_mix_kernel<false, false>
          <<<grid, kAttnResThreads, 0, cu_stream>>>(
              stack_h, last_h, add_h, desc->queries_fp32, nullptr, desc->output,
              desc->num_tokens, desc->num_stack, desc->num_queries,
              desc->hidden_size, stride_tok, desc->eps, desc->norm_eps);
    }
  }
  return check_kernel_launch("attn_res_stack_mix_kernel");
}

OnecatStatus onecat_loop_controller_pair_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_loop_controller_pair_norm: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_streams == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->dest_fp32 == nullptr || desc->msg_fp32 == nullptr ||
      desc->output_fp16 == nullptr || desc->num_streams < 0 ||
      desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      (desc->num_dest_streams != 1 &&
       desc->num_dest_streams != desc->num_streams)) {
    onecat::detail::set_last_error(
        "onecat_loop_controller_pair_norm: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_loop_controller_pair_norm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<uint32_t>(desc->num_tokens),
                  static_cast<uint32_t>(desc->num_streams));
  loop_ctrl_pair_norm_kernel<<<grid, kAttnResThreads, 0, cu_stream>>>(
      desc->dest_fp32, desc->msg_fp32, static_cast<half*>(desc->output_fp16),
      desc->num_streams, desc->num_dest_streams, desc->num_tokens,
      desc->hidden_size, desc->eps);
  return check_kernel_launch("loop_ctrl_pair_norm_kernel");
}

OnecatStatus onecat_loop_controller_blend_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_loop_controller_blend_norm: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_streams == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->dest_fp32 == nullptr || desc->msg_fp32 == nullptr ||
      desc->gain_forget_fp32 == nullptr || desc->norm_weight == nullptr ||
      desc->output_fp16 == nullptr || desc->num_streams < 0 ||
      desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      (desc->num_dest_streams != 1 &&
       desc->num_dest_streams != desc->num_streams) ||
      (desc->num_norm_streams != 1 &&
       desc->num_norm_streams != desc->num_streams)) {
    onecat::detail::set_last_error(
        "onecat_loop_controller_blend_norm: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_loop_controller_blend_norm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<uint32_t>(desc->num_tokens),
                  static_cast<uint32_t>(desc->num_streams));
  loop_ctrl_blend_norm_kernel<<<grid, kAttnResThreads, 0, cu_stream>>>(
      desc->dest_fp32, desc->msg_fp32, desc->gain_forget_fp32,
      static_cast<const half*>(desc->norm_weight),
      static_cast<half*>(desc->output_fp16), desc->num_streams,
      desc->num_dest_streams, desc->num_norm_streams, desc->num_tokens,
      desc->hidden_size, desc->norm_eps);
  return check_kernel_launch("loop_ctrl_blend_norm_kernel");
}

}  // extern "C"
