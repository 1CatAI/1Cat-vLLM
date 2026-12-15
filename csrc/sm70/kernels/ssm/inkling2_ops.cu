// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM: Inkling-2 AOT SM70 Short-Conv1D & AttnRes Blend.
// Eliminates all runtime torch.utils.cpp_extension / Triton JIT from
// vllm/models/inkling2/sm70/ops/{sconv.py, conv_mix2.py, attn_res.py,
// blend_fused.py}.
//
// Implements:
//   1. onecat_sconv_forward:
//      Causal 1D depthwise short-convolution with persistent per-sequence
//      `conv_state[max_slots, channels, kernel_size - 1]` ring buffer, optional
//      bias & SiLU. Guarantees bit-exact equivalence between multi-token
//      prefill and step-by-step 1-token sequential decode.
//   2. onecat_attn_res_blend_fp16:
//      Vectorized FP32-accumulated residual blend on `[num_tokens,
//      hidden_size]` FP16 tensors: `out = fp16(alpha * cur + (1.0f - alpha) *
//      prev)`.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "../common/sm70_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::silu_f32;

// Exact K=4 causal dot in fixed oldest-to-newest fmaf order (guarantees
// bit-exact equivalence between parallel prefill and 1-token decode!).
__device__ __forceinline__ float sconv_dot4_ordered(
    float t0, float t1, float t2, float t3, float w0, float w1, float w2,
    float w3, float bias, bool apply_silu) {
  float acc = bias;
  acc = fmaf(t0, w0, acc);
  acc = fmaf(t1, w1, acc);
  acc = fmaf(t2, w2, acc);
  acc = fmaf(t3, w3, acc);
  if (apply_silu) {
    acc = silu_f32(acc);
  }
  return acc;
}

// ============================================================================
// 1A. Specialized K == 4 Sequential-in-T Causal Short-Conv1D (Decode / Short
// Prefill) Keeps the 3-tap rolling window in 3 FP16 scalar registers (zero lmem
// spill, safe even when input == output in-place!).
// ============================================================================

__global__ __launch_bounds__(256, 4) void sconv_k4_seq_kernel(
    const __half* __restrict__ input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t channels, bool apply_silu) {
  const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (c >= channels) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (slot < 0 || eos <= bos) {
    return;
  }

  // Load weight[c, 0..3] (8 bytes = uint2 when 8-byte aligned).
  const __half* w_ptr = weight + static_cast<int64_t>(c) * 4;
  const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(w_ptr));
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w_u2.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w_u2.y));
  const float b = (bias != nullptr) ? __half2float(__ldg(bias + c)) : 0.0f;

  // Load initial 3-tap state window [oldest, mid, newest].
  __half* st_ptr = conv_state + (static_cast<int64_t>(slot) * channels + c) * 3;
  __half h0 = st_ptr[0];
  __half h1 = st_ptr[1];
  __half h2 = st_ptr[2];

  for (int32_t tok = bos; tok < eos; ++tok) {
    const int64_t off = static_cast<int64_t>(tok) * channels + c;
    const __half x_h = __ldg(input + off);
    const float y = sconv_dot4_ordered(
        __half2float(h0), __half2float(h1), __half2float(h2), __half2float(x_h),
        w01.x, w01.y, w23.x, w23.y, b, apply_silu);
    output[off] = __float2half_rn(y);
    h0 = h1;
    h1 = h2;
    h2 = x_h;
  }

  st_ptr[0] = h0;
  st_ptr[1] = h1;
  st_ptr[2] = h2;
}

// ============================================================================
// 1B. Specialized K == 4 Parallel-in-T Prefill Output Kernel + State Update
// Saturates all 80 V100 SMs on long prefills while remaining 100% bit-exact
// with sconv_k4_seq_kernel (same FP16 taps, same oldest-to-newest fmaf order).
// ============================================================================

__global__ __launch_bounds__(256, 4) void sconv_k4_prefill_out_kernel(
    const __half* __restrict__ input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, const __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_seqs, int32_t num_tokens, int32_t channels, bool apply_silu) {
  const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (c >= channels || tok >= num_tokens) {
    return;
  }

  // Binary search query_start_loc to find owning sequence `seq` (O(log S)).
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = (lo + hi + 1) >> 1;
    if (__ldg(query_start_loc + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t seq = lo;
  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0 || tok < bos || tok >= eos) {
    return;
  }

  const int32_t local_t = tok - bos;
  const __half* st_ptr =
      conv_state + (static_cast<int64_t>(slot) * channels + c) * 3;

  const __half h0 =
      (local_t >= 3)
          ? __ldg(input + static_cast<int64_t>(tok - 3) * channels + c)
          : __ldg(st_ptr + local_t);
  const __half h1 =
      (local_t >= 2)
          ? __ldg(input + static_cast<int64_t>(tok - 2) * channels + c)
          : __ldg(st_ptr + local_t + 1);
  const __half h2 =
      (local_t >= 1)
          ? __ldg(input + static_cast<int64_t>(tok - 1) * channels + c)
          : __ldg(st_ptr + 2);
  const __half h3 = __ldg(input + static_cast<int64_t>(tok) * channels + c);

  const uint2 w_u2 = __ldg(
      reinterpret_cast<const uint2*>(weight + static_cast<int64_t>(c) * 4));
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w_u2.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w_u2.y));
  const float b = (bias != nullptr) ? __half2float(__ldg(bias + c)) : 0.0f;

  const float y = sconv_dot4_ordered(__half2float(h0), __half2float(h1),
                                     __half2float(h2), __half2float(h3), w01.x,
                                     w01.y, w23.x, w23.y, b, apply_silu);
  output[static_cast<int64_t>(tok) * channels + c] = __float2half_rn(y);
}

__global__ __launch_bounds__(256, 4) void sconv_k4_prefill_state_kernel(
    const __half* __restrict__ input, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t channels) {
  const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (c >= channels) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (slot < 0 || seq_len <= 0) {
    return;
  }

  __half* st_ptr = conv_state + (static_cast<int64_t>(slot) * channels + c) * 3;
  const __half old1 = st_ptr[1];
  const __half old2 = st_ptr[2];

  const __half n0 =
      (seq_len >= 3)
          ? __ldg(input + static_cast<int64_t>(eos - 3) * channels + c)
          : ((seq_len == 2) ? old2 : old1);
  const __half n1 =
      (seq_len >= 2)
          ? __ldg(input + static_cast<int64_t>(eos - 2) * channels + c)
          : old2;
  const __half n2 = __ldg(input + static_cast<int64_t>(eos - 1) * channels + c);

  st_ptr[0] = n0;
  st_ptr[1] = n1;
  st_ptr[2] = n2;
}

// ============================================================================
// 1C. General Causal Short-Conv1D (Arbitrary kernel_size >= 1, Zero Lmem Spill)
// Reads/writes rolling state directly in global conv_state (or input for
// earlier tokens in the same sequence) with zero local-memory arrays!
// ============================================================================

__global__ __launch_bounds__(256, 4) void sconv_general_seq_kernel(
    const __half* __restrict__ input, const __half* __restrict__ weight,
    const __half* __restrict__ bias, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t channels, int32_t kernel_size, bool apply_silu) {
  const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (c >= channels) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (slot < 0 || eos <= bos) {
    return;
  }

  const int32_t state_len = kernel_size - 1;
  const __half* w_ptr = weight + static_cast<int64_t>(c) * kernel_size;
  const float b = (bias != nullptr) ? __half2float(__ldg(bias + c)) : 0.0f;
  __half* st_ptr =
      (state_len > 0)
          ? (conv_state +
             (static_cast<int64_t>(slot) * channels + c) * state_len)
          : nullptr;

  for (int32_t tok = bos; tok < eos; ++tok) {
    const int64_t off = static_cast<int64_t>(tok) * channels + c;
    const __half x_h = __ldg(input + off);
    float acc = b;
    for (int32_t j = 0; j < state_len; ++j) {
      acc = fmaf(__half2float(st_ptr[j]), __half2float(__ldg(w_ptr + j)), acc);
    }
    acc = fmaf(__half2float(x_h), __half2float(__ldg(w_ptr + state_len)), acc);
    if (apply_silu) {
      acc = silu_f32(acc);
    }
    output[off] = __float2half_rn(acc);

    if (state_len > 0) {
      for (int32_t j = 0; j < state_len - 1; ++j) {
        st_ptr[j] = st_ptr[j + 1];
      }
      st_ptr[state_len - 1] = x_h;
    }
  }
}

// ============================================================================
// 2. Inkling-2 Attention-Residual Blend (Vectorized uint4 + Scalar Tail)
//    out[t, d] = fp16(alpha[t, d] * cur[t, d] + (1.0f - alpha[t, d]) * prev[t,
//    d])
// ============================================================================

__device__ __forceinline__ half2 blend_h2_f32(half2 prev_h2, half2 cur_h2,
                                              half2 alpha_h2) {
  const float2 p = __half22float2(prev_h2);
  const float2 c = __half22float2(cur_h2);
  const float2 a = __half22float2(alpha_h2);
  const float y0 = fmaf(a.x, c.x, (1.0f - a.x) * p.x);
  const float y1 = fmaf(a.y, c.y, (1.0f - a.y) * p.y);
  return __floats2half2_rn(y0, y1);
}

__global__ __launch_bounds__(256, 4) void attn_res_blend_vec8_fp16_kernel(
    const uint4* __restrict__ prev, const uint4* __restrict__ cur,
    const uint4* __restrict__ alpha, uint4* __restrict__ out,
    int64_t num_vec8) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vec8; i += stride) {
    const uint4 pv = __ldg(prev + i);
    const uint4 cv = __ldg(cur + i);
    const uint4 av = __ldg(alpha + i);

    const half2 r0 = blend_h2_f32(*reinterpret_cast<const half2*>(&pv.x),
                                  *reinterpret_cast<const half2*>(&cv.x),
                                  *reinterpret_cast<const half2*>(&av.x));
    const half2 r1 = blend_h2_f32(*reinterpret_cast<const half2*>(&pv.y),
                                  *reinterpret_cast<const half2*>(&cv.y),
                                  *reinterpret_cast<const half2*>(&av.y));
    const half2 r2 = blend_h2_f32(*reinterpret_cast<const half2*>(&pv.z),
                                  *reinterpret_cast<const half2*>(&cv.z),
                                  *reinterpret_cast<const half2*>(&av.z));
    const half2 r3 = blend_h2_f32(*reinterpret_cast<const half2*>(&pv.w),
                                  *reinterpret_cast<const half2*>(&cv.w),
                                  *reinterpret_cast<const half2*>(&av.w));

    out[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                        *reinterpret_cast<const uint32_t*>(&r1),
                        *reinterpret_cast<const uint32_t*>(&r2),
                        *reinterpret_cast<const uint32_t*>(&r3));
  }
}

__global__ __launch_bounds__(256, 4) void attn_res_blend_scalar_fp16_kernel(
    const __half* __restrict__ prev, const __half* __restrict__ cur,
    const __half* __restrict__ alpha, __half* __restrict__ out, int64_t numel) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    const float p = __half2float(__ldg(prev + i));
    const float c = __half2float(__ldg(cur + i));
    const float a = __half2float(__ldg(alpha + i));
    out[i] = __float2half_rn(fmaf(a, c, (1.0f - a) * p));
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_sconv_forward(OnecatSession sess,
                                  const OnecatSconvStepDesc* desc,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_sconv_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->channels <= 0 ||
      desc->kernel_size <= 0) {
    onecat::detail::set_last_error("onecat_sconv_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr ||
      (desc->kernel_size > 1 && desc->conv_state == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_sconv_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_sconv_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* in_ptr = static_cast<const __half*>(desc->input);
  const auto* w_ptr = static_cast<const __half*>(desc->weight);
  const auto* b_ptr = static_cast<const __half*>(desc->bias);
  auto* st_ptr = static_cast<__half*>(desc->conv_state);
  auto* out_ptr = static_cast<__half*>(desc->output);

  const unsigned int c_blocks =
      static_cast<unsigned int>((desc->channels + 255) / 256);

  if (desc->kernel_size == 4 &&
      ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u)) {
    // Use parallel-T prefill path when out-of-place and average tokens/seq > 8.
    const bool use_parallel_prefill = (desc->input != desc->output) &&
                                      (desc->num_tokens > desc->num_seqs * 8);
    if (use_parallel_prefill) {
      const dim3 grid_out(static_cast<unsigned int>(desc->num_tokens),
                          c_blocks);
      sconv_k4_prefill_out_kernel<<<grid_out, 256, 0, cu_stream>>>(
          in_ptr, w_ptr, b_ptr, st_ptr, desc->state_slots,
          desc->query_start_loc, out_ptr, desc->num_seqs, desc->num_tokens,
          desc->channels, desc->apply_silu);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_sconv_forward(k4_prefill_out)");
      if (st != ONECAT_OK) {
        return st;
      }
      const dim3 grid_st(static_cast<unsigned int>(desc->num_seqs), c_blocks);
      sconv_k4_prefill_state_kernel<<<grid_st, 256, 0, cu_stream>>>(
          in_ptr, st_ptr, desc->state_slots, desc->query_start_loc,
          desc->channels);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_sconv_forward(k4_prefill_state)");
    }

    const dim3 grid_seq(static_cast<unsigned int>(desc->num_seqs), c_blocks);
    sconv_k4_seq_kernel<<<grid_seq, 256, 0, cu_stream>>>(
        in_ptr, w_ptr, b_ptr, st_ptr, desc->state_slots, desc->query_start_loc,
        out_ptr, desc->channels, desc->apply_silu);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_sconv_forward(k4_seq)");
  }

  const dim3 grid_gen(static_cast<unsigned int>(desc->num_seqs), c_blocks);
  sconv_general_seq_kernel<<<grid_gen, 256, 0, cu_stream>>>(
      in_ptr, w_ptr, b_ptr, st_ptr, desc->state_slots, desc->query_start_loc,
      out_ptr, desc->channels, desc->kernel_size, desc->apply_silu);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_sconv_forward(general)");
}

OnecatStatus onecat_attn_res_blend_fp16(const void* prev, const void* cur,
                                        const void* alpha, void* out,
                                        int32_t num_tokens, int32_t hidden_size,
                                        OnecatStream stream) {
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_res_blend_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (prev == nullptr || cur == nullptr || alpha == nullptr || out == nullptr) {
    onecat::detail::set_last_error("onecat_attn_res_blend_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_res_blend_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int64_t numel =
      static_cast<int64_t>(num_tokens) * static_cast<int64_t>(hidden_size);
  const bool aligned16 =
      ((numel & 7) == 0) &&
      (((reinterpret_cast<uintptr_t>(prev) | reinterpret_cast<uintptr_t>(cur) |
         reinterpret_cast<uintptr_t>(alpha) |
         reinterpret_cast<uintptr_t>(out)) &
        15u) == 0u);

  if (aligned16) {
    const int64_t num_vec8 = numel >> 3;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((num_vec8 + 255) / 256, 65535));
    attn_res_blend_vec8_fp16_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const uint4*>(prev), static_cast<const uint4*>(cur),
        static_cast<const uint4*>(alpha), static_cast<uint4*>(out), num_vec8);
  } else {
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((numel + 255) / 256, 65535));
    attn_res_blend_scalar_fp16_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const __half*>(prev), static_cast<const __half*>(cur),
        static_cast<const __half*>(alpha), static_cast<__half*>(out), numel);
  }

  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_res_blend_fp16");
}

}  // extern "C"
