// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Dynamic Multi-Tenant LoRA Batched BGMV (SM70 FP16).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local-memory spills (lmem == 0B, regs <= 64). CUDA-Graph safe.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/ops_gemm.h"
#include "kernels/common/sm70_common.cuh"

namespace {

constexpr int32_t kMaxLoraRank = 128;

__device__ __forceinline__ float bgmv_warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

// Shrink: scratch[tok, r] = dot(input[tok, :], lora_a[a, r, :]) in FP32.
// 4 warps per block (128 threads), 1 warp per rank row r.
// Tokens with adapter < 0 or adapter_ranks[a] <= 0 skip in O(1).
__global__ __launch_bounds__(128, 4) void lora_bgmv_shrink_fp16_kernel(
    const __half* __restrict__ input, const __half* __restrict__ lora_a,
    const int32_t* __restrict__ adapter_ranks,
    const int32_t* __restrict__ token_adapters, float* __restrict__ scratch,
    int32_t num_tokens, int32_t in_features, int32_t num_adapters,
    int32_t max_rank) {
  constexpr int kWarps = 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  if (r >= max_rank) {
    return;
  }

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int32_t>(gridDim.y)) {
    const int32_t a = __ldg(token_adapters + tok);
    if (a < 0 || a >= num_adapters) {
      continue;
    }
    const int32_t r_raw = __ldg(adapter_ranks + a);
    const int32_t r_act = (r_raw > max_rank) ? max_rank : r_raw;
    if (r >= r_act) {
      continue;
    }

    const __half* x_row = input + static_cast<int64_t>(tok) * in_features;
    const __half* a_row =
        lora_a +
        (static_cast<int64_t>(a) * max_rank + static_cast<int64_t>(r)) *
            in_features;

    float acc = 0.0f;
    const bool aligned16 =
        ((in_features & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u);
    if (aligned16) {
      const int32_t vec_n = in_features >> 3;
      const auto* xv = reinterpret_cast<const uint4*>(x_row);
      const auto* av = reinterpret_cast<const uint4*>(a_row);
      for (int32_t i = lane; i < vec_n; i += 32) {
        const uint4 xd = __ldg(xv + i);
        const uint4 ad = __ldg(av + i);
        const half2 x0 = *reinterpret_cast<const half2*>(&xd.x);
        const half2 a0 = *reinterpret_cast<const half2*>(&ad.x);
        const half2 x1 = *reinterpret_cast<const half2*>(&xd.y);
        const half2 a1 = *reinterpret_cast<const half2*>(&ad.y);
        const half2 x2 = *reinterpret_cast<const half2*>(&xd.z);
        const half2 a2 = *reinterpret_cast<const half2*>(&ad.z);
        const half2 x3 = *reinterpret_cast<const half2*>(&xd.w);
        const half2 a3 = *reinterpret_cast<const half2*>(&ad.w);
        acc = fmaf(__low2float(x0), __low2float(a0), acc);
        acc = fmaf(__high2float(x0), __high2float(a0), acc);
        acc = fmaf(__low2float(x1), __low2float(a1), acc);
        acc = fmaf(__high2float(x1), __high2float(a1), acc);
        acc = fmaf(__low2float(x2), __low2float(a2), acc);
        acc = fmaf(__high2float(x2), __high2float(a2), acc);
        acc = fmaf(__low2float(x3), __low2float(a3), acc);
        acc = fmaf(__high2float(x3), __high2float(a3), acc);
      }
    } else if (((in_features & 1) == 0) &&
               ((reinterpret_cast<uintptr_t>(x_row) & 3u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(a_row) & 3u) == 0u)) {
      const int32_t vec_n = in_features >> 1;
      const auto* xv = reinterpret_cast<const half2*>(x_row);
      const auto* av = reinterpret_cast<const half2*>(a_row);
      for (int32_t i = lane; i < vec_n; i += 32) {
        const half2 xh = __ldg(xv + i);
        const half2 ah = __ldg(av + i);
        acc = fmaf(__low2float(xh), __low2float(ah), acc);
        acc = fmaf(__high2float(xh), __high2float(ah), acc);
      }
    } else {
      for (int32_t i = lane; i < in_features; i += 32) {
        acc = fmaf(__half2float(__ldg(x_row + i)),
                   __half2float(__ldg(a_row + i)), acc);
      }
    }

    acc = bgmv_warp_reduce_sum(acc);
    if (lane == 0) {
      scratch[static_cast<int64_t>(tok) * max_rank + r] = acc;
    }
  }
}

// Expand + accumulate:
//   output[tok, o] += adapter_scales[a] * dot(lora_b[a, o, 0..r_act],
//                                             scratch[tok, 0..r_act])
// Stages scratch[tok, 0..r_act] in shared memory (<= 512 B) once per CTA.
__global__ __launch_bounds__(128, 4) void lora_bgmv_expand_add_fp16_kernel(
    const float* __restrict__ scratch, const __half* __restrict__ lora_b,
    const float* __restrict__ adapter_scales,
    const int32_t* __restrict__ adapter_ranks,
    const int32_t* __restrict__ token_adapters, __half* __restrict__ output,
    int32_t num_tokens, int32_t out_features, int32_t num_adapters,
    int32_t max_rank) {
  constexpr int kThreads = 128;
  __shared__ float s_mid[kMaxLoraRank];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t o = static_cast<int32_t>(blockIdx.x) * kThreads + tid;

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int32_t>(gridDim.y)) {
    const int32_t a = __ldg(token_adapters + tok);
    if (a < 0 || a >= num_adapters) {
      continue;
    }
    const int32_t r_raw = __ldg(adapter_ranks + a);
    const int32_t r_act = (r_raw > max_rank) ? max_rank : r_raw;
    if (r_act <= 0) {
      continue;
    }

    if (tid < r_act) {
      s_mid[tid] = __ldg(scratch + static_cast<int64_t>(tok) * max_rank + tid);
    }
    __syncthreads();

    if (o < out_features) {
      const float scale = __ldg(adapter_scales + a);
      const __half* b_row =
          lora_b +
          (static_cast<int64_t>(a) * out_features + static_cast<int64_t>(o)) *
              max_rank;
      float acc = 0.0f;
      int32_t r = 0;
      if ((reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u) {
        const auto* bv = reinterpret_cast<const half2*>(b_row);
        const int32_t pairs = r_act >> 1;
        for (int32_t p = 0; p < pairs; ++p) {
          const half2 bh = __ldg(bv + p);
          acc = fmaf(__low2float(bh), s_mid[p * 2], acc);
          acc = fmaf(__high2float(bh), s_mid[p * 2 + 1], acc);
        }
        r = pairs << 1;
      }
      for (; r < r_act; ++r) {
        acc = fmaf(__half2float(__ldg(b_row + r)), s_mid[r], acc);
      }
      __half* out_ptr =
          output + static_cast<int64_t>(tok) * out_features + o;
      const float cur = __half2float(*out_ptr);
      *out_ptr = __float2half_rn(fmaf(scale, acc, cur));
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" OnecatStatus onecat_lora_bgmv_add_fp16(
    const OnecatLoraBgmvDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_lora_bgmv_add_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->in_features <= 0 ||
      desc->out_features <= 0 || desc->num_adapters < 0 ||
      desc->max_rank <= 0 || desc->max_rank > kMaxLoraRank) {
    onecat::detail::set_last_error(
        "onecat_lora_bgmv_add_fp16: invalid dimensions or max_rank (1..=128)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->num_adapters == 0) {
    return ONECAT_OK;
  }
  if (desc->input == nullptr || desc->output == nullptr ||
      desc->lora_a == nullptr || desc->lora_b == nullptr ||
      desc->adapter_scales == nullptr || desc->adapter_ranks == nullptr ||
      desc->token_adapters == nullptr || desc->scratch == nullptr) {
    onecat::detail::set_last_error(
        "onecat_lora_bgmv_add_fp16: null device pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_lora_bgmv_add_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const unsigned int grid_y = static_cast<unsigned int>(
      desc->num_tokens < 65535 ? desc->num_tokens : 65535);
  const dim3 shrink_grid(
      static_cast<unsigned int>(onecat::sm70::ceil_div(desc->max_rank, 4)),
      grid_y, 1u);
  lora_bgmv_shrink_fp16_kernel<<<shrink_grid, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->input),
      static_cast<const __half*>(desc->lora_a), desc->adapter_ranks,
      desc->token_adapters, static_cast<float*>(desc->scratch),
      desc->num_tokens, desc->in_features, desc->num_adapters, desc->max_rank);
  OnecatStatus st = onecat::sm70::check_kernel_launch(
      "onecat_lora_bgmv_add_fp16: shrink");
  if (st != ONECAT_OK) {
    return st;
  }

  const dim3 expand_grid(
      static_cast<unsigned int>(
          onecat::sm70::ceil_div(desc->out_features, 128)),
      grid_y, 1u);
  lora_bgmv_expand_add_fp16_kernel<<<expand_grid, 128, 0, cu_stream>>>(
      static_cast<const float*>(desc->scratch),
      static_cast<const __half*>(desc->lora_b), desc->adapter_scales,
      desc->adapter_ranks, desc->token_adapters,
      static_cast<__half*>(desc->output), desc->num_tokens, desc->out_features,
      desc->num_adapters, desc->max_rank);
  return onecat::sm70::check_kernel_launch(
      "onecat_lora_bgmv_add_fp16: expand");
}
