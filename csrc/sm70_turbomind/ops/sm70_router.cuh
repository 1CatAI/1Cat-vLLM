// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Register-list merging is inspired by NVIDIA FlashInfer's Apache-2.0
// moeTopKFuncs.cuh at c1af49ecbad5433d4332aaec986d1a3bd1e1e610.
#pragma once
#include <cuda_fp16.h>
#include "gguf_q8_1.cuh"

namespace vllm::sm70_router {
__device__ __forceinline__ unsigned key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fff) == 0) b = 0;
  unsigned ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
  return (ordered << 9) | (511 - id);
}
__device__ __forceinline__ unsigned warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffff, value, d));
  return value;
}
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffff, value, d);
  return value;
}
__device__ __forceinline__ float unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000) ? (ordered ^ 0x8000) : (~ordered & 0xffff)));
}
__device__ __forceinline__ void select_row(const half* logits, float* weights,
                                           int* ids, int* source, int m,
                                           int row) {
  const int lane = threadIdx.x & 31;
  unsigned keys[16];
  bool invalid = false, finite_max = false;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const half h = logits[i * 32 + lane];
    unsigned b = __half_as_ushort(h);
    invalid |= (b & 0x7fff) > 0x7c00 || b == 0x7c00;
    finite_max |= b != 0xfc00;
    keys[i] = key(h, i * 32 + lane);
  }
  invalid =
      __any_sync(0xffffffff, invalid) || !__any_sync(0xffffffff, finite_max);
  if (invalid) {
    if (lane < 10) {
      weights[lane] = 0;
      ids[lane] = lane;
      source[lane] = lane * m + row;
    }
    return;
  }
  // Sort only each lane's sixteen keys, then merge the 32 list heads.
#pragma unroll
  for (int width = 2; width <= 16; width *= 2) {
#pragma unroll
    for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int other = j ^ distance;
        if (other > j) {
          const unsigned a = keys[j], b = keys[other];
          const bool descending = (j & width) == 0;
          keys[j] = descending ? max(a, b) : min(a, b);
          keys[other] = descending ? min(a, b) : max(a, b);
        }
      }
    }
  }
  unsigned own_winner = 0;
  float largest = 0;
#pragma unroll
  for (int rank = 0; rank < 10; ++rank) {
    unsigned head = keys[0];
    const unsigned winner = warp_max(head);
    if (rank == 0) largest = unpack(winner);
    if (lane == rank) own_winner = winner;
    const bool pop = head == winner;
#pragma unroll
    for (int j = 0; j < 15; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
    keys[15] = pop ? 0 : keys[15];
  }
  float exponential = 0.0f;
  if (lane < 10) {
    const float scaled = (unpack(own_winner) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  const float e_even = __shfl_sync(0xffffffff, exponential, (lane * 2) & 31);
  const float e_odd = __shfl_sync(0xffffffff, exponential, (lane * 2 + 1) & 31);
  const float pair_sum = (lane < 5) ? (e_even + e_odd) : 0.0f;
  float denominator = warp_sum(pair_sum);
  denominator = __shfl_sync(0xffffffff, denominator, 0);
  if (lane < 10) {
    float norm_w;
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(norm_w)
        : "f"(exponential), "f"(denominator));
    weights[lane] = norm_w;
    ids[lane] = 511 - (own_winner & 511);
    source[lane] = lane * m + row;
  }
}
__device__ __forceinline__ void cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}

// 4-warp-per-row fast Top-10 router for 1 <= m <= 8, optionally fused with
// grouped NVFP4 route planning in the same 1-CTA launch.
// Bit-for-bit identical weights/ids/source to select_row() (same PTX ex2/div).
template <bool DoPlan>
__global__ void select_and_plan_m8_kernel(
    const half* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ ids, int* __restrict__ source, int* __restrict__ rows,
    int* __restrict__ experts, int* __restrict__ sizes, int* __restrict__ total,
    int m) {
  __shared__ unsigned s_cand[8][40];
  __shared__ int s_flags[8][4];
  __shared__ int s_ids[80];
  __shared__ int counts[513];
  __shared__ int group_base[513];
  __shared__ int s_total;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = warp >> 2;
  const int sub = warp & 3;

  if constexpr (DoPlan) {
    for (int e = tid; e <= 512; e += blockDim.x) counts[e] = 0;
    if (tid == 0) s_total = 0;
  }

  if (row < m) {
    const int base_id = sub * 128 + lane * 4;
    const uint2 raw4 = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 512 + base_id);
    const half* h4 = reinterpret_cast<const half*>(&raw4);
    unsigned k[4];
    bool invalid = false, finite_max = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half h = h4[i];
      const unsigned b = __half_as_ushort(h);
      invalid |= (b & 0x7fff) > 0x7c00 || b == 0x7c00;
      finite_max |= b != 0xfc00;
      k[i] = key(h, base_id + i);
    }
    const int w_invalid = __any_sync(0xffffffffu, invalid) ? 1 : 0;
    const int w_finite = __any_sync(0xffffffffu, finite_max) ? 1 : 0;
    if (lane == 0) s_flags[row][sub] = (w_invalid << 1) | w_finite;

    // 4-element descending sort in 5 compare-swaps.
    cswap_desc(k[0], k[1]);
    cswap_desc(k[2], k[3]);
    cswap_desc(k[0], k[2]);
    cswap_desc(k[1], k[3]);
    cswap_desc(k[1], k[2]);

    // Extract this sub-warp's top-10 keys (all 512 keys are strictly unique).
#pragma unroll
    for (int rank = 0; rank < 10; ++rank) {
      const unsigned head = k[0];
      const unsigned winner = warp_max(head);
      if (lane == 0) s_cand[row][sub * 10 + rank] = winner;
      const bool pop = (head == winner);
      k[0] = pop ? k[1] : k[0];
      k[1] = pop ? k[2] : k[1];
      k[2] = pop ? k[3] : k[2];
      k[3] = pop ? 0u : k[3];
    }
  }
  __syncthreads();

  if (row < m && sub == 0) {
    const int f =
        s_flags[row][0] | s_flags[row][1] | s_flags[row][2] | s_flags[row][3];
    const bool row_invalid = ((f & 2) != 0) || ((f & 1) == 0);
    if (row_invalid) {
      if (lane < 10) {
        weights[row * 10 + lane] = 0.0f;
        ids[row * 10 + lane] = lane;
        source[row * 10 + lane] = lane * m + row;
        if constexpr (DoPlan) s_ids[row * 10 + lane] = lane;
      }
    } else {
      unsigned c0 = s_cand[row][lane];
      unsigned c1 = lane < 8 ? s_cand[row][32 + lane] : 0u;
      cswap_desc(c0, c1);
      unsigned own_winner = 0;
      float largest = 0.0f;
#pragma unroll
      for (int rank = 0; rank < 10; ++rank) {
        const unsigned winner = warp_max(c0);
        if (rank == 0) largest = unpack(winner);
        if (lane == rank) own_winner = winner;
        const bool pop = (c0 == winner);
        c0 = pop ? c1 : c0;
        c1 = pop ? 0u : c1;
      }
      float exponential = 0.0f;
      if (lane < 10) {
        const float scaled =
            (unpack(own_winner) - largest) * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
      }
      const float e_even =
          __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
      const float e_odd =
          __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
      const float pair_sum = (lane < 5) ? (e_even + e_odd) : 0.0f;
      float denominator = warp_sum(pair_sum);
      denominator = __shfl_sync(0xffffffffu, denominator, 0);
      if (lane < 10) {
        float norm_w;
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(norm_w)
            : "f"(exponential), "f"(denominator));
        const int expert_id = 511 - static_cast<int>(own_winner & 511u);
        weights[row * 10 + lane] = norm_w;
        ids[row * 10 + lane] = expert_id;
        source[row * 10 + lane] = lane * m + row;
        if constexpr (DoPlan) s_ids[row * 10 + lane] = expert_id;
      }
    }
  }

  if constexpr (DoPlan) {
    __syncthreads();
    const int routes = m * 10;
    if (tid < routes) {
      atomicAdd(counts + s_ids[tid], 1);
    }
    __syncthreads();
    for (int e = tid; e <= 512; e += blockDim.x) {
      const int cnt = counts[e];
      if (cnt > 0) {
        // Since m <= 8 and each token's 10 IDs are distinct, 1 <= cnt <= 8.
        const int g = atomicAdd(&s_total, 1);
        group_base[e] = g;
        experts[g] = e;
        sizes[g] = cnt;
        counts[e] = 0;
      }
    }
    __syncthreads();
    if (tid == 0) *total = s_total;
    if (tid < routes) {
      const int e = s_ids[tid];
      const int ord = atomicAdd(counts + e, 1);
      rows[group_base[e] * 8 + ord] = tid;
    }
  }
}

static __global__ void select_kernel(const half* logits, float* weights,
                                     int* ids, int* source, int m) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row < m)
    select_row(logits + row * 512, weights + row * 10, ids + row * 10,
               source + row * 10, m, row);
}

// Preserve the quantizer's independent 256-column blocks. In the first
// block of each row, one warp also produces routing results. Both outputs
// become ready at the same kernel boundary; no cross-CTA handoff is needed.
static __global__ void select_quantize_kernel(const half* logits, const half* x,
                                              float* weights, int* ids,
                                              int* source,
                                              vllm::sm70_gguf::Q8_1* q8,
                                              int m) {
  const int row = blockIdx.y, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (blockIdx.x == 0 && warp == 0)
    select_row(logits + row * 512, weights + row * 10, ids + row * 10,
               source + row * 10, m, row);
  const int packet = row * 80 + blockIdx.x * 8 + warp;
  const int k = blockIdx.x * 256 + warp * 32 + lane;
  vllm::sm70_gguf::quantize_q8_1_warp(q8 + packet,
                                      __half2float(x[row * 2560 + k]));
}

}  // namespace vllm::sm70_router
