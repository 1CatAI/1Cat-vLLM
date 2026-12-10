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

__device__ __forceinline__ void select_row_e256_k8(const half* logits,
                                                   float* weights, int* ids,
                                                   int* source, int m,
                                                   int row) {
  const int lane = threadIdx.x & 31;
  unsigned keys[8];
  bool invalid = false, finite_max = false;
  // Each row is 256 FP16 elements (512B, >= 8B aligned); load 8 halves per lane
  // via two coalesced 8B uint2 loads instead of 8 scalar 2B loads.
  const int base_id = lane * 8;
  const uint2 v0 = *reinterpret_cast<const uint2*>(logits + base_id);
  const uint2 v1 = *reinterpret_cast<const uint2*>(logits + base_id + 4);
  const half* h0 = reinterpret_cast<const half*>(&v0);
  const half* h1 = reinterpret_cast<const half*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half ha = h0[i];
    const unsigned ba = __half_as_ushort(ha);
    invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
    finite_max |= ba != 0xfc00;
    keys[i] = key(ha, base_id + i);

    const half hb = h1[i];
    const unsigned bb = __half_as_ushort(hb);
    invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
    finite_max |= bb != 0xfc00;
    keys[i + 4] = key(hb, base_id + 4 + i);
  }
  invalid =
      __any_sync(0xffffffff, invalid) || !__any_sync(0xffffffff, finite_max);
  if (invalid) {
    if (lane < 8) {
      weights[lane] = 0.0f;
      ids[lane] = lane;
      if (source != nullptr) source[lane] = lane * m + row;
    }
    return;
  }
  // Bitonic sort 8 keys per lane descending.
#pragma unroll
  for (int width = 2; width <= 8; width *= 2) {
#pragma unroll
    for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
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
  float largest = 0.0f;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const unsigned head = keys[0];
    const unsigned winner = warp_max(head);
    if (rank == 0) largest = unpack(winner);
    if (lane == rank) own_winner = winner;
    const bool pop = head == winner;
#pragma unroll
    for (int j = 0; j < 7; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
    keys[7] = pop ? 0u : keys[7];
  }
  float exponential = 0.0f;
  if (lane < 8) {
    const float scaled = (unpack(own_winner) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  const float e_even = __shfl_sync(0xffffffff, exponential, (lane * 2) & 31);
  const float e_odd = __shfl_sync(0xffffffff, exponential, (lane * 2 + 1) & 31);
  const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
  float denominator = warp_sum(pair_sum);
  denominator = __shfl_sync(0xffffffff, denominator, 0);
  if (lane < 8) {
    float norm_w;
    asm("div.full.f32 %0, %1, %2;"
        : "=f"(norm_w)
        : "f"(exponential), "f"(denominator));
    weights[lane] = norm_w;
    ids[lane] = 511 - static_cast<int>(own_winner & 511u);
    if (source != nullptr) source[lane] = lane * m + row;
  }
}

// 2-warp-per-row fast Top-8 router for E=256, 1 <= m <= 8 (single CTA),
// 1-warp-per-row (256 threads for M<=8) top-8 + softmax + O(1) skinny route
// planning: 16B coalesced load, single-stage in-warp top-8 (eliminating s_cand
// and 2-stage shuffle + barrier), and streamlined 3-barrier DoPlan.
template <bool DoPlan = false>
static __global__ void __launch_bounds__(256)
    select_e256_k8_m8_kernel(const half* __restrict__ logits,
                             float* __restrict__ weights, int* __restrict__ ids,
                             int* __restrict__ source, int* __restrict__ perm,
                             int* __restrict__ gids, int* __restrict__ goff,
                             int m) {
  __shared__ int s_ids[64];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = warp;

  if constexpr (DoPlan) {
    s_counts[tid] = 0;
  }

  if (row < m) {
    const int base_id = lane * 8;
    const uint2 raw4a = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 256 + base_id);
    const uint2 raw4b = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 256 + base_id + 4);
    const half* ha4 = reinterpret_cast<const half*>(&raw4a);
    const half* hb4 = reinterpret_cast<const half*>(&raw4b);
    unsigned ka[4], kb[4];
    bool invalid = false, finite_max = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half ha = ha4[i];
      const unsigned ba = __half_as_ushort(ha);
      invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
      finite_max |= ba != 0xfc00;
      ka[i] = key(ha, base_id + i);
      const half hb = hb4[i];
      const unsigned bb = __half_as_ushort(hb);
      invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
      finite_max |= bb != 0xfc00;
      kb[i] = key(hb, base_id + i + 4);
    }
    const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                             !__any_sync(0xffffffffu, finite_max);
    if (row_invalid) {
      if (lane < 8) {
        weights[row * 8 + lane] = 0.0f;
        if constexpr (DoPlan) {
          s_ids[row * 8 + lane] = lane;
          atomicAdd(&s_counts[lane], 1);
        } else {
          ids[row * 8 + lane] = lane;
          source[row * 8 + lane] = lane * m + row;
        }
      }
    } else {
      // Sort each 4-element half in registers (5 cswaps each).
      cswap_desc(ka[0], ka[1]);
      cswap_desc(ka[2], ka[3]);
      cswap_desc(ka[0], ka[2]);
      cswap_desc(ka[1], ka[3]);
      cswap_desc(ka[1], ka[2]);
      cswap_desc(kb[0], kb[1]);
      cswap_desc(kb[2], kb[3]);
      cswap_desc(kb[0], kb[2]);
      cswap_desc(kb[1], kb[3]);
      cswap_desc(kb[1], kb[2]);

      unsigned own_winner = 0u;
      float largest = 0.0f;
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const unsigned head = (ka[0] >= kb[0]) ? ka[0] : kb[0];
        const unsigned winner = warp_max(head);
        if (rank == 0) largest = unpack(winner);
        if (lane == rank) own_winner = winner;
        if (ka[0] == winner) {
          ka[0] = ka[1];
          ka[1] = ka[2];
          ka[2] = ka[3];
          ka[3] = 0u;
        } else if (kb[0] == winner) {
          kb[0] = kb[1];
          kb[1] = kb[2];
          kb[2] = kb[3];
          kb[3] = 0u;
        }
      }
      float exponential = 0.0f;
      if (lane < 8) {
        const float scaled =
            (unpack(own_winner) - largest) * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
      }
      const float e_even =
          __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
      const float e_odd =
          __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
      const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
      float denominator = warp_sum(pair_sum);
      denominator = __shfl_sync(0xffffffffu, denominator, 0);
      if (lane < 8) {
        float norm_w;
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(norm_w)
            : "f"(exponential), "f"(denominator));
        const int expert_id = 511 - static_cast<int>(own_winner & 511u);
        weights[row * 8 + lane] = norm_w;
        if constexpr (DoPlan) {
          s_ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&s_counts[expert_id], 1);
        } else {
          ids[row * 8 + lane] = expert_id;
          source[row * 8 + lane] = lane * m + row;
        }
      }
    }
  }

  if constexpr (DoPlan) {
    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = s_counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt;
    int w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      s_warp_cnt[warp] = w_cnt;
      s_warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    if (warp == 0) {
      int bc = lane < 8 ? s_warp_cnt[lane] : 0;
      int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, bc, off);
        const int ng = __shfl_up_sync(0xffffffffu, bg, off);
        if (lane >= off) {
          bc += nc;
          bg += ng;
        }
      }
      if (lane < 8) {
        s_warp_cnt[lane] = bc;
        s_warp_grp[lane] = bg;
      }
    }
    __syncthreads();

    const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
    s_offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int e = s_ids[tid];
      const int pos = atomicAdd(&s_offsets[e], 1);
      perm[pos] = tid;
    }
  }
}

static __global__ void select_e256_k8_kernel(const half* logits, float* weights,
                                             int* ids, int* source, int m) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row < m)
    select_row_e256_k8(logits + row * 256, weights + row * 8, ids + row * 8,
                       source + row * 8, m, row);
}

// Single-CTA fused Top-8 selection + O(1) skinny route planning for E=256,
// 1 <= m <= 64 (num_slots <= 512). Supports up to 32 warps (1024 threads) so
// C=2/4/8 decode runs all/most rows in parallel waves before the 256-expert
// counting-sort plan.
static __global__ void select_and_plan_e256_k8_batch_kernel(
    const half* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_gidx[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  if (tid < 256) s_counts[tid] = 0;

  for (int row = warp; row < m; row += num_warps) {
    select_row_e256_k8(logits + row * 256, weights + row * 8, s_ids + row * 8,
                       nullptr, m, row);
  }
  __syncthreads();

  const int num_slots = m * 8;
  for (int i = tid; i < num_slots; i += blockDim.x) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  int cnt = 0;
  int act = 0;
  int w_cnt = 0;
  int w_grp = 0;
  if (tid < 256) {
    cnt = s_counts[tid];
    act = cnt > 0 ? 1 : 0;
    w_cnt = cnt;
    w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      s_warp_cnt[warp] = w_cnt;
      s_warp_grp[warp] = w_grp;
    }
  }
  __syncthreads();

  if (warp == 0) {
    int bc = lane < 8 ? s_warp_cnt[lane] : 0;
    int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 8) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  if (tid < 256) {
    const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
    s_offsets[tid] = base_cnt;
    s_gidx[tid] = base_grp;
  }

  for (int i = tid; i < num_slots; i += blockDim.x) {
    gids[i] = 0;
    goff[i] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (tid < 256 && cnt > 0) {
    const int g = s_gidx[tid];
    gids[g] = tid;
    goff[g] = s_offsets[tid];
  }
  __syncthreads();

  for (int i = tid; i < num_slots; i += blockDim.x) {
    const int e = s_ids[i];
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = i;
  }
}

// Single-CTA deterministic routing planner for E <= 256, num_slots <= 512.
// Produces bit-for-bit identical (perm, gids, goff) to PyTorch stable argsort
// + scatter_reduce_(amin) + scatter_, replacing 13 launches with 1 launch.
static __global__ void plan_skinny_routes_e256_kernel(
    const int* __restrict__ flat_ids, int* __restrict__ perm,
    int* __restrict__ gids, int* __restrict__ goff, int num_slots) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_gidx[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
  for (int i = tid; i < num_slots; i += 256) {
    s_ids[i] = flat_ids[i];
  }
  __syncthreads();

  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  // Warp-level inclusive scan of counts and active-group flags.
  const int cnt = s_counts[tid];
  const int act = cnt > 0 ? 1 : 0;
  int w_cnt = cnt;
  int w_grp = act;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
    const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
    if (lane >= off) {
      w_cnt += n_cnt;
      w_grp += n_grp;
    }
  }
  if (lane == 31) {
    s_warp_cnt[warp] = w_cnt;
    s_warp_grp[warp] = w_grp;
  }
  __syncthreads();

  if (warp == 0) {
    int bc = lane < 8 ? s_warp_cnt[lane] : 0;
    int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 8) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
  const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
  s_offsets[tid] = base_cnt;
  s_gidx[tid] = base_grp;

  for (int i = tid; i < num_slots; i += 256) {
    gids[i] = 0;
    goff[i] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (cnt > 0) {
    const int g = s_gidx[tid];
    gids[g] = tid;
    goff[g] = s_offsets[tid];
  }
  __syncthreads();
  // O(1) parallel scatter into per-expert slot ranges (replaces O(num_slots)
  // serial scan).
  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = i;
  }
}

// ---------------------------------------------------------------------------
// U5-2: LPT (Longest Processing Time first) expert route ordering.
//
// The upstream planner above emits the active experts in ascending
// `expert_id` order, which is a *random* order with respect to the amount of
// work each group carries.  The grouped MoE kernel maps one CTA row-block
// (`blockIdx.y`) per group, so the group order is the CTA scheduling order:
// with a random order the last wave can be made of the heaviest groups and
// the tail wave runs long (the "w13"/"w2" tail-wave imbalance), and the
// per-rank arrival spread at the following HCX collective grows with it.
//
// U5-2 sorts the active experts by *descending* slot count (heaviest first)
// with an ascending-`expert_id` tie break, so the tail wave only carries the
// lightest groups.  The sort is fully deterministic and free of ordering
// atomics: the bucket histogram is built with `__ballot_sync` inside each
// warp (no atomic at all), and the global order comes from an exclusive
// prefix sum over the 16 x 8 (bucket, warp) cells.  Two ranks that route the
// same tokens therefore produce byte-identical (perm, gids, goff).
//
// The bucket edges below are the production geometry for Qwen4-35B-A3B
// (256 experts, top-8, M <= 64 -> at most 512 slots): the hot experts carry
// >= 49 slots, the tail experts 1 slot.  Experts are only *reordered*, never
// merged or split, so the produced plan is a permutation of the upstream one
// and the GEMM results stay bit-for-bit identical.
// ---------------------------------------------------------------------------

// 16 buckets, b = 0 is the heaviest group, b = 15 the lightest; cnt == 0
// (inactive expert) maps to b = 16 and is never ordered.
__device__ __forceinline__ int sm70_lpt_bucket_of(int cnt) {
  if (cnt >= 49) return 0;
  if (cnt >= 33) return 1;
  if (cnt >= 25) return 2;
  if (cnt >= 21) return 3;
  if (cnt >= 17) return 4;
  if (cnt >= 13) return 5;
  if (cnt >= 11) return 6;
  if (cnt >= 9) return 7;
  if (cnt == 8) return 8;
  if (cnt == 7) return 9;
  if (cnt == 6) return 10;
  if (cnt == 5) return 11;
  if (cnt == 4) return 12;
  if (cnt == 3) return 13;
  if (cnt == 2) return 14;
  if (cnt == 1) return 15;
  return 16;
}

// Single-CTA LPT routing planner for E <= 256, num_slots <= 512.
// Same contract as plan_skinny_routes_e256_kernel() except for the group
// order: the active experts come out heaviest-first (16 count buckets,
// ascending `expert_id` inside a bucket) instead of ascending `expert_id`.
static __global__ void plan_skinny_routes_e256_lpt_kernel(
    const int* __restrict__ flat_ids, int* __restrict__ perm,
    int* __restrict__ gids, int* __restrict__ goff, int num_slots) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_sorted_e[256];
  __shared__ int s_sorted_cnt[256];
  __shared__ int s_wcnt[16][8];   // [bucket][warp] -> experts in that cell
  __shared__ int s_wbase[16][8];  // [bucket][warp] -> exclusive prefix
  __shared__ int s_warp_cnt[8];

  const int tid = threadIdx.x;  // 0..255, one expert per thread
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // ---- init -------------------------------------------------------------
  s_counts[tid] = 0;
  s_sorted_cnt[tid] = 0;  // inactive group slots keep a count of 0
  for (int b = tid >> 3; b < 16; b += 32) s_wcnt[b][tid & 7] = 0;
  for (int i = tid; i < num_slots; i += 256) s_ids[i] = flat_ids[i];
  __syncthreads();

  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  // ---- bucket histogram (warp ballot, no atomics) ----------------------
  const int cnt = s_counts[tid];
  const int b_me = sm70_lpt_bucket_of(cnt);
  int my_in_warp_rank = 0;
  const unsigned lane_mask_lt = (1u << lane) - 1u;
#pragma unroll
  for (int b = 0; b < 16; ++b) {
    const unsigned mask = __ballot_sync(0xffffffffu, b_me == b);
    if (lane == 0 && mask != 0u) s_wcnt[b][warp] = __popc(mask);
    if (b_me == b) my_in_warp_rank = __popc(mask & lane_mask_lt);
  }
  __syncthreads();

  // ---- exclusive prefix over the 128 (bucket, warp) cells ---------------
  // Cell order is bucket major / warp minor, so a smaller bucket (heavier
  // group) sorts first and, inside a bucket, a smaller `expert_id` (a
  // smaller lane in a smaller warp) sorts first.  Warp w owns the 32 cells
  // [32w, 32w+32) = buckets 4w..4w+3 x warps 0..7, which is exactly the
  // bucket-major / warp-minor order.  The cross-warp part of the prefix is
  // recomputed redundantly per warp from the already published histogram,
  // so no extra barrier is needed here.
  if (warp < 4) {
    const int cell = 32 * warp + lane;
    const int b = cell >> 3;
    const int wid = cell & 7;
    const int v = s_wcnt[b][wid];
    // Cells before this warp's chunk are the buckets b' < 4w (any warp id).
    int cross = 0;
    for (int bb = 0; bb < 4 * warp; ++bb) {
      int row = 0;
#pragma unroll
      for (int ww = 0; ww < 8; ++ww) row += s_wcnt[bb][ww];
      cross += row;
    }
    int inc = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= off) inc += n;
    }
    s_wbase[b][wid] = cross + inc - v;  // exclusive
  }
  __syncthreads();

  // ---- publish the sorted expert list ------------------------------------
  if (cnt > 0) {
    const int g = s_wbase[b_me][warp] + my_in_warp_rank;
    s_sorted_e[g] = tid;
    s_sorted_cnt[g] = cnt;
  }
  __syncthreads();

  // ---- standard 256-thread warp + block exclusive scan of the group sizes -
  const int gcnt = s_sorted_cnt[tid];
  int w_cnt = gcnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, w_cnt, off);
    if (lane >= off) w_cnt += n;
  }
  if (lane == 31) s_warp_cnt[warp] = w_cnt;
  __syncthreads();

  if (warp == 0) {
    int bc = lane < 8 ? s_warp_cnt[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      if (lane >= off) bc += nc;
    }
    if (lane < 8) s_warp_cnt[lane] = bc;
  }
  __syncthreads();

  const int slot_off = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - gcnt;

  // ---- publish the group table ------------------------------------------
  for (int i = tid; i < num_slots; i += 256) {
    gids[i] = 0;
    goff[i] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (gcnt > 0) {
    gids[tid] = s_sorted_e[tid];
    goff[tid] = slot_off;
    s_offsets[s_sorted_e[tid]] = slot_off;
  }
  __syncthreads();
  // O(1) parallel scatter into per-expert slot ranges (replaces O(num_slots)
  // serial scan).
  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = i;
  }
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

// Fused FP32-accumulated weighted reduction across top_k routed expert outputs:
// out[row, col] = half(sum_{k=0..top_k-1} float(y2[row, k, col]) * weights[row,
// k]). Replaces 4 PyTorch launches (mul + sum + cast + copy_) with a single
// vectorized kernel.
template <bool AddToOut = false>
static __global__ __launch_bounds__(256, 4) void skinny_weighted_reduce_kernel(
    half* __restrict__ out, const half* __restrict__ y2,
    const float* __restrict__ weights, int hidden, int top_k) {
  __shared__ float s_w[16];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < top_k) {
    s_w[tid] = __ldg(weights + static_cast<size_t>(row) * top_k + tid);
  }
  __syncthreads();
  const int col = (blockIdx.y * 256 + tid) * 8;
  if (col >= hidden) return;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const half* row_base = y2 + static_cast<size_t>(row) * top_k * hidden + col;
  for (int k = 0; k < top_k; ++k) {
    const float w = s_w[k];
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        row_base + static_cast<size_t>(k) * hidden));
    const half* vh = reinterpret_cast<const half*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = __fmaf_rn(__half2float(vh[j]), w, acc[j]);
    }
  }
  uint4 dst;
  half* dh = reinterpret_cast<half*>(&dst);
  if constexpr (AddToOut) {
    const uint4 prev = *reinterpret_cast<const uint4*>(
        out + static_cast<size_t>(row) * hidden + col);
    const half* ph = reinterpret_cast<const half*>(&prev);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dh[j] = __hadd(ph[j], __float2half_rn(acc[j]));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dh[j] = __float2half_rn(acc[j]);
    }
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * hidden + col) =
      dst;
}

__device__ __forceinline__ unsigned float_to_ordered_u32(float v) {
  if (v != v) return 0u;
  const unsigned bits = __float_as_uint(v);
  return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(unsigned key) {
  const unsigned bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
  return __uint_as_float(bits);
}

// Fast 8-bit radix + shared-memory reference top-k/top-p row resolver.
// Drop-in CUDA-graph-safe replacement for Triton
// _resolve_reference_rows_kernel: reduces 35-66 full-vocab HBM scans down to 6
// vectorized float4 scans.
template <bool TopKEnabled, bool TopPEnabled>
static __global__ void __launch_bounds__(256)
    resolve_reference_rows_kernel(float* __restrict__ out_ptr,
                                  const float* __restrict__ src_ptr,
                                  const bool* __restrict__ reference_rows_ptr,
                                  const int* __restrict__ k_ptr,
                                  const float* __restrict__ p_ptr,
                                  int64_t out_stride, int64_t src_stride,
                                  int vocab_size, float mask_value) {
  const int row = blockIdx.x;
  if (!reference_rows_ptr[row]) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bank = warp & 3;
  const float* const src_row = src_ptr + static_cast<int64_t>(row) * src_stride;
  float* const out_row = out_ptr + static_cast<int64_t>(row) * out_stride;
  const bool src_aligned4 =
      ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u);
  const bool out_aligned4 =
      ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);

  auto load4 = [&](int c0, float vals[4]) {
    if (src_aligned4 && c0 + 4 <= vocab_size) {
      const float4 v4 = *reinterpret_cast<const float4*>(src_row + c0);
      vals[0] = v4.x;
      vals[1] = v4.y;
      vals[2] = v4.z;
      vals[3] = v4.w;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = c0 + j;
        vals[j] = (c < vocab_size) ? __ldg(src_row + c) : -INFINITY;
      }
    }
  };

  auto store4 = [&](int c0, const float vals[4]) {
    if (out_aligned4 && c0 + 4 <= vocab_size) {
      *reinterpret_cast<float4*>(out_row + c0) =
          make_float4(vals[0], vals[1], vals[2], vals[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = c0 + j;
        if (c < vocab_size) out_row[c] = vals[j];
      }
    }
  };

  __shared__ union {
    unsigned u32[4][256];
    float f32[4][256];
  } s_hist;
  __shared__ __align__(8) float s_vals[1024];
  __shared__ unsigned s_vks[1024];
  __shared__ int s_warp_i[8];
  __shared__ int s_warp_i2[8];
  __shared__ unsigned long long s_warp_u64[8];
  __shared__ double s_warp_f64[8];
  __shared__ unsigned s_prefix;
  __shared__ unsigned s_remaining;
  __shared__ unsigned s_kept_exact;
  __shared__ int s_nkept;
  __shared__ int s_bad;
  __shared__ int s_finite;
  __shared__ unsigned long long s_max_pair;
  __shared__ double s_denom;
  __shared__ double s_sum_lt;
  __shared__ int s_chunk_ties;

  bool has_k = false;
  int k_val = 0;
  float cutoff_val = -INFINITY;
  unsigned kept_exact = 0u;

  if constexpr (TopKEnabled) {
    k_val = k_ptr[row];
    if (k_val > 0 && k_val < vocab_size) {
      has_k = true;
      if (tid == 0) {
        s_prefix = 0u;
        s_remaining = static_cast<unsigned>(k_val);
        s_kept_exact = 0u;
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned prefix = s_prefix;
        const unsigned pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
#pragma unroll
        for (int b = 0; b < 4; ++b) s_hist.u32[b][tid] = 0u;
        __syncthreads();
        for (int c0 = tid * 4; c0 < vocab_size; c0 += 1024) {
          float v[4];
          load4(c0, v);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (c0 + j < vocab_size) {
              const unsigned vk = float_to_ordered_u32(v[j]);
              if (pass == 0 || ((vk & pmask) == prefix)) {
                atomicAdd(&s_hist.u32[bank][(vk >> shift) & 0xFFu], 1u);
              }
            }
          }
        }
        __syncthreads();
        unsigned total_bin = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) total_bin += s_hist.u32[b][tid];
        s_hist.u32[0][tid] = total_bin;
        __syncthreads();
        if (tid == 0) {
          unsigned rem = s_remaining;
          unsigned acc = 0u;
          unsigned best_b = 0u;
          for (int b = 255; b >= 0; --b) {
            const unsigned cnt = s_hist.u32[0][b];
            if (acc + cnt >= rem) {
              best_b = static_cast<unsigned>(b);
              break;
            }
            acc += cnt;
          }
          s_remaining = rem - acc;
          s_prefix = prefix | (best_b << shift);
          if (pass == 3) {
            s_kept_exact = static_cast<unsigned>(k_val) - s_remaining +
                           s_hist.u32[0][best_b];
          }
        }
        __syncthreads();
      }
      cutoff_val = ordered_u32_to_float(s_prefix);
      kept_exact = s_kept_exact;
    }
  }

  bool has_p = false;
  float p_val = 1.0f;
  if constexpr (TopPEnabled) {
    p_val = p_ptr[row];
    if (p_val < 1.0f) has_p = true;
  }

  if (!has_p) {
    for (int c0 = tid * 4; c0 < vocab_size; c0 += 1024) {
      float v[4];
      load4(c0, v);
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool drop = has_k && (v[j] < cutoff_val);
        ov[j] = (drop || (v[j] == -INFINITY)) ? mask_value : v[j];
      }
      store4(c0, ov);
    }
    return;
  }

  // Pass 1: find bad_count, kept_finite, max_pair, and (if has_k && kept<=1024)
  // gather all kept values into shared memory for zero-HBM top-p resolution.
  const bool try_smem = has_k && (kept_exact <= 1024u);
  if (tid == 0) s_nkept = 0;
  __syncthreads();

  unsigned long long my_max_pair = 0ull;
  int my_bad = 0;
  int my_finite = 0;
  for (int c0 = tid * 4; c0 < vocab_size; c0 += 1024) {
    float v[4];
    load4(c0, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + j;
      if (c < vocab_size) {
        const float val = v[j];
        const bool kept = !(has_k && (val < cutoff_val));
        if (kept) {
          const bool is_bad = (val != val) || (val == INFINITY);
          my_bad += is_bad ? 1 : 0;
          const bool is_fin = (val > -INFINITY) && !is_bad;
          my_finite += is_fin ? 1 : 0;
          const unsigned vk = float_to_ordered_u32(val);
          const unsigned long long pair =
              (static_cast<unsigned long long>(vk) << 32) |
              static_cast<unsigned long long>(static_cast<unsigned>(c));
          if (pair > my_max_pair) my_max_pair = pair;
          if (try_smem && is_fin) {
            const int slot = atomicAdd(&s_nkept, 1);
            if (slot < 1024) {
              s_vals[slot] = val;
              s_vks[slot] = vk;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    my_bad += __shfl_down_sync(0xffffffffu, my_bad, off);
    my_finite += __shfl_down_sync(0xffffffffu, my_finite, off);
    const unsigned long long other =
        __shfl_down_sync(0xffffffffu, my_max_pair, off);
    if (other > my_max_pair) my_max_pair = other;
  }
  if (lane == 0) {
    s_warp_i[warp] = my_bad;
    s_warp_i2[warp] = my_finite;
    s_warp_u64[warp] = my_max_pair;
  }
  __syncthreads();
  if (tid == 0) {
    int tb = 0, tf = 0;
    unsigned long long mp = 0ull;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tb += s_warp_i[w];
      tf += s_warp_i2[w];
      if (s_warp_u64[w] > mp) mp = s_warp_u64[w];
    }
    s_bad = tb;
    s_finite = tf;
    s_max_pair = mp;
  }
  __syncthreads();

  if (s_bad > 0 || s_finite == 0) {
    for (int c0 = tid * 4; c0 < vocab_size; c0 += 1024) {
      float v[4];
      load4(c0, v);
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool drop = has_k && (v[j] < cutoff_val);
        ov[j] = (drop || (v[j] == -INFINITY)) ? mask_value : v[j];
      }
      store4(c0, ov);
    }
    return;
  }

  const unsigned long long max_pair = s_max_pair;
  const unsigned max_vk = static_cast<unsigned>(max_pair >> 32);
  const int last_max_idx = static_cast<int>(max_pair & 0xffffffffull);
  const float max_val = ordered_u32_to_float(max_vk);
  const float bound = 1.0f - p_val;

  unsigned split_key = 0u;
  float sum_lt_split = 0.0f;
  float inv_denom_f = 1.0f;

  if (try_smem && s_nkept <= 1024) {
    // Zero-HBM exact top-p over the <=1024 kept values in shared memory!
    const int nkept = s_nkept;
    double local_d = 0.0;
    for (int idx = tid; idx < nkept; idx += 256) {
      const float e = expf(s_vals[idx] - max_val);
      s_vals[idx] = e;  // cache exp(v - max_val) in-place
      local_d += static_cast<double>(e);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_d += __shfl_down_sync(0xffffffffu, local_d, off);
    }
    if (lane == 0) s_warp_f64[warp] = local_d;
    __syncthreads();
    if (tid == 0) {
      double d = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w) d += s_warp_f64[w];
      s_denom = d;
    }
    __syncthreads();
    inv_denom_f = 1.0f / static_cast<float>(s_denom);
    unsigned sk = 0u;
    float slt = 0.0f;
#pragma unroll
    for (int step = 0; step < 32; ++step) {
      const unsigned probe_key = sk | (1u << (31 - step));
      double lp = 0.0;
      for (int idx = tid; idx < nkept; idx += 256) {
        if (s_vks[idx] < probe_key) {
          lp += static_cast<double>(s_vals[idx] * inv_denom_f);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lp += __shfl_down_sync(0xffffffffu, lp, off);
      }
      if (lane == 0) s_warp_f64[warp] = lp;
      __syncthreads();
      if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp_f64[w];
        s_sum_lt = tot;
      }
      __syncthreads();
      const float prob_lt = static_cast<float>(s_sum_lt);
      if (probe_key <= max_vk && prob_lt <= bound) {
        sk = probe_key;
        slt = prob_lt;
      }
    }
    split_key = sk;
    sum_lt_split = slt;
  } else {
    // 4-pass 8-bit 256-bin weighted radix search (fuses denom into pass 0).
    if (tid == 0) {
      s_prefix = 0u;
      s_sum_lt = 0.0;
      s_denom = 0.0;
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      const unsigned prefix = s_prefix;
      const unsigned pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
#pragma unroll
      for (int b = 0; b < 4; ++b) s_hist.f32[b][tid] = 0.0f;
      __syncthreads();
      for (int c0 = tid * 4; c0 < vocab_size; c0 += 1024) {
        float v[4];
        load4(c0, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c0 + j < vocab_size) {
            const float val = v[j];
            const bool kept =
                !(has_k && (val < cutoff_val)) && (val > -INFINITY);
            if (kept) {
              const unsigned vk = float_to_ordered_u32(val);
              if (pass == 0 || ((vk & pmask) == prefix)) {
                const float diff = val - max_val;
                if (diff > -89.0f) {
                  const float w = __expf(diff);
                  atomicAdd(&s_hist.f32[bank][(vk >> shift) & 0xFFu], w);
                }
              }
            }
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        double* const bins = reinterpret_cast<double*>(s_vals);
        double tot_pass = 0.0;
        for (int b = 0; b < 256; ++b) {
          double bv = 0.0;
#pragma unroll
          for (int k = 0; k < 4; ++k)
            bv += static_cast<double>(s_hist.f32[k][b]);
          bins[b] = bv;
          tot_pass += bv;
        }
        if (pass == 0) s_denom = tot_pass;
        const double inv_d = 1.0 / s_denom;
        const double base_w =
            s_sum_lt;  // unnormalized weight strictly < prefix
        const int max_b = (prefix == (max_vk & pmask))
                              ? static_cast<int>((max_vk >> shift) & 0xFFu)
                              : 255;
        double run_w = base_w;
        int best_b = 0;
        double best_w = base_w;
        for (int b = 0; b <= max_b; ++b) {
          const float prob_lt = static_cast<float>(run_w * inv_d);
          if (prob_lt <= bound) {
            best_b = b;
            best_w = run_w;
          } else {
            break;
          }
          run_w += bins[b];
        }
        s_prefix = prefix | (static_cast<unsigned>(best_b) << shift);
        s_sum_lt = best_w;
      }
      __syncthreads();
    }
    split_key = s_prefix;
    inv_denom_f = 1.0f / static_cast<float>(s_denom);
    sum_lt_split = static_cast<float>(s_sum_lt / s_denom);
  }

  const float split_val = ordered_u32_to_float(split_key);
  const float tie_prob = (split_val > -INFINITY)
                             ? (expf(split_val - max_val) * inv_denom_f)
                             : 0.0f;

  // Final masked write pass with exact ascending-column tie splitting.
  int running_tie_count = 0;
  for (int base = 0; base < vocab_size; base += 1024) {
    const int c0 = base + tid * 4;
    float v[4];
    load4(c0, v);
    bool kept[4], is_tie[4];
    unsigned vk[4];
    int my_ties = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + j;
      if (c < vocab_size) {
        kept[j] = !(has_k && (v[j] < cutoff_val)) && (v[j] > -INFINITY);
        vk[j] = float_to_ordered_u32(v[j]);
        is_tie[j] = kept[j] && (vk[j] == split_key);
        my_ties += is_tie[j] ? 1 : 0;
      } else {
        kept[j] = false;
        vk[j] = 0u;
        is_tie[j] = false;
      }
    }
    int warp_inc = my_ties;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int prev = __shfl_up_sync(0xffffffffu, warp_inc, off);
      if (lane >= off) warp_inc += prev;
    }
    if (lane == 31) s_warp_i[warp] = warp_inc;
    __syncthreads();
    if (warp == 0) {
      int wt = (lane < 8) ? s_warp_i[lane] : 0;
      int w_inc = wt;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += prev;
      }
      if (lane < 8) s_warp_i2[lane] = w_inc - wt;
      if (lane == 7) s_chunk_ties = w_inc;
    }
    __syncthreads();
    int local_rank = running_tie_count + s_warp_i2[warp] + (warp_inc - my_ties);
    float ov[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + j;
      if (c < vocab_size) {
        if (is_tie[j]) ++local_rank;
        const float tie_cum =
            sum_lt_split + static_cast<float>(local_rank) * tie_prob;
        const bool drop_p =
            (vk[j] < split_key) || (is_tie[j] && (tie_cum <= bound));
        const bool drop = (!kept[j] || drop_p) && (c != last_max_idx);
        ov[j] = (drop || (v[j] == -INFINITY)) ? mask_value : v[j];
      } else {
        ov[j] = mask_value;
      }
    }
    store4(c0, ov);
    running_tie_count += s_chunk_ties;
    __syncthreads();
  }
}

}  // namespace vllm::sm70_router
