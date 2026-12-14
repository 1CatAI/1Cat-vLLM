// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The QPN8 execution layout is derived from dnv2003/v100-skinny (MIT) and
// its block-scale adaptation in haohervchb/sglang-V100. Automatic operator
// dispatch is restricted to accepted SM70 tensor/layout contracts and can be
// disabled with VLLM_SM70_FP8_QPN8=0.
// See LICENSE.v100-skinny in this directory for the retained MIT notice.

#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <mutex>

#include "sm70_policy.h"
#include "activation_pack_sm70.cuh"
#include "qpn_pair_sm70.cuh"

namespace {

__device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned b0 = (q.x >> (8 * i)) & 0xffu;
    const unsigned b1 = (q.y >> (8 * i)) & 0xffu;
    const unsigned h0 = ((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7);
    const unsigned h1 = ((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7);
    const unsigned packed = h0 | (h1 << 16);
    out[i] = *reinterpret_cast<const half2*>(&packed);
  }
}

__device__ __forceinline__ void fp8x8_to_half2x4_fast(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned permuted[4];
  permuted[0] = __byte_perm(q.x, q.y, 0x0400);
  permuted[1] = __byte_perm(q.x, q.y, 0x0501);
  permuted[2] = __byte_perm(q.x, q.y, 0x0602);
  permuted[3] = __byte_perm(q.x, q.y, 0x0703);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned value =
        ((permuted[i] << 8) & kSign) | ((permuted[i] << 7) & kExponentMantissa);
    out[i] = *reinterpret_cast<const half2*>(&value);
  }
}

// Offset-binary INT8 (u = int8 + 128 in [0, 255]) -> exact FP16 (int8 / 128.0).
// 0x4800 | u is exact FP16 (8.0 + u / 128.0); subtracting 9.0 gives int8 /
// 128.0 with zero rounding error across all 256 codes and half the ALU ops of
// E4M3.
__device__ __forceinline__ void int8x8_to_half2x4_fast(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned permuted[4];
  permuted[0] = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  permuted[1] = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  permuted[2] = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  permuted[3] = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = __hsub2(*reinterpret_cast<const half2*>(&permuted[i]), kNine);
  }
}

// Same result as int8x8_to_half2x4_fast (bit-exact: LOP3 fuses the mask and
// the exponent OR into a single instruction), but one ALU op less per 2 codes.
// Used by the U4-0 coarse LM-head kernel, whose inner loop is issue bound.
__device__ __forceinline__ void int8x8_to_half2x4_fast_lop3(uint2 q,
                                                            half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned permuted[4];
  permuted[0] = __byte_perm(q.x, q.y, 0x0400u);
  permuted[1] = __byte_perm(q.x, q.y, 0x0501u);
  permuted[2] = __byte_perm(q.x, q.y, 0x0602u);
  permuted[3] = __byte_perm(q.x, q.y, 0x0703u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned v;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(v) : "r"(permuted[i]),
        "n"(kMask), "n"(kExp8));
    out[i] = __hsub2(*reinterpret_cast<const half2*>(&v), kNine);
  }
}

// Offset-binary signed INT4 (u4 = int4 + 8 in [0, 15]) -> exact FP16 int4 in
// [-8, +7]. 0x6400 | u4 is exact FP16 (1024.0 + u4); subtracting 1032.0 yields
// exact integer u4 - 8 with 3 instructions per half2 (zero rounding error).
// Nibble packing in `q`: (k0,k2,k4,k6) in bits [0,4,8,12], (k1,k3,k5,k7) in
// bits [16,20,24,28].
__device__ __forceinline__ void int4x8_to_half2x4_fast(unsigned q,
                                                       half2 out[4]) {
  constexpr unsigned kMask = 0x000f000fu;
  constexpr unsigned kBias = 0x64006400u;
  const half2 kOff = __float2half2_rn(1032.0f);
  const unsigned v0 = (q & kMask) | kBias;
  const unsigned v1 = ((q >> 4) & kMask) | kBias;
  const unsigned v2 = ((q >> 8) & kMask) | kBias;
  const unsigned v3 = ((q >> 12) & kMask) | kBias;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&v0), kOff);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&v1), kOff);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&v2), kOff);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&v3), kOff);
}

constexpr int kQpn8PrepareThreads = 256;

__device__ __forceinline__ int qpn8_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int qpn8_lane_from_col(int col) {
  return (col & 3) | (((col >> 3) & 3) << 2) | (((col >> 2) & 1) << 4);
}

__device__ __forceinline__ int qpn8_physical_k(int logical_k) {
  const int local = logical_k & 7;
  return (logical_k & 8) + (local >> 1) + ((local & 1) << 2);
}

__global__ void fp8_qpn8_prepack_sm70_kernel(
    uint8_t* __restrict__ codes, const uint8_t* __restrict__ qweight, int n,
    int k) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k;
  if (index >= numel) {
    return;
  }

  const int row = static_cast<int>(index / k);
  const int logical_k = static_cast<int>(index % k);
  const int tile = row >> 5;
  const int lane = qpn8_lane_from_col(row & 31);
  const int group = logical_k >> 4;
  const int physical_k = qpn8_physical_k(logical_k & 15);
  const int groups_k16 = k >> 4;
  const size_t packed_index =
      (((static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane) * 16 +
       physical_k);
  codes[packed_index] = qweight[index];
}

__global__ void fp8_qpn8_scale_sm70_kernel(half* __restrict__ group_scales,
                                           const float* __restrict__ scales,
                                           int n_blocks, int k_blocks) {
  const int n_tiles = n_blocks * 4;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int numel = k_blocks * n_tiles;
  if (index >= numel) {
    return;
  }

  const int k_block = index / n_tiles;
  const int n_tile = index - k_block * n_tiles;
  const float s = scales[(n_tile >> 2) * k_blocks + k_block];
  const float scaled =
      isfinite(s) ? fminf(fmaxf(s * 256.0f, -65504.0f), 65504.0f) : 0.0f;
  group_scales[index] = __float2half(scaled);
}

__global__ void fp8_qpn8_channel_scale_sm70_kernel(
    half* __restrict__ channel_scales, const float* __restrict__ scales,
    int n) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < n) {
    const float s = scales[col];
    const float scaled =
        isfinite(s) ? fminf(fmaxf(s * 256.0f, -65504.0f), 65504.0f) : 0.0f;
    channel_scales[col] = __float2half(scaled);
  }
}

__global__ void int8_qpn8_prepack_sm70_kernel(
    uint8_t* __restrict__ codes, const int8_t* __restrict__ qweight, int n,
    int k) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k;
  if (index >= numel) {
    return;
  }

  const int row = static_cast<int>(index / k);
  const int logical_k = static_cast<int>(index % k);
  const int tile = row >> 5;
  const int lane = qpn8_lane_from_col(row & 31);
  const int group = logical_k >> 4;
  const int physical_k = qpn8_physical_k(logical_k & 15);
  const int groups_k16 = k >> 4;
  const size_t packed_index =
      (((static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane) * 16 +
       physical_k);
  codes[packed_index] =
      static_cast<uint8_t>(static_cast<int>(qweight[index]) + 128);
}

__global__ void int8_qpn8_row_group_scale_sm70_kernel(
    half* __restrict__ group_scales, const float* __restrict__ scales, int n,
    int k_blocks) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(k_blocks) * n;
  if (index >= numel) {
    return;
  }
  const int k_block = static_cast<int>(index / n);
  const int col = static_cast<int>(index - static_cast<size_t>(k_block) * n);
  const float s = scales[static_cast<size_t>(col) * k_blocks + k_block];
  // Scale by 128.0f to cancel the 1/128 factor in int8x8_to_half2x4_fast and
  // keep stored FP16 scales in the normal weight-magnitude range.
  const float scaled =
      isfinite(s) ? fminf(fmaxf(s * 128.0f, -65504.0f), 65504.0f) : 0.0f;
  group_scales[index] = __float2half_rn(scaled);
}

// Pack [N, K] signed int8 (values in [-8, +7]) into 16B-coalesced QPN4
// fragment layout: [N/32, K/32, 32] of uint4 (2 consecutive K=16 groups per
// uint4 = 16 bytes/lane = full LDG.E.128 on SM70).
__global__ void int4_qpn4_prepack_sm70_kernel(uint4* __restrict__ codes,
                                              const int8_t* __restrict__ qw,
                                              int n, int k) {
  const size_t total_u4 = (static_cast<size_t>(n) * k) >> 5;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_u4) return;
  const int groups_k32 = k >> 5;
  const int lane = static_cast<int>(idx & 31);
  const size_t tg = idx >> 5;
  const int tile = static_cast<int>(tg / groups_k32);
  const int g32 = static_cast<int>(tg - static_cast<size_t>(tile) * groups_k32);
  const int row = tile * 32 + qpn8_col_from_lane(lane);
  const int8_t* src = qw + static_cast<size_t>(row) * k + g32 * 32;
  unsigned q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
#pragma unroll
  for (int lk = 0; lk < 8; ++lk) {
    const int sh = ((lk & 1) << 4) + ((lk >> 1) << 2);
    q0 |= (static_cast<unsigned>(static_cast<int>(src[lk + 0]) + 8) & 0xfu)
          << sh;
    q1 |= (static_cast<unsigned>(static_cast<int>(src[lk + 8]) + 8) & 0xfu)
          << sh;
    q2 |= (static_cast<unsigned>(static_cast<int>(src[lk + 16]) + 8) & 0xfu)
          << sh;
    q3 |= (static_cast<unsigned>(static_cast<int>(src[lk + 24]) + 8) & 0xfu)
          << sh;
  }
  codes[idx] = make_uint4(q0, q1, q2, q3);
}

__global__ void int4_qpn4_scale_k64_sm70_kernel(
    half* __restrict__ group_scales, const float* __restrict__ scales, int n,
    int k_blocks) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(k_blocks) * n;
  if (index >= numel) return;
  const int kb = static_cast<int>(index / n);
  const int col = static_cast<int>(index - static_cast<size_t>(kb) * n);
  const float s = scales[static_cast<size_t>(col) * k_blocks + kb];
  const float clamped =
      isfinite(s) ? fminf(fmaxf(s, -65504.0f), 65504.0f) : 0.0f;
  group_scales[index] = __float2half_rn(clamped);
}

#define VLLM_SM70_MMA_8N8K4(C, A0, A1, B0, B1)                      \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// K=64 signed-INT4 QPN4 GEMM for SM70 (M <= 16, N % 32 == 0, K % (SplitK*64) ==
// 0). Uses 16-byte coalesced uint4 loads (2 K=16 groups per load) for peak HBM2
// BW, ZERO __hmul2 inside K-loop (per-column K=64 scale applied in FP32 via
// shuffle).
template <int SplitK, int RowTiles>
__global__ void __launch_bounds__(SplitK * 32,
                                  SplitK <= 4 ? 8 : (SplitK <= 8 ? 4 : 2))
    int4_qpn4_gemm_sm70_kernel(const uint4* __restrict__ codes,
                               const half* __restrict__ group_scales,
                               const half* __restrict__ input,
                               half* __restrict__ output, int n, int k, int m) {
  __shared__ float partials[SplitK][RowTiles * 256];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k32 = k >> 5;
  const int kb_per_warp = (k >> 6) / SplitK;
  const int kb_begin = warp * kb_per_warp;
  const uint4* code_ptr =
      codes + static_cast<size_t>(tile) * groups_k32 * 32 + lane;
  const half* single_input_row =
      (RowTiles == 1 && m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
          : nullptr;
  const int c0 = quadpair * 8 + (((lane >> 1) & 1) << 1);

  float total[RowTiles][8];
#pragma unroll
  for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) total[rt][i] = 0.0f;
  }

  for (int kb_off = 0; kb_off < kb_per_warp; ++kb_off) {
    const int kb = kb_begin + kb_off;
    const float sc_lane = __half2float(
        __ldg(group_scales + static_cast<size_t>(kb) * n + tile * 32 + lane));
    float blk[RowTiles][8];
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) blk[rt][i] = 0.0f;
    }
    uint4 q_cur = __ldcs(code_ptr + static_cast<size_t>(kb * 2) * 32);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4 q_nxt = make_uint4(0, 0, 0, 0);
      if (p == 0) {
        q_nxt = __ldcs(code_ptr + static_cast<size_t>(kb * 2 + 1) * 32);
      }
      const unsigned qw[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
      q_cur = q_nxt;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int group = kb * 4 + p * 2 + h;
        half2 bw[8];
        int4x8_to_half2x4_fast(qw[h * 2 + 0], bw + 0);
        int4x8_to_half2x4_fast(qw[h * 2 + 1], bw + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
          uint4 input01 = make_uint4(0, 0, 0, 0);
          uint4 input23 = make_uint4(0, 0, 0, 0);
          if constexpr (RowTiles == 1) {
            if (single_input_row != nullptr) {
              input01 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                             group * 16));
              input23 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                             group * 16 + 8));
            }
          } else {
            const int r_idx = rt * 8 + row;
            if (r_idx < m) {
              const half* rptr = input + static_cast<size_t>(r_idx) * k;
              input01 =
                  __ldg(reinterpret_cast<const uint4*>(rptr + group * 16));
              input23 =
                  __ldg(reinterpret_cast<const uint4*>(rptr + group * 16 + 8));
            }
          }
          const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
          const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
          VLLM_SM70_MMA_8N8K4(blk[rt], a0[0], a0[1], b[0], b[1]);
          VLLM_SM70_MMA_8N8K4(blk[rt], a0[2], a0[3], b[2], b[3]);
          VLLM_SM70_MMA_8N8K4(blk[rt], a1[0], a1[1], b[4], b[5]);
          VLLM_SM70_MMA_8N8K4(blk[rt], a1[2], a1[3], b[6], b[7]);
        }
      }
    }
    const float s0 = __shfl_sync(0xffffffffu, sc_lane, c0);
    const float s1 = __shfl_sync(0xffffffffu, sc_lane, c0 + 1);
    const float s4 = __shfl_sync(0xffffffffu, sc_lane, c0 + 4);
    const float s5 = __shfl_sync(0xffffffffu, sc_lane, c0 + 5);
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
      total[rt][0] = fmaf(blk[rt][0], s0, total[rt][0]);
      total[rt][1] = fmaf(blk[rt][1], s1, total[rt][1]);
      total[rt][2] = fmaf(blk[rt][2], s0, total[rt][2]);
      total[rt][3] = fmaf(blk[rt][3], s1, total[rt][3]);
      total[rt][4] = fmaf(blk[rt][4], s4, total[rt][4]);
      total[rt][5] = fmaf(blk[rt][5], s5, total[rt][5]);
      total[rt][6] = fmaf(blk[rt][6], s4, total[rt][6]);
      total[rt][7] = fmaf(blk[rt][7], s5, total[rt][7]);
    }
  }

#pragma unroll
  for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_row = rt * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partials[warp][out_row * 32 + quadpair * 8 + out_col] = total[rt][i];
    }
  }
  __syncthreads();

  constexpr int kOutElems = RowTiles * 256;
  for (int el = threadIdx.x; el < kOutElems; el += blockDim.x) {
    float val = 0.0f;
#pragma unroll
    for (int kw = 0; kw < SplitK; ++kw) {
      val += partials[kw][el];
    }
    const int out_row = el >> 5;
    const int out_col = el & 31;
    if (out_row < m) {
      output[static_cast<size_t>(out_row) * n + tile * 32 + out_col] =
          __float2half(val);
    }
  }
}

template <bool RowGroupInt8 = false>
__global__ void fp8_qpn8_dequantize_sm70_kernel(
    half* __restrict__ output, const uint8_t* __restrict__ codes,
    const half* __restrict__ group_scales, int n, int k, bool channel_scales) {
  const size_t word_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t word_count = static_cast<size_t>(n) * k / 16;
  if (word_index >= word_count) {
    return;
  }

  const int groups_k16 = k >> 4;
  const int lane = static_cast<int>(word_index & 31);
  const size_t tile_word = word_index >> 5;
  const int group = static_cast<int>(tile_word % groups_k16);
  const int tile = static_cast<int>(tile_word / groups_k16);
  const int col = tile * 32 + qpn8_col_from_lane(lane);
  const int tiles_n32 = n >> 5;
  const half scale =
      RowGroupInt8
          ? group_scales[static_cast<size_t>(group >> 3) * n + col]
          : (channel_scales ? group_scales[col]
                            : group_scales[(group >> 3) * tiles_n32 + tile]);
  const half2 scale2 = __halves2half2(scale, scale);
  const uint4 packed = reinterpret_cast<const uint4*>(codes)[word_index];
  half2 weights[8];
  if constexpr (RowGroupInt8) {
    int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
  } else {
    fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
  }

#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    const half2 value = __hmul2(weights[pair], scale2);
    const int k_base = group * 16 + pair * 2;
    output[static_cast<size_t>(k_base) * n + col] = __low2half(value);
    output[static_cast<size_t>(k_base + 1) * n + col] = __high2half(value);
  }
}

__global__ void fp8_qpn8_silu_and_mul_sm70_kernel(
    half* __restrict__ output, const half* __restrict__ gate_up, int rows,
    int hidden) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const half* row_input = gate_up + static_cast<size_t>(row) * hidden * 2;
  half* row_output = output + static_cast<size_t>(row) * hidden;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    const float gate = __half2float(row_input[col]);
    const float silu = gate / (1.0f + expf(-gate));
    row_output[col] =
        __float2half_rn(silu * __half2float(row_input[hidden + col]));
  }
}

__global__ void fp8_qpn8_ba_split_copy_sm70_kernel(
    const half* __restrict__ qkvz, const half* __restrict__ ba,
    half* __restrict__ qkv, half* __restrict__ z, half* __restrict__ b,
    half* __restrict__ a, int m, int kQkvN, int kZN, int kBAN) {
  const int kQkvzN = kQkvN + kZN;
  const int kOutputN = kQkvzN + kBAN;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kOutputN) {
    return;
  }
  const int row = index / kOutputN;
  const int col = index - row * kOutputN;
  if (col < kQkvN) {
    qkv[static_cast<size_t>(row) * kQkvN + col] =
        qkvz[static_cast<size_t>(row) * kQkvzN + col];
  } else if (col < kQkvzN) {
    z[static_cast<size_t>(row) * kZN + col - kQkvN] =
        qkvz[static_cast<size_t>(row) * kQkvzN + col];
  } else if (col < kQkvzN + kBAN / 2) {
    b[static_cast<size_t>(row) * (kBAN / 2) + col - kQkvzN] =
        ba[static_cast<size_t>(row) * kBAN + col - kQkvzN];
  } else {
    a[static_cast<size_t>(row) * (kBAN / 2) + col - kQkvzN - kBAN / 2] =
        ba[static_cast<size_t>(row) * kBAN + col - kQkvzN];
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, bool FusedBA = false, bool SplitOutputs = false,
          int RowTiles = 1, bool RowGroupInt8 = false>
__global__ void fp8_qpn8_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ z_output, const half* __restrict__ ba_weight,
    half* __restrict__ ba_output, half* __restrict__ b_output,
    half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m,
    bool channel_scales) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "QPN8 supports one or two 8-row tiles");
  static_assert(!M1Only || RowTiles == 1,
                "QPN8 M=1 specialization uses one row tile");
  alignas(16)
      __shared__ float partials[SplitK][M1Only ? 32 : RowTiles * 8 * 33];
  __shared__ float s_rg_sc[RowGroupInt8 ? SplitK : 1][RowGroupInt8 ? 32 : 1];
  __shared__ float s_blk_sc[RowGroupInt8 ? 1 : SplitK];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  if constexpr (FusedBA) {
    const int qpn_tiles = n >> 5;
    if (tile >= qpn_tiles) {
      const int ba_row = tile - qpn_tiles;
      const int tok_cnt = M1Only ? 1 : m;
      if (ba_row < ba_n) {
        const half* w_row = ba_weight + static_cast<size_t>(ba_row) * k;
        const int tok = warp >> 1;
        const int hw = warp & 1;
        const int n_u4 = k >> 3;
        float acc = 0.0f;
        if (k <= 2048 && !M1Only) {
          // Load entire ba_weight row ONCE into partials[0..3] (4 KB), then run
          // all 8 tokens in parallel (2 warps = 64 threads per token).
          uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0]);
          if (threadIdx.x < n_u4) {
            s_w4[threadIdx.x] =
                __ldg(reinterpret_cast<const uint4*>(w_row) + threadIdx.x);
          }
          __syncthreads();
          if (tok < tok_cnt) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(
                input + static_cast<size_t>(tok) * k);
            for (int idx = hw * 32 + lane; idx < n_u4; idx += 64) {
              const uint4 w4 = s_w4[idx];
              const uint4 x4 = __ldg(x_u4 + idx);
              const float2 wf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.x));
              const float2 xf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.x));
              const float2 wf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.y));
              const float2 xf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.y));
              const float2 wf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.z));
              const float2 xf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.z));
              const float2 wf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.w));
              const float2 xf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.w));
              acc = fmaf(xf0.x, wf0.x, acc);
              acc = fmaf(xf0.y, wf0.y, acc);
              acc = fmaf(xf1.x, wf1.x, acc);
              acc = fmaf(xf1.y, wf1.y, acc);
              acc = fmaf(xf2.x, wf2.x, acc);
              acc = fmaf(xf2.y, wf2.y, acc);
              acc = fmaf(xf3.x, wf3.x, acc);
              acc = fmaf(xf3.y, wf3.y, acc);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              acc += __shfl_down_sync(0xffffffffU, acc, offset);
            }
            if (lane == 0) {
              partials[8 + tok][hw] = acc;
            }
          }
          __syncthreads();
          if (threadIdx.x < tok_cnt) {
            const int t_out = threadIdx.x;
            const half out_h =
                __float2half(partials[8 + t_out][0] + partials[8 + t_out][1]);
            if constexpr (SplitOutputs) {
              if (ba_row < ba_n / 2) {
                b_output[static_cast<size_t>(t_out) * (ba_n / 2) + ba_row] =
                    out_h;
              } else {
                a_output[static_cast<size_t>(t_out) * (ba_n / 2) + ba_row -
                         ba_n / 2] = out_h;
              }
            } else {
              ba_output[static_cast<size_t>(t_out) * ba_n + ba_row] = out_h;
            }
          }
        } else {
          // Fallback for M1Only or k > 2048: 16 warps cover tokens in parallel.
          if (M1Only) {
            for (int idx = threadIdx.x; idx < n_u4; idx += blockDim.x) {
              const uint4 w4 =
                  __ldg(reinterpret_cast<const uint4*>(w_row) + idx);
              const uint4 x4 =
                  __ldg(reinterpret_cast<const uint4*>(input) + idx);
              const float2 wf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.x));
              const float2 xf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.x));
              const float2 wf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.y));
              const float2 xf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.y));
              const float2 wf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.z));
              const float2 xf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.z));
              const float2 wf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.w));
              const float2 xf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.w));
              acc = fmaf(xf0.x, wf0.x, acc);
              acc = fmaf(xf0.y, wf0.y, acc);
              acc = fmaf(xf1.x, wf1.x, acc);
              acc = fmaf(xf1.y, wf1.y, acc);
              acc = fmaf(xf2.x, wf2.x, acc);
              acc = fmaf(xf2.y, wf2.y, acc);
              acc = fmaf(xf3.x, wf3.x, acc);
              acc = fmaf(xf3.y, wf3.y, acc);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              acc += __shfl_down_sync(0xffffffffU, acc, offset);
            }
            if (lane == 0) partials[0][warp] = acc;
            __syncthreads();
            if (warp == 0) {
              float v = lane < SplitK ? partials[0][lane] : 0.0f;
#pragma unroll
              for (int offset = 8; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffU, v, offset);
              }
              if (lane == 0) {
                const half out_h = __float2half(v);
                if constexpr (SplitOutputs) {
                  if (ba_row < ba_n / 2)
                    b_output[ba_row] = out_h;
                  else
                    a_output[ba_row - ba_n / 2] = out_h;
                } else {
                  ba_output[ba_row] = out_h;
                }
              }
            }
          } else {
            if (tok < tok_cnt) {
              const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
              const uint4* x_u4 = reinterpret_cast<const uint4*>(
                  input + static_cast<size_t>(tok) * k);
              for (int idx = hw * 32 + lane; idx < n_u4; idx += 64) {
                const uint4 w4 = __ldg(w_u4 + idx);
                const uint4 x4 = __ldg(x_u4 + idx);
                const float2 wf0 =
                    __half22float2(*reinterpret_cast<const half2*>(&w4.x));
                const float2 xf0 =
                    __half22float2(*reinterpret_cast<const half2*>(&x4.x));
                const float2 wf1 =
                    __half22float2(*reinterpret_cast<const half2*>(&w4.y));
                const float2 xf1 =
                    __half22float2(*reinterpret_cast<const half2*>(&x4.y));
                const float2 wf2 =
                    __half22float2(*reinterpret_cast<const half2*>(&w4.z));
                const float2 xf2 =
                    __half22float2(*reinterpret_cast<const half2*>(&x4.z));
                const float2 wf3 =
                    __half22float2(*reinterpret_cast<const half2*>(&w4.w));
                const float2 xf3 =
                    __half22float2(*reinterpret_cast<const half2*>(&x4.w));
                acc = fmaf(xf0.x, wf0.x, acc);
                acc = fmaf(xf0.y, wf0.y, acc);
                acc = fmaf(xf1.x, wf1.x, acc);
                acc = fmaf(xf1.y, wf1.y, acc);
                acc = fmaf(xf2.x, wf2.x, acc);
                acc = fmaf(xf2.y, wf2.y, acc);
                acc = fmaf(xf3.x, wf3.x, acc);
                acc = fmaf(xf3.y, wf3.y, acc);
              }
#pragma unroll
              for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffU, acc, offset);
              }
              if (lane == 0) partials[8 + tok][hw] = acc;
            }
            __syncthreads();
            if (threadIdx.x < tok_cnt) {
              const int t_out = threadIdx.x;
              const half out_h =
                  __float2half(partials[8 + t_out][0] + partials[8 + t_out][1]);
              if constexpr (SplitOutputs) {
                if (ba_row < ba_n / 2) {
                  b_output[static_cast<size_t>(t_out) * (ba_n / 2) + ba_row] =
                      out_h;
                } else {
                  a_output[static_cast<size_t>(t_out) * (ba_n / 2) + ba_row -
                           ba_n / 2] = out_h;
                }
              } else {
                ba_output[static_cast<size_t>(t_out) * ba_n + ba_row] = out_h;
              }
            }
          }
        }
      }
      return;
    }
  }
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const int tiles_n32 = n >> 5;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* scale_ptr = group_scales + tile;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][chain][i] = 0.0f;
      }
    }
  }
  const int col = tile * 32 + qpn8_col_from_lane(lane);
  const half* row_group_scale_ptr = group_scales + col;
  const bool hoist_row_group = RowGroupInt8 && (k == SplitK * 128);
  const bool hoist_channel = (!RowGroupInt8) && channel_scales;
  const bool hoist_block =
      (!RowGroupInt8) && (!channel_scales) && (k == SplitK * 128);
  const bool skip_inner_scale = hoist_row_group || hoist_channel || hoist_block;
  int loaded_scale_group = -1;
  half loaded_scale = __float2half(0.0f);
  if constexpr (RowGroupInt8) {
    if (hoist_row_group) {
      s_rg_sc[warp][lane] = __half2float(__ldg(
          group_scales + static_cast<size_t>(warp) * n + tile * 32 + lane));
    }
  } else if (hoist_block && lane == 0) {
    s_blk_sc[warp] =
        __half2float(__ldg(scale_ptr + static_cast<size_t>(warp) * tiles_n32));
  }
  uint4 prefetched = make_uint4(0, 0, 0, 0);
  if constexpr (PrefetchCodes) {
    prefetched = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
  }
  const half* single_input_row =
      (RowTiles == 1 && m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
          : nullptr;

  if (skip_inner_scale) {
#pragma unroll 4
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      const uint4 packed =
          PrefetchCodes ? prefetched
                        : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      uint4 next = make_uint4(0, 0, 0, 0);
      if constexpr (PrefetchCodes) {
        if (group + 1 < group_begin + groups_per_warp) {
          next = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
        }
      }
      uint4 single_in01 = make_uint4(0, 0, 0, 0);
      uint4 single_in23 = make_uint4(0, 0, 0, 0);
      if constexpr (RowTiles == 1) {
        if (single_input_row != nullptr) {
          single_in01 = __ldg(
              reinterpret_cast<const uint4*>(single_input_row + group * 16));
          single_in23 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                             group * 16 + 8));
        }
      }
      half2 weights[8];
      if constexpr (RowGroupInt8) {
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else if constexpr (FastDecoder) {
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else {
        fp8x8_to_half2x4(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4(make_uint2(packed.z, packed.w), weights + 4);
      }
      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
      for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
        uint4 input01 = single_in01;
        uint4 input23 = single_in23;
        if constexpr (RowTiles != 1) {
          const int input_row_idx = row_tile * 8 + row;
          if (input_row_idx < m) {
            const half* input_row =
                input + static_cast<size_t>(input_row_idx) * k;
            input01 =
                __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
            input23 = __ldg(
                reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
          }
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2],
                            b[3]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4],
                            b[5]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6],
                            b[7]);
      }
      if constexpr (PrefetchCodes) {
        prefetched = next;
      }
    }
  } else {
#pragma unroll 4
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      const int scale_group = group >> 3;
      if constexpr (RowGroupInt8) {
        if (scale_group != loaded_scale_group) {
          loaded_scale =
              __ldg(row_group_scale_ptr + static_cast<size_t>(scale_group) * n);
          loaded_scale_group = scale_group;
        }
      } else if (scale_group != loaded_scale_group) {
        loaded_scale =
            __ldg(scale_ptr + static_cast<size_t>(scale_group) * tiles_n32);
        loaded_scale_group = scale_group;
      }

      const uint4 packed =
          PrefetchCodes ? prefetched
                        : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      uint4 next = make_uint4(0, 0, 0, 0);
      if constexpr (PrefetchCodes) {
        if (group + 1 < group_begin + groups_per_warp) {
          next = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
        }
      }
      half2 weights[8];
      if constexpr (RowGroupInt8) {
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else if constexpr (FastDecoder) {
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else {
        fp8x8_to_half2x4(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4(make_uint2(packed.z, packed.w), weights + 4);
      }

      const half2 scale2 = __halves2half2(loaded_scale, loaded_scale);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        weights[i] = __hmul2(weights[i], scale2);
      }

      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
      for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if constexpr (RowTiles == 1) {
          if (single_input_row != nullptr) {
            input01 = __ldg(
                reinterpret_cast<const uint4*>(single_input_row + group * 16));
            input23 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                           group * 16 + 8));
          }
        } else {
          const int input_row_idx = row_tile * 8 + row;
          if (input_row_idx < m) {
            const half* input_row =
                input + static_cast<size_t>(input_row_idx) * k;
            input01 =
                __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
            input23 = __ldg(
                reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
          }
        }

        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2],
                            b[3]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4],
                            b[5]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6],
                            b[7]);
      }
      if constexpr (PrefetchCodes) {
        prefetched = next;
      }
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][0][i] += accum[row_tile][chain][i];
      }
    }
  }

  if constexpr (M1Only) {
    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int i = pair * 4 + offset;
          const int output_col =
              offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          partials[warp][quadpair * 8 + output_col] = accum[0][0][i];
        }
      }
    }
  } else {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int output_row =
            row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partials[warp][output_row * 33 + quadpair * 8 + output_col] =
            accum[row_tile][0][i];
      }
    }
  }
  __syncthreads();

  constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
  for (int element = threadIdx.x; element < kOutputElements;
       element += blockDim.x) {
    float value = 0.0f;
    const int c_idx = M1Only ? element : (element & 31);
    const int p_idx = M1Only ? element : ((element >> 5) * 33 + c_idx);
    if constexpr (RowGroupInt8) {
      if (hoist_row_group) {
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
          value = fmaf(partials[k_warp][p_idx], s_rg_sc[k_warp][c_idx], value);
        }
      } else {
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
          value += partials[k_warp][p_idx];
        }
      }
    } else if (hoist_block) {
#pragma unroll
      for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
        value = fmaf(partials[k_warp][p_idx], s_blk_sc[k_warp], value);
      }
    } else {
#pragma unroll
      for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
        value += partials[k_warp][p_idx];
      }
      if (hoist_channel) {
        value *= __half2float(__ldg(group_scales + tile * 32 + c_idx));
      }
    }
    if constexpr (M1Only) {
      const int output_col = tile * 32 + element;
      if constexpr (SplitOutputs) {
        if (output_col < qkv_n) {
          output[output_col] = __float2half(value);
        } else {
          z_output[output_col - qkv_n] = __float2half(value);
        }
      } else {
        output[output_col] = __float2half(value);
      }
    } else {
      const int output_row = element >> 5;
      const int output_col = element & 31;
      if (output_row < m) {
        const int col = tile * 32 + output_col;
        if constexpr (SplitOutputs) {
          if (col < qkv_n) {
            output[static_cast<size_t>(output_row) * qkv_n + col] =
                __float2half(value);
          } else {
            z_output[static_cast<size_t>(output_row) * (n - qkv_n) + col -
                     qkv_n] = __float2half(value);
          }
        } else {
          output[static_cast<size_t>(output_row) * n + col] =
              __float2half(value);
        }
      }
    }
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1, bool RowGroupInt8 = false>
void launch_fp8_qpn8_sm70(const uint8_t* codes, const half* group_scales,
                          const half* input, half* output, int n, int k, int m,
                          bool channel_scales, cudaStream_t stream) {
  fp8_qpn8_sm70_kernel<SplitK, NAcc, FastDecoder, PrefetchCodes, M1Only, false,
                       false, RowTiles, RowGroupInt8>
      <<<(n / 32), (32 * SplitK), 0, stream>>>(
          codes, group_scales, input, output, nullptr, nullptr, nullptr,
          nullptr, nullptr, 0, n, n, k, m, channel_scales);
}

// Branchless K=2048 SplitK=8 exact-__hmul2 kernel for RowGroupInt8 (e.g. LM
// Head, M <= 8, N % 32 == 0, K == 2048). Prefetches both K=128 block scales
// before the K-loop and splits the 16 K=16 steps into two unrolled 8-step
// phases with zero branch/reload overhead while preserving bit-exact in-loop
// __hmul2 and FP32 accumulation order (required by bounded LM head).
__global__ void int8_qpn8_sk8_k2048_exact_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m) {
  alignas(16) __shared__ float partials[8][8 * 33];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int gb = warp * 16;
  const uint4* cp = reinterpret_cast<const uint4*>(codes) +
                    (static_cast<size_t>(tile) * groups_k16 + gb) * 32 + lane;
  const half* xp =
      (m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k + gb * 16)
          : nullptr;
  const int col = quadpair * 8 + row;
  const half h0 =
      __ldg(group_scales + static_cast<size_t>(warp * 2) * n + tile * 32 + col);
  const half h1 = __ldg(group_scales + static_cast<size_t>(warp * 2 + 1) * n +
                        tile * 32 + col);
  const half2 s0 = __halves2half2(h0, h0);
  const half2 s1 = __halves2half2(h1, h1);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    uint4 in01 = make_uint4(0, 0, 0, 0);
    uint4 in23 = make_uint4(0, 0, 0, 0);
    if (xp != nullptr) {
      in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
      in23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    }
    half2 w[8];
    int8x8_to_half2x4_fast(make_uint2(cur_p.x, cur_p.y), w);
    int8x8_to_half2x4_fast(make_uint2(cur_p.z, cur_p.w), w + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], s0);
    const unsigned* b = reinterpret_cast<const unsigned*>(w);
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
    VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
  }
#pragma unroll 4
  for (int step = 8; step < 16; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    uint4 in01 = make_uint4(0, 0, 0, 0);
    uint4 in23 = make_uint4(0, 0, 0, 0);
    if (xp != nullptr) {
      in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
      in23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    }
    half2 w[8];
    int8x8_to_half2x4_fast(make_uint2(cur_p.x, cur_p.y), w);
    int8x8_to_half2x4_fast(make_uint2(cur_p.z, cur_p.w), w + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], s1);
    const unsigned* b = reinterpret_cast<const unsigned*>(w);
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
    VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[warp][output_row * 33 + quadpair * 8 + output_col] = accum[i];
  }
  __syncthreads();
  const int r = threadIdx.x >> 5;
  const int c = threadIdx.x & 31;
  if (r < m) {
    const int p_idx = r * 33 + c;
    float val = 0.0f;
#pragma unroll
    for (int kw = 0; kw < 8; ++kw) {
      val += partials[kw][p_idx];
    }
    output[static_cast<size_t>(r) * n + tile * 32 + c] = __float2half(val);
  }
}

// Zero-atomic Tile=16, Warps=8 (256 threads, SplitK=16 via 2 K-splits per
// warp) RowGroupInt8 GEMM for K=2048, M <= 8, N % 32 == 0. Doubles CTA count
// (e.g. GDN 96->192+8=200 CTAs, QSA 100->200 CTAs) and achieves 5 CTAs/SM
// occupancy (48 regs, 9728 B SMEM, 0 spill) while preserving bit-exact FP32
// hoisted-scale reduction order against SplitK=16 Tile=32.
template <bool FusedBA, bool SplitOutputs, int BaPerCta = 2>
__global__ void __launch_bounds__(256, 5) int8_qpn8_tile16_w8_k2048_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ z_output, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n,
    int qkv_n, int n, int k, int m) {
  alignas(16) __shared__ float partials[16][8 * 17];  // 8704 B
  __shared__ float s_rg_sc[16][16];                   // 1024 B
  static_assert(sizeof(partials) >= 2 * 256 * sizeof(uint4),
                "partials must hold two K=2048 FP16 b/a weight rows");

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (blockIdx.x >= qpn_ctas) {
      const int ba_cta = blockIdx.x - qpn_ctas;
      const int row_base = ba_cta * BaPerCta;
      const int n_u4 = k >> 3;
      uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0]);
      if constexpr (BaPerCta == 1) {
        const int ba_row = row_base;
        if (ba_row < ba_n) {
          const uint4* w_u4 = reinterpret_cast<const uint4*>(
              ba_weight + static_cast<size_t>(ba_row) * k);
          if (threadIdx.x < n_u4) s_w4[threadIdx.x] = __ldg(w_u4 + threadIdx.x);
          __syncthreads();
          if (warp < m) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(
                input + static_cast<size_t>(warp) * k);
            float acc = 0.0f;
#pragma unroll 4
            for (int idx = lane; idx < n_u4; idx += 32) {
              const uint4 w4 = s_w4[idx];
              const uint4 x4 = __ldg(x_u4 + idx);
              const float2 wf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.x));
              const float2 xf0 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.x));
              const float2 wf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.y));
              const float2 xf1 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.y));
              const float2 wf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.z));
              const float2 xf2 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.z));
              const float2 wf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4.w));
              const float2 xf3 =
                  __half22float2(*reinterpret_cast<const half2*>(&x4.w));
              acc = fmaf(xf0.x, wf0.x, acc);
              acc = fmaf(xf0.y, wf0.y, acc);
              acc = fmaf(xf1.x, wf1.x, acc);
              acc = fmaf(xf1.y, wf1.y, acc);
              acc = fmaf(xf2.x, wf2.x, acc);
              acc = fmaf(xf2.y, wf2.y, acc);
              acc = fmaf(xf3.x, wf3.x, acc);
              acc = fmaf(xf3.y, wf3.y, acc);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              acc += __shfl_down_sync(0xffffffffU, acc, offset);
            }
            if (lane == 0) {
              const half out_h = __float2half(acc);
              if (ba_row < (ba_n >> 1)) {
                b_output[static_cast<size_t>(warp) * (ba_n >> 1) + ba_row] =
                    out_h;
              } else {
                a_output[static_cast<size_t>(warp) * (ba_n >> 1) + ba_row -
                         (ba_n >> 1)] = out_h;
              }
            }
          }
        }
      } else {
        const int r0 = row_base;
        const int r1 = row_base + 1;
        if (r0 < ba_n && threadIdx.x < n_u4) {
          s_w4[threadIdx.x] =
              __ldg(reinterpret_cast<const uint4*>(
                        ba_weight + static_cast<size_t>(r0) * k) +
                    threadIdx.x);
        }
        if (r1 < ba_n && threadIdx.x < n_u4) {
          s_w4[256 + threadIdx.x] =
              __ldg(reinterpret_cast<const uint4*>(
                        ba_weight + static_cast<size_t>(r1) * k) +
                    threadIdx.x);
        }
        __syncthreads();
        if (warp < m) {
          const uint4* x_u4 = reinterpret_cast<const uint4*>(
              input + static_cast<size_t>(warp) * k);
          float acc0 = 0.0f;
          float acc1 = 0.0f;
#pragma unroll 4
          for (int idx = lane; idx < n_u4; idx += 32) {
            const uint4 x4 = __ldg(x_u4 + idx);
            const float2 xf0 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.x));
            const float2 xf1 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.y));
            const float2 xf2 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.z));
            const float2 xf3 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.w));
            const uint4 w4a = s_w4[idx];
            const float2 w00 =
                __half22float2(*reinterpret_cast<const half2*>(&w4a.x));
            const float2 w01 =
                __half22float2(*reinterpret_cast<const half2*>(&w4a.y));
            const float2 w02 =
                __half22float2(*reinterpret_cast<const half2*>(&w4a.z));
            const float2 w03 =
                __half22float2(*reinterpret_cast<const half2*>(&w4a.w));
            acc0 = fmaf(xf0.x, w00.x, acc0);
            acc0 = fmaf(xf0.y, w00.y, acc0);
            acc0 = fmaf(xf1.x, w01.x, acc0);
            acc0 = fmaf(xf1.y, w01.y, acc0);
            acc0 = fmaf(xf2.x, w02.x, acc0);
            acc0 = fmaf(xf2.y, w02.y, acc0);
            acc0 = fmaf(xf3.x, w03.x, acc0);
            acc0 = fmaf(xf3.y, w03.y, acc0);
            if (r1 < ba_n) {
              const uint4 w4b = s_w4[256 + idx];
              const float2 w10 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4b.x));
              const float2 w11 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4b.y));
              const float2 w12 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4b.z));
              const float2 w13 =
                  __half22float2(*reinterpret_cast<const half2*>(&w4b.w));
              acc1 = fmaf(xf0.x, w10.x, acc1);
              acc1 = fmaf(xf0.y, w10.y, acc1);
              acc1 = fmaf(xf1.x, w11.x, acc1);
              acc1 = fmaf(xf1.y, w11.y, acc1);
              acc1 = fmaf(xf2.x, w12.x, acc1);
              acc1 = fmaf(xf2.y, w12.y, acc1);
              acc1 = fmaf(xf3.x, w13.x, acc1);
              acc1 = fmaf(xf3.y, w13.y, acc1);
            }
          }
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffU, acc0, offset);
            acc1 += __shfl_down_sync(0xffffffffU, acc1, offset);
          }
          if (lane == 0) {
            const int half_ba = ba_n >> 1;
            if (r0 < ba_n) {
              const half h0 = __float2half(acc0);
              if (r0 < half_ba) {
                b_output[static_cast<size_t>(warp) * half_ba + r0] = h0;
              } else {
                a_output[static_cast<size_t>(warp) * half_ba + r0 - half_ba] =
                    h0;
              }
            }
            if (r1 < ba_n) {
              const half h1 = __float2half(acc1);
              if (r1 < half_ba) {
                b_output[static_cast<size_t>(warp) * half_ba + r1] = h1;
              } else {
                a_output[static_cast<size_t>(warp) * half_ba + r1 - half_ba] =
                    h1;
              }
            }
          }
        }
      }
      return;
    }
  }

  const int tile32 = blockIdx.x >> 1;
  const int half_out = blockIdx.x & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int groups_k16 = k >> 4;
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 + lane_code;
  const half* xp =
      (m > 0) ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k +
                 group_begin * 16)
              : nullptr;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    uint4 in01 = make_uint4(0, 0, 0, 0);
    uint4 in23 = make_uint4(0, 0, 0, 0);
    if (xp != nullptr) {
      in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
      in23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    }
    half2 w[8];
    int8x8_to_half2x4_fast(make_uint2(cur_p.x, cur_p.y), w);
    int8x8_to_half2x4_fast(make_uint2(cur_p.z, cur_p.w), w + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(w);
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
    VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (threadIdx.x < 128) {
    const int r = threadIdx.x >> 4;
    const int c = threadIdx.x & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      const int col = col_base + c;
      if constexpr (SplitOutputs) {
        if (col < qkv_n) {
          output[static_cast<size_t>(r) * qkv_n + col] = __float2half(val);
        } else {
          z_output[static_cast<size_t>(r) * (n - qkv_n) + col - qkv_n] =
              __float2half(val);
        }
      } else {
        output[static_cast<size_t>(r) * n + col] = __float2half(val);
      }
    }
  }
}

// Multi-CTA Split-K QPN8 kernel for SM70 (M <= 8, N <= 6144, N/32 * CtaSplits
// <= 384). Eliminates SM starvation on small-N projections (DFlash2 fc/conv/
// qkv/kv/selector) and boosts GDN in_proj + QSA qkv to a single full wave
// across V100's 80 SMs with 4-6 CTAs/SM occupancy (NAcc=1, REG <= 44,
// STACK: 0) and deterministic L2-resident (384 KB) partial reduction.
constexpr int kMaxCtaSkTiles = 192;
constexpr int kMaxCtaSkSlots = 512;
__device__ float g_qpn8_ctask_part[kMaxCtaSkSlots][256];
__device__ unsigned g_qpn8_ctask_done[kMaxCtaSkTiles];

__device__ __forceinline__ void qpn8_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float qpn8_ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned qpn8_atom_add_acq_rel(unsigned* p,
                                                          unsigned v) {
  unsigned r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

template <int Warps, int CtaSplits, bool FusedBA = false,
          bool SplitOutputs = false, bool RowGroupInt8 = false,
          bool MultiKb = false, int FixedGroups = 0>
__global__ void __launch_bounds__(
    Warps * 32,
    Warps <= 4 ? (FusedBA ? 6 : 8)
               : (Warps <= 8 ? ((!MultiKb && FixedGroups == 0) ? 3 : 4) : 2))
    fp8_qpn8_splitk_cta_sm70_kernel(
        const uint8_t* __restrict__ codes,
        const half* __restrict__ group_scales, const half* __restrict__ input,
        half* __restrict__ output, half* __restrict__ z_output,
        const half* __restrict__ ba_weight, half* __restrict__ b_output,
        half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m) {
  static_assert(Warps == 2 || Warps == 4 || Warps == 8,
                "Warps must divide 8 for 256-element tile epilogue");
  static_assert(CtaSplits >= 2 && CtaSplits <= 16,
                "CtaSplits must be in [2, 16]");
  // Pad inner stride to 33 floats to eliminate 4-way SMEM bank conflicts on
  // warp accumulator scatter while preserving 16B alignment at
  // &partials[0][0][0].
  alignas(16) __shared__ float partials[Warps][8][33];
  __shared__ float s_rg_sc[(RowGroupInt8 && !MultiKb) ? Warps : 1]
                          [(RowGroupInt8 && !MultiKb) ? 32 : 1];
  __shared__ bool s_is_last;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qpn_tiles = n >> 5;
  const int total_qpn_ctas = qpn_tiles * CtaSplits;

  if constexpr (FusedBA) {
    if (blockIdx.x >= total_qpn_ctas) {
      const int ba_row = blockIdx.x - total_qpn_ctas;
      if (ba_row < ba_n) {
        // Warps == 8 (256 threads), k == 2048 (256 uint4s):
        // Load entire ba_weight row once into SMEM (4 KB <= partials),
        // then 1 warp per token -> zero second __syncthreads()!
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            ba_weight + static_cast<size_t>(ba_row) * k);
        uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0][0]);
        const int n_u4 = k >> 3;
        for (int idx = threadIdx.x; idx < n_u4; idx += blockDim.x) {
          s_w4[idx] = __ldg(w_u4 + idx);
        }
        __syncthreads();
        for (int tok = warp; tok < m; tok += Warps) {
          const uint4* x_u4 = reinterpret_cast<const uint4*>(
              input + static_cast<size_t>(tok) * k);
          float acc = 0.0f;
#pragma unroll 2
          for (int idx = lane; idx < n_u4; idx += 32) {
            const uint4 w4 = s_w4[idx];
            const uint4 x4 = __ldg(x_u4 + idx);
            const float2 wf0 =
                __half22float2(*reinterpret_cast<const half2*>(&w4.x));
            const float2 xf0 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.x));
            const float2 wf1 =
                __half22float2(*reinterpret_cast<const half2*>(&w4.y));
            const float2 xf1 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.y));
            const float2 wf2 =
                __half22float2(*reinterpret_cast<const half2*>(&w4.z));
            const float2 xf2 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.z));
            const float2 wf3 =
                __half22float2(*reinterpret_cast<const half2*>(&w4.w));
            const float2 xf3 =
                __half22float2(*reinterpret_cast<const half2*>(&x4.w));
            acc = fmaf(xf0.x, wf0.x, acc);
            acc = fmaf(xf0.y, wf0.y, acc);
            acc = fmaf(xf1.x, wf1.x, acc);
            acc = fmaf(xf1.y, wf1.y, acc);
            acc = fmaf(xf2.x, wf2.x, acc);
            acc = fmaf(xf2.y, wf2.y, acc);
            acc = fmaf(xf3.x, wf3.x, acc);
            acc = fmaf(xf3.y, wf3.y, acc);
          }
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffU, acc, offset);
          }
          if (lane == 0) {
            const half out_h = __float2half(acc);
            if constexpr (SplitOutputs) {
              if (ba_row < ba_n / 2) {
                b_output[static_cast<size_t>(tok) * (ba_n / 2) + ba_row] =
                    out_h;
              } else {
                a_output[static_cast<size_t>(tok) * (ba_n / 2) + ba_row -
                         ba_n / 2] = out_h;
              }
            } else {
              a_output[static_cast<size_t>(tok) * ba_n + ba_row] = out_h;
            }
          }
        }
      }
      return;
    }
  }

  const int tile = blockIdx.x / CtaSplits;
  const int cta_s = blockIdx.x - tile * CtaSplits;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  constexpr int kTotalSplits = Warps * CtaSplits;
  const int groups_per_warp = groups_k16 / kTotalSplits;
  const int global_w = cta_s * Warps + warp;
  const int group_begin = global_w * groups_per_warp;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* single_input_row =
      (m > 0) ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
              : nullptr;

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  half rg_sc_h = __float2half(0.0f);
  if constexpr (RowGroupInt8 && MultiKb) {
    const int kb_per_warp = (k >> 7) / kTotalSplits;
    const int kb_begin = global_w * kb_per_warp;
    const int c0 = quadpair * 8 + (((lane >> 1) & 1) << 1);
    for (int kbl = 0; kbl < kb_per_warp; ++kbl) {
      const int kb = kb_begin + kbl;
      const half sc_h =
          __ldg(group_scales + static_cast<size_t>(kb) * n + tile * 32 + lane);
      float blk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const int gb = kb * 8;
      uint4 packed = __ldcs(code_ptr + static_cast<size_t>(gb) * 32);
#pragma unroll 4
      for (int step = 0; step < 8; ++step) {
        const int group = gb + step;
        const uint4 next_packed =
            (step + 1 < 8)
                ? __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32)
                : make_uint4(0, 0, 0, 0);
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (single_input_row != nullptr) {
          input01 = __ldg(
              reinterpret_cast<const uint4*>(single_input_row + group * 16));
          input23 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                         group * 16 + 8));
        }
        half2 weights[8];
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(blk, a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(blk, a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(blk, a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(blk, a1[2], a1[3], b[6], b[7]);
        packed = next_packed;
      }
      const float sc_lane = __half2float(sc_h);
      const float s0 = __shfl_sync(0xffffffffu, sc_lane, c0);
      const float s1 = __shfl_sync(0xffffffffu, sc_lane, c0 + 1);
      const float s4 = __shfl_sync(0xffffffffu, sc_lane, c0 + 4);
      const float s5 = __shfl_sync(0xffffffffu, sc_lane, c0 + 5);
      accum[0] = fmaf(blk[0], s0, accum[0]);
      accum[1] = fmaf(blk[1], s1, accum[1]);
      accum[2] = fmaf(blk[2], s0, accum[2]);
      accum[3] = fmaf(blk[3], s1, accum[3]);
      accum[4] = fmaf(blk[4], s4, accum[4]);
      accum[5] = fmaf(blk[5], s5, accum[5]);
      accum[6] = fmaf(blk[6], s4, accum[6]);
      accum[7] = fmaf(blk[7], s5, accum[7]);
    }
  } else {
    const int group_end = group_begin + groups_per_warp;
    if constexpr (RowGroupInt8) {
      // Caller guarantees k == kTotalSplits * 128 so each warp owns 1 K=128
      // block (8 groups of K=16). Issue scale load before the K-loop and store
      // to SMEM after the K-loop so its HBM2 latency is hidden behind MMA.
      rg_sc_h = __ldg(group_scales + static_cast<size_t>(global_w) * n +
                      tile * 32 + lane);
      const uint4* cp = code_ptr + static_cast<size_t>(group_begin) * 32;
      const half* xp = (single_input_row != nullptr)
                           ? (single_input_row + group_begin * 16)
                           : nullptr;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint4 packed = __ldcs(cp + static_cast<size_t>(step) * 32);
        half2 weights[8];
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (xp != nullptr) {
          input01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
          input23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
        }
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
      }
      s_rg_sc[warp][lane] = __half2float(rg_sc_h);
    } else if constexpr (FixedGroups > 0) {
      const uint4* cp = code_ptr + static_cast<size_t>(group_begin) * 32;
      const half* xp = (single_input_row != nullptr)
                           ? (single_input_row + group_begin * 16)
                           : nullptr;
#pragma unroll
      for (int step = 0; step < FixedGroups; ++step) {
        const uint4 packed = __ldcs(cp + static_cast<size_t>(step) * 32);
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (xp != nullptr) {
          input01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
          input23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
        }
        half2 weights[8];
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
      }
    } else if (groups_per_warp == 8) {
      uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
      const uint4* cp = code_ptr + static_cast<size_t>(group_begin) * 32;
      const half* xp = (single_input_row != nullptr)
                           ? (single_input_row + group_begin * 16)
                           : nullptr;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint4 next_packed =
            (step + 1 < 8) ? __ldcs(cp + static_cast<size_t>(step + 1) * 32)
                           : make_uint4(0, 0, 0, 0);
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (xp != nullptr) {
          input01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
          input23 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
        }
        half2 weights[8];
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
        packed = next_packed;
      }
    } else {
      uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
#pragma unroll 4
      for (int group = group_begin; group < group_end; ++group) {
        const uint4 next_packed =
            (group + 1 < group_end)
                ? __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32)
                : make_uint4(0, 0, 0, 0);
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (single_input_row != nullptr) {
          input01 = __ldg(
              reinterpret_cast<const uint4*>(single_input_row + group * 16));
          input23 = __ldg(reinterpret_cast<const uint4*>(single_input_row +
                                                         group * 16 + 8));
        }
        half2 weights[8];
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
        packed = next_packed;
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[warp][output_row][quadpair * 8 + output_col] = accum[i];
  }
  __syncthreads();

  constexpr int kStride = Warps * 32;
  constexpr int kIters = 256 / kStride;
  float my_vals[kIters];
  const int my_slot = tile * CtaSplits + cta_s;
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int el = it * kStride + threadIdx.x;
    const int rr = el >> 5;
    const int c_idx = el & 31;
    float v = 0.0f;
    if constexpr (RowGroupInt8 && !MultiKb) {
#pragma unroll
      for (int kw = 0; kw < Warps; ++kw) {
        v = fmaf(partials[kw][rr][c_idx], s_rg_sc[kw][c_idx], v);
      }
    } else {
#pragma unroll
      for (int kw = 0; kw < Warps; ++kw) {
        v += partials[kw][rr][c_idx];
      }
    }
    my_vals[it] = v;
    qpn8_stcg_f32(&g_qpn8_ctask_part[my_slot][el], v);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned prev = qpn8_atom_add_acq_rel(&g_qpn8_ctask_done[tile], 1u);
    s_is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
    if (s_is_last) atomicExch(&g_qpn8_ctask_done[tile], 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int el = it * kStride + threadIdx.x;
    const int output_row = el >> 5;
    if (output_row < m) {
      const int output_col = el & 31;
      float total = 0.0f;
#pragma unroll
      for (int cs = 0; cs < CtaSplits; ++cs) {
        total +=
            (cs == cta_s)
                ? my_vals[it]
                : qpn8_ldcg_f32(&g_qpn8_ctask_part[tile * CtaSplits + cs][el]);
      }
      const int col = tile * 32 + output_col;
      if constexpr (!RowGroupInt8) {
        total *= __half2float(__ldg(group_scales + col));
      }
      if constexpr (SplitOutputs) {
        if (col < qkv_n) {
          output[static_cast<size_t>(output_row) * qkv_n + col] =
              __float2half(total);
        } else {
          z_output[static_cast<size_t>(output_row) * (n - qkv_n) + col -
                   qkv_n] = __float2half(total);
        }
      } else {
        output[static_cast<size_t>(output_row) * n + col] = __float2half(total);
      }
    }
  }
}

// High-throughput WMMA m16n16k16 signed-INT8 QPN8 kernel for 9 <= M <= 64
// (RowTiles16 in {1, 2, 3, 4}, TileCols in {16, 32}, 256 threads/CTA).
// Each [16_n, 16_k] weight tile is dequantized ONCE into warp-private SMEM
// (bit-exact with Int8RowGroupPairReader / fp8_qpn8_dequantize_sm70_kernel) and
// multiplied against all RowTiles16 wmma::matrix_a<row_major, 16, 16, 16, half>
// input tiles directly from L1/L2 (zero pack_k16_input kernel launch).
constexpr int kMaxWmmaSkTiles = 80;
constexpr int kMaxWmmaSkSlots = 128;
__device__ float g_qpn8_wmma_part[kMaxWmmaSkSlots][64 * 16];
__device__ unsigned g_qpn8_wmma_done[kMaxWmmaSkTiles];

template <int TileCols>
struct __align__(16) WmmaQpn8Smem {
  static constexpr int kWStride = 24;
  static constexpr int kRStride = (TileCols == 32) ? 36 : 20;
  union {
    struct {
      half w[8][TileCols][kWStride];
      half a[8][16][16];
    };
    float red[8][16][kRStride];
  };
  bool is_last;
};

template <int RowTiles16, int TileCols, int CtaSplits = 1,
          bool SplitOutputs = false, bool FusedBA = false>
__global__ void __launch_bounds__(256, 2) int8_qpn8_wmma_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ z_output, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n,
    int qkv_n, int n, int k, int m) {
  static_assert(RowTiles16 >= 1 && RowTiles16 <= 4,
                "WMMA QPN8 supports 1..4 16-row tiles (M <= 64)");
  static_assert(TileCols == 16 || TileCols == 32,
                "WMMA QPN8 supports 16 or 32 columns per CTA");
  static_assert(CtaSplits == 1 || TileCols == 16,
                "Multi-CTA split-K uses TileCols == 16");

  using Smem = WmmaQpn8Smem<TileCols>;
  __shared__ Smem smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qpn_tiles = n / TileCols;
  const int total_qpn_ctas = qpn_tiles * CtaSplits;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);
  const int r_half = lane >> 1;
  const int c_half = (lane & 1) << 3;

  if constexpr (FusedBA) {
    if (blockIdx.x >= total_qpn_ctas) {
      const int ba_cta = blockIdx.x - total_qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int groups_k16 = k >> 4;
      const int groups_per_warp = groups_k16 >> 3;
      const int group_begin = warp * groups_per_warp;
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0);

      nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
          ba_acc[RowTiles16];
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::fill_fragment(ba_acc[rt], 0.0f);
      }

      for (int group = group_begin; group < group_begin + groups_per_warp;
           ++group) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                               nvcuda::wmma::col_major>
            b_frag;
        if (ba_aligned && ba_col_base + 16 <= ba_n) {
          nvcuda::wmma::load_matrix_sync(
              b_frag,
              ba_weight + static_cast<size_t>(ba_col_base) * k + group * 16, k);
        } else {
          uint4 bv = make_uint4(0, 0, 0, 0);
          if (ba_col_base + r_half < ba_n) {
            const half* bp = ba_weight +
                             static_cast<size_t>(ba_col_base + r_half) * k +
                             group * 16 + c_half;
            if (ba_aligned) {
              bv = __ldg(reinterpret_cast<const uint4*>(bp));
            } else {
              half* bh = reinterpret_cast<half*>(&bv);
#pragma unroll
              for (int j = 0; j < 8; ++j) bh[j] = __ldg(bp + j);
            }
          }
          *reinterpret_cast<uint4*>(&smem.w[warp][r_half][c_half]) = bv;
          __syncwarp();
          nvcuda::wmma::load_matrix_sync(b_frag, &smem.w[warp][0][0],
                                         Smem::kWStride);
        }
#pragma unroll
        for (int rt = 0; rt < RowTiles16; ++rt) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                 nvcuda::wmma::row_major>
              a_frag;
          if (in_aligned && rt * 16 + 16 <= m) {
            nvcuda::wmma::load_matrix_sync(
                a_frag, input + static_cast<size_t>(rt * 16) * k + group * 16,
                k);
          } else {
            uint4 av = make_uint4(0, 0, 0, 0);
            if (rt * 16 + r_half < m) {
              const half* ap = input +
                               static_cast<size_t>(rt * 16 + r_half) * k +
                               group * 16 + c_half;
              if (in_aligned) {
                av = __ldg(reinterpret_cast<const uint4*>(ap));
              } else {
                half* ah = reinterpret_cast<half*>(&av);
#pragma unroll
                for (int j = 0; j < 8; ++j) ah[j] = __ldg(ap + j);
              }
            }
            *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) = av;
            __syncwarp();
            nvcuda::wmma::load_matrix_sync(a_frag, &smem.a[warp][0][0], 16);
            __syncwarp();
          }
          nvcuda::wmma::mma_sync(ba_acc[rt], a_frag, b_frag, ba_acc[rt]);
        }
        __syncwarp();
      }

      __syncthreads();
      const int r_l = tid >> 4;
      const int c_l = tid & 15;
      const int out_col = ba_col_base + c_l;
      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], ba_acc[rt],
                                        Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
        __syncthreads();
        const int out_row = rt * 16 + r_l;
        if (out_row < m && out_col < ba_n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          const half val = __float2half(sum);
          if (out_col < half_ba) {
            b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
          } else {
            a_output[static_cast<size_t>(out_row) * half_ba +
                     (out_col - half_ba)] = val;
          }
        }
        if (rt + 1 < RowTiles16) __syncthreads();
      }
      return;
    }
  }

  const int tile_idx = (CtaSplits == 1) ? blockIdx.x : (blockIdx.x / CtaSplits);
  const int cta_s = (CtaSplits == 1) ? 0 : (blockIdx.x - tile_idx * CtaSplits);
  const int col_base = tile_idx * TileCols;
  const int tile32 = col_base >> 5;
  const int groups_k16 = k >> 4;
  constexpr int kTotalSplits = 8 * CtaSplits;
  const int groups_per_warp = groups_k16 / kTotalSplits;
  const int global_w = cta_s * 8 + warp;
  const int group_begin = global_w * groups_per_warp;

  int code_lane = 0;
  int local_col = 0;
  if constexpr (TileCols == 32) {
    code_lane = lane;
    local_col = qpn8_col_from_lane(lane);
  } else {
    const int half_n = (col_base >> 4) & 1;
    code_lane = ((lane & 8) << 1) | (half_n << 3) | (lane & 7);
    local_col = (lane < 16) ? (qpn8_col_from_lane(code_lane) - half_n * 16) : 0;
  }

  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile32) * groups_k16 * 32 +
                          code_lane;
  const half* scale_col_ptr = group_scales + col_base + local_col;

  constexpr int kNTiles16 = TileCols / 16;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
      acc[RowTiles16][kNTiles16];
#pragma unroll
  for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::fill_fragment(acc[rt][nt], 0.0f);
    }
  }

  int loaded_sg = -1;
  half2 scale2 = __float2half2_rn(0.0f);

#pragma unroll 1
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int sg = group >> 3;
    if (sg != loaded_sg) {
      if (TileCols == 32 || lane < 16) {
        const half sh = __ldg(scale_col_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
      }
      loaded_sg = sg;
    }

    if (TileCols == 32 || lane < 16) {
      const uint4 q = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      half2 w_h2[8];
      int8x8_to_half2x4_fast(make_uint2(q.x, q.y), w_h2);
      int8x8_to_half2x4_fast(make_uint2(q.z, q.w), w_h2 + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        w_h2[j] = __hmul2(w_h2[j], scale2);
      }
      half* dst = &smem.w[warp][local_col][0];
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(w_h2);
      *reinterpret_cast<uint4*>(dst + 8) =
          *reinterpret_cast<const uint4*>(w_h2 + 4);
    }
    __syncwarp();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        b_frag[kNTiles16];
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::load_matrix_sync(b_frag[nt], &smem.w[warp][nt * 16][0],
                                     Smem::kWStride);
    }

#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                             nvcuda::wmma::row_major>
          a_frag;
      if (in_aligned && rt * 16 + 16 <= m) {
        nvcuda::wmma::load_matrix_sync(
            a_frag, input + static_cast<size_t>(rt * 16) * k + group * 16, k);
      } else {
        uint4 av = make_uint4(0, 0, 0, 0);
        if (rt * 16 + r_half < m) {
          const half* ap = input + static_cast<size_t>(rt * 16 + r_half) * k +
                           group * 16 + c_half;
          if (in_aligned) {
            av = __ldg(reinterpret_cast<const uint4*>(ap));
          } else {
            half* ah = reinterpret_cast<half*>(&av);
#pragma unroll
            for (int j = 0; j < 8; ++j) ah[j] = __ldg(ap + j);
          }
        }
        *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) = av;
        __syncwarp();
        nvcuda::wmma::load_matrix_sync(a_frag, &smem.a[warp][0][0], 16);
        __syncwarp();
      }
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::mma_sync(acc[rt][nt], a_frag, b_frag[nt], acc[rt][nt]);
      }
    }
    __syncwarp();
  }

  __syncthreads();

  if constexpr (CtaSplits == 1) {
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][nt * 16],
                                        acc[rt][nt], Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
      }
      __syncthreads();
      constexpr int kBandElems = 16 * TileCols;
      constexpr int kIters = kBandElems / 256;
#pragma unroll
      for (int it = 0; it < kIters; ++it) {
        const int el = tid + it * 256;
        const int r_l = (TileCols == 32) ? (el >> 5) : (el >> 4);
        const int c_l = (TileCols == 32) ? (el & 31) : (el & 15);
        const int out_row = rt * 16 + r_l;
        if (out_row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          const half val = __float2half(sum);
          const int col = col_base + c_l;
          if constexpr (SplitOutputs) {
            if (col < qkv_n) {
              output[static_cast<size_t>(out_row) * qkv_n + col] = val;
            } else {
              z_output[static_cast<size_t>(out_row) * (n - qkv_n) +
                       (col - qkv_n)] = val;
            }
          } else {
            output[static_cast<size_t>(out_row) * n + col] = val;
          }
        }
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
  } else {
    const int my_slot = tile_idx * CtaSplits + cta_s;
    const int r_l = tid >> 4;
    const int c_l = tid & 15;
    float my_vals[RowTiles16];
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], acc[rt][0],
                                      Smem::kRStride,
                                      nvcuda::wmma::mem_row_major);
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
      my_vals[rt] = sum;
      if (rt * 16 + r_l < m) {
        qpn8_stcg_f32(&g_qpn8_wmma_part[my_slot][rt * 256 + tid], sum);
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned prev =
          qpn8_atom_add_acq_rel(&g_qpn8_wmma_done[tile_idx], 1u);
      smem.is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
      if (smem.is_last) atomicExch(&g_qpn8_wmma_done[tile_idx], 0u);
    }
    __syncthreads();
    if (!smem.is_last) return;

    const int col = col_base + c_l;
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      const int out_row = rt * 16 + r_l;
      if (out_row < m) {
        float total = 0.0f;
#pragma unroll
        for (int cs = 0; cs < CtaSplits; ++cs) {
          total += (cs == cta_s)
                       ? my_vals[rt]
                       : qpn8_ldcg_f32(&g_qpn8_wmma_part[tile_idx * CtaSplits +
                                                         cs][rt * 256 + tid]);
        }
        const half val = __float2half(total);
        if constexpr (SplitOutputs) {
          if (col < qkv_n) {
            output[static_cast<size_t>(out_row) * qkv_n + col] = val;
          } else {
            z_output[static_cast<size_t>(out_row) * (n - qkv_n) +
                     (col - qkv_n)] = val;
          }
        } else {
          output[static_cast<size_t>(out_row) * n + col] = val;
        }
      }
    }
  }
}

// Zero-SMEM, register-direct PTX mma.sync.m8n8k4 kernel for K=2048 row-group
// INT8 QPN8 at M=9..64 (C=2,4,8). Eliminates per-K-step SMEM round-trip and
// uncached global wmma::load_matrix_sync, cutting GDN/QSA projections by 2-2.5x
// and target/draft LM heads by ~3x while leaving M<=8 100% untouched.
template <int RowGroups, bool SplitOutputs = false, bool FusedBA = false>
__global__ void __launch_bounds__(256, RowGroups <= 4 ? 4 : 2)
    int8_qpn8_m_batch_k2048_kernel(
        const uint8_t* __restrict__ codes,
        const half* __restrict__ group_scales, const half* __restrict__ input,
        half* __restrict__ output, half* __restrict__ z_output,
        const half* __restrict__ ba_weight, half* __restrict__ b_output,
        half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m) {
  static_assert(RowGroups >= 2 && RowGroups <= 8,
                "RowGroups must be in [2, 8] (M <= 64)");
  alignas(16) __shared__ float partials[8][8][33];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qpn_ctas = n >> 5;
  const int groups_k16 = k >> 4;  // 128

  if constexpr (FusedBA) {
    if (blockIdx.x >= qpn_ctas) {
      const int ba_cta = blockIdx.x - qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int half_split = quad >> 1;
      const int local_qp = quad & 1;
      const int split16 = warp * 2 + half_split;
      const int group_begin = split16 * 8;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const bool ba_valid = (ba_col < ba_n);
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0);
      const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);

      float ba_acc[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ba_acc[mg][i] = 0.0f;
      }

      const half* b_row_ptr =
          ba_valid
              ? (ba_weight + static_cast<size_t>(ba_col) * k + group_begin * 16)
              : nullptr;

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0, 0, 0, 0);
        uint4 bw1 = make_uint4(0, 0, 0, 0);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&bw0);
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&bw1);
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = mg * 8 + row;
          uint4 in01 = make_uint4(0, 0, 0, 0);
          uint4 in23 = make_uint4(0, 0, 0, 0);
          if (r_glob < m) {
            const half* xp = input + static_cast<size_t>(r_glob) * k +
                             (group_begin + step) * 16;
            if (in_aligned) {
              in01 = __ldg(reinterpret_cast<const uint4*>(xp));
              in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            } else {
              half* a0h = reinterpret_cast<half*>(&in01);
              half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                a0h[j] = __ldg(xp + j);
                a1h[j] = __ldg(xp + 8 + j);
              }
            }
          }
          const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
          const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a0[0], a0[1], b0[0], b0[1]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a0[2], a0[3], b0[2], b0[3]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a1[0], a1[1], b1[0], b1[1]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a1[2], a1[3], b1[2], b1[3]);
        }
      }

      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_c = local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                            ((i >> 2) << 2));
          partials[warp][out_r][half_split * 16 + out_c] = ba_acc[mg][i];
        }
        __syncthreads();
        if (tid < 128) {
          const int r_loc = tid >> 4;
          const int c_loc = tid & 15;
          const int out_row = mg * 8 + r_loc;
          const int out_col = ba_col_base + c_loc;
          if (out_row < m && out_col < ba_n) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              sum += partials[w][r_loc][c_loc] + partials[w][r_loc][16 + c_loc];
            }
            const half val = __float2half(sum);
            if (out_col < half_ba) {
              b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
            } else {
              a_output[static_cast<size_t>(out_row) * half_ba +
                       (out_col - half_ba)] = val;
            }
          }
        }
        if (mg + 1 < RowGroups) __syncthreads();
      }
      return;
    }
  }

  const int tile32 = blockIdx.x;
  const int col_base = tile32 * 32;
  const int col_in_tile = quad * 8 + row;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);

  const uint4* code_base = reinterpret_cast<const uint4*>(codes) +
                           static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* scale_col_ptr = group_scales + col_base + col_in_tile;

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

#pragma unroll 1
  for (int sub_sg = 0; sub_sg < 2; ++sub_sg) {
    const int sg = warp * 2 + sub_sg;
    const int group_begin = sg * 8;
    const half sh = __ldg(scale_col_ptr + static_cast<size_t>(sg) * n);
    const half2 scale2 = __halves2half2(sh, sh);
    const uint4* cp = code_base + static_cast<size_t>(group_begin) * 32;
    uint4 cur_p = __ldcs(cp);

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
      if (step + 1 < 8) {
        nxt_p = __ldcs(cp + (step + 1) * 32);
      }
      half2 w[8];
      int8x8_to_half2x4_fast(make_uint2(cur_p.x, cur_p.y), w);
      int8x8_to_half2x4_fast(make_uint2(cur_p.z, cur_p.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        w[j] = __hmul2(w[j], scale2);
      }
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int k_off = (group_begin + step) * 16;

#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        const int r_glob = mg * 8 + row;
        uint4 in01 = make_uint4(0, 0, 0, 0);
        uint4 in23 = make_uint4(0, 0, 0, 0);
        if (r_glob < m) {
          const half* xp = input + static_cast<size_t>(r_glob) * k + k_off;
          if (in_aligned) {
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          } else {
            half* a0h = reinterpret_cast<half*>(&in01);
            half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              a0h[j] = __ldg(xp + j);
              a1h[j] = __ldg(xp + 8 + j);
            }
          }
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
      cur_p = nxt_p;
    }
  }

  const int r_loc = tid >> 5;
  const int c_loc = tid & 31;
  const int col = col_base + c_loc;
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[warp][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    const int out_row = mg * 8 + r_loc;
    if (out_row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum += partials[w][r_loc][c_loc];
      }
      const half val = __float2half(sum);
      if constexpr (SplitOutputs) {
        if (col < qkv_n) {
          output[static_cast<size_t>(out_row) * qkv_n + col] = val;
        } else {
          z_output[static_cast<size_t>(out_row) * (n - qkv_n) + (col - qkv_n)] =
              val;
        }
      } else {
        output[static_cast<size_t>(out_row) * n + col] = val;
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// TileCols=16 (160 CTAs for N=2560, 16 K-splits x 8 steps/warp) register-direct
// PTX mma.sync.m8n8k4 kernel for K=2048 row-group INT8 QPN8 at M=9..64.
// Mirrors int8_qpn8_tile16_w8_k2048_kernel (10.96 us @ M=8) across M=16/32/64
// with double-buffered __ldcs and hoisted row pointers for 2-4 CTAs/SM.
template <int RowGroups, bool SplitOutputs = false, bool FusedBA = false>
__global__ void __launch_bounds__(256,
                                  RowGroups <= 2 ? 4 : (RowGroups <= 4 ? 3 : 2))
    int8_qpn8_tile16_m_batch_k2048_kernel(
        const uint8_t* __restrict__ codes,
        const half* __restrict__ group_scales, const half* __restrict__ input,
        half* __restrict__ output, half* __restrict__ z_output,
        const half* __restrict__ ba_weight, half* __restrict__ b_output,
        half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m) {
  static_assert(RowGroups >= 2 && RowGroups <= 8,
                "RowGroups must be in [2, 8] (M <= 64)");
  alignas(16) __shared__ float partials[16][8][17];
  __shared__ float s_rg_sc[16][16];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qpn_ctas = n >> 4;
  const int groups_k16 = k >> 4;  // 128

  if constexpr (FusedBA) {
    if (blockIdx.x >= qpn_ctas) {
      const int ba_cta = blockIdx.x - qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int half_split = quad >> 1;
      const int local_qp = quad & 1;
      const int split16 = warp * 2 + half_split;
      const int group_begin = split16 * 8;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const bool ba_valid = (ba_col < ba_n);
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0);
      const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);

      float ba_acc[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ba_acc[mg][i] = 0.0f;
      }

      const half* b_row_ptr =
          ba_valid
              ? (ba_weight + static_cast<size_t>(ba_col) * k + group_begin * 16)
              : nullptr;

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0, 0, 0, 0);
        uint4 bw1 = make_uint4(0, 0, 0, 0);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&bw0);
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&bw1);
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = mg * 8 + row;
          uint4 in01 = make_uint4(0, 0, 0, 0);
          uint4 in23 = make_uint4(0, 0, 0, 0);
          if (r_glob < m) {
            const half* xp = input + static_cast<size_t>(r_glob) * k +
                             (group_begin + step) * 16;
            if (in_aligned) {
              in01 = __ldg(reinterpret_cast<const uint4*>(xp));
              in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            } else {
              half* a0h = reinterpret_cast<half*>(&in01);
              half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                a0h[j] = __ldg(xp + j);
                a1h[j] = __ldg(xp + 8 + j);
              }
            }
          }
          const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
          const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a0[0], a0[1], b0[0], b0[1]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a0[2], a0[3], b0[2], b0[3]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a1[0], a1[1], b1[0], b1[1]);
          VLLM_SM70_MMA_8N8K4(ba_acc[mg], a1[2], a1[3], b1[2], b1[3]);
        }
      }

      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_c = local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                            ((i >> 2) << 2));
          partials[split16][out_r][out_c] = ba_acc[mg][i];
        }
        __syncthreads();
        if (tid < 128) {
          const int r_loc = tid >> 4;
          const int c_loc = tid & 15;
          const int out_row = mg * 8 + r_loc;
          const int out_col = ba_col_base + c_loc;
          if (out_row < m && out_col < ba_n) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 16; ++s) sum += partials[s][r_loc][c_loc];
            const half val = __float2half(sum);
            if (out_col < half_ba) {
              b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
            } else {
              a_output[static_cast<size_t>(out_row) * half_ba +
                       (out_col - half_ba)] = val;
            }
          }
        }
        if (mg + 1 < RowGroups) __syncthreads();
      }
      return;
    }
  }

  const int tile32 = blockIdx.x >> 1;
  const int half_out = blockIdx.x & 1;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 + lane_code;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);
  s_rg_sc[split][sc_col] = __half2float(sc_h);

  const half* xp_base = input +
                        static_cast<size_t>(row < m ? row : (m - 1)) * k +
                        group_begin * 16;

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  uint4 cur_p = __ldcs(cp);
#pragma unroll 1
  for (int step = 0; step < 8; ++step) {
    uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
    if (step + 1 < 8) nxt_p = __ldcs(cp + (step + 1) * 32);
    half2 w[8];
    int8x8_to_half2x4_fast(make_uint2(cur_p.x, cur_p.y), w);
    int8x8_to_half2x4_fast(make_uint2(cur_p.z, cur_p.w), w + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(w);
    const int s_off = step * 16;

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
      const int r_glob = mg * 8 + row;
      const half* xp = (r_glob < m) ? (input + static_cast<size_t>(r_glob) * k +
                                       group_begin * 16 + s_off)
                                    : (xp_base + s_off);
      const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
      const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
      VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
    }
    cur_p = nxt_p;
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int out_row = mg * 8 + r_loc;
      if (out_row < m) {
        float val = 0.0f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
          val = fmaf(partials[s][r_loc][c_loc], s_rg_sc[s][c_loc], val);
        }
        const int col = col_base + c_loc;
        if constexpr (SplitOutputs) {
          if (col < qkv_n) {
            output[static_cast<size_t>(out_row) * qkv_n + col] =
                __float2half(val);
          } else {
            z_output[static_cast<size_t>(out_row) * (n - qkv_n) +
                     (col - qkv_n)] = __float2half(val);
          }
        } else {
          output[static_cast<size_t>(out_row) * n + col] = __float2half(val);
        }
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Task U4-0: SM70 INT8 QPN8 coarse LM-head kernel (large N, 16 < M <= 64).
//
// The production `int8_qpn8_m_batch_k2048_kernel` splits K 8 ways across the
// 8 warps of a CTA (one 32-column tile per CTA).  Every warp therefore
// re-reads the *whole* activation matrix for its own scale groups, so a CTA
// issues 8 x RowGroups redundant `__ldg(uint4)` activation loads and repeats
// the same INT8->FP16 dequantization 8 times.  At N=62080/K=2048/M=64 that is
// ~1.98 GB of L1/TEX traffic and ~994 MB of L2 traffic against only 127 MB of
// INT8 weight codes, which makes the kernel L2-bandwidth bound (701 us/launch
// versus a ~171 us HBM roofline).
//
// This kernel removes both problems:
//   * the activation tile is staged once into shared memory (K_STEP = 64 k per
//     step, double buffered) and read from SMEM by every warp, so each CTA
//     pulls the activation rows exactly once from L2;
//   * the K dimension is NOT split: each warp walks all 16 scale groups, so
//     there is no cross-warp partial-sum reduction and no 8x barrier chain.
//
// Fragment layout (validated bit-exactly against the production kernel for
// `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` on SM70):
//   * one warp owns an 8-row x 32-column output tile;
//   * D fragment:  row = (lane&1) + 2*((i>>1)&1) + 4*((lane>>4)&1)
//                   col = 8*quad + 2*((lane>>1)&1) + (i&1) + 4*((i>>2)&1)
//                  with quad = (lane>>2)&3;
//   * B fragment:  lane `lane` holds weight column
//                  col = 8*quad + (lane&3) + 4*((lane>>4)&1) for k = 4j..4j+3,
//                  which is exactly the column whose codes live in
//                  codes[tile32][k16][lane] (qpn8_lane_from_col is its
//                  inverse), so every weight byte is read exactly once;
//   * A fragment:  lane `lane` holds activation row
//                  row = (lane&3) + 4*((lane>>4)&1) of the 8-row group.
//
// NT = number of 32-column tiles (N-warps) per CTA, MT = 8 / NT M-warps.
// Each M-warp owns RG 8-row groups, so the CTA covers MT*RG*8 rows and
// NT*32 columns with grid = ceil(n / (NT*32)); warps whose tile is out of
// range clamp to the last tile and are masked out of the epilogue store.
// ---------------------------------------------------------------------------
template <int NT, int RG>
__global__ void __launch_bounds__(256, 2)
    int8_qpn8_lmhead_m64_kernel(const uint8_t* __restrict__ codes,
                                 const half* __restrict__ group_scales,
                                 const half* __restrict__ input,
                                 half* __restrict__ output, int n, int k, int m) {
  constexpr int MT = 8 / NT;                 // M-warps per CTA
  constexpr int ROWS = MT * RG * 8;          // activation rows staged per CTA
  constexpr int K_STEP = 64;                 // k elements staged per step
  constexpr int SA_U4 = K_STEP / 8;          // uint4 per staged row
  constexpr int SA_STRIDE = SA_U4 + 1;       // +1 uint4 padding (bank skew)
  constexpr int ITEMS = ROWS * SA_U4;        // uint4 staged per step
  constexpr int PER_T = (ITEMS + 255) / 256; // uint4 staged per thread
  constexpr int PF = 1;                      // K=16 groups prefetched

  // The activation staging buffer and the epilogue transpose buffer share one
  // SMEM allocation (the epilogue runs after the K loop).
  __shared__ union {
    uint4 a[2][ROWS][SA_STRIDE];
    half o[8][8][40];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int frag_col = quad * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int m_warp = warp / NT;
  const int n_warp = warp % NT;

  const int ntiles = n >> 5;                   // total 32-column tiles
  int tile32 = blockIdx.x * NT + n_warp;        // global 32-column tile
  const bool active = tile32 < ntiles;
  if (!active) tile32 = ntiles - 1;             // keep the loads in range
  const int col_base = tile32 * 32;             // this warp's column base
  const int row_base = m_warp * RG * 8;          // this warp's first row
  const int groups_k16 = k >> 4;                 // 128 for K=2048

  const uint4* __restrict__ code_ptr =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* __restrict__ scale_ptr = group_scales + col_base + frag_col;

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  // Cooperative activation staging: every thread walks the staged rows in
  // K_STEP chunks so the whole CTA pulls each activation row exactly once.
  uint4 hold[PER_T];
#pragma unroll
  for (int p = 0; p < PER_T; ++p) {
    const int item = tid + p * 256;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    const int rc = min(r, min(ROWS, m) - 1);
    const half* src = input + static_cast<size_t>(rc) * k + u * 8;
    hold[p] = make_uint4(0u, 0u, 0u, 0u);
    if (item < ITEMS && r < ROWS) {
      hold[p] = __ldg(reinterpret_cast<const uint4*>(src));   // step 0
      smem.a[0][r][u] = hold[p];
      hold[p] = __ldg(reinterpret_cast<const uint4*>(src + K_STEP));  // step 1
    }
  }
  __syncthreads();

  half2 scale2 = __float2half2_rn(0.0f);
  int loaded_sg = -1;

  // Weight codes prefetch pipeline: PF K=16 groups in flight.
  uint4 cw_pf[PF];
#pragma unroll
  for (int p = 0; p < PF; ++p) {
    cw_pf[p] = (p < groups_k16)
                   ? __ldcs(code_ptr + static_cast<size_t>(p) * 32)
                   : make_uint4(0u, 0u, 0u, 0u);
  }

  const int nsteps = k / K_STEP;
  for (int ks = 0; ks < nsteps; ++ks) {
    const int buf = ks & 1;
    // Issue the next activation tile early so the L2 latency is hidden by the
    // MMA work of this step.
    uint4 a_next[PER_T];
#pragma unroll
    for (int p = 0; p < PER_T; ++p) {
      const int item = tid + p * 256;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      const int rc = min(r, min(ROWS, m) - 1);
      a_next[p] = make_uint4(0u, 0u, 0u, 0u);
      if (item < ITEMS && r < ROWS && (ks + 1) < nsteps) {
        a_next[p] = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(rc) * k + u * 8 + (ks + 1) * K_STEP));
      }
    }

#pragma unroll 1
    for (int kk = 0; kk < K_STEP / 16; ++kk) {
      const int g16 = ks * (K_STEP / 16) + kk;   // global K=16 group
      const int sg = g16 >> 3;                    // K=128 scale group
      if (sg != loaded_sg) {
        const half sh = __ldg(scale_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
        loaded_sg = sg;
      }
      uint4 cw;
      if (PF == 0) {
        cw = __ldcs(code_ptr + static_cast<size_t>(g16) * 32);
      } else {
        cw = cw_pf[0];
#pragma unroll
        for (int p = 0; p < PF - 1; ++p) cw_pf[p] = cw_pf[p + 1];
        const int nx = g16 + PF;
        cw_pf[PF - 1] = (nx < groups_k16)
                            ? __ldcs(code_ptr + static_cast<size_t>(nx) * 32)
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      half2 w[8];
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.x, cw.y), w);
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.z, cw.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], scale2);
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int koff = kk * 16;

#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = row_base + mg * 8 + frag_row;
        const uint4 a01 =
            smem.a[buf][grow][koff >> 3];            // k = koff .. koff+7
        const uint4 a23 = smem.a[buf][grow][(koff >> 3) + 1];  // koff+8..15
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
    }

#pragma unroll
    for (int p = 0; p < PER_T; ++p) {
      const int item = tid + p * 256;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      if (item < ITEMS && r < ROWS && (ks + 1) < nsteps) {
        smem.a[(ks + 1) & 1][r][u] = a_next[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: transpose the D fragments through SMEM (no cross-warp reduction)
  // and store 16 B per lane so the global writes stay coalesced.
  for (int mg = 0; mg < RG; ++mg) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                ((i >> 2) << 2));
      smem.o[warp][r][c] = __float2half(accum[mg][i]);
    }
    __syncthreads();
    const int r = lane >> 2;
    const int grow = row_base + mg * 8 + r;
    const int cbase = col_base + (lane & 3) * 8;
    if (grow < m && active && cbase + 8 <= n) {
      const uint4 v =
          *reinterpret_cast<const uint4*>(&smem.o[warp][r][(lane & 3) * 8]);
      *reinterpret_cast<uint4*>(&output[static_cast<size_t>(grow) * n + cbase]) =
          v;
    }
  }
}

// ===========================================================================
// U5-6c: coarse LM-head INT8 QPN8 GEMM, 4 CTAs/SM variant.
//
// The U4-0 kernel runs NT=8 (256 columns per CTA, 256 threads, 2 CTAs/SM),
// so the 62080-column LM head needs 243 CTAs that only fill 1.5 waves on
// the 80 SMs of a V100.  U5-6c halves the tile width to NT=4 (128 columns
// per CTA) and halves the K step to K_STEP=32: the CTA count doubles to
// 485 and 4 CTAs share an SM (4 CTAs/SM x 80 SMs = 320 CTAs per wave).
// With K_STEP=32 the activation tile shrinks from 2 x 64 x 9 uint4 to
// 2 x 64 x 5 uint4 (18,432 B -> 10,240 B) so 4 CTAs/SM still fit into the
// SMEM budget, and every warp owns its epilogue slice exclusively, so the
// epilogue only needs __syncwarp() instead of 2 x RG __syncthreads().
//
// The MMA order, the K=128 scale folding and the FP32 accumulation are
// unchanged, so the result stays 0.0 ULP bit-exact with the U4-0 kernel.
// ===========================================================================
template <int NT, int RG, int K_STEP, int PF>
__global__ void __launch_bounds__(NT * 32, 4)
    int8_qpn8_lmhead_m64_u56_kernel(const uint8_t* __restrict__ codes,
                                     const half* __restrict__ group_scales,
                                     const half* __restrict__ input,
                                     half* __restrict__ output, int n, int k,
                                     int m) {
  constexpr int THREADS = NT * 32;
  constexpr int ROWS = RG * 8;          // activation rows staged per CTA
  constexpr int SA_U4 = K_STEP / 8;     // uint4 per staged row
  constexpr int SA_STRIDE = SA_U4 + 1;  // +1 uint4 padding (bank skew)
  constexpr int ITEMS = ROWS * SA_U4;   // uint4 staged per step
  constexpr int PER_T = (ITEMS + THREADS - 1) / THREADS;
  static_assert(NT == 4, "U5-6c LM head is specialised for 4 N-warps");
  static_assert(RG == 8, "U5-6c LM head stages all 64 activation rows");

  // The activation staging buffer and the epilogue transpose buffer share one
  // SMEM allocation (the epilogue runs after the K loop).
  __shared__ union {
    uint4 a[2][ROWS][SA_STRIDE];
    half o[NT][8][40];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int frag_col = quad * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);

  const int ntiles32 = n >> 5;              // total 32-column tiles
  int tile32 = blockIdx.x * NT + warp;      // this warp's 32-column tile
  const bool active = tile32 < ntiles32;
  if (!active) tile32 = ntiles32 - 1;        // keep the loads in range
  const int col_base = tile32 * 32;
  const int groups_k16 = k >> 4;             // 128 for K=2048

  const uint4* __restrict__ code_ptr =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* __restrict__ scale_ptr = group_scales + col_base + frag_col;

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  // Cooperative activation staging: every thread walks the staged rows in
  // K_STEP chunks so the whole CTA pulls each activation row exactly once.
#pragma unroll
  for (int p = 0; p < PER_T; ++p) {
    const int item = tid + p * THREADS;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    if (item < ITEMS) {
      const int rc = min(r, min(ROWS, m) - 1);
      const half* src = input + static_cast<size_t>(rc) * k + u * 8;
      smem.a[0][r][u] = __ldg(reinterpret_cast<const uint4*>(src));
    }
  }
  __syncthreads();

  half2 scale2 = __float2half2_rn(0.0f);
  int loaded_sg = -1;

  // Weight codes prefetch pipeline: PF K=16 groups in flight.
  uint4 cw_pf[PF];
#pragma unroll
  for (int p = 0; p < PF; ++p) {
    cw_pf[p] = (p < groups_k16)
                   ? __ldcs(code_ptr + static_cast<size_t>(p) * 32)
                   : make_uint4(0u, 0u, 0u, 0u);
  }

  const int nsteps = k / K_STEP;
  for (int ks = 0; ks < nsteps; ++ks) {
    const int buf = ks & 1;
    // Issue the next activation tile early so the L2 latency is hidden by the
    // MMA work of this step.
    uint4 a_next[PER_T];
#pragma unroll
    for (int p = 0; p < PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      const int rc = min(r, min(ROWS, m) - 1);
      a_next[p] = make_uint4(0u, 0u, 0u, 0u);
      if (item < ITEMS && (ks + 1) < nsteps) {
        a_next[p] = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(rc) * k + u * 8 + (ks + 1) * K_STEP));
      }
    }

#pragma unroll 1
    for (int kk = 0; kk < K_STEP / 16; ++kk) {
      const int g16 = ks * (K_STEP / 16) + kk;   // global K=16 group
      const int sg = g16 >> 3;                    // K=128 scale group
      if (sg != loaded_sg) {
        const half sh = __ldg(scale_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
        loaded_sg = sg;
      }
      uint4 cw;
      if (PF == 0) {
        cw = __ldcs(code_ptr + static_cast<size_t>(g16) * 32);
      } else {
        cw = cw_pf[0];
#pragma unroll
        for (int p = 0; p < PF - 1; ++p) cw_pf[p] = cw_pf[p + 1];
        const int nx = g16 + PF;
        cw_pf[PF - 1] = (nx < groups_k16)
                            ? __ldcs(code_ptr + static_cast<size_t>(nx) * 32)
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      half2 w[8];
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.x, cw.y), w);
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.z, cw.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], scale2);
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int koff = kk * 16;

#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = mg * 8 + frag_row;
        const uint4 a01 =
            smem.a[buf][grow][koff >> 3];            // k = koff .. koff+7
        const uint4 a23 =
            smem.a[buf][grow][(koff >> 3) + 1];      // koff+8..15
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
    }

#pragma unroll
    for (int p = 0; p < PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      if (item < ITEMS && (ks + 1) < nsteps) {
        smem.a[(ks + 1) & 1][r][u] = a_next[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: transpose the D fragments through SMEM (no cross-warp
  // reduction) and store 16 B per lane so the global writes stay coalesced.
  // Every warp owns smem.o[warp] exclusively, so __syncwarp() is enough.
  __syncthreads();
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                ((i >> 2) << 2));
      smem.o[warp][r][c] = __float2half(accum[mg][i]);
    }
    __syncwarp();
    const int r = lane >> 2;
    const int grow = mg * 8 + r;
    const int cbase = col_base + (lane & 3) * 8;
    if (grow < m && active && cbase + 8 <= n) {
      const uint4 v =
          *reinterpret_cast<const uint4*>(&smem.o[warp][r][(lane & 3) * 8]);
      *reinterpret_cast<uint4*>(&output[static_cast<size_t>(grow) * n + cbase]) =
          v;
    }
    __syncwarp();
  }
}

// ===========================================================================
// U5-1: dense INT8 QPN8 two-stage GEMM for K=2048, 32 < M <= 64,
//       N % 64 == 0 and 1280 <= N <= 4096 (GDN in_proj_qkvzba and QSA
//       qkv_proj at C=8).
//
// Stage 1 is a 128-thread (4 N-warps) 6-way split-K kernel.  Every warp owns
// one 32-column tile and all 64 activation rows, the activation tile is
// staged in SMEM (double buffered) and the 128-K channel scale is folded
// into the FP16 weights (U4-0 precedent), so the inner loop only issues the
// MMA.  Stage 2 reduces the six FP32 partial tiles into the FP16 output and
// computes the fused b/a projections in the leading CTAs of the same launch,
// so the b/a work overlaps the reduction instead of adding a kernel launch.
// ===========================================================================
constexpr int kU51SplitK = 6;

template <int NT, int SPLIT_K, int K_STEP>
__global__ void __launch_bounds__(NT * 32, 4) int8_qpn8_u51_dense_s1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, float* __restrict__ g_part, int n, int k,
    int m) {
  constexpr int WARPS = NT;
  constexpr int THREADS = WARPS * 32;
  constexpr int RG = 8;                  // 8 row groups of 8 rows
  constexpr int ROWS = RG * 8;           // 64 activation rows
  constexpr int SA_U4 = K_STEP / 8;      // uint4 per staged row
  constexpr int SA_STRIDE = SA_U4 + 1;   // +1 uint4 padding (bank skew)
  constexpr int A_ITEMS = ROWS * SA_U4;   // uint4 staged per step
  constexpr int A_PER_T = (A_ITEMS + THREADS - 1) / THREADS;
  constexpr int G16_PER_STEP = K_STEP / 16;
  static_assert(NT == 4, "U5-1 stage 1 is specialised for 4 N-warps");
  static_assert(K_STEP == 32, "U5-1 stage 1 is specialised for K_STEP=32");

  // The activation staging buffer and the epilogue transpose buffer share one
  // SMEM allocation (the epilogue runs after the K loop).
  __shared__ union {
    uint4 a[2][ROWS][SA_STRIDE];
    float f[WARPS][8][33];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int frag_col = quad * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);

  const int ntiles32 = n >> 5;              // total 32-column tiles
  int tile32 = blockIdx.x * NT + warp;      // this warp's 32-column tile
  const bool active = tile32 < ntiles32;
  if (!active) tile32 = ntiles32 - 1;        // keep the loads in range
  const int col_base = tile32 * 32;
  const int groups_k16 = k >> 4;

  const uint4* __restrict__ code_ptr =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* __restrict__ scale_ptr = group_scales + col_base + frag_col;

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  const int total_steps = k / K_STEP;
  const int sk = static_cast<int>(blockIdx.y);
  const int step_begin = (sk * total_steps) / SPLIT_K;
  const int step_end = ((sk + 1) * total_steps) / SPLIT_K;
  const int g16_first = step_begin * G16_PER_STEP;
  const int g16_last = step_end * G16_PER_STEP - 1;
  const int row_cap = min(ROWS, m) - 1;

  // Cooperative activation staging: every thread walks the staged rows in
  // K_STEP chunks so the whole CTA pulls each activation row exactly once.
#pragma unroll
  for (int p = 0; p < A_PER_T; ++p) {
    const int item = tid + p * THREADS;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    if (item < A_ITEMS) {
      const int rc = min(r, row_cap);
      const half* src = input + static_cast<size_t>(rc) * k +
                        static_cast<size_t>(step_begin) * K_STEP + u * 8;
      smem.a[0][r][u] = __ldg(reinterpret_cast<const uint4*>(src));
    }
  }
  __syncthreads();

  half2 scale2 = __float2half2_rn(0.0f);
  int loaded_sg = -1;

  // Weight code prefetch: one K=16 group in flight.
  uint4 cw_pf = (g16_first <= g16_last)
                    ? __ldcs(code_ptr + static_cast<size_t>(g16_first) * 32)
                    : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
  for (int ks = step_begin; ks < step_end; ++ks) {
    const int buf = (ks - step_begin) & 1;
    // Issue the next activation tile early so the L2 latency is hidden by the
    // MMA work of this step.
    uint4 a_next[A_PER_T];
#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      a_next[p] = make_uint4(0u, 0u, 0u, 0u);
      if (item < A_ITEMS && (ks + 1) < step_end) {
        const int rc = min(r, row_cap);
        a_next[p] = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(rc) * k +
            static_cast<size_t>(ks + 1) * K_STEP + u * 8));
      }
    }

#pragma unroll 1
    for (int kk = 0; kk < G16_PER_STEP; ++kk) {
      const int g16 = ks * G16_PER_STEP + kk;   // global K=16 group
      const int sg = g16 >> 3;                 // K=128 scale group
      if (sg != loaded_sg) {
        const half sh = __ldg(scale_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
        loaded_sg = sg;
      }
      const uint4 cw = cw_pf;
      if (g16 + 1 <= g16_last) {
        cw_pf = __ldcs(code_ptr + static_cast<size_t>(g16 + 1) * 32);
      }
      half2 w[8];
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.x, cw.y), w);
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.z, cw.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], scale2);
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int koff = kk * 16;

#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = mg * 8 + frag_row;
        const uint4 a01 = smem.a[buf][grow][koff >> 3];            // k=koff..+7
        const uint4 a23 = smem.a[buf][grow][(koff >> 3) + 1];      // koff+8..15
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
    }

#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      if (item < A_ITEMS && (ks + 1) < step_end) {
        smem.a[(buf + 1) & 1][r][u] = a_next[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: transpose the D fragments through SMEM (no cross-warp
  // reduction) and store the FP32 split-K partial tile.
  __syncthreads();
  float* p_dst =
      g_part + static_cast<size_t>(sk) * m * n + static_cast<size_t>(col_base);
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                ((i >> 2) << 2));
      smem.f[warp][r][c] = accum[mg][i];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int grow = mg * 8 + r;
      if (grow < m && active) {
        p_dst[static_cast<size_t>(grow) * n + lane] = smem.f[warp][r][lane];
      }
    }
    __syncwarp();
  }
}

// Stage 2: sum the split-K partials and store the FP16 output.  When
// FusedBA is on, the leading ba_col_ctas * ba_m_groups CTAs compute the
// fused b/a projections (8 rows x 16 columns each) in parallel with the
// reduction, reusing the exact MMA order of the production kernel.
template <int SPLIT_K, bool SplitOutputs, bool FusedBA>
__global__ void __launch_bounds__(256, 4) int8_qpn8_u51_dense_s2_kernel(
    const float* __restrict__ g_part, half* __restrict__ output,
    half* __restrict__ z_output, const half* __restrict__ input,
    const half* __restrict__ ba_weight, half* __restrict__ b_output,
    half* __restrict__ a_output, int ba_n, int qkv_n, int n, int k, int m,
    int ba_col_ctas, int ba_m_groups) {
  const int ba_total_ctas = FusedBA ? (ba_col_ctas * ba_m_groups) : 0;

  if constexpr (FusedBA) {
    if (blockIdx.x < ba_total_ctas) {
      // One CTA owns 8 activation rows and 16 b/a columns.  The 8 warps
      // cover the 16 K=128 splits; the SMEM partials are reduced with the
      // exact production accumulation order.
      __shared__ float partials[16][8][17];
      const int lane = threadIdx.x & 31;
      const int warp = threadIdx.x >> 5;
      const int quad = (lane >> 2) & 3;
      const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
      const int mg = blockIdx.x % ba_m_groups;
      const int ba_cta = blockIdx.x / ba_m_groups;
      const int ba_col_base = ba_cta * 16;
      const int half_split = quad >> 1;
      const int local_qp = quad & 1;
      const int split16 = warp * 2 + half_split;
      const int group_begin = split16 * 8;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const bool ba_valid = (ba_col < ba_n);
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0);
      const bool in_aligned =
          ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);

      float ba_acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) ba_acc[i] = 0.0f;

      const half* b_row_ptr =
          ba_valid ? (ba_weight + static_cast<size_t>(ba_col) * k +
                      group_begin * 16)
                   : nullptr;

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0, 0, 0, 0);
        uint4 bw1 = make_uint4(0, 0, 0, 0);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&bw0);
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&bw1);

        const int r_glob = mg * 8 + row;
        uint4 in01 = make_uint4(0, 0, 0, 0);
        uint4 in23 = make_uint4(0, 0, 0, 0);
        if (r_glob < m) {
          const half* xp = input + static_cast<size_t>(r_glob) * k +
                           (group_begin + step) * 16;
          if (in_aligned) {
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          } else {
            half* a0h = reinterpret_cast<half*>(&in01);
            half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              a0h[j] = __ldg(xp + j);
              a1h[j] = __ldg(xp + 8 + j);
            }
          }
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[0], a0[1], b0[0], b0[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[2], a0[3], b0[2], b0[3]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[0], a1[1], b1[0], b1[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[2], a1[3], b1[2], b1[3]);
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                      ((i >> 2) << 2));
        partials[split16][r][c] = ba_acc[i];
      }
      __syncthreads();

      if (threadIdx.x < 128) {
        const int r_loc = threadIdx.x >> 4;
        const int c_loc = threadIdx.x & 15;
        const int out_row = mg * 8 + r_loc;
        const int out_col = ba_col_base + c_loc;
        if (out_row < m && out_col < ba_n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            sum += partials[w * 2][r_loc][c_loc] +
                   partials[w * 2 + 1][r_loc][c_loc];
          }
          const half val = __float2half(sum);
          const int half_ba = ba_n >> 1;
          if (out_col < half_ba) {
            b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
          } else {
            a_output[static_cast<size_t>(out_row) * half_ba + out_col -
                     half_ba] = val;
          }
        }
      }
      return;
    }
  }

  const int rblk = blockIdx.x - ba_total_ctas;
  const int idx = (rblk * 256 + static_cast<int>(threadIdx.x)) * 4;
  if (idx + 3 >= m * n) return;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(
        g_part + static_cast<size_t>(s) * m * n + idx);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  const half2 p0 = __floats2half2_rn(sum.x, sum.y);
  const half2 p1 = __floats2half2_rn(sum.z, sum.w);
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned*>(&p0);
  packed.y = *reinterpret_cast<const unsigned*>(&p1);
  if constexpr (SplitOutputs) {
    const int row = idx / n;
    const int col = idx - row * n;
    if (col < qkv_n) {
      *reinterpret_cast<uint2*>(output + static_cast<size_t>(row) * qkv_n +
                                col) = packed;
    } else {
      *reinterpret_cast<uint2*>(z_output + static_cast<size_t>(row) * (n - qkv_n) +
                                col - qkv_n) = packed;
    }
  } else {
    *reinterpret_cast<uint2*>(output + idx) = packed;
  }
}

// ===========================================================================
// U5-6a: stage-1 kernel that also carries the fused b/a projection.
//
// The U5-1 stage-2 kernel hosts the fused b/a CTAs (ba_col_ctas *
// ba_m_groups of them) in the same launch as the split-K reduction, so the
// b/a work overlaps the reduction instead of adding a kernel launch.  At
// N=3072 the stage-1 launch has 144 CTAs and the stage-2 launch has 8 b/a
// CTAs plus 3072 reduction CTAs; the 8 b/a CTAs still cost a full kernel
// launch (9.15 us per GDN layer, ~140 us over 30 layers) even though they
// only use 8 of the 80 SMs.
//
// U5-6a moves the b/a work INTO stage 1: the leading ba_total_ctas CTAs of
// the stage-1 grid compute the b/a projection while the remaining CTAs run
// the dense split-K GEMM, and stage 2 degenerates into a pure
// "REG:35, SMEM:0" reduction.
//
// The b/a CTA keeps the 8-row x 16-column tile geometry and the exact MMA
// and reduction order of the stage-2 kernel, so the result stays 0.0 ULP
// bit-exact; the 16 K=128 splits are covered by 4 warps with 2 warp groups
// each instead of 8 warps with 1 split pair each.  The 8,704 B partial
// buffer is unioned into the stage-1 activation staging buffer (10,240 B),
// so the extra SMEM is ZERO.
// ===========================================================================
template <int NT, int SPLIT_K, int K_STEP>
__global__ void __launch_bounds__(NT * 32, 4) int8_qpn8_u51_dense_s1_ba_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, float* __restrict__ g_part, int n, int k,
    int m, const half* __restrict__ ba_weight, half* __restrict__ b_output,
    half* __restrict__ a_output, int ba_n, int ba_col_ctas,
    int ba_m_groups) {
  constexpr int WARPS = NT;
  constexpr int THREADS = WARPS * 32;
  constexpr int RG = 8;                  // 8 row groups of 8 rows
  constexpr int ROWS = RG * 8;           // 64 activation rows
  constexpr int SA_U4 = K_STEP / 8;      // uint4 per staged row
  constexpr int SA_STRIDE = SA_U4 + 1;   // +1 uint4 padding (bank skew)
  constexpr int A_ITEMS = ROWS * SA_U4;   // uint4 staged per step
  constexpr int A_PER_T = (A_ITEMS + THREADS - 1) / THREADS;
  constexpr int G16_PER_STEP = K_STEP / 16;
  static_assert(NT == 4, "U5-6a stage 1 is specialised for 4 N-warps");
  static_assert(K_STEP == 32, "U5-6a stage 1 is specialised for K_STEP=32");

  // The activation staging buffer (dense CTAs) and the b/a partial buffer
  // (fused CTAs) share one SMEM allocation: max(10,240 B, 8,704 B).
  __shared__ union {
    uint4 a[2][ROWS][SA_STRIDE];
    float f[WARPS][8][33];
    float partials[16][8][17];
  } smem;

  const int ba_total_ctas = ba_col_ctas * ba_m_groups;

  if (blockIdx.x < ba_total_ctas) {
    // One CTA owns 8 activation rows and 16 b/a columns.  The 4 warps cover
    // the 16 K=128 splits (2 warp groups of 2 splits each); the SMEM
    // partials are reduced with the exact production accumulation order.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int quad = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int mg = blockIdx.x % ba_m_groups;
    const int ba_cta = blockIdx.x / ba_m_groups;
    const int ba_col_base = ba_cta * 16;
    const int half_split = quad >> 1;
    const int local_qp = quad & 1;
    const int ba_col = ba_col_base + local_qp * 8 + row;
    const bool ba_valid = (ba_col < ba_n);
    const bool ba_aligned =
        ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0);
    const bool in_aligned =
        ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);

#pragma unroll
    for (int w_sub = 0; w_sub < 2; ++w_sub) {
      const int warp_v = warp * 2 + w_sub;
      const int split16 = warp_v * 2 + half_split;
      const int group_begin = split16 * 8;

      float ba_acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) ba_acc[i] = 0.0f;

      const half* b_row_ptr =
          ba_valid ? (ba_weight + static_cast<size_t>(ba_col) * k +
                      group_begin * 16)
                   : nullptr;

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0, 0, 0, 0);
        uint4 bw1 = make_uint4(0, 0, 0, 0);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&bw0);
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&bw1);

        const int r_glob = mg * 8 + row;
        uint4 in01 = make_uint4(0, 0, 0, 0);
        uint4 in23 = make_uint4(0, 0, 0, 0);
        if (r_glob < m) {
          const half* xp = input + static_cast<size_t>(r_glob) * k +
                           (group_begin + step) * 16;
          if (in_aligned) {
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          } else {
            half* a0h = reinterpret_cast<half*>(&in01);
            half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              a0h[j] = __ldg(xp + j);
              a1h[j] = __ldg(xp + 8 + j);
            }
          }
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[0], a0[1], b0[0], b0[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a0[2], a0[3], b0[2], b0[3]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[0], a1[1], b1[0], b1[1]);
        VLLM_SM70_MMA_8N8K4(ba_acc, a1[2], a1[3], b1[2], b1[3]);
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                      ((i >> 2) << 2));
        smem.partials[split16][r][c] = ba_acc[i];
      }
    }
    __syncthreads();

    if (threadIdx.x < 128) {
      const int r_loc = threadIdx.x >> 4;
      const int c_loc = threadIdx.x & 15;
      const int out_row = mg * 8 + r_loc;
      const int out_col = ba_col_base + c_loc;
      if (out_row < m && out_col < ba_n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sum += smem.partials[w * 2][r_loc][c_loc] +
                 smem.partials[w * 2 + 1][r_loc][c_loc];
        }
        const half val = __float2half(sum);
        const int half_ba = ba_n >> 1;
        if (out_col < half_ba) {
          b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
        } else {
          a_output[static_cast<size_t>(out_row) * half_ba + out_col -
                   half_ba] = val;
        }
      }
    }
    return;
  }

  const int gidx = blockIdx.x - ba_total_ctas;
  const int n_blk = gidx % ((n + 127) / 128);
  const int sk = gidx / ((n + 127) / 128);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int frag_col = quad * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);

  const int ntiles32 = n >> 5;              // total 32-column tiles
  int tile32 = n_blk * NT + warp;           // this warp's 32-column tile
  const bool active = tile32 < ntiles32;
  if (!active) tile32 = ntiles32 - 1;        // keep the loads in range
  const int col_base = tile32 * 32;
  const int groups_k16 = k >> 4;

  const uint4* __restrict__ code_ptr =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * groups_k16 * 32 + lane;
  const half* __restrict__ scale_ptr = group_scales + col_base + frag_col;

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  const int total_steps = k / K_STEP;
  const int step_begin = (sk * total_steps) / SPLIT_K;
  const int step_end = ((sk + 1) * total_steps) / SPLIT_K;
  const int g16_first = step_begin * G16_PER_STEP;
  const int g16_last = step_end * G16_PER_STEP - 1;
  const int row_cap = min(ROWS, m) - 1;

  // Cooperative activation staging: every thread walks the staged rows in
  // K_STEP chunks so the whole CTA pulls each activation row exactly once.
#pragma unroll
  for (int p = 0; p < A_PER_T; ++p) {
    const int item = tid + p * THREADS;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    if (item < A_ITEMS) {
      const int rc = min(r, row_cap);
      const half* src = input + static_cast<size_t>(rc) * k +
                        static_cast<size_t>(step_begin) * K_STEP + u * 8;
      smem.a[0][r][u] = __ldg(reinterpret_cast<const uint4*>(src));
    }
  }
  __syncthreads();

  half2 scale2 = __float2half2_rn(0.0f);
  int loaded_sg = -1;

  // Weight code prefetch: one K=16 group in flight.
  uint4 cw_pf = (g16_first <= g16_last)
                    ? __ldcs(code_ptr + static_cast<size_t>(g16_first) * 32)
                    : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
  for (int ks = step_begin; ks < step_end; ++ks) {
    const int buf = (ks - step_begin) & 1;
    // Issue the next activation tile early so the L2 latency is hidden by the
    // MMA work of this step.
    uint4 a_next[A_PER_T];
#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      a_next[p] = make_uint4(0u, 0u, 0u, 0u);
      if (item < A_ITEMS && (ks + 1) < step_end) {
        const int rc = min(r, row_cap);
        a_next[p] = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(rc) * k +
            static_cast<size_t>(ks + 1) * K_STEP + u * 8));
      }
    }

#pragma unroll 1
    for (int kk = 0; kk < G16_PER_STEP; ++kk) {
      const int g16 = ks * G16_PER_STEP + kk;   // global K=16 group
      const int sg = g16 >> 3;                 // K=128 scale group
      if (sg != loaded_sg) {
        const half sh = __ldg(scale_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
        loaded_sg = sg;
      }
      const uint4 cw = cw_pf;
      if (g16 + 1 <= g16_last) {
        cw_pf = __ldcs(code_ptr + static_cast<size_t>(g16 + 1) * 32);
      }
      half2 w[8];
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.x, cw.y), w);
      int8x8_to_half2x4_fast_lop3(make_uint2(cw.z, cw.w), w + 4);
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = __hmul2(w[j], scale2);
      const unsigned* b = reinterpret_cast<const unsigned*>(w);
      const int koff = kk * 16;

#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = mg * 8 + frag_row;
        const uint4 a01 = smem.a[buf][grow][koff >> 3];            // k=koff..+7
        const uint4 a23 = smem.a[buf][grow][(koff >> 3) + 1];      // koff+8..15
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[mg], a1[2], a1[3], b[6], b[7]);
      }
    }

#pragma unroll
    for (int p = 0; p < A_PER_T; ++p) {
      const int item = tid + p * THREADS;
      const int r = item / SA_U4;
      const int u = item % SA_U4;
      if (item < A_ITEMS && (ks + 1) < step_end) {
        smem.a[(buf + 1) & 1][r][u] = a_next[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: transpose the D fragments through SMEM (no cross-warp
  // reduction) and store the FP32 split-K partial tile.
  __syncthreads();
  float* p_dst =
      g_part + static_cast<size_t>(sk) * m * n + static_cast<size_t>(col_base);
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) |
                                ((i >> 2) << 2));
      smem.f[warp][r][c] = accum[mg][i];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int grow = mg * 8 + r;
      if (grow < m && active) {
        p_dst[static_cast<size_t>(grow) * n + lane] = smem.f[warp][r][lane];
      }
    }
    __syncwarp();
  }
}

// CUDA-graph-safe per-device scratch workspace for the U5-1 split-K partials.
// The buffer is allocated once per device with the stream capture mode
// temporarily relaxed, so a lazy first call inside a capture cannot abort it.
float* sm70_u51_get_part_workspace(int device, size_t min_floats) {
  static float* s_buf[16] = {nullptr};
  static size_t s_cap[16] = {0};
  static std::mutex s_mu;
  std::lock_guard<std::mutex> lock(s_mu);
  if (device < 0 || device >= 16) return nullptr;
  if (s_buf[device] != nullptr && s_cap[device] >= min_floats) {
    return s_buf[device];
  }
  // 6 split-K partials x 64 rows x 4096 columns of FP32.
  const size_t alloc_floats = static_cast<size_t>(kU51SplitK) * 64 * 4096;
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&prev);
  float* ptr = nullptr;
  const cudaError_t err =
      cudaMalloc(reinterpret_cast<void**>(&ptr), alloc_floats * sizeof(float));
  cudaStreamCaptureMode restore = prev;
  cudaThreadExchangeStreamCaptureMode(&restore);
  if (err != cudaSuccess || ptr == nullptr) return nullptr;
  s_buf[device] = ptr;
  s_cap[device] = alloc_floats;
  return ptr;
}

template <bool SplitOutputs = false, bool FusedBA = false>
void launch_int8_qpn8_wmma_sm70(const uint8_t* codes, const half* group_scales,
                                const half* input, half* output, half* z_output,
                                const half* ba_weight, half* b_output,
                                half* a_output, int ba_n, int qkv_n, int n,
                                int k, int m, cudaStream_t stream) {
  const int ba_ctas = FusedBA ? ((ba_n + 15) / 16) : 0;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0);
  if (!SplitOutputs && !FusedBA && k == 2048 && n >= 16384 && (n % 128 == 0) &&
      m > 16 && m <= 64 && in_aligned) {
    // Coarse SM70 INT8 QPN8 LM head: stages activation rows in SMEM once per
    // CTA without K-split.  M <= 32 uses NT=8 (256 cols/CTA); M > 32 uses
    // NT=4 K_STEP=32 PF=2 (485 CTAs at 4 CTAs/SM, 10 KB SMEM).
    if (m <= 32) {
      const int grid = (n + 255) / 256;
      int8_qpn8_lmhead_m64_kernel<8, 4>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output, n, k,
                                     m);
    } else {
      const int grid = (n + 127) / 128;
      int8_qpn8_lmhead_m64_u56_kernel<4, 8, 32, 2>
          <<<grid, 128, 0, stream>>>(codes, group_scales, input, output, n, k,
                                     m);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  // Two-stage split-K dense INT8 QPN8 projections (GDN in_proj_qkvzba / QSA
  // qkv_proj) at 32 < M <= 64.  When FusedBA is enabled, b/a CTAs ride inside
  // stage-1 so stage-2 runs as a pure REG:35 SMEM:0 reduction.
  const bool u51_shape =
      (k == 2048) && (n >= 1280) && (n <= 4096) && (m > 32) && (m <= 64);
  if (u51_shape && (n % 64 == 0) && in_aligned &&
      (!SplitOutputs || ((qkv_n % 4 == 0) && ((n - qkv_n) % 4 == 0))) &&
      (!FusedBA || (ba_n % 2 == 0))) {
    const int rgrid = ((m * n) / 4 + 255) / 256;
    const int ba_col_ctas = FusedBA ? ((ba_n + 15) / 16) : 0;
    const int ba_m_groups = FusedBA ? ((m + 7) / 8) : 0;
    const int ba_total_ctas = FusedBA ? (ba_col_ctas * ba_m_groups) : 0;
    float* part = sm70_u51_get_part_workspace(
        static_cast<int>(c10::cuda::current_device()),
        static_cast<size_t>(kU51SplitK) * static_cast<size_t>(m) *
            static_cast<size_t>(n));
    if (part != nullptr) {
      if (FusedBA) {
        const int n_blocks = (n + 127) / 128;
        int8_qpn8_u51_dense_s1_ba_kernel<4, kU51SplitK, 32>
            <<<dim3(n_blocks * kU51SplitK + ba_total_ctas, 1), 128, 0,
               stream>>>(codes, group_scales, input, part, n, k, m, ba_weight,
                         b_output, a_output, ba_n, ba_col_ctas, ba_m_groups);
      } else {
        int8_qpn8_u51_dense_s1_kernel<4, kU51SplitK, 32>
            <<<dim3((n + 127) / 128, kU51SplitK), 128, 0, stream>>>(
                codes, group_scales, input, part, n, k, m);
      }
      int8_qpn8_u51_dense_s2_kernel<kU51SplitK, SplitOutputs, false>
          <<<rgrid, 256, 0, stream>>>(
              part, output, z_output, input, nullptr, nullptr, nullptr, 0,
              qkv_n, n, k, m, 0, 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  if (k == 2048 && (n % 32 == 0) && m >= 9 && m <= 64 &&
      (!FusedBA || (ba_n % 2 == 0)) && n >= 1280) {
    // Use 16-col tiles (2-4 CTAs/SM) except when FusedBA at M>32 would push
    // N=2560 (160+1=161 CTAs) over a 160-CTA 2-CTA/SM wave, or LM head M>48.
    const bool avoid_ba_wave2 =
        FusedBA && (m > 32) && ((n >> 4) + ba_ctas > 160);
    if (in_aligned && !avoid_ba_wave2 && (n <= 8192 || m <= 48)) {
      // 16-col tiles (160 CTAs @ N=2560 = 2 CTAs/SM, 8 steps/warp, exact
      // scale-at-epilogue precision matching M<=8 tile16_w8_k2048).
      const int grid = (n >> 4) + ba_ctas;
      if (m <= 16) {
        int8_qpn8_tile16_m_batch_k2048_kernel<2, SplitOutputs, FusedBA>
            <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                       z_output, ba_weight, b_output, a_output,
                                       ba_n, qkv_n, n, k, m);
      } else if (m <= 32) {
        int8_qpn8_tile16_m_batch_k2048_kernel<4, SplitOutputs, FusedBA>
            <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                       z_output, ba_weight, b_output, a_output,
                                       ba_n, qkv_n, n, k, m);
      } else if (m <= 48) {
        int8_qpn8_tile16_m_batch_k2048_kernel<6, SplitOutputs, FusedBA>
            <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                       z_output, ba_weight, b_output, a_output,
                                       ba_n, qkv_n, n, k, m);
      } else {
        int8_qpn8_tile16_m_batch_k2048_kernel<8, SplitOutputs, FusedBA>
            <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                       z_output, ba_weight, b_output, a_output,
                                       ba_n, qkv_n, n, k, m);
      }
      return;
    }
    const int grid = (n >> 5) + ba_ctas;
    if (m <= 16) {
      int8_qpn8_m_batch_k2048_kernel<2, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else if (m <= 32) {
      int8_qpn8_m_batch_k2048_kernel<4, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else if (m <= 48) {
      int8_qpn8_m_batch_k2048_kernel<6, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else {
      int8_qpn8_m_batch_k2048_kernel<8, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    }
    return;
  }
  const int groups_k16 = k >> 4;
  auto dispatch_rt = [&](auto tc_tag, auto cs_tag) {
    constexpr int TC = decltype(tc_tag)::value;
    constexpr int CS = decltype(cs_tag)::value;
    const int grid = (n / TC) * CS + ba_ctas;
    if (m <= 16) {
      int8_qpn8_wmma_sm70_kernel<1, TC, CS, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else if (m <= 32) {
      int8_qpn8_wmma_sm70_kernel<2, TC, CS, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else if (m <= 48) {
      int8_qpn8_wmma_sm70_kernel<3, TC, CS, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    } else {
      int8_qpn8_wmma_sm70_kernel<4, TC, CS, SplitOutputs, FusedBA>
          <<<grid, 256, 0, stream>>>(codes, group_scales, input, output,
                                     z_output, ba_weight, b_output, a_output,
                                     ba_n, qkv_n, n, k, m);
    }
  };
  if (n >= 2560) {
    dispatch_rt(std::integral_constant<int, 32>{},
                std::integral_constant<int, 1>{});
  } else if (n >= 1280) {
    dispatch_rt(std::integral_constant<int, 16>{},
                std::integral_constant<int, 1>{});
  } else {
    const int tiles16 = n / 16;
    if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 4 <= kMaxWmmaSkSlots &&
        (groups_k16 % 32 == 0)) {
      dispatch_rt(std::integral_constant<int, 16>{},
                  std::integral_constant<int, 4>{});
    } else if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 2 <= kMaxWmmaSkSlots &&
               (groups_k16 % 16 == 0)) {
      dispatch_rt(std::integral_constant<int, 16>{},
                  std::integral_constant<int, 2>{});
    } else {
      dispatch_rt(std::integral_constant<int, 16>{},
                  std::integral_constant<int, 1>{});
    }
  }
}

struct Fp8PairReader {
  static constexpr bool kFp4 = false;
  const uint4* codes;
  half2 scale;

  __device__ Fp8PairReader(const uint8_t* w, const void* s, int tile,
                           int groups, int lane, float) {
    codes = reinterpret_cast<const uint4*>(w) +
            static_cast<size_t>(tile) * groups * 32 + lane;
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const half h = __ldg(static_cast<const half*>(s) + tile * 32 + col);
    scale = __halves2half2(h, h);
  }

  __device__ __forceinline__ void load(int group, half2* weights) const {
    const uint4 q = __ldcs(codes + static_cast<size_t>(group) * 32);
    fp8x8_to_half2x4(make_uint2(q.x, q.y), weights);
    fp8x8_to_half2x4(make_uint2(q.z, q.w), weights + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = __hmul2(weights[j], scale);
  }
};

struct Int8RowGroupPairReader {
  static constexpr bool kFp4 = false;
  const uint4* codes;
  const half* scale_col;
  int n_stride;
  int loaded_scale_group;
  half2 scale;

  __device__ Int8RowGroupPairReader(const uint8_t* w, const void* s, int tile,
                                    int groups, int lane, float n_as_float) {
    codes = reinterpret_cast<const uint4*>(w) +
            static_cast<size_t>(tile) * groups * 32 + lane;
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    scale_col = static_cast<const half*>(s) + tile * 32 + col;
    n_stride = static_cast<int>(n_as_float);
    loaded_scale_group = -1;
    scale = __float2half2_rn(0.0f);
  }

  __device__ __forceinline__ void load(int group, half2* weights) {
    const int sg = group >> 3;
    if (sg != loaded_scale_group) {
      const half h = __ldg(scale_col + static_cast<size_t>(sg) * n_stride);
      scale = __halves2half2(h, h);
      loaded_scale_group = sg;
    }
    const uint4 q = __ldcs(codes + static_cast<size_t>(group) * 32);
    int8x8_to_half2x4_fast(make_uint2(q.x, q.y), weights);
    int8x8_to_half2x4_fast(make_uint2(q.z, q.w), weights + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = __hmul2(weights[j], scale);
  }
};

// M32-class two-phase GEMM with a templated row-tile count: RowTiles=4 covers
// M=17..32 (four independent 8-row accumulator tiles), RowTiles=2 covers
// M=9..16. Keeping all logical split-K warps resident would require 64 KiB of
// static reduction storage for split-16. Instead, half as many physical warps
// execute the original logical warp ranges in two ordered phases. The compact
// first-half sum lets the final reduction retain the exact
// p0 + ... + p(SplitK-1) order. Each projection uses
// (SplitK / 2 + 1) * RowTiles * 1 KiB of reduction storage and reuses B over
// all RowTiles * 8 rows.
// BlockScaled=true switches the scale operand from the channel layout
// [N] (K-invariant, loaded once per column) to the block layout
// [K/128, N_total/32] consumed in-loop every eight k16-groups, mirroring the
// M<=8 packed kernel's reload pattern. false preserves the original channel
// semantics bit-for-bit.
template <int SplitK, bool PackedInput = false, bool Gated = false,
          bool FullRows = false, bool FusedBA = false, bool BlockScaled = false,
          int RowTiles = 4, int KUnroll = 0, bool RowGroupInt8 = false>
__global__ __launch_bounds__(
    32 * (SplitK / 2) * (Gated ? 2 : 1),
    (32 * (SplitK / 2) * (Gated ? 2 : 1) == 128)
        ? 3
        : 2) void fp8_qpn8_m32_twophase_sm70_kernel(const uint8_t* __restrict__ codes,
                                                    const half* __restrict__ channel_scales,
                                                    const half* __restrict__ input,
                                                    half* __restrict__ output,
                                                    half* __restrict__ k16_output,
                                                    int n, int k, int m,
                                                    vllm::sm70::Sm70FusedBa
                                                        fused_ba) {
  static_assert(SplitK == 8 || SplitK == 12 || SplitK == 16,
                "M32 two-phase QPN8 supports split-8, split-12 or split-16");
  static_assert(RowTiles == 2 || RowTiles == 4 || RowTiles == 5,
                "two-phase QPN8 supports two, four or five row tiles");
  static_assert(KUnroll == 0 || KUnroll == 1 || KUnroll == 2 || KUnroll == 4,
                "M32 two-phase QPN8 K-unroll must be 0 (auto), 1, 2 or 4");
  if constexpr (FullRows) m = RowTiles * 8;
  constexpr int kPhysicalWarps = SplitK / 2;
  constexpr int kRowTiles = RowTiles;
  constexpr int kOutputElements = kRowTiles * 256;
  // With four or five row tiles, unrolling four K groups exceeds 128 registers
  // and prevents a second CTA from residing on an SM70 SM.
  constexpr int kKUnroll =
      RowTiles >= 4 ? 1 : (KUnroll > 0 ? KUnroll : (PackedInput ? 1 : 4));
  constexpr int kProjections = Gated ? 2 : 1;
  constexpr int kThreads = 32 * kPhysicalWarps * kProjections;
  constexpr int kPartialSlots = (kOutputElements + kThreads - 1) / kThreads;
  constexpr int kUpSmemSlots = (RowTiles == 5 && Gated && SplitK == 8) ? 2 : 0;
  constexpr int kUpRegSlots =
      (RowTiles == 5 && Gated) ? (kPartialSlots - kUpSmemSlots) : 1;
  __shared__ float reduction_storage[kProjections]
                                    [kPhysicalWarps + (RowTiles <= 4 ? 1 : 0)]
                                    [kOutputElements];
  __shared__ float first_sum_smem[RowTiles == 5 ? kOutputElements : 1];
  __shared__ float
      first_sum_up_smem[kUpSmemSlots > 0 ? kUpSmemSlots * kThreads : 1];
  if constexpr (FusedBA) {
    const int tiles = n / 32;
    if (blockIdx.x >= tiles) {
      const int column_tiles = (fused_ba.ba_n + 31) / 32;
      const int tile = blockIdx.x - tiles;
      vllm::sm70::fused_ba_tile<kPhysicalWarps>(
          input, fused_ba, &reduction_storage[0][0][0],
          (tile / column_tiles) * 8, k, m, (tile % column_tiles) * 32);
      return;
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp =
      Gated ? (threadIdx.x >> 5) % kPhysicalWarps : threadIdx.x >> 5;
  const int projection = Gated ? (threadIdx.x >> 5) / kPhysicalWarps : 0;
  const int tile = blockIdx.x + projection * (n / 32);
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  // Block scales reuse the [K/128, N_total/32] layout of the M<=8 packed
  // kernel: one half per (scale_group, tile) pair, broadcast into a half2 for
  // the weight dequant. With Gated, both projections' codes live in one tile
  // stream, so the scale row stride spans both projections' tiles. Channel
  // scales keep their per-column K-invariant semantics.
  const int scale_row_tiles =
      RowGroupInt8 ? ((Gated ? 2 : 1) * n) : ((Gated ? 2 : 1) * (n >> 5));
  const half* block_scale_ptr =
      RowGroupInt8 ? (channel_scales + tile * 32 + qpn8_col_from_lane(lane))
                   : (channel_scales + tile);
  half loaded_scale;
  int loaded_scale_group = -1;
  half next_scale = __float2half(0.0f);
  half2 scale2;
  if constexpr (BlockScaled) {
    loaded_scale = __float2half(0.0f);
  } else {
    loaded_scale = __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  }
  scale2 = __halves2half2(loaded_scale, loaded_scale);
  float first_sum_up[kUpRegSlots] = {};

  constexpr int kNAcc = (RowTiles == 5) ? 1 : 2;
#pragma unroll
  for (int phase = 0; phase < 2; ++phase) {
    float accum[kRowTiles][kNAcc][8];
#pragma unroll
    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
      for (int chain = 0; chain < kNAcc; ++chain) {
#pragma unroll
        for (int index = 0; index < 8; ++index) {
          accum[row_tile][chain][index] = 0.0f;
        }
      }
    }

    const int logical_warp = warp + phase * kPhysicalWarps;
    const int group_begin = logical_warp * groups_per_warp;
    constexpr bool kPrefetch = FullRows;
    uint4 next_codes = make_uint4(0, 0, 0, 0);
    if constexpr (kPrefetch) {
      next_codes = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
    }
    if constexpr (BlockScaled) {
      loaded_scale_group = -1;
      next_scale = __float2half(0.0f);
      if constexpr (kPrefetch) {
        next_scale =
            __ldg(block_scale_ptr +
                  static_cast<size_t>(group_begin >> 3) * scale_row_tiles);
      }
    }
#pragma unroll kKUnroll
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      if constexpr (BlockScaled) {
        const int scale_group = group >> 3;
        if (scale_group != loaded_scale_group) {
          if constexpr (kPrefetch) {
            loaded_scale = next_scale;
            const int next_sg = scale_group + 1;
            if ((next_sg << 3) < group_begin + groups_per_warp) {
              next_scale =
                  __ldg(block_scale_ptr +
                        static_cast<size_t>(next_sg) * scale_row_tiles);
            }
          } else {
            loaded_scale =
                __ldg(block_scale_ptr +
                      static_cast<size_t>(scale_group) * scale_row_tiles);
          }
          loaded_scale_group = scale_group;
          scale2 = __halves2half2(loaded_scale, loaded_scale);
        }
      }
      const uint4 packed =
          kPrefetch ? next_codes
                    : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      if constexpr (kPrefetch) {
        if (group + 1 < group_begin + groups_per_warp) {
          next_codes = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
        }
      }
      half2 weights[8];
      if constexpr (RowGroupInt8) {
        int8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        int8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      } else {
        fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
        fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
      }
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        weights[index] = __hmul2(weights[index], scale2);
      }

      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
      for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        const int input_row_idx = row_tile * 8 + row;
        if (input_row_idx < m) {
          const half* input_row =
              PackedInput
                  ? input +
                        (static_cast<size_t>(group) * m + input_row_idx) * 16
                  : input + static_cast<size_t>(input_row_idx) * k + group * 16;
          input01 = *reinterpret_cast<const uint4*>(input_row);
          input23 = *reinterpret_cast<const uint4*>(input_row + 8);
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % kNAcc], a0[2], a0[3], b[2],
                            b[3]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % kNAcc], a1[2], a1[3], b[6],
                            b[7]);
      }
    }

#pragma unroll
    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        if constexpr (kNAcc == 2) {
          accum[row_tile][0][index] += accum[row_tile][1][index];
        }
        const int output_row =
            row_tile * 8 + (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
        reduction_storage[projection][warp]
                         [output_row * 32 + quadpair * 8 + output_col] =
                             accum[row_tile][0][index];
      }
    }
    __syncthreads();

    auto reduce_slot = [&](int element, int slot) {
      float value = 0.0f, up = 0.0f;
      if (phase != 0) {
        if constexpr (RowTiles == 5) {
          value = first_sum_smem[element];
          if constexpr (Gated) {
            up = slot < kUpSmemSlots ? first_sum_up_smem[element]
                                     : first_sum_up[slot - kUpSmemSlots];
          }
        } else {
          value = reduction_storage[0][kPhysicalWarps][element];
          if constexpr (Gated)
            up = reduction_storage[1][kPhysicalWarps][element];
        }
      }
#pragma unroll
      for (int k_warp = 0; k_warp < kPhysicalWarps; ++k_warp) {
        value += reduction_storage[0][k_warp][element];
        if constexpr (Gated) up += reduction_storage[1][k_warp][element];
      }
      if (phase == 0) {
        if constexpr (RowTiles == 5) {
          first_sum_smem[element] = value;
          if constexpr (Gated) {
            if (slot < kUpSmemSlots) {
              first_sum_up_smem[element] = up;
            } else {
              first_sum_up[slot - kUpSmemSlots] = up;
            }
          }
        } else {
          reduction_storage[0][kPhysicalWarps][element] = value;
          if constexpr (Gated)
            reduction_storage[1][kPhysicalWarps][element] = up;
        }
      } else {
        const int output_row = element >> 5;
        const int output_col = element & 31;
        if (output_row < m) {
          if constexpr (Gated) value = (value / (1.0f + __expf(-value))) * up;
          const half result = __float2half(value);
          if constexpr (FusedBA) {
            vllm::sm70::fused_ba_store(output, fused_ba, n, output_row,
                                       blockIdx.x * 32 + output_col, result);
          } else {
            output[static_cast<size_t>(output_row) * n + blockIdx.x * 32 +
                   output_col] = result;
          }
          if constexpr (Gated) {
            if (k16_output != nullptr) {
              k16_output[vllm::sm70::k16_half_index(
                  output_row, blockIdx.x * 32 + output_col, m)] = result;
            }
          }
        }
      }
    };
    if constexpr (RowTiles == 5) {
      // Constant indices keep M40 first-phase partials in registers.
#pragma unroll
      for (int slot = 0; slot < kPartialSlots; ++slot) {
        const int element = threadIdx.x + slot * kThreads;
        if (element < kOutputElements) reduce_slot(element, slot);
      }
    } else {
      // Preserve the measured M32 reduction schedule.
      for (int element = threadIdx.x; element < kOutputElements;
           element += blockDim.x) {
        reduce_slot(element, element / kThreads);
      }
    }
    __syncthreads();
  }
}
template <int SplitK, bool PackedInput = false, bool Gated = false,
          bool BlockScaled = false, int RowTiles = 4, int KUnroll = 0,
          bool FullRows = false, bool RowGroupInt8 = false>
void launch_fp8_qpn8_m32_twophase_sm70(const uint8_t* codes,
                                       const half* channel_scales,
                                       const half* input, half* output, int n,
                                       int k, int m, cudaStream_t stream,
                                       half* k16_output = nullptr) {
  constexpr int kPhysicalWarps = SplitK / 2;
  if constexpr (!FullRows && RowTiles == 4) {
    if (m > RowTiles * 8 && m <= (RowTiles + 1) * 8) {
      launch_fp8_qpn8_m32_twophase_sm70<SplitK, PackedInput, Gated, BlockScaled,
                                        RowTiles + 1, KUnroll, false,
                                        RowGroupInt8>(
          codes, channel_scales, input, output, n, k, m, stream, k16_output);
      return;
    }
  }
  auto kernel =
      fp8_qpn8_m32_twophase_sm70_kernel<SplitK, PackedInput, Gated, FullRows,
                                        false, BlockScaled, RowTiles, KUnroll,
                                        RowGroupInt8>;
  if constexpr (!FullRows) {
    // A full row-tile set drops the per-group row guard; the math per row is
    // identical, so this only fires when the batch fills the tile set.
    if (m == RowTiles * 8) {
      kernel =
          fp8_qpn8_m32_twophase_sm70_kernel<SplitK, PackedInput, Gated, true,
                                            false, BlockScaled, RowTiles,
                                            KUnroll, RowGroupInt8>;
    }
  }
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  kernel<<<(n / 32), (32 * kPhysicalWarps * (Gated ? 2 : 1)), 0, stream>>>(
      codes, channel_scales, input, output, k16_output, n, k, m,
      vllm::sm70::Sm70FusedBa{});
}

void launch_fp8_qpn8_ba_split_sm70(
    const uint8_t* codes, const half* group_scales, const half* input,
    half* qkv_output, half* z_output, const half* ba_weight, half* b_output,
    half* a_output, int ba_n, int qkv_n, int n, int k, bool channel_scales,
    cudaStream_t stream, bool row_group_int8 = false) {
  if (row_group_int8) {
    fp8_qpn8_sm70_kernel<16, 2, true, false, true, true, true, 1, true>
        <<<(n / 32 + ba_n), 512, 0, stream>>>(
            codes, group_scales, input, qkv_output, z_output, ba_weight,
            nullptr, b_output, a_output, ba_n, qkv_n, n, k, 1, false);
  } else {
    fp8_qpn8_sm70_kernel<16, 2, true, false, true, true, true>
        <<<(n / 32 + ba_n), 512, 0, stream>>>(
            codes, group_scales, input, qkv_output, z_output, ba_weight,
            nullptr, b_output, a_output, ba_n, qkv_n, n, k, 1, channel_scales);
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1>
__global__ void fp8_qpn8_gated_pair_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k, int m, bool channel_scales) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "QPN8 gated pair supports one or two 8-row tiles");
  static_assert(!M1Only || RowTiles == 1,
                "QPN8 gated M=1 specialization uses one row tile");
  __shared__ float partials[2][SplitK][M1Only ? 32 : RowTiles * 256];

  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int projection = warp_in_block / SplitK;
  const int warp = warp_in_block - projection * SplitK;
  const int hidden_tiles = hidden >> 5;
  const int tiles_n32 = hidden_tiles * 2;
  const int tile = blockIdx.x + projection * hidden_tiles;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* scale_ptr = group_scales + tile;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][chain][i] = 0.0f;
      }
    }
  }
  int loaded_scale_group = -1;
  half loaded_scale =
      channel_scales
          ? __ldg(group_scales + tile * 32 + qpn8_col_from_lane(lane))
          : __float2half(0.0f);
  uint4 prefetched = make_uint4(0, 0, 0, 0);
  if constexpr (PrefetchCodes) {
    prefetched = __ldcs(code_ptr + static_cast<size_t>(group_begin) * 32);
  }
  const half* single_input_row =
      (RowTiles == 1 && m > 0)
          ? (input + static_cast<size_t>(row < m ? row : (m - 1)) * k)
          : nullptr;

#pragma unroll 4
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int scale_group = group >> 3;
    if (!channel_scales && scale_group != loaded_scale_group) {
      loaded_scale =
          __ldg(scale_ptr + static_cast<size_t>(scale_group) * tiles_n32);
      loaded_scale_group = scale_group;
    }

    const uint4 packed =
        PrefetchCodes ? prefetched
                      : __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    uint4 next = make_uint4(0, 0, 0, 0);
    if constexpr (PrefetchCodes) {
      if (group + 1 < group_begin + groups_per_warp) {
        next = __ldcs(code_ptr + static_cast<size_t>(group + 1) * 32);
      }
    }
    half2 weights[8];
    if constexpr (FastDecoder) {
      fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
      fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
    } else {
      fp8x8_to_half2x4(make_uint2(packed.x, packed.y), weights);
      fp8x8_to_half2x4(make_uint2(packed.z, packed.w), weights + 4);
    }
    const half2 scale2 = __halves2half2(loaded_scale, loaded_scale);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      weights[i] = __hmul2(weights[i], scale2);
    }

    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      uint4 input01 = make_uint4(0, 0, 0, 0);
      uint4 input23 = make_uint4(0, 0, 0, 0);
      if constexpr (RowTiles == 1) {
        if (single_input_row != nullptr) {
          input01 =
              *reinterpret_cast<const uint4*>(single_input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(single_input_row +
                                                    group * 16 + 8);
        }
      } else {
        const int input_row_idx = row_tile * 8 + row;
        if (input_row_idx < m) {
          const half* input_row =
              input + static_cast<size_t>(input_row_idx) * k;
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
      }
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
    if constexpr (PrefetchCodes) {
      prefetched = next;
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[row_tile][0][i] += accum[row_tile][chain][i];
      }
    }
  }
  if constexpr (M1Only) {
    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int i = pair * 4 + offset;
          const int output_col =
              offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          partials[projection][warp][quadpair * 8 + output_col] =
              accum[0][0][i];
        }
      }
    }
  } else {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int output_row =
            row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int output_col =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partials[projection][warp][output_row * 32 + quadpair * 8 +
                                   output_col] = accum[row_tile][0][i];
      }
    }
  }
  __syncthreads();

  constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
  for (int element = threadIdx.x; element < kOutputElements;
       element += blockDim.x) {
    float gate = 0.0f;
    float up = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
      gate += partials[0][k_warp][element];
      up += partials[1][k_warp][element];
    }
    if constexpr (M1Only) {
      const float silu = gate / (1.0f + __expf(-gate));
      output[blockIdx.x * 32 + element] = __float2half(silu * up);
    } else {
      const int output_row = element >> 5;
      const int output_col = element & 31;
      if (output_row < m) {
        const float silu = gate / (1.0f + __expf(-gate));
        output[static_cast<size_t>(output_row) * hidden + blockIdx.x * 32 +
               output_col] = __float2half(silu * up);
      }
    }
  }
}

template <int SplitK, int NAcc, bool FastDecoder, bool PrefetchCodes,
          bool M1Only = false, int RowTiles = 1>
void launch_fp8_qpn8_gated_pair_sm70(const uint8_t* codes,
                                     const half* group_scales,
                                     const half* input, half* output,
                                     int hidden, int k, int m,
                                     bool channel_scales, cudaStream_t stream) {
  fp8_qpn8_gated_pair_sm70_kernel<SplitK, NAcc, FastDecoder, PrefetchCodes,
                                  M1Only, RowTiles>
      <<<(hidden / 32), (64 * SplitK), 0, stream>>>(
          codes, group_scales, input, output, hidden, k, m, channel_scales);
}

template <int SplitK, int NAcc>
__global__ void fp8_qpn8_split_cta_m1_stage1_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ channel_scales,
    const half* __restrict__ input, float* __restrict__ partials, int n,
    int k) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int split = blockIdx.y;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  const int groups_per_split = groups_k16 / SplitK;
  const int group_begin = split * groups_per_split;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half scale =
      __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  const half2 scale2 = __halves2half2(scale, scale);

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[chain][index] = 0.0f;
    }
  }

#pragma unroll 4
  for (int group = group_begin; group < group_begin + groups_per_split;
       ++group) {
    const uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    half2 weights[8];
    fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      weights[index] = __hmul2(weights[index], scale2);
    }

    uint4 input01 = make_uint4(0, 0, 0, 0);
    uint4 input23 = make_uint4(0, 0, 0, 0);
    if (row == 0) {
      input01 = *reinterpret_cast<const uint4*>(input + group * 16);
      input23 = *reinterpret_cast<const uint4*>(input + group * 16 + 8);
    }
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    VLLM_SM70_MMA_8N8K4(accum[0], a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[0][index] += accum[chain][index];
    }
  }

  if ((lane & 17) == 0) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int offset = 0; offset < 2; ++offset) {
        const int index = pair * 4 + offset;
        const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
        const int column = tile * 32 + quadpair * 8 + output_col;
        partials[static_cast<size_t>(split) * n + column] = accum[0][index];
      }
    }
  }
}

template <int SplitK>
__global__ void fp8_qpn8_split_cta_m1_reduce_sm70_kernel(
    half* __restrict__ output, const float* __restrict__ partials, int n) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= n) {
    return;
  }
  float value = 0.0f;
#pragma unroll
  for (int split = 0; split < SplitK; ++split) {
    value += partials[static_cast<size_t>(split) * n + column];
  }
  output[column] = __float2half(value);
}

template <int SplitK>
__global__ void fp8_qpn8_hc_down_silu_reduce_sm70_kernel(
    half* __restrict__ lora, half* __restrict__ injection,
    const float* __restrict__ partials, int n) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= 324) {
    return;
  }
  float value = 0.0f;
#pragma unroll
  for (int split = 0; split < SplitK; ++split) {
    value += partials[static_cast<size_t>(split) * n + column];
  }
  const half rounded = __float2half(value);
  if (column < 320) {
    const float scaled = __half2float(rounded) * 0.25f;
    lora[column] = __float2half(scaled / (1.0f + __expf(-scaled)));
  } else {
    injection[column - 320] = rounded;
  }
}

template <int SplitK, int NAcc>
__global__ void fp8_qpn8_hc_up_gate_mix_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ channel_scales,
    const half* __restrict__ lora, const half* __restrict__ xn,
    half* __restrict__ output) {
  constexpr int kHC = 4;
  constexpr int kHidden = 2560;
  constexpr int kK = 320;
  constexpr int kGroupsK16 = kK / 16;
  constexpr int kGroupsPerSplit = kGroupsK16 / SplitK;
  constexpr int kHiddenTiles = kHidden / 32;
  __shared__ float partials[kHC][SplitK][32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int stream = warp / SplitK;
  const int split = warp - stream * SplitK;
  const int tile = blockIdx.x + stream * kHiddenTiles;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int group_begin = split * kGroupsPerSplit;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * kGroupsK16 * 32 + lane;
  const half scale =
      __ldg(channel_scales + tile * 32 + qpn8_col_from_lane(lane));
  const half2 scale2 = __halves2half2(scale, scale);

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[chain][index] = 0.0f;
    }
  }

#pragma unroll
  for (int group = group_begin; group < group_begin + kGroupsPerSplit;
       ++group) {
    const uint4 packed = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
    half2 weights[8];
    fp8x8_to_half2x4_fast(make_uint2(packed.x, packed.y), weights);
    fp8x8_to_half2x4_fast(make_uint2(packed.z, packed.w), weights + 4);
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      weights[index] = __hmul2(weights[index], scale2);
    }

    uint4 input01 = make_uint4(0, 0, 0, 0);
    uint4 input23 = make_uint4(0, 0, 0, 0);
    if (row == 0) {
      input01 = *reinterpret_cast<const uint4*>(lora + group * 16);
      input23 = *reinterpret_cast<const uint4*>(lora + group * 16 + 8);
    }
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    VLLM_SM70_MMA_8N8K4(accum[0], a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_MMA_8N8K4(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_MMA_8N8K4(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_MMA_8N8K4(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      accum[0][index] += accum[chain][index];
    }
  }
  if ((lane & 17) == 0) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int offset = 0; offset < 2; ++offset) {
        const int index = pair * 4 + offset;
        const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
        partials[stream][split][quadpair * 8 + output_col] = accum[0][index];
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int inner = blockIdx.x * 32 + threadIdx.x;
    float mixed = 0.0f;
#pragma unroll
    for (int hc_stream = 0; hc_stream < kHC; ++hc_stream) {
      float gate = 0.0f;
#pragma unroll
      for (int k_split = 0; k_split < SplitK; ++k_split) {
        gate += partials[hc_stream][k_split][threadIdx.x];
      }
      gate = __half2float(__float2half(gate));
      const float normalized = __half2float(xn[hc_stream * kHidden + inner]);
      mixed += normalized / (1.0f + __expf(-gate));
    }
    output[inner] = __float2half(mixed * 0.25f);
  }
}

__global__ void fp8_qpn8_hc_down_transform_sm70_kernel(
    const half* __restrict__ down, half* __restrict__ lora,
    half* __restrict__ injection, int m, int down_stride) {
  constexpr int kLora = 320;
  constexpr int kInjection = 4;
  constexpr int kLogicalN = kLora + kInjection;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kLogicalN) {
    return;
  }
  const int row = index / kLogicalN;
  const int column = index - row * kLogicalN;
  const half value = down[static_cast<size_t>(row) * down_stride + column];
  if (column < kLora) {
    const float scaled = __half2float(value) * 0.25f;
    lora[static_cast<size_t>(row) * kLora + column] =
        __float2half(scaled / (1.0f + __expf(-scaled)));
  } else {
    injection[static_cast<size_t>(row) * kInjection + column - kLora] = value;
  }
}

__global__ void fp8_qpn8_hc_gate_mix_sm70_kernel(const half* __restrict__ xn,
                                                 const half* __restrict__ gate,
                                                 half* __restrict__ output,
                                                 int m) {
  constexpr int kHC = 4;
  constexpr int kHidden = 2560;
  constexpr int kN = kHC * kHidden;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * kHidden) {
    return;
  }
  const int row = index / kHidden;
  const int inner = index - row * kHidden;
  float mixed = 0.0f;
#pragma unroll
  for (int stream = 0; stream < kHC; ++stream) {
    const size_t offset =
        static_cast<size_t>(row) * kN + stream * kHidden + inner;
    const float gate_value = __half2float(gate[offset]);
    const float normalized = __half2float(xn[offset]);
    mixed += normalized / (1.0f + __expf(-gate_value));
  }
  output[index] = __float2half(mixed * 0.25f);
}

}  // namespace

void fp8_qpn8_split_cta_m1_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor channel_scales,
                                    torch::Tensor partials, int64_t split_k,
                                    int64_t accumulator_chains) {
  TORCH_CHECK(out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  channel_scales.is_cuda() && partials.is_cuda(),
              "fp8_qpn8_split_cta_m1_sm70_out: tensors must be CUDA");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16 &&
                  partials.scalar_type() == torch::kFloat32,
              "fp8_qpn8_split_cta_m1_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
                  codes.is_contiguous() && channel_scales.is_contiguous() &&
                  partials.is_contiguous(),
              "fp8_qpn8_split_cta_m1_sm70_out: tensors must be contiguous");
  const int64_t n = out.size(1);
  const int64_t k = input.size(1);
  TORCH_CHECK(out.dim() == 2 && input.dim() == 2 && out.size(0) == 1 &&
                  input.size(0) == 1 && n > 0 && n % 32 == 0 && k > 0 &&
                  k % 16 == 0,
              "fp8_qpn8_split_cta_m1_sm70_out: shape mismatch");
  TORCH_CHECK(codes.numel() == n * k && channel_scales.numel() == n &&
                  partials.numel() >= split_k * n,
              "fp8_qpn8_split_cta_m1_sm70_out: workspace mismatch");
  TORCH_CHECK(split_k == 8 || split_k == 16 || split_k == 32,
              "fp8_qpn8_split_cta_m1_sm70_out: unsupported split_k");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_split_cta_m1_sm70_out: invalid split_k");
  TORCH_CHECK(accumulator_chains == 1 || accumulator_chains == 2,
              "fp8_qpn8_split_cta_m1_sm70_out: invalid accumulator chains");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(n / 32),
                  static_cast<unsigned>(split_k));
  auto launch = [&](auto split, auto chains) {
    constexpr int kSplit = decltype(split)::value;
    constexpr int kChains = decltype(chains)::value;
    fp8_qpn8_split_cta_m1_stage1_sm70_kernel<kSplit, kChains>
        <<<grid, 32, 0, stream>>>(
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
            partials.data_ptr<float>(), static_cast<int>(n),
            static_cast<int>(k));
    constexpr int kThreads = 256;
    fp8_qpn8_split_cta_m1_reduce_sm70_kernel<kSplit>
        <<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            partials.data_ptr<float>(), static_cast<int>(n));
  };

  if (split_k == 8 && accumulator_chains == 1) {
    launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
  } else if (split_k == 8) {
    launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
  } else if (split_k == 16 && accumulator_chains == 1) {
    launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
  } else if (split_k == 16) {
    launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
  } else if (accumulator_chains == 1) {
    launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
  } else {
    launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_hc_down_silu_sm70_out(torch::Tensor lora, torch::Tensor injection,
                                    torch::Tensor input, torch::Tensor codes,
                                    torch::Tensor channel_scales,
                                    torch::Tensor partials) {
  TORCH_CHECK(lora.is_cuda() && injection.is_cuda() && input.is_cuda() &&
                  codes.is_cuda() && channel_scales.is_cuda() &&
                  partials.is_cuda(),
              "fp8_qpn8_hc_down_silu_sm70_out: tensors must be CUDA");
  TORCH_CHECK(lora.scalar_type() == torch::kFloat16 &&
                  injection.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16 &&
                  partials.scalar_type() == torch::kFloat32,
              "fp8_qpn8_hc_down_silu_sm70_out: dtype mismatch");
  TORCH_CHECK(lora.is_contiguous() && injection.is_contiguous() &&
                  input.is_contiguous() && codes.is_contiguous() &&
                  channel_scales.is_contiguous() && partials.is_contiguous(),
              "fp8_qpn8_hc_down_silu_sm70_out: tensors must be contiguous");
  constexpr int64_t kN = 352;
  constexpr int64_t kK = 10240;
  constexpr int64_t kSplitK = 32;
  TORCH_CHECK(lora.numel() == 320 && injection.numel() == 4 &&
                  input.dim() == 2 && input.size(0) == 1 &&
                  input.size(1) == kK && codes.numel() >= kN * kK &&
                  channel_scales.numel() >= kN &&
                  partials.numel() >= kSplitK * kN,
              "fp8_qpn8_hc_down_silu_sm70_out: shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp8_qpn8_split_cta_m1_stage1_sm70_kernel<32, 1>
      <<<dim3(kN / 32, kSplitK), 32, 0, stream>>>(
          codes.data_ptr<uint8_t>(),
          reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
          partials.data_ptr<float>(), kN, kK);
  constexpr int kThreads = 256;
  fp8_qpn8_hc_down_silu_reduce_sm70_kernel<32><<<2, kThreads, 0, stream>>>(
      reinterpret_cast<half*>(lora.data_ptr<at::Half>()),
      reinterpret_cast<half*>(injection.data_ptr<at::Half>()),
      partials.data_ptr<float>(), kN);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_hc_up_gate_mix_sm70_out(torch::Tensor out, torch::Tensor lora,
                                      torch::Tensor xn, torch::Tensor codes,
                                      torch::Tensor channel_scales) {
  TORCH_CHECK(out.is_cuda() && lora.is_cuda() && xn.is_cuda() &&
                  codes.is_cuda() && channel_scales.is_cuda(),
              "fp8_qpn8_hc_up_gate_mix_sm70_out: tensors must be CUDA");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  lora.scalar_type() == torch::kFloat16 &&
                  xn.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  channel_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_hc_up_gate_mix_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && lora.is_contiguous() &&
                  xn.is_contiguous() && codes.is_contiguous() &&
                  channel_scales.is_contiguous(),
              "fp8_qpn8_hc_up_gate_mix_sm70_out: tensors must be contiguous");
  constexpr int64_t kHC = 4;
  constexpr int64_t kHidden = 2560;
  constexpr int64_t kK = 320;
  constexpr int64_t kN = kHC * kHidden;
  TORCH_CHECK(out.numel() == kHidden && lora.numel() == kK &&
                  xn.numel() == kN && codes.numel() == kN * kK &&
                  channel_scales.numel() == kN,
              "fp8_qpn8_hc_up_gate_mix_sm70_out: shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(lora));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fp8_qpn8_hc_up_gate_mix_sm70_kernel<4, 2>
      <<<kHidden / 32, kHC * 4 * 32, 0, stream>>>(
          codes.data_ptr<uint8_t>(),
          reinterpret_cast<const half*>(channel_scales.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(lora.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
          reinterpret_cast<half*>(out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> fp8_qpn8_prepare_sm70(torch::Tensor qweight,
                                                 torch::Tensor scales) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(),
              "fp8_qpn8_prepare_sm70: tensors must be CUDA tensors");
  const bool is_int8 = qweight.scalar_type() == torch::kInt8;
  TORCH_CHECK(is_int8 || qweight.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "fp8_qpn8_prepare_sm70: weight must be float8_e4m3fn or int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
              "fp8_qpn8_prepare_sm70: scales must be float32");
  TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2,
              "fp8_qpn8_prepare_sm70: tensors must be 2D");
  TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(),
              "fp8_qpn8_prepare_sm70: tensors must be contiguous");
  TORCH_CHECK(qweight.get_device() == scales.get_device(),
              "fp8_qpn8_prepare_sm70: tensors must share one device");

  const int64_t n = qweight.size(0);
  const int64_t k = qweight.size(1);
  if (is_int8) {
    TORCH_CHECK(n > 0 && n % 32 == 0 && k >= 256 && k % 128 == 0,
                "fp8_qpn8_prepare_sm70: int8 row-group scales require "
                "N%32=0, K>=256 and K%128=0");
    TORCH_CHECK(scales.size(0) == n && scales.size(1) == k / 128,
                "fp8_qpn8_prepare_sm70: int8 expected scales [N, K/128]");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(qweight));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto codes = torch::empty(
        {k, n},
        torch::TensorOptions().device(qweight.device()).dtype(torch::kUInt8));
    auto group_scales = torch::empty(
        {k / 128, n},
        torch::TensorOptions().device(qweight.device()).dtype(torch::kFloat16));
    const int64_t weight_numel = n * k;
    const int weight_blocks = static_cast<int>(
        (weight_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
    int8_qpn8_prepack_sm70_kernel<<<weight_blocks, kQpn8PrepareThreads, 0,
                                    stream>>>(
        codes.data_ptr<uint8_t>(), qweight.data_ptr<int8_t>(),
        static_cast<int>(n), static_cast<int>(k));
    const int64_t scale_numel = group_scales.numel();
    const int scale_blocks = static_cast<int>(
        (scale_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
    int8_qpn8_row_group_scale_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads,
                                            0, stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n),
        static_cast<int>(k / 128));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {codes, group_scales};
  }

  const bool channel_scales = scales.size(0) == n && scales.size(1) == 1;
  const bool block_scales =
      scales.size(0) == n / 128 && scales.size(1) == k / 128;
  TORCH_CHECK(channel_scales ? (n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0)
                             : (n > 0 && n % 128 == 0 && k > 0 && k % 128 == 0),
              "fp8_qpn8_prepare_sm70: channel scales require N%32=K%16=0; "
              "block scales require N%128=K%128=0");
  TORCH_CHECK(channel_scales || block_scales,
              "fp8_qpn8_prepare_sm70: expected channel scales [N, 1] or "
              "block scales [N/128, K/128]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qweight));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto codes = torch::empty(
      {k, n},
      torch::TensorOptions().device(qweight.device()).dtype(torch::kUInt8));
  auto group_scales = torch::empty(
      {channel_scales ? 1 : k / 128, channel_scales ? n : n / 32},
      torch::TensorOptions().device(qweight.device()).dtype(torch::kFloat16));

  const int64_t weight_numel = n * k;
  const int weight_blocks = static_cast<int>(
      (weight_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  fp8_qpn8_prepack_sm70_kernel<<<weight_blocks, kQpn8PrepareThreads, 0,
                                 stream>>>(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(qweight.data_ptr()), static_cast<int>(n),
      static_cast<int>(k));

  const int64_t scale_numel = group_scales.numel();
  const int scale_blocks = static_cast<int>(
      (scale_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  if (channel_scales) {
    fp8_qpn8_channel_scale_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads, 0,
                                         stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n));
  } else {
    fp8_qpn8_scale_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads, 0,
                                 stream>>>(
        reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
        scales.data_ptr<float>(), static_cast<int>(n / 128),
        static_cast<int>(k / 128));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {codes, group_scales};
}

void fp8_qpn8_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                  torch::Tensor group_scales) {
  TORCH_CHECK(out.is_cuda() && codes.is_cuda() && group_scales.is_cuda(),
              "fp8_qpn8_dequantize_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  group_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_dequantize_sm70_out: dtype mismatch");
  TORCH_CHECK(out.dim() == 2 && codes.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_dequantize_sm70_out: tensors must be 2D");
  TORCH_CHECK(out.is_contiguous() && codes.is_contiguous() &&
                  group_scales.is_contiguous(),
              "fp8_qpn8_dequantize_sm70_out: tensors must be contiguous");
  TORCH_CHECK(out.get_device() == codes.get_device() &&
                  out.get_device() == group_scales.get_device(),
              "fp8_qpn8_dequantize_sm70_out: tensors must share one device");

  const int64_t k = out.size(0);
  const int64_t n = out.size(1);
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  const bool row_group_int8 = k >= 256 && k % 128 == 0 &&
                              group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  const bool block_scales =
      group_scales.size(0) == k / 128 && group_scales.size(1) == n / 32;
  TORCH_CHECK(
      channel_scales
          ? (n > 0 && n % 32 == 0 && k > 0 && k % 16 == 0)
          : (row_group_int8 ? (n > 0 && n % 32 == 0 && k >= 256 && k % 128 == 0)
                            : (n > 0 && n % 128 == 0 && k > 0 && k % 128 == 0)),
      "fp8_qpn8_dequantize_sm70_out: channel scales require "
      "N%32=K%16=0; row-group int8 requires N%32=K%128=0; "
      "block scales require N%128=K%128=0");
  TORCH_CHECK(codes.numel() == k * n,
              "fp8_qpn8_dequantize_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || row_group_int8 || block_scales,
              "fp8_qpn8_dequantize_sm70_out: scale shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(out));
  const int64_t word_count = k * n / 16;
  const int blocks = static_cast<int>((word_count + kQpn8PrepareThreads - 1) /
                                      kQpn8PrepareThreads);
  if (row_group_int8) {
    fp8_qpn8_dequantize_sm70_kernel<true>
        <<<blocks, kQpn8PrepareThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
            static_cast<int>(n), static_cast<int>(k), false);
  } else {
    fp8_qpn8_dequantize_sm70_kernel<false>
        <<<blocks, kQpn8PrepareThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
            static_cast<int>(n), static_cast<int>(k), channel_scales);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                               torch::Tensor input, torch::Tensor codes,
                               torch::Tensor group_scales, bool gated_silu) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda(),
              "fp8_qpn8_prefill_sm70_out: input and output must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "fp8_qpn8_prefill_sm70_out: input and output must be float16");
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && dense_weight_ptr != 0,
              "fp8_qpn8_prefill_sm70_out: invalid input or workspace");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous(),
              "fp8_qpn8_prefill_sm70_out: tensors must be contiguous");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k,
              "fp8_qpn8_prefill_sm70_out: code shape mismatch");
  TORCH_CHECK(out.size(0) == m && out.size(1) == (gated_silu ? n / 2 : n),
              "fp8_qpn8_prefill_sm70_out: output shape mismatch");

  auto dense_weight = torch::from_blob(
      reinterpret_cast<void*>(dense_weight_ptr), {k, n}, input.options());
  fp8_qpn8_dequantize_sm70_out(dense_weight, codes, group_scales);
  if (!gated_silu) {
    at::mm_out(out, input, dense_weight);
    return;
  }

  auto gate_up = at::mm(input, dense_weight);
  constexpr int kThreads = 256;
  fp8_qpn8_silu_and_mul_sm70_kernel<<<static_cast<int>(m), kThreads, 0,
                                      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate_up.data_ptr<at::Half>()),
      static_cast<int>(m), static_cast<int>(n / 2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                            torch::Tensor codes, torch::Tensor group_scales,
                            int64_t split_k, int64_t accumulator_chains,
                            bool fast_decoder, bool prefetch_codes) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "fp8_qpn8_gemm_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "fp8_qpn8_gemm_sm70_out: input and output must be float16");
  TORCH_CHECK(codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_gemm_sm70_out: codes must be uint8");
  TORCH_CHECK(group_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_gemm_sm70_out: group scales must be float16");
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_gemm_sm70_out: expected 2D tensors");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "fp8_qpn8_gemm_sm70_out: tensors must be contiguous");
  TORCH_CHECK(input.get_device() == out.get_device() &&
                  input.get_device() == codes.get_device() &&
                  input.get_device() == group_scales.get_device(),
              "fp8_qpn8_gemm_sm70_out: tensors must share one device");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 64,
              "fp8_qpn8_gemm_sm70_out: M must be in [1, 64]");
  TORCH_CHECK(out.size(0) == m, "fp8_qpn8_gemm_sm70_out: output M mismatch");
  TORCH_CHECK(n > 0 && n % 32 == 0,
              "fp8_qpn8_gemm_sm70_out: N must be a positive multiple of 32");
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  const bool row_group_int8 = k >= 256 && k % 128 == 0 &&
                              group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  const bool block_scales =
      group_scales.size(0) == k / 128 && group_scales.size(1) == n / 32;
  TORCH_CHECK(channel_scales ? (k > 0 && k % 16 == 0) : (k > 0 && k % 128 == 0),
              "fp8_qpn8_gemm_sm70_out: channel scales require K%16=0; "
              "block/row-group scales require K%128=0");
  TORCH_CHECK(codes.numel() == n * k,
              "fp8_qpn8_gemm_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || row_group_int8 || block_scales,
              "fp8_qpn8_gemm_sm70_out: scale shape mismatch");
  TORCH_CHECK(m <= 8 || channel_scales || row_group_int8,
              "fp8_qpn8_gemm_sm70_out: M=9..64 requires channel or row-group "
              "int8 scales");
  TORCH_CHECK(split_k == 4 || split_k == 8 || split_k == 12 || split_k == 16 ||
                  split_k == 32,
              "fp8_qpn8_gemm_sm70_out: unsupported split_k");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_gemm_sm70_out: K/16 must be divisible by split_k");
  TORCH_CHECK(m <= 8 || split_k <= 16,
              "fp8_qpn8_gemm_sm70_out: M=9..64 does not support split_k 32");
  TORCH_CHECK(accumulator_chains == 1 || accumulator_chains == 2,
              "fp8_qpn8_gemm_sm70_out: accumulator_chains must be 1 or 2");
  TORCH_CHECK(!prefetch_codes || fast_decoder,
              "fp8_qpn8_gemm_sm70_out: prefetch experiment requires the "
              "fast decoder");
  const bool exact_shape_split = split_k == 12;
  TORCH_CHECK(!exact_shape_split ||
                  (accumulator_chains == 2 && fast_decoder && !prefetch_codes),
              "fp8_qpn8_gemm_sm70_out: split_k 12 requires the "
              "fast decoder, two accumulator chains, and no prefetch");
  TORCH_CHECK(m <= 16 || (row_group_int8 && fast_decoder && !prefetch_codes) ||
                  ((split_k == 8 || split_k == 12 || split_k == 16) &&
                   accumulator_chains == 2 && fast_decoder && !prefetch_codes),
              "fp8_qpn8_gemm_sm70_out: M=17..64 requires split_k 8/12/16 (or "
              "row-group int8), the fast decoder, and no prefetch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = codes.data_ptr<uint8_t>();
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  constexpr bool qpn8_ctask_en = true;
  constexpr int qpn8_fc_cs = 8;
  constexpr int qpn8_conv_cs = 8;
  constexpr bool qpn8_qkv_w8 = true;

  if (row_group_int8) {
    if (qpn8_ctask_en && m <= 8 && fast_decoder && !prefetch_codes) {
      const int tiles = static_cast<int>(n / 32);
      const int k_blocks = static_cast<int>(k / 128);
      if (tiles <= kMaxCtaSkTiles) {
#define VLLM_QPN8_LAUNCH_INT8_CTASK(W, CS, MKB)                            \
  do {                                                                     \
    fp8_qpn8_splitk_cta_sm70_kernel<W, CS, false, false, true, MKB>        \
        <<<tiles*(CS), (W) * 32, 0, stream>>>(                             \
            code_ptr, scale_ptr, input_ptr, output_ptr, nullptr, nullptr,  \
            nullptr, nullptr, 0, static_cast<int>(n), static_cast<int>(n), \
            static_cast<int>(k), static_cast<int>(m));                     \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                        \
    return;                                                                \
  } while (0)
        if (tiles == 8 && k_blocks == 16 && tiles * 8 <= kMaxCtaSkSlots) {
          VLLM_QPN8_LAUNCH_INT8_CTASK(2, 8,
                                      false);  // sel_hid (256x2048): 64 CTAs
        } else if (tiles == 16 && k_blocks == 80 &&
                   tiles * 5 <= kMaxCtaSkSlots) {
          VLLM_QPN8_LAUNCH_INT8_CTASK(
              8, 5, true);  // fc (512x10240): 80 CTAs, 2 kb/warp
        } else if (tiles == 16 && k_blocks == 16 &&
                   tiles * 4 <= kMaxCtaSkSlots) {
          VLLM_QPN8_LAUNCH_INT8_CTASK(4, 4,
                                      false);  // conv_kproj (512x2048): 64 CTAs
        } else if (tiles <= 48 && k_blocks == 16 &&
                   tiles * 2 <= kMaxCtaSkSlots) {
          VLLM_QPN8_LAUNCH_INT8_CTASK(8, 2,
                                      false);  // ctx_kv (1280x2048): 80 CTAs
        } else if (m >= 2 && tiles == 64 && k_blocks == 8) {
          // out_proj (2048x1024): 8 warps x 1 K=128 block/warp hoists scales
          // out of the inner K-loop (eliminating 8x __hmul2 per K=16 step).
          launch_fp8_qpn8_sm70<8, 2, true, false, false, 1, true>(
              code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
              static_cast<int>(k), static_cast<int>(m), false, stream);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          return;
        }
#undef VLLM_QPN8_LAUNCH_INT8_CTASK
      }
    }
    if (m > 8 && fast_decoder && !prefetch_codes) {
      launch_int8_qpn8_wmma_sm70<false, false>(
          code_ptr, scale_ptr, input_ptr, output_ptr, nullptr, nullptr, nullptr,
          nullptr, 0, static_cast<int>(n), static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (m == 1 && accumulator_chains == 2 && (split_k == 12 || split_k == 16)) {
      if (split_k == 12) {
        launch_fp8_qpn8_sm70<12, 2, true, false, true, 1, true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), 1, false, stream);
      } else {
        launch_fp8_qpn8_sm70<16, 2, true, false, true, 1, true>(
            code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), 1, false, stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    constexpr bool qpn8_sk8_exact_en = true;
    constexpr bool qpn8_t16_en = true;
    if (qpn8_sk8_exact_en && m <= 8 && split_k == 8 &&
        accumulator_chains == 1 && k == 2048) {
      int8_qpn8_sk8_k2048_exact_kernel<<<static_cast<int>(n / 32), 256, 0,
                                         stream>>>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (qpn8_t16_en && m >= 2 && m <= 8 && split_k == 16 &&
        accumulator_chains == 1 && k == 2048 && n >= 2048 && n <= 8192) {
      int8_qpn8_tile16_w8_k2048_kernel<false, false, 1>
          <<<static_cast<int>(n / 16), 256, 0, stream>>>(
              code_ptr, scale_ptr, input_ptr, output_ptr, nullptr, nullptr,
              nullptr, nullptr, 0, static_cast<int>(n), static_cast<int>(n),
              static_cast<int>(k), static_cast<int>(m));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
#define VLLM_LAUNCH_INT8_QPN8(SPLIT, NACC)                                 \
  do {                                                                     \
    if (m <= 8) {                                                          \
      launch_fp8_qpn8_sm70<SPLIT, NACC, true, false, false, 1, true>(      \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
          static_cast<int>(k), static_cast<int>(m), false, stream);        \
    } else if constexpr (SPLIT <= 16) {                                    \
      launch_fp8_qpn8_sm70<SPLIT, NACC, true, false, false, 2, true>(      \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
          static_cast<int>(k), static_cast<int>(m), false, stream);        \
    } else {                                                               \
      TORCH_CHECK(false, "INT8 QPN8 M=9..16 does not support split_k ",    \
                  SPLIT);                                                  \
    }                                                                      \
  } while (0)
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(4, 1);
    } else if (split_k == 4) {
      VLLM_LAUNCH_INT8_QPN8(4, 2);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(8, 1);
    } else if (split_k == 8) {
      VLLM_LAUNCH_INT8_QPN8(8, 2);
    } else if (split_k == 12) {
      VLLM_LAUNCH_INT8_QPN8(12, 2);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(16, 1);
    } else if (split_k == 16) {
      VLLM_LAUNCH_INT8_QPN8(16, 2);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_INT8_QPN8(32, 1);
    } else {
      VLLM_LAUNCH_INT8_QPN8(32, 2);
    }
#undef VLLM_LAUNCH_INT8_QPN8
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (m > 8 && m <= 16 && channel_scales && n >= 2048 && n % 64 == 0 &&
      k >= 1024 && accumulator_chains == 2 && fast_decoder && !prefetch_codes) {
    if (split_k == 8) {
      vllm::sm70::launch_qpn_pair_m16<Fp8PairReader, 8, false>(
          out, input, codes, group_scales, 1.0f, stream);
      return;
    }
    if (split_k == 12 && k >= 1536) {
      vllm::sm70::launch_qpn_pair_m16<Fp8PairReader, 12, false>(
          out, input, codes, group_scales, 1.0f, stream);
      return;
    }
    if (split_k == 16 && k >= 1536) {
      vllm::sm70::launch_qpn_pair_m16<Fp8PairReader, 16, false>(
          out, input, codes, group_scales, 1.0f, stream);
      return;
    }
  }

  if (m > 16) {
    if (m > 40) {
      for (int64_t row = 0; row < m; row += 32) {
        const int64_t rows = std::min<int64_t>(32, m - row);
        fp8_qpn8_gemm_sm70_out(out.narrow(0, row, rows),
                               input.narrow(0, row, rows), codes, group_scales,
                               split_k, accumulator_chains, fast_decoder,
                               prefetch_codes);
      }
      return;
    }
    // Amortize the extra activation kernel only over large dense projections.
    // A full M32 tile also benefits on short-K/split-8/12 projections. Partial
    // row tiles retain their established unroll tradeoff.
    if (n >= 2048 && ((split_k == 16 && k >= 4096) ||
                      ((m % 8 == 0) && split_k == 12 && k >= 1536) ||
                      ((m % 8 == 0) && split_k == 8 && k >= 1024))) {
      torch::Tensor packed_input;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_input, stream);
      if (split_k == 8) {
        launch_fp8_qpn8_m32_twophase_sm70<8, true>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      } else if (split_k == 12) {
        launch_fp8_qpn8_m32_twophase_sm70<12, true>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      } else {
        launch_fp8_qpn8_m32_twophase_sm70<16, true>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      }
    } else if (split_k == 8) {
      launch_fp8_qpn8_m32_twophase_sm70<8>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
    } else if (split_k == 12) {
      launch_fp8_qpn8_m32_twophase_sm70<12>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
    } else {
      launch_fp8_qpn8_m32_twophase_sm70<16>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), static_cast<int>(m), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (qpn8_ctask_en && m <= 8 && channel_scales && fast_decoder &&
      !prefetch_codes) {
    const int tiles = static_cast<int>(n / 32);
    const int groups = static_cast<int>(k / 16);
    if (tiles <= kMaxCtaSkTiles) {
#define VLLM_QPN8_LAUNCH_CTASK(W, CS)                                      \
  do {                                                                     \
    fp8_qpn8_splitk_cta_sm70_kernel<W, CS, false, false, false>            \
        <<<tiles*(CS), (W) * 32, 0, stream>>>(                             \
            code_ptr, scale_ptr, input_ptr, output_ptr, nullptr, nullptr,  \
            nullptr, nullptr, 0, static_cast<int>(n), static_cast<int>(n), \
            static_cast<int>(k), static_cast<int>(m));                     \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                        \
    return;                                                                \
  } while (0)
      if (tiles == 8 && (groups % 32 == 0) && tiles * 8 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(4, 8);  // sel_hid (256x2048): 64 CTAs
      } else if (tiles == 16 && (groups % 64 == 0) && qpn8_fc_cs == 8 &&
                 tiles * 8 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(8, 8);  // fc (512x10240) CS=8: 128 CTAs
      } else if (tiles == 16 && (groups % 40 == 0) &&
                 tiles * 5 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(8, 5);  // fc (512x10240) CS=5: 80 CTAs
      } else if (tiles == 16 && (groups % 32 == 0) && qpn8_conv_cs == 8 &&
                 tiles * 8 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(4, 8);  // conv_kproj (512x2048) CS=8: 128 CTAs
      } else if (tiles == 16 && (groups % 16 == 0) &&
                 tiles * 4 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(4, 4);  // conv_kproj (512x2048) CS=4: 64 CTAs
      } else if (tiles == 24 && groups == 128 && qpn8_qkv_w8 &&
                 tiles * 8 <= kMaxCtaSkSlots) {
        fp8_qpn8_splitk_cta_sm70_kernel<8, 8, false, false, false, false, 2>
            <<<tiles * 8, 256, 0, stream>>>(
                code_ptr, scale_ptr, input_ptr, output_ptr, nullptr, nullptr,
                nullptr, nullptr, 0, static_cast<int>(n), static_cast<int>(n),
                static_cast<int>(k), static_cast<int>(m));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;  // dflash_qkv (768x2048): 192 CTAs, 2 groups/warp, REG:45
                 // STACK:0
      } else if (tiles == 24 && (groups % 32 == 0) && qpn8_qkv_w8 &&
                 tiles * 4 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(8,
                               4);  // dflash_qkv (768x1024) W=8 CS=4: 96 CTAs
      } else if (tiles == 24 && (groups % 16 == 0) &&
                 tiles * 4 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(4, 4);  // dflash_qkv (768x2048) W=4: 96 CTAs
      } else if (tiles <= 48 && (groups % 16 == 0) &&
                 tiles * 2 <= kMaxCtaSkSlots) {
        VLLM_QPN8_LAUNCH_CTASK(8, 2);  // ctx_kv (1280x2048): 80 CTAs
      }
#undef VLLM_QPN8_LAUNCH_CTASK
    }
  }

  // Keep the M=1 reduction order restricted to the two tuned output/down
  // projections. Extending it to the other split variants changed the frozen
  // random-sampling token stream without an end-to-end decode win.
  if (m == 1 && accumulator_chains == 2 && fast_decoder && !prefetch_codes &&
      (split_k == 12 || split_k == 16)) {
    if (split_k == 12) {
      launch_fp8_qpn8_sm70<12, 2, true, false, true>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), 1, channel_scales, stream);
    } else {
      launch_fp8_qpn8_sm70<16, 2, true, false, true>(
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
          static_cast<int>(k), 1, channel_scales, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (m <= 8 && channel_scales && fast_decoder && !prefetch_codes &&
      split_k == 16 && accumulator_chains == 1 && n >= 2560 && k >= 2048) {
    // Large-N/K channel-FP8 M<=8 projections (e.g. DFlash2 gate_up 3072x2048):
    // 1-deep __ldcs code prefetch overlaps HBM2 latency with FP8 decode+MMA
    // at REG:40 STACK:0 (bit-exact FP32 accumulation order).
    launch_fp8_qpn8_sm70<16, 1, true, true, false, 1>(
        code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),
        static_cast<int>(k), static_cast<int>(m), true, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

#define VLLM_LAUNCH_QPN8(SPLIT, NACC, FAST, PREFETCH)                        \
  do {                                                                       \
    if (m <= 8) {                                                            \
      launch_fp8_qpn8_sm70<SPLIT, NACC, FAST, PREFETCH, false, 1>(           \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),   \
          static_cast<int>(k), static_cast<int>(m), channel_scales, stream); \
    } else if constexpr (SPLIT <= 16) {                                      \
      launch_fp8_qpn8_sm70<SPLIT, NACC, FAST, PREFETCH, false, 2>(           \
          code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n),   \
          static_cast<int>(k), static_cast<int>(m), true, stream);           \
    } else {                                                                 \
      TORCH_CHECK(false, "QPN8 M=9..16 does not support split_k ", SPLIT);   \
    }                                                                        \
  } while (0)

  if (prefetch_codes) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(4, 1, true, true);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(4, 2, true, true);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(8, 1, true, true);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(8, 2, true, true);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(16, 1, true, true);
    } else if (split_k == 16 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(16, 2, true, true);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(32, 1, true, true);
    } else {
      VLLM_LAUNCH_QPN8(32, 2, true, true);
    }
  } else if (fast_decoder) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(4, 1, true, false);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(4, 2, true, false);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(8, 1, true, false);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(8, 2, true, false);
    } else if (split_k == 12) {
      VLLM_LAUNCH_QPN8(12, 2, true, false);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(16, 1, true, false);
    } else if (split_k == 16 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8(16, 2, true, false);
    } else if (split_k == 32 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8(32, 1, true, false);
    } else {
      VLLM_LAUNCH_QPN8(32, 2, true, false);
    }
  } else if (split_k == 4 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(4, 1, false, false);
  } else if (split_k == 4 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(4, 2, false, false);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(8, 1, false, false);
  } else if (split_k == 8 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(8, 2, false, false);
  } else if (split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(16, 1, false, false);
  } else if (split_k == 16 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8(16, 2, false, false);
  } else if (split_k == 32 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8(32, 1, false, false);
  } else {
    VLLM_LAUNCH_QPN8(32, 2, false, false);
  }
#undef VLLM_LAUNCH_QPN8

  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_gemm_ba_split_sm70_out(torch::Tensor qkv_out, torch::Tensor z_out,
                                     torch::Tensor b_out, torch::Tensor a_out,
                                     torch::Tensor input, torch::Tensor codes,
                                     torch::Tensor group_scales,
                                     torch::Tensor ba_weight) {
  TORCH_CHECK(qkv_out.is_cuda() && z_out.is_cuda() && b_out.is_cuda() &&
                  a_out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda() && ba_weight.is_cuda(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(qkv_out.scalar_type() == torch::kFloat16 &&
                  z_out.scalar_type() == torch::kFloat16 &&
                  b_out.scalar_type() == torch::kFloat16 &&
                  a_out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  ba_weight.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_gemm_ba_split_sm70_out: dtype mismatch");
  TORCH_CHECK(qkv_out.is_contiguous() && z_out.is_contiguous() &&
                  b_out.is_contiguous() && a_out.is_contiguous() &&
                  input.is_contiguous() && codes.is_contiguous() &&
                  group_scales.is_contiguous() && ba_weight.is_contiguous(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must be contiguous");
  TORCH_CHECK(qkv_out.get_device() == z_out.get_device() &&
                  qkv_out.get_device() == b_out.get_device() &&
                  qkv_out.get_device() == a_out.get_device() &&
                  qkv_out.get_device() == input.get_device() &&
                  qkv_out.get_device() == codes.get_device() &&
                  qkv_out.get_device() == group_scales.get_device() &&
                  qkv_out.get_device() == ba_weight.get_device(),
              "fp8_qpn8_gemm_ba_split_sm70_out: tensors must share one device");

  TORCH_CHECK(input.dim() == 2 && codes.dim() == 2 && qkv_out.dim() == 2 &&
              ba_weight.dim() == 2);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  const int64_t qkv_n = qkv_out.size(1);
  const int64_t z_n = n - qkv_n;
  const int64_t ba_n = ba_weight.size(0);
  TORCH_CHECK(n > 0 && n % 32 == 0 && qkv_n > 0 && z_n > 0 &&
              qkv_n + z_n == n && ba_n >= 0 && ba_n % 2 == 0);
  TORCH_CHECK(
      input.dim() == 2 && input.size(0) == 1 &&
          (k == 2048 || k == 2560 || k == 5120),
      "fp8_qpn8_gemm_ba_split_sm70_out: expected K=2048, 2560, or 5120");
  TORCH_CHECK(qkv_out.numel() == qkv_n && z_out.numel() == z_n &&
                  b_out.numel() == ba_n / 2 && a_out.numel() == ba_n / 2,
              "fp8_qpn8_gemm_ba_split_sm70_out: output shape mismatch");
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k && codes.size(1) == n,
              "fp8_qpn8_gemm_ba_split_sm70_out: code shape mismatch");
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == n;
  const bool row_group_int8 = group_scales.dim() == 2 && k >= 256 &&
                              k % 128 == 0 && group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  TORCH_CHECK(channel_scales || row_group_int8,
              "fp8_qpn8_gemm_ba_split_sm70_out: expected channel or row-group "
              "int8 scales");
  TORCH_CHECK(ba_weight.dim() == 2 && ba_weight.size(0) == ba_n &&
                  ba_weight.size(1) == k,
              "fp8_qpn8_gemm_ba_split_sm70_out: b/a weight shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_fp8_qpn8_ba_split_sm70(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
      reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
      reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
      static_cast<int>(ba_n), static_cast<int>(qkv_n), static_cast<int>(n),
      static_cast<int>(k), channel_scales, stream, row_group_int8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu);

static void fp8_qpn8_dispatch_ba_split_sm70_impl(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight, bool masked_rows) {
  TORCH_CHECK(input.dim() == 2 && codes.dim() == 2 && qkv_out.dim() == 2 &&
              ba_weight.dim() == 2);
  const int64_t k = input.size(1);
  const int64_t n = codes.size(1);
  const int64_t qkv_n = qkv_out.size(1);
  const int64_t z_n = n - qkv_n;
  const int64_t ba_n = ba_weight.size(0);
  TORCH_CHECK(n > 0 && n % 64 == 0 && qkv_n > 0 && z_n > 0 &&
              qkv_n + z_n == n && ba_n >= 0 && ba_n % 2 == 0);
  const int64_t m = input.size(0);
  TORCH_CHECK(
      input.dim() == 2 && (k == 2048 || k == 2560 || k == 5120) && m >= 1,
      "fp8_qpn8_dispatch_ba_split_sm70_out: bad input shape");
  TORCH_CHECK(qkv_out.is_cuda() && z_out.is_cuda() && b_out.is_cuda() &&
                  a_out.is_cuda() && qkvz_staging.is_cuda() &&
                  ba_staging.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda() && ba_weight.is_cuda(),
              "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must be CUDA");
  TORCH_CHECK(qkv_out.scalar_type() == torch::kFloat16 &&
                  z_out.scalar_type() == torch::kFloat16 &&
                  b_out.scalar_type() == torch::kFloat16 &&
                  a_out.scalar_type() == torch::kFloat16 &&
                  qkvz_staging.scalar_type() == torch::kFloat16 &&
                  ba_staging.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  ba_weight.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_dispatch_ba_split_sm70_out: dtype mismatch");
  TORCH_CHECK(
      qkv_out.is_contiguous() && z_out.is_contiguous() &&
          b_out.is_contiguous() && a_out.is_contiguous() &&
          qkvz_staging.is_contiguous() && ba_staging.is_contiguous() &&
          input.is_contiguous() && codes.is_contiguous() &&
          group_scales.is_contiguous() && ba_weight.is_contiguous(),
      "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must be contiguous");
  TORCH_CHECK(
      qkv_out.numel() == m * qkv_n && z_out.numel() == m * z_n &&
          b_out.numel() == m * ba_n / 2 && a_out.numel() == m * ba_n / 2 &&
          (qkvz_staging.numel() == 0 || qkvz_staging.numel() == m * n) &&
          (ba_staging.numel() == 0 || ba_staging.numel() == m * ba_n),
      "fp8_qpn8_dispatch_ba_split_sm70_out: output shape mismatch");
  TORCH_CHECK(
      qkv_out.get_device() == z_out.get_device() &&
          qkv_out.get_device() == b_out.get_device() &&
          qkv_out.get_device() == a_out.get_device() &&
          qkv_out.get_device() == qkvz_staging.get_device() &&
          qkv_out.get_device() == ba_staging.get_device() &&
          qkv_out.get_device() == input.get_device() &&
          qkv_out.get_device() == codes.get_device() &&
          qkv_out.get_device() == group_scales.get_device() &&
          qkv_out.get_device() == ba_weight.get_device(),
      "fp8_qpn8_dispatch_ba_split_sm70_out: tensors must share one device");
  TORCH_CHECK(codes.dim() == 2 && codes.size(0) == k && codes.size(1) == n,
              "fp8_qpn8_dispatch_ba_split_sm70_out: code shape mismatch");
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == n;
  const bool row_group_int8 = group_scales.dim() == 2 && k >= 256 &&
                              k % 128 == 0 && group_scales.size(0) == k / 128 &&
                              group_scales.size(1) == n;
  TORCH_CHECK(channel_scales || row_group_int8,
              "fp8_qpn8_dispatch_ba_split_sm70_out: scale shape mismatch");
  TORCH_CHECK(ba_weight.dim() == 2 && ba_weight.size(0) == ba_n &&
                  ba_weight.size(1) == k,
              "fp8_qpn8_dispatch_ba_split_sm70_out: b/a weight mismatch");
  const bool fused_batch =
      m > 8 && m <= 64 && (row_group_int8 || k == 2048 || k == 5120);
  TORCH_CHECK(m <= 8 || fused_batch || dense_weight_ptr != 0,
              "fp8_qpn8_dispatch_ba_split_sm70_out: large-M requires the "
              "dense QPN8 workspace");

  if (m == 1) {
    static std::once_flag route_log_once;
    std::call_once(route_log_once, []() {
      std::fprintf(stderr,
                   "SM70 GDN QPN8 + FP16 b/a split C++ route enabled.\n");
      std::fflush(stderr);
    });
    fp8_qpn8_gemm_ba_split_sm70_out(qkv_out, z_out, b_out, a_out, input, codes,
                                    group_scales, ba_weight);
    return;
  }

  if ((m == 8 || (masked_rows && m >= 2 && m < 8) ||
       (k == 2048 && m >= 2 && m <= 8)) &&
      (k == 2048 || k == 5120)) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    // Preserve the M8 QPN8 accumulation order with masked inactive rows.
    // Appended CTAs cover only the live b/a rows, avoiding padding and copies.
    // Use NAcc=1, Prefetch=false (REG: 40 -> 3 CTAs/SM instead of REG: 112 ->
    // 1 CTA/SM!) so all 112 CTAs (96 QKVZ + 16 b/a) fit in a single wave on
    // V100's 80 SMs instead of spilling into a 2nd wave!
    constexpr bool force_nacc2 = false;
    constexpr bool ba_ctask_en = false;
    constexpr int ba_ctask_cs = 2;
    if (ba_ctask_en && !force_nacc2 && k == 2048 && n <= 4096) {
      const int tiles = static_cast<int>(n / 32);
      if (ba_ctask_cs == 4 && tiles <= kMaxCtaSkTiles &&
          tiles * 4 <= kMaxCtaSkSlots) {
        if (row_group_int8) {
          fp8_qpn8_splitk_cta_sm70_kernel<4, 4, true, true, true>
              <<<tiles * 4 + static_cast<int>(ba_n), 128, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                  static_cast<int>(ba_n), static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        } else {
          fp8_qpn8_splitk_cta_sm70_kernel<4, 4, true, true, false>
              <<<tiles * 4 + static_cast<int>(ba_n), 128, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                  static_cast<int>(ba_n), static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
      if (tiles <= kMaxCtaSkTiles && tiles * 2 <= kMaxCtaSkSlots) {
        if (row_group_int8) {
          fp8_qpn8_splitk_cta_sm70_kernel<8, 2, true, true, true>
              <<<tiles * 2 + static_cast<int>(ba_n), 256, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                  static_cast<int>(ba_n), static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        } else {
          fp8_qpn8_splitk_cta_sm70_kernel<8, 2, true, true, false>
              <<<tiles * 2 + static_cast<int>(ba_n), 256, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                  static_cast<int>(ba_n), static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
    }
    constexpr bool ba_t16_en = true;
    if (row_group_int8) {
      if (force_nacc2) {
        fp8_qpn8_sm70_kernel<16, 2, true, true, false, true, true, 1, true>
            <<<(n / 32 + ba_n), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
                codes.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(
                    group_scales.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                static_cast<int>(ba_n), static_cast<int>(qkv_n),
                static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
                false);
      } else if (ba_t16_en && k == 2048) {
        if (ba_n > 0) {
          const int ba_ctas = static_cast<int>((ba_n + 1) / 2);
          int8_qpn8_tile16_w8_k2048_kernel<true, true, 2>
              <<<static_cast<int>(n / 16) + ba_ctas, 256, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                  static_cast<int>(ba_n), static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        } else {
          int8_qpn8_tile16_w8_k2048_kernel<false, true, 1>
              <<<static_cast<int>(n / 16), 256, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
                  codes.data_ptr<uint8_t>(),
                  reinterpret_cast<const half*>(
                      group_scales.data_ptr<at::Half>()),
                  reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(z_out.data_ptr<at::Half>()), nullptr,
                  nullptr, nullptr, 0, static_cast<int>(qkv_n),
                  static_cast<int>(n), static_cast<int>(k),
                  static_cast<int>(m));
        }
      } else {
        fp8_qpn8_sm70_kernel<16, 1, true, false, false, true, true, 1, true>
            <<<(n / 32 + ba_n), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
                codes.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(
                    group_scales.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                static_cast<int>(ba_n), static_cast<int>(qkv_n),
                static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
                false);
      }
    } else {
      if (force_nacc2) {
        fp8_qpn8_sm70_kernel<16, 2, true, false, false, true, true>
            <<<(n / 32 + ba_n), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
                codes.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(
                    group_scales.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                static_cast<int>(ba_n), static_cast<int>(qkv_n),
                static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
                true);
      } else {
        fp8_qpn8_sm70_kernel<16, 1, true, false, false, true, true>
            <<<(n / 32 + ba_n), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
                codes.data_ptr<uint8_t>(),
                reinterpret_cast<const half*>(
                    group_scales.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
                reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
                reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
                nullptr, reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
                reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
                static_cast<int>(ba_n), static_cast<int>(qkv_n),
                static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
                true);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (fused_batch) {
    // Verify batches: b/a runs in appended CTAs of the QKVZ launch, which also
    // writes z directly. This drops the GEMM, its reduction and the tail copy.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (row_group_int8) {
      if (ba_n > 0) {
        launch_int8_qpn8_wmma_sm70<true, true>(
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
            reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
            reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
            reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
            static_cast<int>(ba_n), static_cast<int>(qkv_n),
            static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
            stream);
      } else {
        launch_int8_qpn8_wmma_sm70<true, false>(
            codes.data_ptr<uint8_t>(),
            reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
            reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
            reinterpret_cast<half*>(z_out.data_ptr<at::Half>()), nullptr,
            nullptr, nullptr, 0, static_cast<int>(qkv_n), static_cast<int>(n),
            static_cast<int>(k), static_cast<int>(m), stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    const int64_t ch_max_m = (k == 5120) ? 32 : 40;
    if (m > ch_max_m) {
      for (int64_t row = 0; row < m; row += 32) {
        const int64_t rows = std::min<int64_t>(32, m - row);
        fp8_qpn8_dispatch_ba_split_sm70_impl(
            qkv_out.narrow(0, row, rows), z_out.narrow(0, row, rows),
            b_out.narrow(0, row, rows), a_out.narrow(0, row, rows),
            qkvz_staging.numel() == 0 ? qkvz_staging
                                      : qkvz_staging.narrow(0, row, rows),
            ba_staging.numel() == 0 ? ba_staging
                                    : ba_staging.narrow(0, row, rows),
            dense_weight_ptr, input.narrow(0, row, rows), codes, group_scales,
            ba_weight, masked_rows);
      }
      return;
    }
    const vllm::sm70::Sm70FusedBa fused{
        reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(ba_weight.data_ptr<at::Half>()),
        reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
        reinterpret_cast<half*>(a_out.data_ptr<at::Half>()),
        static_cast<int>(qkv_n),
        static_cast<int>(ba_n)};
    if (m <= 16) {
      vllm::sm70::launch_qpn_pair_m16_fused_ba<Fp8PairReader, 16>(
          qkv_out, input, codes, group_scales, static_cast<int>(n), fused,
          stream);
      return;
    }
    torch::Tensor packed_input;
    auto* packed_ptr =
        vllm::sm70::k16_packed_input(input, packed_input, stream);
    auto kernel =
        m > 32
            ? (m == 40
                   ? fp8_qpn8_m32_twophase_sm70_kernel<16, true, false, true,
                                                       true, false, 5>
                   : fp8_qpn8_m32_twophase_sm70_kernel<16, true, false, false,
                                                       true, false, 5>)
            : (m == 32 ? fp8_qpn8_m32_twophase_sm70_kernel<16, true, false,
                                                           true, true>
                       : fp8_qpn8_m32_twophase_sm70_kernel<16, true, false,
                                                           false, true>);
    const int ba_tiles = ((m + 7) / 8) * ((ba_n + 31) / 32);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<static_cast<int>(n / 32 + ba_tiles), 256, 0, stream>>>(
        codes.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>()),
        packed_ptr, reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
        nullptr, static_cast<int>(n), static_cast<int>(k), static_cast<int>(m),
        fused);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  fp8_qpn8_dispatch_sm70_out(qkvz_staging, dense_weight_ptr, input, codes,
                             group_scales, 16, 2, false, false);
  at::mm_out(ba_staging, input, ba_weight.t());
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  constexpr int threads = 256;
  const int64_t elements = m * (n + ba_n);
  const int blocks = static_cast<int>((elements + threads - 1) / threads);
  fp8_qpn8_ba_split_copy_sm70_kernel<<<blocks, threads, 0,
                                       at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(qkvz_staging.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(ba_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(qkv_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(z_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(b_out.data_ptr<at::Half>()),
      reinterpret_cast<half*>(a_out.data_ptr<at::Half>()), static_cast<int>(m),
      static_cast<int>(qkv_n), static_cast<int>(z_n), static_cast<int>(ba_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_dispatch_ba_split_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight) {
  fp8_qpn8_dispatch_ba_split_sm70_impl(
      qkv_out, z_out, b_out, a_out, qkvz_staging, ba_staging, dense_weight_ptr,
      input, codes, group_scales, ba_weight, false);
}

void fp8_qpn8_dispatch_ba_masked_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight) {
  fp8_qpn8_dispatch_ba_split_sm70_impl(
      qkv_out, z_out, b_out, a_out, qkvz_staging, ba_staging, dense_weight_ptr,
      input, codes, group_scales, ba_weight, true);
}

void fp8_qpn8_gated_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes,
                                  torch::Tensor group_scales, int64_t split_k,
                                  int64_t accumulator_chains, bool fast_decoder,
                                  bool prefetch_codes) {
  TORCH_CHECK(out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  group_scales.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_gated_pair_sm70_out: dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must be contiguous");
  TORCH_CHECK(out.dim() == 2 && input.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_gated_pair_sm70_out: expected 2D tensors");
  TORCH_CHECK(out.get_device() == input.get_device() &&
                  out.get_device() == codes.get_device() &&
                  out.get_device() == group_scales.get_device(),
              "fp8_qpn8_gated_pair_sm70_out: tensors must share one device");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t hidden = out.size(1);
  const int64_t n = hidden * 2;
  TORCH_CHECK(m >= 1 && m <= 64 && out.size(0) == m,
              "fp8_qpn8_gated_pair_sm70_out: M must be in [1, 64]");
  const bool channel_scales =
      group_scales.size(0) == 1 && group_scales.size(1) == n;
  const bool block_scales =
      group_scales.size(0) == k / 128 && group_scales.size(1) == n / 32;
  TORCH_CHECK(
      hidden > 0 && hidden % 32 == 0 &&
          (channel_scales ? (k > 0 && k % 16 == 0) : (k > 0 && k % 128 == 0)),
      "fp8_qpn8_gated_pair_sm70_out: channel scales require K%16=0; "
      "block scales require K%128=0");
  TORCH_CHECK(codes.numel() == n * k,
              "fp8_qpn8_gated_pair_sm70_out: packed code size mismatch");
  TORCH_CHECK(channel_scales || block_scales,
              "fp8_qpn8_gated_pair_sm70_out: scale shape mismatch");
  TORCH_CHECK(m <= 8 || channel_scales,
              "fp8_qpn8_gated_pair_sm70_out: M=9..16 requires channel scales");
  TORCH_CHECK(split_k == 4 || split_k == 8 || split_k == 16,
              "fp8_qpn8_gated_pair_sm70_out: split_k must be 4, 8, or 16");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_gated_pair_sm70_out: invalid split_k for K");
  TORCH_CHECK(m <= 8 || split_k <= 8,
              "fp8_qpn8_gated_pair_sm70_out: M=9..16 supports split_k 4 or 8");
  TORCH_CHECK(
      accumulator_chains == 1 || accumulator_chains == 2,
      "fp8_qpn8_gated_pair_sm70_out: accumulator_chains must be 1 or 2");
  TORCH_CHECK(!prefetch_codes || fast_decoder,
              "fp8_qpn8_gated_pair_sm70_out: prefetch requires fast decoder");
  const bool native_m32 =
      m > 16 && channel_scales && k >= 4096 && hidden >= 2048 && split_k == 8 &&
      accumulator_chains == 2 && fast_decoder && !prefetch_codes;
  TORCH_CHECK(m <= 16 || native_m32,
              "fp8_qpn8_gated_pair_sm70_out: M=17..64 requires large "
              "channel-scaled projections, split-8, and two fast chains");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = codes.data_ptr<uint8_t>();
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  // The frozen gate/up route is split-8. Preserve the generic reduction order
  // for split-4/16 rather than instantiating unaccepted M=1 variants.
  if (m > 8 && m <= 16 && channel_scales && k >= 4096 && hidden >= 2048 &&
      split_k == 8 && accumulator_chains == 2 && fast_decoder &&
      !prefetch_codes) {
    vllm::sm70::launch_qpn_pair_m16<Fp8PairReader, 8, true>(
        out, input, codes, group_scales, 1.0f, stream);
    return;
  }

  if (native_m32) {
    if (m > 40) {
      for (int64_t row = 0; row < m; row += 32) {
        const int64_t rows = std::min<int64_t>(32, m - row);
        auto in_chunk = input.narrow(0, row, rows);
        auto out_chunk = out.narrow(0, row, rows);
        torch::Tensor packed_chunk;
        auto* packed_ptr =
            vllm::sm70::k16_packed_input(in_chunk, packed_chunk, stream);
        launch_fp8_qpn8_m32_twophase_sm70<8, true, true>(
            code_ptr, scale_ptr, packed_ptr,
            reinterpret_cast<half*>(out_chunk.data_ptr<at::Half>()),
            static_cast<int>(hidden), static_cast<int>(k),
            static_cast<int>(rows), stream, nullptr);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    torch::Tensor packed_input, twin;
    auto* packed_ptr =
        vllm::sm70::k16_packed_input(input, packed_input, stream);
    half* k16_output = vllm::sm70::k16_twin_for(out, twin);
    // Keep FP8 gate/up's FP32 SiLU and final FP16 rounding. FP4 has its
    // own established intermediate FP16 rounding and does not share this.
    launch_fp8_qpn8_m32_twophase_sm70<8, true, true>(
        code_ptr, scale_ptr, packed_ptr, output_ptr, static_cast<int>(hidden),
        static_cast<int>(k), static_cast<int>(m), stream, k16_output);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (k16_output != nullptr) vllm::sm70::k16_publish(out, twin);
    return;
  }

  if (m == 1 && split_k == 8 && accumulator_chains == 2 && fast_decoder &&
      !prefetch_codes) {
    launch_fp8_qpn8_gated_pair_sm70<8, 2, true, false, true>(
        code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(hidden),
        static_cast<int>(k), 1, channel_scales, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

#define VLLM_LAUNCH_QPN8_GATED_PAIR(SPLIT, NACC, FAST, PREFETCH)              \
  do {                                                                        \
    if (m <= 8) {                                                             \
      launch_fp8_qpn8_gated_pair_sm70<SPLIT, NACC, FAST, PREFETCH, false, 1>( \
          code_ptr, scale_ptr, input_ptr, output_ptr,                         \
          static_cast<int>(hidden), static_cast<int>(k), static_cast<int>(m), \
          channel_scales, stream);                                            \
    } else if constexpr (SPLIT <= 8) {                                        \
      launch_fp8_qpn8_gated_pair_sm70<SPLIT, NACC, FAST, PREFETCH, false, 2>( \
          code_ptr, scale_ptr, input_ptr, output_ptr,                         \
          static_cast<int>(hidden), static_cast<int>(k), static_cast<int>(m), \
          true, stream);                                                      \
    } else {                                                                  \
      TORCH_CHECK(false, "QPN8 gated M=9..16 does not support split_k ",      \
                  SPLIT);                                                     \
    }                                                                         \
  } while (0)

  if (prefetch_codes) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, true, true);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, true, true);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, true, true);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, true, true);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, true, true);
    } else {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, true, true);
    }
  } else if (fast_decoder) {
    if (split_k == 4 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, true, false);
    } else if (split_k == 4 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, true, false);
    } else if (split_k == 8 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, true, false);
    } else if (split_k == 8 && accumulator_chains == 2) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, true, false);
    } else if (split_k == 16 && accumulator_chains == 1) {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, true, false);
    } else {
      VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, true, false);
    }
  } else if (split_k == 4 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(4, 1, false, false);
  } else if (split_k == 4 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(4, 2, false, false);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(8, 1, false, false);
  } else if (split_k == 8 && accumulator_chains == 2) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(8, 2, false, false);
  } else if (split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN8_GATED_PAIR(16, 1, false, false);
  } else {
    VLLM_LAUNCH_QPN8_GATED_PAIR(16, 2, false, false);
  }
#undef VLLM_LAUNCH_QPN8_GATED_PAIR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_qpn8_block_native_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor group_scales, int64_t split_k,
                                    int64_t k_unroll, bool packed_input,
                                    bool gated);

void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu) {
  // Keep the M decision inside the opaque operator. AOTInductor compiles one
  // dynamic M=1..8192 range for this model, so a Python shape branch traced at
  // M=1/2 would otherwise be incorrectly reused by large-M prefill.
  if (input.size(0) <= 8) {
    if (gated_silu) {
      fp8_qpn8_gated_pair_sm70_out(out, input, codes, group_scales, split_k,
                                   accumulator_chains, true, prefetch_codes);
    } else {
      fp8_qpn8_gemm_sm70_out(out, input, codes, group_scales, split_k,
                             accumulator_chains, true, prefetch_codes);
    }
    return;
  }

  // DFlash2 verifies eight speculative tokens per request, so B2 reaches
  // M=16. The old path reconstructed the complete channel-FP8 weight before
  // every GEMM. Enable the measured two-row-tile and two-phase kernels for
  // compatible projection geometry, independent of checkpoint identity.
  using vllm::sm70::PolicyField;
  const bool qpn8_m16_enabled =
      vllm::sm70::policy_exact_one(PolicyField::fp8_qpn8_m16, true, true);
  const bool qpn8_m32_chunked_enabled = vllm::sm70::policy_exact_one(
      PolicyField::fp8_qpn8_m32_chunked, true, true);
  const bool qpn8_m32_native_enabled = vllm::sm70::policy_exact_one(
      PolicyField::fp8_qpn8_m32_native, true, true);
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t packed_n = codes.size(1);
  const bool channel_scales = group_scales.dim() == 2 &&
                              group_scales.size(0) == 1 &&
                              group_scales.size(1) == packed_n;
  const bool row_group_int8 =
      !gated_silu && group_scales.dim() == 2 && k >= 256 && k % 128 == 0 &&
      group_scales.size(0) == k / 128 && group_scales.size(1) == packed_n;
  const bool aligned_shape =
      k > 0 && split_k > 0 && k % (16 * split_k) == 0 && packed_n > 0;
  const bool dense_shape = !gated_silu && aligned_shape && packed_n % 32 == 0;
  const bool gated_shape = gated_silu && aligned_shape && packed_n % 64 == 0;
  const bool native_gated_m32 =
      gated_shape && split_k == 8 && k >= 4096 && packed_n >= 4096;
  const bool native_m32 =
      qpn8_m32_native_enabled && m > 16 && m <= 64 && !prefetch_codes &&
      ((row_group_int8 && dense_shape && split_k <= 16) ||
       (((dense_shape && (split_k == 8 || split_k == 12 || split_k == 16)) ||
         native_gated_m32) &&
        accumulator_chains == 2));
  const bool admitted_m = (qpn8_m16_enabled && m <= 16) ||
                          (qpn8_m32_chunked_enabled && m <= 32) || native_m32;
  if (admitted_m && (channel_scales || row_group_int8) &&
      split_k <= (gated_silu ? 8 : 16) && (dense_shape || gated_shape)) {
    if (native_m32) {
      static std::once_flag qpn8_m32_native_log_once;
      std::call_once(qpn8_m32_native_log_once, []() {
        std::fprintf(stderr,
                     "INFO SM70 channel-FP8 QPN8 native M=17..40 "
                     "two-phase dense/gated candidate enabled.\n");
      });
      if (gated_shape) {
        fp8_qpn8_gated_pair_sm70_out(out, input, codes, group_scales, split_k,
                                     accumulator_chains, true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out, input, codes, group_scales, split_k,
                               accumulator_chains, true, prefetch_codes);
      }
      return;
    }
    static std::once_flag qpn8_m16_log_once;
    std::call_once(qpn8_m16_log_once, []() {
      std::fprintf(stderr,
                   "INFO SM70 channel-FP8 QPN8 M=9..32 batch-invariant "
                   "two-row-tile/chunked candidate enabled.\n");
    });
    // M32 reuses the accepted M16 body in contiguous row chunks. Each chunk
    // still reads the packed weight directly, avoiding the old full matrix
    // reconstruction while preserving the same reduction order.
    for (int64_t row = 0; row < m; row += 16) {
      const int64_t rows = std::min<int64_t>(16, m - row);
      auto input_chunk = input.narrow(0, row, rows);
      auto out_chunk = out.narrow(0, row, rows);
      if (gated_shape) {
        fp8_qpn8_gated_pair_sm70_out(out_chunk, input_chunk, codes,
                                     group_scales, split_k, accumulator_chains,
                                     true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out_chunk, input_chunk, codes, group_scales,
                               split_k, accumulator_chains, true,
                               prefetch_codes);
      }
    }
    return;
  }
  // Reuse the family M32 chunk policy, bound at engine initialization. Block
  // scales require an explicit opt-in; unset retains their qualified prefill
  // fallback. Each row keeps the existing M<=8 reduction order. Only admit
  // configurations the small-row kernel actually implements.
  const bool block_scales =
      group_scales.dim() == 2 && !channel_scales && k > 0 && k % 128 == 0 &&
      packed_n > 0 && packed_n % (gated_silu ? 256 : 128) == 0 &&
      group_scales.size(0) == k / 128 && group_scales.size(1) == packed_n / 32;
  const bool native_block_split =
      gated_silu ? split_k == 8 : (split_k == 12 || split_k == 16);
  if (m > 8 && m <= 64 && block_scales && aligned_shape && native_block_split &&
      accumulator_chains == 2 && !prefetch_codes && input.is_cuda() &&
      input.scalar_type() == torch::kFloat16 && input.is_contiguous() &&
      codes.is_contiguous() && group_scales.is_contiguous() &&
      qpn8_m32_native_enabled) {
    // Share the activation packing used by channel-FP8 M32. For M=9..40 run
    // natively in a single pass; for M=41..64 run in 32-row native chunks so
    // block-FP8 never falls back to full FP16 weight reconstruction + cuBLAS.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (m <= 40) {
      torch::Tensor packed_holder;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_holder, stream);
      auto packed_input =
          torch::from_blob(packed_ptr, {k / 16, m, 16}, input.options());
      fp8_qpn8_block_native_sm70_out(out, packed_input, codes, group_scales,
                                     split_k, 1, true, gated_silu);
    } else {
      for (int64_t row = 0; row < m; row += 32) {
        const int64_t rows = std::min<int64_t>(32, m - row);
        auto in_chunk = input.narrow(0, row, rows);
        auto out_chunk = out.narrow(0, row, rows);
        torch::Tensor packed_holder;
        auto* packed_ptr =
            vllm::sm70::k16_packed_input(in_chunk, packed_holder, stream);
        auto packed_input =
            torch::from_blob(packed_ptr, {k / 16, rows, 16}, input.options());
        fp8_qpn8_block_native_sm70_out(out_chunk, packed_input, codes,
                                       group_scales, split_k, 1, true,
                                       gated_silu);
      }
    }
    return;
  }
  const bool small_split =
      gated_silu ? (split_k == 4 || split_k == 8 || split_k == 16)
                 : (split_k == 4 || split_k == 8 || split_k == 12 ||
                    split_k == 16 || split_k == 32);
  const bool small_chains = accumulator_chains == 1 || accumulator_chains == 2;
  const bool exact_split =
      split_k != 12 || (accumulator_chains == 2 && !prefetch_codes);
  if (m > 8 && m <= 32 && block_scales && aligned_shape && small_split &&
      small_chains && exact_split && qpn8_m32_chunked_enabled) {
    static std::once_flag block_chunked_log_once;
    std::call_once(block_chunked_log_once, []() {
      std::fprintf(stderr,
                   "INFO SM70 block-FP8 QPN8 M=9..32 chunked decode route "
                   "engaged by fp8_qpn8_m32_chunked=1.\n");
    });
    for (int64_t row = 0; row < m; row += 8) {
      const int64_t rows = std::min<int64_t>(8, m - row);
      auto input_chunk = input.narrow(0, row, rows);
      auto out_chunk = out.narrow(0, row, rows);
      if (gated_silu) {
        fp8_qpn8_gated_pair_sm70_out(out_chunk, input_chunk, codes,
                                     group_scales, split_k, accumulator_chains,
                                     true, prefetch_codes);
      } else {
        fp8_qpn8_gemm_sm70_out(out_chunk, input_chunk, codes, group_scales,
                               split_k, accumulator_chains, true,
                               prefetch_codes);
      }
    }
    return;
  }
  fp8_qpn8_prefill_sm70_out(out, dense_weight_ptr, input, codes, group_scales,
                            gated_silu);
}

void fp8_qpn8_hc_dispatch_sm70_out(
    torch::Tensor block_out, torch::Tensor injection_out,
    torch::Tensor down_staging, torch::Tensor lora_staging,
    torch::Tensor gate_staging, torch::Tensor partials,
    int64_t dense_weight_ptr, torch::Tensor xn, torch::Tensor down_codes,
    torch::Tensor down_scales, torch::Tensor up_codes,
    torch::Tensor up_scales) {
  constexpr int64_t kHC = 4;
  constexpr int64_t kHidden = 2560;
  constexpr int64_t kHyperHidden = kHC * kHidden;
  constexpr int64_t kLora = 320;
  constexpr int64_t kDownComputeN = 352;
  constexpr int64_t kDownSplit = 32;
  const int64_t m = xn.size(0);
  const int64_t kDownN = down_codes.size(1);
  TORCH_CHECK(m >= 1 && xn.dim() == 2 && xn.size(1) == kHyperHidden,
              "fp8_qpn8_hc_dispatch_sm70_out: expected xn [M, 10240]");
  TORCH_CHECK(block_out.dim() == 2 && block_out.size(0) == m &&
                  block_out.size(1) == kHidden && injection_out.dim() == 2 &&
                  injection_out.size(0) == m && injection_out.size(1) == kHC &&
                  down_staging.dim() == 2 && down_staging.size(0) == m &&
                  down_staging.size(1) == kDownN && lora_staging.dim() == 2 &&
                  lora_staging.size(0) == m && lora_staging.size(1) == kLora &&
                  gate_staging.dim() == 2 && gate_staging.size(0) == m &&
                  gate_staging.size(1) == kHyperHidden,
              "fp8_qpn8_hc_dispatch_sm70_out: staging shape mismatch");
  TORCH_CHECK(down_codes.numel() == kHyperHidden * kDownN &&
                  down_scales.numel() == kDownN &&
                  up_codes.numel() == kLora * kHyperHidden &&
                  up_scales.numel() == kHyperHidden &&
                  partials.scalar_type() == torch::kFloat32 &&
                  kDownN >= kDownComputeN && kDownN % 32 == 0 &&
                  partials.numel() >= kDownSplit * kDownComputeN,
              "fp8_qpn8_hc_dispatch_sm70_out: weight/workspace mismatch");
  TORCH_CHECK(block_out.scalar_type() == torch::kFloat16 &&
                  injection_out.scalar_type() == torch::kFloat16 &&
                  down_staging.scalar_type() == torch::kFloat16 &&
                  lora_staging.scalar_type() == torch::kFloat16 &&
                  gate_staging.scalar_type() == torch::kFloat16 &&
                  xn.scalar_type() == torch::kFloat16,
              "fp8_qpn8_hc_dispatch_sm70_out: activation dtype mismatch");

  if (m == 1) {
    fp8_qpn8_hc_down_silu_sm70_out(lora_staging, injection_out, xn, down_codes,
                                   down_scales, partials);
    fp8_qpn8_hc_up_gate_mix_sm70_out(block_out, lora_staging, xn, up_codes,
                                     up_scales);
    return;
  }

  fp8_qpn8_dispatch_sm70_out(down_staging, dense_weight_ptr, xn, down_codes,
                             down_scales, 32, 1, false, false);
  constexpr int kThreads = 256;
  const int down_elements = static_cast<int>(m * (kLora + kHC));
  fp8_qpn8_hc_down_transform_sm70_kernel<<<
      (down_elements + kThreads - 1) / kThreads, kThreads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(down_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(lora_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(injection_out.data_ptr<at::Half>()),
      static_cast<int>(m), static_cast<int>(kDownN));
  fp8_qpn8_dispatch_sm70_out(gate_staging, dense_weight_ptr, lora_staging,
                             up_codes, up_scales, 4, 2, false, false);
  const int block_elements = static_cast<int>(m * kHidden);
  fp8_qpn8_hc_gate_mix_sm70_kernel<<<(block_elements + kThreads - 1) / kThreads,
                                     kThreads, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate_staging.data_ptr<at::Half>()),
      reinterpret_cast<half*>(block_out.data_ptr<at::Half>()),
      static_cast<int>(m));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// D2 (SP-43): native block-scale [K/128, N_total/32] consumption for M=9..32
// on the M32-class two-phase kernel. M=17..32 dispatches RowTiles=4, M=9..16
// RowTiles=2; anything else is rejected. The caller supplies QPN8-packed codes
// and block scales (as produced by fp8_qpn8_prepare_sm70) and either a
// scattered [M, K] or pre-packed [K/16, M, 16] fp16 activation.
void fp8_qpn8_block_native_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor group_scales, int64_t split_k,
                                    int64_t k_unroll, bool packed_input,
                                    bool gated) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "fp8_qpn8_block_native_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "fp8_qpn8_block_native_sm70_out: input and output must be "
              "float16");
  TORCH_CHECK(codes.scalar_type() == torch::kUInt8,
              "fp8_qpn8_block_native_sm70_out: codes must be uint8");
  TORCH_CHECK(group_scales.scalar_type() == torch::kFloat16,
              "fp8_qpn8_block_native_sm70_out: group scales must be float16");
  TORCH_CHECK(out.dim() == 2 && group_scales.dim() == 2,
              "fp8_qpn8_block_native_sm70_out: expected 2D out/scales");
  TORCH_CHECK(input.dim() == (packed_input ? 3 : 2),
              "fp8_qpn8_block_native_sm70_out: input must be [M, K] or packed "
              "[K/16, M, 16]");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "fp8_qpn8_block_native_sm70_out: tensors must be contiguous");
  TORCH_CHECK(input.get_device() == out.get_device() &&
                  input.get_device() == codes.get_device() &&
                  input.get_device() == group_scales.get_device(),
              "fp8_qpn8_block_native_sm70_out: tensors must share one device");

  const int64_t m = packed_input ? input.size(1) : input.size(0);
  const int64_t k =
      packed_input ? input.size(0) * input.size(2) : input.size(1);
  const int64_t n = out.size(1);
  const int64_t n_total = gated ? 2 * n : n;
  TORCH_CHECK(m >= 9 && m <= 40,
              "fp8_qpn8_block_native_sm70_out: M must be in [9, 40], got ", m);
  TORCH_CHECK(out.size(0) == m,
              "fp8_qpn8_block_native_sm70_out: output M mismatch");
  TORCH_CHECK(n > 0 && n % 32 == 0,
              "fp8_qpn8_block_native_sm70_out: N must be a positive multiple "
              "of 32");
  TORCH_CHECK(k > 0 && k % 128 == 0,
              "fp8_qpn8_block_native_sm70_out: K must be a positive multiple "
              "of 128");
  TORCH_CHECK(
      !packed_input || (input.size(0) == k / 16 && input.size(2) == 16),
      "fp8_qpn8_block_native_sm70_out: packed input must be [K/16, M, 16]");
  TORCH_CHECK(
      group_scales.size(0) == k / 128 && group_scales.size(1) == n_total / 32,
      "fp8_qpn8_block_native_sm70_out: expected block scales "
      "[K/128, N_total/32]");
  TORCH_CHECK(codes.numel() == n_total * k,
              "fp8_qpn8_block_native_sm70_out: code size mismatch");
  TORCH_CHECK(split_k == 8 || split_k == 12 || split_k == 16,
              "fp8_qpn8_block_native_sm70_out: split_k must be 8, 12, or 16");
  TORCH_CHECK((k / 16) % split_k == 0,
              "fp8_qpn8_block_native_sm70_out: invalid split_k for K");
  TORCH_CHECK(k_unroll == 0 || k_unroll == 1 || k_unroll == 2 || k_unroll == 4,
              "fp8_qpn8_block_native_sm70_out: k_unroll must be 0 (auto), 1, "
              "2, or 4");
  const bool auto_pack =
      !packed_input &&
      (gated || (k_unroll == 0 && (split_k == 12 || split_k == 16)));
  const bool effective_packed = packed_input || auto_pack;
  const int unroll =
      k_unroll == 0 ? (effective_packed ? 1 : 4) : static_cast<int>(k_unroll);
  TORCH_CHECK(effective_packed || unroll != 1,
              "fp8_qpn8_block_native_sm70_out: k_unroll 1 requires packed "
              "input");
  TORCH_CHECK(!gated || split_k == 8,
              "fp8_qpn8_block_native_sm70_out: gated route is split-8");
  TORCH_CHECK(!gated || unroll == 1,
              "fp8_qpn8_block_native_sm70_out: gated route uses the packed "
              "unroll-1 variant");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = codes.data_ptr<uint8_t>();
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  torch::Tensor packed_holder, twin;
  const half* input_ptr =
      auto_pack ? vllm::sm70::k16_packed_input(input, packed_holder, stream)
                : reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  half* k16_output = gated ? vllm::sm70::k16_twin_for(out, twin) : nullptr;

  TORCH_CHECK(!effective_packed || unroll == 1,
              "fp8_qpn8_block_native_sm70_out: packed route uses unroll 1");
  const int row_tiles = m > 16 ? 4 : 2;
#define VLLM_QPN8_BLOCK_NATIVE_CALL(SPLIT, UROLL, RT, PK, GT)          \
  launch_fp8_qpn8_m32_twophase_sm70<SPLIT, PK, GT, true, RT, UROLL>(   \
      code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
      static_cast<int>(k), static_cast<int>(m), stream, k16_output)

  if (gated) {
    // Frozen GDN gate/up route: split-8, packed, two projections per block.
    if (row_tiles == 4) {
      VLLM_QPN8_BLOCK_NATIVE_CALL(8, 1, 4, true, true);
    } else {
      VLLM_QPN8_BLOCK_NATIVE_CALL(8, 1, 2, true, true);
    }
  } else if (effective_packed) {
    TORCH_CHECK(split_k != 8,
                "fp8_qpn8_block_native_sm70_out: non-gated packed route "
                "supports split_k 12 or 16");
    if (row_tiles == 4) {
      if (split_k == 12) {
        VLLM_QPN8_BLOCK_NATIVE_CALL(12, 1, 4, true, false);
      } else {
        VLLM_QPN8_BLOCK_NATIVE_CALL(16, 1, 4, true, false);
      }
    } else {
      if (split_k == 12) {
        VLLM_QPN8_BLOCK_NATIVE_CALL(12, 1, 2, true, false);
      } else {
        VLLM_QPN8_BLOCK_NATIVE_CALL(16, 1, 2, true, false);
      }
    }
  } else {
    TORCH_CHECK(split_k == 12 || split_k == 16,
                "fp8_qpn8_block_native_sm70_out: non-gated scattered route "
                "supports split_k 12 or 16");
    if (row_tiles == 4) {
      if (unroll == 2) {
        if (split_k == 12) {
          VLLM_QPN8_BLOCK_NATIVE_CALL(12, 2, 4, false, false);
        } else {
          VLLM_QPN8_BLOCK_NATIVE_CALL(16, 2, 4, false, false);
        }
      } else {
        if (split_k == 12) {
          VLLM_QPN8_BLOCK_NATIVE_CALL(12, 4, 4, false, false);
        } else {
          VLLM_QPN8_BLOCK_NATIVE_CALL(16, 4, 4, false, false);
        }
      }
    } else {
      if (unroll == 2) {
        if (split_k == 12) {
          VLLM_QPN8_BLOCK_NATIVE_CALL(12, 2, 2, false, false);
        } else {
          VLLM_QPN8_BLOCK_NATIVE_CALL(16, 2, 2, false, false);
        }
      } else {
        if (split_k == 12) {
          VLLM_QPN8_BLOCK_NATIVE_CALL(12, 4, 2, false, false);
        } else {
          VLLM_QPN8_BLOCK_NATIVE_CALL(16, 4, 2, false, false);
        }
      }
    }
  }
#undef VLLM_QPN8_BLOCK_NATIVE_CALL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (k16_output != nullptr) vllm::sm70::k16_publish(out, twin);
}

std::vector<torch::Tensor> int4_qpn4_prepare_sm70(torch::Tensor qweight,
                                                  torch::Tensor scales) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(),
              "int4_qpn4_prepare_sm70: tensors must be CUDA tensors");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt8,
              "int4_qpn4_prepare_sm70: qweight must be int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
              "int4_qpn4_prepare_sm70: scales must be float32");
  TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2,
              "int4_qpn4_prepare_sm70: expected 2D qweight and scales");
  TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(),
              "int4_qpn4_prepare_sm70: tensors must be contiguous");
  TORCH_CHECK(qweight.get_device() == scales.get_device(),
              "int4_qpn4_prepare_sm70: tensors must share one device");

  const int64_t n = qweight.size(0);
  const int64_t k = qweight.size(1);
  TORCH_CHECK(n > 0 && n % 32 == 0,
              "int4_qpn4_prepare_sm70: N must be a positive multiple of 32");
  TORCH_CHECK(k > 0 && k % 64 == 0,
              "int4_qpn4_prepare_sm70: K must be a positive multiple of 64");
  const int64_t k_blocks = k / 64;
  TORCH_CHECK(scales.size(0) == n && scales.size(1) == k_blocks,
              "int4_qpn4_prepare_sm70: expected scales [N, K/64]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qweight));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto codes = torch::empty({k / 2, n}, qweight.options().dtype(torch::kUInt8));
  auto group_scales =
      torch::empty({k_blocks, n}, qweight.options().dtype(torch::kFloat16));

  const size_t total_u4 = (static_cast<size_t>(n) * k) >> 5;
  const int code_blocks = static_cast<int>(
      (total_u4 + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  int4_qpn4_prepack_sm70_kernel<<<code_blocks, kQpn8PrepareThreads, 0,
                                  stream>>>(
      reinterpret_cast<uint4*>(codes.data_ptr<uint8_t>()),
      qweight.data_ptr<int8_t>(), static_cast<int>(n), static_cast<int>(k));

  const size_t scale_numel = static_cast<size_t>(k_blocks) * n;
  const int scale_blocks = static_cast<int>(
      (scale_numel + kQpn8PrepareThreads - 1) / kQpn8PrepareThreads);
  int4_qpn4_scale_k64_sm70_kernel<<<scale_blocks, kQpn8PrepareThreads, 0,
                                    stream>>>(
      reinterpret_cast<half*>(group_scales.data_ptr<at::Half>()),
      scales.data_ptr<float>(), static_cast<int>(n),
      static_cast<int>(k_blocks));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {codes, group_scales};
}

void int4_qpn4_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                             torch::Tensor codes, torch::Tensor group_scales,
                             int64_t split_k) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && codes.is_cuda() &&
                  group_scales.is_cuda(),
              "int4_qpn4_gemm_sm70_out: tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "int4_qpn4_gemm_sm70_out: input and output must be float16");
  TORCH_CHECK(codes.scalar_type() == torch::kUInt8 &&
                  group_scales.scalar_type() == torch::kFloat16,
              "int4_qpn4_gemm_sm70_out: expected uint8 codes and fp16 scales");
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && group_scales.dim() == 2,
              "int4_qpn4_gemm_sm70_out: expected 2D tensors");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous() &&
                  codes.is_contiguous() && group_scales.is_contiguous(),
              "int4_qpn4_gemm_sm70_out: tensors must be contiguous");

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 16 && out.size(0) == m,
              "int4_qpn4_gemm_sm70_out: M must be in [1, 16]");
  TORCH_CHECK(n > 0 && n % 32 == 0 && k > 0 && k % 64 == 0,
              "int4_qpn4_gemm_sm70_out: invalid N or K alignment");
  TORCH_CHECK(codes.numel() == (n * k) / 2 && group_scales.size(0) == k / 64 &&
                  group_scales.size(1) == n,
              "int4_qpn4_gemm_sm70_out: codes or scales shape mismatch");
  TORCH_CHECK(split_k == 2 || split_k == 4 || split_k == 8 || split_k == 16,
              "int4_qpn4_gemm_sm70_out: split_k must be 2, 4, 8, or 16");
  TORCH_CHECK((k / 64) % split_k == 0,
              "int4_qpn4_gemm_sm70_out: K/64 must be divisible by split_k");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr =
      reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>());
  const auto* scale_ptr =
      reinterpret_cast<const half*>(group_scales.data_ptr<at::Half>());
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int grid = static_cast<int>(n / 32);

#define VLLM_INT4_QPN4_LAUNCH(SK, RT)                                  \
  int4_qpn4_gemm_sm70_kernel<SK, RT><<<grid, (SK) * 32, 0, stream>>>(  \
      code_ptr, scale_ptr, input_ptr, output_ptr, static_cast<int>(n), \
      static_cast<int>(k), static_cast<int>(m))

  if (m <= 8) {
    if (split_k == 2) {
      VLLM_INT4_QPN4_LAUNCH(2, 1);
    } else if (split_k == 4) {
      VLLM_INT4_QPN4_LAUNCH(4, 1);
    } else if (split_k == 8) {
      VLLM_INT4_QPN4_LAUNCH(8, 1);
    } else {
      VLLM_INT4_QPN4_LAUNCH(16, 1);
    }
  } else {
    if (split_k == 2) {
      VLLM_INT4_QPN4_LAUNCH(2, 2);
    } else if (split_k == 4) {
      VLLM_INT4_QPN4_LAUNCH(4, 2);
    } else if (split_k == 8) {
      VLLM_INT4_QPN4_LAUNCH(8, 2);
    } else {
      VLLM_INT4_QPN4_LAUNCH(16, 2);
    }
  }
#undef VLLM_INT4_QPN4_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef VLLM_QPN8_STANDALONE
  // Lets the exact same source file be compiled as an operator-race harness
  // before paying for a complete vLLM rebuild. Production builds register the
  // operator centrally in torch_bindings.cpp and do not define this macro.
  #ifdef VLLM_QPN8_STANDALONE_QWEN38_NAMESPACE
TORCH_LIBRARY_FRAGMENT(_C_qwen38, ops) {
  #else
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  #endif
  ops.def("fp8_qpn8_prepare_sm70(Tensor qweight, Tensor scales) -> Tensor[]");
  ops.impl("fp8_qpn8_prepare_sm70", torch::kCUDA, &fp8_qpn8_prepare_sm70);
  ops.def(
      "fp8_qpn8_dequantize_sm70_out(Tensor(a!) out, Tensor codes, "
      "Tensor group_scales) -> ()");
  ops.impl("fp8_qpn8_dequantize_sm70_out", torch::kCUDA,
           &fp8_qpn8_dequantize_sm70_out);
  ops.def(
      "fp8_qpn8_prefill_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, bool gated_silu) -> "
      "()");
  ops.impl("fp8_qpn8_prefill_sm70_out", torch::kCUDA,
           &fp8_qpn8_prefill_sm70_out);
  ops.def(
      "fp8_qpn8_dispatch_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool prefetch_codes, bool gated_silu) -> ()");
  ops.impl("fp8_qpn8_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_sm70_out);

  ops.def(
      "fp8_qpn8_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor group_scales, int split_k, int accumulator_chains, "
      "bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gemm_sm70_out", torch::kCUDA, &fp8_qpn8_gemm_sm70_out);
  ops.def(
      "fp8_qpn8_gemm_ba_split_sm70_out(Tensor(a!) qkv_out, Tensor(b!) "
      "z_out, Tensor(c!) b_out, Tensor(d!) a_out, Tensor input, Tensor codes, "
      "Tensor group_scales, Tensor ba_weight) -> ()");
  ops.impl("fp8_qpn8_gemm_ba_split_sm70_out", torch::kCUDA,
           &fp8_qpn8_gemm_ba_split_sm70_out);
  ops.def("fp8_qpn8_ba_split_geometry_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def(
      "fp8_qpn8_dispatch_ba_split_sm70_out(Tensor(a!) qkv_out, Tensor(b!) "
      "z_out, Tensor(c!) b_out, Tensor(d!) a_out, Tensor(e!) qkvz_staging, "
      "Tensor(f!) ba_staging, int dense_weight_ptr, Tensor input, Tensor "
      "codes, Tensor group_scales, Tensor ba_weight) -> ()");
  ops.impl("fp8_qpn8_dispatch_ba_split_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_ba_split_sm70_out);
  ops.def(
      "fp8_qpn8_dispatch_ba_masked_sm70_out(Tensor(a!) qkv_out, Tensor(b!) "
      "z_out, Tensor(c!) b_out, Tensor(d!) a_out, Tensor(e!) qkvz_staging, "
      "Tensor(f!) ba_staging, int dense_weight_ptr, Tensor input, Tensor "
      "codes, Tensor group_scales, Tensor ba_weight) -> ()");
  ops.impl("fp8_qpn8_dispatch_ba_masked_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_ba_masked_sm70_out);
  ops.def(
      "fp8_qpn8_gated_pair_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gated_pair_sm70_out", torch::kCUDA,
           &fp8_qpn8_gated_pair_sm70_out);
  ops.def(
      "fp8_qpn8_split_cta_m1_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor channel_scales, Tensor partials, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("fp8_qpn8_split_cta_m1_sm70_out", torch::kCUDA,
           &fp8_qpn8_split_cta_m1_sm70_out);
  ops.def(
      "fp8_qpn8_hc_down_silu_sm70_out(Tensor(a!) lora, Tensor(b!) "
      "injection, Tensor input, Tensor codes, Tensor channel_scales, "
      "Tensor partials) -> ()");
  ops.impl("fp8_qpn8_hc_down_silu_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_down_silu_sm70_out);
  ops.def(
      "fp8_qpn8_hc_up_gate_mix_sm70_out(Tensor(a!) out, Tensor lora, "
      "Tensor xn, Tensor codes, Tensor channel_scales) -> ()");
  ops.impl("fp8_qpn8_hc_up_gate_mix_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_up_gate_mix_sm70_out);
  ops.def(
      "fp8_qpn8_hc_dispatch_sm70_out(Tensor(a!) block_out, Tensor(b!) "
      "injection_out, Tensor(c!) down_staging, Tensor(d!) lora_staging, "
      "Tensor(e!) gate_staging, Tensor(f!) partials, int dense_weight_ptr, "
      "Tensor xn, Tensor down_codes, Tensor down_scales, Tensor up_codes, "
      "Tensor up_scales) -> ()");
  ops.impl("fp8_qpn8_hc_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_dispatch_sm70_out);
  ops.def(
      "fp8_qpn8_block_native_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, int k_unroll, "
      "bool packed_input, bool gated) -> ()");
  ops.impl("fp8_qpn8_block_native_sm70_out", torch::kCUDA,
           &fp8_qpn8_block_native_sm70_out);
  ops.def("int4_qpn4_prepare_sm70(Tensor qweight, Tensor scales) -> Tensor[]");
  ops.impl("int4_qpn4_prepare_sm70", torch::kCUDA, &int4_qpn4_prepare_sm70);
  ops.def(
      "int4_qpn4_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor group_scales, int split_k) -> ()");
  ops.impl("int4_qpn4_gemm_sm70_out", torch::kCUDA, &int4_qpn4_gemm_sm70_out);
}
#endif
