// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Checkpoint-FP16 Qwen3.8 TP4 GDN/QSA/MoE batch projections for SM70.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/mm.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include "sm70_router.cuh"

namespace {
#define GDN_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// 66 2-warp CTAs (132 warps) fit in a single wave on 80 V100 SMs with zero
// shared memory: global warps 0..127 compute the 128 N32 QKVZ tiles while
// warps 128..130 compute the three N8 b/a tiles using four K640 quad-splits
// and an ordered left-to-right warp-shuffle reduction.
template <bool Packed, int Groups, int K = 2560, int QKVZ_TILES = 128,
          int QKV_N = 2560, int Z_N = 1536, int BA_TILES = 3, int B_N = 12>
__global__ __launch_bounds__(64, 8) void gdn_input_batch_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kQuadGroups = kGroups / 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * 2 + warp;
  if (global_warp >= QKVZ_TILES + BA_TILES) return;
  const int row_offset = blockIdx.y * 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  float acc[Groups][8] = {};

  if (global_warp < QKVZ_TILES) {
    const int tile = global_warp;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
#pragma unroll 16
    for (int g = 0; g < kGroups; ++g) {
      uint4 lo, hi;
      if constexpr (Packed) {
        lo = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
        hi =
            __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
      } else {
        lo = __ldcs(reinterpret_cast<const uint4*>(w + col * K + g * 16));
        hi = __ldcs(reinterpret_cast<const uint4*>(w + col * K + g * 16 + 8));
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr =
            row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < m) {
          const int outcol = tile * 32 + cc;
          const half value = __float2half_rn(acc[p][i]);
          if (outcol < QKV_N)
            qkv[static_cast<size_t>(rr) * QKV_N + outcol] = value;
          else
            z[static_cast<size_t>(rr) * Z_N + outcol - QKV_N] = value;
        }
      }
    }
  } else {
    const int ba_tile = global_warp - QKVZ_TILES;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 8
    for (int g = split * kQuadGroups; g < (split + 1) * kQuadGroups; ++g) {
      uint4 lo, hi;
      if constexpr (Packed) {
        lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
        hi = *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
      } else {
        lo = *reinterpret_cast<const uint4*>(bw + col * K + g * 16);
        hi = *reinterpret_cast<const uint4*>(bw + col * K + g * 16 + 8);
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr =
            row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = ba_tile * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (split == 0 && rr < m) {
          if (cc < B_N)
            b_out[rr * B_N + cc] = __float2half_rn(value);
          else
            a_out[rr * B_N + cc - B_N] = __float2half_rn(value);
        }
      }
    }
  }
}

// Fused QSA qkv_proj + index_qk_proj in one launch on 80 V100 SMs.
template <bool Packed, int Groups, int K = 2560, int QKV_TILES = 112,
          int IDX_TILES = 20>
__global__ __launch_bounds__(64, 8) void qsa_input_batch_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kQkvOut = QKV_TILES * 32;
  constexpr int kIdxOut = IDX_TILES * 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * 2 + warp;
  if (global_warp >= QKV_TILES + IDX_TILES) return;
  const bool is_idx = global_warp >= QKV_TILES;
  const int tile = is_idx ? (global_warp - QKV_TILES) : global_warp;
  const int row_offset = blockIdx.y * 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * K * 32;
  float acc[Groups][8] = {};

#pragma unroll 16
  for (int g = 0; g < kGroups; ++g) {
    uint4 lo, hi;
    if constexpr (Packed) {
      lo = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
      hi = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
    } else {
      lo = __ldcs(reinterpret_cast<const uint4*>(w + col * K + g * 16));
      hi = __ldcs(reinterpret_cast<const uint4*>(w + col * K + g * 16 + 8));
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * K + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }

  half* dst = is_idx ? idx_qk : qkv;
  const int out_stride = is_idx ? kIdxOut : kQkvOut;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr =
          row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (rr < m) {
        dst[static_cast<size_t>(rr) * out_stride + tile * 32 + cc] =
            __float2half_rn(acc[p][i]);
      }
    }
  }
}

// Both high-precision small-batch cuBLAS projections use four contiguous
// FP32 K partitions (router: K640, output: K384). Each independent m8n8k4
// quad pair owns one partition, with an ordered warp-shuffle reduction.
template <int K>
__global__ __launch_bounds__(32, 8) void dense_batch_kernel(const half* x,
                                                            const half* weight,
                                                            half* output, int m,
                                                            int n) {
  const int lane = threadIdx.x;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const int col = blockIdx.x * 8 + r;
  const int row = blockIdx.y * 8 + r;
  float acc[8] = {};
#pragma unroll 4
  for (int g = split * (K / 4 / 16); g < (split + 1) * (K / 4 / 16); ++g) {
    const half* w = weight + static_cast<size_t>(col) * K + g * 16;
    const uint4 lo = *reinterpret_cast<const uint4*>(w);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + 8);
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (row < m) {
      const half* input = x + static_cast<size_t>(row) * K + g * 16;
      a = *reinterpret_cast<const uint4*>(input);
      b = *reinterpret_cast<const uint4*>(input + 8);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int base = lane & ~12;
    float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
    for (int s = 1; s < 4; ++s)
      value =
          __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
    if (split == 0 && blockIdx.y * 8 + rr < m) {
      output[(blockIdx.y * 8 + rr) * n + blockIdx.x * 8 + cc] =
          __float2half_rn(value);
    }
  }
}

// Multi-group output projection ([m, K] x [N, K]^T -> [m, N]):
// 4 warps/CTA cover 32 output columns (N/32 CTAs), streaming the weight matrix
// once across all M groups while preserving the exact 4-partition FP32
// reduction.
template <int Groups, int N = 2560, int K = 1536>
__global__ __launch_bounds__(128, 4) void dense_batch_out_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  constexpr int kSplitGroups = K / 4 / 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const int col_tile = blockIdx.x * 4 + warp;
  const int col = col_tile * 8 + r;
  const int row_offset = blockIdx.y * 32;
  float acc[Groups][8] = {};
#pragma unroll 4
  for (int g = split * kSplitGroups; g < (split + 1) * kSplitGroups; ++g) {
    const half* w = weight + static_cast<size_t>(col) * K + g * 16;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w));
    const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * K + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }
  const int base = lane & ~12;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr =
          row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int cc =
          col_tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value = __fadd_rn(value,
                          __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
      }
      if (split == 0 && rr < m) {
        output[static_cast<size_t>(rr) * N + cc] = __float2half_rn(value);
      }
    }
  }
}

// 8-warp K-split batch router for 8-row tiles (blockIdx.y * 8):
// (N/8, ceil(m/8)) CTAs x 8 warps, FP16 weights, FP32 accumulation, 2 KB smem.
template <bool RowMajor, int N = 512, int K = 2560>
__global__ __launch_bounds__(256, 4) void router_split_quad_8w_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  constexpr int kQuadK = K / 4;
  constexpr int kQuadGroups = kQuadK / 16;
  constexpr int kWarpGroups = kQuadGroups / 8;
  __shared__ float smem[8][8][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col_tile = blockIdx.x;
  const int row_base = blockIdx.y * 8;
  const int gm = min(8, m - row_base);
  const int split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  float acc[8] = {};
  const int g_begin = warp * kWarpGroups;
#pragma unroll
  for (int kg = 0; kg < kWarpGroups; ++kg) {
    const int g = g_begin + kg;
    const half* weights;
    if constexpr (RowMajor)
      weights = w + (col_tile * 8 + r) * K + split * kQuadK + g * 16;
    else
      weights = w + (col_tile * kQuadGroups * 64 + g * 64 + split * 8 + r) * 8;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
    const uint4 hi = __ldcs(
        reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
    uint4 a = {}, b = {};
    if (r < gm) {
      const half* input =
          x + static_cast<size_t>(row_base + r) * K + split * kQuadK + g * 16;
      a = __ldg(reinterpret_cast<const uint4*>(input));
      b = __ldg(reinterpret_cast<const uint4*>(input + 8));
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
  const int base = lane & ~12;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
    for (int s = 1; s < 4; ++s)
      value =
          __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
    if (split == 0) smem[warp][rr][cc] = value;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
    if (rr < gm) {
      float sum = smem[0][rr][cc];
#pragma unroll
      for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, smem[k][rr][cc]);
      out[static_cast<size_t>(row_base + rr) * N + col_tile * 8 + cc] =
          __float2half_rn(sum);
    }
  }
}

template <bool RowMajor, int Groups, int N = 512, int K = 2560>
__global__ __launch_bounds__(32, 8) void router_split_quad_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  constexpr int kQuadK = K / 4;
  constexpr int kQuadGroups = kQuadK / 16;
  const int lane = threadIdx.x;
  const int col_tile = blockIdx.x;
  const int row_offset = blockIdx.y * 32;
  const int split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  float acc[Groups][8] = {};
#pragma unroll 8
  for (int g = 0; g < kQuadGroups; ++g) {
    const half* weights;
    if constexpr (RowMajor)
      weights = w + (col_tile * 8 + r) * K + split * kQuadK + g * 16;
    else
      weights = w + (col_tile * kQuadGroups * 64 + g * 64 + split * 8 + r) * 8;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
    const uint4 hi = __ldcs(
        reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = {}, b = {};
      if (row < m) {
        const half* input =
            x + static_cast<size_t>(row) * K + split * kQuadK + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }
  const int base = lane & ~12;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr =
          row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int cc =
          col_tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s)
        value = __fadd_rn(value,
                          __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
      if (split == 0 && rr < m) out[rr * N + cc] = __float2half_rn(value);
    }
  }
}

__device__ __forceinline__ float partial_float(half value) {
  return __half2float(value);
}
__device__ __forceinline__ float partial_float(float value) { return value; }

// Fused shared-expert gate+up + SiLU*mul for M > 8 (8 warps x 4 quad splits).
template <typename Partial, int K = 2560, int HALF_TILES = 5>
__global__ __launch_bounds__(256, 4) void shared_up_fused_silu_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kQuadGroups = kSplitGroups / 4;
  constexpr int kInter = HALF_TILES * 32;
  __shared__ Partial smem_g[8][8][8];
  __shared__ Partial smem_u[8][8][8];
  const int tile = blockIdx.x >> 2;
  const int target_quad = blockIdx.x & 3;
  const int split = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = target_quad * 8 + r;
  const int row_base = blockIdx.y * 8;
  const int row = row_base + r;
  float acc_g[8] = {};
  float acc_u[8] = {};
  const int g_begin = split * kSplitGroups + q_split * kQuadGroups;
#pragma unroll
  for (int kg = 0; kg < kQuadGroups; ++kg) {
    const int g = g_begin + kg;
    const int off_g = (tile * kGroups + g) * 512 + col * 8;
    const int off_u = ((tile + HALF_TILES) * kGroups + g) * 512 + col * 8;
    const uint4 lo_g = __ldcs(reinterpret_cast<const uint4*>(w + off_g));
    const uint4 hi_g = __ldcs(reinterpret_cast<const uint4*>(w + off_g + 256));
    const uint4 lo_u = __ldcs(reinterpret_cast<const uint4*>(w + off_u));
    const uint4 hi_u = __ldcs(reinterpret_cast<const uint4*>(w + off_u + 256));
    uint4 a = {}, b = {};
    if (row < m) {
      a = __ldg(reinterpret_cast<const uint4*>(x + row * K + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x + row * K + g * 16 + 8));
    }
    GDN_MMA(acc_g, a.x, a.y, lo_g.x, lo_g.y);
    GDN_MMA(acc_g, a.z, a.w, lo_g.z, lo_g.w);
    GDN_MMA(acc_g, b.x, b.y, hi_g.x, hi_g.y);
    GDN_MMA(acc_g, b.z, b.w, hi_g.z, hi_g.w);
    GDN_MMA(acc_u, a.x, a.y, lo_u.x, lo_u.y);
    GDN_MMA(acc_u, a.z, a.w, lo_u.z, lo_u.w);
    GDN_MMA(acc_u, b.x, b.y, hi_u.x, hi_u.y);
    GDN_MMA(acc_u, b.z, b.w, hi_u.z, hi_u.w);
  }
  const int base = lane & ~12;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    float vg = __shfl_sync(0xffffffff, acc_g[i], base);
    float vu = __shfl_sync(0xffffffff, acc_u[i], base);
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      vg = __fadd_rn(vg, __shfl_sync(0xffffffff, acc_g[i], base | (s << 2)));
      vu = __fadd_rn(vu, __shfl_sync(0xffffffff, acc_u[i], base | (s << 2)));
    }
    if (q_split == 0) {
      if constexpr (std::is_same_v<Partial, half>) {
        smem_g[split][rr][cc] = __float2half_rn(vg);
        smem_u[split][rr][cc] = __float2half_rn(vu);
      } else {
        smem_g[split][rr][cc] = vg;
        smem_u[split][rr][cc] = vu;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int rr_t = threadIdx.x >> 3, cc_t = threadIdx.x & 7;
    if (row_base + rr_t < m) {
      float gate = partial_float(smem_g[0][rr_t][cc_t]);
      float up = partial_float(smem_u[0][rr_t][cc_t]);
#pragma unroll
      for (int s = 1; s < 8; ++s) {
        gate = __fadd_rn(gate, partial_float(smem_g[s][rr_t][cc_t]));
        up = __fadd_rn(up, partial_float(smem_u[s][rr_t][cc_t]));
      }
      const half gate_h = __float2half_rn(gate);
      const half up_h = __float2half_rn(up);
      const float value = __half2float(gate_h);
      const half activated =
          __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
      out[(row_base + rr_t) * kInter + blockIdx.x * 8 + cc_t] =
          __hmul(activated, up_h);
    }
  }
}

__device__ unsigned g_shared_up_80cta_done[5];
__device__ float g_shared_up_80cta_buf[8 * 8 * 320];

// Coalesced shared_up + fused SiLU*up for M <= 8 ((2*HALF_TILES)*8 CTAs).
template <typename Partial, int K = 2560, int HALF_TILES = 5>
__global__ __launch_bounds__(128, 4) void shared_up_80cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  constexpr int kTotalTiles = HALF_TILES * 2;
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kWarpGroups = kSplitGroups / 4;
  constexpr int kInter = HALF_TILES * 32;
  constexpr int kWide = kTotalTiles * 32;
  __shared__ float smem[4][8][32];
  __shared__ bool is_last;
  const int tile_idx = blockIdx.x % kTotalTiles;
  const int k_split = blockIdx.x / kTotalTiles;  // 0..7
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = quad * 8 + r;
  float acc[8] = {};
  const int g_begin = k_split * kSplitGroups + warp * kWarpGroups;
#pragma unroll
  for (int kg = 0; kg < kWarpGroups; ++kg) {
    const int g = g_begin + kg;
    const int off = (tile_idx * kGroups + g) * 512 + col * 8;
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(w + off));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(w + off + 256));
    uint4 a = {}, b = {};
    if (r < m) {
      a = __ldg(reinterpret_cast<const uint4*>(x + r * K + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x + r * K + g * 16 + 8));
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc =
        quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    smem[warp][rr][cc] = acc[i];
  }
  __syncthreads();
  const int total_elems = m * 32;
  for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
    const int rr = idx >> 5, cc = idx & 31;
    float s = __fadd_rn(__fadd_rn(smem[0][rr][cc], smem[1][rr][cc]),
                        __fadd_rn(smem[2][rr][cc], smem[3][rr][cc]));
    const size_t p_off =
        (static_cast<size_t>(k_split) * 8 + rr) * kWide + tile_idx * 32 + cc;
    if constexpr (std::is_same_v<Partial, half>) {
      g_shared_up_80cta_buf[p_off] = __half2float(__float2half_rn(s));
    } else {
      g_shared_up_80cta_buf[p_off] = s;
    }
  }
  __threadfence();
  __syncthreads();
  const int half_tile =
      tile_idx >= HALF_TILES ? tile_idx - HALF_TILES : tile_idx;
  if (threadIdx.x == 0) {
    unsigned prev = atomicAdd(&g_shared_up_80cta_done[half_tile], 1u);
    is_last = (prev == 15u);
    if (is_last) g_shared_up_80cta_done[half_tile] = 0u;
  }
  __syncthreads();
  if (!is_last) return;
  for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
    const int rr = idx >> 5, cc = idx & 31;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const size_t base_off = (static_cast<size_t>(s) * 8 + rr) * kWide;
      gate = __fadd_rn(
          gate, __ldcg(g_shared_up_80cta_buf + base_off + half_tile * 32 + cc));
      up = __fadd_rn(up, __ldcg(g_shared_up_80cta_buf + base_off +
                                (half_tile + HALF_TILES) * 32 + cc));
    }
    const half gate_h = __float2half_rn(gate);
    const half up_h = __float2half_rn(up);
    const float value = __half2float(gate_h);
    const half activated =
        __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
    out[rr * kInter + half_tile * 32 + cc] = __hmul(activated, up_h);
  }
}

// Fused shared_up + SiLU*up + router in one launch for M <= 8:
//   - H=2560: 144 CTAs (80 shared_up + 64 router)
//   - H=2048:  96 CTAs (64 shared_up + 32 router)
// Both halves share x[M, K] in L2 and eliminate 40-48 kernel launches/round.
template <bool RowMajor, typename Partial, int K = 2560, int HALF_TILES = 5,
          int ROUTER_N = 512>
__global__ __launch_bounds__(128, 4) void router_shared_up_144cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  constexpr int kTotalTiles = HALF_TILES * 2;
  constexpr int kSharedCtas = kTotalTiles * 8;
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kWarpGroups = kSplitGroups / 4;
  constexpr int kInter = HALF_TILES * 32;
  constexpr int kWide = kTotalTiles * 32;
  constexpr int kQuadK = K / 4;
  constexpr int kQuadGroups = kQuadK / 16;
  constexpr int kRouterWarpGroups = kQuadGroups / 4;
  __shared__ float smem[4][8][32];
  __shared__ bool is_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  if (blockIdx.x < kSharedCtas) {
    const int tile_idx = blockIdx.x % kTotalTiles;
    const int k_split = blockIdx.x / kTotalTiles;
    const int col = quad * 8 + r;
    float acc[8] = {};
    const int g_begin = k_split * kSplitGroups + warp * kWarpGroups;
#pragma unroll
    for (int kg = 0; kg < kWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const int off = (tile_idx * kGroups + g) * 512 + col * 8;
      const uint4 lo = __ldg(reinterpret_cast<const uint4*>(sw + off));
      const uint4 hi = __ldg(reinterpret_cast<const uint4*>(sw + off + 256));
      uint4 a = {}, b = {};
      if (r < m) {
        a = __ldg(reinterpret_cast<const uint4*>(x + r * K + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x + r * K + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem[warp][rr][cc] = acc[i];
    }
    __syncthreads();
    const int total_elems = m * 32;
    for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
      const int rr = idx >> 5, cc = idx & 31;
      float s = __fadd_rn(__fadd_rn(smem[0][rr][cc], smem[1][rr][cc]),
                          __fadd_rn(smem[2][rr][cc], smem[3][rr][cc]));
      const size_t p_off =
          (static_cast<size_t>(k_split) * 8 + rr) * kWide + tile_idx * 32 + cc;
      if constexpr (std::is_same_v<Partial, half>) {
        g_shared_up_80cta_buf[p_off] = __half2float(__float2half_rn(s));
      } else {
        g_shared_up_80cta_buf[p_off] = s;
      }
    }
    __threadfence();
    __syncthreads();
    const int half_tile =
        tile_idx >= HALF_TILES ? tile_idx - HALF_TILES : tile_idx;
    if (threadIdx.x == 0) {
      unsigned prev = atomicAdd(&g_shared_up_80cta_done[half_tile], 1u);
      is_last = (prev == 15u);
      if (is_last) g_shared_up_80cta_done[half_tile] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
      const int rr = idx >> 5, cc = idx & 31;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const size_t base_off = (static_cast<size_t>(s) * 8 + rr) * kWide;
        gate = __fadd_rn(gate, __ldcg(g_shared_up_80cta_buf + base_off +
                                      half_tile * 32 + cc));
        up = __fadd_rn(up, __ldcg(g_shared_up_80cta_buf + base_off +
                                  (half_tile + HALF_TILES) * 32 + cc));
      }
      const half gate_h = __float2half_rn(gate);
      const half up_h = __float2half_rn(up);
      const float value = __half2float(gate_h);
      const half activated =
          __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
      shared_out[rr * kInter + half_tile * 32 + cc] = __hmul(activated, up_h);
    }
  } else {
    const int col_tile = blockIdx.x - kSharedCtas;
    const int split = quad;
    float acc[8] = {};
    const int g_begin = warp * kRouterWarpGroups;
#pragma unroll 4
    for (int kg = 0; kg < kRouterWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const half* weights;
      if constexpr (RowMajor)
        weights = rw + (col_tile * 8 + r) * K + split * kQuadK + g * 16;
      else
        weights =
            rw + (col_tile * kQuadGroups * 64 + g * 64 + split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
      uint4 a = {}, b = {};
      if (r < m) {
        const half* input =
            x + static_cast<size_t>(r) * K + split * kQuadK + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
    const int base = lane & ~12;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s)
        value =
            __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
      if (split == 0) smem[warp][rr][cc] = value;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
      const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
      if (rr < m) {
        float s01 = __fadd_rn(smem[0][rr][cc], smem[1][rr][cc]);
        float s23 = __fadd_rn(smem[2][rr][cc], smem[3][rr][cc]);
        router_out[rr * ROUTER_N + col_tile * 8 + cc] =
            __float2half_rn(__fadd_rn(s01, s23));
      }
    }
  }
}

// Fused batch router + shared_up + SiLU*mul for H=2048, M=9..48:
//   - dim3(48, row_blocks) x 256 threads (zero global atomics / partials)
//   - CTAs 0..31: router [M, 256] reading rw ONCE across Groups*8 rows
//   - CTAs 32..47: shared_up [M, 128] reading sw ONCE across Groups*8 rows
template <bool RowMajor, typename Partial, int Groups>
__global__
__launch_bounds__(256, Groups >= 4 ? 2 : 4) void router_shared_up_batch_h2048_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = 4;
  constexpr int kInter = HALF_TILES * 32;  // 128
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = K / 16;                 // 128
  constexpr int kSplitGroups = kGroups / 8;       // 16
  constexpr int kQuadGroups = kSplitGroups / 4;   // 4
  constexpr int kQuadK = K / 4;                   // 512
  constexpr int kRQuadGroups = kQuadK / 16;       // 32
  constexpr int kRWarpGroups = kRQuadGroups / 8;  // 4

  __shared__ float smem_g[8][8][8];
  __shared__ float smem_u[8][8][8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = blockIdx.y * (Groups * 8);
  const int base = lane & ~12;

  if (blockIdx.x < 32) {
    const int col_tile = blockIdx.x;
    float acc[Groups][8] = {};
    const int g_begin = warp * kRWarpGroups;
#pragma unroll
    for (int kg = 0; kg < kRWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const half* weights;
      if constexpr (RowMajor)
        weights = rw + (col_tile * 8 + r) * K + q_split * kQuadK + g * 16;
      else
        weights =
            rw + (col_tile * kRQuadGroups * 64 + g * 64 + q_split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_base + p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          const half* input =
              x + static_cast<size_t>(row) * K + q_split * kQuadK + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int gm = min(8, m - (row_base + p * 8));
      if (gm <= 0) break;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (q_split == 0) smem_g[warp][rr][cc] = value;
      }
      __syncthreads();
      if (threadIdx.x < 64) {
        const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
        if (rr < gm) {
          float sum = smem_g[0][rr][cc];
#pragma unroll
          for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, smem_g[k][rr][cc]);
          router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                     col_tile * 8 + cc] = __float2half_rn(sum);
        }
      }
      if (p + 1 < Groups) __syncthreads();
    }
  } else {
    const int su_idx = blockIdx.x - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    float acc_g[Groups][8] = {};
    float acc_u[Groups][8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
#pragma unroll
    for (int kg = 0; kg < kQuadGroups; ++kg) {
      const int g = g_begin + kg;
      const int off_g = (tile * kGroups + g) * 512 + col * 8;
      const int off_u = ((tile + HALF_TILES) * kGroups + g) * 512 + col * 8;
      const uint4 lo_g = __ldcs(reinterpret_cast<const uint4*>(sw + off_g));
      const uint4 hi_g =
          __ldcs(reinterpret_cast<const uint4*>(sw + off_g + 256));
      const uint4 lo_u = __ldcs(reinterpret_cast<const uint4*>(sw + off_u));
      const uint4 hi_u =
          __ldcs(reinterpret_cast<const uint4*>(sw + off_u + 256));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_base + p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc_g[p], a.x, a.y, lo_g.x, lo_g.y);
        GDN_MMA(acc_g[p], a.z, a.w, lo_g.z, lo_g.w);
        GDN_MMA(acc_g[p], b.x, b.y, hi_g.x, hi_g.y);
        GDN_MMA(acc_g[p], b.z, b.w, hi_g.z, hi_g.w);
        GDN_MMA(acc_u[p], a.x, a.y, lo_u.x, lo_u.y);
        GDN_MMA(acc_u[p], a.z, a.w, lo_u.z, lo_u.w);
        GDN_MMA(acc_u[p], b.x, b.y, hi_u.x, hi_u.y);
        GDN_MMA(acc_u[p], b.z, b.w, hi_u.z, hi_u.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int gm = min(8, m - (row_base + p * 8));
      if (gm <= 0) break;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float vg = __shfl_sync(0xffffffff, acc_g[p][i], base);
        float vu = __shfl_sync(0xffffffff, acc_u[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          vg = __fadd_rn(vg,
                         __shfl_sync(0xffffffff, acc_g[p][i], base | (s << 2)));
          vu = __fadd_rn(vu,
                         __shfl_sync(0xffffffff, acc_u[p][i], base | (s << 2)));
        }
        if (q_split == 0) {
          if constexpr (std::is_same_v<Partial, half>) {
            smem_g[warp][rr][cc] = __half2float(__float2half_rn(vg));
            smem_u[warp][rr][cc] = __half2float(__float2half_rn(vu));
          } else {
            smem_g[warp][rr][cc] = vg;
            smem_u[warp][rr][cc] = vu;
          }
        }
      }
      __syncthreads();
      if (threadIdx.x < 64) {
        const int rr_t = threadIdx.x >> 3, cc_t = threadIdx.x & 7;
        if (rr_t < gm) {
          float gate = smem_g[0][rr_t][cc_t];
          float up = smem_u[0][rr_t][cc_t];
#pragma unroll
          for (int s = 1; s < 8; ++s) {
            gate = __fadd_rn(gate, smem_g[s][rr_t][cc_t]);
            up = __fadd_rn(up, smem_u[s][rr_t][cc_t]);
          }
          const half gate_h = __float2half_rn(gate);
          const half up_h = __float2half_rn(up);
          const float value = __half2float(gate_h);
          const half activated =
              __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
          shared_out[static_cast<size_t>(row_base + p * 8 + rr_t) * kInter +
                     tile * 32 + target_quad * 8 + cc_t] =
              __hmul(activated, up_h);
        }
      }
      if (p + 1 < Groups) __syncthreads();
    }
  }
}

__device__ __forceinline__ unsigned rsp_key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fff) == 0) b = 0;
  unsigned ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
  return (ordered << 9) | (511 - id);
}
__device__ __forceinline__ unsigned rsp_warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}
__device__ __forceinline__ float rsp_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffffu, value, d);
  return value;
}
__device__ __forceinline__ float rsp_unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000) ? (ordered ^ 0x8000) : (~ordered & 0xffff)));
}

// ===========================================================================
// U5-3: Two-stage 128-thread split-K Tensor Core router_shared_up_batch +
//       optional fused top8_e256 for Qwen4-35B-A3B (K=2048, 32 < M <= 64).
//
// Upstream `router_shared_up_batch_h2048_kernel<..., 4>` launches grid=(48, 2)
// at M=64 (96 CTAs, REG:128 -> 2 CTAs/SM), reading rw + sw (2.1 MB) TWICE and
// computing only 8 columns per CTA with 4 sequential epilogue barriers.
//
// Stage 1 (`u53_router_shared_up_s1_kernel<RowMajor, 10>`) launches 16 tiles
// (8 router + 4 shared gate + 4 shared up, 32 cols each) x SPLIT_K=10 = 160
// CTAs of 128 threads (4 M-warps x 1 N-warp, RG=2), reading rw + sw ONCE into
// double-buffered SMEM alongside activations (14,336 B SMEM, REG:78, STACK:0).
// Stage 2A reduces into (router_out, shared_out) as a drop-in for mode=1;
// Stage 2B fuses exact bitonic `top8_e256` directly in registers (128 CTAs x
// 64 thr, REG:64, STACK:0), eliminating the `router_logits` HBM roundtrip and
// the standalone `top8_e256_batch` launch (mode=2).
// ===========================================================================
constexpr int kU53SplitK = 10;

template <bool RowMajor, int SPLIT_K>
__global__ void __launch_bounds__(128, 6)
    u53_router_shared_up_s1_kernel(const half* __restrict__ x,
                                   const half* __restrict__ rw,
                                   const half* __restrict__ sw,
                                   float* __restrict__ g_part, int m) {
  constexpr int K = 2048;
  constexpr int WARPS = 4;
  constexpr int THREADS = 128;
  constexpr int RG = 2;
  constexpr int ROWS = 64;
  constexpr int K_STEP = 32;
  constexpr int SA_U4 = K_STEP / 8;     // 4
  constexpr int SA_STRIDE = SA_U4 + 1;  // 5
  constexpr int G16_PER_STEP = 2;

  __shared__ union {
    struct {
      uint4 a[2][ROWS][SA_STRIDE];
      uint4 w[2][G16_PER_STEP][2][32];
    } st;
    float f[WARPS][8][33];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int tile32 = blockIdx.x;  // 0..7 router, 8..11 gate, 12..15 up
  const int sk = blockIdx.y;
  const int total_steps = K / K_STEP;  // 64
  const int step_begin = (sk * total_steps) / SPLIT_K;
  const int step_end = ((sk + 1) * total_steps) / SPLIT_K;
  const int nsteps = step_end - step_begin;
  const int row_base = warp * RG * 8;
  const int row_cap = min(ROWS, m) - 1;

  auto load_w = [&](int g16, int ln, uint4& lo, uint4& hi) {
    const int q = (ln >> 2) & 3;
    const int r = (ln & 3) + ((ln & 16) ? 4 : 0);
    const int col = q * 8 + r;
    if (tile32 < 8) {
      if constexpr (RowMajor) {
        const half* wp =
            rw + static_cast<size_t>(tile32 * 32 + col) * K + g16 * 16;
        lo = __ldcs(reinterpret_cast<const uint4*>(wp));
        hi = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
      } else {
        const int col_tile = tile32 * 4 + q;
        const int q_split = g16 >> 5;
        const int g_in_q = g16 & 31;
        const half* wp =
            rw + (static_cast<size_t>(col_tile) * 32 * 64 +
                  static_cast<size_t>(g_in_q) * 64 + q_split * 8 + r) *
                     8;
        lo = __ldcs(reinterpret_cast<const uint4*>(wp));
        hi = __ldcs(reinterpret_cast<const uint4*>(wp + 32 * 8));
      }
    } else {
      const int st_tile = tile32 - 8;
      const half* wp =
          sw + (static_cast<size_t>(st_tile) * 128 + g16) * 512 + col * 8;
      lo = __ldcs(reinterpret_cast<const uint4*>(wp));
      hi = __ldcs(reinterpret_cast<const uint4*>(wp + 256));
    }
  };

  float accum[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int item = tid + p * THREADS;
    const int r = item / SA_U4;
    const int u = item % SA_U4;
    const int rc = min(r, row_cap);
    smem.st.a[0][r][u] = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(rc) * K +
        static_cast<size_t>(step_begin) * K_STEP + u * 8));
  }
  if (tid < G16_PER_STEP * 32) {
    const int kk = tid >> 5;
    const int ln = tid & 31;
    uint4 lo, hi;
    load_w(step_begin * G16_PER_STEP + kk, ln, lo, hi);
    smem.st.w[0][kk][0][ln] = lo;
    smem.st.w[0][kk][1][ln] = hi;
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < nsteps; ++s) {
    const int cur = s & 1;
    const int nxt = cur ^ 1;
    const int ks = step_begin + s;
    uint4 a_pf[2];
    uint4 w_lo_pf = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_hi_pf = make_uint4(0u, 0u, 0u, 0u);
    if (s + 1 < nsteps) {
      const int k_nxt = (ks + 1) * K_STEP;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int item = tid + p * THREADS;
        const int r = item / SA_U4;
        const int u = item % SA_U4;
        const int rc = min(r, row_cap);
        a_pf[p] = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(rc) * K + k_nxt + u * 8));
      }
      if (tid < G16_PER_STEP * 32) {
        const int kk = tid >> 5;
        const int ln = tid & 31;
        load_w((ks + 1) * G16_PER_STEP + kk, ln, w_lo_pf, w_hi_pf);
      }
    }
#pragma unroll
    for (int kk = 0; kk < G16_PER_STEP; ++kk) {
      const uint4 lo = smem.st.w[cur][kk][0][lane];
      const uint4 hi = smem.st.w[cur][kk][1][lane];
#pragma unroll
      for (int mg = 0; mg < RG; ++mg) {
        const int grow = row_base + mg * 8 + frag_row;
        const uint4 a01 = smem.st.a[cur][grow][kk * 2 + 0];
        const uint4 a23 = smem.st.a[cur][grow][kk * 2 + 1];
        GDN_MMA(accum[mg], a01.x, a01.y, lo.x, lo.y);
        GDN_MMA(accum[mg], a01.z, a01.w, lo.z, lo.w);
        GDN_MMA(accum[mg], a23.x, a23.y, hi.x, hi.y);
        GDN_MMA(accum[mg], a23.z, a23.w, hi.z, hi.w);
      }
    }
    if (s + 1 < nsteps) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int item = tid + p * THREADS;
        const int r = item / SA_U4;
        const int u = item % SA_U4;
        smem.st.a[nxt][r][u] = a_pf[p];
      }
      if (tid < G16_PER_STEP * 32) {
        const int kk = tid >> 5;
        const int ln = tid & 31;
        smem.st.w[nxt][kk][0][ln] = w_lo_pf;
        smem.st.w[nxt][kk][1][ln] = w_hi_pf;
      }
      __syncthreads();
    }
  }

  __syncthreads();
  float* p_dst =
      g_part + (static_cast<size_t>(sk) * m) * 512 + tile32 * 32;
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + ((i & 2) ? 2 : 0) + ((lane & 16) ? 4 : 0);
      const int c_loc =
          quad * 8 + (((lane >> 1) & 1) << 1) + (i & 1) + ((i >> 2) << 2);
      smem.f[warp][r_loc][c_loc] = accum[mg][i];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int grow = row_base + mg * 8 + r;
      if (grow < m)
        p_dst[static_cast<size_t>(grow) * 512 + lane] = smem.f[warp][r][lane];
    }
    __syncwarp();
  }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(128, 8)
    u53_router_shared_up_s2_out_kernel(const float* __restrict__ g_part,
                                       half* __restrict__ router_out,
                                       half* __restrict__ shared_out, int m) {
  const int row = blockIdx.x / 3;
  const int seg = blockIdx.x % 3;
  const int tid = threadIdx.x;
  if (row >= m) return;
  const size_t stride = static_cast<size_t>(m) * 512;
  if (seg < 2) {
    const int col = seg * 128 + tid;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      sum = __fadd_rn(
          sum, g_part[s * stride + static_cast<size_t>(row) * 512 + col]);
    }
    router_out[static_cast<size_t>(row) * 256 + col] = __float2half_rn(sum);
  } else {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float* row_p = g_part + s * stride + static_cast<size_t>(row) * 512;
      g = __fadd_rn(g, row_p[256 + tid]);
      u = __fadd_rn(u, row_p[384 + tid]);
    }
    const half gate_h = __float2half_rn(g);
    const half up_h = __float2half_rn(u);
    const float value = __half2float(gate_h);
    const half activated =
        __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
    shared_out[static_cast<size_t>(row) * 128 + tid] = __hmul(activated, up_h);
  }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(64, 8)
    u53_router_shared_up_s2_top8_kernel(const float* __restrict__ g_part,
                                        half* __restrict__ shared_out,
                                        float* __restrict__ topk_weights,
                                        int* __restrict__ topk_ids, int m) {
  const int tid = threadIdx.x;
  const size_t stride = static_cast<size_t>(m) * 512;
  if (blockIdx.x < m) {
    if (tid >= 32) return;
    const int row = blockIdx.x;
    const int lane = tid;
    const float* base = g_part + static_cast<size_t>(row) * 512 + lane * 8;
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float4 v0 = *reinterpret_cast<const float4*>(base + s * stride);
      const float4 v1 = *reinterpret_cast<const float4*>(base + s * stride + 4);
      a0.x = __fadd_rn(a0.x, v0.x);
      a0.y = __fadd_rn(a0.y, v0.y);
      a0.z = __fadd_rn(a0.z, v0.z);
      a0.w = __fadd_rn(a0.w, v0.w);
      a1.x = __fadd_rn(a1.x, v1.x);
      a1.y = __fadd_rn(a1.y, v1.y);
      a1.z = __fadd_rn(a1.z, v1.z);
      a1.w = __fadd_rn(a1.w, v1.w);
    }
    const int base_id = lane * 8;
    const half hs[8] = {
        __float2half_rn(a0.x), __float2half_rn(a0.y), __float2half_rn(a0.z),
        __float2half_rn(a0.w), __float2half_rn(a1.x), __float2half_rn(a1.y),
        __float2half_rn(a1.z), __float2half_rn(a1.w)};
    unsigned keys[8];
    bool invalid = false;
    bool finite_max = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned ba = __half_as_ushort(hs[i]);
      invalid |= (ba & 0x7fffu) > 0x7c00u || ba == 0x7c00u;
      finite_max |= ba != 0xfc00u;
      keys[i] = rsp_key(hs[i], base_id + i);
    }
    invalid =
        __any_sync(0xffffffffu, invalid) || !__any_sync(0xffffffffu, finite_max);
    if (invalid) {
      if (lane < 8) {
        topk_weights[row * 8 + lane] = 0.0f;
        topk_ids[row * 8 + lane] = lane;
      }
      return;
    }
    // Bitonic sort 8 keys per lane descending (exact match to sm70_router.cuh).
#pragma unroll
    for (int width = 2; width <= 8; width *= 2) {
#pragma unroll
      for (int distance = width / 2; distance; distance /= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int other = j ^ distance;
          if (other > j) {
            const unsigned a = keys[j];
            const unsigned b = keys[other];
            const bool descending = (j & width) == 0;
            keys[j] = descending ? max(a, b) : min(a, b);
            keys[other] = descending ? min(a, b) : max(a, b);
          }
        }
      }
    }
    unsigned own_winner = 0u;
    float largest = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const unsigned head = keys[0];
      const unsigned winner = rsp_warp_max(head);
      if (rank == 0) largest = rsp_unpack(winner);
      if (lane == rank) own_winner = winner;
      const bool pop = (head == winner);
#pragma unroll
      for (int j = 0; j < 7; ++j) keys[j] = pop ? keys[j + 1] : keys[j];
      keys[7] = pop ? 0u : keys[7];
    }
    float exponential = 0.0f;
    if (lane < 8) {
      const float scaled =
          (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
    }
    const float e_even = __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
    const float e_odd =
        __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
    const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
    float denominator = rsp_warp_sum(pair_sum);
    denominator = __shfl_sync(0xffffffffu, denominator, 0);
    if (lane < 8) {
      float norm_w;
      asm("div.full.f32 %0, %1, %2;"
          : "=f"(norm_w)
          : "f"(exponential), "f"(denominator));
      topk_weights[row * 8 + lane] = norm_w;
      topk_ids[row * 8 + lane] = 511 - static_cast<int>(own_winner & 511u);
    }
  } else {
    const int row = blockIdx.x - m;
    float2 g = make_float2(0.f, 0.f);
    float2 u = make_float2(0.f, 0.f);
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float* row_p = g_part + s * stride + static_cast<size_t>(row) * 512;
      const float2 vg = *reinterpret_cast<const float2*>(row_p + 256 + tid * 2);
      const float2 vu = *reinterpret_cast<const float2*>(row_p + 384 + tid * 2);
      g.x = __fadd_rn(g.x, vg.x);
      g.y = __fadd_rn(g.y, vg.y);
      u.x = __fadd_rn(u.x, vu.x);
      u.y = __fadd_rn(u.y, vu.y);
    }
    auto swiglu_h = [](float gv, float uv) -> half {
      const half gate_h = __float2half_rn(gv);
      const half up_h = __float2half_rn(uv);
      const float value = __half2float(gate_h);
      const half activated =
          __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
      return __hmul(activated, up_h);
    };
    *reinterpret_cast<half2*>(shared_out + static_cast<size_t>(row) * 128 +
                              tid * 2) =
        __halves2half2(swiglu_h(g.x, u.x), swiglu_h(g.y, u.y));
  }
}

// ===========================================================================
// U5-6b: one kernel for router_shared_up + top8 + the LPT route plan.
//
// U5-3 fuses the router and the shared-up projection into a two-stage
// split-K pair and adds a fused top-8, but the LPT route plan still needs
// a separate `plan_skinny_routes_e256` launch, so every MoE layer pays
// three kernel launches for the route.
//
// U5-6b fuses all three into a single launch: one CTA per row runs the
// top-8 on the 256 router logits (warps 0..3, 128 threads, two logits per
// thread) *and* the shared-up gate/up projection (warps 4..7, 128 threads,
// one column per thread), and the last CTA to finish additionally runs the
// 256-thread LPT planner on the top-8 ids it just produced.  The planner
// runs in the same kernel through a device-wide arrival counter (the
// `g_gdn_verify_norm_done` pattern), so no extra launch is needed.
//
// The top-8 selection is the same "repeated global maximum" extraction as
// the production kernel, only the 256 logits are spread over 128 threads
// (2 per thread) instead of 32 threads (8 per thread), so the softmax and
// the ids are 0.0 ULP bit-exact.  Each warp extracts its own top-8 without
// any barrier and warp 0 merges the 32 candidates behind a single barrier,
// which keeps the whole top-8 down to one barrier instead of nine.  The
// shared-up gate uses the exact same FP32 accumulation and FP16 rounding as
// the production kernel and the LPT planner is the exact same 16-bucket
// ordering, so the route plan is bit-exact as well.
//
// The planner tail is the same algorithm as
// `plan_skinny_routes_e256_lpt_kernel` with the same group order, but it
// avoids the divergent bucket lookup, uses a fire-and-forget shared
// reduction for the histogram, a vectorized load of the ids and one
// barrier less in the block scan.
// ===========================================================================
__device__ unsigned g_u56_router_plan_done = 0u;

__device__ __forceinline__ unsigned rsp_atom_add_acq_rel_u32(unsigned* p,
                                                             unsigned v) {
  unsigned r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

// Branchless replica of `vllm::sm70_router::sm70_lpt_bucket_of`.
//
// The production helper is a chain of early returns, so calling it with a
// per-expert count diverges inside the warp and costs ~500 cycles in the
// planner.  The bucket boundaries are the same 16 count thresholds, so the
// bucket is the number of thresholds that the count reaches:
//
//   cnt >= 49 -> 0, >= 33 -> 1, >= 25 -> 2, >= 21 -> 3, >= 17 -> 4,
//   >= 13 -> 5, >= 11 -> 6, >= 9 -> 7, == 8 -> 8, == 7 -> 9, == 6 -> 10,
//   == 5 -> 11, == 4 -> 12, == 3 -> 13, == 2 -> 14, == 1 -> 15,
//   cnt == 0 -> 16
//
// which is exactly "16 - (number of thresholds <= cnt)".  This replica MUST
// stay in sync with sm70_router.cuh; the U5-6 bit-exactness test compares
// the fused route plan against `plan_skinny_routes_e256` (LPT) and fails
// loudly if the two ever disagree.
__device__ __forceinline__ int u56_lpt_bucket_of(int cnt) {
  int reached = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int threshold = (i == 0)   ? 49
                          : (i == 1) ? 33
                          : (i == 2) ? 25
                          : (i == 3) ? 21
                          : (i == 4) ? 17
                          : (i == 5) ? 13
                          : (i == 6) ? 11
                          : (i == 7) ? 9
                          : (i == 8) ? 8
                          : (i == 9) ? 7
                          : (i == 10) ? 6
                          : (i == 11) ? 5
                          : (i == 12) ? 4
                          : (i == 13) ? 3
                          : (i == 14) ? 2
                                      : 1;
    reached += (cnt >= threshold);
  }
  return 16 - reached;
}

template <int SPLIT_K>
__global__ void __launch_bounds__(256, 4)
    u56_router_shared_up_s2_top8_lpt_kernel(const float* __restrict__ g_part,
                                             half* __restrict__ shared_out,
                                             float* __restrict__ topk_weights,
                                             int* __restrict__ topk_ids,
                                             int* __restrict__ perm,
                                             int* __restrict__ gids,
                                             int* __restrict__ goff, int m) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x;
  const size_t stride = static_cast<size_t>(m) * 512;

  // The 4 top-8 warps publish their 8 local winners each; warp 0 merges the
  // 32 candidates into the exact global top-8.
  __shared__ unsigned s_cand[32];
  __shared__ unsigned s_flags[4];

  if (warp < 4) {
    // 128 threads cover the 256 router logits: 2 consecutive elements each.
    const int base_id = tid * 2;
    const float* base = g_part + static_cast<size_t>(row) * 512 + base_id;
    float2 acc = make_float2(0.f, 0.f);
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float2 v = *reinterpret_cast<const float2*>(base + s * stride);
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
    }
    const half h0 = __float2half_rn(acc.x);
    const half h1 = __float2half_rn(acc.y);
    const unsigned b0 = __half_as_ushort(h0), b1 = __half_as_ushort(h1);
    const bool inv = ((b0 & 0x7fffu) > 0x7c00u || b0 == 0x7c00u ||
                      (b1 & 0x7fffu) > 0x7c00u || b1 == 0x7c00u);
    const bool fin = (b0 != 0xfc00u || b1 != 0xfc00u);
    unsigned k0 = rsp_key(h0, base_id);
    unsigned k1 = rsp_key(h1, base_id + 1);
    // 1 single compare-swap so k0 >= k1!
    if (k1 > k0) {
      const unsigned tmp = k0;
      k0 = k1;
      k1 = tmp;
    }
    // Warp-local NaN/Inf flags, then the CTA-wide OR of the 4 warps.
    const unsigned w_flag = (__any_sync(0xffffffffu, inv) ? 2u : 0u) |
                            (__any_sync(0xffffffffu, fin) ? 1u : 0u);
    if (lane == 0) s_flags[warp] = w_flag;

    // Exact top-8 of this warp's 64 keys, barrier free: the key packs the
    // FP16 payload with (511 - id), so the order is the production one
    // (value desc, id asc).  The union of the 4 warp-local top-8 sets always
    // contains the global top-8.
    unsigned my_local = 0u;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const unsigned w = rsp_warp_max(k0);
      if (lane == rank) my_local = w;
      if (k0 == w) {
        k0 = k1;
        k1 = 0u;
      }
    }
    if (lane < 8) s_cand[warp * 8 + lane] = my_local;

    // ONE barrier for the whole top-8 (instead of one per rank).
    asm volatile("bar.sync 1, 128;");

    if (warp == 0) {
      const unsigned flags = s_flags[0] | s_flags[1] | s_flags[2] | s_flags[3];
      if ((flags & 2u) != 0u || (flags & 1u) == 0u) {
        // NaN / +Inf / all -Inf logits: the production kernel emits zero
        // weights and the identity top-8.
        if (lane < 8) {
          topk_weights[row * 8 + lane] = 0.0f;
          asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(topk_ids + row * 8 + lane),
                       "r"(lane)
                       : "memory");
        }
      } else {
        // 32 candidates, one per lane: extract the global top-8 in 8 rounds.
        unsigned ck = s_cand[lane];
        unsigned own_winner = 0u;
        float largest = 0.0f;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
          const unsigned winner = rsp_warp_max(ck);
          if (rank == 0) largest = rsp_unpack(winner);
          if (lane == rank) own_winner = winner;
          if (ck == winner) ck = 0u;
        }
        float exponential = 0.0f;
        if (lane < 8) {
          const float scaled =
              (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        const float e_even =
            __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
        const float e_odd =
            __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
        const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
        float denominator = rsp_warp_sum(pair_sum);
        denominator = __shfl_sync(0xffffffffu, denominator, 0);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(denominator));
          topk_weights[row * 8 + lane] = norm_w;
          const int eid = 511 - static_cast<int>(own_winner & 511u);
          asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(topk_ids + row * 8 + lane),
                       "r"(eid)
                       : "memory");
        }
      }
    }
  } else {
    // Warps 4..7 (128 threads): 1 column per thread for the shared-up gate.
    const int col = tid - 128;
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float* rp = g_part + s * stride + static_cast<size_t>(row) * 512;
      g = __fadd_rn(g, rp[256 + col]);
      u = __fadd_rn(u, rp[384 + col]);
    }
    // Exact same FP32 accumulation and FP16 rounding as
    // u53_router_shared_up_s2_top8_kernel.
    const half gate_h = __float2half_rn(g);
    const half up_h = __float2half_rn(u);
    const float value = __half2float(gate_h);
    const half activated =
        __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
    shared_out[static_cast<size_t>(row) * 128 + col] = __hmul(activated, up_h);
  }

  // The last CTA to arrive runs the LPT planner on the top-8 ids.
  __syncthreads();
  __shared__ bool s_is_last;
  if (tid == 0) {
    const unsigned prev =
        rsp_atom_add_acq_rel_u32(&g_u56_router_plan_done, 1u);
    s_is_last = (prev == static_cast<unsigned>(m - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_u56_router_plan_done)
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  __shared__ __align__(16) int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_sorted_e[256];
  __shared__ int s_sorted_cnt[256];
  __shared__ int s_wcnt[16][8];   // [bucket][warp] -> experts in that cell
  __shared__ int s_wbase[16][8];  // [bucket][warp] -> exclusive prefix
  __shared__ int s_warp_cnt[8];
  __shared__ int s_bkt_sum[16];

  const int num_slots = m * 8;
  s_counts[tid] = 0;
  s_sorted_cnt[tid] = 0;
  if (tid < 128) s_wcnt[tid >> 3][tid & 7] = 0;
  // Coalesced 16B load of the top-8 ids (num_slots is a multiple of 8).
  if (tid < (num_slots >> 2)) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(reinterpret_cast<const uint4*>(topk_ids) + tid));
    reinterpret_cast<uint4*>(s_ids)[tid] = v;
  }
  __syncthreads();
  // Fire-and-forget shared reduction (the counts are never read back).
  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) {
      const unsigned addr =
          static_cast<unsigned>(__cvta_generic_to_shared(&s_counts[e]));
      asm volatile("red.shared.add.s32 [%0], 1;" ::"r"(addr) : "memory");
    }
  }
  __syncthreads();

  // ---- bucket histogram (warp match, no ballots) -----------------------
  const int cnt = s_counts[tid];
  const int b_me = u56_lpt_bucket_of(cnt);
  const unsigned mask_lt = (1u << lane) - 1u;
  const unsigned peers = __match_any_sync(0xffffffffu, b_me);
  const int my_rank = __popc(peers & mask_lt);
  if (b_me < 16 && lane == (__ffs(static_cast<int>(peers)) - 1)) {
    s_wcnt[b_me][warp] = __popc(peers);
  }
  __syncthreads();

  // ---- exclusive prefix over the 16 buckets x 8 warps -------------------
  // Cell order is bucket major / warp minor, so a smaller bucket (heavier
  // group) sorts first and, inside a bucket, a smaller expert id sorts
  // first.  The 4 warps own the 8 cells of one bucket each.
  if (warp < 4) {
    const int cell = 32 * warp + lane;
    const int b = cell >> 3;
    const int wid = cell & 7;
    const int v = s_wcnt[b][wid];
    int inc = v;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, inc, off);
      if (wid >= off) inc += n;
    }
    if (wid == 7) s_bkt_sum[b] = inc;
    s_wbase[b][wid] = inc - v;
  }
  __syncthreads();

  // Bucket bases (exclusive prefix over the 16 bucket totals).  Every warp
  // recomputes them from the published totals, so no extra barrier is needed.
  int base = 0;
  if (lane < 16) {
    const int bv = s_bkt_sum[lane];
    int binc = bv;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int n = __shfl_up_sync(0xffffu, binc, off);
      if (lane >= off) binc += n;
    }
    base = binc - bv;
  }
  const int my_base = __shfl_sync(0xffffffffu, base, b_me);

  // ---- publish the sorted expert list ----------------------------------
  if (cnt > 0) {
    const int g = my_base + s_wbase[b_me][warp] + my_rank;
    s_sorted_e[g] = tid;
    s_sorted_cnt[g] = cnt;
  }
  __syncthreads();

  // ---- standard 256-thread warp + block exclusive scan of the sizes -----
  const int gcnt = s_sorted_cnt[tid];
  int w_cnt = gcnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, w_cnt, off);
    if (lane >= off) w_cnt += n;
  }
  if (lane == 31) s_warp_cnt[warp] = w_cnt;
  __syncthreads();
  // Block prefix over the 8 warp totals, recomputed redundantly per warp.
  int warp_base = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < warp) warp_base += s_warp_cnt[w];
  }
  const int slot_off = warp_base + w_cnt - gcnt;

  // ---- publish the group table ------------------------------------------
  if (tid < num_slots) {
    const int gv = (gcnt > 0) ? s_sorted_e[tid] : 0;
    const int ov = (gcnt > 0) ? slot_off : num_slots;
    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(gids + tid), "r"(gv)
                 : "memory");
    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(goff + tid), "r"(ov)
                 : "memory");
  }
  if (gcnt > 0) s_offsets[s_sorted_e[tid]] = slot_off;
  for (int i = tid + 256; i < num_slots; i += 256) {
    asm volatile("st.global.cg.s32 [%0], 0;" ::"l"(gids + i) : "memory");
    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(goff + i), "r"(num_slots)
                 : "memory");
  }
  if (tid == 0) {
    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(goff + num_slots),
                 "r"(num_slots)
                 : "memory");
  }
  __syncthreads();
  for (int i = tid; i < num_slots; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < 256) {
      const int dst = atomicAdd(&s_offsets[e], 1);
      asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(perm + dst), "r"(i)
                   : "memory");
    }
  }
}

// CUDA-graph-safe per-device 1.25 MiB scratch workspace for split-K router.
float* sm70_u53_get_part_workspace(int device) {
  static float* s_buf[16] = {nullptr};
  static std::mutex s_mu;
  std::lock_guard<std::mutex> lock(s_mu);
  if (device < 0 || device >= 16) return nullptr;
  if (s_buf[device] != nullptr) return s_buf[device];
  const size_t alloc_bytes =
      static_cast<size_t>(kU53SplitK) * 64 * 512 * sizeof(float);
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&prev);
  float* ptr = nullptr;
  const cudaError_t err =
      cudaMalloc(reinterpret_cast<void**>(&ptr), alloc_bytes);
  cudaStreamCaptureMode restore = prev;
  cudaThreadExchangeStreamCaptureMode(&restore);
  if (err != cudaSuccess || ptr == nullptr) return nullptr;
  s_buf[device] = ptr;
  return ptr;
}
__device__ __forceinline__ void rsp_cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}
__device__ __forceinline__ uint4 rsp_ldcg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ float4 rsp_ldcg_f4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ void rsp_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ int rsp_atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}
__device__ __forceinline__ unsigned rsp_bitonic_step(unsigned val, int lane,
                                                     int j, bool asc) {
  const unsigned other = __shfl_xor_sync(0xffffffffu, val, j);
  const bool take_lo = ((lane & j) == 0) == asc;
  return take_lo ? min(val, other) : max(val, other);
}
__device__ __forceinline__ unsigned rsp_warp_sort32_desc(unsigned val,
                                                         int lane) {
  val = rsp_bitonic_step(val, lane, 1, (lane & 2) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 4) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 4) != 0);
  val = rsp_bitonic_step(val, lane, 4, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 8, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 4, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 16, false);
  val = rsp_bitonic_step(val, lane, 8, false);
  val = rsp_bitonic_step(val, lane, 4, false);
  val = rsp_bitonic_step(val, lane, 2, false);
  val = rsp_bitonic_step(val, lane, 1, false);
  return val;
}
__device__ __forceinline__ unsigned rsp_top8_bitonic_exact(unsigned k[8],
                                                           int lane,
                                                           float& largest) {
  unsigned m0 = max(max(max(k[0], k[1]), max(k[2], k[3])),
                    max(max(k[4], k[5]), max(k[6], k[7])));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (k[i] == m0) k[i] = 0u;
  }
  unsigned my_top = rsp_warp_sort32_desc(m0, lane);
  unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
  unsigned rem_max = max(max(max(k[0], k[1]), max(k[2], k[3])),
                         max(max(k[4], k[5]), max(k[6], k[7])));
  while (__any_sync(0xffffffffu, rem_max > thresh)) {
    const unsigned cand = (rem_max > thresh) ? rem_max : 0u;
    const unsigned winner = rsp_warp_max(cand);
    const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
    if (lane < 8 && winner > my_top) {
      my_top = (lane == 0 || winner <= prev) ? winner : prev;
    }
    thresh = __shfl_sync(0xffffffffu, my_top, 7);
    if (rem_max == winner) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (k[i] == winner) k[i] = 0u;
      }
      rem_max = max(max(max(k[0], k[1]), max(k[2], k[3])),
                    max(max(k[4], k[5]), max(k[6], k[7])));
    }
  }
  largest = rsp_unpack(__shfl_sync(0xffffffffu, my_top, 0));
  return my_top;
}

__device__ float g_rsp_router_part_fp16[2][8][256];
__device__ __align__(128) float4 g_rsp_r4_part[2][2][8][32];

// Fast 80-CTA 1-hop 8-slice sub-counter + knockout Top-8 kernel for Packed
// (!RowMajor) Qwen4 router + shared_up + plan (1 <= M <= 8, 100% bit-exact).
template <bool RowMajor>
__global__ __launch_bounds__(256, 4) void router_80cta_1hop_8slice_fast_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int* __restrict__ done_counter, int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = 4;
  constexpr int kInter = 128;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = 128;
  constexpr int kSplitGroups = 16;
  constexpr int kQuadGroups = 4;
  constexpr int kQuadK = 512;
  constexpr int kRQuadGroups = 32;

  __shared__ __align__(16) union {
    struct {
      float g[8][8][8];  // 2048 B
      float u[8][8][8];  // 2048 B (unused by Router CTAs 0..63)
    } gemm;
    struct {
      int offsets[256];  // 0..1023 B
      int ids[64];       // 1024..1279 B
      int warp_cnt[8];   // 1280..1311 B
      int warp_grp[8];   // 1312..1343 B
      int pad[176];      // 1344..2047 B
      int counts[256];   // 2048..3071 B (disjoint from g[8][8][8])
    } plan;
  } sm;
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_r = (r < m) ? r : 0;

  if (blockIdx.x < 64) {
    const int col_tile = blockIdx.x & 31;
    const int kh = blockIdx.x >> 5;
    const int g_begin = kh * 16 + warp * 2;
    const half* x_row = x + static_cast<size_t>(safe_r) * K + q_split * kQuadK;
    constexpr int kHiOff = RowMajor ? 8 : 256;
    constexpr int kGStride = RowMajor ? 16 : 512;
    const half* p0 =
        RowMajor
            ? (rw + (col_tile * 8 + r) * K + q_split * kQuadK + g_begin * 16)
            : (rw +
               (col_tile * kRQuadGroups * 64 + g_begin * 64 + q_split * 8 + r) *
                   8);
    const half* p1 = p0 + kGStride;

    float acc[8] = {};
    const uint4 lo0 = __ldcs(reinterpret_cast<const uint4*>(p0));
    const uint4 hi0 = __ldcs(reinterpret_cast<const uint4*>(p0 + kHiOff));
    const uint4 lo1 = __ldcs(reinterpret_cast<const uint4*>(p1));
    const uint4 hi1 = __ldcs(reinterpret_cast<const uint4*>(p1 + kHiOff));
    const uint4 a0 =
        __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16));
    const uint4 b0 =
        __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16 + 8));
    const uint4 a1 =
        __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16));
    const uint4 b1 =
        __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16 + 8));

    GDN_MMA(acc, a0.x, a0.y, lo0.x, lo0.y);
    GDN_MMA(acc, a0.z, a0.w, lo0.z, lo0.w);
    GDN_MMA(acc, b0.x, b0.y, hi0.x, hi0.y);
    GDN_MMA(acc, b0.z, b0.w, hi0.z, hi0.w);
    GDN_MMA(acc, a1.x, a1.y, lo1.x, lo1.y);
    GDN_MMA(acc, a1.z, a1.w, lo1.z, lo1.w);
    GDN_MMA(acc, b1.x, b1.y, hi1.x, hi1.y);
    GDN_MMA(acc, b1.z, b1.w, hi1.z, hi1.w);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float v = __fadd_rn(acc[i], __shfl_xor_sync(0xffffffffu, acc[i], 4));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
      if (q_split == 0) sm.gemm.g[warp][rr][cc] = v;
    }
    sm.plan.counts[tid] = 0;
    __syncthreads();

    if (tid < 32) {
      if (tid < 16) {
        const int rr = tid >> 1;
        const int lh = tid & 1;
        const int c4 = lh * 4;
        if (rr < m) {
          float s0 = sm.gemm.g[0][rr][c4 + 0];
          float s1 = sm.gemm.g[0][rr][c4 + 1];
          float s2 = sm.gemm.g[0][rr][c4 + 2];
          float s3 = sm.gemm.g[0][rr][c4 + 3];
#pragma unroll
          for (int k = 1; k < 8; ++k) {
            s0 = __fadd_rn(s0, sm.gemm.g[k][rr][c4 + 0]);
            s1 = __fadd_rn(s1, sm.gemm.g[k][rr][c4 + 1]);
            s2 = __fadd_rn(s2, sm.gemm.g[k][rr][c4 + 2]);
            s3 = __fadd_rn(s3, sm.gemm.g[k][rr][c4 + 3]);
          }
          asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(&g_rsp_r4_part[kh][lh][rr][col_tile]), "f"(s0),
                         "f"(s1), "f"(s2), "f"(s3)
                       : "memory");
        }
      }
      __syncwarp();
      if (tid == 0) {
        const int done = rsp_atom_add_acq_rel(done_counter, 1);
        int last = 0;
        if (done == 63) {
          *done_counter = 0;
          last = 1;
        }
        s_is_last = last;
      }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp < m) {
      const int row = warp;
      const int base_id = lane * 8;
      const float4 p0a = __ldcg(&g_rsp_r4_part[0][0][row][lane]);
      const float4 p1a = __ldcg(&g_rsp_r4_part[1][0][row][lane]);
      const float4 p0b = __ldcg(&g_rsp_r4_part[0][1][row][lane]);
      const float4 p1b = __ldcg(&g_rsp_r4_part[1][1][row][lane]);

      half h8[8] = {
          __float2half_rn(__fadd_rn(p0a.x, p1a.x)),
          __float2half_rn(__fadd_rn(p0a.y, p1a.y)),
          __float2half_rn(__fadd_rn(p0a.z, p1a.z)),
          __float2half_rn(__fadd_rn(p0a.w, p1a.w)),
          __float2half_rn(__fadd_rn(p0b.x, p1b.x)),
          __float2half_rn(__fadd_rn(p0b.y, p1b.y)),
          __float2half_rn(__fadd_rn(p0b.z, p1b.z)),
          __float2half_rn(__fadd_rn(p0b.w, p1b.w)),
      };
      *reinterpret_cast<uint4*>(router_out +
                                static_cast<size_t>(row) * ROUTER_N + base_id) =
          *reinterpret_cast<const uint4*>(h8);

      unsigned k[8];
      unsigned bad = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned bb = __half_as_ushort(h8[i]);
        if (((bb & 0x7fff) > 0x7c00) || (bb == 0x7c00)) bad = 0x80000000u;
        k[i] = rsp_key(h8[i], base_id + i);
      }

      const unsigned a0 = max(k[0], k[1]), b0 = min(k[0], k[1]);
      const unsigned a1 = max(k[2], k[3]), b1 = min(k[2], k[3]);
      const unsigned a2 = max(k[4], k[5]), b2 = min(k[4], k[5]);
      const unsigned a3 = max(k[6], k[7]), b3 = min(k[6], k[7]);
      const unsigned w0 = max(a0, a1);
      const unsigned r0_k = (a0 > a1) ? max(b0, a1) : max(b1, a0);
      const unsigned w1 = max(a2, a3);
      const unsigned r1_k = (a2 > a3) ? max(b2, a3) : max(b3, a2);
      const unsigned m0 = max(w0, w1) | bad;
      unsigned rem_max = (w0 > w1) ? max(r0_k, w1) : max(r1_k, w0);

      unsigned my_top = rsp_warp_sort32_desc(m0, lane);
      const unsigned top0 = __shfl_sync(0xffffffffu, my_top, 0);
      const bool row_invalid =
          ((top0 & 0x80000000u) != 0u) || ((top0 >> 9) == 0x03ffu);

      if (__builtin_expect(row_invalid, 0)) {
        if (lane < 8) {
          weights[row * 8 + lane] = 0.0f;
          const int ir = atomicAdd(&sm.plan.counts[lane], 1);
          sm.plan.ids[row * 8 + lane] = (ir << 8) | lane;
        }
      } else {
        unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
        while (__any_sync(0xffffffffu, rem_max > thresh)) {
          unsigned winner = (rem_max > thresh) ? rem_max : 0u;
#pragma unroll
          for (int d = 16; d; d >>= 1) {
            winner = max(winner, __shfl_xor_sync(0xffffffffu, winner, d));
          }
          const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
          if (lane < 8 && winner > my_top) {
            my_top = (lane == 0 || winner <= prev) ? winner : prev;
          }
          thresh = __shfl_sync(0xffffffffu, my_top, 7);
          if (rem_max == winner) {
            unsigned best = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (k[i] < winner && k[i] > best) best = k[i];
            }
            rem_max = best;
          }
        }
        const float largest = rsp_unpack(top0);
        float exponential = 0.0f;
        if (lane < 8) {
          const float scaled =
              (rsp_unpack(my_top) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        float den = exponential;
        den += __shfl_xor_sync(0xffffffffu, den, 1);
        den += __shfl_xor_sync(0xffffffffu, den, 2);
        den += __shfl_xor_sync(0xffffffffu, den, 4);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(den));
          const int expert_id = 511 - static_cast<int>(my_top & 511u);
          weights[row * 8 + lane] = norm_w;
          int ir = 0;
          if (expert_id >= 0 && expert_id < 256) {
            ir = atomicAdd(&sm.plan.counts[expert_id], 1);
          }
          sm.plan.ids[row * 8 + lane] = (ir << 8) | expert_id;
        }
      }
    }
    __syncthreads();

    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt, w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += nc;
        w_grp += ng;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    int p_cnt = 0, p_grp = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        p_cnt += sm.plan.warp_cnt[w];
        p_grp += sm.plan.warp_grp[w];
      }
    }
    const int base_cnt = p_cnt + w_cnt - cnt;
    const int base_grp = p_grp + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int packed_id = sm.plan.ids[tid];
      const int e = packed_id & 255;
      const int ir = packed_id >> 8;
      perm[sm.plan.offsets[e] + ir] = tid;
    }
  } else {
    const int su_idx = blockIdx.x - 64;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    const half* x_row = x + static_cast<size_t>(safe_r) * K;
    float acc_g[8] = {}, acc_u[8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
    const half* sw_g0 = sw + (tile * kGroups + g_begin) * 512 + col * 8;
    const half* sw_u0 =
        sw + ((tile + HALF_TILES) * kGroups + g_begin) * 512 + col * 8;

    uint4 lo_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0));
    uint4 hi_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 256));
    uint4 lo_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0));
    uint4 hi_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 256));
    uint4 lo_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512));
    uint4 hi_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512 + 256));
    uint4 lo_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512));
    uint4 hi_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512 + 256));

#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      uint4 lo_g2, hi_g2, lo_u2, hi_u2;
      if (kg + 2 < 4) {
        lo_g2 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512));
        hi_g2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512 + 256));
        lo_u2 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512));
        hi_u2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512 + 256));
      }
      const uint4 a =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16));
      const uint4 b = __ldg(
          reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16 + 8));
      GDN_MMA(acc_g, a.x, a.y, lo_g0.x, lo_g0.y);
      GDN_MMA(acc_g, a.z, a.w, lo_g0.z, lo_g0.w);
      GDN_MMA(acc_g, b.x, b.y, hi_g0.x, hi_g0.y);
      GDN_MMA(acc_g, b.z, b.w, hi_g0.z, hi_g0.w);
      GDN_MMA(acc_u, a.x, a.y, lo_u0.x, lo_u0.y);
      GDN_MMA(acc_u, a.z, a.w, lo_u0.z, lo_u0.w);
      GDN_MMA(acc_u, b.x, b.y, hi_u0.x, hi_u0.y);
      GDN_MMA(acc_u, b.z, b.w, hi_u0.z, hi_u0.w);
      if (kg + 1 < 4) {
        lo_g0 = lo_g1;
        hi_g0 = hi_g1;
        lo_u0 = lo_u1;
        hi_u0 = hi_u1;
        if (kg + 2 < 4) {
          lo_g1 = lo_g2;
          hi_g1 = hi_g2;
          lo_u1 = lo_u2;
          hi_u1 = hi_u2;
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float vg = __fadd_rn(acc_g[i], __shfl_xor_sync(0xffffffffu, acc_g[i], 4));
      vg = __fadd_rn(vg, __shfl_xor_sync(0xffffffffu, vg, 8));
      float vu = __fadd_rn(acc_u[i], __shfl_xor_sync(0xffffffffu, acc_u[i], 4));
      vu = __fadd_rn(vu, __shfl_xor_sync(0xffffffffu, vu, 8));
      if (q_split == 0) {
        sm.gemm.g[warp][rr][cc] = vg;
        sm.gemm.u[warp][rr][cc] = vu;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm.gemm.g[0][rr_t][cc_t], up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(__fdividef(value, __fadd_rn(1.f, __expf(-value))));
        shared_out[static_cast<size_t>(rr_t) * kInter + tile * 32 +
                   target_quad * 8 + cc_t] = __hmul(activated, up_h);
      }
    }
  }
}

// 80-SM saturated single-wave fused router (100% FP16, SplitK=2 -> 64 CTAs)
// + shared_up (100% FP16, 16 CTAs with 1-deep __ldcs prefetch) + Bitonic-Exact
// Top-8 softmax & 3-barrier route plan for H=2048, E=256, topk=8, 1 <= M <= 8.
template <bool RowMajor>
__global__
__launch_bounds__(256, 4) void router_shared_up_plan_e256_h2048_m8_80cta_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int* __restrict__ done_counter, int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = 4;
  constexpr int kInter = HALF_TILES * 32;  // 128
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = K / 16;                // 128
  constexpr int kSplitGroups = kGroups / 8;      // 16
  constexpr int kQuadGroups = kSplitGroups / 4;  // 4
  constexpr int kQuadK = K / 4;                  // 512
  constexpr int kRQuadGroups = kQuadK / 16;      // 32
  constexpr int kRouterCTAs = 64;

  __shared__ union {
    struct {
      float g[8][8][8];
      float u[8][8][8];
    } gemm;
    struct {
      int ids[64];
      int counts[256];
      int offsets[256];
    } plan;
  } sm;
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int base = lane & ~12;

  if (blockIdx.x < kRouterCTAs) {
    const int col_tile = blockIdx.x & 31;
    const int kh = blockIdx.x >> 5;
    const int g_begin = kh * 16 + warp * 2;
    const half* x_row =
        (r < m) ? (x + static_cast<size_t>(r) * K + q_split * kQuadK) : nullptr;
    float acc[8] = {};

    constexpr int kHiOff = RowMajor ? 8 : 32 * 8;
    const half* p0;
    const half* p1;
    if constexpr (RowMajor) {
      p0 = rw + (col_tile * 8 + r) * K + q_split * kQuadK + g_begin * 16;
      p1 = p0 + 16;
    } else {
      p0 = rw +
           (col_tile * kRQuadGroups * 64 + g_begin * 64 + q_split * 8 + r) * 8;
      p1 = p0 + 64 * 8;
    }
    // Preload both K-groups up front to fully overlap HBM2 latency with MMA.
    const uint4 lo0 = __ldcs(reinterpret_cast<const uint4*>(p0));
    const uint4 hi0 = __ldcs(reinterpret_cast<const uint4*>(p0 + kHiOff));
    const uint4 lo1 = __ldcs(reinterpret_cast<const uint4*>(p1));
    const uint4 hi1 = __ldcs(reinterpret_cast<const uint4*>(p1 + kHiOff));
    uint4 a0 = {}, b0 = {}, a1 = {}, b1 = {};
    if (x_row) {
      a0 = __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16));
      b0 = __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16 + 8));
      a1 = __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16));
      b1 =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16 + 8));
    }
    GDN_MMA(acc, a0.x, a0.y, lo0.x, lo0.y);
    GDN_MMA(acc, a0.z, a0.w, lo0.z, lo0.w);
    GDN_MMA(acc, b0.x, b0.y, hi0.x, hi0.y);
    GDN_MMA(acc, b0.z, b0.w, hi0.z, hi0.w);
    GDN_MMA(acc, a1.x, a1.y, lo1.x, lo1.y);
    GDN_MMA(acc, a1.z, a1.w, lo1.z, lo1.w);
    GDN_MMA(acc, b1.x, b1.y, hi1.x, hi1.y);
    GDN_MMA(acc, b1.z, b1.w, hi1.z, hi1.w);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float v = __shfl_sync(0xffffffffu, acc[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        v = __fadd_rn(v, __shfl_sync(0xffffffffu, acc[i], base | (s << 2)));
      }
      if (q_split == 0) sm.gemm.g[warp][rr][cc] = v;
    }
    __syncthreads();

    if (tid < 64) {
      const int rr = tid >> 3, cc = tid & 7;
      if (rr < m) {
        float sum = sm.gemm.g[0][rr][cc];
#pragma unroll
        for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, sm.gemm.g[k][rr][cc]);
        rsp_stcg_f32(&g_rsp_router_part_fp16[kh][rr][col_tile * 8 + cc], sum);
      }
      __threadfence();
    }
    __syncthreads();

    if (tid == 0) {
      const int done = rsp_atom_add_acq_rel(done_counter, 1);
      const int last = (done == kRouterCTAs - 1) ? 1 : 0;
      if (last) atomicExch(done_counter, 0);
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    sm.plan.counts[tid] = 0;
    __syncthreads();

    if (warp < m) {
      const int row = warp;
      const int base_id = lane * 8;
      const float4 p0a = rsp_ldcg_f4(&g_rsp_router_part_fp16[0][row][base_id]);
      const float4 p0b =
          rsp_ldcg_f4(&g_rsp_router_part_fp16[0][row][base_id + 4]);
      const float4 p1a = rsp_ldcg_f4(&g_rsp_router_part_fp16[1][row][base_id]);
      const float4 p1b =
          rsp_ldcg_f4(&g_rsp_router_part_fp16[1][row][base_id + 4]);
      half h8[8];
      h8[0] = __float2half_rn(__fadd_rn(p0a.x, p1a.x));
      h8[1] = __float2half_rn(__fadd_rn(p0a.y, p1a.y));
      h8[2] = __float2half_rn(__fadd_rn(p0a.z, p1a.z));
      h8[3] = __float2half_rn(__fadd_rn(p0a.w, p1a.w));
      h8[4] = __float2half_rn(__fadd_rn(p0b.x, p1b.x));
      h8[5] = __float2half_rn(__fadd_rn(p0b.y, p1b.y));
      h8[6] = __float2half_rn(__fadd_rn(p0b.z, p1b.z));
      h8[7] = __float2half_rn(__fadd_rn(p0b.w, p1b.w));
      *reinterpret_cast<uint4*>(router_out +
                                static_cast<size_t>(row) * ROUTER_N + base_id) =
          *reinterpret_cast<const uint4*>(h8);

      unsigned keys[8];
      bool invalid = false, finite_max = false;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half hh = h8[i];
        const unsigned bb = __half_as_ushort(hh);
        invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
        finite_max |= bb != 0xfc00;
        keys[i] = rsp_key(hh, base_id + i);
      }
      const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                               !__any_sync(0xffffffffu, finite_max);
      if (row_invalid) {
        if (lane < 8) {
          weights[row * 8 + lane] = 0.0f;
          sm.plan.ids[row * 8 + lane] = lane;
          atomicAdd(&sm.plan.counts[lane], 1);
        }
      } else {
        float largest = 0.0f;
        const unsigned own_winner = rsp_top8_bitonic_exact(keys, lane, largest);
        float exponential = 0.0f;
        if (lane < 8) {
          const float scaled =
              (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        const float e_even =
            __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
        const float e_odd =
            __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
        const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
        float denominator = rsp_warp_sum(pair_sum);
        denominator = __shfl_sync(0xffffffffu, denominator, 0);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(denominator));
          const int expert_id = 511 - static_cast<int>(own_winner & 511u);
          weights[row * 8 + lane] = norm_w;
          sm.plan.ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&sm.plan.counts[expert_id], 1);
        }
      }
    }
    __syncthreads();

    // 3-barrier route plan (no serial warp==0 scan barrier).
    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt;
    int w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += nc;
        w_grp += ng;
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

    int p_cnt = 0, p_grp = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        p_cnt += s_warp_cnt[w];
        p_grp += s_warp_grp[w];
      }
    }
    const int base_cnt = p_cnt + w_cnt - cnt;
    const int base_grp = p_grp + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int e = sm.plan.ids[tid];
      if (e >= 0 && e < 256) {
        const int dst = atomicAdd(&sm.plan.offsets[e], 1);
        perm[dst] = tid;
      }
    }
  } else {
    // 16 shared_up CTAs with 1-deep __ldcs software prefetch (bit-exact FP16).
    const int su_idx = blockIdx.x - kRouterCTAs;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    const half* x_row = (r < m) ? (x + static_cast<size_t>(r) * K) : nullptr;
    float acc_g[8] = {};
    float acc_u[8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
    auto sw_g = [&](int g) {
      return sw + (tile * kGroups + g) * 512 + col * 8;
    };
    auto sw_u = [&](int g) {
      return sw + ((tile + HALF_TILES) * kGroups + g) * 512 + col * 8;
    };

    uint4 lo_g = __ldcs(reinterpret_cast<const uint4*>(sw_g(g_begin)));
    uint4 hi_g = __ldcs(reinterpret_cast<const uint4*>(sw_g(g_begin) + 256));
    uint4 lo_u = __ldcs(reinterpret_cast<const uint4*>(sw_u(g_begin)));
    uint4 hi_u = __ldcs(reinterpret_cast<const uint4*>(sw_u(g_begin) + 256));
#pragma unroll
    for (int kg = 0; kg < kQuadGroups; ++kg) {
      uint4 n_lo_g = {}, n_hi_g = {}, n_lo_u = {}, n_hi_u = {};
      if (kg + 1 < kQuadGroups) {
        const int gn = g_begin + kg + 1;
        n_lo_g = __ldcs(reinterpret_cast<const uint4*>(sw_g(gn)));
        n_hi_g = __ldcs(reinterpret_cast<const uint4*>(sw_g(gn) + 256));
        n_lo_u = __ldcs(reinterpret_cast<const uint4*>(sw_u(gn)));
        n_hi_u = __ldcs(reinterpret_cast<const uint4*>(sw_u(gn) + 256));
      }
      uint4 a = {}, b = {};
      if (x_row) {
        const half* input = x_row + (g_begin + kg) * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc_g, a.x, a.y, lo_g.x, lo_g.y);
      GDN_MMA(acc_g, a.z, a.w, lo_g.z, lo_g.w);
      GDN_MMA(acc_g, b.x, b.y, hi_g.x, hi_g.y);
      GDN_MMA(acc_g, b.z, b.w, hi_g.z, hi_g.w);
      GDN_MMA(acc_u, a.x, a.y, lo_u.x, lo_u.y);
      GDN_MMA(acc_u, a.z, a.w, lo_u.z, lo_u.w);
      GDN_MMA(acc_u, b.x, b.y, hi_u.x, hi_u.y);
      GDN_MMA(acc_u, b.z, b.w, hi_u.z, hi_u.w);
      lo_g = n_lo_g;
      hi_g = n_hi_g;
      lo_u = n_lo_u;
      hi_u = n_hi_u;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float vg = __shfl_sync(0xffffffffu, acc_g[i], base);
      float vu = __shfl_sync(0xffffffffu, acc_u[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        vg = __fadd_rn(vg, __shfl_sync(0xffffffffu, acc_g[i], base | (s << 2)));
        vu = __fadd_rn(vu, __shfl_sync(0xffffffffu, acc_u[i], base | (s << 2)));
      }
      if (q_split == 0) {
        sm.gemm.g[warp][rr][cc] = vg;
        sm.gemm.u[warp][rr][cc] = vu;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm.gemm.g[0][rr_t][cc_t];
        float up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
        shared_out[static_cast<size_t>(rr_t) * kInter + tile * 32 +
                   target_quad * 8 + cc_t] = __hmul(activated, up_h);
      }
    }
  }
}

// Single-launch fused router [M, 256] + shared_up [M, 128] + E=256 K=8
// Top-8 softmax & O(1) skinny route planning for H=2048, 1 <= M <= 64.
// CTAs 0..31 (x rb) compute router logits in parallel with CTAs 32..47 (x rb)
// computing shared_up; the last router CTA immediately executes select+plan
// from L2-hot router_out overlapped with shared_up, eliminating the standalone
// select_and_plan launch and grid-drain latency across all 40 MoE layers.
template <bool RowMajor, int Groups>
__global__
__launch_bounds__(256, Groups >= 4 ? 2 : 4) void router_shared_up_plan_e256_h2048_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int* __restrict__ done_counter, int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = 4;
  constexpr int kInter = HALF_TILES * 32;  // 128
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = K / 16;                 // 128
  constexpr int kSplitGroups = kGroups / 8;       // 16
  constexpr int kQuadGroups = kSplitGroups / 4;   // 4
  constexpr int kQuadK = K / 4;                   // 512
  constexpr int kRQuadGroups = kQuadK / 16;       // 32
  constexpr int kRWarpGroups = kRQuadGroups / 8;  // 4

  __shared__ union {
    struct {
      float g[8][8][8];
      float u[8][8][8];
    } gemm;
    struct {
      int ids[512];
      int counts[256];
      int offsets[256];
    } plan;
  } sm;
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = blockIdx.y * (Groups * 8);
  const int base = lane & ~12;

  if (blockIdx.x < 32) {
    const int col_tile = blockIdx.x;
    float acc[Groups][8] = {};
    const int g_begin = warp * kRWarpGroups;
#pragma unroll
    for (int kg = 0; kg < kRWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const half* rweights;
      if constexpr (RowMajor)
        rweights = rw + (col_tile * 8 + r) * K + q_split * kQuadK + g * 16;
      else
        rweights =
            rw + (col_tile * kRQuadGroups * 64 + g * 64 + q_split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(rweights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(rweights + (RowMajor ? 8 : 32 * 8)));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_base + p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          const half* input =
              x + static_cast<size_t>(row) * K + q_split * kQuadK + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int gm = min(8, m - (row_base + p * 8));
      if (gm <= 0) break;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float value = __shfl_sync(0xffffffffu, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffffu, acc[p][i], base | (s << 2)));
        }
        if (q_split == 0) sm.gemm.g[warp][rr][cc] = value;
      }
      __syncthreads();
      if (tid < 64) {
        const int rr = tid >> 3, cc = tid & 7;
        if (rr < gm) {
          float sum = sm.gemm.g[0][rr][cc];
#pragma unroll
          for (int k = 1; k < 8; ++k)
            sum = __fadd_rn(sum, sm.gemm.g[k][rr][cc]);
          router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                     col_tile * 8 + cc] = __float2half_rn(sum);
        }
      }
      if (p + 1 < Groups) __syncthreads();
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const int total_router_ctas = 32 * gridDim.y;
      const int done = atomicAdd(done_counter, 1);
      const int last = (done == total_router_ctas - 1) ? 1 : 0;
      if (last) *done_counter = 0;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last router CTA: execute bit-exact E=256 K=8 selection + O(1) plan from
    // L2-coherent router_out (ld.global.cg bypasses Volta non-coherent L1).
    sm.plan.counts[tid] = 0;
    __syncthreads();

    for (int row = warp; row < m; row += 8) {
      const int base_id = lane * 8;
      const uint4 raw8 = rsp_ldcg_u4(
          router_out + static_cast<size_t>(row) * ROUTER_N + base_id);
      const half* h8 = reinterpret_cast<const half*>(&raw8);
      unsigned ka[4], kb[4];
      bool invalid = false, finite_max = false;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half ha = h8[i];
        const unsigned ba = __half_as_ushort(ha);
        invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
        finite_max |= ba != 0xfc00;
        ka[i] = rsp_key(ha, base_id + i);
        const half hb = h8[i + 4];
        const unsigned bb = __half_as_ushort(hb);
        invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
        finite_max |= bb != 0xfc00;
        kb[i] = rsp_key(hb, base_id + i + 4);
      }
      const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                               !__any_sync(0xffffffffu, finite_max);
      if (row_invalid) {
        if (lane < 8) {
          weights[row * 8 + lane] = 0.0f;
          sm.plan.ids[row * 8 + lane] = lane;
          atomicAdd(&sm.plan.counts[lane], 1);
        }
      } else {
        rsp_cswap_desc(ka[0], ka[1]);
        rsp_cswap_desc(ka[2], ka[3]);
        rsp_cswap_desc(ka[0], ka[2]);
        rsp_cswap_desc(ka[1], ka[3]);
        rsp_cswap_desc(ka[1], ka[2]);
        rsp_cswap_desc(kb[0], kb[1]);
        rsp_cswap_desc(kb[2], kb[3]);
        rsp_cswap_desc(kb[0], kb[2]);
        rsp_cswap_desc(kb[1], kb[3]);
        rsp_cswap_desc(kb[1], kb[2]);

        unsigned own_winner = 0u;
        float largest = 0.0f;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
          const unsigned head = (ka[0] >= kb[0]) ? ka[0] : kb[0];
          const unsigned winner = rsp_warp_max(head);
          if (rank == 0) largest = rsp_unpack(winner);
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
              (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        const float e_even =
            __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
        const float e_odd =
            __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
        const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
        float denominator = rsp_warp_sum(pair_sum);
        denominator = __shfl_sync(0xffffffffu, denominator, 0);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(denominator));
          const int expert_id = 511 - static_cast<int>(own_winner & 511u);
          weights[row * 8 + lane] = norm_w;
          sm.plan.ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&sm.plan.counts[expert_id], 1);
        }
      }
    }

    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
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
    for (int s = tid; s < num_slots; s += 256) {
      gids[s] = 0;
      goff[s] = num_slots;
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
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    for (int s = tid; s < num_slots; s += 256) {
      const int e = sm.plan.ids[s];
      const int pos = atomicAdd(&sm.plan.offsets[e], 1);
      perm[pos] = s;
    }
  } else {
    const int su_idx = blockIdx.x - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    float acc_g[Groups][8] = {};
    float acc_u[Groups][8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
#pragma unroll
    for (int kg = 0; kg < kQuadGroups; ++kg) {
      const int g = g_begin + kg;
      const int off_g = (tile * kGroups + g) * 512 + col * 8;
      const int off_u = ((tile + HALF_TILES) * kGroups + g) * 512 + col * 8;
      const uint4 lo_g = __ldcs(reinterpret_cast<const uint4*>(sw + off_g));
      const uint4 hi_g =
          __ldcs(reinterpret_cast<const uint4*>(sw + off_g + 256));
      const uint4 lo_u = __ldcs(reinterpret_cast<const uint4*>(sw + off_u));
      const uint4 hi_u =
          __ldcs(reinterpret_cast<const uint4*>(sw + off_u + 256));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_base + p * 8 + r;
        uint4 a = {}, b = {};
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc_g[p], a.x, a.y, lo_g.x, lo_g.y);
        GDN_MMA(acc_g[p], a.z, a.w, lo_g.z, lo_g.w);
        GDN_MMA(acc_g[p], b.x, b.y, hi_g.x, hi_g.y);
        GDN_MMA(acc_g[p], b.z, b.w, hi_g.z, hi_g.w);
        GDN_MMA(acc_u[p], a.x, a.y, lo_u.x, lo_u.y);
        GDN_MMA(acc_u[p], a.z, a.w, lo_u.z, lo_u.w);
        GDN_MMA(acc_u[p], b.x, b.y, hi_u.x, hi_u.y);
        GDN_MMA(acc_u[p], b.z, b.w, hi_u.z, hi_u.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int gm = min(8, m - (row_base + p * 8));
      if (gm <= 0) break;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float vg = __shfl_sync(0xffffffffu, acc_g[p][i], base);
        float vu = __shfl_sync(0xffffffffu, acc_u[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          vg = __fadd_rn(
              vg, __shfl_sync(0xffffffffu, acc_g[p][i], base | (s << 2)));
          vu = __fadd_rn(
              vu, __shfl_sync(0xffffffffu, acc_u[p][i], base | (s << 2)));
        }
        if (q_split == 0) {
          sm.gemm.g[warp][rr][cc] = vg;
          sm.gemm.u[warp][rr][cc] = vu;
        }
      }
      __syncthreads();
      if (tid < 64) {
        const int rr_t = tid >> 3, cc_t = tid & 7;
        if (rr_t < gm) {
          float gate = sm.gemm.g[0][rr_t][cc_t];
          float up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
          for (int s = 1; s < 8; ++s) {
            gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
            up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
          }
          const half gate_h = __float2half_rn(gate);
          const half up_h = __float2half_rn(up);
          const float value = __half2float(gate_h);
          const half activated =
              __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
          shared_out[static_cast<size_t>(row_base + p * 8 + rr_t) * kInter +
                     tile * 32 + target_quad * 8 + cc_t] =
              __hmul(activated, up_h);
        }
      }
      if (p + 1 < Groups) __syncthreads();
    }
  }
}

__device__ __forceinline__ void rsp_int8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  unsigned p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  unsigned p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  unsigned p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
}

// 80-SM saturated fused router (100% FP16, SplitKRouter=1 or 2 -> 32 or 64
// CTAs)
// + K=128 signed-INT8 shared_up (16 CTAs, 32 KB/CTA, zero inner-loop scale)
// + select_and_plan for H=2048, E=256, topk=8, 1 <= M <= 8.
template <bool RowMajor, int SplitKRouter>
__global__
__launch_bounds__(256, 4) void router_shared_up_plan_e256_h2048_q8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const uint8_t* __restrict__ sw_q8, const half* __restrict__ sw_sc,
    float* __restrict__ router_part, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int* __restrict__ done_counter, int m) {
  constexpr int K = 2048;
  constexpr int kInter = 128;
  constexpr int ROUTER_N = 256;
  constexpr int kQuadK = K / 4;              // 512
  constexpr int kRQuadGroups = kQuadK / 16;  // 32
  constexpr int kRWarpGroups = kRQuadGroups / (8 * SplitKRouter);
  constexpr int kRouterCTAs = 32 * SplitKRouter;

  __shared__ struct {
    float g[8][8][8];
    float u[8][8][8];
  } sm_gemm;
  __shared__ struct {
    int ids[64];
    int counts[256];
    int offsets[256];
  } sm_plan;
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int base = lane & ~12;

  if (blockIdx.x < kRouterCTAs) {
    sm_plan.counts[tid] = 0;
    const int col_tile = blockIdx.x & 31;
    const int kh = (SplitKRouter == 2) ? (blockIdx.x >> 5) : 0;
    float acc[8] = {};
    const int g_begin =
        kh * (kRQuadGroups / SplitKRouter) + warp * kRWarpGroups;
    const half* x_row =
        (r < m) ? (x + static_cast<size_t>(r) * K + q_split * kQuadK) : nullptr;
#pragma unroll
    for (int kg = 0; kg < kRWarpGroups; ++kg) {
      const int g = g_begin + kg;
      const half* rweights;
      if constexpr (RowMajor)
        rweights = rw + (col_tile * 8 + r) * K + q_split * kQuadK + g * 16;
      else
        rweights =
            rw + (col_tile * kRQuadGroups * 64 + g * 64 + q_split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(rweights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(rweights + (RowMajor ? 8 : 32 * 8)));
      uint4 a = {}, b = {};
      if (x_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float value = __shfl_sync(0xffffffffu, acc[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value =
            __fadd_rn(value, __shfl_sync(0xffffffffu, acc[i], base | (s << 2)));
      }
      if (q_split == 0) sm_gemm.g[warp][rr][cc] = value;
    }
    __syncthreads();
    if (tid < 64) {
      const int rr = tid >> 3, cc = tid & 7;
      if (rr < m) {
        float sum = sm_gemm.g[0][rr][cc];
#pragma unroll
        for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, sm_gemm.g[k][rr][cc]);
        if constexpr (SplitKRouter == 2) {
          asm volatile(
              "st.global.cg.f32 [%0], %1;"
              :
              : "l"(router_part + (kh * 8 + rr) * ROUTER_N + col_tile * 8 + cc),
                "f"(sum)
              : "memory");
        } else {
          const half h = __float2half_rn(sum);
          const uint16_t raw = __half_as_ushort(h);
          asm volatile("st.global.cg.u16 [%0], %1;"
                       :
                       : "l"(router_out + static_cast<size_t>(rr) * ROUTER_N +
                             col_tile * 8 + cc),
                         "h"(raw)
                       : "memory");
        }
      }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int done = atomicAdd(done_counter, 1);
      const int last = (done == kRouterCTAs - 1) ? 1 : 0;
      if (last) *done_counter = 0;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int row = warp; row < m; row += 8) {
      const int base_id = lane * 8;
      half h8[8];
      if constexpr (SplitKRouter == 2) {
        const float4 p0a = rsp_ldcg_f4(router_part + row * ROUTER_N + base_id);
        const float4 p0b =
            rsp_ldcg_f4(router_part + row * ROUTER_N + base_id + 4);
        const float4 p1a =
            rsp_ldcg_f4(router_part + (8 + row) * ROUTER_N + base_id);
        const float4 p1b =
            rsp_ldcg_f4(router_part + (8 + row) * ROUTER_N + base_id + 4);
        h8[0] = __float2half_rn(__fadd_rn(p0a.x, p1a.x));
        h8[1] = __float2half_rn(__fadd_rn(p0a.y, p1a.y));
        h8[2] = __float2half_rn(__fadd_rn(p0a.z, p1a.z));
        h8[3] = __float2half_rn(__fadd_rn(p0a.w, p1a.w));
        h8[4] = __float2half_rn(__fadd_rn(p0b.x, p1b.x));
        h8[5] = __float2half_rn(__fadd_rn(p0b.y, p1b.y));
        h8[6] = __float2half_rn(__fadd_rn(p0b.z, p1b.z));
        h8[7] = __float2half_rn(__fadd_rn(p0b.w, p1b.w));
        if (router_out != nullptr) {
          *reinterpret_cast<uint4*>(
              router_out + static_cast<size_t>(row) * ROUTER_N + base_id) =
              *reinterpret_cast<const uint4*>(h8);
        }
      } else {
        const uint4 raw8 = rsp_ldcg_u4(
            router_out + static_cast<size_t>(row) * ROUTER_N + base_id);
        *reinterpret_cast<uint4*>(h8) = raw8;
      }
      unsigned ka[4], kb[4];
      bool invalid = false, finite_max = false;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half ha = h8[i];
        const unsigned ba = __half_as_ushort(ha);
        invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
        finite_max |= ba != 0xfc00;
        ka[i] = rsp_key(ha, base_id + i);
        const half hb = h8[i + 4];
        const unsigned bb = __half_as_ushort(hb);
        invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
        finite_max |= bb != 0xfc00;
        kb[i] = rsp_key(hb, base_id + i + 4);
      }
      const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                               !__any_sync(0xffffffffu, finite_max);
      if (row_invalid) {
        if (lane < 8) {
          weights[row * 8 + lane] = 0.0f;
          sm_plan.ids[row * 8 + lane] = lane;
          atomicAdd(&sm_plan.counts[lane], 1);
        }
      } else {
        rsp_cswap_desc(ka[0], ka[1]);
        rsp_cswap_desc(ka[2], ka[3]);
        rsp_cswap_desc(ka[0], ka[2]);
        rsp_cswap_desc(ka[1], ka[3]);
        rsp_cswap_desc(ka[1], ka[2]);
        rsp_cswap_desc(kb[0], kb[1]);
        rsp_cswap_desc(kb[2], kb[3]);
        rsp_cswap_desc(kb[0], kb[2]);
        rsp_cswap_desc(kb[1], kb[3]);
        rsp_cswap_desc(kb[1], kb[2]);

        unsigned own_winner = 0u;
        float largest = 0.0f;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
          const unsigned head = (ka[0] >= kb[0]) ? ka[0] : kb[0];
          const unsigned winner = rsp_warp_max(head);
          if (rank == 0) largest = rsp_unpack(winner);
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
              (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        const float e_even =
            __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
        const float e_odd =
            __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
        const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
        float denominator = rsp_warp_sum(pair_sum);
        denominator = __shfl_sync(0xffffffffu, denominator, 0);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(denominator));
          const int expert_id = 511 - static_cast<int>(own_winner & 511u);
          weights[row * 8 + lane] = norm_w;
          sm_plan.ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&sm_plan.counts[expert_id], 1);
        }
      }
    }

    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = sm_plan.counts[tid];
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
    sm_plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int e = sm_plan.ids[tid];
      const int pos = atomicAdd(&sm_plan.offsets[e], 1);
      perm[pos] = tid;
    }
  } else {
    // 16 CTAs of K=128 signed-INT8 shared_up (32 KB/CTA, 100% coalesced uint4,
    // zero inner-loop scale multiplies).
    const int su_idx = blockIdx.x - kRouterCTAs;
    const uint4* sw_base = reinterpret_cast<const uint4*>(sw_q8) +
                           (su_idx * 8 + warp) * 4 * 64 + lane;
    const half* x_row = (r < m) ? (x + static_cast<size_t>(r) * K) : nullptr;
    const int g_begin = warp * 16 + q_split * 4;
    float acc_g[8] = {};
    float acc_u[8] = {};
    uint4 qg_cur = __ldcs(sw_base);
    uint4 qu_cur = __ldcs(sw_base + 32);
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      uint4 qg_nxt = {}, qu_nxt = {};
      if (kg < 3) {
        qg_nxt = __ldcs(sw_base + (kg + 1) * 64);
        qu_nxt = __ldcs(sw_base + (kg + 1) * 64 + 32);
      }
      const int g = g_begin + kg;
      uint4 a = {}, b = {};
      if (x_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      half2 bw[8];
      rsp_int8x8_to_half2x4(make_uint2(qg_cur.x, qg_cur.y), bw + 0);
      rsp_int8x8_to_half2x4(make_uint2(qg_cur.z, qg_cur.w), bw + 4);
      const unsigned* Bg = reinterpret_cast<const unsigned*>(bw);
      GDN_MMA(acc_g, a.x, a.y, Bg[0], Bg[1]);
      GDN_MMA(acc_g, a.z, a.w, Bg[2], Bg[3]);
      GDN_MMA(acc_g, b.x, b.y, Bg[4], Bg[5]);
      GDN_MMA(acc_g, b.z, b.w, Bg[6], Bg[7]);
      rsp_int8x8_to_half2x4(make_uint2(qu_cur.x, qu_cur.y), bw + 0);
      rsp_int8x8_to_half2x4(make_uint2(qu_cur.z, qu_cur.w), bw + 4);
      const unsigned* Bu = reinterpret_cast<const unsigned*>(bw);
      GDN_MMA(acc_u, a.x, a.y, Bu[0], Bu[1]);
      GDN_MMA(acc_u, a.z, a.w, Bu[2], Bu[3]);
      GDN_MMA(acc_u, b.x, b.y, Bu[4], Bu[5]);
      GDN_MMA(acc_u, b.z, b.w, Bu[6], Bu[7]);
      if (kg < 3) {
        qg_cur = qg_nxt;
        qu_cur = qu_nxt;
      }
    }
    const half* sc_kb0_g = sw_sc + ((su_idx * 16 + warp * 2) * 2 + 0) * 8;
    const half* sc_kb0_u = sw_sc + ((su_idx * 16 + warp * 2) * 2 + 1) * 8;
    const half* sc_kb1_g = sw_sc + ((su_idx * 16 + warp * 2 + 1) * 2 + 0) * 8;
    const half* sc_kb1_u = sw_sc + ((su_idx * 16 + warp * 2 + 1) * 2 + 1) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      const float vg0 = __fadd_rn(__shfl_sync(0xffffffffu, acc_g[i], base),
                                  __shfl_sync(0xffffffffu, acc_g[i], base | 4));
      const float vg1 =
          __fadd_rn(__shfl_sync(0xffffffffu, acc_g[i], base | 8),
                    __shfl_sync(0xffffffffu, acc_g[i], base | 12));
      const float vu0 = __fadd_rn(__shfl_sync(0xffffffffu, acc_u[i], base),
                                  __shfl_sync(0xffffffffu, acc_u[i], base | 4));
      const float vu1 =
          __fadd_rn(__shfl_sync(0xffffffffu, acc_u[i], base | 8),
                    __shfl_sync(0xffffffffu, acc_u[i], base | 12));
      if (q_split == 0) {
        sm_gemm.g[warp][rr][cc] =
            fmaf(vg1, __half2float(__ldg(sc_kb1_g + cc)),
                 vg0 * __half2float(__ldg(sc_kb0_g + cc)));
        sm_gemm.u[warp][rr][cc] =
            fmaf(vu1, __half2float(__ldg(sc_kb1_u + cc)),
                 vu0 * __half2float(__ldg(sc_kb0_u + cc)));
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm_gemm.g[0][rr_t][cc_t];
        float up = sm_gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm_gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm_gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(__fdividef(value, __fadd_rn(1.f, __expf(-value))));
        shared_out[static_cast<size_t>(rr_t) * kInter + su_idx * 8 + cc_t] =
            __hmul(activated, up_h);
      }
    }
  }
}

template <int H = 2560>
__global__ __launch_bounds__(H / 8) void shared_gate_mul_kernel(
    const half* __restrict__ logits, const half* __restrict__ source,
    half* __restrict__ out) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ half s_factor;
  if (tid == 0) {
    const float value = __half2float(__ldg(logits + row));
    s_factor = __float2half_rn(1.f / __fadd_rn(1.f, expf(-value)));
  }
  __syncthreads();
  const size_t off = static_cast<size_t>(row) * H + tid * 8;
  if ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(out)) %
          16 ==
      0) {
    const half2 f2 = __half2half2(s_factor);
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(source + off));
    uint4 dv;
    const half2* sh = reinterpret_cast<const half2*>(&sv);
    half2* dh = reinterpret_cast<half2*>(&dv);
#pragma unroll
    for (int i = 0; i < 4; ++i) dh[i] = __hmul2(sh[i], f2);
    *reinterpret_cast<uint4*>(out + off) = dv;
  } else {
    const half f = s_factor;
#pragma unroll
    for (int j = 0; j < 8; ++j) out[off + j] = __hmul(source[off + j], f);
  }
}

__device__ __forceinline__ float warp_sum_down(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
  return val;
}

template <int H = 2560>
__global__ __launch_bounds__(H / 8) void shared_gate_dot_mul_kernel(
    half* __restrict__ inout, const half* __restrict__ x,
    const half* __restrict__ gate_w) {
  constexpr int kWarps = H / 256;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t off = static_cast<size_t>(row) * H + tid * 8;
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + off));
  const uint4 gw = __ldg(reinterpret_cast<const uint4*>(gate_w + tid * 8));
  const half* xh = reinterpret_cast<const half*>(&xv);
  const half* wh = reinterpret_cast<const half*>(&gw);
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), sum);
  }
  sum = warp_sum_down(sum);
  __shared__ float s_warp[kWarps];
  __shared__ half s_factor;
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float tot = s_warp[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) tot = __fadd_rn(tot, s_warp[w]);
    const float value = __half2float(__float2half_rn(tot));
    s_factor = __float2half_rn(1.f / __fadd_rn(1.f, expf(-value)));
  }
  __syncthreads();
  const half2 f2 = __half2half2(s_factor);
  const uint4 sv = *reinterpret_cast<const uint4*>(inout + off);
  uint4 dv;
  const half2* sh = reinterpret_cast<const half2*>(&sv);
  half2* dh = reinterpret_cast<half2*>(&dv);
#pragma unroll
  for (int i = 0; i < 4; ++i) dh[i] = __hmul2(sh[i], f2);
  *reinterpret_cast<uint4*>(inout + off) = dv;
}

template <int K_DOWN, int H = 2560>
__global__ __launch_bounds__(128, 4) void shared_down_gated_m1_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out) {
  constexpr int kItems = H / 128;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  float gsum = 0.0f;
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int idx = tid + item * 128;
    gsum =
        __fmaf_rn(__half2float(hidden_x[idx]), __half2float(gate_w[idx]), gsum);
  }
  gsum = warp_sum_down(gsum);
  __shared__ float gate_partials[4];
  __shared__ half shared_gate;
  __shared__ float act_s[K_DOWN];
  if (lane == 0) gate_partials[warp] = gsum;
  for (int k = tid; k < K_DOWN; k += 128) act_s[k] = __half2float(act_out[k]);
  __syncthreads();
  if (tid == 0) {
    const float tot =
        __fadd_rn(__fadd_rn(__fadd_rn(gate_partials[0], gate_partials[1]),
                            gate_partials[2]),
                  gate_partials[3]);
    const float rounded = __half2float(__float2half_rn(tot));
    shared_gate = __float2half_rn(1.0f / (1.0f + __expf(-rounded)));
  }
  __syncthreads();
  const int sub = tid & 3;
  const int r_local = tid >> 2;
  const int col = blockIdx.x * 32 + r_local;
  const half* wrow = down_w + static_cast<size_t>(col) * K_DOWN;
  constexpr int kVecPerSub = K_DOWN / 32;
  float acc = 0.0f;
#pragma unroll
  for (int v = 0; v < kVecPerSub; ++v) {
    const int k = (v * 4 + sub) * 8;
    const uint4 wv = *reinterpret_cast<const uint4*>(wrow + k);
    const half* wh = reinterpret_cast<const half*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc = __fmaf_rn(act_s[k + j], __half2float(wh[j]), acc);
  }
  acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2));
  acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1));
  if (sub == 0) out[col] = __hmul(__float2half_rn(acc), shared_gate);
}

// Specialized 4-warp (128-thread) shared down+gate kernel for H=2048,
// K_DOWN=128, tiled over 8-row blocks via blockIdx.y: (64, ceil(m/8)) CTAs.
template <bool AddZeroF32 = false>
__global__ __launch_bounds__(128, 6) void shared_down_gated_k128_m8_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out, float* __restrict__ routed_f32, int m) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int col_base = blockIdx.x * 32;
  const int row_base = blockIdx.y * 8;
  const int gm = min(8, m - row_base);

  __shared__ half gate_s[8];
  __shared__ __align__(16) half act_s[8][128 + 8];
  __shared__ float red[3][8][32];

  for (int rr = warp; rr < gm; rr += 4) {
    const half* xrow = hidden_x + static_cast<size_t>(row_base + rr) * 2048;
    float gsum = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint4 gw =
          __ldg(reinterpret_cast<const uint4*>(gate_w + (s * 32 + lane) * 8));
      const uint4 xv =
          __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
      const half* xh = reinterpret_cast<const half*>(&xv);
      const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
    }
    gsum = warp_sum_down(gsum);
    if (lane == 0) {
      const float rounded = __half2float(__float2half_rn(gsum));
      gate_s[rr] = __float2half_rn(1.0f / (1.0f + __expf(-rounded)));
    }
  }

  for (int idx = tid * 8; idx < gm * 128; idx += 128 * 8) {
    const int rr = idx / 128, kk = idx % 128;
    *reinterpret_cast<uint4*>(&act_s[rr][kk]) =
        __ldg(reinterpret_cast<const uint4*>(
            act_out + static_cast<size_t>(row_base + rr) * 128 + kk));
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = col_base + quad * 8 + r;
  const half* wrow = down_w + static_cast<size_t>(col) * 128;
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int g = warp * 2 + s;
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(wrow + g * 16));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (r < gm) {
      a = *reinterpret_cast<const uint4*>(&act_s[r][g * 16]);
      b = *reinterpret_cast<const uint4*>(&act_s[r][g * 16 + 8]);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp - 1][i][lane] = acc[i];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (rr < gm) {
        float sum = acc[i];
#pragma unroll
        for (int w = 0; w < 3; ++w) sum = __fadd_rn(sum, red[w][i][lane]);
        const size_t oidx =
            static_cast<size_t>(row_base + rr) * 2048 + col_base + cc;
        const half shared_val = __hmul(__float2half_rn(sum), gate_s[rr]);
        if constexpr (AddZeroF32) {
          const float routed = routed_f32[oidx];
          routed_f32[oidx] = 0.0f;
          out[oidx] = __hadd(shared_val, __float2half_rn(routed));
        } else {
          out[oidx] = shared_val;
        }
      }
    }
  }
}

// Specialized 5-warp (160-thread) shared down+gate kernel for K_DOWN=160,
// m <= 8: computes all up to 5 rows of gate_w . hidden_x in parallel (1 pass
// at M=5 instead of 3 serial iterations) and splits K=160 across 5 warps
// (2 K-groups per warp).
__global__ __launch_bounds__(160, 4) void shared_down_gated_k160_m8_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out, int m) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int col_base = blockIdx.x * 32;

  __shared__ half gate_s[8];
  __shared__ __align__(16) half act_s[8][160 + 8];
  __shared__ float red[4][8][32];

  for (int rr = warp; rr < m; rr += 5) {
    const half* xrow = hidden_x + static_cast<size_t>(rr) * 2560;
    float gsum = 0.0f;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
      const uint4 gw =
          __ldg(reinterpret_cast<const uint4*>(gate_w + (s * 32 + lane) * 8));
      const uint4 xv =
          __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
      const half* xh = reinterpret_cast<const half*>(&xv);
      const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
    }
    gsum = warp_sum_down(gsum);
    if (lane == 0) {
      const float rounded = __half2float(__float2half_rn(gsum));
      gate_s[rr] = __float2half_rn(1.0f / (1.0f + __expf(-rounded)));
    }
  }

  for (int idx = tid * 8; idx < m * 160; idx += 160 * 8) {
    const int rr = idx / 160, kk = idx % 160;
    *reinterpret_cast<uint4*>(&act_s[rr][kk]) =
        __ldg(reinterpret_cast<const uint4*>(
            act_out + static_cast<size_t>(rr) * 160 + kk));
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = col_base + quad * 8 + r;
  const half* wrow = down_w + static_cast<size_t>(col) * 160;
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int g = warp * 2 + s;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
    const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (r < m) {
      a = *reinterpret_cast<const uint4*>(&act_s[r][g * 16]);
      b = *reinterpret_cast<const uint4*>(&act_s[r][g * 16 + 8]);
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp - 1][i][lane] = acc[i];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (rr < m) {
        float sum = acc[i];
#pragma unroll
        for (int w = 0; w < 4; ++w) sum = __fadd_rn(sum, red[w][i][lane]);
        out[static_cast<size_t>(rr) * 2560 + col_base + cc] =
            __hmul(__float2half_rn(sum), gate_s[rr]);
      }
    }
  }
}

template <int K_DOWN, int Groups = 1, int H = 2560>
__global__ __launch_bounds__(64, 8) void shared_down_gated_batch_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out, int m) {
  constexpr int kGateSegs = H / 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int col_base = blockIdx.x * 32;
  const int row_base = blockIdx.y * (Groups * 8);
  const int gm = max(0, min(Groups * 8, m - row_base));

  __shared__ half gate_s[Groups * 8];
  __shared__ __align__(16) half act_s[Groups * 8][K_DOWN + 8];
  __shared__ float red[Groups][8][32];

  uint4 gw[kGateSegs];
#pragma unroll
  for (int s = 0; s < kGateSegs; ++s)
    gw[s] = __ldg(reinterpret_cast<const uint4*>(gate_w + (s * 32 + lane) * 8));

  for (int rr = warp; rr < gm; rr += 2) {
    const half* xrow = hidden_x + static_cast<size_t>(row_base + rr) * H;
    float gsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kGateSegs; ++s) {
      const uint4 xv =
          __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
      const half* xh = reinterpret_cast<const half*>(&xv);
      const half* wh = reinterpret_cast<const half*>(&gw[s]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
    }
    gsum = warp_sum_down(gsum);
    if (lane == 0) {
      const float rounded = __half2float(__float2half_rn(gsum));
      gate_s[rr] = __float2half_rn(1.0f / (1.0f + __expf(-rounded)));
    }
  }

  for (int idx = tid * 8; idx < gm * K_DOWN; idx += 64 * 8) {
    const int rr = idx / K_DOWN, kk = idx % K_DOWN;
    *reinterpret_cast<uint4*>(&act_s[rr][kk]) =
        __ldg(reinterpret_cast<const uint4*>(
            act_out + static_cast<size_t>(row_base + rr) * K_DOWN + kk));
  }
  __syncthreads();

  constexpr int kHalfSteps = K_DOWN / 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = col_base + quad * 8 + r;
  const half* wrow = down_w + static_cast<size_t>(col) * K_DOWN;
  float acc[Groups][8] = {};
#pragma unroll
  for (int s = 0; s < kHalfSteps; ++s) {
    const int g = warp * kHalfSteps + s;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
    const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (p * 8 + r < gm) {
        a = *reinterpret_cast<const uint4*>(&act_s[p * 8 + r][g * 16]);
        b = *reinterpret_cast<const uint4*>(&act_s[p * 8 + r][g * 16 + 8]);
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }
  if (warp == 1) {
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) red[p][i][lane] = acc[p][i];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < gm) {
          const half dv =
              __float2half_rn(__fadd_rn(acc[p][i], red[p][i][lane]));
          out[static_cast<size_t>(row_base + rr) * H + col_base + cc] =
              __hmul(dv, gate_s[rr]);
        }
      }
    }
  }
}

template <int Groups, int K = 2560, int QKVZ_TILES = 128, int QKV_TILES = 80,
          int QKV_N = 2560, int Z_N = 1536, int BA_TILES = 3, int B_N = 12,
          int KWarps = 4>
__global__ __launch_bounds__(
    KWarps * 32,
    4) void gdn_input_split4_packed_kernel(const half* __restrict__ x,
                                           const half* __restrict__ qw,
                                           const half* __restrict__ bw,
                                           half* __restrict__ qkv,
                                           half* __restrict__ z,
                                           half* __restrict__ b_out,
                                           half* __restrict__ a_out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / KWarps;
  constexpr int kQuadGroups = kGroups / 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  float acc[Groups][8] = {};

  if (blockIdx.x < QKVZ_TILES) {
    __shared__ float smem[KWarps][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
#pragma unroll 8
    for (int g = warp * kWarpGroups; g < (warp + 1) * kWarpGroups; ++g) {
      const uint4 lo =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
      const uint4 hi =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr_loc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        smem[warp][rr_loc][cc] = acc[p][i];
      }
      __syncthreads();
      const int outcol = tile * 32 + lane;
      if constexpr (KWarps == 8) {
        const int rr_loc = warp;
        const int rr = row_offset + p * 8 + rr_loc;
        if (rr < m) {
          const float s01 =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
          const float s23 =
              __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
          const float s45 =
              __fadd_rn(smem[4][rr_loc][lane], smem[5][rr_loc][lane]);
          const float s67 =
              __fadd_rn(smem[6][rr_loc][lane], smem[7][rr_loc][lane]);
          const half value = __float2half_rn(
              __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67)));
          if (tile < QKV_TILES)
            qkv[static_cast<size_t>(rr) * QKV_N + outcol] = value;
          else
            z[static_cast<size_t>(rr) * Z_N + outcol - QKV_N] = value;
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int rr_loc = warp + sub * 4;
          const int rr = row_offset + p * 8 + rr_loc;
          if (rr < m) {
            const float s01 =
                __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
            const float s23 =
                __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
            const half value = __float2half_rn(__fadd_rn(s01, s23));
            if (tile < QKV_TILES)
              qkv[static_cast<size_t>(rr) * QKV_N + outcol] = value;
            else
              z[static_cast<size_t>(rr) * Z_N + outcol - QKV_N] = value;
          }
        }
      }
    }
  } else if (warp < BA_TILES) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 8
    for (int g = split * kQuadGroups; g < (split + 1) * kQuadGroups; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr =
            row_offset + p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = ba_tile * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (split == 0 && rr < m) {
          if (cc < B_N)
            b_out[rr * B_N + cc] = __float2half_rn(value);
          else
            a_out[rr * B_N + cc - B_N] = __float2half_rn(value);
        }
      }
    }
  }
}

template <int Groups, int K = 2560, int QKV_TILES = 112, int IDX_TILES = 20,
          int KWarps = 4>
__global__ __launch_bounds__(
    KWarps * 32,
    4) void qsa_input_split4_packed_kernel(const half* __restrict__ x,
                                           const half* __restrict__ qw,
                                           const half* __restrict__ iw,
                                           half* __restrict__ qkv,
                                           half* __restrict__ idx_qk, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / KWarps;
  constexpr int kQkvOut = QKV_TILES * 32;
  constexpr int kIdxOut = IDX_TILES * 32;
  __shared__ float smem[KWarps][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= QKV_TILES;
  const int tile = is_idx ? (blockIdx.x - QKV_TILES) : blockIdx.x;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * K * 32;
  float acc[Groups][8] = {};

#pragma unroll 8
  for (int g = warp * kWarpGroups; g < (warp + 1) * kWarpGroups; ++g) {
    const uint4 lo =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    const uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * K + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
  }

  half* dst = is_idx ? idx_qk : qkv;
  const int out_stride = is_idx ? kIdxOut : kQkvOut;
  const int outcol = tile * 32 + lane;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    if (p > 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr_loc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      smem[warp][rr_loc][cc] = acc[p][i];
    }
    __syncthreads();
    if constexpr (KWarps == 8) {
      const int rr_loc = warp;
      const int rr = row_offset + p * 8 + rr_loc;
      if (rr < m) {
        const float s01 =
            __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
        const float s23 =
            __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
        const float s45 =
            __fadd_rn(smem[4][rr_loc][lane], smem[5][rr_loc][lane]);
        const float s67 =
            __fadd_rn(smem[6][rr_loc][lane], smem[7][rr_loc][lane]);
        dst[static_cast<size_t>(rr) * out_stride + outcol] = __float2half_rn(
            __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67)));
      }
    } else {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int rr_loc = warp + sub * 4;
        const int rr = row_offset + p * 8 + rr_loc;
        if (rr < m) {
          const float s01 =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
          const float s23 =
              __fadd_rn(smem[2][rr_loc][lane], smem[3][rr_loc][lane]);
          dst[static_cast<size_t>(rr) * out_stride + outcol] =
              __float2half_rn(__fadd_rn(s01, s23));
        }
      }
    }
  }
}

// Zero-VRAM 100%-coalesced 128B-load + tiny-smem + Tensor-Core GDN_MMA output
// projection for 1 <= M <= 8 ([M, K] x [N, K]^T -> [M, N]).
template <int KSplit, int MinBlocks = 4, int N = 2560, int K = 1536,
          int Groups = 1>
__global__
__launch_bounds__(KSplit * 32, MinBlocks) void dense_batch_out_smem_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  constexpr int kTotalK64 = K / 64;
  static_assert(kTotalK64 % KSplit == 0, "KSplit must divide K/64");
  constexpr int kTiles = kTotalK64 / KSplit;
  union Smem {
    __align__(16) half w[KSplit][8][72];
    float red[KSplit][8][9];
  };
  __shared__ Smem sm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col_tile = blockIdx.x;
  const int row_base = blockIdx.y * (Groups * 8);
  const int col_base = col_tile * 8;
  const int load_r = lane >> 3;
  const int load_c = (lane & 7) * 8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const half* w0_ptr =
      weight + static_cast<size_t>(col_base + load_r) * K + load_c;
  const half* w1_ptr =
      weight + static_cast<size_t>(col_base + load_r + 4) * K + load_c;

  float acc[Groups][8] = {};
  const int kt0 = warp * kTiles;
  uint4 u0 = __ldcs(reinterpret_cast<const uint4*>(w0_ptr + kt0 * 64));
  uint4 u1 = __ldcs(reinterpret_cast<const uint4*>(w1_ptr + kt0 * 64));
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    const int k0 = (kt0 + i) * 64;
    *reinterpret_cast<uint4*>(&sm.w[warp][load_r][load_c]) = u0;
    *reinterpret_cast<uint4*>(&sm.w[warp][load_r + 4][load_c]) = u1;
    __syncwarp();
    const uint4 lo =
        *reinterpret_cast<const uint4*>(&sm.w[warp][r][split * 16]);
    const uint4 hi =
        *reinterpret_cast<const uint4*>(&sm.w[warp][r][split * 16 + 8]);
    uint4 u0_n = u0, u1_n = u1;
    if (i + 1 < kTiles) {
      u0_n = __ldcs(reinterpret_cast<const uint4*>(w0_ptr + (k0 + 64)));
      u1_n = __ldcs(reinterpret_cast<const uint4*>(w1_ptr + (k0 + 64)));
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_base + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* x_row = x + static_cast<size_t>(row) * K + k0 + split * 16;
        a = __ldg(reinterpret_cast<const uint4*>(x_row));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
    __syncwarp();
    u0 = u0_n;
    u1 = u1_n;
  }
  const int base = lane & ~12;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value = __fadd_rn(value,
                          __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
      }
      if (split == 0) sm.red[warp][rr][cc] = value;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
      const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
      const int grow = row_base + p * 8 + rr;
      if (grow < m) {
        float sum = sm.red[0][rr][cc];
#pragma unroll
        for (int k = 1; k < KSplit; ++k)
          sum = __fadd_rn(sum, sm.red[k][rr][cc]);
        output[static_cast<size_t>(grow) * N + col_base + cc] =
            __float2half_rn(sum);
      }
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined GDN input projection for M <= 8.
template <int K = 2560, int QKVZ_TILES = 128, int QKV_TILES = 80,
          int QKV_N = 2560, int Z_N = 1536, int BA_TILES = 3, int B_N = 12>
__global__ __launch_bounds__(256, 2) void gdn_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / 8;
  constexpr int kQuadGroups = kGroups / 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * K) : nullptr;
  float acc[8] = {};

  if (blockIdx.x < QKVZ_TILES) {
    __shared__ float smem[8][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
    const int g0 = warp * kWarpGroups;
    uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
    uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
    for (int ks = 0; ks < kWarpGroups; ++ks) {
      const int g = g0 + ks;
      uint4 lo_n = lo, hi_n = hi;
      if (ks + 1 < kWarpGroups) {
        lo_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
        hi_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
      }
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (act_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
      lo = lo_n;
      hi = hi_n;
    }
    const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
    const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_b = rw_a | 2;
    smem[warp][rw_a][c_base] = acc[0];
    smem[warp][rw_a][c_base + 1] = acc[1];
    smem[warp][rw_b][c_base] = acc[2];
    smem[warp][rw_b][c_base + 1] = acc[3];
    smem[warp][rw_a][c_base + 4] = acc[4];
    smem[warp][rw_a][c_base + 5] = acc[5];
    smem[warp][rw_b][c_base + 4] = acc[6];
    smem[warp][rw_b][c_base + 5] = acc[7];
    __syncthreads();
    if (warp < m) {
      float s0 = __fadd_rn(__fadd_rn(smem[0][warp][lane], smem[1][warp][lane]),
                           __fadd_rn(smem[2][warp][lane], smem[3][warp][lane]));
      float s1 = __fadd_rn(__fadd_rn(smem[4][warp][lane], smem[5][warp][lane]),
                           __fadd_rn(smem[6][warp][lane], smem[7][warp][lane]));
      const half value = __float2half_rn(__fadd_rn(s0, s1));
      const int outcol = tile * 32 + lane;
      if (tile < QKV_TILES)
        qkv[static_cast<size_t>(warp) * QKV_N + outcol] = value;
      else
        z[static_cast<size_t>(warp) * Z_N + outcol - QKV_N] = value;
    }
  } else if (warp < BA_TILES) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 8
    for (int g = split * kQuadGroups; g < (split + 1) * kQuadGroups; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (act_row) {
        a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      }
      GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    }
    const int base = lane & ~12;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          ba_tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        value =
            __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
      }
      if (split == 0 && rr < m) {
        if (cc < B_N)
          b_out[rr * B_N + cc] = __float2half_rn(value);
        else
          a_out[rr * B_N + cc - B_N] = __float2half_rn(value);
      }
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined QSA input projection for M <= 8.
template <int K = 2560, int QKV_TILES = 112, int IDX_TILES = 20>
__global__ __launch_bounds__(256, 2) void qsa_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  constexpr int kGroups = K / 16;
  constexpr int kWarpGroups = kGroups / 8;
  constexpr int kQkvOut = QKV_TILES * 32;
  constexpr int kIdxOut = IDX_TILES * 32;
  __shared__ float smem[8][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= QKV_TILES;
  const int tile = is_idx ? (blockIdx.x - QKV_TILES) : blockIdx.x;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * K) : nullptr;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * K * 32;
  float acc[8] = {};
  const int g0 = warp * kWarpGroups;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
  uint4 hi =
      __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
  for (int ks = 0; ks < kWarpGroups; ++ks) {
    const int g = g0 + ks;
    uint4 lo_n = lo, hi_n = hi;
    if (ks + 1 < kWarpGroups) {
      lo_n =
          __ldcs(reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
      hi_n = __ldcs(
          reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
    }
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (act_row) {
      a = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    lo = lo_n;
    hi = hi_n;
  }
  const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
  const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int rw_b = rw_a | 2;
  smem[warp][rw_a][c_base] = acc[0];
  smem[warp][rw_a][c_base + 1] = acc[1];
  smem[warp][rw_b][c_base] = acc[2];
  smem[warp][rw_b][c_base + 1] = acc[3];
  smem[warp][rw_a][c_base + 4] = acc[4];
  smem[warp][rw_a][c_base + 5] = acc[5];
  smem[warp][rw_b][c_base + 4] = acc[6];
  smem[warp][rw_b][c_base + 5] = acc[7];
  __syncthreads();
  if (warp < m) {
    float s0 = __fadd_rn(__fadd_rn(smem[0][warp][lane], smem[1][warp][lane]),
                         __fadd_rn(smem[2][warp][lane], smem[3][warp][lane]));
    float s1 = __fadd_rn(__fadd_rn(smem[4][warp][lane], smem[5][warp][lane]),
                         __fadd_rn(smem[6][warp][lane], smem[7][warp][lane]));
    half* dst = is_idx ? idx_qk : qkv;
    const int out_stride = is_idx ? kIdxOut : kQkvOut;
    dst[static_cast<size_t>(warp) * out_stride + tile * 32 + lane] =
        __float2half_rn(__fadd_rn(s0, s1));
  }
}

// Zero-wave-tail Split-K=4 L2-resident scratch for Qwen4 H=2048 GDN & QSA
// input projections (384/400 CTAs x 2 warps on 80 SMs -> single 12 MiB weight
// read across M=2..40 with zero register spills and near-HBM-roofline speed).
static __device__ float g_in_splitk4_buf[4][64][3200];
static __device__ unsigned g_in_splitk4_done[128];

template <int Groups>
__global__ __launch_bounds__(64, 8) void gdn_input_splitk4_h2048_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  constexpr int K = 2048;
  constexpr int kQkvzTiles = 96;
  constexpr int kQkvTiles = 64;
  constexpr int kQkvN = 2048;
  constexpr int kZN = 1024;
  constexpr int kBN = 8;
  constexpr int kSplitGroups = 32;  // 128 / 4
  constexpr int kWarpGroups = 16;   // 32 / 2
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x;
  const int k_split = blockIdx.y;

  if (tile < kQkvzTiles) {
    __shared__ float smem[2][8][33];
    __shared__ bool is_last;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * K * 32;
    float acc[Groups][8] = {};
    const int g0 = k_split * kSplitGroups + warp * kWarpGroups;
    uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
    uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
    for (int ks = 0; ks < kWarpGroups; ++ks) {
      const int g = g0 + ks;
      uint4 lo_n = lo, hi_n = hi;
      if (ks + 1 < kWarpGroups) {
        lo_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
        hi_n = __ldcs(
            reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
      lo = lo_n;
      hi = hi_n;
    }
    const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
    const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_b = rw_a | 2;
    const int outcol = tile * 32 + lane;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      if (p > 0) __syncthreads();
      smem[warp][rw_a][c_base] = acc[p][0];
      smem[warp][rw_a][c_base + 1] = acc[p][1];
      smem[warp][rw_b][c_base] = acc[p][2];
      smem[warp][rw_b][c_base + 1] = acc[p][3];
      smem[warp][rw_a][c_base + 4] = acc[p][4];
      smem[warp][rw_a][c_base + 5] = acc[p][5];
      smem[warp][rw_b][c_base + 4] = acc[p][6];
      smem[warp][rw_b][c_base + 5] = acc[p][7];
      __syncthreads();
#pragma unroll
      for (int rr_loc = warp; rr_loc < 8; rr_loc += 2) {
        const int rr = p * 8 + rr_loc;
        if (rr < m) {
          g_in_splitk4_buf[k_split][rr][outcol] =
              __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
        }
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned prev = atomicAdd(&g_in_splitk4_done[tile], 1u);
      is_last = (prev == 3u);
      if (is_last) g_in_splitk4_done[tile] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (int rr = warp; rr < m; rr += 2) {
      const float s0 = __ldcg(&g_in_splitk4_buf[0][rr][outcol]);
      const float s1 = __ldcg(&g_in_splitk4_buf[1][rr][outcol]);
      const float s2 = __ldcg(&g_in_splitk4_buf[2][rr][outcol]);
      const float s3 = __ldcg(&g_in_splitk4_buf[3][rr][outcol]);
      const half val =
          __float2half_rn(__fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)));
      if (tile < kQkvTiles)
        qkv[static_cast<size_t>(rr) * kQkvN + outcol] = val;
      else
        z[static_cast<size_t>(rr) * kZN + outcol - kQkvN] = val;
    }
  } else if (k_split == 0) {
    const int ba_tile = warp;  // 0, 1
    const int split = quad;
    const int col = ba_tile * 8 + r;
    float acc[Groups][8] = {};
#pragma unroll 4
    for (int g = split * 32; g < (split + 1) * 32; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * K + g * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
        GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
        GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
        GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
      }
    }
    const int base = lane & ~12;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = p * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = ba_tile * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        float value = __shfl_sync(0xffffffff, acc[p][i], base);
#pragma unroll
        for (int s = 1; s < 4; ++s) {
          value = __fadd_rn(
              value, __shfl_sync(0xffffffff, acc[p][i], base | (s << 2)));
        }
        if (split == 0 && rr < m) {
          if (cc < kBN)
            b_out[rr * kBN + cc] = __float2half_rn(value);
          else
            a_out[rr * kBN + cc - kBN] = __float2half_rn(value);
        }
      }
    }
  }
}

template <int Groups>
__global__ __launch_bounds__(64, 8) void qsa_input_splitk4_h2048_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  constexpr int K = 2048;
  constexpr int kQkvTiles = 80;
  constexpr int kQkvN = 2560;
  constexpr int kIdxN = 640;
  constexpr int kSplitGroups = 32;
  constexpr int kWarpGroups = 16;
  __shared__ float smem[2][8][33];
  __shared__ bool is_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x;
  const int k_split = blockIdx.y;
  const bool is_idx = tile >= kQkvTiles;
  const int local_tile = is_idx ? (tile - kQkvTiles) : tile;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(local_tile) * K * 32;
  float acc[Groups][8] = {};
  const int g0 = k_split * kSplitGroups + warp * kWarpGroups;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
  uint4 hi =
      __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
  for (int ks = 0; ks < kWarpGroups; ++ks) {
    const int g = g0 + ks;
    uint4 lo_n = lo, hi_n = hi;
    if (ks + 1 < kWarpGroups) {
      lo_n =
          __ldcs(reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
      hi_n = __ldcs(
          reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * K + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      GDN_MMA(acc[p], a.x, a.y, lo.x, lo.y);
      GDN_MMA(acc[p], a.z, a.w, lo.z, lo.w);
      GDN_MMA(acc[p], b.x, b.y, hi.x, hi.y);
      GDN_MMA(acc[p], b.z, b.w, hi.z, hi.w);
    }
    lo = lo_n;
    hi = hi_n;
  }
  const int c_base = quad * 8 + (((lane >> 1) & 1) << 1);
  const int rw_a = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int rw_b = rw_a | 2;
  const int outcol = tile * 32 + lane;
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    if (p > 0) __syncthreads();
    smem[warp][rw_a][c_base] = acc[p][0];
    smem[warp][rw_a][c_base + 1] = acc[p][1];
    smem[warp][rw_b][c_base] = acc[p][2];
    smem[warp][rw_b][c_base + 1] = acc[p][3];
    smem[warp][rw_a][c_base + 4] = acc[p][4];
    smem[warp][rw_a][c_base + 5] = acc[p][5];
    smem[warp][rw_b][c_base + 4] = acc[p][6];
    smem[warp][rw_b][c_base + 5] = acc[p][7];
    __syncthreads();
#pragma unroll
    for (int rr_loc = warp; rr_loc < 8; rr_loc += 2) {
      const int rr = p * 8 + rr_loc;
      if (rr < m) {
        g_in_splitk4_buf[k_split][rr][outcol] =
            __fadd_rn(smem[0][rr_loc][lane], smem[1][rr_loc][lane]);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned prev = atomicAdd(&g_in_splitk4_done[tile], 1u);
    is_last = (prev == 3u);
    if (is_last) g_in_splitk4_done[tile] = 0u;
  }
  __syncthreads();
  if (!is_last) return;
  half* dst = is_idx ? idx_qk : qkv;
  const int out_stride = is_idx ? kIdxN : kQkvN;
  const int local_outcol = local_tile * 32 + lane;
  for (int rr = warp; rr < m; rr += 2) {
    const float s0 = __ldcg(&g_in_splitk4_buf[0][rr][outcol]);
    const float s1 = __ldcg(&g_in_splitk4_buf[1][rr][outcol]);
    const float s2 = __ldcg(&g_in_splitk4_buf[2][rr][outcol]);
    const float s3 = __ldcg(&g_in_splitk4_buf[3][rr][outcol]);
    dst[static_cast<size_t>(rr) * out_stride + local_outcol] =
        __float2half_rn(__fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)));
  }
}

#undef GDN_MMA

void dense_batch(torch::Tensor output, torch::Tensor x, torch::Tensor weight) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 dense batch requires CUDA M2..64");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, weight}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 dense batch requires aligned contiguous FP16");
  }
  TORCH_CHECK(weight.dim() == 2 && output.dim() == 2 &&
                  weight.size(1) == x.size(1) && output.size(0) == x.size(0) &&
                  output.size(1) == weight.size(0),
              "Qwen3.8 dense batch shape mismatch");
  const int m = x.size(0), n = weight.size(0), k = x.size(1);
  const bool router_2560 = n == 512 && k == 2560;
  const bool router_2048 = n == 256 && k == 2048;
  const bool out_2560 = n == 2560 && k == 1536;
  const bool out_2048 = n == 2048 && k == 1024;
  TORCH_CHECK(router_2560 || router_2048 || out_2560 || out_2048,
              "Qwen3.8 dense batch supports only router/output projections");
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* w = reinterpret_cast<const half*>(weight.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (router_2560) {
    TORCH_CHECK(m <= 16, "Qwen3.8 dense batch router requires CUDA M2..16");
    dense_batch_kernel<2560>
        <<<dim3(n / 8, (m + 7) / 8), 32, 0, stream>>>(input, w, out, m, n);
  } else if (router_2048) {
    TORCH_CHECK(m <= 16, "Qwen4 dense batch router requires CUDA M2..16");
    dense_batch_kernel<2048>
        <<<dim3(n / 8, (m + 7) / 8), 32, 0, stream>>>(input, w, out, m, n);
  } else if (out_2560) {
    auto launch_out = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      dense_batch_out_kernel<G, 2560, 1536>
          <<<dim3(80, row_blocks), 128, 0, stream>>>(input, w, out, m);
    };
    if (m <= 8)
      dense_batch_out_smem_m8_kernel<3, 6, 2560, 1536>
          <<<320, 96, 0, stream>>>(input, w, out, m);
    else if (m <= 16)
      launch_out(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch_out(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch_out(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch_out(std::integral_constant<int, 5>{}, 1);
    else
      launch_out(std::integral_constant<int, 4>{}, 2);
  } else {
    // Weight [2048, 1024] (4 MiB): read once per CTA across all M groups
    // (100% coalesced 128B cache-line loads into smem -> near 5.4 us HBM
    // floor).
    if (m <= 8)
      dense_batch_out_smem_m8_kernel<4, 6, 2048, 1024, 1>
          <<<256, 128, 0, stream>>>(input, w, out, m);
    else if (m <= 16)
      dense_batch_out_smem_m8_kernel<4, 6, 2048, 1024, 2>
          <<<256, 128, 0, stream>>>(input, w, out, m);
    else if (m <= 24)
      dense_batch_out_smem_m8_kernel<4, 5, 2048, 1024, 3>
          <<<256, 128, 0, stream>>>(input, w, out, m);
    else if (m <= 32)
      dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 4>
          <<<256, 128, 0, stream>>>(input, w, out, m);
    else if (m <= 40)
      dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 5>
          <<<256, 128, 0, stream>>>(input, w, out, m);
    else
      dense_batch_out_smem_m8_kernel<4, 4, 2048, 1024, 4>
          <<<dim3(256, 2), 128, 0, stream>>>(input, w, out, m);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                     torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                     torch::Tensor bw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 batched GDN requires CUDA [2..64, 2048|2560] input");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 batched GDN is SM70 only");
  for (const auto& t : {qkv, z, b, a, x, qw, bw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf,
                "Qwen3.8 batched GDN requires same-device contiguous FP16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 batched GDN requires 16-byte aligned storage");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    const bool packed = qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                        bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8});
    const bool row_major = qw.sizes() == at::IntArrayRef({4096, 2560}) &&
                           bw.sizes() == at::IntArrayRef({24, 2560});
    TORCH_CHECK(packed || row_major, "Invalid Qwen3.8 GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                    z.sizes() == at::IntArrayRef({m, 1536}) &&
                    b.sizes() == at::IntArrayRef({m, 12}) &&
                    a.sizes() == at::IntArrayRef({m, 12}),
                "Invalid Qwen3.8 GDN output geometry");
    auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
      constexpr bool P = decltype(packed_tag)::value;
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_batch_kernel<P, G, 2560, 128, 2560, 1536, 3, 12>
          <<<dim3(66, row_blocks), 64, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto dispatch_m = [&](auto packed_tag) {
      if (m <= 8)
        launch(packed_tag, std::integral_constant<int, 1>{}, 1);
      else if (m <= 16)
        launch(packed_tag, std::integral_constant<int, 2>{}, 1);
      else if (m <= 24)
        launch(packed_tag, std::integral_constant<int, 3>{}, 1);
      else if (m <= 32)
        launch(packed_tag, std::integral_constant<int, 4>{}, 1);
      else if (m <= 40)
        launch(packed_tag, std::integral_constant<int, 5>{}, 1);
      else
        launch(packed_tag, std::integral_constant<int, 4>{}, 2);
    };
    if (packed)
      dispatch_m(std::true_type{});
    else
      dispatch_m(std::false_type{});
  } else {
    const bool packed = qw.sizes() == at::IntArrayRef({96, 128, 2, 32, 8}) &&
                        bw.sizes() == at::IntArrayRef({1, 128, 2, 32, 8});
    const bool row_major = qw.sizes() == at::IntArrayRef({3072, 2048}) &&
                           bw.sizes() == at::IntArrayRef({16, 2048});
    TORCH_CHECK(packed || row_major, "Invalid Qwen4 GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2048}) &&
                    z.sizes() == at::IntArrayRef({m, 1024}) &&
                    b.sizes() == at::IntArrayRef({m, 8}) &&
                    a.sizes() == at::IntArrayRef({m, 8}),
                "Invalid Qwen4 GDN output geometry");
    auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
      constexpr bool P = decltype(packed_tag)::value;
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_batch_kernel<P, G, 2048, 96, 2048, 1024, 2, 8>
          <<<dim3(49, row_blocks), 64, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto dispatch_m = [&](auto packed_tag) {
      if (m <= 8)
        launch(packed_tag, std::integral_constant<int, 1>{}, 1);
      else if (m <= 16)
        launch(packed_tag, std::integral_constant<int, 2>{}, 1);
      else if (m <= 24)
        launch(packed_tag, std::integral_constant<int, 3>{}, 1);
      else if (m <= 32)
        launch(packed_tag, std::integral_constant<int, 4>{}, 1);
      else if (m <= 40)
        launch(packed_tag, std::integral_constant<int, 5>{}, 1);
      else
        launch(packed_tag, std::integral_constant<int, 4>{}, 2);
    };
    if (packed)
      dispatch_m(std::true_type{});
    else
      dispatch_m(std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_input_batch(torch::Tensor qkv, torch::Tensor idx_qk, torch::Tensor x,
                     torch::Tensor qw, torch::Tensor iw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 batched QSA requires CUDA [2..64, 2048|2560] input");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 batched QSA is SM70 only");
  for (const auto& t : {qkv, idx_qk, x, qw, iw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf,
                "Qwen3.8 batched QSA requires same-device contiguous FP16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 batched QSA requires 16-byte aligned storage");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    const bool packed = qw.sizes() == at::IntArrayRef({112, 160, 2, 32, 8}) &&
                        iw.sizes() == at::IntArrayRef({20, 160, 2, 32, 8});
    const bool row_major = qw.sizes() == at::IntArrayRef({3584, 2560}) &&
                           iw.sizes() == at::IntArrayRef({640, 2560});
    TORCH_CHECK(packed || row_major, "Invalid Qwen3.8 QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 3584}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen3.8 QSA output geometry");
    auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
      constexpr bool P = decltype(packed_tag)::value;
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_batch_kernel<P, G, 2560, 112, 20>
          <<<dim3(66, row_blocks), 64, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    auto dispatch_m = [&](auto packed_tag) {
      if (m <= 8)
        launch(packed_tag, std::integral_constant<int, 1>{}, 1);
      else if (m <= 16)
        launch(packed_tag, std::integral_constant<int, 2>{}, 1);
      else if (m <= 24)
        launch(packed_tag, std::integral_constant<int, 3>{}, 1);
      else if (m <= 32)
        launch(packed_tag, std::integral_constant<int, 4>{}, 1);
      else if (m <= 40)
        launch(packed_tag, std::integral_constant<int, 5>{}, 1);
      else
        launch(packed_tag, std::integral_constant<int, 4>{}, 2);
    };
    if (packed)
      dispatch_m(std::true_type{});
    else
      dispatch_m(std::false_type{});
  } else {
    const bool packed = qw.sizes() == at::IntArrayRef({80, 128, 2, 32, 8}) &&
                        iw.sizes() == at::IntArrayRef({20, 128, 2, 32, 8});
    const bool row_major = qw.sizes() == at::IntArrayRef({2560, 2048}) &&
                           iw.sizes() == at::IntArrayRef({640, 2048});
    TORCH_CHECK(packed || row_major, "Invalid Qwen4 QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen4 QSA output geometry");
    auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
      constexpr bool P = decltype(packed_tag)::value;
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_batch_kernel<P, G, 2048, 80, 20>
          <<<dim3(50, row_blocks), 64, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    auto dispatch_m = [&](auto packed_tag) {
      if (m <= 8)
        launch(packed_tag, std::integral_constant<int, 1>{}, 1);
      else if (m <= 16)
        launch(packed_tag, std::integral_constant<int, 2>{}, 1);
      else if (m <= 24)
        launch(packed_tag, std::integral_constant<int, 3>{}, 1);
      else if (m <= 32)
        launch(packed_tag, std::integral_constant<int, 4>{}, 1);
      else if (m <= 40)
        launch(packed_tag, std::integral_constant<int, 5>{}, 1);
      else
        launch(packed_tag, std::integral_constant<int, 4>{}, 2);
    };
    if (packed)
      dispatch_m(std::true_type{});
    else
      dispatch_m(std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_batch(torch::Tensor output, torch::Tensor x, torch::Tensor packed) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 &&
                  x.size(0) <= 64 && (k == 2560 || k == 2048),
              "SM70 batch router requires M2..64, K2048|2560");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, packed})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Batch router requires aligned contiguous FP16 storage");
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const half*>(packed.data_ptr());
  auto* op = reinterpret_cast<half*>(output.data_ptr());
  if (k == 2560) {
    const bool row_major = packed.sizes() == at::IntArrayRef({512, 2560});
    TORCH_CHECK((row_major ||
                 packed.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8})) &&
                    output.sizes() == at::IntArrayRef({m, 512}),
                "Invalid batch router geometry");
    auto launch = [&](auto rm_tag, auto groups_tag, int row_blocks) {
      constexpr bool RM = decltype(rm_tag)::value;
      constexpr int G = decltype(groups_tag)::value;
      router_split_quad_kernel<RM, G, 512, 2560>
          <<<dim3(64, row_blocks), 32, 0, stream>>>(xp, wp, op, m);
    };
    auto dispatch_m = [&](auto rm_tag) {
      constexpr bool RM = decltype(rm_tag)::value;
      if (m <= 8)
        router_split_quad_8w_m8_kernel<RM, 512, 2560>
            <<<64, 256, 0, stream>>>(xp, wp, op, m);
      else if (m <= 16)
        launch(rm_tag, std::integral_constant<int, 2>{}, 1);
      else if (m <= 24)
        launch(rm_tag, std::integral_constant<int, 3>{}, 1);
      else if (m <= 32)
        launch(rm_tag, std::integral_constant<int, 4>{}, 1);
      else if (m <= 40)
        launch(rm_tag, std::integral_constant<int, 5>{}, 1);
      else
        launch(rm_tag, std::integral_constant<int, 4>{}, 2);
    };
    if (row_major)
      dispatch_m(std::true_type{});
    else
      dispatch_m(std::false_type{});
  } else {
    const bool row_major = packed.sizes() == at::IntArrayRef({256, 2048});
    TORCH_CHECK((row_major ||
                 packed.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8})) &&
                    output.sizes() == at::IntArrayRef({m, 256}),
                "Invalid Qwen4 batch router geometry");
    // Weight [256, 2048] is 1 MiB (100% L2-resident): 8-warp K-split tiled
    // over ceil(m/8) row blocks keeps all 80 SMs saturated across M=2..64.
    const dim3 grid(32, (m + 7) / 8);
    if (row_major)
      router_split_quad_8w_m8_kernel<true, 256, 2048>
          <<<grid, 256, 0, stream>>>(xp, wp, op, m);
    else
      router_split_quad_8w_m8_kernel<false, 256, 2048>
          <<<grid, 256, 0, stream>>>(xp, wp, op, m);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_up_batch(torch::Tensor output, torch::Tensor partial,
                     torch::Tensor x, torch::Tensor packed) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Shared expert batch projection requires K2048|2560 and valid M");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, packed})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Shared expert batch requires aligned contiguous FP16 storage");
  TORCH_CHECK(partial.is_cuda() && partial.device() == x.device() &&
                  partial.is_contiguous() &&
                  (partial.scalar_type() == at::kHalf ||
                   partial.scalar_type() == at::kFloat) &&
                  (partial.numel() == 0 ||
                   reinterpret_cast<uintptr_t>(partial.data_ptr()) % 16 == 0),
              "Shared expert partials require aligned FP16 or FP32 storage");
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* weight = reinterpret_cast<const half*>(packed.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  if (k == 2560) {
    TORCH_CHECK(packed.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}) &&
                    (partial.numel() == 0 ||
                     partial.sizes() == at::IntArrayRef({8, m, 320})) &&
                    output.sizes() == at::IntArrayRef({m, 160}),
                "Invalid shared expert batch geometry");
    const dim3 grid(20, (m + 7) / 8);
    if (m <= 8) {
      if (partial.scalar_type() == at::kFloat) {
        shared_up_80cta_m8_kernel<float, 2560, 5>
            <<<80, 128, 0, stream>>>(input, weight, out, m);
      } else {
        shared_up_80cta_m8_kernel<half, 2560, 5>
            <<<80, 128, 0, stream>>>(input, weight, out, m);
      }
    } else if (partial.scalar_type() == at::kFloat) {
      shared_up_fused_silu_kernel<float, 2560, 5>
          <<<grid, 256, 0, stream>>>(input, weight, out, m);
    } else {
      shared_up_fused_silu_kernel<half, 2560, 5>
          <<<grid, 256, 0, stream>>>(input, weight, out, m);
    }
  } else {
    TORCH_CHECK(packed.sizes() == at::IntArrayRef({8, 128, 2, 32, 8}) &&
                    (partial.numel() == 0 ||
                     partial.sizes() == at::IntArrayRef({8, m, 256})) &&
                    output.sizes() == at::IntArrayRef({m, 128}),
                "Invalid Qwen4 shared expert batch geometry");
    const dim3 grid(16, (m + 7) / 8);
    if (m <= 8) {
      if (partial.scalar_type() == at::kFloat) {
        shared_up_80cta_m8_kernel<float, 2048, 4>
            <<<64, 128, 0, stream>>>(input, weight, out, m);
      } else {
        shared_up_80cta_m8_kernel<half, 2048, 4>
            <<<64, 128, 0, stream>>>(input, weight, out, m);
      }
    } else if (partial.scalar_type() == at::kFloat) {
      shared_up_fused_silu_kernel<float, 2048, 4>
          <<<grid, 256, 0, stream>>>(input, weight, out, m);
    } else {
      shared_up_fused_silu_kernel<half, 2048, 4>
          <<<grid, 256, 0, stream>>>(input, weight, out, m);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_up_batch_fp32(torch::Tensor output, torch::Tensor partial,
                          torch::Tensor x, torch::Tensor packed) {
  TORCH_CHECK(partial.scalar_type() == at::kFloat, "FP32 partials required");
  shared_up_batch(output, partial, x, packed);
}

void shared_gate_mul(torch::Tensor output, torch::Tensor logits,
                     torch::Tensor source) {
  const int h = source.size(1);
  TORCH_CHECK(source.is_cuda() && source.dim() == 2 && source.size(0) >= 2 &&
                  source.size(0) <= 64 && (h == 2560 || h == 2048),
              "Shared gate epilogue requires M2..64, N2048|2560");
  const c10::cuda::CUDAGuard guard(source.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, logits, source})
    TORCH_CHECK(t.is_cuda() && t.device() == source.device() &&
                    t.is_contiguous() && t.scalar_type() == at::kHalf,
                "Shared gate requires contiguous FP16 storage");
  const int m = source.size(0);
  TORCH_CHECK(output.sizes() == source.sizes() &&
                  logits.sizes() == at::IntArrayRef({m, 1}),
              "Invalid shared gate geometry");
  if (h == 2560) {
    shared_gate_mul_kernel<2560>
        <<<m, 320, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(logits.data_ptr()),
            reinterpret_cast<const half*>(source.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()));
  } else {
    shared_gate_mul_kernel<2048>
        <<<m, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(logits.data_ptr()),
            reinterpret_cast<const half*>(source.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_gate_dot_mul(torch::Tensor inout, torch::Tensor x,
                         torch::Tensor gate_w) {
  const int h = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 1 &&
                  x.size(0) <= 64 && (h == 2560 || h == 2048),
              "Shared gate dot+mul requires M1..64, K2048|2560");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {inout, x, gate_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Shared gate dot+mul requires 16B-aligned contiguous FP16");
  }
  const int m = x.size(0);
  TORCH_CHECK(inout.sizes() == at::IntArrayRef({m, h}) &&
                  gate_w.sizes() == at::IntArrayRef({1, h}),
              "Invalid shared gate dot+mul geometry");
  if (h == 2560) {
    shared_gate_dot_mul_kernel<2560>
        <<<m, 320, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(inout.data_ptr()),
            reinterpret_cast<const half*>(x.data_ptr()),
            reinterpret_cast<const half*>(gate_w.data_ptr()));
  } else {
    shared_gate_dot_mul_kernel<2048>
        <<<m, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<half*>(inout.data_ptr()),
            reinterpret_cast<const half*>(x.data_ptr()),
            reinterpret_cast<const half*>(gate_w.data_ptr()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_down_gated(torch::Tensor out, torch::Tensor hidden_x,
                       torch::Tensor act_out, torch::Tensor down_w,
                       torch::Tensor gate_w) {
  const int h = hidden_x.size(1);
  TORCH_CHECK(hidden_x.is_cuda() && hidden_x.dim() == 2 &&
                  hidden_x.size(0) >= 1 && hidden_x.size(0) <= 64 &&
                  (h == 2560 || h == 2048),
              "Shared down+gate requires CUDA [1..64, 2048|2560] hidden_x");
  const c10::cuda::CUDAGuard guard(hidden_x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {out, hidden_x, act_out, down_w, gate_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == hidden_x.device() &&
                    t.is_contiguous() && t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Shared down+gate requires 16B-aligned contiguous FP16");
  }
  const int m = hidden_x.size(0);
  const int k_down = act_out.size(1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* hx = reinterpret_cast<const half*>(hidden_x.data_ptr());
  const auto* ao = reinterpret_cast<const half*>(act_out.data_ptr());
  const auto* dw = reinterpret_cast<const half*>(down_w.data_ptr());
  const auto* gw = reinterpret_cast<const half*>(gate_w.data_ptr());
  auto* op = reinterpret_cast<half*>(out.data_ptr());
  if (h == 2560) {
    TORCH_CHECK(act_out.dim() == 2 && act_out.size(0) == m &&
                    (k_down == 160 || k_down == 320 || k_down == 640) &&
                    down_w.sizes() == at::IntArrayRef({2560, k_down}) &&
                    gate_w.sizes() == at::IntArrayRef({1, 2560}) &&
                    out.sizes() == at::IntArrayRef({m, 2560}),
                "Invalid shared down+gate tensor shapes");
    if (k_down == 160) {
      if (m == 1) {
        shared_down_gated_m1_kernel<160, 2560>
            <<<80, 128, 0, stream>>>(hx, ao, dw, gw, op);
      } else if (m <= 8) {
        shared_down_gated_k160_m8_kernel<<<dim3(80, 1), 160, 0, stream>>>(
            hx, ao, dw, gw, op, m);
      } else if (m <= 16) {
        shared_down_gated_batch_kernel<160, 2, 2560>
            <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      } else if (m <= 24) {
        shared_down_gated_batch_kernel<160, 3, 2560>
            <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      } else if (m <= 32) {
        shared_down_gated_batch_kernel<160, 4, 2560>
            <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      } else if (m <= 40) {
        shared_down_gated_batch_kernel<160, 5, 2560>
            <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      } else {
        shared_down_gated_batch_kernel<160, 4, 2560>
            <<<dim3(80, 2), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      }
    } else {
      auto launch = [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        if (m == 1) {
          shared_down_gated_m1_kernel<KD, 2560>
              <<<80, 128, 0, stream>>>(hx, ao, dw, gw, op);
        } else {
          shared_down_gated_batch_kernel<KD, 1, 2560>
              <<<dim3(80, (m + 7) / 8), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
        }
      };
      if (k_down == 320)
        launch(std::integral_constant<int, 320>{});
      else
        launch(std::integral_constant<int, 640>{});
    }
  } else {
    TORCH_CHECK(act_out.dim() == 2 && act_out.size(0) == m &&
                    (k_down == 128 || k_down == 256 || k_down == 512) &&
                    down_w.sizes() == at::IntArrayRef({2048, k_down}) &&
                    gate_w.sizes() == at::IntArrayRef({1, 2048}) &&
                    out.sizes() == at::IntArrayRef({m, 2048}),
                "Invalid Qwen4 shared down+gate tensor shapes");
    if (k_down == 128) {
      if (m == 1) {
        shared_down_gated_m1_kernel<128, 2048>
            <<<64, 128, 0, stream>>>(hx, ao, dw, gw, op);
      } else {
        // Weight [2048, 128] is 512 KiB (100% L2-resident): tile 8-row blocks
        // across blockIdx.y with 4 warps/CTA instead of serializing 2 warps.
        shared_down_gated_k128_m8_kernel<false>
            <<<dim3(64, (m + 7) / 8), 128, 0, stream>>>(hx, ao, dw, gw, op,
                                                        nullptr, m);
      }
    } else {
      auto launch = [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        if (m == 1) {
          shared_down_gated_m1_kernel<KD, 2048>
              <<<64, 128, 0, stream>>>(hx, ao, dw, gw, op);
        } else {
          shared_down_gated_batch_kernel<KD, 1, 2048>
              <<<dim3(64, (m + 7) / 8), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
        }
      };
      if (k_down == 256)
        launch(std::integral_constant<int, 256>{});
      else
        launch(std::integral_constant<int, 512>{});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_mtp_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                         torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                         torch::Tensor bw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 MTP batched GDN requires CUDA [2..64, 2048|2560]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 MTP batched GDN is SM70 only");
  for (const auto& t : {qkv, z, b, a, x, qw, bw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 MTP batched GDN requires 16B-aligned FP16");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                    bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                    z.sizes() == at::IntArrayRef({m, 1536}) &&
                    b.sizes() == at::IntArrayRef({m, 12}) &&
                    a.sizes() == at::IntArrayRef({m, 12}),
                "Invalid Qwen3.8 GDN output geometry");
    auto launch = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2560, 128, 80, 2560, 1536, 3, 12>
          <<<dim3(129, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    if (m <= 8)
      gdn_input_8w_packed_m8_kernel<2560, 128, 80, 2560, 1536, 3, 12>
          <<<dim3(129, 1), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    else if (m <= 16)
      launch(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch(std::integral_constant<int, 5>{}, 1);
    else
      launch(std::integral_constant<int, 4>{}, 2);
  } else {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({96, 128, 2, 32, 8}) &&
                    bw.sizes() == at::IntArrayRef({1, 128, 2, 32, 8}),
                "Invalid Qwen4 packed GDN weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2048}) &&
                    z.sizes() == at::IntArrayRef({m, 1024}) &&
                    b.sizes() == at::IntArrayRef({m, 8}) &&
                    a.sizes() == at::IntArrayRef({m, 8}),
                "Invalid Qwen4 GDN output geometry");
    auto launch4 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2048, 96, 64, 2048, 1024, 2, 8, 4>
          <<<dim3(97, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto launch8 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_split4_packed_kernel<G, 2048, 96, 64, 2048, 1024, 2, 8, 8>
          <<<dim3(97, row_blocks), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(bw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(z.data_ptr()),
              reinterpret_cast<half*>(b.data_ptr()),
              reinterpret_cast<half*>(a.data_ptr()), m);
    };
    auto launch_sk4 = [&](auto groups_tag) {
      constexpr int G = decltype(groups_tag)::value;
      gdn_input_splitk4_h2048_kernel<G><<<dim3(97, 4), 64, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(qw.data_ptr()),
          reinterpret_cast<const half*>(bw.data_ptr()),
          reinterpret_cast<half*>(qkv.data_ptr()),
          reinterpret_cast<half*>(z.data_ptr()),
          reinterpret_cast<half*>(b.data_ptr()),
          reinterpret_cast<half*>(a.data_ptr()), m);
    };
    if (m <= 8)
      launch_sk4(std::integral_constant<int, 1>{});
    else if (m <= 16)
      launch_sk4(std::integral_constant<int, 2>{});
    else if (m <= 24)
      launch_sk4(std::integral_constant<int, 3>{});
    else if (m <= 32)
      launch8(std::integral_constant<int, 2>{}, 2);
    else if (m <= 40)
      launch4(std::integral_constant<int, 3>{}, 2);
    else
      launch4(std::integral_constant<int, 4>{}, 2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_input_mtp_batch(torch::Tensor qkv, torch::Tensor idx_qk,
                         torch::Tensor x, torch::Tensor qw, torch::Tensor iw) {
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8/4 MTP batched QSA requires CUDA [2..64, 2048|2560]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "Qwen3.8 MTP batched QSA is SM70 only");
  for (const auto& t : {qkv, idx_qk, x, qw, iw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Qwen3.8 MTP batched QSA requires 16B-aligned FP16");
  }
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (k == 2560) {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({112, 160, 2, 32, 8}) &&
                    iw.sizes() == at::IntArrayRef({20, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 3584}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen3.8 QSA output geometry");
    auto launch = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_split4_packed_kernel<G, 2560, 112, 20>
          <<<dim3(132, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    if (m <= 8)
      qsa_input_8w_packed_m8_kernel<2560, 112, 20>
          <<<dim3(132, 1), 256, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    else if (m <= 16)
      launch(std::integral_constant<int, 2>{}, 1);
    else if (m <= 24)
      launch(std::integral_constant<int, 3>{}, 1);
    else if (m <= 32)
      launch(std::integral_constant<int, 4>{}, 1);
    else if (m <= 40)
      launch(std::integral_constant<int, 5>{}, 1);
    else
      launch(std::integral_constant<int, 4>{}, 2);
  } else {
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({80, 128, 2, 32, 8}) &&
                    iw.sizes() == at::IntArrayRef({20, 128, 2, 32, 8}),
                "Invalid Qwen4 packed QSA weight geometry");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                    idx_qk.sizes() == at::IntArrayRef({m, 640}),
                "Invalid Qwen4 QSA output geometry");
    auto launch4 = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_split4_packed_kernel<G, 2048, 80, 20, 4>
          <<<dim3(100, row_blocks), 128, 0, stream>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(qw.data_ptr()),
              reinterpret_cast<const half*>(iw.data_ptr()),
              reinterpret_cast<half*>(qkv.data_ptr()),
              reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    auto launch_sk4 = [&](auto groups_tag) {
      constexpr int G = decltype(groups_tag)::value;
      qsa_input_splitk4_h2048_kernel<G><<<dim3(100, 4), 64, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(qw.data_ptr()),
          reinterpret_cast<const half*>(iw.data_ptr()),
          reinterpret_cast<half*>(qkv.data_ptr()),
          reinterpret_cast<half*>(idx_qk.data_ptr()), m);
    };
    if (m <= 8)
      launch_sk4(std::integral_constant<int, 1>{});
    else if (m <= 16)
      launch_sk4(std::integral_constant<int, 2>{});
    else if (m <= 24)
      launch_sk4(std::integral_constant<int, 3>{});
    else if (m <= 32)
      launch_sk4(std::integral_constant<int, 4>{});
    else if (m <= 40)
      launch4(std::integral_constant<int, 3>{}, 2);
    else
      launch4(std::integral_constant<int, 4>{}, 2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_batch_impl(torch::Tensor router_out,
                                 torch::Tensor shared_out, torch::Tensor x,
                                 torch::Tensor rw, torch::Tensor sw,
                                 bool fp32_partials) {
  const int k = static_cast<int>(x.size(1));
  TORCH_CHECK(
      x.is_cuda() && x.dim() == 2 && (k == 2560 || k == 2048) &&
          x.size(0) >= 1 && x.size(0) <= (k == 2048 ? 64 : 8),
      "Qwen3.8/4 fused router+shared_up requires CUDA [1..8|64, 2048|2560]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  for (const auto& t : {router_out, shared_out, x, rw, sw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Expected 16B-aligned contiguous CUDA FP16 tensors");
  }
  const int m = static_cast<int>(x.size(0));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr());
  auto* rop = reinterpret_cast<half*>(router_out.data_ptr());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr());
  if (k == 2560) {
    const bool row_major = rw.sizes() == at::IntArrayRef({512, 2560});
    TORCH_CHECK(
        row_major || rw.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8}),
        "Invalid Qwen3.8 router weight geometry");
    TORCH_CHECK(sw.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}),
                "Invalid Qwen3.8 packed shared-up weight geometry");
    TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 512}) &&
                    shared_out.sizes() == at::IntArrayRef({m, 160}),
                "Invalid Qwen3.8 fused router+shared_up output geometry");
    if (fp32_partials) {
      if (row_major)
        router_shared_up_144cta_m8_kernel<true, float, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      else
        router_shared_up_144cta_m8_kernel<false, float, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    } else {
      if (row_major)
        router_shared_up_144cta_m8_kernel<true, half, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      else
        router_shared_up_144cta_m8_kernel<false, half, 2560, 5, 512>
            <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    }
  } else {
    const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
    TORCH_CHECK(
        row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
        "Invalid Qwen4 router weight geometry");
    TORCH_CHECK(sw.sizes() == at::IntArrayRef({8, 128, 2, 32, 8}),
                "Invalid Qwen4 packed shared-up weight geometry");
    TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 256}) &&
                    shared_out.sizes() == at::IntArrayRef({m, 128}),
                "Invalid Qwen4 fused router+shared_up output geometry");
    if (fp32_partials && m > 32 && m <= 64 &&
        ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0)) {
      float* part =
          sm70_u53_get_part_workspace(static_cast<int>(x.get_device()));
      if (part != nullptr) {
        if (row_major) {
          u53_router_shared_up_s1_kernel<true, kU53SplitK>
              <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
        } else {
          u53_router_shared_up_s1_kernel<false, kU53SplitK>
              <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
        }
        u53_router_shared_up_s2_out_kernel<kU53SplitK>
            <<<dim3(m * 3, 1), 128, 0, stream>>>(part, rop, sop, m);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
    }
    if (m <= 8) {
      // Zero-atomic 48-CTA single-wave kernel (256 threads/CTA) avoids the
      // 96-CTA wave tail and global split-K atomic fence of 144cta_m8.
      if (fp32_partials) {
        if (row_major)
          router_shared_up_batch_h2048_kernel<true, float, 1>
              <<<dim3(48, 1), 256, 0, stream>>>(xp, rwp, swp, rop, sop, m);
        else
          router_shared_up_batch_h2048_kernel<false, float, 1>
              <<<dim3(48, 1), 256, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      } else {
        if (row_major)
          router_shared_up_batch_h2048_kernel<true, half, 1>
              <<<dim3(48, 1), 256, 0, stream>>>(xp, rwp, swp, rop, sop, m);
        else
          router_shared_up_batch_h2048_kernel<false, half, 1>
              <<<dim3(48, 1), 256, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      }
    } else {
      auto launch_b = [&](auto rm_tag, auto part_tag, auto g_tag, int rb) {
        constexpr bool RM = decltype(rm_tag)::value;
        using P = decltype(part_tag);
        constexpr int G = decltype(g_tag)::value;
        router_shared_up_batch_h2048_kernel<RM, P, G>
            <<<dim3(48, rb), 256, 0, stream>>>(xp, rwp, swp, rop, sop, m);
      };
      auto dispatch_g = [&](auto rm_tag, auto part_tag) {
        // Reuse rw/sw across 16 or 32 rows per CTA instead of 8 rows (4x less
        // HBM traffic at M=64 and 1x single-pass reads at M=16..32).
        if (m <= 16) {
          launch_b(rm_tag, part_tag, std::integral_constant<int, 2>{}, 1);
        } else if (m <= 32) {
          launch_b(rm_tag, part_tag, std::integral_constant<int, 4>{}, 1);
        } else {
          launch_b(rm_tag, part_tag, std::integral_constant<int, 4>{},
                   (m + 31) / 32);
        }
      };
      if (fp32_partials) {
        if (row_major)
          dispatch_g(std::true_type{}, float{});
        else
          dispatch_g(std::false_type{}, float{});
      } else {
        if (row_major)
          dispatch_g(std::true_type{}, half{});
        else
          dispatch_g(std::false_type{}, half{});
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_batch(torch::Tensor router_out, torch::Tensor shared_out,
                            torch::Tensor x, torch::Tensor rw,
                            torch::Tensor sw) {
  router_shared_up_batch_impl(router_out, shared_out, x, rw, sw, false);
}

void router_shared_up_batch_fp32(torch::Tensor router_out,
                                 torch::Tensor shared_out, torch::Tensor x,
                                 torch::Tensor rw, torch::Tensor sw) {
  router_shared_up_batch_impl(router_out, shared_out, x, rw, sw, true);
}

void router_shared_up_top8_batch_fp32(torch::Tensor topk_weights,
                                      torch::Tensor topk_ids,
                                      torch::Tensor shared_out, torch::Tensor x,
                                      torch::Tensor rw, torch::Tensor sw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2048 &&
                  x.size(0) >= 1 && x.size(0) <= 64,
              "U5-3 fused router+shared_up+top8 requires CUDA [1..64, 2048]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  for (const auto& t : {shared_out, x, rw, sw}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kHalf &&
                    t.is_contiguous() && t.device() == x.device(),
                "Expected contiguous CUDA FP16 tensors on same device");
  }
  const int m = static_cast<int>(x.size(0));
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.is_contiguous() &&
                  topk_weights.device() == x.device() &&
                  topk_weights.sizes() == at::IntArrayRef({m, 8}),
              "Expected contiguous CUDA FP32 topk_weights [m, 8]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.is_contiguous() &&
                  topk_ids.device() == x.device() &&
                  topk_ids.sizes() == at::IntArrayRef({m, 8}),
              "Expected contiguous CUDA int32 topk_ids [m, 8]");
  TORCH_CHECK(shared_out.sizes() == at::IntArrayRef({m, 128}),
              "Expected shared_out [m, 128]");
  const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
  TORCH_CHECK(row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
              "Invalid Qwen4 router weight geometry");
  TORCH_CHECK(sw.sizes() == at::IntArrayRef({8, 128, 2, 32, 8}),
              "Invalid Qwen4 packed shared-up weight geometry");

  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr<at::Half>());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr<at::Half>());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr<at::Half>());
  float* part = sm70_u53_get_part_workspace(static_cast<int>(x.get_device()));
  TORCH_CHECK(part != nullptr, "Failed to allocate U5-3 scratch workspace");

  if (row_major) {
    u53_router_shared_up_s1_kernel<true, kU53SplitK>
        <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
  } else {
    u53_router_shared_up_s1_kernel<false, kU53SplitK>
        <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
  }
  u53_router_shared_up_s2_top8_kernel<kU53SplitK>
      <<<dim3(2 * m, 1), 64, 0, stream>>>(
          part, sop, topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>(),
          m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_top8_lpt_batch_fp32(torch::Tensor topk_weights,
                                          torch::Tensor topk_ids,
                                          torch::Tensor perm,
                                          torch::Tensor gids,
                                          torch::Tensor goff,
                                          torch::Tensor shared_out,
                                          torch::Tensor x, torch::Tensor rw,
                                          torch::Tensor sw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2048 &&
                  x.size(0) >= 1 && x.size(0) <= 64,
              "U5-6 fused router+shared_up+top8+lpt requires CUDA [1..64, 2048]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  for (const auto& t : {shared_out, x, rw, sw}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kHalf &&
                    t.is_contiguous() && t.device() == x.device(),
                "Expected contiguous CUDA FP16 tensors on same device");
  }
  const int m = static_cast<int>(x.size(0));
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.is_contiguous() &&
                  topk_weights.device() == x.device() &&
                  topk_weights.sizes() == at::IntArrayRef({m, 8}),
              "Expected contiguous CUDA FP32 topk_weights [m, 8]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.is_contiguous() &&
                  topk_ids.device() == x.device() &&
                  topk_ids.sizes() == at::IntArrayRef({m, 8}),
              "Expected contiguous CUDA int32 topk_ids [m, 8]");
  TORCH_CHECK(shared_out.sizes() == at::IntArrayRef({m, 128}),
              "Expected shared_out [m, 128]");
  const int num_slots = m * 8;
  TORCH_CHECK(num_slots <= 512, "U5-6 route plan needs at most 512 slots");
  for (const auto& t : {perm, gids, goff}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt &&
                    t.is_contiguous() && t.device() == x.device(),
                "Expected contiguous CUDA int32 route plan tensors");
  }
  TORCH_CHECK(perm.numel() == num_slots && gids.numel() == num_slots &&
                  goff.numel() == num_slots + 1,
              "Expected perm/gids [num_slots] and goff [num_slots + 1]");
  const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
  TORCH_CHECK(row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
              "Invalid Qwen4 router weight geometry");
  TORCH_CHECK(sw.sizes() == at::IntArrayRef({8, 128, 2, 32, 8}),
              "Invalid Qwen4 packed shared-up weight geometry");

  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr<at::Half>());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr<at::Half>());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr<at::Half>());
  float* part = sm70_u53_get_part_workspace(static_cast<int>(x.get_device()));
  TORCH_CHECK(part != nullptr, "Failed to allocate U5-6 scratch workspace");

  if (row_major) {
    u53_router_shared_up_s1_kernel<true, kU53SplitK>
        <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
  } else {
    u53_router_shared_up_s1_kernel<false, kU53SplitK>
        <<<dim3(16, kU53SplitK), 128, 0, stream>>>(xp, rwp, swp, part, m);
  }
  u56_router_shared_up_s2_top8_lpt_kernel<kU53SplitK>
      <<<dim3(m, 1, 1), 256, 0, stream>>>(
          part, sop, topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>(),
          perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_plan_e256(torch::Tensor router_out,
                                torch::Tensor shared_out, torch::Tensor weights,
                                torch::Tensor perm, torch::Tensor gids,
                                torch::Tensor goff, torch::Tensor counter,
                                torch::Tensor x, torch::Tensor rw,
                                torch::Tensor sw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2048 &&
                  x.size(0) >= 1 && x.size(0) <= 64,
              "Qwen4 fused router+shared_up+plan requires CUDA [1..64, 2048]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  for (const auto& t : {router_out, shared_out, x, rw, sw}) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Expected 16B-aligned contiguous CUDA FP16 tensors");
  }
  const int m = static_cast<int>(x.size(0));
  const int num_slots = m * 8;
  const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
  TORCH_CHECK(row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
              "Invalid Qwen4 router weight geometry");
  TORCH_CHECK(sw.sizes() == at::IntArrayRef({8, 128, 2, 32, 8}),
              "Invalid Qwen4 packed shared-up weight geometry");
  TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 256}) &&
                  shared_out.sizes() == at::IntArrayRef({m, 128}),
              "Invalid Qwen4 fused router+shared_up output geometry");
  TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() &&
                  weights.scalar_type() == at::kFloat &&
                  weights.sizes() == at::IntArrayRef({m, 8}),
              "weights must be contiguous CUDA float32 [m, 8]");
  TORCH_CHECK(perm.is_cuda() && perm.is_contiguous() &&
                  perm.scalar_type() == at::kInt && perm.numel() >= num_slots &&
                  gids.is_cuda() && gids.is_contiguous() &&
                  gids.scalar_type() == at::kInt && gids.numel() >= num_slots &&
                  goff.is_cuda() && goff.is_contiguous() &&
                  goff.scalar_type() == at::kInt &&
                  goff.numel() >= num_slots + 1 && counter.is_cuda() &&
                  counter.is_contiguous() &&
                  counter.scalar_type() == at::kInt && counter.numel() >= 1,
              "Invalid plan/counter tensors for router+shared_up+plan");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr());
  auto* rop = reinterpret_cast<half*>(router_out.data_ptr());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr());
  auto* wp = weights.data_ptr<float>();
  auto* pp = perm.data_ptr<int>();
  auto* gp = gids.data_ptr<int>();
  auto* op = goff.data_ptr<int>();
  auto* cp = counter.data_ptr<int>();
  auto launch = [&](auto rm_tag, auto g_tag, int rb) {
    constexpr bool RM = decltype(rm_tag)::value;
    constexpr int G = decltype(g_tag)::value;
    router_shared_up_plan_e256_h2048_kernel<RM, G>
        <<<dim3(48, rb), 256, 0, stream>>>(xp, rwp, swp, rop, sop, wp, pp, gp,
                                           op, cp, m);
  };
  auto dispatch = [&](auto rm_tag) {
    constexpr bool RM = decltype(rm_tag)::value;
    if (m <= 8) {
      if constexpr (!RM) {
        router_80cta_1hop_8slice_fast_kernel<false><<<80, 256, 0, stream>>>(
            xp, rwp, swp, rop, sop, wp, pp, gp, op, cp, m);
      } else {
        router_shared_up_plan_e256_h2048_m8_80cta_kernel<true>
            <<<80, 256, 0, stream>>>(xp, rwp, swp, rop, sop, wp, pp, gp, op, cp,
                                     m);
      }
    } else if (m <= 16) {
      launch(rm_tag, std::integral_constant<int, 2>{}, 1);
    } else if (m <= 32) {
      launch(rm_tag, std::integral_constant<int, 4>{}, 1);
    } else {
      launch(rm_tag, std::integral_constant<int, 4>{}, (m + 31) / 32);
    }
  };
  if (row_major)
    dispatch(std::true_type{});
  else
    dispatch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_plan_e256_q8(torch::Tensor router_out,
                                   torch::Tensor shared_out,
                                   torch::Tensor weights, torch::Tensor perm,
                                   torch::Tensor gids, torch::Tensor goff,
                                   torch::Tensor counter,
                                   torch::Tensor router_part, torch::Tensor x,
                                   torch::Tensor rw, torch::Tensor sw_q8,
                                   torch::Tensor sw_sc, int64_t router_splitk) {
  TORCH_CHECK(
      x.is_cuda() && x.dim() == 2 && x.size(1) == 2048 && x.size(0) >= 1 &&
          x.size(0) <= 8,
      "Qwen4 fused router+shared_up_q8+plan requires CUDA [1..8, 2048]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int m = static_cast<int>(x.size(0));
  const bool row_major = rw.sizes() == at::IntArrayRef({256, 2048});
  TORCH_CHECK(row_major || rw.sizes() == at::IntArrayRef({32, 32, 2, 4, 8, 8}),
              "Invalid Qwen4 router weight geometry");
  TORCH_CHECK(sw_q8.is_cuda() && sw_q8.is_contiguous() &&
                  sw_q8.scalar_type() == at::kByte &&
                  sw_q8.numel() == 256 * 2048,
              "Invalid sw_q8 geometry");
  TORCH_CHECK(sw_sc.is_cuda() && sw_sc.is_contiguous() &&
                  sw_sc.scalar_type() == at::kHalf &&
                  sw_sc.numel() == 16 * 16 * 2 * 8,
              "Invalid sw_sc geometry");
  TORCH_CHECK(router_splitk == 1 || router_splitk == 2,
              "router_splitk must be 1 or 2");
  if (router_splitk == 2) {
    TORCH_CHECK(router_part.is_cuda() && router_part.is_contiguous() &&
                    router_part.scalar_type() == at::kFloat &&
                    router_part.numel() >= 2 * 8 * 256,
                "Invalid router_part buffer");
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr());
  const auto* swp = sw_q8.data_ptr<uint8_t>();
  const auto* scp = reinterpret_cast<const half*>(sw_sc.data_ptr());
  auto* rpp = router_splitk == 2 ? router_part.data_ptr<float>() : nullptr;
  auto* rop = (router_splitk == 2 && router_out.numel() == 0)
                  ? nullptr
                  : reinterpret_cast<half*>(router_out.data_ptr());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr());
  auto* wp = weights.data_ptr<float>();
  auto* pp = perm.data_ptr<int>();
  auto* gp = gids.data_ptr<int>();
  auto* op = goff.data_ptr<int>();
  auto* cp = counter.data_ptr<int>();
  if (router_splitk == 2) {
    if (row_major) {
      router_shared_up_plan_e256_h2048_q8_kernel<true, 2>
          <<<80, 256, 0, stream>>>(xp, rwp, swp, scp, rpp, rop, sop, wp, pp, gp,
                                   op, cp, m);
    } else {
      router_shared_up_plan_e256_h2048_q8_kernel<false, 2>
          <<<80, 256, 0, stream>>>(xp, rwp, swp, scp, rpp, rop, sop, wp, pp, gp,
                                   op, cp, m);
    }
  } else {
    if (row_major) {
      router_shared_up_plan_e256_h2048_q8_kernel<true, 1>
          <<<48, 256, 0, stream>>>(xp, rwp, swp, scp, rpp, rop, sop, wp, pp, gp,
                                   op, cp, m);
    } else {
      router_shared_up_plan_e256_h2048_q8_kernel<false, 1>
          <<<48, 256, 0, stream>>>(xp, rwp, swp, scp, rpp, rop, sop, wp, pp, gp,
                                   op, cp, m);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_down_gated_add_f32(torch::Tensor out, torch::Tensor hidden_x,
                               torch::Tensor act_out, torch::Tensor down_w,
                               torch::Tensor gate_w, torch::Tensor routed_f32) {
  TORCH_CHECK(hidden_x.is_cuda() && hidden_x.dim() == 2 &&
                  hidden_x.size(1) == 2048 && hidden_x.size(0) >= 1 &&
                  hidden_x.size(0) <= 64,
              "Qwen4 shared_down_gated_add_f32 requires CUDA [1..64, 2048]");
  const c10::cuda::CUDAGuard guard(hidden_x.device());
  const int m = static_cast<int>(hidden_x.size(0));
  TORCH_CHECK(act_out.sizes() == at::IntArrayRef({m, 128}) &&
              down_w.sizes() == at::IntArrayRef({2048, 128}) &&
              gate_w.sizes() == at::IntArrayRef({1, 2048}) &&
              out.sizes() == at::IntArrayRef({m, 2048}) &&
              routed_f32.sizes() == at::IntArrayRef({m, 2048}));
  TORCH_CHECK(routed_f32.is_cuda() && routed_f32.is_contiguous() &&
              routed_f32.scalar_type() == at::kFloat);
  for (const auto& t : {out, hidden_x, act_out, down_w, gate_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == hidden_x.device() &&
                t.is_contiguous() && t.scalar_type() == at::kHalf &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  shared_down_gated_k128_m8_kernel<true>
      <<<dim3(64, (m + 7) / 8), 128, 0, stream>>>(
          reinterpret_cast<const half*>(hidden_x.data_ptr()),
          reinterpret_cast<const half*>(act_out.data_ptr()),
          reinterpret_cast<const half*>(down_w.data_ptr()),
          reinterpret_cast<const half*>(gate_w.data_ptr()),
          reinterpret_cast<half*>(out.data_ptr()), routed_f32.data_ptr<float>(),
          m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Pure SM70 CUDA single-warp (ZERO __syncthreads, ZERO smem) GDN delta-rule
// kernel for K=128, V=128. 1 warp (32 lanes x float4 = 128 K) owns BV V-rows,
// amortizing q/k L2-norm + gating across BV rows, using __stcs streaming
// 128-bit state stores to avoid L2 write-allocate traffic.
// ============================================================================
__device__ __forceinline__ float gdn_warp_sum_xor(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

template <int BV, bool PrecomputedGating, bool UseL2Norm, bool QuantizeBeta,
          bool ABIsHalf>
__global__ __launch_bounds__(32) void sm70_gdn_delta_rule_k128_v128_kernel(
    half* __restrict__ out, float* __restrict__ state,
    const half* __restrict__ mixed_qkv, const void* __restrict__ a_ptr,
    const void* __restrict__ b_ptr, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const int* __restrict__ cu_seqlens,
    const int* __restrict__ ssm_state_indices,
    const int* __restrict__ num_accepted_tokens, int H, int HV, int qkv_stride,
    int64_t stride_state_tok, int64_t stride_idx_seq, float scale, float beta,
    float threshold) {
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / HV;
  const int i_hv = i_nh - i_n * HV;
  const int i_h = i_hv / (HV / H);

  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  if (seq_T <= 0) return;

  const int init_t =
      (num_accepted_tokens != nullptr) ? (num_accepted_tokens[i_n] - 1) : 0;
  const int64_t init_state_idx =
      ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq + init_t];
  if (init_state_idx < 0) return;

  const int lane = threadIdx.x;
  const int v_base = blockIdx.x * BV;

  const int64_t hv_base_off =
      (static_cast<int64_t>(i_hv) * 128 + v_base) * 128 + lane * 4;
  float4 h[BV];
  const float* init_ptr =
      state + init_state_idx * stride_state_tok + hv_base_off;
#pragma unroll
  for (int vi = 0; vi < BV; ++vi) {
    h[vi] = __ldg(reinterpret_cast<const float4*>(init_ptr + vi * 128));
  }

  const int q_off = i_h * 128;
  const int k_off = (H + i_h) * 128;
  const int v_off = (2 * H) * 128 + i_hv * 128 + v_base;
  const float neg_exp_a_log =
      PrecomputedGating ? 0.0f : -expf(__ldg(A_log + i_hv));
  const float dt_b = PrecomputedGating ? 0.0f : __ldg(dt_bias + i_hv);

  for (int i_t = 0; i_t < seq_T; ++i_t) {
    const int tok = bos + i_t;
    const half* row_qkv = mixed_qkv + static_cast<size_t>(tok) * qkv_stride;

    const uint2 qraw =
        __ldg(reinterpret_cast<const uint2*>(row_qkv + q_off + lane * 4));
    const uint2 kraw =
        __ldg(reinterpret_cast<const uint2*>(row_qkv + k_off + lane * 4));
    const half* qh = reinterpret_cast<const half*>(&qraw);
    const half* kh = reinterpret_cast<const half*>(&kraw);
    float q0 = __half2float(qh[0]), q1 = __half2float(qh[1]);
    float q2 = __half2float(qh[2]), q3 = __half2float(qh[3]);
    float k0 = __half2float(kh[0]), k1 = __half2float(kh[1]);
    float k2 = __half2float(kh[2]), k3 = __half2float(kh[3]);

    if constexpr (UseL2Norm) {
      const float q_sq =
          gdn_warp_sum_xor(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
      const float k_sq =
          gdn_warp_sum_xor(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
      const float q_inv = scale / sqrtf(q_sq + 1e-6f);
      const float k_inv = 1.0f / sqrtf(k_sq + 1e-6f);
      q0 *= q_inv;
      q1 *= q_inv;
      q2 *= q_inv;
      q3 *= q_inv;
      k0 *= k_inv;
      k1 *= k_inv;
      k2 *= k_inv;
      k3 *= k_inv;
    } else {
      q0 *= scale;
      q1 *= scale;
      q2 *= scale;
      q3 *= scale;
    }

    float eg = 0.0f, bt = 0.0f;
    if (lane == 0) {
      const size_t gidx = static_cast<size_t>(tok) * HV + i_hv;
      float av, bv;
      if constexpr (ABIsHalf) {
        av = __half2float(__ldg(reinterpret_cast<const half*>(a_ptr) + gidx));
        bv = __half2float(__ldg(reinterpret_cast<const half*>(b_ptr) + gidx));
      } else {
        av = __ldg(reinterpret_cast<const float*>(a_ptr) + gidx);
        bv = __ldg(reinterpret_cast<const float*>(b_ptr) + gidx);
      }
      if constexpr (PrecomputedGating) {
        eg = expf(av);
        bt = bv;
      } else {
        const float x = av + dt_b;
        const float bx = beta * x;
        const float sp =
            (bx <= threshold) ? ((1.0f / beta) * logf(1.0f + expf(bx))) : x;
        eg = expf(neg_exp_a_log * sp);
        bt = 1.0f / (1.0f + expf(-bv));
        if constexpr (QuantizeBeta) {
          bt = __half2float(__float2half_rn(bt));
        }
      }
    }
    eg = __shfl_sync(0xffffffffu, eg, 0);
    bt = __shfl_sync(0xffffffffu, bt, 0);

    // Load BV v-values cooperatively (first BV lanes) and broadcast via
    // shuffle.
    float v_lane =
        (lane < BV) ? __half2float(__ldg(row_qkv + v_off + lane)) : 0.0f;

    const int64_t final_idx =
        ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq + i_t];
    float* dst_ptr = (final_idx >= 0)
                         ? (state + final_idx * stride_state_tok + hv_base_off)
                         : nullptr;
    half* out_row = out + (static_cast<size_t>(tok) * HV + i_hv) * 128 + v_base;

#pragma unroll
    for (int vi = 0; vi < BV; ++vi) {
      h[vi].x *= eg;
      h[vi].y *= eg;
      h[vi].z *= eg;
      h[vi].w *= eg;
      float kv =
          fmaf(h[vi].w, k3, fmaf(h[vi].z, k2, fmaf(h[vi].y, k1, h[vi].x * k0)));
      kv = gdn_warp_sum_xor(kv);
      const float v_val = __shfl_sync(0xffffffffu, v_lane, vi);
      const float delta = (v_val - kv) * bt;
      h[vi].x = fmaf(delta, k0, h[vi].x);
      h[vi].y = fmaf(delta, k1, h[vi].y);
      h[vi].z = fmaf(delta, k2, h[vi].z);
      h[vi].w = fmaf(delta, k3, h[vi].w);
      if (dst_ptr != nullptr) {
        __stcs(reinterpret_cast<float4*>(dst_ptr + vi * 128), h[vi]);
      }
      float ov =
          fmaf(h[vi].w, q3, fmaf(h[vi].z, q2, fmaf(h[vi].y, q1, h[vi].x * q0)));
      ov = gdn_warp_sum_xor(ov);
      if (lane == 0) {
        out_row[vi] = __float2half_rn(ov);
      }
    }
  }
}

void sm70_gdn_delta_rule_mixed_qkv_out(
    torch::Tensor out, torch::Tensor state, torch::Tensor mixed_qkv,
    torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor cu_seqlens,
    torch::Tensor ssm_state_indices,
    c10::optional<torch::Tensor> num_accepted_tokens, int64_t H, int64_t HV,
    double scale, double beta, double threshold, bool use_qk_l2norm,
    bool precomputed_gating, bool quantize_beta) {
  TORCH_CHECK(out.is_cuda() && state.is_cuda() && mixed_qkv.is_cuda());
  const c10::cuda::CUDAGuard guard(out.device());
  const int64_t N = cu_seqlens.numel() - 1;
  if (N <= 0 || HV <= 0) return;
  TORCH_CHECK(H > 0 && HV % H == 0);
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous());
  TORCH_CHECK(state.scalar_type() == at::kFloat &&
              reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0);
  TORCH_CHECK(mixed_qkv.scalar_type() == at::kHalf &&
              mixed_qkv.stride(1) == 1 && mixed_qkv.stride(0) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) % 8 == 0);
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt &&
              cu_seqlens.is_contiguous());
  TORCH_CHECK(ssm_state_indices.scalar_type() == at::kInt);
  const int64_t stride_idx_seq = ssm_state_indices.stride(0);
  const int* acc_ptr = nullptr;
  if (num_accepted_tokens.has_value() && num_accepted_tokens->defined()) {
    TORCH_CHECK(num_accepted_tokens->scalar_type() == at::kInt &&
                num_accepted_tokens->is_contiguous());
    acc_ptr = num_accepted_tokens->data_ptr<int>();
  }
  const bool ab_half = (a.scalar_type() == at::kHalf);
  TORCH_CHECK(a.scalar_type() == b.scalar_type() &&
              (ab_half || a.scalar_type() == at::kFloat));
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous());
  const float* a_log_p = nullptr;
  const float* dtb_p = nullptr;
  torch::Tensor a_log_f32, dtb_f32;
  if (!precomputed_gating) {
    a_log_f32 = (A_log.scalar_type() == at::kFloat && A_log.is_contiguous())
                    ? A_log
                    : A_log.to(torch::kFloat).contiguous();
    dtb_f32 = (dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous())
                  ? dt_bias
                  : dt_bias.to(torch::kFloat).contiguous();
    a_log_p = a_log_f32.data_ptr<float>();
    dtb_p = dtb_f32.data_ptr<float>();
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  // Select BV to saturate 80 V100 SMs while amortizing q/k L2 norm:
  // N=1 (8 heads): BV=2 -> 512 warps; N=2..4: BV=4 -> 512..1024 warps;
  // N>=5: BV=8 -> >=640 warps with 8x q/k amortization.
  const int bv = (N * HV <= 8) ? 2 : (N * HV <= 32 ? 4 : 8);
#define LAUNCH_GDN_BV(BVv, PG, L2, QB, ABH)                                  \
  sm70_gdn_delta_rule_k128_v128_kernel<BVv, PG, L2, QB, ABH>                 \
      <<<dim3(128 / BVv, static_cast<unsigned>(N * HV)), 32, 0, stream>>>(   \
          reinterpret_cast<half*>(out.data_ptr()), state.data_ptr<float>(),  \
          reinterpret_cast<const half*>(mixed_qkv.data_ptr()), a.data_ptr(), \
          b.data_ptr(), a_log_p, dtb_p, cu_seqlens.data_ptr<int>(),          \
          ssm_state_indices.data_ptr<int>(), acc_ptr, (int)H, (int)HV,       \
          (int)mixed_qkv.stride(0), state.stride(0), stride_idx_seq,         \
          (float)scale, (float)beta, (float)threshold)
#define LAUNCH_GDN(PG, L2, QB, ABH)      \
  do {                                   \
    if (bv == 2)                         \
      LAUNCH_GDN_BV(2, PG, L2, QB, ABH); \
    else if (bv == 4)                    \
      LAUNCH_GDN_BV(4, PG, L2, QB, ABH); \
    else                                 \
      LAUNCH_GDN_BV(8, PG, L2, QB, ABH); \
  } while (0)
  if (precomputed_gating) {
    if (use_qk_l2norm) {
      if (ab_half)
        LAUNCH_GDN(true, true, false, true);
      else
        LAUNCH_GDN(true, true, false, false);
    } else {
      if (ab_half)
        LAUNCH_GDN(true, false, false, true);
      else
        LAUNCH_GDN(true, false, false, false);
    }
  } else {
    if (use_qk_l2norm) {
      if (quantize_beta) {
        if (ab_half)
          LAUNCH_GDN(false, true, true, true);
        else
          LAUNCH_GDN(false, true, true, false);
      } else {
        if (ab_half)
          LAUNCH_GDN(false, true, false, true);
        else
          LAUNCH_GDN(false, true, false, false);
      }
    } else {
      if (quantize_beta) {
        if (ab_half)
          LAUNCH_GDN(false, false, true, true);
        else
          LAUNCH_GDN(false, false, true, false);
      } else {
        if (ab_half)
          LAUNCH_GDN(false, false, false, true);
        else
          LAUNCH_GDN(false, false, false, false);
      }
    }
  }
#undef LAUNCH_GDN
#undef LAUNCH_GDN_BV
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen38_router_shared_up_batch_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_batch_fp32_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_top8_batch_fp32_sm70_out("
      "Tensor(a!) topk_weights, Tensor(b!) topk_ids, Tensor(c!) shared_out, "
      "Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_top8_lpt_batch_fp32_sm70_out("
      "Tensor(a!) topk_weights, Tensor(b!) topk_ids, Tensor(c!) perm, "
      "Tensor(d!) gids, Tensor(e!) goff, Tensor(f!) shared_out, "
      "Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_plan_e256_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor(c!) weights, Tensor(d!) perm, "
      "Tensor(e!) gids, Tensor(f!) goff, Tensor(g!) counter, "
      "Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_plan_e256_q8_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor(c!) weights, Tensor(d!) perm, "
      "Tensor(e!) gids, Tensor(f!) goff, Tensor(g!) counter, "
      "Tensor(h!) router_part, Tensor x, Tensor rw, Tensor sw_q8, "
      "Tensor sw_sc, int router_splitk) -> ()");
  m.def(
      "qwen38_shared_up_batch_sm70_out(Tensor(a!) out, Tensor(b!) partial, "
      "Tensor x, Tensor packed) -> ()");
  m.def(
      "qwen38_shared_up_batch_fp32_sm70_out(Tensor(a!) out, Tensor(b!) "
      "partial, "
      "Tensor x, Tensor packed) -> ()");
  m.def(
      "qwen38_shared_gate_mul_sm70_out(Tensor(a!) out, Tensor logits, "
      "Tensor source) -> ()");
  m.def(
      "qwen38_shared_gate_dot_mul_sm70_out(Tensor(a!) inout, Tensor x, "
      "Tensor gate_w) -> ()");
  m.def(
      "qwen38_shared_down_gated_sm70_out(Tensor(a!) out, Tensor hidden_x, "
      "Tensor act_out, Tensor down_w, Tensor gate_w) -> ()");
  m.def(
      "qwen38_shared_down_gated_add_f32_sm70_out(Tensor(a!) out, Tensor "
      "hidden_x, Tensor act_out, Tensor down_w, Tensor gate_w, "
      "Tensor(b!) routed_f32) -> ()");
  m.def(
      "sm70_gdn_delta_rule_mixed_qkv_out(Tensor(a!) out, Tensor(b!) state, "
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor cu_seqlens, Tensor ssm_state_indices, "
      "Tensor? num_accepted_tokens, int H, int HV, float scale, float beta, "
      "float threshold, bool use_qk_l2norm, bool precomputed_gating, "
      "bool quantize_beta) -> ()");
  m.def(
      "qwen38_router_batch_sm70_out(Tensor(a!) out, Tensor x, Tensor packed) "
      "-> ()");
  m.def(
      "qwen38_dense_batch_sm70_out(Tensor(a!) out, Tensor x, Tensor weight) -> "
      "()");
  m.def(
      "qwen38_gdn_input_batch_sm70_out(Tensor(a!) qkv, Tensor(b!) z, "
      "Tensor(c!) b, Tensor(d!) a, Tensor x, Tensor qw, Tensor bw) -> ()");
  m.def(
      "qwen38_gdn_input_mtp_batch_sm70_out(Tensor(a!) qkv, Tensor(b!) z, "
      "Tensor(c!) b, Tensor(d!) a, Tensor x, Tensor qw, Tensor bw) -> ()");
  m.def(
      "qwen38_qsa_input_batch_sm70_out(Tensor(a!) qkv, Tensor(b!) idx_qk, "
      "Tensor x, Tensor qw, Tensor iw) -> ()");
  m.def(
      "qwen38_qsa_input_mtp_batch_sm70_out(Tensor(a!) qkv, Tensor(b!) idx_qk, "
      "Tensor x, Tensor qw, Tensor iw) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen38_router_shared_up_batch_sm70_out", &router_shared_up_batch);
  m.impl("qwen38_router_shared_up_batch_fp32_sm70_out",
         &router_shared_up_batch_fp32);
  m.impl("qwen38_router_shared_up_top8_batch_fp32_sm70_out",
         &router_shared_up_top8_batch_fp32);
  m.impl("qwen38_router_shared_up_top8_lpt_batch_fp32_sm70_out",
         &router_shared_up_top8_lpt_batch_fp32);
  m.impl("qwen38_router_shared_up_plan_e256_sm70_out",
         &router_shared_up_plan_e256);
  m.impl("qwen38_router_shared_up_plan_e256_q8_sm70_out",
         &router_shared_up_plan_e256_q8);
  m.impl("qwen38_shared_up_batch_sm70_out", &shared_up_batch);
  m.impl("qwen38_shared_up_batch_fp32_sm70_out", &shared_up_batch_fp32);
  m.impl("qwen38_shared_gate_mul_sm70_out", &shared_gate_mul);
  m.impl("qwen38_shared_gate_dot_mul_sm70_out", &shared_gate_dot_mul);
  m.impl("qwen38_shared_down_gated_sm70_out", &shared_down_gated);
  m.impl("qwen38_shared_down_gated_add_f32_sm70_out",
         &shared_down_gated_add_f32);
  m.impl("sm70_gdn_delta_rule_mixed_qkv_out",
         &sm70_gdn_delta_rule_mixed_qkv_out);
  m.impl("qwen38_router_batch_sm70_out", &router_batch);
  m.impl("qwen38_dense_batch_sm70_out", &dense_batch);
  m.impl("qwen38_gdn_input_batch_sm70_out", &gdn_input_batch);
  m.impl("qwen38_gdn_input_mtp_batch_sm70_out", &gdn_input_mtp_batch);
  m.impl("qwen38_qsa_input_batch_sm70_out", &qsa_input_batch);
  m.impl("qwen38_qsa_input_mtp_batch_sm70_out", &qsa_input_mtp_batch);
}
