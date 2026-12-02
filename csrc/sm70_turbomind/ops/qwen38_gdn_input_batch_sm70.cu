// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Checkpoint-FP16 Qwen3.8 TP4 GDN/QSA/MoE batch projections for SM70.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>
#include <type_traits>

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
template <bool Packed, int Groups>
__global__ __launch_bounds__(64, 8) void gdn_input_batch_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * 2 + warp;
  if (global_warp >= 131) return;
  const int row_offset = blockIdx.y * 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  float acc[Groups][8] = {};

  if (global_warp < 128) {
    const int tile = global_warp;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * 2560 * 32;
#pragma unroll 16
    for (int g = 0; g < 160; ++g) {
      uint4 lo, hi;
      if constexpr (Packed) {
        lo = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
        hi =
            __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
      } else {
        lo = __ldcs(reinterpret_cast<const uint4*>(w + col * 2560 + g * 16));
        hi =
            __ldcs(reinterpret_cast<const uint4*>(w + col * 2560 + g * 16 + 8));
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
          if (outcol < 2560)
            qkv[static_cast<size_t>(rr) * 2560 + outcol] = value;
          else
            z[static_cast<size_t>(rr) * 1536 + outcol - 2560] = value;
        }
      }
    }
  } else {
    const int ba_tile = global_warp - 128;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 10
    for (int g = split * 40; g < (split + 1) * 40; ++g) {
      uint4 lo, hi;
      if constexpr (Packed) {
        lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
        hi = *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
      } else {
        lo = *reinterpret_cast<const uint4*>(bw + col * 2560 + g * 16);
        hi = *reinterpret_cast<const uint4*>(bw + col * 2560 + g * 16 + 8);
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
          if (cc < 12)
            b_out[rr * 12 + cc] = __float2half_rn(value);
          else
            a_out[rr * 12 + cc - 12] = __float2half_rn(value);
        }
      }
    }
  }
}

// Fused QSA qkv_proj [3584, 2560] (112 N32 tiles) + index_qk_proj [640, 2560]
// (20 N32 tiles) = 132 warps = 66 2-warp CTAs in one wave on 80 V100 SMs.
template <bool Packed, int Groups>
__global__ __launch_bounds__(64, 8) void qsa_input_batch_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * 2 + warp;
  const bool is_idx = global_warp >= 112;
  const int tile = is_idx ? (global_warp - 112) : global_warp;
  const int row_offset = blockIdx.y * 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * 2560 * 32;
  float acc[Groups][8] = {};

#pragma unroll 16
  for (int g = 0; g < 160; ++g) {
    uint4 lo, hi;
    if constexpr (Packed) {
      lo = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
      hi = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
    } else {
      lo = __ldcs(reinterpret_cast<const uint4*>(w + col * 2560 + g * 16));
      hi = __ldcs(reinterpret_cast<const uint4*>(w + col * 2560 + g * 16 + 8));
    }
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
  const int out_stride = is_idx ? 640 : 3584;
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

// Multi-group 80-CTA output projection ([m, 1536] x [2560, 1536]^T -> [m,
// 2560]): 4 warps/CTA cover 32 output columns (80 * 32 = 2560), streaming the
// 7.86 MB weight matrix once across all M groups while preserving the exact
// 4-partition K384 FP32 reduction tree.
template <int Groups>
__global__ __launch_bounds__(128, 4) void dense_batch_out_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const int col_tile = blockIdx.x * 4 + warp;
  const int col = col_tile * 8 + r;
  const int row_offset = blockIdx.y * 32;
  float acc[Groups][8] = {};
#pragma unroll 6
  for (int g = split * 24; g < (split + 1) * 24; ++g) {
    const half* w = weight + static_cast<size_t>(col) * 1536 + g * 16;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w));
    const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * 1536 + g * 16;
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
        output[static_cast<size_t>(rr) * 2560 + cc] = __float2half_rn(value);
      }
    }
  }
}

// 8-warp K-split batch router for M <= 8: 64 CTAs x 8 warps = 512 warps
// across 64 SMs (5 K16 steps per warp instead of 40), keeping FP16 weights
// and FP32 accumulation with only 2 KB smem and 1 __syncthreads.
template <bool RowMajor>
__global__ __launch_bounds__(256, 4) void router_split_quad_8w_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  __shared__ float smem[8][8][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col_tile = blockIdx.x;
  const int split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  float acc[8] = {};
  const int g_begin = warp * 5;
#pragma unroll
  for (int kg = 0; kg < 5; ++kg) {
    const int g = g_begin + kg;
    const half* weights;
    if constexpr (RowMajor)
      weights = w + (col_tile * 8 + r) * 2560 + split * 640 + g * 16;
    else
      weights = w + (col_tile * 40 * 64 + g * 64 + split * 8 + r) * 8;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
    const uint4 hi = __ldcs(
        reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
    uint4 a = {}, b = {};
    if (r < m) {
      const half* input =
          x + static_cast<size_t>(r) * 2560 + split * 640 + g * 16;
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
      float sum = smem[0][rr][cc];
#pragma unroll
      for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, smem[k][rr][cc]);
      out[rr * 512 + col_tile * 8 + cc] = __float2half_rn(sum);
    }
  }
}

template <bool RowMajor, int Groups>
__global__ __launch_bounds__(32, 8) void router_split_quad_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  const int lane = threadIdx.x;
  const int col_tile = blockIdx.x;
  const int row_offset = blockIdx.y * 32;
  const int split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  float acc[Groups][8] = {};
#pragma unroll 10
  for (int g = 0; g < 40; ++g) {
    const half* weights;
    if constexpr (RowMajor)
      weights = w + (col_tile * 8 + r) * 2560 + split * 640 + g * 16;
    else
      weights = w + (col_tile * 40 * 64 + g * 64 + split * 8 + r) * 8;
    const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
    const uint4 hi = __ldcs(
        reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = {}, b = {};
      if (row < m) {
        const half* input =
            x + static_cast<size_t>(row) * 2560 + split * 640 + g * 16;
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
      if (split == 0 && rr < m) out[rr * 512 + cc] = __float2half_rn(value);
    }
  }
}

__device__ __forceinline__ float partial_float(half value) {
  return __half2float(value);
}
__device__ __forceinline__ float partial_float(float value) { return value; }

// The shared expert's original cuBLASLt projection uses eight K320
// partitions. Launch 20 CTAs per 8-row group (one N8 gate+up quad-tile per
// CTA) with 8 warps x 4 intra-warp quad K-splits (32-way K-split, 5 K-groups
// per lane), reducing the 4 quad sub-splits in registers to preserve the exact
// 8 K320 partitions and left-to-right split sum using only one __syncthreads.
template <typename Partial>
__global__ __launch_bounds__(256, 4) void shared_up_fused_silu_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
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
  const int g_begin = split * 20 + q_split * 5;
#pragma unroll
  for (int kg = 0; kg < 5; ++kg) {
    const int g = g_begin + kg;
    const int off_g = (tile * 160 + g) * 512 + col * 8;
    const int off_u = ((tile + 5) * 160 + g) * 512 + col * 8;
    const uint4 lo_g = __ldcs(reinterpret_cast<const uint4*>(w + off_g));
    const uint4 hi_g = __ldcs(reinterpret_cast<const uint4*>(w + off_g + 256));
    const uint4 lo_u = __ldcs(reinterpret_cast<const uint4*>(w + off_u));
    const uint4 hi_u = __ldcs(reinterpret_cast<const uint4*>(w + off_u + 256));
    uint4 a = {}, b = {};
    if (row < m) {
      a = __ldg(reinterpret_cast<const uint4*>(x + row * 2560 + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x + row * 2560 + g * 16 + 8));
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
      out[(row_base + rr_t) * 160 + blockIdx.x * 8 + cc_t] =
          __hmul(activated, up_h);
    }
  }
}

__device__ unsigned g_shared_up_80cta_done[5];
__device__ float g_shared_up_80cta_buf[8 * 8 * 320];

// 80-CTA (10 tiles x 8 K320 splits) 100%-coalesced shared_up + fused SiLU*up
// for M <= 8. Every warp reads all 32 contiguous columns per K-group; the 16th
// CTA arriving on each 32-col gate+up tile reduces splits 0..7 left-to-right.
template <typename Partial>
__global__ __launch_bounds__(128, 4) void shared_up_80cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ out, int m) {
  __shared__ float smem[4][8][32];
  __shared__ bool is_last;
  const int tile10 = blockIdx.x % 10;
  const int k_split = blockIdx.x / 10;  // 0..7 (each = 20 K-groups = K320)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = quad * 8 + r;
  float acc[8] = {};
  const int g_begin = k_split * 20 + warp * 5;
#pragma unroll
  for (int kg = 0; kg < 5; ++kg) {
    const int g = g_begin + kg;
    const int off = (tile10 * 160 + g) * 512 + col * 8;
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(w + off));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(w + off + 256));
    uint4 a = {}, b = {};
    if (r < m) {
      a = __ldg(reinterpret_cast<const uint4*>(x + r * 2560 + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x + r * 2560 + g * 16 + 8));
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
        (static_cast<size_t>(k_split) * 8 + rr) * 320 + tile10 * 32 + cc;
    if constexpr (std::is_same_v<Partial, half>) {
      g_shared_up_80cta_buf[p_off] = __half2float(__float2half_rn(s));
    } else {
      g_shared_up_80cta_buf[p_off] = s;
    }
  }
  __threadfence();
  __syncthreads();
  const int tile5 = tile10 >= 5 ? tile10 - 5 : tile10;
  if (threadIdx.x == 0) {
    unsigned prev = atomicAdd(&g_shared_up_80cta_done[tile5], 1u);
    is_last = (prev == 15u);
    if (is_last) g_shared_up_80cta_done[tile5] = 0u;
  }
  __syncthreads();
  if (!is_last) return;
  for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
    const int rr = idx >> 5, cc = idx & 31;
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const size_t base_off = (static_cast<size_t>(s) * 8 + rr) * 320;
      gate = __fadd_rn(
          gate, __ldcg(g_shared_up_80cta_buf + base_off + tile5 * 32 + cc));
      up = __fadd_rn(
          up, __ldcg(g_shared_up_80cta_buf + base_off + (tile5 + 5) * 32 + cc));
    }
    const half gate_h = __float2half_rn(gate);
    const half up_h = __float2half_rn(up);
    const float value = __half2float(gate_h);
    const half activated =
        __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
    out[rr * 160 + tile5 * 32 + cc] = __hmul(activated, up_h);
  }
}

// 144 CTAs x 128 threads (4 warps/CTA, <= 1.8 CTAs/SM -> single wave on V100):
//   - CTAs 0..79: 10 tiles x 8 K320 splits for shared_up + SiLU*up (coalesced).
//   - CTAs 80..143: 64 N8-tiles for router (4 warps x 10 K-groups, zero
//   atomics).
// Both halves share x[M, 2560] in L2 and eliminate 48 kernel launches/round.
template <bool RowMajor, typename Partial>
__global__ __launch_bounds__(128, 4) void router_shared_up_144cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  __shared__ float smem[4][8][32];
  __shared__ bool is_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  if (blockIdx.x < 80) {
    const int tile10 = blockIdx.x % 10;
    const int k_split = blockIdx.x / 10;
    const int col = quad * 8 + r;
    float acc[8] = {};
    const int g_begin = k_split * 20 + warp * 5;
#pragma unroll
    for (int kg = 0; kg < 5; ++kg) {
      const int g = g_begin + kg;
      const int off = (tile10 * 160 + g) * 512 + col * 8;
      const uint4 lo = __ldg(reinterpret_cast<const uint4*>(sw + off));
      const uint4 hi = __ldg(reinterpret_cast<const uint4*>(sw + off + 256));
      uint4 a = {}, b = {};
      if (r < m) {
        a = __ldg(reinterpret_cast<const uint4*>(x + r * 2560 + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(x + r * 2560 + g * 16 + 8));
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
          (static_cast<size_t>(k_split) * 8 + rr) * 320 + tile10 * 32 + cc;
      if constexpr (std::is_same_v<Partial, half>) {
        g_shared_up_80cta_buf[p_off] = __half2float(__float2half_rn(s));
      } else {
        g_shared_up_80cta_buf[p_off] = s;
      }
    }
    __threadfence();
    __syncthreads();
    const int tile5 = tile10 >= 5 ? tile10 - 5 : tile10;
    if (threadIdx.x == 0) {
      unsigned prev = atomicAdd(&g_shared_up_80cta_done[tile5], 1u);
      is_last = (prev == 15u);
      if (is_last) g_shared_up_80cta_done[tile5] = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    for (int idx = threadIdx.x; idx < total_elems; idx += 128) {
      const int rr = idx >> 5, cc = idx & 31;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const size_t base_off = (static_cast<size_t>(s) * 8 + rr) * 320;
        gate = __fadd_rn(
            gate, __ldcg(g_shared_up_80cta_buf + base_off + tile5 * 32 + cc));
        up = __fadd_rn(up, __ldcg(g_shared_up_80cta_buf + base_off +
                                  (tile5 + 5) * 32 + cc));
      }
      const half gate_h = __float2half_rn(gate);
      const half up_h = __float2half_rn(up);
      const float value = __half2float(gate_h);
      const half activated =
          __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
      shared_out[rr * 160 + tile5 * 32 + cc] = __hmul(activated, up_h);
    }
  } else {
    const int col_tile = blockIdx.x - 80;
    const int split = quad;
    float acc[8] = {};
    const int g_begin = warp * 10;
#pragma unroll 5
    for (int kg = 0; kg < 10; ++kg) {
      const int g = g_begin + kg;
      const half* weights;
      if constexpr (RowMajor)
        weights = rw + (col_tile * 8 + r) * 2560 + split * 640 + g * 16;
      else
        weights = rw + (col_tile * 40 * 64 + g * 64 + split * 8 + r) * 8;
      const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(weights));
      const uint4 hi = __ldcs(
          reinterpret_cast<const uint4*>(weights + (RowMajor ? 8 : 32 * 8)));
      uint4 a = {}, b = {};
      if (r < m) {
        const half* input =
            x + static_cast<size_t>(r) * 2560 + split * 640 + g * 16;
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
        router_out[rr * 512 + col_tile * 8 + cc] =
            __float2half_rn(__fadd_rn(s01, s23));
      }
    }
  }
}

__global__ __launch_bounds__(320) void shared_gate_mul_kernel(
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
  const size_t off = static_cast<size_t>(row) * 2560 + tid * 8;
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

__global__ __launch_bounds__(320) void shared_gate_dot_mul_kernel(
    half* __restrict__ inout, const half* __restrict__ x,
    const half* __restrict__ gate_w) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t off = static_cast<size_t>(row) * 2560 + tid * 8;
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
  __shared__ float s_warp[10];
  __shared__ half s_factor;
  if (lane == 0) s_warp[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float tot = s_warp[0];
#pragma unroll
    for (int w = 1; w < 10; ++w) tot = __fadd_rn(tot, s_warp[w]);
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

template <int K_DOWN>
__global__ __launch_bounds__(128, 4) void shared_down_gated_m1_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  float gsum = 0.0f;
#pragma unroll
  for (int item = 0; item < 20; ++item) {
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

template <int K_DOWN, int Groups = 1>
__global__ __launch_bounds__(64, 8) void shared_down_gated_batch_kernel(
    const half* __restrict__ hidden_x, const half* __restrict__ act_out,
    const half* __restrict__ down_w, const half* __restrict__ gate_w,
    half* __restrict__ out, int m) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int col_base = blockIdx.x * 32;
  const int row_base = blockIdx.y * (Groups * 8);
  const int gm = max(0, min(Groups * 8, m - row_base));

  __shared__ half gate_s[Groups * 8];
  __shared__ __align__(16) half act_s[Groups * 8][K_DOWN + 8];
  __shared__ float red[Groups][8][32];

  uint4 gw[10];
#pragma unroll
  for (int s = 0; s < 10; ++s)
    gw[s] = __ldg(reinterpret_cast<const uint4*>(gate_w + (s * 32 + lane) * 8));

  for (int rr = warp; rr < gm; rr += 2) {
    const half* xrow = hidden_x + static_cast<size_t>(row_base + rr) * 2560;
    float gsum = 0.0f;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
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
          out[static_cast<size_t>(row_base + rr) * 2560 + col_base + cc] =
              __hmul(dv, gate_s[rr]);
        }
      }
    }
  }
}

template <int Groups>
__global__ __launch_bounds__(128, 4) void gdn_input_split4_packed_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  float acc[Groups][8] = {};

  if (blockIdx.x < 128) {
    __shared__ float smem[4][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * 2560 * 32;
#pragma unroll 8
    for (int g = warp * 40; g < (warp + 1) * 40; ++g) {
      const uint4 lo =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
      const uint4 hi =
          __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
          if (tile < 80)
            qkv[static_cast<size_t>(rr) * 2560 + outcol] = value;
          else
            z[static_cast<size_t>(rr) * 1536 + outcol - 2560] = value;
        }
      }
    }
  } else if (warp < 3) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 10
    for (int g = split * 40; g < (split + 1) * 40; ++g) {
      const uint4 lo = *reinterpret_cast<const uint4*>(bw + (g * 64 + col) * 8);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(bw + (g * 64 + 32 + col) * 8);
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int row = row_offset + p * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < m) {
          const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
          if (cc < 12)
            b_out[rr * 12 + cc] = __float2half_rn(value);
          else
            a_out[rr * 12 + cc - 12] = __float2half_rn(value);
        }
      }
    }
  }
}

template <int Groups>
__global__ __launch_bounds__(128, 4) void qsa_input_split4_packed_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  __shared__ float smem[4][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= 112;
  const int tile = is_idx ? (blockIdx.x - 112) : blockIdx.x;
  const int row_offset = blockIdx.y * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * 2560 * 32;
  float acc[Groups][8] = {};

#pragma unroll 8
  for (int g = warp * 40; g < (warp + 1) * 40; ++g) {
    const uint4 lo =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    const uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = row_offset + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < m) {
        const half* input = x + static_cast<size_t>(row) * 2560 + g * 16;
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
  const int out_stride = is_idx ? 640 : 3584;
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

// Zero-VRAM 100%-coalesced 128B-load + tiny-smem + Tensor-Core GDN_MMA output
// projection for 1 <= M <= 8 ([M, 1536] x [2560, 1536]^T -> [M, 2560]).
// Every warp loads 8 rows x 64 FP16 (1024B = 8 full 128B cache lines, zero
// overfetch!) via 2 coalesced __ldcs uint4 loads into per-warp s_w[8][72], then
// runs 4 GDN_MMA Tensor Core ops covering all 64 K elements in 1 step!
template <int KSplit, int MinBlocks = 4>
__global__
__launch_bounds__(KSplit * 32, MinBlocks) void dense_batch_out_smem_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int m) {
  static_assert(24 % KSplit == 0, "KSplit must divide 24");
  constexpr int kTiles = 24 / KSplit;
  union Smem {
    __align__(16) half w[KSplit][8][72];
    float red[KSplit][8][9];
  };
  __shared__ Smem sm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col_tile = blockIdx.x;
  const int col_base = col_tile * 8;
  const int load_r = lane >> 3;
  const int load_c = (lane & 7) * 8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (lane >> 2) & 3;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * 1536) : nullptr;
  const half* w0_ptr =
      weight + static_cast<size_t>(col_base + load_r) * 1536 + load_c;
  const half* w1_ptr =
      weight + static_cast<size_t>(col_base + load_r + 4) * 1536 + load_c;

  float acc[8] = {};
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
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (act_row) {
      a = __ldg(reinterpret_cast<const uint4*>(x_row + k0 + split * 16));
      b = __ldg(reinterpret_cast<const uint4*>(x_row + k0 + split * 16 + 8));
    }
    GDN_MMA(acc, a.x, a.y, lo.x, lo.y);
    GDN_MMA(acc, a.z, a.w, lo.z, lo.w);
    GDN_MMA(acc, b.x, b.y, hi.x, hi.y);
    GDN_MMA(acc, b.z, b.w, hi.z, hi.w);
    __syncwarp();
    u0 = u0_n;
    u1 = u1_n;
  }
  __syncthreads();
  const int base = lane & ~12;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    float value = __shfl_sync(0xffffffff, acc[i], base);
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      value =
          __fadd_rn(value, __shfl_sync(0xffffffff, acc[i], base | (s << 2)));
    }
    if (split == 0) sm.red[warp][rr][cc] = value;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int rr = threadIdx.x >> 3, cc = threadIdx.x & 7;
    if (rr < m) {
      float sum = sm.red[0][rr][cc];
#pragma unroll
      for (int k = 1; k < KSplit; ++k) sum = __fadd_rn(sum, sm.red[k][rr][cc]);
      output[static_cast<size_t>(rr) * 2560 + col_base + cc] =
          __float2half_rn(sum);
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined GDN input projection for M <= 8.
__global__ __launch_bounds__(256, 2) void gdn_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ bw, half* __restrict__ qkv, half* __restrict__ z,
    half* __restrict__ b_out, half* __restrict__ a_out, int m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * 2560) : nullptr;
  float acc[8] = {};

  if (blockIdx.x < 128) {
    __shared__ float smem[8][8][33];
    const int tile = blockIdx.x;
    const int col = quad * 8 + r;
    const half* w = qw + static_cast<size_t>(tile) * 2560 * 32;
    const int g0 = warp * 20;
    uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
    uint4 hi =
        __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
    for (int ks = 0; ks < 20; ++ks) {
      const int g = g0 + ks;
      uint4 lo_n = lo, hi_n = hi;
      if (ks + 1 < 20) {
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
      if (tile < 80)
        qkv[static_cast<size_t>(warp) * 2560 + outcol] = value;
      else
        z[static_cast<size_t>(warp) * 1536 + outcol - 2560] = value;
    }
  } else if (warp < 3) {
    const int ba_tile = warp;
    const int split = quad;
    const int col = ba_tile * 8 + r;
#pragma unroll 10
    for (int g = split * 40; g < (split + 1) * 40; ++g) {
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
        if (cc < 12)
          b_out[rr * 12 + cc] = __float2half_rn(value);
        else
          a_out[rr * 12 + cc - 12] = __float2half_rn(value);
      }
    }
  }
}

// 100% FP16 lossless 8-warp software-pipelined QSA input projection for M <= 8.
__global__ __launch_bounds__(256, 2) void qsa_input_8w_packed_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ qw,
    const half* __restrict__ iw, half* __restrict__ qkv,
    half* __restrict__ idx_qk, int m) {
  __shared__ float smem[8][8][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool is_idx = blockIdx.x >= 112;
  const int tile = is_idx ? (blockIdx.x - 112) : blockIdx.x;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const bool act_row = (r < m);
  const half* x_row = act_row ? (x + static_cast<size_t>(r) * 2560) : nullptr;
  const half* w = (is_idx ? iw : qw) + static_cast<size_t>(tile) * 2560 * 32;
  float acc[8] = {};
  const int g0 = warp * 20;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + col) * 8));
  uint4 hi =
      __ldcs(reinterpret_cast<const uint4*>(w + (g0 * 64 + 32 + col) * 8));
#pragma unroll 4
  for (int ks = 0; ks < 20; ++ks) {
    const int g = g0 + ks;
    uint4 lo_n = lo, hi_n = hi;
    if (ks + 1 < 20) {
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
    const int out_stride = is_idx ? 640 : 3584;
    dst[static_cast<size_t>(warp) * out_stride + tile * 32 + lane] =
        __float2half_rn(__fadd_rn(s0, s1));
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
  const bool router = n == 512 && k == 2560;
  const bool attention_output = n == 2560 && k == 1536;
  TORCH_CHECK(router || attention_output,
              "Qwen3.8 dense batch supports only router/output projections");
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* w = reinterpret_cast<const half*>(weight.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (router) {
    TORCH_CHECK(m <= 16, "Qwen3.8 dense batch router requires CUDA M2..16");
    dense_batch_kernel<2560>
        <<<dim3(n / 8, (m + 7) / 8), 32, 0, stream>>>(input, w, out, m, n);
  } else {
    auto launch_out = [&](auto groups_tag, int row_blocks) {
      constexpr int G = decltype(groups_tag)::value;
      dense_batch_out_kernel<G>
          <<<dim3(80, row_blocks), 128, 0, stream>>>(input, w, out, m);
    };
    if (m <= 8)
      dense_batch_out_smem_m8_kernel<3, 6>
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
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                     torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                     torch::Tensor bw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 batched GDN requires CUDA [2..64, 2560] input");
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
  const bool packed = qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                      bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8});
  const bool row_major = qw.sizes() == at::IntArrayRef({4096, 2560}) &&
                         bw.sizes() == at::IntArrayRef({24, 2560});
  TORCH_CHECK(packed || row_major, "Invalid Qwen3.8 GDN weight geometry");
  const int m = x.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                  z.sizes() == at::IntArrayRef({m, 1536}) &&
                  b.sizes() == at::IntArrayRef({m, 12}) &&
                  a.sizes() == at::IntArrayRef({m, 12}),
              "Invalid Qwen3.8 GDN output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
    constexpr bool P = decltype(packed_tag)::value;
    constexpr int G = decltype(groups_tag)::value;
    gdn_input_batch_kernel<P, G><<<dim3(66, row_blocks), 64, 0, stream>>>(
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_input_batch(torch::Tensor qkv, torch::Tensor idx_qk, torch::Tensor x,
                     torch::Tensor qw, torch::Tensor iw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 batched QSA requires CUDA [2..64, 2560] input");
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
  const bool packed = qw.sizes() == at::IntArrayRef({112, 160, 2, 32, 8}) &&
                      iw.sizes() == at::IntArrayRef({20, 160, 2, 32, 8});
  const bool row_major = qw.sizes() == at::IntArrayRef({3584, 2560}) &&
                         iw.sizes() == at::IntArrayRef({640, 2560});
  TORCH_CHECK(packed || row_major, "Invalid Qwen3.8 QSA weight geometry");
  const int m = x.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 3584}) &&
                  idx_qk.sizes() == at::IntArrayRef({m, 640}),
              "Invalid Qwen3.8 QSA output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto packed_tag, auto groups_tag, int row_blocks) {
    constexpr bool P = decltype(packed_tag)::value;
    constexpr int G = decltype(groups_tag)::value;
    qsa_input_batch_kernel<P, G><<<dim3(66, row_blocks), 64, 0, stream>>>(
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_batch(torch::Tensor output, torch::Tensor x, torch::Tensor packed) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 2 &&
                  x.size(0) <= 64 && x.size(1) == 2560,
              "SM70 batch router requires M2..64, K2560");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, x, packed})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
                    t.scalar_type() == at::kHalf &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Batch router requires aligned contiguous FP16 storage");
  const bool row_major = packed.sizes() == at::IntArrayRef({512, 2560});
  TORCH_CHECK(
      (row_major || packed.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8})) &&
          output.sizes() == at::IntArrayRef({x.size(0), 512}),
      "Invalid batch router geometry");
  const int m = x.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const half*>(packed.data_ptr());
  auto* op = reinterpret_cast<half*>(output.data_ptr());
  auto launch = [&](auto rm_tag, auto groups_tag, int row_blocks) {
    constexpr bool RM = decltype(rm_tag)::value;
    constexpr int G = decltype(groups_tag)::value;
    router_split_quad_kernel<RM, G>
        <<<dim3(64, row_blocks), 32, 0, stream>>>(xp, wp, op, m);
  };
  auto dispatch_m = [&](auto rm_tag) {
    constexpr bool RM = decltype(rm_tag)::value;
    if (m <= 8)
      router_split_quad_8w_m8_kernel<RM><<<64, 256, 0, stream>>>(xp, wp, op, m);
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_up_batch(torch::Tensor output, torch::Tensor partial,
                     torch::Tensor x, torch::Tensor packed) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Shared expert batch projection requires K2560 and valid M");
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
  TORCH_CHECK(packed.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}) &&
                  (partial.numel() == 0 ||
                   partial.sizes() == at::IntArrayRef({8, m, 320})) &&
                  output.sizes() == at::IntArrayRef({m, 160}),
              "Invalid shared expert batch geometry");
  const dim3 grid(20, (m + 7) / 8);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* input = reinterpret_cast<const half*>(x.data_ptr());
  const auto* weight = reinterpret_cast<const half*>(packed.data_ptr());
  auto* out = reinterpret_cast<half*>(output.data_ptr());
  if (m <= 8) {
    if (partial.scalar_type() == at::kFloat) {
      shared_up_80cta_m8_kernel<float>
          <<<80, 128, 0, stream>>>(input, weight, out, m);
    } else {
      shared_up_80cta_m8_kernel<half>
          <<<80, 128, 0, stream>>>(input, weight, out, m);
    }
  } else if (partial.scalar_type() == at::kFloat) {
    shared_up_fused_silu_kernel<float>
        <<<grid, 256, 0, stream>>>(input, weight, out, m);
  } else {
    shared_up_fused_silu_kernel<half>
        <<<grid, 256, 0, stream>>>(input, weight, out, m);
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
  TORCH_CHECK(source.is_cuda() && source.dim() == 2 && source.size(0) >= 2 &&
                  source.size(0) <= 64 && source.size(1) == 2560,
              "Shared gate epilogue requires M2..64, N2560");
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
  shared_gate_mul_kernel<<<m, 320, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      reinterpret_cast<const half*>(source.data_ptr()),
      reinterpret_cast<half*>(output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_gate_dot_mul(torch::Tensor inout, torch::Tensor x,
                         torch::Tensor gate_w) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) >= 1 &&
                  x.size(0) <= 64 && x.size(1) == 2560,
              "Shared gate dot+mul requires M1..64, K2560");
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
  TORCH_CHECK(inout.sizes() == at::IntArrayRef({m, 2560}) &&
                  gate_w.sizes() == at::IntArrayRef({1, 2560}),
              "Invalid shared gate dot+mul geometry");
  shared_gate_dot_mul_kernel<<<m, 320, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(inout.data_ptr()),
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(gate_w.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shared_down_gated(torch::Tensor out, torch::Tensor hidden_x,
                       torch::Tensor act_out, torch::Tensor down_w,
                       torch::Tensor gate_w) {
  TORCH_CHECK(hidden_x.is_cuda() && hidden_x.dim() == 2 &&
                  hidden_x.size(0) >= 1 && hidden_x.size(0) <= 64 &&
                  hidden_x.size(1) == 2560,
              "Shared down+gate requires CUDA [1..64, 2560] hidden_x");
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
  TORCH_CHECK(act_out.dim() == 2 && act_out.size(0) == m &&
                  (k_down == 160 || k_down == 320 || k_down == 640) &&
                  down_w.sizes() == at::IntArrayRef({2560, k_down}) &&
                  gate_w.sizes() == at::IntArrayRef({1, 2560}) &&
                  out.sizes() == at::IntArrayRef({m, 2560}),
              "Invalid shared down+gate tensor shapes");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* hx = reinterpret_cast<const half*>(hidden_x.data_ptr());
  const auto* ao = reinterpret_cast<const half*>(act_out.data_ptr());
  const auto* dw = reinterpret_cast<const half*>(down_w.data_ptr());
  const auto* gw = reinterpret_cast<const half*>(gate_w.data_ptr());
  auto* op = reinterpret_cast<half*>(out.data_ptr());
  if (k_down == 160) {
    if (m == 1) {
      shared_down_gated_m1_kernel<160>
          <<<80, 128, 0, stream>>>(hx, ao, dw, gw, op);
    } else if (m <= 8) {
      shared_down_gated_k160_m8_kernel<<<dim3(80, 1), 160, 0, stream>>>(
          hx, ao, dw, gw, op, m);
    } else if (m <= 16) {
      shared_down_gated_batch_kernel<160, 2>
          <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
    } else if (m <= 24) {
      shared_down_gated_batch_kernel<160, 3>
          <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
    } else if (m <= 32) {
      shared_down_gated_batch_kernel<160, 4>
          <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
    } else if (m <= 40) {
      shared_down_gated_batch_kernel<160, 5>
          <<<dim3(80, 1), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
    } else {
      shared_down_gated_batch_kernel<160, 4>
          <<<dim3(80, 2), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
    }
  } else {
    auto launch = [&](auto k_tag) {
      constexpr int KD = decltype(k_tag)::value;
      if (m == 1) {
        shared_down_gated_m1_kernel<KD>
            <<<80, 128, 0, stream>>>(hx, ao, dw, gw, op);
      } else {
        shared_down_gated_batch_kernel<KD, 1>
            <<<dim3(80, (m + 7) / 8), 64, 0, stream>>>(hx, ao, dw, gw, op, m);
      }
    };
    if (k_down == 320)
      launch(std::integral_constant<int, 320>{});
    else
      launch(std::integral_constant<int, 640>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_input_mtp_batch(torch::Tensor qkv, torch::Tensor z, torch::Tensor b,
                         torch::Tensor a, torch::Tensor x, torch::Tensor qw,
                         torch::Tensor bw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 MTP batched GDN requires CUDA [2..64, 2560] input");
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
  TORCH_CHECK(qw.sizes() == at::IntArrayRef({128, 160, 2, 32, 8}) &&
                  bw.sizes() == at::IntArrayRef({1, 160, 2, 32, 8}),
              "Invalid Qwen3.8 packed GDN weight geometry");
  const int m = x.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 2560}) &&
                  z.sizes() == at::IntArrayRef({m, 1536}) &&
                  b.sizes() == at::IntArrayRef({m, 12}) &&
                  a.sizes() == at::IntArrayRef({m, 12}),
              "Invalid Qwen3.8 GDN output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto groups_tag, int row_blocks) {
    constexpr int G = decltype(groups_tag)::value;
    gdn_input_split4_packed_kernel<G>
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
    gdn_input_8w_packed_m8_kernel<<<dim3(129, 1), 256, 0, stream>>>(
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_input_mtp_batch(torch::Tensor qkv, torch::Tensor idx_qk,
                         torch::Tensor x, torch::Tensor qw, torch::Tensor iw) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 2 && x.size(0) <= 64,
              "Qwen3.8 MTP batched QSA requires CUDA [2..64, 2560] input");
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
  TORCH_CHECK(qw.sizes() == at::IntArrayRef({112, 160, 2, 32, 8}) &&
                  iw.sizes() == at::IntArrayRef({20, 160, 2, 32, 8}),
              "Invalid Qwen3.8 packed QSA weight geometry");
  const int m = x.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({m, 3584}) &&
                  idx_qk.sizes() == at::IntArrayRef({m, 640}),
              "Invalid Qwen3.8 QSA output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto groups_tag, int row_blocks) {
    constexpr int G = decltype(groups_tag)::value;
    qsa_input_split4_packed_kernel<G>
        <<<dim3(132, row_blocks), 128, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr()),
            reinterpret_cast<const half*>(qw.data_ptr()),
            reinterpret_cast<const half*>(iw.data_ptr()),
            reinterpret_cast<half*>(qkv.data_ptr()),
            reinterpret_cast<half*>(idx_qk.data_ptr()), m);
  };
  if (m <= 8)
    qsa_input_8w_packed_m8_kernel<<<dim3(132, 1), 256, 0, stream>>>(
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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_shared_up_batch_impl(torch::Tensor router_out,
                                 torch::Tensor shared_out, torch::Tensor x,
                                 torch::Tensor rw, torch::Tensor sw,
                                 bool fp32_partials) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2560 &&
                  x.size(0) >= 1 && x.size(0) <= 8,
              "Qwen3.8 fused router+shared_up requires CUDA [1..8, 2560]");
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
  const bool row_major = rw.sizes() == at::IntArrayRef({512, 2560});
  TORCH_CHECK(row_major || rw.sizes() == at::IntArrayRef({64, 40, 2, 4, 8, 8}),
              "Invalid Qwen3.8 router weight geometry");
  TORCH_CHECK(sw.sizes() == at::IntArrayRef({10, 160, 2, 32, 8}),
              "Invalid Qwen3.8 packed shared-up weight geometry");
  TORCH_CHECK(router_out.sizes() == at::IntArrayRef({m, 512}) &&
                  shared_out.sizes() == at::IntArrayRef({m, 160}),
              "Invalid Qwen3.8 fused router+shared_up output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  const auto* rwp = reinterpret_cast<const half*>(rw.data_ptr());
  const auto* swp = reinterpret_cast<const half*>(sw.data_ptr());
  auto* rop = reinterpret_cast<half*>(router_out.data_ptr());
  auto* sop = reinterpret_cast<half*>(shared_out.data_ptr());
  if (fp32_partials) {
    if (row_major)
      router_shared_up_144cta_m8_kernel<true, float>
          <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    else
      router_shared_up_144cta_m8_kernel<false, float>
          <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
  } else {
    if (row_major)
      router_shared_up_144cta_m8_kernel<true, half>
          <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
    else
      router_shared_up_144cta_m8_kernel<false, half>
          <<<144, 128, 0, stream>>>(xp, rwp, swp, rop, sop, m);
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

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen38_router_shared_up_batch_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
  m.def(
      "qwen38_router_shared_up_batch_fp32_sm70_out(Tensor(a!) router_out, "
      "Tensor(b!) shared_out, Tensor x, Tensor rw, Tensor sw) -> ()");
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
  m.impl("qwen38_shared_up_batch_sm70_out", &shared_up_batch);
  m.impl("qwen38_shared_up_batch_fp32_sm70_out", &shared_up_batch_fp32);
  m.impl("qwen38_shared_gate_mul_sm70_out", &shared_gate_mul);
  m.impl("qwen38_shared_gate_dot_mul_sm70_out", &shared_gate_dot_mul);
  m.impl("qwen38_shared_down_gated_sm70_out", &shared_down_gated);
  m.impl("qwen38_router_batch_sm70_out", &router_batch);
  m.impl("qwen38_dense_batch_sm70_out", &dense_batch);
  m.impl("qwen38_gdn_input_batch_sm70_out", &gdn_input_batch);
  m.impl("qwen38_gdn_input_mtp_batch_sm70_out", &gdn_input_mtp_batch);
  m.impl("qwen38_qsa_input_batch_sm70_out", &qsa_input_batch);
  m.impl("qwen38_qsa_input_mtp_batch_sm70_out", &qsa_input_mtp_batch);
}
