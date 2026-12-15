// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SM70 Coalesced HMMA884, Multi-5 & Packed M8 FP16 GEMM.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::PackConcatPod;
using onecat::sm70::fp8_detail::SplitOutPod;

// ============================================================================
// 4. SM70 Coalesced BK=64 Double-Buffered HMMA884 FP16 GEMM (1 <= M <= 8)
//    Zero extra VRAM (reads row-major weight [N, K] with 100% coalesced 128B
//    bursts: 8 threads/row x uint4 -> 770+ GB/s on V100 HBM2), lmem == 0.
// ============================================================================

// M <= 8, large N (e.g. lm_head N=62080): TileN=32, BK=64, 2-stage prefetch.
// 8 threads/row * 16B = 128B coalesced HBM2 bursts -> 770 GB/s (330 us).
__global__ __launch_bounds__(128, 4) void fp16_bk64_n32_m8_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, int m, int n, int k, float alpha) {
  constexpr int kLd = 72;  // 64 + 8 skew = bank-free
  __shared__ __align__(16) half sb[2][32][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = quad * 8 + r;
  const int b_r0 = tid >> 3;
  const int b_c8 = (tid & 7) * 8;
  const int n_steps = k >> 6;  // K / 64

  // Stage step 0
  *reinterpret_cast<uint4*>(&sb[0][b_r0][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 32 + b_r0) * k + b_c8));
  *reinterpret_cast<uint4*>(&sb[0][b_r0 + 16][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 32 + b_r0 + 16) * k + b_c8));
  if (tid < 64) {
    const uint4 av =
        (b_r0 < m)
            ? __ldg(reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(b_r0) * k + b_c8))
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sa[0][b_r0][b_c8]) = av;
  }
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 16;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb0, nb1, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 64;
      nb0 = __ldcs(reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 32 + b_r0) * k + kb + b_c8));
      nb1 = __ldcs(reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 32 + b_r0 + 16) * k + kb + b_c8));
      if (tid < 64) {
        na = (b_r0 < m)
                 ? __ldg(reinterpret_cast<const uint4*>(
                       a + static_cast<size_t>(b_r0) * k + kb + b_c8))
                 : make_uint4(0, 0, 0, 0);
      }
    }
    const uint4 wlo = *reinterpret_cast<const uint4*>(&sb[cur][col][kw]);
    const uint4 whi = *reinterpret_cast<const uint4*>(&sb[cur][col][kw + 8]);
    const uint4 a0 = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    const uint4 a1 = *reinterpret_cast<const uint4*>(&sa[cur][r][kw + 8]);
    FP16_MMA_8N8K4(acc, a0.x, a0.y, wlo.x, wlo.y);
    FP16_MMA_8N8K4(acc, a0.z, a0.w, wlo.z, wlo.w);
    FP16_MMA_8N8K4(acc, a1.x, a1.y, whi.x, whi.y);
    FP16_MMA_8N8K4(acc, a1.z, a1.w, whi.z, whi.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r0][b_c8]) = nb0;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r0 + 16][b_c8]) = nb1;
      if (tid < 64) *reinterpret_cast<uint4*>(&sa[nxt][b_r0][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc =
        quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    sred[warp][rr][cc] = acc[i];
  }
  __syncthreads();
  for (int idx = tid; idx < m * 32; idx += 128) {
    const int rr = idx >> 5;
    const int cc = idx & 31;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    c[static_cast<size_t>(rr) * n + tile * 32 + cc] =
        __float2half_rn(sum * alpha);
  }
}

// M in 9..32, large N (e.g. DS-V4.1 lm_head N=32320, K=5120 at M=10/12/20/24):
// TileM=16 (2x m8n8k4 row-groups sharing each 32x64 weight tile), TileN=32,
// BK=64, 2-stage prefetch, grid=(N/32, ceil(M/16)).
// 100% weight reuse for M=9..16 (1x HBM read of B @ ~770 GB/s), unioned
// epilogue SMEM (13.8 KB/CTA -> 4 CTAs/SM), <= 96 regs, lmem == 0.
__global__ __launch_bounds__(128, 4) void fp16_bk64_n32_m16_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, int m, int n, int k, float alpha) {
  constexpr int kLd = 72;  // 64 + 8 skew = bank-free
  constexpr int kSbBytes = 2 * 32 * kLd * static_cast<int>(sizeof(half));
  constexpr int kSaBytes = 2 * 16 * kLd * static_cast<int>(sizeof(half));
  constexpr int kSmemBytes = kSbBytes + kSaBytes;  // 13,824 B (>= 8,192 B sred)
  __shared__ __align__(16) unsigned char smem[kSmemBytes];
  auto sb = reinterpret_cast<half (*)[32][kLd]>(smem);
  auto sa = reinterpret_cast<half (*)[16][kLd]>(smem + kSbBytes);
  auto sred = reinterpret_cast<float (*)[16][32]>(smem);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_local = min(16, m - m_base);
  if (m_local <= 0) return;

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = quad * 8 + r;
  const int b_r0 = tid >> 3;        // 0..15 (16 rows per load wave)
  const int b_c8 = (tid & 7) * 8;   // 0, 8, ..., 56
  const int n_steps = k >> 6;       // K / 64

  const half* b_ptr0 = b + static_cast<size_t>(tile * 32 + b_r0) * k + b_c8;
  const half* b_ptr1 =
      b + static_cast<size_t>(tile * 32 + b_r0 + 16) * k + b_c8;
  const int a_row = m_base + b_r0;
  const half* a_ptr =
      (a_row < m) ? (a + static_cast<size_t>(a_row) * k + b_c8) : nullptr;

  // Stage step 0 (all 128 threads load 16x64 A tile + 32x64 B tile).
  if (n_steps > 0) {
    *reinterpret_cast<uint4*>(&sb[0][b_r0][b_c8]) =
        __ldcs(reinterpret_cast<const uint4*>(b_ptr0));
    *reinterpret_cast<uint4*>(&sb[0][b_r0 + 16][b_c8]) =
        __ldcs(reinterpret_cast<const uint4*>(b_ptr1));
    *reinterpret_cast<uint4*>(&sa[0][b_r0][b_c8]) =
        (a_ptr != nullptr) ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                           : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  float acc0[8] = {};
  float acc1[8] = {};
  int cur = 0;
  const int kw = warp * 16;
  for (int st = 0; st < n_steps; ++st) {
    const bool has_next = (st + 1 < n_steps);
    uint4 nb0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 nb1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (has_next) {
      const size_t kb = static_cast<size_t>(st + 1) * 64;
      nb0 = __ldcs(reinterpret_cast<const uint4*>(b_ptr0 + kb));
      nb1 = __ldcs(reinterpret_cast<const uint4*>(b_ptr1 + kb));
      na = (a_ptr != nullptr) ? __ldg(reinterpret_cast<const uint4*>(a_ptr + kb))
                              : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint4 wlo = *reinterpret_cast<const uint4*>(&sb[cur][col][kw]);
    const uint4 a0_lo = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    const uint4 a1_lo = *reinterpret_cast<const uint4*>(&sa[cur][r + 8][kw]);
    FP16_MMA_8N8K4(acc0, a0_lo.x, a0_lo.y, wlo.x, wlo.y);
    FP16_MMA_8N8K4(acc1, a1_lo.x, a1_lo.y, wlo.x, wlo.y);
    FP16_MMA_8N8K4(acc0, a0_lo.z, a0_lo.w, wlo.z, wlo.w);
    FP16_MMA_8N8K4(acc1, a1_lo.z, a1_lo.w, wlo.z, wlo.w);

    const uint4 whi = *reinterpret_cast<const uint4*>(&sb[cur][col][kw + 8]);
    const uint4 a0_hi = *reinterpret_cast<const uint4*>(&sa[cur][r][kw + 8]);
    const uint4 a1_hi =
        *reinterpret_cast<const uint4*>(&sa[cur][r + 8][kw + 8]);
    FP16_MMA_8N8K4(acc0, a0_hi.x, a0_hi.y, whi.x, whi.y);
    FP16_MMA_8N8K4(acc1, a1_hi.x, a1_hi.y, whi.x, whi.y);
    FP16_MMA_8N8K4(acc0, a0_hi.z, a0_hi.w, whi.z, whi.w);
    FP16_MMA_8N8K4(acc1, a1_hi.z, a1_hi.w, whi.z, whi.w);

    if (has_next) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r0][b_c8]) = nb0;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r0 + 16][b_c8]) = nb1;
      *reinterpret_cast<uint4*>(&sa[nxt][b_r0][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

  // Ensure all warps finish reading sb/sa before aliasing smem as sred.
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc =
        quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
    sred[warp][rr][cc] = acc0[i];
    sred[warp][rr + 8][cc] = acc1[i];
  }
  __syncthreads();
  for (int idx = tid; idx < m_local * 32; idx += 128) {
    const int rr = idx >> 5;
    const int cc = idx & 31;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    c[static_cast<size_t>(m_base + rr) * n + tile * 32 + cc] =
        __float2half_rn(sum * alpha);
  }
}

// M <= 8, medium N (N=512..3072, K%64==0): TileN=16, BK=64, 2-stage prefetch.
// 128 threads load 16x64 B (1 uint4/thread, 100% coalesced 128B bursts),
// 4 warps x 2 quad-splits = 8-way K-split inside BK=64 -> 64..192 CTAs.
__global__ __launch_bounds__(128, 6) void fp16_bk64_n16_m8_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, int m, int n, int k, float alpha) {
  constexpr int kLd = 72;
  __shared__ __align__(16) half sb[2][16][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int quad = (lane >> 2) & 3;
  const int n_half = quad & 1;
  const int q_split = quad >> 1;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = n_half * 8 + r;
  const int b_r = tid >> 3;
  const int b_c8 = (tid & 7) * 8;
  const int n_steps = k >> 6;  // K / 64

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 16 + b_r) * k + b_c8));
  if (tid < 64) {
    const uint4 av =
        (b_r < m)
            ? __ldg(reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(b_r) * k + b_c8))
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) = av;
  }
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 16 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 64;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 16 + b_r) * k + kb + b_c8));
      if (tid < 64) {
        na = (b_r < m)
                 ? __ldg(reinterpret_cast<const uint4*>(
                       a + static_cast<size_t>(b_r) * k + kb + b_c8))
                 : make_uint4(0, 0, 0, 0);
      }
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][col][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      if (tid < 64) *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          n_half * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    c[static_cast<size_t>(rr) * n + tile * 16 + cc] =
        __float2half_rn(sum * alpha);
  }
}

// M <= 8, small N (N < 512, K%128==0): TileN=8, BK=128, 2-stage prefetch.
// 16 threads/row * 16B = 256B coalesced bursts, kLd=144 (0 bank conflicts).
__global__ __launch_bounds__(128, 6) void fp16_bk128_n8_m8_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, int m, int n, int k, float alpha) {
  constexpr int kLd = 144;  // 128 + 16: zero bank conflicts on STS.128 & LDS.128
  __shared__ __align__(16) half sb[2][8][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_r = tid >> 4;          // 0..7
  const int b_c8 = (tid & 15) * 8;   // 0, 8, ..., 120
  const int n_steps = k >> 7;        // K / 128

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 8 + b_r) * k + b_c8));
  *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) =
      (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                      a + static_cast<size_t>(b_r) * k + b_c8))
                : make_uint4(0, 0, 0, 0);
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 32 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 128;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          b + static_cast<size_t>(tile * 8 + b_r) * k + kb + b_c8));
      na = (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                           a + static_cast<size_t>(b_r) * k + kb + b_c8))
                     : make_uint4(0, 0, 0, 0);
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][r][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    c[static_cast<size_t>(rr) * n + tile * 8 + cc] =
        __float2half_rn(sum * alpha);
  }
}

// Fallback for odd K%128!=0 small-N projections (N%8==0, K%64==0).
__global__ __launch_bounds__(128, 4) void fp16_hmma_m8_n8_splitk_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, int m, int n, int k, float alpha) {
  __shared__ float smem[4][8][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = tile * 8 + r;
  const int groups = k >> 4;
  const int split = warp * 4 + q_split;
  const half* w_row = b + static_cast<size_t>(col) * k;
  const half* a_row = (r < m) ? (a + static_cast<size_t>(r) * k) : nullptr;

  float acc[8] = {};
  for (int g = split; g < groups; g += 16) {
    const uint4 wlo = __ldcs(reinterpret_cast<const uint4*>(w_row + g * 16));
    const uint4 whi =
        __ldcs(reinterpret_cast<const uint4*>(w_row + g * 16 + 8));
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    if (a_row) {
      a0 = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16));
      a1 = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16 + 8));
    }
    FP16_MMA_8N8K4(acc, a0.x, a0.y, wlo.x, wlo.y);
    FP16_MMA_8N8K4(acc, a0.z, a0.w, wlo.z, wlo.w);
    FP16_MMA_8N8K4(acc, a1.x, a1.y, whi.x, whi.y);
    FP16_MMA_8N8K4(acc, a1.z, a1.w, whi.z, whi.w);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      smem[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const float sum = smem[0][rr][cc] + smem[1][rr][cc] + smem[2][rr][cc] +
                      smem[3][rr][cc];
    c[static_cast<size_t>(rr) * n + tile * 8 + cc] =
        __float2half_rn(sum * alpha);
  }
}

// ============================================================================
// 5. Fused Multi-Output Coalesced BK=64 / BK=128 FP16 Projection (1 <= M <= 8)
//    Serves GDN (qkv+z+ba), QSA (q+q_gate+k+v+idx_qk), DFlash2 (q+k+v),
//    and PLE (key+val) in ONE single coalesced 128B/256B-burst launch!
// ============================================================================

struct Multi5Pod {
  const half* w[5];
  half* out[5];
  int n[5];
  int tile_end[5];
  int num_outs;
  int total_tiles;
  const half* w_tail16;
  half* out_tail16;
};

__device__ __forceinline__ void resolve_multi5_tile(
    const Multi5Pod& d, int bx, int tile_n, const half*& w_base,
    half*& out_base, int& out_n, int& col_base) {
  if (bx >= d.total_tiles) {
    w_base = d.w_tail16;
    out_base = d.out_tail16;
    out_n = 16;
    col_base = (bx - d.total_tiles) * tile_n;
    return;
  }
  int prev = 0;
  int which = 0;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < d.num_outs && bx >= d.tile_end[i]) {
      prev = d.tile_end[i];
      which = i + 1;
    }
  }
  w_base = d.w[which];
  out_base = d.out[which];
  out_n = d.n[which];
  col_base = (bx - prev) * tile_n;
}

// Unified TileN=16, BK=64 (160..200+ CTAs on GDN/QSA/PLE -> 2.5 waves on 80 SMs)
__global__ __launch_bounds__(128, 6) void fp16_multi5_bk64_n16_m8_kernel(
    const half* __restrict__ a, Multi5Pod d, int m, int k) {
  constexpr int kLd = 72;
  __shared__ __align__(16) half sb[2][16][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bx = static_cast<int>(blockIdx.x);
  const int quad = (lane >> 2) & 3;
  const int n_half = quad & 1;
  const int q_split = quad >> 1;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = n_half * 8 + r;
  const int b_r = tid >> 3;
  const int b_c8 = (tid & 7) * 8;
  const int n_steps = k >> 6;  // K / 64

  const half* w_base = nullptr;
  half* out_base = nullptr;
  int out_n = 0;
  int col_base = 0;
  resolve_multi5_tile(d, bx, 16, w_base, out_base, out_n, col_base);

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + b_c8));
  if (tid < 64) {
    const uint4 av =
        (b_r < m)
            ? __ldg(reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(b_r) * k + b_c8))
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) = av;
  }
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 16 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 64;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + kb + b_c8));
      if (tid < 64) {
        na = (b_r < m)
                 ? __ldg(reinterpret_cast<const uint4*>(
                       a + static_cast<size_t>(b_r) * k + kb + b_c8))
                 : make_uint4(0, 0, 0, 0);
      }
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][col][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      if (tid < 64) *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          n_half * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    out_base[static_cast<size_t>(rr) * out_n + col_base + cc] =
        __float2half_rn(sum);
  }
}

// Small total-N multi-output (DFlash2 QKV N=768 -> 96 CTAs, ctx KV N=256 -> 32 CTAs):
// TileN=8, BK=128, 256B coalesced bursts, kLd=144 (0 bank conflicts).
__global__ __launch_bounds__(128, 6) void fp16_multi5_bk128_n8_m8_kernel(
    const half* __restrict__ a, Multi5Pod d, int m, int k) {
  constexpr int kLd = 144;
  __shared__ __align__(16) half sb[2][8][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bx = static_cast<int>(blockIdx.x);
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_r = tid >> 4;
  const int b_c8 = (tid & 15) * 8;
  const int n_steps = k >> 7;  // K / 128

  const half* w_base = nullptr;
  half* out_base = nullptr;
  int out_n = 0;
  int col_base = 0;
  resolve_multi5_tile(d, bx, 8, w_base, out_base, out_n, col_base);

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + b_c8));
  *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) =
      (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                      a + static_cast<size_t>(b_r) * k + b_c8))
                : make_uint4(0, 0, 0, 0);
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 32 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 128;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + kb + b_c8));
      na = (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                           a + static_cast<size_t>(b_r) * k + kb + b_c8))
                     : make_uint4(0, 0, 0, 0);
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][r][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    out_base[static_cast<size_t>(rr) * out_n + col_base + cc] =
        __float2half_rn(sum);
  }
}

// ============================================================================
// Packed M8 FP16 SOTA Kernels (absorbed from v1.6.1 dflash2_fp16_m8_sm70.cu)
//   - Weight layout: [N/Tile, K/16, Tile, 16] with exact SM70 m8n8k4 slot perm
//   - ZERO SMEM weight staging, ZERO __syncthreads() in K-loop!
//   - Achieves ~800-835 GB/s HBM2 bandwidth on V100-SXM2 for 1 <= M <= 8!
// ============================================================================

__device__ __forceinline__ int m8_slot_to_col(int slot, int tile) {
  if (tile == 32) {
    return (slot & 3) | ((slot & 12) << 1) | ((slot & 16) >> 2);
  }
  if (tile == 16) {
    return (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1);
  }
  return slot;
}

__global__ __launch_bounds__(256, 4) void fp16_pack_m8_concat_kernel(
    PackConcatPod pod, half* __restrict__ dst_packed, int total_n, int k,
    int tile) {
  const int groups = k >> 4;
  const int total_slots = total_n * groups;
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_slots) return;

  const int slot = idx % tile;
  const int tg = idx / tile;
  const int group = tg % groups;
  const int tile_idx = tg / groups;
  const int col = m8_slot_to_col(slot, tile);
  const int g_row = tile_idx * tile + col;

  const half* src_ptr = nullptr;
  int local_row = 0;
  if (g_row < pod.e0) {
    src_ptr = pod.s0;
    local_row = g_row;
  } else if (pod.num_srcs > 1 && g_row < pod.e1) {
    src_ptr = pod.s1;
    local_row = g_row - pod.e0;
  } else if (pod.num_srcs > 2 && g_row < pod.e2) {
    src_ptr = pod.s2;
    local_row = g_row - pod.e1;
  } else if (pod.num_srcs > 3 && g_row < pod.e3) {
    src_ptr = pod.s3;
    local_row = g_row - pod.e2;
  } else if (pod.num_srcs > 4 && g_row < pod.e4) {
    src_ptr = pod.s4;
    local_row = g_row - pod.e3;
  }
  const size_t dst_off = static_cast<size_t>(idx) * 16;
  if (src_ptr != nullptr) {
    const half* s = src_ptr + static_cast<size_t>(local_row) * k + group * 16;
    *reinterpret_cast<uint4*>(dst_packed + dst_off) =
        __ldg(reinterpret_cast<const uint4*>(s));
    *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
        __ldg(reinterpret_cast<const uint4*>(s + 8));
  } else {
    *reinterpret_cast<uint4*>(dst_packed + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
        make_uint4(0u, 0u, 0u, 0u);
  }
}

template <int Warps, int Tile, bool kSplitOut>
__global__ __launch_bounds__(Warps * 32, (Warps == 16) ? 1 : ((Tile == 32) ? 2 : 3)) void
fp16_m8_packed_kernel(half* __restrict__ output, SplitOutPod split_pod,
                      const half* __restrict__ input,
                      const half* __restrict__ weight, int m, int n, int k,
                      float alpha) {
  constexpr int SplitPerWarp = (Tile == 8) ? 4 : ((Tile == 16) ? 2 : 1);
  constexpr int Split = Warps * SplitPerWarp;
  __shared__ float partials[Split][8 * Tile];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp +
                    ((Tile == 8) ? quad : ((Tile == 16) ? (quad >> 1) : 0));
  const int slot =
      (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                  : ((Tile == 16) ? ((lane & 7) | ((lane & 16) >> 1)) : lane);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups = k >> 4;
  const int count = groups / Split;
  const int begin = split * count;

  float accum[2][8] = {};
  uint4 w0, w1, a0, a1;
  auto load_weight = [&](int group, uint4& first, uint4& second) {
    const half* ptr =
        weight +
        ((static_cast<size_t>(blockIdx.x) * groups + group) * Tile + slot) * 16;
    first = __ldcs(reinterpret_cast<const uint4*>(ptr));
    second = __ldcs(reinterpret_cast<const uint4*>(ptr + 8));
  };
  const half* x_row =
      (row < m) ? (input + static_cast<size_t>(row) * k) : nullptr;

  if constexpr (Warps == 16) {
    auto load_a = [&](int group, uint4& first, uint4& second) {
      if (x_row != nullptr) {
        const half* x = x_row + group * 16;
        first = __ldg(reinterpret_cast<const uint4*>(x));
        second = __ldg(reinterpret_cast<const uint4*>(x + 8));
      } else {
        first = make_uint4(0u, 0u, 0u, 0u);
        second = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    if (count > 0) {
      load_weight(begin, w0, w1);
      load_a(begin, a0, a1);
    }
    for (int i = 0; i < count; ++i) {
      uint4 nw0, nw1, na0, na1;
      if (i + 1 < count) {
        load_weight(begin + i + 1, nw0, nw1);
        load_a(begin + i + 1, na0, na1);
      }
      FP16_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
      FP16_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
      FP16_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
      FP16_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
      if (i + 1 < count) {
        w0 = nw0;
        w1 = nw1;
        a0 = na0;
        a1 = na1;
      }
    }
  } else {
#pragma unroll 2
    for (int group = begin; group < begin + count; ++group) {
      load_weight(group, w0, w1);
      a0 = make_uint4(0u, 0u, 0u, 0u);
      a1 = make_uint4(0u, 0u, 0u, 0u);
      if (x_row != nullptr) {
        const half* x = x_row + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      FP16_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
      FP16_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
      FP16_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
      FP16_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int tile_quad = (Tile == 8) ? 0 : ((Tile == 16) ? (quad & 1) : quad);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();

  for (int element = threadIdx.x; element < m * Tile; element += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Split; ++part) {
      value += partials[part][element];
    }
    const int out_row = element / Tile;
    const int out_col = element % Tile;
    const int gcol = static_cast<int>(blockIdx.x) * Tile + out_col;
    if constexpr (kSplitOut) {
      half* dst = nullptr;
      int ld = 0;
      int lcol = 0;
      if (gcol < split_pod.e0) {
        dst = split_pod.o0;
        ld = split_pod.n0;
        lcol = gcol;
      } else if (gcol < split_pod.e1) {
        dst = split_pod.o1;
        ld = split_pod.n1;
        lcol = gcol - split_pod.e0;
      } else if (gcol < split_pod.e2) {
        dst = split_pod.o2;
        ld = split_pod.n2;
        lcol = gcol - split_pod.e1;
      } else if (gcol < split_pod.e3) {
        dst = split_pod.o3;
        ld = split_pod.n3;
        lcol = gcol - split_pod.e2;
      } else if (gcol < split_pod.e4) {
        dst = split_pod.o4;
        ld = split_pod.n4;
        lcol = gcol - split_pod.e3;
      }
      if (dst != nullptr) {
        dst[static_cast<size_t>(out_row) * ld + lcol] =
            __float2half_rn(value * alpha);
      }
    } else {
      output[static_cast<size_t>(out_row) * n + gcol] =
          __float2half_rn(value * alpha);
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16_hmma_sm70(
    OnecatSession sess, const OnecatGemmFp16HmmaDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_hmma_sm70: null sess or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* b = desc->b;
  void* c = desc->c;
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const float alpha = desc->alpha;
  if (m < 0 || n < 0 || k < 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_hmma_sm70: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0 || n == 0) {
    return ONECAT_OK;
  }
  if (a == nullptr || b == nullptr || c == nullptr || m > 32 || k <= 0 ||
      (n % 8) != 0 || (k % 64) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_hmma_sm70: requires 1<=m<=32, k>0, n%8==0, k%64==0");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_hmma_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* ah = static_cast<const half*>(a);
  const auto* bh = static_cast<const half*>(b);
  auto* ch = static_cast<half*>(c);

  // Coalesced 128B-burst BK=64 double-buffered HMMA884 for lm_head (770 GB/s).
  // M<=8 keeps bit-exact M8 kernel; M=9..32 uses 2-row-group M16 weight reuse.
  if (n >= 4096 && (n % 32) == 0) {
    if (m <= 8) {
      fp16_bk64_n32_m8_kernel<<<n / 32, 128, 0, cu_stream>>>(ah, bh, ch, m, n,
                                                             k, alpha);
      return check_kernel_launch("fp16_bk64_n32_m8_kernel");
    }
    const dim3 grid(static_cast<unsigned int>(n / 32),
                    static_cast<unsigned int>((m + 15) / 16));
    fp16_bk64_n32_m16_kernel<<<grid, 128, 0, cu_stream>>>(ah, bh, ch, m, n, k,
                                                          alpha);
    return check_kernel_launch("fp16_bk64_n32_m16_kernel");
  }
  // Deep-K GEMMs (e.g. dflash2.fc K=10240) and non-lm_head M=9..32:
  // cuBLAS Volta HMMA884 SASS.
  if (m > 8 || k >= 4096) {
    cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = check_cublas(cublasSetStream(cublas, cu_stream),
                                   "onecat_gemm_fp16_hmma_sm70 cublasSetStream");
    if (st != ONECAT_OK) return st;
    const float beta = 0.0f;
    cublasStatus_t cb_st =
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b,
                     CUDA_R_16F, k, a, CUDA_R_16F, k, &beta, c, CUDA_R_16F, n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b,
                           CUDA_R_16F, k, a, CUDA_R_16F, k, &beta, c,
                           CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT);
    }
    return check_cublas(cb_st, "onecat_gemm_fp16_hmma_sm70 cublasGemmEx");
  }
  // Medium-N projections (out_proj, o_proj, gate_up, down): coalesced BK=64.
  if (n >= 512 && (n % 16) == 0) {
    fp16_bk64_n16_m8_kernel<<<n / 16, 128, 0, cu_stream>>>(ah, bh, ch, m, n, k,
                                                           alpha);
    return check_kernel_launch("fp16_bk64_n16_m8_kernel");
  }
  // Small-N projections (N=16, 128, 256): coalesced 256B-burst BK=128 TileN=8.
  if ((k % 128) == 0) {
    fp16_bk128_n8_m8_kernel<<<n / 8, 128, 0, cu_stream>>>(ah, bh, ch, m, n, k,
                                                          alpha);
    return check_kernel_launch("fp16_bk128_n8_m8_kernel");
  }
  if ((n % 16) == 0) {
    fp16_bk64_n16_m8_kernel<<<n / 16, 128, 0, cu_stream>>>(ah, bh, ch, m, n, k,
                                                           alpha);
    return check_kernel_launch("fp16_bk64_n16_m8_kernel");
  }
  fp16_hmma_m8_n8_splitk_kernel<<<n / 8, 128, 0, cu_stream>>>(ah, bh, ch, m, n,
                                                              k, alpha);
  return check_kernel_launch("fp16_hmma_m8_n8_splitk_kernel");
}

extern "C" OnecatStatus onecat_gemm_fp16_multi5_sm70(
    const OnecatGemmFp16MultiDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_multi5_sm70: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* const* weights = desc->weights;
  void* const* outputs = desc->outputs;
  const int32_t* n_list = desc->n_list;
  const int32_t num_outs = desc->num_outs;
  const void* w_tail16 = desc->w_tail16;
  void* out_tail16 = desc->out_tail16;
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  if (a == nullptr || weights == nullptr || outputs == nullptr ||
      n_list == nullptr || num_outs <= 0 || num_outs > 5 || m <= 0 || m > 8 ||
      k <= 0 || (k % 64) != 0) {
    onecat::detail::set_last_error("onecat_gemm_fp16_multi5_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_tail = (w_tail16 != nullptr && out_tail16 != nullptr);
  int total_n = has_tail ? 16 : 0;
  for (int i = 0; i < num_outs; ++i) {
    if (weights[i] == nullptr || outputs[i] == nullptr || n_list[i] <= 0 ||
        (n_list[i] % 16) != 0) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp16_multi5_sm70: each output requires n%16==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_multi5_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool use_n8 = (total_n <= 1024) && ((k % 128) == 0);
  const int tile_n = use_n8 ? 8 : 16;
  Multi5Pod pod{};
  pod.num_outs = num_outs;
  pod.w_tail16 = static_cast<const half*>(w_tail16);
  pod.out_tail16 = static_cast<half*>(out_tail16);
  int acc_t = 0;
  for (int i = 0; i < num_outs; ++i) {
    pod.w[i] = static_cast<const half*>(weights[i]);
    pod.out[i] = static_cast<half*>(outputs[i]);
    pod.n[i] = n_list[i];
    acc_t += n_list[i] / tile_n;
    pod.tile_end[i] = acc_t;
  }
  pod.total_tiles = acc_t;
  const int grid_x = acc_t + (has_tail ? (16 / tile_n) : 0);
  if (use_n8) {
    fp16_multi5_bk128_n8_m8_kernel<<<grid_x, 128, 0, cu_stream>>>(
        static_cast<const half*>(a), pod, m, k);
    return check_kernel_launch("fp16_multi5_bk128_n8_m8_kernel");
  }
  fp16_multi5_bk64_n16_m8_kernel<<<grid_x, 128, 0, cu_stream>>>(
      static_cast<const half*>(a), pod, m, k);
  return check_kernel_launch("fp16_multi5_bk64_n16_m8_kernel");
}

extern "C" OnecatStatus onecat_fp16_pack_m8_concat(
    const void* const* srcs, const int32_t* n_list, int32_t num_srcs,
    void* dst_packed, int32_t k, int32_t tile, OnecatStream stream) {
  if (srcs == nullptr || n_list == nullptr || dst_packed == nullptr ||
      num_srcs <= 0 || num_srcs > 5 || k <= 0 || (k & 15) != 0 ||
      (tile != 8 && tile != 16 && tile != 32)) {
    onecat::detail::set_last_error("onecat_fp16_pack_m8_concat: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  PackConcatPod pod{};
  pod.num_srcs = num_srcs;
  int32_t total_n = 0;
  for (int i = 0; i < num_srcs; ++i) {
    if (srcs[i] == nullptr || n_list[i] <= 0) {
      onecat::detail::set_last_error(
          "onecat_fp16_pack_m8_concat: invalid source slice");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
    if (i == 0) {
      pod.s0 = static_cast<const half*>(srcs[i]);
      pod.e0 = total_n;
    } else if (i == 1) {
      pod.s1 = static_cast<const half*>(srcs[i]);
      pod.e1 = total_n;
    } else if (i == 2) {
      pod.s2 = static_cast<const half*>(srcs[i]);
      pod.e2 = total_n;
    } else if (i == 3) {
      pod.s3 = static_cast<const half*>(srcs[i]);
      pod.e3 = total_n;
    } else {
      pod.s4 = static_cast<const half*>(srcs[i]);
      pod.e4 = total_n;
    }
  }
  if ((total_n % tile) != 0) {
    onecat::detail::set_last_error(
        "onecat_fp16_pack_m8_concat: total_n must be divisible by tile");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_fp16_pack_m8_concat");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int total_slots = total_n * (k >> 4);
  const unsigned int blocks = static_cast<unsigned int>((total_slots + 255) / 256);
  fp16_pack_m8_concat_kernel<<<blocks, 256, 0, cu_stream>>>(
      pod, static_cast<half*>(dst_packed), total_n, k, tile);
  return check_kernel_launch("fp16_pack_m8_concat_kernel");
}

extern "C" OnecatStatus onecat_gemm_fp16_m8_packed(
    const OnecatGemmFp16M8PackedDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_m8_packed: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* w_packed = desc->w_packed;
  void* c = desc->c;
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int32_t tile = desc->tile;
  const int32_t warps = desc->warps;
  const float alpha = desc->alpha;
  if (m == 0 || n == 0) return ONECAT_OK;
  if (a == nullptr || w_packed == nullptr || c == nullptr || m < 0 || m > 8 ||
      n < 0 || k <= 0 || (tile != 8 && tile != 16 && tile != 32) ||
      (warps != 8 && warps != 16)) {
    onecat::detail::set_last_error("onecat_gemm_fp16_m8_packed: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int split_per_warp = (tile == 8) ? 4 : ((tile == 16) ? 2 : 1);
  if ((n % tile) != 0 || (k % (16 * warps * split_per_warp)) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_m8_packed: incompatible tile/warps geometry");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_m8_packed");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* ah = static_cast<const half*>(a);
  const auto* wh = static_cast<const half*>(w_packed);
  auto* ch = static_cast<half*>(c);
  SplitOutPod dummy{};
#define LAUNCH_M8(W, T)                                                   \
  fp16_m8_packed_kernel<W, T, false>                                      \
      <<<static_cast<unsigned int>(n / T), W * 32, 0, cu_stream>>>(       \
          ch, dummy, ah, wh, m, n, k, alpha)
  if (tile == 8 && warps == 8) {
    LAUNCH_M8(8, 8);
  } else if (tile == 8 && warps == 16) {
    LAUNCH_M8(16, 8);
  } else if (tile == 16 && warps == 8) {
    LAUNCH_M8(8, 16);
  } else if (tile == 16 && warps == 16) {
    LAUNCH_M8(16, 16);
  } else if (tile == 32 && warps == 8) {
    LAUNCH_M8(8, 32);
  } else {
    LAUNCH_M8(16, 32);
  }
#undef LAUNCH_M8
  return check_kernel_launch("fp16_m8_packed_kernel");
}

extern "C" OnecatStatus onecat_gemm_fp16_m8_packed_split(
    const OnecatGemmFp16M8PackedDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_m8_packed_split: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* w_packed = desc->w_packed;
  void* const* outputs = desc->outputs;
  const int32_t* n_list = desc->n_list;
  const int32_t num_outs = desc->num_outs;
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  const int32_t tile = desc->tile;
  const int32_t warps = desc->warps;
  const float alpha = desc->alpha;
  if (m == 0) return ONECAT_OK;
  if (a == nullptr || w_packed == nullptr || outputs == nullptr ||
      n_list == nullptr || num_outs <= 0 || num_outs > 5 || m < 0 || m > 8 ||
      k <= 0 || (tile != 8 && tile != 16 && tile != 32) ||
      (warps != 8 && warps != 16)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_m8_packed_split: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  SplitOutPod pod{};
  int32_t total_n = 0;
  for (int i = 0; i < num_outs; ++i) {
    if (outputs[i] == nullptr || n_list[i] <= 0) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp16_m8_packed_split: invalid output slice");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
    if (i == 0) {
      pod.o0 = static_cast<half*>(outputs[i]);
      pod.n0 = n_list[i];
      pod.e0 = total_n;
    } else if (i == 1) {
      pod.o1 = static_cast<half*>(outputs[i]);
      pod.n1 = n_list[i];
      pod.e1 = total_n;
    } else if (i == 2) {
      pod.o2 = static_cast<half*>(outputs[i]);
      pod.n2 = n_list[i];
      pod.e2 = total_n;
    } else if (i == 3) {
      pod.o3 = static_cast<half*>(outputs[i]);
      pod.n3 = n_list[i];
      pod.e3 = total_n;
    } else {
      pod.o4 = static_cast<half*>(outputs[i]);
      pod.n4 = n_list[i];
      pod.e4 = total_n;
    }
  }
  const int split_per_warp = (tile == 8) ? 4 : ((tile == 16) ? 2 : 1);
  if ((total_n % tile) != 0 || (k % (16 * warps * split_per_warp)) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_m8_packed_split: incompatible geometry");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_m8_packed_split");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* ah = static_cast<const half*>(a);
  const auto* wh = static_cast<const half*>(w_packed);
#define LAUNCH_M8_S(W, T)                                                   \
  fp16_m8_packed_kernel<W, T, true>                                         \
      <<<static_cast<unsigned int>(total_n / T), W * 32, 0, cu_stream>>>(   \
          nullptr, pod, ah, wh, m, total_n, k, alpha)
  if (tile == 8 && warps == 8) {
    LAUNCH_M8_S(8, 8);
  } else if (tile == 8 && warps == 16) {
    LAUNCH_M8_S(16, 8);
  } else if (tile == 16 && warps == 8) {
    LAUNCH_M8_S(8, 16);
  } else if (tile == 16 && warps == 16) {
    LAUNCH_M8_S(16, 16);
  } else if (tile == 32 && warps == 8) {
    LAUNCH_M8_S(8, 32);
  } else {
    LAUNCH_M8_S(16, 32);
  }
#undef LAUNCH_M8_S
  return check_kernel_launch("fp16_m8_packed_split_kernel");
}
