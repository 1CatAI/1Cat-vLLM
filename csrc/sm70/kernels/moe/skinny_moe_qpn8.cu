// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Skinny FP8 QPN8 Prepack & Single-Pass W13 Kernels (SM70).
// Built on canonical `sm70_weight_loaders.cuh` (`wload::mma_k16_fp8_qpn8`,
// `wload::mma_k16_fp8_qpn8_scaled`).
// Covers:
//   - Vectorized QPN8 prepack & FP32->FP16 (*256) scale conversion
//   - High-ILP double-buffered W13 + SwiGLU for M=1..512:
//     * M <= 8 (C=1): 3/4-CTA/SM single-pass 8-row __ldcs prefetched
//     * 9 <= M <= 128 (C=2..16): 3-CTA/SM double-buffered 8-row loop (ZERO
//       occupancy drop on cnt <= 8!)
//     * 129 <= M <= 512 (C=32, 64): double-buffered 16-row weight reuse + fast
//       cnt <= 8 path
//   - Generalized block-128 support for ALL (H % 128 == 0, I % 32 == 0),
//     including Qwen4-35B (H=2048, I in {128, 256, 512}, K=8) AND Flash-Next
//     123B (H=2560, I=160, K=10).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_weight_loaders.cuh"
#include "skinny_moe_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4_scaled;
using onecat::sm70::skinny_moe_detail::ld_nc_s32_nocse;
using onecat::sm70::wload::mma_k16_fp8_qpn8;
using onecat::sm70::wload::mma_k16_fp8_qpn8_scaled;

// ============================================================================
// 1. Vectorized QPN8 FP8 Prepack & FP32->FP16 (*256) Scale Conversion
// ============================================================================

__global__ __launch_bounds__(256, 4) void skinny_moe_fp8_qpn8_prepack_kernel(
    const uint8_t* __restrict__ src_qweight, uint8_t* __restrict__ dst_qcodes,
    int E, int N, int K) {
  const int n_tiles = N >> 5;
  const int groups_k16 = K >> 4;
  const size_t total_vec = static_cast<size_t>(E) * n_tiles * groups_k16 * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(src_qweight);
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_qcodes);

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_vec; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t tmp0 = idx >> 5;
    const int group = static_cast<int>(tmp0 % static_cast<size_t>(groups_k16));
    const size_t tmp1 = tmp0 / static_cast<size_t>(groups_k16);
    const int tile = static_cast<int>(tmp1 % static_cast<size_t>(n_tiles));
    const int e = static_cast<int>(tmp1 / static_cast<size_t>(n_tiles));

    const int col = ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3);
    const int row = (tile << 5) + col;
    const size_t src_off =
        (static_cast<size_t>(e) * N + row) * static_cast<size_t>(groups_k16) +
        group;
    const uint4 s = __ldg(src_u4 + src_off);

    uint4 d;
    d.x = __byte_perm(s.x, s.y, 0x6420u);
    d.y = __byte_perm(s.x, s.y, 0x7531u);
    d.z = __byte_perm(s.z, s.w, 0x6420u);
    d.w = __byte_perm(s.z, s.w, 0x7531u);
    dst_u4[idx] = d;
  }
}

__global__ __launch_bounds__(256, 4) void skinny_moe_fp8_prescale_f16_kernel(
    const float* __restrict__ src_scale_inv, half* __restrict__ dst_scale_f16,
    int count) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    dst_scale_f16[idx] = __float2half_rn(src_scale_inv[idx] * 256.0f);
  }
}

// ============================================================================
// 2. Skinny Decode / Mid-Batch W13 + SwiGLU (M=1..512, K=2048 flagship)
//    - MODE=0: M <= 8   (3/4 CTAs/SM, single 8-row pass, __ldcs)
//    - MODE=1: M=9..128 (3 CTAs/SM, pipelined 8-row loop, double-buffered!)
//    - MODE=2: M=129..512 (2 CTAs/SM, fast cnt<=8 + pipelined 16-row reuse!)
// ============================================================================

struct W13K2048Smem {
  alignas(16) float cs[8][256];  // 8,192 B (4 CTAs/SM <= 32 KiB + 64 KiB L1)
};

__device__ __forceinline__ void fp8_w13_flush_half(
    float (&cs)[8][256], const float cg[8], const float cu[8], bool write_lanes,
    int warp, int lane, int tid, int c0_swz, int c4_swz, int tile_col,
    int inter_size, const int* __restrict__ perm, int slot_base, int row_off,
    int rows_cur, float swiglu_limit, half* __restrict__ inter_slots) {
  if (write_lanes) {
    const int r0 = lane & 1, r2 = r0 + 2;
    *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
        make_float2(cg[0], cg[1]);
    *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
        make_float2(cg[4], cg[5]);
    *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
        make_float2(cg[2], cg[3]);
    *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
        make_float2(cg[6], cg[7]);
    *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
        make_float2(cu[0], cu[1]);
    *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
        make_float2(cu[4], cu[5]);
    *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
        make_float2(cu[2], cu[3]);
    *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
        make_float2(cu[6], cu[7]);
  }
  __syncthreads();
  if (tid < 128 && (row_off + warp) < rows_cur) {
    const int out_slot = __ldg(perm + slot_base + row_off + warp);
    const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
    float vg = 0.f, vu = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      vg += cs[w][idx_g];
      vu += cs[w][128 + idx_g];
    }
    float gf = __half2float(__float2half_rn(vg));
    float uf = __half2float(__float2half_rn(vu));
    apply_swiglu_limit(gf, uf, swiglu_limit);
    inter_slots[static_cast<size_t>(out_slot) * inter_size + tile_col + lane] =
        __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
  }
}

__device__ __forceinline__ void fp8_w13_flush_8rows(
    float (&cs)[8][256], const float cg[8], const float cu[8], int warp,
    int lane, int tid, int c0_swz, int c4_swz, int tile_col, int inter_size,
    const int* __restrict__ perm, int slot_base, int rows_cur,
    float swiglu_limit, half* __restrict__ inter_slots) {
  fp8_w13_flush_half(cs, cg, cu, lane < 16, warp, lane, tid, c0_swz, c4_swz,
                     tile_col, inter_size, perm, slot_base, 0, rows_cur,
                     swiglu_limit, inter_slots);
  if (rows_cur > 4) {
    __syncthreads();
    fp8_w13_flush_half(cs, cg, cu, lane >= 16, warp, lane, tid, c0_swz, c4_swz,
                       tile_col, inter_size, perm, slot_base, 4, rows_cur,
                       swiglu_limit, inter_slots);
  }
}

template <int MIN_BLOCKS, int MODE>
__global__ __launch_bounds__(256, MIN_BLOCKS) void skinny_moe_fp8_w13_silu_kernel(
    const uint8_t* __restrict__ qcodes, const half* __restrict__ scales_fp8,
    const half* __restrict__ x, half* __restrict__ inter_slots,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int N_half, float swiglu_limit, int z_split) {
  __shared__ W13K2048Smem smem_storage;
  auto& cs = smem_storage.cs;

  const int bx_n = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int grp = (z_split > 1) ? (by / z_split) : by;
  const int z = (z_split > 1) ? (by - grp * z_split) : 0;
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  if constexpr (MODE == 1) {
    if (z * 8 >= cnt) return;
  } else if constexpr (MODE == 2) {
    if (z * 16 >= cnt) return;
  }
  const int e = __ldg(gids + grp);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile_col = bx_n * 32;
  const int n_tiles_half = N_half >> 5;
  const int n_tiles_total = n_tiles_half << 1;
  const int nb_half = N_half >> 7;
  const int nb_total = nb_half << 1;
  const int nb_g = bx_n >> 2;
  const size_t e_tile_base = static_cast<size_t>(e) * n_tiles_total;
  const size_t u_tile_off = static_cast<size_t>(n_tiles_half) * (128u * 32u);

  const uint4* cb_g = reinterpret_cast<const uint4*>(qcodes) +
                      ((e_tile_base + bx_n) * 128 + warp * 16) * 32 +
                      lane;
  const uint4* cb_u = cb_g + u_tile_off;
  const uint32_t sc_g_base =
      (static_cast<uint32_t>(e) * static_cast<uint32_t>(nb_total) +
       static_cast<uint32_t>(nb_g)) * 16u + static_cast<uint32_t>(warp * 2);
  const uint32_t sc_u_base =
      sc_g_base + static_cast<uint32_t>(nb_half) * 16u;

  auto run_8rows = [&](int slot_base, int rows, bool reuse_l1) {
    const int s_init = (lane < rows) ? __ldg(perm + slot_base + lane) : 0;
    const int slot0 = __shfl_sync(0xffffffffu, s_init, 0);
    const int slot_r = __shfl_sync(0xffffffffu, s_init, r);
    const int tok_r = ((r < rows) ? slot_r : slot0) >> 3;
    const uint4* xr4 = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok_r) * 2048 + warp * 256);

    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 qg = (MODE != 0 && reuse_l1) ? __ldg(cb_g) : __ldcs(cb_g);
    uint4 qu = (MODE != 0 && reuse_l1) ? __ldg(cb_u) : __ldcs(cb_u);

#pragma unroll 4
    for (int step = 0; step < 8; ++step) {
      const uint4 a0 = __ldg(xr4 + step * 2 + 0);
      const uint4 a1 = __ldg(xr4 + step * 2 + 1);
      mma_k16_fp8_qpn8(cg, qg, a0, a1);
      qg = (MODE != 0 && reuse_l1) ? __ldg(cb_g + static_cast<size_t>(step + 1) * 32)
                                   : __ldcs(cb_g + static_cast<size_t>(step + 1) * 32);
      mma_k16_fp8_qpn8(cu, qu, a0, a1);
      qu = (MODE != 0 && reuse_l1) ? __ldg(cb_u + static_cast<size_t>(step + 1) * 32)
                                   : __ldcs(cb_u + static_cast<size_t>(step + 1) * 32);
    }
    const half2 sg01_h =
        __ldg(reinterpret_cast<const half2*>(scales_fp8 + sc_g_base));
    const half2 su01_h =
        __ldg(reinterpret_cast<const half2*>(scales_fp8 + sc_u_base));
    const float sc_g0 = __half2float(__low2half(sg01_h));
    const float sc_u0 = __half2float(__low2half(su01_h));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[i] *= sc_g0;
      cu[i] *= sc_u0;
    }

    const half2 scg1 = __halves2half2(__high2half(sg01_h), __high2half(sg01_h));
    const half2 scu1 = __halves2half2(__high2half(su01_h), __high2half(su01_h));
#pragma unroll 4
    for (int step = 8; step < 16; ++step) {
      const uint4 a0 = __ldg(xr4 + step * 2 + 0);
      const uint4 a1 = __ldg(xr4 + step * 2 + 1);
      mma_k16_fp8_qpn8_scaled(cg, qg, scg1, a0, a1);
      if (step + 1 < 16) {
        qg = (MODE != 0 && reuse_l1) ? __ldg(cb_g + static_cast<size_t>(step + 1) * 32)
                                     : __ldcs(cb_g + static_cast<size_t>(step + 1) * 32);
      }
      mma_k16_fp8_qpn8_scaled(cu, qu, scu1, a0, a1);
      if (step + 1 < 16) {
        qu = (MODE != 0 && reuse_l1) ? __ldg(cb_u + static_cast<size_t>(step + 1) * 32)
                                     : __ldcs(cb_u + static_cast<size_t>(step + 1) * 32);
      }
    }
    const int swz = (lane & 1) << 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    fp8_w13_flush_8rows(cs, cg, cu, warp, lane, tid, col0 ^ swz,
                        (col0 + 4) ^ swz, tile_col, N_half, perm, slot_base,
                        rows, swiglu_limit, inter_slots);
  };

  if constexpr (MODE == 0) {
    run_8rows(beg, cnt, false);
    return;
  } else if constexpr (MODE == 1) {
    const bool reuse_l1 = (cnt > 8);
    const int step_rows = z_split * 8;
    for (int base = z * 8; base < cnt; base += step_rows) {
      if (base > z * 8) __syncthreads();
      run_8rows(beg + base, min(8, cnt - base), reuse_l1);
    }
    return;
  } else {
    if (cnt <= 8) {
      run_8rows(beg, cnt, false);
      return;
    }
    const half2 sg01_h =
        __ldg(reinterpret_cast<const half2*>(scales_fp8 + sc_g_base));
    const half2 su01_h =
        __ldg(reinterpret_cast<const half2*>(scales_fp8 + sc_u_base));
    const float sc_g0 = __half2float(__low2half(sg01_h));
    const float sc_u0 = __half2float(__low2half(su01_h));
    const half2 scg1 = __halves2half2(__high2half(sg01_h), __high2half(sg01_h));
    const half2 scu1 = __halves2half2(__high2half(su01_h), __high2half(su01_h));
    const bool cache_w = (cnt > 32);
    const int step_rows = z_split * 16;
#pragma unroll 1
    for (int base = z * 16; base < cnt; base += step_rows) {
      if (base > z * 16) __syncthreads();
      const int rem = cnt - base;
      const int rows0 = min(8, rem);
      const int rows1 = (rem > 8) ? min(8, rem - 8) : 0;
      const int s_lo = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
      const int tok0 = ((r < rows0) ? __shfl_sync(0xffffffffu, s_lo, r)
                                    : __shfl_sync(0xffffffffu, s_lo, 0)) >>
                       3;
      const uint4* xr0 = reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(tok0) * 2048 + warp * 256);
      const uint4* xr1 = xr0;
      if (rows1 > 0) {
        const int s_hi =
            (lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
        const int tok1 = ((r < rows1) ? __shfl_sync(0xffffffffu, s_hi, r)
                                      : __shfl_sync(0xffffffffu, s_hi, 0)) >>
                         3;
        xr1 = reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(tok1) * 2048 + warp * 256);
      }

      float cg0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cg1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      uint4 qg_cur = cache_w ? __ldg(cb_g) : __ldcs(cb_g);
      uint4 qu_cur = cache_w ? __ldg(cb_u) : __ldcs(cb_u);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 qg_nxt = cache_w ? __ldg(cb_g + static_cast<size_t>(step + 1) * 32)
                                     : __ldcs(cb_g + static_cast<size_t>(step + 1) * 32);
        const uint4 qu_nxt = cache_w ? __ldg(cb_u + static_cast<size_t>(step + 1) * 32)
                                     : __ldcs(cb_u + static_cast<size_t>(step + 1) * 32);
        half2 bw[4];
        const unsigned* B = reinterpret_cast<const unsigned*>(bw);
        const uint4 a0 = __ldg(xr0 + step * 2 + 0);
        const uint4 b0 = (rows1 > 0) ? __ldg(xr1 + step * 2 + 0)
                                     : make_uint4(0u, 0u, 0u, 0u);
        fp8x8_to_half2x4(make_uint2(qg_cur.x, qg_cur.y), bw);
        SKINNY_MMA_8N8K4(cg0, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg0, a0.z, a0.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cg1, b0.x, b0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg1, b0.z, b0.w, B[2], B[3]);
        }
        fp8x8_to_half2x4(make_uint2(qu_cur.x, qu_cur.y), bw);
        SKINNY_MMA_8N8K4(cu0, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu0, a0.z, a0.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cu1, b0.x, b0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu1, b0.z, b0.w, B[2], B[3]);
        }
        const uint4 a1 = __ldg(xr0 + step * 2 + 1);
        const uint4 b1 = (rows1 > 0) ? __ldg(xr1 + step * 2 + 1)
                                     : make_uint4(0u, 0u, 0u, 0u);
        fp8x8_to_half2x4(make_uint2(qg_cur.z, qg_cur.w), bw);
        SKINNY_MMA_8N8K4(cg0, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg0, a1.z, a1.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cg1, b1.x, b1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg1, b1.z, b1.w, B[2], B[3]);
        }
        fp8x8_to_half2x4(make_uint2(qu_cur.z, qu_cur.w), bw);
        SKINNY_MMA_8N8K4(cu0, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu0, a1.z, a1.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cu1, b1.x, b1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu1, b1.z, b1.w, B[2], B[3]);
        }
        qg_cur = qg_nxt;
        qu_cur = qu_nxt;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cg0[i] *= sc_g0;
        cu0[i] *= sc_u0;
        cg1[i] *= sc_g0;
        cu1[i] *= sc_u0;
      }
#pragma unroll 1
      for (int step = 8; step < 16; ++step) {
        uint4 qg_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 qu_nxt = qg_nxt;
        if (step + 1 < 16) {
          qg_nxt = cache_w ? __ldg(cb_g + static_cast<size_t>(step + 1) * 32)
                           : __ldcs(cb_g + static_cast<size_t>(step + 1) * 32);
          qu_nxt = cache_w ? __ldg(cb_u + static_cast<size_t>(step + 1) * 32)
                           : __ldcs(cb_u + static_cast<size_t>(step + 1) * 32);
        }
        half2 bw[4];
        const unsigned* B = reinterpret_cast<const unsigned*>(bw);
        const uint4 a0 = __ldg(xr0 + step * 2 + 0);
        const uint4 b0 = (rows1 > 0) ? __ldg(xr1 + step * 2 + 0)
                                     : make_uint4(0u, 0u, 0u, 0u);
        fp8x8_to_half2x4_scaled(make_uint2(qg_cur.x, qg_cur.y), scg1, bw);
        SKINNY_MMA_8N8K4(cg0, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg0, a0.z, a0.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cg1, b0.x, b0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg1, b0.z, b0.w, B[2], B[3]);
        }
        fp8x8_to_half2x4_scaled(make_uint2(qu_cur.x, qu_cur.y), scu1, bw);
        SKINNY_MMA_8N8K4(cu0, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu0, a0.z, a0.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cu1, b0.x, b0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu1, b0.z, b0.w, B[2], B[3]);
        }
        const uint4 a1 = __ldg(xr0 + step * 2 + 1);
        const uint4 b1 = (rows1 > 0) ? __ldg(xr1 + step * 2 + 1)
                                     : make_uint4(0u, 0u, 0u, 0u);
        fp8x8_to_half2x4_scaled(make_uint2(qg_cur.z, qg_cur.w), scg1, bw);
        SKINNY_MMA_8N8K4(cg0, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg0, a1.z, a1.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cg1, b1.x, b1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg1, b1.z, b1.w, B[2], B[3]);
        }
        fp8x8_to_half2x4_scaled(make_uint2(qu_cur.z, qu_cur.w), scu1, bw);
        SKINNY_MMA_8N8K4(cu0, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu0, a1.z, a1.w, B[2], B[3]);
        if (rows1 > 0) {
          SKINNY_MMA_8N8K4(cu1, b1.x, b1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu1, b1.z, b1.w, B[2], B[3]);
        }
        qg_cur = qg_nxt;
        qu_cur = qu_nxt;
      }

      const int swz = (lane & 1) << 2;
      const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
      const int c0_swz = col0 ^ swz;
      const int c4_swz = (col0 + 4) ^ swz;
      fp8_w13_flush_8rows(cs, cg0, cu0, warp, lane, tid, c0_swz, c4_swz,
                          tile_col, N_half, perm, beg + base, rows0,
                          swiglu_limit, inter_slots);
      if (rows1 > 0) {
        __syncthreads();
        fp8_w13_flush_8rows(cs, cg1, cu1, warp, lane, tid, c0_swz, c4_swz,
                            tile_col, N_half, perm, beg + base + 8, rows1,
                            swiglu_limit, inter_slots);
      }
    }
  }
}

// Generic pipelined FP8 QPN8 W13 + SwiGLU supporting ALL (H % 128 == 0,
// I % 32 == 0), including Flash-Next 123B (H=2560, I=160, E=512, K=10).
__global__ __launch_bounds__(256, 3) void skinny_moe_fp8_w13_silu_general_kernel(
    const uint8_t* __restrict__ qcodes, const half* __restrict__ scales_fp8,
    const half* __restrict__ x, half* __restrict__ inter_slots,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int hidden_size, int inter_size, int top_k,
    float swiglu_limit) {
  __shared__ W13K2048Smem smem_storage;
  auto& cs = smem_storage.cs;

  const int tile = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int swz = (lane & 1) << 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int c0_swz = col0 ^ swz;
  const int c4_swz = (col0 + 4) ^ swz;

  const int n_tiles_total = (2 * inter_size) >> 5;
  const int n_tiles_half = inter_size >> 5;
  const int groups_k16 = hidden_size >> 4;
  const int kb_total = hidden_size >> 7;
  const int nb_total = (2 * inter_size + 127) >> 7;
  const int nb_g = (tile * 32) >> 7;
  const int nb_u = (inter_size + tile * 32) >> 7;

  const uint4* q4 = reinterpret_cast<const uint4*>(qcodes);
  const size_t e_base = static_cast<size_t>(e) * n_tiles_total;
  const size_t sc_e_base = static_cast<size_t>(e) * nb_total * kb_total;
  const bool reuse_l1 = (cnt > 8);

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    const int s_init = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
    const int sl = (r < rows) ? __shfl_sync(0xffffffffu, s_init, r)
                              : __shfl_sync(0xffffffffu, s_init, 0);
    const half* x_row = x + static_cast<size_t>(sl / top_k) * hidden_size;

    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = warp; kb < kb_total; kb += 8) {
      const float sg_f = __half2float(
          __ldg(scales_fp8 + sc_e_base + static_cast<size_t>(nb_g) * kb_total +
                kb));
      const float su_f = __half2float(
          __ldg(scales_fp8 + sc_e_base + static_cast<size_t>(nb_u) * kb_total +
                kb));
      float sub_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float sub_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const uint4* cb_g =
          q4 + ((e_base + tile) * groups_k16 + kb * 8) * 32 + lane;
      const uint4* cb_u =
          q4 + ((e_base + tile + n_tiles_half) * groups_k16 + kb * 8) * 32 +
          lane;
      const uint4* xr4 = reinterpret_cast<const uint4*>(x_row + kb * 128);
      uint4 qg = reuse_l1 ? __ldg(cb_g) : __ldcs(cb_g);
      uint4 qu = reuse_l1 ? __ldg(cb_u) : __ldcs(cb_u);
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint4 a0 = __ldg(xr4 + step * 2 + 0);
        const uint4 a1 = __ldg(xr4 + step * 2 + 1);
        mma_k16_fp8_qpn8(sub_g, qg, a0, a1);
        if (step + 1 < 8) {
          qg = reuse_l1 ? __ldg(cb_g + static_cast<size_t>(step + 1) * 32)
                        : __ldcs(cb_g + static_cast<size_t>(step + 1) * 32);
        }
        mma_k16_fp8_qpn8(sub_u, qu, a0, a1);
        if (step + 1 < 8) {
          qu = reuse_l1 ? __ldg(cb_u + static_cast<size_t>(step + 1) * 32)
                        : __ldcs(cb_u + static_cast<size_t>(step + 1) * 32);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cg[i] = fmaf(sub_g[i], sg_f, cg[i]);
        cu[i] = fmaf(sub_u[i], su_f, cu[i]);
      }
    }
    fp8_w13_flush_8rows(cs, cg, cu, warp, lane, tid, c0_swz, c4_swz, tile * 32,
                        inter_size, perm, beg + base, rows, swiglu_limit,
                        inter_slots);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream) {
  if (src_qweight == nullptr || dst_qcodes == nullptr || num_experts <= 0 ||
      n <= 0 || k <= 0 || (n % 32) != 0 || (k % 16) != 0) {
    onecat::detail::set_last_error("onecat_moe_fp8_qpn8_prepack: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_fp8_qpn8_prepack");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t total_vec =
      static_cast<size_t>(num_experts) * (n >> 5) * (k >> 4) * 32u;
  const int blocks = static_cast<int>(
      std::min<size_t>((total_vec + 255u) / 256u, static_cast<size_t>(65535u)));
  skinny_moe_fp8_qpn8_prepack_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(src_qweight),
      static_cast<uint8_t*>(dst_qcodes), num_experts, n, k);
  return check_kernel_launch("skinny_moe_fp8_qpn8_prepack_kernel");
}

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream) {
  if (src_scale_inv == nullptr || dst_scale_f16 == nullptr || count <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_fp8_prescale_f32_to_f16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_fp8_prescale_f32_to_f16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int blocks = ceil_div(count, 256);
  skinny_moe_fp8_prescale_f16_kernel<<<blocks, 256, 0, cu_stream>>>(
      src_scale_inv, static_cast<half*>(dst_scale_f16), count);
  return check_kernel_launch("skinny_moe_fp8_prescale_f16_kernel");
}

OnecatStatus onecat_moe_skinny_fp8_w13_silu(
    const OnecatMoeSkinnyW13Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_skinny_fp8_w13_silu: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t inter_size = desc->inter_size;
  const int32_t top_k = (desc->top_k > 0) ? desc->top_k : 8;
  if (desc->x == nullptr || desc->w13_qcodes == nullptr ||
      desc->w13_scales_f16 == nullptr || desc->perm == nullptr ||
      desc->gids == nullptr || desc->goff == nullptr ||
      desc->inter_slots == nullptr || num_tokens <= 0 || num_experts <= 0 ||
      inter_size <= 0 || (inter_size % 32) != 0 || (hidden_size % 128) != 0 ||
      top_k <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w13_silu: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_skinny_fp8_w13_silu");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int S = num_tokens * top_k;
  const int max_grp = std::min(S, num_experts);
  const dim3 grid(static_cast<unsigned>(inter_size / 32),
                  static_cast<unsigned>(max_grp));
  if (hidden_size == 2048 && (inter_size % 128) == 0 && inter_size >= 128 &&
      inter_size <= 512 && top_k == 8 && num_tokens <= 512) {
    if (num_tokens <= 8) {
      skinny_moe_fp8_w13_silu_kernel<4, 0><<<grid, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->w13_qcodes),
          static_cast<const half*>(desc->w13_scales_f16),
          static_cast<const half*>(desc->x),
          static_cast<half*>(desc->inter_slots), desc->perm, desc->gids,
          desc->goff, inter_size, desc->swiglu_limit, 1);
    } else {
      // M = 9..512 (C=2..64): fast 1-pass cnt<=8 + double-buffered 16-row
      // weight reuse for cnt>8 with tight L2-coherent z_split.
      const int z_split =
          (num_tokens <= 64) ? 1 : ((num_tokens <= 256) ? 2 : 4);
      const dim3 grid_z(grid.x, static_cast<unsigned>(max_grp * z_split));
      skinny_moe_fp8_w13_silu_kernel<2, 2><<<grid_z, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(desc->w13_qcodes),
          static_cast<const half*>(desc->w13_scales_f16),
          static_cast<const half*>(desc->x),
          static_cast<half*>(desc->inter_slots), desc->perm, desc->gids,
          desc->goff, inter_size, desc->swiglu_limit, z_split);
    }
    return check_kernel_launch("skinny_moe_fp8_w13_silu_kernel");
  }
  skinny_moe_fp8_w13_silu_general_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(desc->w13_qcodes),
      static_cast<const half*>(desc->w13_scales_f16),
      static_cast<const half*>(desc->x), static_cast<half*>(desc->inter_slots),
      desc->perm, desc->gids, desc->goff, hidden_size, inter_size, top_k,
      desc->swiglu_limit);
  return check_kernel_launch("skinny_moe_fp8_w13_silu_general_kernel");
}

}  // extern "C"
