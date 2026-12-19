// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Skinny FP8 QPN8 W2 Kernels (SM70).
// Built on canonical `sm70_weight_loaders.cuh` (`wload::mma_k16_fp8_qpn8`)
// and shared `skinny_moe_w2_ws.cuh`.
// Covers:
//   - M <= 8 flagship (H=2048, I in {128, 256, 512}, K=8) 1-kernel fused W2 +
//     shared + DirectHcxPush (256 KiB scratch)
//   - M = 9..512 (and Flash-Next H=2560, I=160, K=10) workspace-backed ZERO-ATOMIC
//     single-pass W2 (16-row weight reuse + 2-stage SW prefetch + HMMA884 shared)
//     + parallel multi-warp reduction (+ DirectHcxPush for M <= 64 flagship; ZERO
//     static M64 globals!)
//   - Zero-workspace generic fallback (supports ALL H%32==0, I%32==0)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_weight_loaders.cuh"
#include "skinny_moe_w2_ws.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::align256;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4;
using onecat::sm70::skinny_moe_detail::launch_skinny_moe_w2_ws_reduce;
using onecat::sm70::skinny_moe_detail::skinny_moe_w2_shared_expert_ws_block;
using onecat::sm70::skinny_moe_detail::w2_escape_sentinel_u4;
using onecat::sm70::skinny_moe_detail::w2_fma8_u4;
using onecat::sm70::skinny_moe_detail::w2_ld_cg_u4_novol;
using onecat::sm70::skinny_moe_detail::w2_st_cg_u32;
using onecat::sm70::skinny_moe_detail::w2_st_cg_u4;
using onecat::sm70::skinny_moe_detail::w2_st_vol_u4;
using onecat::sm70::wload::mma_k16_fp8_qpn8;

// ============================================================================
// 1. M <= 8 Ultra-Low-Latency 1-Kernel Fused W2 (Tiny 256 KiB Scratch)
// ============================================================================

__device__ __align__(16) half g_skinny_w2_tile_y[64][64][32];
__device__ __align__(16) half g_skinny_w2_tile_sh[64][8][32];
__device__ __align__(128) unsigned g_skinny_w2_tile_done[64][32];

template <bool DirectHcxPush, int kInter, int MinBlocks>
__global__ __launch_bounds__(128, MinBlocks)
void skinny_moe_fp8_w2_fused_1k_kernel(
    const uint8_t* __restrict__ qcodes, const half* __restrict__ scales_fp8,
    const half* __restrict__ inter, const float* __restrict__ topk_weights,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ out, int tokens,
    int max_groups, uint4* __restrict__ hcx_ar_p1,
    uint4* __restrict__ hcx_ar_p2, uint4* __restrict__ hcx_ar_p3,
    const uint32_t* __restrict__ hcx_seq, int hcx_rank) {
  constexpr int kHidden = 2048;
  constexpr int kNTiles = 64;
  constexpr int kWP = 4;
  constexpr int kTopK = 8;
  constexpr int kGroups = kInter / 16;
  constexpr int kBlocks = kInter / 128;

  __shared__ __align__(16) half s_y[kWP][8][32];
  __shared__ half s_gate[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x) * kWP + warp;
  unsigned my_inc = 0u;

  if (blockIdx.y == 0) {
    for (int rr = warp; rr < tokens; rr += kWP) {
      const half* xrow = hidden_x + static_cast<size_t>(rr) * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
      gsum = onecat::sm70::warp_reduce_sum(gsum);
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    __syncthreads();
    const int col = qp * 8 + r;
    const half* arow =
        (r < tokens) ? (shared_act + static_cast<size_t>(r) * kInter) : nullptr;
    const half* wrow =
        shared_down_w + static_cast<size_t>(tile * 32 + col) * kInter;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow));
    uint4 whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + 8));
    auto run_sh_chunk = [&](int ch) {
      float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int dg = 0; dg < 2; ++dg) {
        const int g = ch + dg;
        const uint4 wlo = wlo_n;
        const uint4 whi = whi_n;
        if (g + 1 < kGroups) {
          wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16));
          whi_n =
              __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16 + 8));
        }
        uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
        if (arow) {
          a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        }
        SKINNY_MMA_8N8K4(part, a.x, a.y, wlo.x, wlo.y);
        SKINNY_MMA_8N8K4(part, a.z, a.w, wlo.z, wlo.w);
        SKINNY_MMA_8N8K4(part, b.x, b.y, whi.x, whi.y);
        SKINNY_MMA_8N8K4(part, b.z, b.w, whi.z, whi.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_acc[i] = (ch == 0) ? part[i] : __fadd_rn(sh_acc[i], part[i]);
      }
    };
    if constexpr (kInter == 128) {
#pragma unroll
      for (int ch = 0; ch < 8; ch += 2) run_sh_chunk(ch);
    } else {
#pragma unroll 1
      for (int ch = 0; ch < kGroups; ch += 2) run_sh_chunk(ch);
    }
    const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row2 = row0 | 2;
    const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
    if (row0 < tokens) {
      const half g0 = s_gate[row0];
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[0], sh_acc[1]), __halves2half2(g0, g0));
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[4], sh_acc[5]), __halves2half2(g0, g0));
    }
    if (row2 < tokens) {
      const half g2 = s_gate[row2];
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[2], sh_acc[3]), __halves2half2(g2, g2));
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[6], sh_acc[7]), __halves2half2(g2, g2));
    }
    __syncwarp();
    if (lane < tokens * 4) {
      const int tok = lane >> 2;
      const int c8 = (lane & 3) * 8;
      w2_st_cg_u4(&g_skinny_w2_tile_sh[tile][tok][c8],
                  *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]));
    }
    my_inc = 1u;
  } else {
    const int kW2Sp = static_cast<int>(gridDim.y) - 1;
    for (int grp = static_cast<int>(blockIdx.y) - 1; grp < max_groups;
         grp += kW2Sp) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) continue;
      const int e = __ldg(gids + grp);
      const int my_slot = (r < cnt) ? __ldg(perm + beg + r) : 0;
      const int slot0 = __shfl_sync(0xffffffffu, my_slot, 0);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          inter + static_cast<size_t>((r < cnt) ? my_slot : slot0) * kInter);
      float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                            (static_cast<size_t>(e) * kNTiles + tile) *
                                kGroups * 32u +
                            lane;
      uint4 q0 = __ldcs(cb_fp8);
      uint4 q1 = __ldcs(cb_fp8 + 32);
      if constexpr (kBlocks == 1) {
        const float fp8_sc_f = __half2float(
            __ldg(scales_fp8 + static_cast<size_t>(e) * 16 + (tile >> 2)));
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint4 q = q0;
          q0 = q1;
          if (g + 2 < 8) {
            q1 = __ldcs(cb_fp8 + static_cast<size_t>(g + 2) * 32);
          }
          mma_k16_fp8_qpn8(c, q, __ldg(xr4 + g * 2 + 0),
                           __ldg(xr4 + g * 2 + 1));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] *= fp8_sc_f;
      } else {
        const half* sc_row =
            scales_fp8 + (static_cast<size_t>(e) * 16 + (tile >> 2)) * kBlocks;
#pragma unroll 1
        for (int kb = 0; kb < kBlocks; ++kb) {
          const float sc_kb = __half2float(__ldg(sc_row + kb));
          float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          const int g_beg = kb * 8;
#pragma unroll
          for (int lg = 0; lg < 8; ++lg) {
            const int g = g_beg + lg;
            const uint4 q = q0;
            q0 = q1;
            if (g + 2 < kGroups) {
              q1 = __ldcs(cb_fp8 + static_cast<size_t>(g + 2) * 32);
            }
            mma_k16_fp8_qpn8(b, q, __ldg(xr4 + g * 2 + 0),
                             __ldg(xr4 + g * 2 + 1));
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) c[i] = fmaf(b[i], sc_kb, c[i]);
        }
      }

      const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int row2 = row0 | 2;
      const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
      if (row0 < cnt) {
        *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
            __floats2half2_rn(c[0], c[1]);
        *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
            __floats2half2_rn(c[4], c[5]);
      }
      if (row2 < cnt) {
        *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
            __floats2half2_rn(c[2], c[3]);
        *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
            __floats2half2_rn(c[6], c[7]);
      }
      __syncwarp();
      const int out_row = lane >> 2;
      const int out_sl = __shfl_sync(0xffffffffu, my_slot,
                                     (out_row & 3) | ((out_row & 4) << 2));
      if (out_row < cnt && out_sl >= 0 && out_sl < 64) {
        const int c8 = (lane & 3) * 8;
        w2_st_cg_u4(&g_skinny_w2_tile_y[tile][out_sl][c8],
                    *reinterpret_cast<const uint4*>(&s_y[warp][out_row][c8]));
      }
      __syncwarp();
      my_inc += static_cast<unsigned>(cnt);
    }
    if (my_inc == 0u) return;
  }

  __threadfence();
  __syncwarp();
  unsigned flag = 0u, page4 = 0u;
  if (lane == 0) {
    const unsigned target_done =
        static_cast<unsigned>(__ldg(goff + max_groups)) + 1u;
    unsigned* cptr = &g_skinny_w2_tile_done[tile][0];
    const unsigned prev = atomicAdd(cptr, my_inc);
    const bool last = (prev + my_inc == target_done);
    if (last) {
      w2_st_cg_u32(cptr, 0u);
      if constexpr (DirectHcxPush) {
        uint32_t ep;
        asm volatile("ld.volatile.global.u32 %0, [%1];"
                     : "=r"(ep)
                     : "l"(hcx_seq));
        page4 = (ep + 1u) & 3u;
      }
    }
    flag = last ? 1u : 0u;
  }
  if (__shfl_sync(0xffffffffu, flag, 0) == 0u) return;
  if constexpr (DirectHcxPush) {
    page4 = __shfl_sync(0xffffffffu, page4, 0);
  }
  asm volatile("" ::: "memory");

  if (lane < tokens * 4) {
    const int tok = lane >> 2;
    const int c8 = (lane & 3) * 8;
    const int sbase = tok * kTopK;
    const float4 tw03 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase));
    const float4 tw47 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase + 4));
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint4 y0 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 0][c8]);
    const uint4 y1 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 1][c8]);
    const uint4 y2 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 2][c8]);
    const uint4 y3 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 3][c8]);
    const uint4 y4 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 4][c8]);
    const uint4 y5 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 5][c8]);
    const uint4 y6 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 6][c8]);
    const uint4 y7 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_y[tile][sbase + 7][c8]);
    const uint4 sh4 = w2_ld_cg_u4_novol(&g_skinny_w2_tile_sh[tile][tok][c8]);
    w2_fma8_u4(acc, y0, tw03.x);
    w2_fma8_u4(acc, y1, tw03.y);
    w2_fma8_u4(acc, y2, tw03.z);
    w2_fma8_u4(acc, y3, tw03.w);
    w2_fma8_u4(acc, y4, tw47.x);
    w2_fma8_u4(acc, y5, tw47.y);
    w2_fma8_u4(acc, y6, tw47.z);
    w2_fma8_u4(acc, y7, tw47.w);

    const half2 o0 = __hadd2(__floats2half2_rn(acc[0], acc[1]),
                             *reinterpret_cast<const half2*>(&sh4.x));
    const half2 o1 = __hadd2(__floats2half2_rn(acc[2], acc[3]),
                             *reinterpret_cast<const half2*>(&sh4.y));
    const half2 o2 = __hadd2(__floats2half2_rn(acc[4], acc[5]),
                             *reinterpret_cast<const half2*>(&sh4.z));
    const half2 o3 = __hadd2(__floats2half2_rn(acc[6], acc[7]),
                             *reinterpret_cast<const half2*>(&sh4.w));
    const uint4 v = make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1),
                               *reinterpret_cast<const uint32_t*>(&o2),
                               *reinterpret_cast<const uint32_t*>(&o3));
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHidden +
                              tile * 32 + c8) = v;
    if constexpr (DirectHcxPush) {
      constexpr size_t kArPageU4 = 4u * 64u * 32u;
      const size_t off =
          static_cast<size_t>(page4) * kArPageU4 +
          (static_cast<size_t>(hcx_rank) * 64u + static_cast<size_t>(tile)) *
              32u +
          static_cast<size_t>(lane);
      const uint4 va = w2_escape_sentinel_u4(v);
      w2_st_vol_u4(hcx_ar_p1 + off, va);
      w2_st_vol_u4(hcx_ar_p2 + off, va);
      w2_st_vol_u4(hcx_ar_p3 + off, va);
    }
  }
}

// ============================================================================
// 2. Zero-Atomic Workspace-Backed Single-Pass FP8 W2 (M = 1..512, Qwen4 +
//    Flash-Next H=2560, I=160, K=10)
//    - ZERO atomics, ZERO __threadfence, ZERO static M64 globals!
//    - 16-row weight reuse in registers when cnt > 8, 2-stage uint4 prefetch!
//    - Fused HMMA884 shared_down + shared_gate in parallel y-blocks!
// ============================================================================

template <bool TwoRowGroups, bool SingleKBlock>
__device__ __forceinline__ void fp8_w2_kloop(
    float c0[8], float c1[8], const uint4* cb_fp8,
    const half* __restrict__ sc_row, const uint4* xr0, const uint4* xr1,
    int G, int k_blocks, bool reuse_l1) {
  auto mma_step = [&](float a0_acc[8], float a1_acc[8], uint4 q, int g) {
    half2 bw[4];
    const unsigned* B = reinterpret_cast<const unsigned*>(bw);
    const uint4 a01 = __ldg(xr0 + g * 2 + 0);
    uint4 d01 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (TwoRowGroups) {
      d01 = __ldg(xr1 + g * 2 + 0);
    }
    fp8x8_to_half2x4(make_uint2(q.x, q.y), bw);
    SKINNY_MMA_8N8K4(a0_acc, a01.x, a01.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(a0_acc, a01.z, a01.w, B[2], B[3]);
    if constexpr (TwoRowGroups) {
      SKINNY_MMA_8N8K4(a1_acc, d01.x, d01.y, B[0], B[1]);
      SKINNY_MMA_8N8K4(a1_acc, d01.z, d01.w, B[2], B[3]);
    }
    const uint4 a23 = __ldg(xr0 + g * 2 + 1);
    uint4 d23 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (TwoRowGroups) {
      d23 = __ldg(xr1 + g * 2 + 1);
    }
    fp8x8_to_half2x4(make_uint2(q.z, q.w), bw);
    SKINNY_MMA_8N8K4(a0_acc, a23.x, a23.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(a0_acc, a23.z, a23.w, B[2], B[3]);
    if constexpr (TwoRowGroups) {
      SKINNY_MMA_8N8K4(a1_acc, d23.x, d23.y, B[0], B[1]);
      SKINNY_MMA_8N8K4(a1_acc, d23.z, d23.w, B[2], B[3]);
    }
  };

  uint4 q0 = reuse_l1 ? __ldg(cb_fp8) : __ldcs(cb_fp8);
  uint4 q1 = (G > 1) ? (reuse_l1 ? __ldg(cb_fp8 + 32) : __ldcs(cb_fp8 + 32))
                     : make_uint4(0u, 0u, 0u, 0u);

  if constexpr (SingleKBlock) {
    const float sc0 = __half2float(__ldg(sc_row));
    for (int g = 0; g < G; ++g) {
      const uint4 q = q0;
      q0 = q1;
      if (g + 2 < G) {
        q1 = reuse_l1 ? __ldg(cb_fp8 + static_cast<size_t>(g + 2) * 32)
                      : __ldcs(cb_fp8 + static_cast<size_t>(g + 2) * 32);
      }
      mma_step(c0, c1, q, g);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c0[i] *= sc0;
      if constexpr (TwoRowGroups) c1[i] *= sc0;
    }
  } else {
    for (int kb = 0; kb < k_blocks; ++kb) {
      const int g_beg = kb * 8;
      const int g_end = min(G, g_beg + 8);
      const float sc_kb = __half2float(__ldg(sc_row + kb));
      float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float b1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int g = g_beg; g < g_end; ++g) {
        const uint4 q = q0;
        q0 = q1;
        if (g + 2 < G) {
          q1 = reuse_l1 ? __ldg(cb_fp8 + static_cast<size_t>(g + 2) * 32)
                        : __ldcs(cb_fp8 + static_cast<size_t>(g + 2) * 32);
        }
        mma_step(b0, b1, q, g);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c0[i] = fmaf(b0[i], sc_kb, c0[i]);
        if constexpr (TwoRowGroups) c1[i] = fmaf(b1[i], sc_kb, c1[i]);
      }
    }
  }
}

template <bool SingleKBlock, int MinBlocks>
__global__ __launch_bounds__(128, MinBlocks)
void skinny_moe_fp8_w2_ws_kernel(
    const uint8_t* __restrict__ qcodes, const half* __restrict__ scales_fp8,
    const half* __restrict__ inter, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ ws_y,
    half* __restrict__ ws_sh, int tokens, int H, int I, int max_groups,
    int sh_blocks, int tile32_offset, int strip_tiles, int strip_cols,
    int z_split) {
  __shared__ __align__(16) half s_y[4][8][32];
  __shared__ half s_gate[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int local_tile = static_cast<int>(blockIdx.y) * 4 + warp;
  const int tile = tile32_offset + local_tile;

  if (static_cast<int>(blockIdx.x) < sh_blocks) {
    const int tok_base = static_cast<int>(blockIdx.x) * 8;
    const int rows_sh = min(8, tokens - tok_base);
    if (rows_sh > 0) {
      skinny_moe_w2_shared_expert_ws_block(
          s_y, s_gate, hidden_x, shared_act, shared_down_w, shared_gate_w,
          ws_sh, tok_base, rows_sh, H, I, local_tile, tile, strip_tiles,
          strip_cols, tid, warp, lane, qp, r);
    }
    return;
  }

  if (local_tile >= strip_tiles) return;
  const int y_rem = static_cast<int>(blockIdx.x) - sh_blocks;
  const int grp = (z_split > 1) ? (y_rem / z_split) : y_rem;
  const int z = (z_split > 1) ? (y_rem - grp * z_split) : 0;
  if (grp >= max_groups) return;
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  const int base0 = z * 16;
  if (base0 >= cnt) return;
  const int e = __ldg(gids + grp);

  const int n_tiles = H >> 5;
  const int G = I >> 4;
  const int nb_total = (H + 127) >> 7;
  const int kb_total = (I + 127) >> 7;
  const int nb_idx = (tile * 32) >> 7;
  const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                        (static_cast<size_t>(e) * n_tiles + tile) * G * 32u +
                        lane;
  const half* sc_row =
      scales_fp8 + (static_cast<size_t>(e) * nb_total + nb_idx) * kb_total;
  const bool reuse_l1 = (cnt > 16);

  auto flush_rows = [&](const float c[8], int my_slot, int rows) {
    const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row2 = row0 | 2;
    const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
    if (row0 < rows) {
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
          __floats2half2_rn(c[0], c[1]);
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
          __floats2half2_rn(c[4], c[5]);
    }
    if (row2 < rows) {
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
          __floats2half2_rn(c[2], c[3]);
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
          __floats2half2_rn(c[6], c[7]);
    }
    __syncwarp();
    const int out_row = lane >> 2;
    const int out_sl = __shfl_sync(0xffffffffu, my_slot,
                                   (out_row & 3) | ((out_row & 4) << 2));
    if (out_row < rows) {
      const int c8 = (lane & 3) * 8;
      w2_st_cg_u4(ws_y + static_cast<size_t>(out_sl) * strip_cols +
                      local_tile * 32 + c8,
                  *reinterpret_cast<const uint4*>(&s_y[warp][out_row][c8]));
    }
    __syncwarp();
  };

  if (cnt <= 8) {
    const int my_sl = (r < cnt) ? __ldg(perm + beg + r) : 0;
    const int sl0 = __shfl_sync(0xffffffffu, my_sl, 0);
    const uint4* xr0 = reinterpret_cast<const uint4*>(
        inter + static_cast<size_t>((r < cnt) ? my_sl : sl0) * I);
    float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dummy[8] = {};
    fp8_w2_kloop<false, SingleKBlock>(c0, dummy, cb_fp8, sc_row, xr0, xr0, G,
                                      kb_total, false);
    flush_rows(c0, my_sl, cnt);
    return;
  }

  const int step_rows = z_split * 16;
#pragma unroll 1
  for (int base = base0; base < cnt; base += step_rows) {
    const int rem = cnt - base;
    const int rows0 = min(8, rem);
    const int rows1 = (rem > 8) ? min(8, rem - 8) : 0;
    const int my_sl0 = (r < rows0) ? __ldg(perm + beg + base + r) : 0;
    const int sl0 = __shfl_sync(0xffffffffu, my_sl0, 0);
    const uint4* xr0 = reinterpret_cast<const uint4*>(
        inter + static_cast<size_t>((r < rows0) ? my_sl0 : sl0) * I);
    if (rows1 > 0) {
      const int my_sl1 = (r < rows1) ? __ldg(perm + beg + base + 8 + r) : 0;
      const int sl1 = __shfl_sync(0xffffffffu, my_sl1, 0);
      const uint4* xr1 = reinterpret_cast<const uint4*>(
          inter + static_cast<size_t>((r < rows1) ? my_sl1 : sl1) * I);
      float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      fp8_w2_kloop<true, SingleKBlock>(c0, c1, cb_fp8, sc_row, xr0, xr1, G,
                                       kb_total, reuse_l1);
      flush_rows(c0, my_sl0, rows0);
      flush_rows(c1, my_sl1, rows1);
    } else {
      float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float dummy[8] = {};
      fp8_w2_kloop<false, SingleKBlock>(c0, dummy, cb_fp8, sc_row, xr0, xr0, G,
                                        kb_total, reuse_l1);
      flush_rows(c0, my_sl0, rows0);
    }
  }
}

#include "skinny_moe_generic.cuh"

struct SkinnyHcxTp4LlBufs {
  int32_t rank;
  int32_t device_id;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
};

template <int kInter>
OnecatStatus launch_fp8_w2_1k(const OnecatMoeSkinnyW2Desc* desc,
                              int32_t max_groups, bool direct_push,
                              uint4* ar_p1, uint4* ar_p2, uint4* ar_p3,
                              const uint32_t* hcx_seq, int rk,
                              cudaStream_t cu_stream) {
  constexpr int kMinBlocks = (kInter == 128) ? 8 : 4;
  constexpr int kMaxGridY = (kInter == 128) ? 31 : 20;
  const dim3 grid(16u,
                  static_cast<unsigned>(std::min(max_groups + 1, kMaxGridY)));
  const auto* qc = static_cast<const uint8_t*>(desc->w2_qcodes);
  const auto* sc = static_cast<const half*>(desc->w2_scales_f16);
  const auto* inter = static_cast<const half*>(desc->inter_slots);
  const auto* hx = static_cast<const half*>(desc->hidden_x);
  const auto* sa = static_cast<const half*>(desc->shared_act);
  const auto* sd = static_cast<const half*>(desc->shared_down_w);
  const auto* sg = static_cast<const half*>(desc->shared_gate_w);
  auto* out = static_cast<half*>(desc->output);
  if (direct_push) {
    skinny_moe_fp8_w2_fused_1k_kernel<true, kInter, kMinBlocks>
        <<<grid, 128, 0, cu_stream>>>(qc, sc, inter, desc->topk_weights,
                                      desc->perm, desc->gids, desc->goff, hx,
                                      sa, sd, sg, out, desc->num_tokens,
                                      max_groups, ar_p1, ar_p2, ar_p3, hcx_seq,
                                      rk);
  } else {
    skinny_moe_fp8_w2_fused_1k_kernel<false, kInter, kMinBlocks>
        <<<grid, 128, 0, cu_stream>>>(qc, sc, inter, desc->topk_weights,
                                      desc->perm, desc->gids, desc->goff, hx,
                                      sa, sd, sg, out, desc->num_tokens,
                                      max_groups, nullptr, nullptr, nullptr,
                                      nullptr, 0);
  }
  return check_kernel_launch("skinny_moe_fp8_w2_fused_1k_kernel");
}

}  // namespace

extern "C" {

OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

OnecatStatus onecat_moe_skinny_fp8_w2_fused_hcx(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t inter_size = (desc->inter_size > 0) ? desc->inter_size : 128;
  const int32_t top_k = (desc->top_k > 0) ? desc->top_k : 8;
  if (desc->inter_slots == nullptr || desc->w2_qcodes == nullptr ||
      desc->w2_scales_f16 == nullptr || desc->topk_weights == nullptr ||
      desc->perm == nullptr || desc->gids == nullptr || desc->goff == nullptr ||
      desc->output == nullptr || num_tokens <= 0 || (hidden_size % 32) != 0 ||
      (inter_size % 32) != 0 || top_k <= 0 || top_k > 32 ||
      desc->num_experts < 0) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  const bool has_shared =
      (desc->shared_act != nullptr && desc->shared_down_w != nullptr);
  const bool is_flagship_inter =
      (inter_size == 128 || inter_size == 256 || inter_size == 512);
  const bool flagship_hcx = (hidden_size == 2048 && is_flagship_inter &&
                             top_k == 8 && num_tokens <= 64);
  if (!flagship_hcx && desc->p2p_ll_handle != nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: direct HCX push requires flagship "
        "H=2048, I in {128,256,512}, top_k=8, M<=64");
    return ONECAT_ERR_UNSUPPORTED;
  }

  bool direct_push = false;
  SkinnyHcxTp4LlBufs bufs{};
  if (desc->p2p_ll_handle != nullptr) {
    OnecatStatus st = onecat_p2p_ll_get_bufs(desc->p2p_ll_handle, &bufs);
    if (st != ONECAT_OK) return st;
    direct_push = true;
  }

  onecat::detail::ScopedDevice dev_guard(
      direct_push ? bufs.device_id : onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_skinny_fp8_w2_fused_hcx");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t S = num_tokens * top_k;
  const int32_t max_groups =
      (desc->num_experts > 0 && desc->num_experts < S) ? desc->num_experts : S;

  uint4* ar_p1 = nullptr;
  uint4* ar_p2 = nullptr;
  uint4* ar_p3 = nullptr;
  int rk = 0;
  if (direct_push) {
    rk = bufs.rank;
    ar_p1 = bufs.ar[rk ^ 1];
    ar_p2 = bufs.ar[rk ^ 2];
    ar_p3 = bufs.ar[rk ^ 3];
  }

  // Fast 1-kernel path for M <= 8 flagship (I in {128, 256, 512}) with shared
  // expert (256 KiB scratch).
  if (flagship_hcx && num_tokens <= 8 && has_shared &&
      desc->hidden_x != nullptr && desc->shared_gate_w != nullptr) {
    if (inter_size == 128) {
      return launch_fp8_w2_1k<128>(desc, max_groups, direct_push, ar_p1, ar_p2,
                                   ar_p3, bufs.seq, rk, cu_stream);
    }
    if (inter_size == 256) {
      return launch_fp8_w2_1k<256>(desc, max_groups, direct_push, ar_p1, ar_p2,
                                   ar_p3, bufs.seq, rk, cu_stream);
    }
    return launch_fp8_w2_1k<512>(desc, max_groups, direct_push, ar_p1, ar_p2,
                                 ar_p3, bufs.seq, rk, cu_stream);
  }

  // Workspace-backed ZERO-ATOMIC single-pass W2 + parallel multi-warp reduce
  // covering M = 1..512 and BOTH Qwen4 (H=2048, I=128) & Flash-Next (H=2560,
  // I=160) with optional DirectHcxPush for M <= 64 flagship.
  const int32_t total_tiles = hidden_size >> 5;
  const size_t tile_bytes =
      align256(static_cast<size_t>(S) * 32u * sizeof(half)) +
      (has_shared
           ? align256(static_cast<size_t>(num_tokens) * 32u * sizeof(half))
           : 0u);
  if (desc->workspace != nullptr && desc->workspace_bytes >= tile_bytes) {
    const size_t full_y = align256(
        static_cast<size_t>(S) * static_cast<size_t>(hidden_size) *
        sizeof(half));
    const size_t full_sh =
        has_shared
            ? align256(static_cast<size_t>(num_tokens) *
                       static_cast<size_t>(hidden_size) * sizeof(half))
            : 0u;
    int32_t strip_tiles = total_tiles;
    if (desc->workspace_bytes < full_y + full_sh) {
      const size_t bytes_per_tile =
          static_cast<size_t>(S) * 32u * 2u +
          (has_shared ? static_cast<size_t>(num_tokens) * 32u * 2u : 0u);
      const size_t usable = desc->workspace_bytes > 512u
                                ? (desc->workspace_bytes - 512u)
                                : desc->workspace_bytes;
      strip_tiles = std::max<int32_t>(
          1, std::min<int32_t>(total_tiles,
                               static_cast<int32_t>(usable / bytes_per_tile)));
      if (strip_tiles >= 4) strip_tiles &= ~3;
    }
    if (direct_push && strip_tiles < total_tiles) {
      onecat::detail::set_last_error(
          "onecat_moe_skinny_fp8_w2_fused_hcx: direct HCX push requires "
          "workspace >= full [S,H] + [M,H]");
      return ONECAT_ERR_OOM;
    }

    auto* ws = static_cast<uint8_t*>(desc->workspace);
    const int32_t sh_blocks = has_shared ? ((num_tokens + 7) >> 3) : 0;
    const int32_t z_split =
        (num_tokens <= 16) ? 1 : ((num_tokens <= 256) ? 2 : 4);
    for (int32_t t0 = 0; t0 < total_tiles; t0 += strip_tiles) {
      const int32_t cur_tiles = std::min(strip_tiles, total_tiles - t0);
      const int32_t strip_cols = cur_tiles * 32;
      const size_t y_bytes =
          align256(static_cast<size_t>(S) * strip_cols * sizeof(half));
      auto* ws_y = reinterpret_cast<half*>(ws);
      auto* ws_sh = has_shared ? reinterpret_cast<half*>(ws + y_bytes) : nullptr;
      const dim3 grid_w2(
          static_cast<unsigned>(sh_blocks + std::max(1, max_groups) * z_split),
          static_cast<unsigned>(ceil_div(cur_tiles, 4)), 1u);
      if (inter_size <= 128) {
        skinny_moe_fp8_w2_ws_kernel<true, 5><<<grid_w2, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->w2_qcodes),
            static_cast<const half*>(desc->w2_scales_f16),
            static_cast<const half*>(desc->inter_slots), desc->perm, desc->gids,
            desc->goff, static_cast<const half*>(desc->hidden_x),
            static_cast<const half*>(desc->shared_act),
            static_cast<const half*>(desc->shared_down_w),
            static_cast<const half*>(desc->shared_gate_w), ws_y, ws_sh,
            num_tokens, hidden_size, inter_size, max_groups, sh_blocks, t0,
            cur_tiles, strip_cols, z_split);
      } else {
        skinny_moe_fp8_w2_ws_kernel<false, 4><<<grid_w2, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->w2_qcodes),
            static_cast<const half*>(desc->w2_scales_f16),
            static_cast<const half*>(desc->inter_slots), desc->perm, desc->gids,
            desc->goff, static_cast<const half*>(desc->hidden_x),
            static_cast<const half*>(desc->shared_act),
            static_cast<const half*>(desc->shared_down_w),
            static_cast<const half*>(desc->shared_gate_w), ws_y, ws_sh,
            num_tokens, hidden_size, inter_size, max_groups, sh_blocks, t0,
            cur_tiles, strip_cols, z_split);
      }
      OnecatStatus st = check_kernel_launch("skinny_moe_fp8_w2_ws_kernel");
      if (st != ONECAT_OK) return st;

      st = launch_skinny_moe_w2_ws_reduce(
          ws_y, ws_sh, desc->topk_weights, static_cast<half*>(desc->output),
          num_tokens, hidden_size, top_k, t0 * 32, strip_cols, direct_push,
          ar_p1, ar_p2, ar_p3,
          direct_push ? ((num_tokens <= 8) ? bufs.seq : (bufs.seq + 1))
                      : nullptr,
          rk, cu_stream);
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }

  if (direct_push) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: M=9..64 direct HCX push requires "
        "caller workspace");
    return ONECAT_ERR_OOM;
  }

  if (!has_shared || desc->hidden_x == nullptr ||
      desc->shared_gate_w == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_w2_fused_hcx: zero-workspace generic fallback "
        "requires hidden_x, shared_act, shared_down_w, shared_gate_w");
    return ONECAT_ERR_INVALID_ARG;
  }

  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>(hidden_size >> 5));
  skinny_moe_fp8_w2_fused_generic_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(desc->w2_qcodes),
      static_cast<const half*>(desc->w2_scales_f16),
      static_cast<const half*>(desc->inter_slots), desc->topk_weights,
      desc->perm, desc->gids, desc->goff,
      static_cast<const half*>(desc->hidden_x),
      static_cast<const half*>(desc->shared_act),
      static_cast<const half*>(desc->shared_down_w),
      static_cast<const half*>(desc->shared_gate_w),
      static_cast<half*>(desc->output), num_tokens, hidden_size, inter_size,
      top_k, max_groups);
  return check_kernel_launch("skinny_moe_fp8_w2_fused_generic_kernel");
}

OnecatStatus onecat_moe_skinny_fp8_w2_fused(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_skinny_fp8_w2_fused: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatMoeSkinnyW2Desc d = *desc;
  d.p2p_ll_handle = nullptr;
  return onecat_moe_skinny_fp8_w2_fused_hcx(&d, stream);
}

}  // extern "C"
