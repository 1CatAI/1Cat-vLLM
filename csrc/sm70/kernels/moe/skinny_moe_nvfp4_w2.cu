// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Native NVFP4 Skinny W2 & Grouped MoE Forward (SM70).
// Covers:
//   - M <= 8 flagship (H=2048, I=128, K=8) & Flash-Next (H=2560, I=160, K=10)
//     1-kernel fused W2 + shared + DirectHcxPush (450 KiB scratch)
//   - M = 9..512 (and generic shapes) workspace-backed ZERO-ATOMIC
//     single-pass W2 (16-row weight reuse + HMMA884 shared) + parallel multi-warp
//     reduction (+ DirectHcxPush for M <= 64; ZERO static M64 globals!)
//   - Unified `onecat_moe_nvfp4_grouped_forward` (decode + prefill + RAW)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "skinny_moe_nvfp4_common.cuh"

extern "C" OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::nvfp4_moe_detail::apply_swiglu_limit;
using onecat::sm70::nvfp4_moe_detail::dequant_e2m1x8_qpn2;
using onecat::sm70::nvfp4_moe_detail::fp8_e4m3_to_f32;
using onecat::sm70::nvfp4_moe_detail::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::nvfp4_moe_detail::launch_moe_nvfp4_prefill;
using onecat::sm70::nvfp4_moe_detail::launch_skinny_nvfp4_w13_ex;
using onecat::sm70::nvfp4_moe_detail::moe_gated_act_f32;
using onecat::sm70::nvfp4_moe_detail::nvfp4_dot16_raw_f32;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_expert_scale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_u2_safe;
using onecat::sm70::nvfp4_moe_detail::nvfp4_shared_gate;
using onecat::sm70::nvfp4_moe_detail::nvfp4_w2_kloop;
using onecat::sm70::nvfp4_moe_detail::nvfp4_w2_store_hmma;
using onecat::sm70::nvfp4_moe_detail::qpn2_lane_from_col;
using onecat::sm70::nvfp4_moe_detail::silu_f32;
using onecat::sm70::nvfp4_moe_detail::warp_reduce_sum;
using onecat::sm70::skinny_moe_detail::align256;
using onecat::sm70::skinny_moe_detail::launch_skinny_moe_w2_ws_reduce;
using onecat::sm70::skinny_moe_detail::skinny_moe_w2_shared_expert_ws_block;
using onecat::sm70::skinny_moe_detail::w2_add_h2_u4;
using onecat::sm70::skinny_moe_detail::w2_escape_sentinel_u4;
using onecat::sm70::skinny_moe_detail::w2_fma8_u4;
using onecat::sm70::skinny_moe_detail::w2_ld_cg_u4_novol;
using onecat::sm70::skinny_moe_detail::w2_pack_f8_to_u4;
using onecat::sm70::skinny_moe_detail::w2_st_cg_u32;
using onecat::sm70::skinny_moe_detail::w2_st_cg_u4;
using onecat::sm70::skinny_moe_detail::w2_st_vol_u4;

// ============================================================================
// 1. M <= 8 Ultra-Low-Latency 1-Kernel Fused W2 (Tiny 450 KiB Scratch)
//    Covers BOTH Qwen4 (H=2048, I=128, K=8) & Flash-Next (H=2560, I=160, K=10).
// ============================================================================

__device__ __align__(128) half g_nvfp4_w2_m8_y[80][80][32];
__device__ __align__(128) half g_nvfp4_w2_m8_sh[80][8][32];
__device__ __align__(128) unsigned g_nvfp4_w2_m8_done[80][32];

template <bool Vec4, bool DirectHcxPush, int kHidden, int kInter, int kTopK>
__global__ __launch_bounds__(128, 6)
void skinny_moe_nvfp4_w2_fused_m8_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ inter, const float* __restrict__ topk_weights,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ out, int tokens,
    int max_groups, uint4* __restrict__ hcx_ar_p1,
    uint4* __restrict__ hcx_ar_p2, uint4* __restrict__ hcx_ar_p3,
    const uint32_t* __restrict__ hcx_seq, int hcx_rank) {
  static_assert((kHidden % 256) == 0 && (kHidden / 32) <= 80,
                "kHidden must be a multiple of 256 and <= 2560");
  static_assert((kInter % 16) == 0, "kInter must be a multiple of 16");
  static_assert(kTopK == 8 || kTopK == 10, "kTopK must be 8 or 10");
  constexpr int kWP = 4;
  constexpr int kNc = kHidden / 32;          // 64 (H=2048) or 80 (H=2560)
  constexpr int kGateSteps = kHidden / 256;  // 8 (H=2048) or 10 (H=2560)
  constexpr int kInterG = kInter / 16;       // 8 (I=128) or 10 (I=160)
  constexpr int kMaxSlots = 8 * kTopK;       // 64 (K=8) or 80 (K=10)
  __shared__ __align__(16) half s_y[kWP][8][32];
  __shared__ half s_gate[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x) * kWP + warp;
  const bool has_shared = (shared_act != nullptr && shared_down_w != nullptr);
  unsigned my_inc = 0u;

  if (blockIdx.y == 0) {
    if (has_shared) {
      if (shared_gate_w != nullptr && hidden_x != nullptr) {
        for (int rr = warp; rr < tokens; rr += kWP) {
          const half* xrow = hidden_x + static_cast<size_t>(rr) * kHidden;
          float gsum = 0.0f;
#pragma unroll
          for (int s = 0; s < kGateSteps; ++s) {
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
          gsum = warp_reduce_sum(gsum);
          if (lane == 0) {
            const float rnd = __half2float(__float2half_rn(gsum));
            s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rnd)));
          }
        }
      } else if (tid < tokens) {
        s_gate[tid] = __float2half_rn(1.0f);
      }
      __syncthreads();
      const half* arow =
          (r < tokens) ? (shared_act + static_cast<size_t>(r) * kInter) : nullptr;
      const half* wrow =
          shared_down_w + static_cast<size_t>(tile * 32 + qp * 8 + r) * kInter;
      float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int g = 0; g < kInterG; ++g) {
        const uint4 wlo =
            __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
        const uint4 whi =
            __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
        uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
        if (arow != nullptr) {
          a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        }
        SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo.x, wlo.y);
        SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo.z, wlo.w);
        SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi.x, whi.y);
        SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi.z, whi.w);
      }
      const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1), row2 = row0 | 2;
      const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
      if (row0 < tokens) {
        const half2 g0 = __halves2half2(s_gate[row0], s_gate[row0]);
        *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
            __hmul2(__floats2half2_rn(sh_acc[0], sh_acc[1]), g0);
        *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
            __hmul2(__floats2half2_rn(sh_acc[4], sh_acc[5]), g0);
      }
      if (row2 < tokens) {
        const half2 g2 = __halves2half2(s_gate[row2], s_gate[row2]);
        *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
            __hmul2(__floats2half2_rn(sh_acc[2], sh_acc[3]), g2);
        *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
            __hmul2(__floats2half2_rn(sh_acc[6], sh_acc[7]), g2);
      }
      __syncwarp();
      if (lane < tokens * 4) {
        const int tok = lane >> 2, c8 = (lane & 3) * 8;
        w2_st_cg_u4(&g_nvfp4_w2_m8_sh[tile][tok][c8],
                    *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]));
      }
    }
    my_inc = 1u;
  } else {
    const int kW2Sp = static_cast<int>(gridDim.y) - 1;
    for (int grp = static_cast<int>(blockIdx.y) - 1; grp < max_groups;
         grp += kW2Sp) {
      const int beg = __ldg(goff + grp), cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f *
                          nvfp4_load_expert_scale(per_expert_scale, e);
      const int my_sl = (r < cnt) ? __ldg(perm + beg + r) : 0;
      const int sl0 = __shfl_sync(0xFFFFFFFFu, my_sl, 0);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          inter + static_cast<size_t>((r < cnt) ? my_sl : sl0) * kInter);
      float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float dummy[8] = {};
      nvfp4_w2_kloop<Vec4, false>(c, dummy, qcodes, qscales, xr4, xr4, e, tile,
                                  kNc, kInterG, lane, false);
      nvfp4_w2_store_hmma(s_y, c, ep_sc, warp, lane, qp, cnt);
      const int out_r = lane >> 2;
      const int out_sl = __shfl_sync(0xFFFFFFFFu, my_sl,
                                     (out_r & 3) | ((out_r & 4) << 2));
      if (out_r < cnt && out_sl >= 0 && out_sl < kMaxSlots) {
        const int c8 = (lane & 3) * 8;
        w2_st_cg_u4(&g_nvfp4_w2_m8_y[tile][out_sl][c8],
                    *reinterpret_cast<const uint4*>(&s_y[warp][out_r][c8]));
      }
      my_inc += static_cast<unsigned>(cnt);
    }
    if (my_inc == 0u) return;
  }

  __threadfence();
  __syncwarp();
  unsigned flag = 0u, page4 = 0u;
  if (lane == 0) {
    const unsigned target = static_cast<unsigned>(__ldg(goff + max_groups) + 1);
    unsigned* cptr = &g_nvfp4_w2_m8_done[tile][0];
    const bool last = (atomicAdd(cptr, my_inc) + my_inc == target);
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
  if (__shfl_sync(0xFFFFFFFFu, flag, 0) == 0u) return;
  if constexpr (DirectHcxPush) page4 = __shfl_sync(0xFFFFFFFFu, page4, 0);
  asm volatile("" ::: "memory");

  if (lane < tokens * 4) {
    const int tok = lane >> 2, c8 = (lane & 3) * 8, sb = tok * kTopK;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (kTopK == 8) {
      const float4 tw0 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sb));
      const float4 tw1 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sb + 4));
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 0][c8]),
                 tw0.x);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 1][c8]),
                 tw0.y);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 2][c8]),
                 tw0.z);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 3][c8]),
                 tw0.w);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 4][c8]),
                 tw1.x);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 5][c8]),
                 tw1.y);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 6][c8]),
                 tw1.z);
      w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + 7][c8]),
                 tw1.w);
    } else {
      // kTopK == 10: row stride is 40 B (8-byte aligned, NOT 16-byte aligned
      // on odd tokens), so iterate 5 alignment-safe float2 pairs (0B spill).
#pragma unroll 1
      for (int p = 0; p < kTopK; p += 2) {
        const float2 tw =
            __ldg(reinterpret_cast<const float2*>(topk_weights + sb + p));
        w2_fma8_u4(acc, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + p][c8]),
                   tw.x);
        w2_fma8_u4(acc,
                   w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_y[tile][sb + p + 1][c8]),
                   tw.y);
      }
    }
    uint4 v = w2_pack_f8_to_u4(acc);
    if (has_shared) {
      v = w2_add_h2_u4(v, w2_ld_cg_u4_novol(&g_nvfp4_w2_m8_sh[tile][tok][c8]));
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kHidden +
                              tile * 32 + c8) = v;
    if constexpr (DirectHcxPush) {
      constexpr size_t kArM8PageU4 = 4u * static_cast<size_t>(kNc) * 32u;
      const size_t off =
          static_cast<size_t>(page4) * kArM8PageU4 +
          (static_cast<size_t>(hcx_rank) * static_cast<size_t>(kNc) +
           static_cast<size_t>(tile)) *
              32u +
          static_cast<size_t>(lane);
      const uint4 va = w2_escape_sentinel_u4(v);
      w2_st_vol_u4(hcx_ar_p1 + off, va);
      w2_st_vol_u4(hcx_ar_p2 + off, va);
      w2_st_vol_u4(hcx_ar_p3 + off, va);
    }
  }
}

template <int kHidden, int kInter, int kTopK>
OnecatStatus launch_skinny_nvfp4_w2_fused_m8(
    bool vec4_packed, bool dp, const uint8_t* qc, const uint8_t* qs,
    const float* w2_gscales, float w2_global_scale_host,
    const float* per_expert_scale, const half* inter,
    const float* topk_weights, const int* perm, const int* gids,
    const int* goff, const half* hx, const half* sa, const half* sd,
    const half* sg, half* out, int32_t M, int32_t mg, uint4* p1, uint4* p2,
    uint4* p3, const uint32_t* seq, int rk, cudaStream_t cs) {
  const int sp = std::min(mg, 39);
  const dim3 grid(static_cast<unsigned>(kHidden / 128),
                  static_cast<unsigned>(1 + std::max(1, sp)), 1u);
  if (vec4_packed && dp) {
    skinny_moe_nvfp4_w2_fused_m8_kernel<true, true, kHidden, kInter, kTopK>
        <<<grid, 128, 0, cs>>>(qc, qs, w2_gscales, w2_global_scale_host,
                               per_expert_scale, inter, topk_weights, perm,
                               gids, goff, hx, sa, sd, sg, out, M, mg, p1, p2,
                               p3, seq, rk);
  } else if (vec4_packed) {
    skinny_moe_nvfp4_w2_fused_m8_kernel<true, false, kHidden, kInter, kTopK>
        <<<grid, 128, 0, cs>>>(qc, qs, w2_gscales, w2_global_scale_host,
                               per_expert_scale, inter, topk_weights, perm,
                               gids, goff, hx, sa, sd, sg, out, M, mg, p1, p2,
                               p3, seq, rk);
  } else if (dp) {
    skinny_moe_nvfp4_w2_fused_m8_kernel<false, true, kHidden, kInter, kTopK>
        <<<grid, 128, 0, cs>>>(qc, qs, w2_gscales, w2_global_scale_host,
                               per_expert_scale, inter, topk_weights, perm,
                               gids, goff, hx, sa, sd, sg, out, M, mg, p1, p2,
                               p3, seq, rk);
  } else {
    skinny_moe_nvfp4_w2_fused_m8_kernel<false, false, kHidden, kInter, kTopK>
        <<<grid, 128, 0, cs>>>(qc, qs, w2_gscales, w2_global_scale_host,
                               per_expert_scale, inter, topk_weights, perm,
                               gids, goff, hx, sa, sd, sg, out, M, mg, p1, p2,
                               p3, seq, rk);
  }
  return check_kernel_launch("skinny_moe_nvfp4_w2_fused_m8_kernel");
}

// ============================================================================
// 2. Zero-Atomic Workspace-Backed Single-Pass W2 (M = 1..512, Qwen4 + Flash-Next)
//    - ZERO atomics, ZERO __threadfence, ZERO static M64 globals!
//    - 16-row weight reuse in registers when cnt > 8, double-buffered prefetch!
//    - Fused HMMA884 shared_down + shared_gate in parallel y-blocks!
// ============================================================================

template <bool Vec4>
__global__ __launch_bounds__(128, 6)
void skinny_moe_nvfp4_w2_ws_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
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
  const int warp = tid >> 5, lane = tid & 31;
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
  const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e);
  const int n_tiles = H >> 5;
  const int G = I >> 4;
  const bool cache_l1 = (cnt > 16);

  auto flush_rows = [&](const float c[8], int my_sl, int rows) {
    nvfp4_w2_store_hmma(s_y, c, ep_sc, warp, lane, qp, rows);
    const int out_r = lane >> 2;
    const int out_sl = __shfl_sync(0xFFFFFFFFu, my_sl,
                                   (out_r & 3) | ((out_r & 4) << 2));
    if (out_r < rows) {
      const int c8 = (lane & 3) * 8;
      w2_st_cg_u4(ws_y + static_cast<size_t>(out_sl) * strip_cols +
                      local_tile * 32 + c8,
                  *reinterpret_cast<const uint4*>(&s_y[warp][out_r][c8]));
    }
  };

  if (cnt <= 8) {
    const int my_sl = (r < cnt) ? __ldg(perm + beg + r) : 0;
    const int sl0 = __shfl_sync(0xFFFFFFFFu, my_sl, 0);
    const uint4* xr0 = reinterpret_cast<const uint4*>(
        inter + static_cast<size_t>((r < cnt) ? my_sl : sl0) * I);
    float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dummy[8] = {};
    nvfp4_w2_kloop<Vec4, false>(c0, dummy, qcodes, qscales, xr0, xr0, e, tile,
                                n_tiles, G, lane, false);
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
    const int sl0 = __shfl_sync(0xFFFFFFFFu, my_sl0, 0);
    const uint4* xr0 = reinterpret_cast<const uint4*>(
        inter + static_cast<size_t>((r < rows0) ? my_sl0 : sl0) * I);
    if (rows1 > 0) {
      const int my_sl1 = (r < rows1) ? __ldg(perm + beg + base + 8 + r) : 0;
      const int sl1 = __shfl_sync(0xFFFFFFFFu, my_sl1, 0);
      const uint4* xr1 = reinterpret_cast<const uint4*>(
          inter + static_cast<size_t>((r < rows1) ? my_sl1 : sl1) * I);
      float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      nvfp4_w2_kloop<Vec4, true>(c0, c1, qcodes, qscales, xr0, xr1, e, tile,
                                 n_tiles, G, lane, cache_l1);
      flush_rows(c0, my_sl0, rows0);
      flush_rows(c1, my_sl1, rows1);
    } else {
      float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float dummy[8] = {};
      nvfp4_w2_kloop<Vec4, false>(c0, dummy, qcodes, qscales, xr0, xr0, e, tile,
                                  n_tiles, G, lane, cache_l1);
      flush_rows(c0, my_sl0, rows0);
    }
  }
}

// ============================================================================
// 3. Zero-Workspace Generic W2 Fallback (Used Only When workspace == NULL)
// ============================================================================

template <bool Vec4>
__global__ __launch_bounds__(256, 4) void skinny_moe_nvfp4_w2_generic_kernel(
    const uint8_t* __restrict__ w2_qc, const uint8_t* __restrict__ w2_qs,
    const float* __restrict__ w2_gs, float gs_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ inter_slots,
    const float* __restrict__ topk_weights, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int num_tokens, int hidden_size, int inter_size, int top_k,
    int max_groups) {
  __shared__ float s_red[8];
  __shared__ float s_gate_val;
  __shared__ int s_slot_e[32];

  const int tok = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const bool has_shared = (shared_act != nullptr && shared_down_w != nullptr);

  if (has_shared && shared_gate_w != nullptr && hidden_x != nullptr) {
    const half* x_row = hidden_x + static_cast<size_t>(tok) * hidden_size;
    float gsum = 0.0f;
    for (int d = tid; d < hidden_size; d += 256)
      gsum = fmaf(__half2float(__ldg(x_row + d)),
                  __half2float(__ldg(shared_gate_w + d)), gsum);
    const float tot = onecat::sm70::block_reduce_sum<8>(gsum, s_red);
    if (tid == 0) {
      const float rnd = __half2float(__float2half_rn(tot));
      s_gate_val = __fdividef(1.0f, 1.0f + __expf(-rnd));
    }
  } else if (tid == 0) {
    s_gate_val = has_shared ? 1.0f : 0.0f;
  }
  if (tid < top_k && tid < 32) s_slot_e[tid] = -1;
  __syncthreads();

  const int sbeg = tok * top_k, send = sbeg + top_k;
  if (max_groups > 0) {
    const int active = min(__ldg(goff + max_groups), num_tokens * top_k);
    for (int p = tid; p < active; p += 256) {
      const int sl = __ldg(perm + p);
      if (sl >= sbeg && sl < send) {
        int lo = 0, hi = max_groups - 1;
        while (lo < hi) {
          const int mid = lo + ((hi - lo + 1) >> 1);
          if (__ldg(goff + mid) <= p)
            lo = mid;
          else
            hi = mid - 1;
        }
        const int k = sl - sbeg;
        if (k < 32 && p >= __ldg(goff + lo) && p < __ldg(goff + lo + 1))
          s_slot_e[k] = __ldg(gids + lo);
      }
    }
  }
  __syncthreads();

  const int n_tiles = hidden_size >> 5, G = inter_size >> 4;
  const float gate = s_gate_val;
  const half* sh_act_row =
      has_shared ? (shared_act + static_cast<size_t>(tok) * inter_size)
                 : nullptr;

  for (int sub = 0; sub < 4; ++sub) {
    const int col_t = warp * 4 + sub, gcol = tile * 32 + col_t;
    const int ql = qpn2_lane_from_col(col_t);
    float acc = 0.0f;
    if (has_shared) {
      const half* sw = shared_down_w + static_cast<size_t>(gcol) * inter_size;
      float sd = 0.0f;
      for (int k = lane; k < inter_size; k += 32)
        sd = fmaf(__half2float(__ldg(sh_act_row + k)),
                  __half2float(__ldg(sw + k)), sd);
      acc = warp_reduce_sum(sd) * gate;
    }
    for (int k = 0; k < top_k; ++k) {
      const int e = (k < 32) ? s_slot_e[k] : -1;
      if (e < 0) continue;
      const half* arow = inter_slots + static_cast<size_t>(sbeg + k) * inter_size;
      float edot = 0.0f;
      for (int g = lane; g < G; g += 32) {
        uint2 q;
        uint8_t sv;
        if constexpr (Vec4) {
          const size_t boff =
              (static_cast<size_t>(e) * n_tiles + tile) * (G >> 1) * 32u + ql;
          const uint4* cb = reinterpret_cast<const uint4*>(w2_qc) + boff;
          const uint16_t* sb = reinterpret_cast<const uint16_t*>(w2_qs) + boff;
          const uint4 q4 = __ldcs(cb + static_cast<size_t>(g >> 1) * 32u);
          q = ((g & 1) == 0) ? make_uint2(q4.x, q4.y) : make_uint2(q4.z, q4.w);
          const uint16_t s2 = __ldcs(sb + static_cast<size_t>(g >> 1) * 32u);
          sv = static_cast<uint8_t>((s2 >> ((g & 1) * 8)) & 0xFFu);
        } else {
          const size_t boff =
              (static_cast<size_t>(e) * n_tiles + tile) * G * 32u + ql;
          const uint2* cb = reinterpret_cast<const uint2*>(w2_qc) + boff;
          const uint8_t* sb = w2_qs + boff;
          q = __ldcs(cb + static_cast<size_t>(g) * 32u);
          sv = __ldg(sb + static_cast<size_t>(g) * 32u);
        }
        const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sv);
        half2 h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_e2m1x8_qpn2<true>(q.x, sc7, h0, h1, h2, h3);
        dequant_e2m1x8_qpn2<true>(q.y, sc7, h4, h5, h6, h7);
        const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
        const uint4 a23 =
            __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        auto dh2 = [](half2 w, unsigned au) {
          const float2 wf = __half22float2(w);
          const float2 af = __half22float2(*reinterpret_cast<const half2*>(&au));
          return fmaf(af.x, wf.x, af.y * wf.y);
        };
        edot += dh2(h0, a01.x) + dh2(h1, a01.y) + dh2(h2, a01.z) +
                dh2(h3, a01.w) + dh2(h4, a23.x) + dh2(h5, a23.y) +
                dh2(h6, a23.z) + dh2(h7, a23.w);
      }
      edot = warp_reduce_sum(edot) *
             (nvfp4_load_gscale(w2_gs, e, gs_host) * 128.0f *
              nvfp4_load_expert_scale(per_expert_scale, e));
      acc = fmaf(edot, __ldg(topk_weights + sbeg + k), acc);
    }
    if (lane == 0)
      output[static_cast<size_t>(tok) * hidden_size + gcol] =
          __float2half_rn(acc);
  }
}

// ============================================================================
// 4. Route Planner & Direct NVFP4_RAW Fallback Kernels
//    (High-throughput BM64xBN128 SMEM prefill lives in skinny_moe_nvfp4_prefill.cu)
// ============================================================================

__global__ __launch_bounds__(256, 2) void moe_nvfp4_compact_plan_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int S, int E, int max_groups) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E; e += 256) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
  __syncthreads();
  if (tid == 0) {
    int grp = 0, off = 0;
    for (int e = 0; e < E; ++e) {
      const int c = counts[e];
      if (c > 0 && grp < max_groups) {
        gids[grp] = e;
        goff[grp] = off;
        counts[e] = off;
        off += c;
        ++grp;
      } else {
        counts[e] = -1;
      }
    }
    for (int g = grp; g <= max_groups; ++g) {
      goff[g] = off;
      if (g < max_groups) gids[g] = 0;
    }
  }
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E && counts[e] >= 0) perm[atomicAdd(counts + e, 1)] = i;
  }
}

__global__ __launch_bounds__(256, 4) void moe_nvfp4_add_shared_kernel(
    half* __restrict__ output, const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int hidden_size) {
  const size_t total = static_cast<size_t>(M) * hidden_size;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const float sg =
        nvfp4_shared_gate(shared_gate_logits, static_cast<int>(i / hidden_size));
    output[i] = __float2half_rn(
        __half2float(output[i]) + sg * __half2float(__ldg(shared_out + i)));
  }
}

__global__ __launch_bounds__(128, 8) void moe_nvfp4_raw_w13_swiglu_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_c,
    const uint8_t* __restrict__ w13_s, const float* __restrict__ w13_gs,
    float gs_host, const int32_t* __restrict__ expert_ids,
    half* __restrict__ inter_slots, int E, int top_k, int H, int I,
    float swiglu_limit, int32_t activation) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int slot = static_cast<int>(blockIdx.x), lane = threadIdx.x & 31;
  if (col >= I) return;
  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= E) {
    if (lane == 0)
      inter_slots[static_cast<size_t>(slot) * I + col] = __float2half_rn(0.0f);
    return;
  }
  const int G = H >> 4;
  const half* x_row = hidden_states + static_cast<size_t>(slot / top_k) * H;
  const size_t er = static_cast<size_t>(e) * (2 * I);
  const size_t gb = (er + col) * G, ub = (er + I + col) * G;
  float ga = 0.0f, ua = 0.0f;
  for (int g = lane; g < G; g += 32) {
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
    ga = fmaf(nvfp4_dot16_raw_f32(nvfp4_load_u2_safe(w13_c + (gb + g) * 8u), a01,
                                  a23),
              fp8_e4m3_to_f32(__ldg(w13_s + gb + g)), ga);
    ua = fmaf(nvfp4_dot16_raw_f32(nvfp4_load_u2_safe(w13_c + (ub + g) * 8u), a01,
                                  a23),
              fp8_e4m3_to_f32(__ldg(w13_s + ub + g)), ua);
  }
  const float gsc = nvfp4_load_gscale(w13_gs, e, gs_host);
  ga = warp_reduce_sum(ga) * gsc;
  ua = warp_reduce_sum(ua) * gsc;
  if (lane == 0) {
    apply_swiglu_limit(ga, ua, swiglu_limit);
    inter_slots[static_cast<size_t>(slot) * I + col] =
        __float2half_rn(moe_gated_act_f32(ga, ua, activation));
  }
}

__global__ __launch_bounds__(128, 8) void moe_nvfp4_raw_w2_reduce_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_c,
    const uint8_t* __restrict__ w2_s, const float* __restrict__ w2_gs,
    float gs_host, const float* __restrict__ per_expert_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, half* __restrict__ output,
    int E, int top_k, int H, int I) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int tok = static_cast<int>(blockIdx.x), lane = threadIdx.x & 31;
  if (col >= H) return;
  const int G = I >> 4;
  float total = 0.0f;
  for (int tk = 0; tk < top_k; ++tk) {
    const int slot = tok * top_k + tk, e = __ldg(expert_ids + slot);
    if (e < 0 || e >= E) continue;
    const half* arow = inter_slots + static_cast<size_t>(slot) * I;
    const size_t wb = (static_cast<size_t>(e) * H + col) * G;
    float acc = 0.0f;
    for (int g = lane; g < G; g += 32) {
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
      const uint4 a23 =
          __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
      acc = fmaf(nvfp4_dot16_raw_f32(nvfp4_load_u2_safe(w2_c + (wb + g) * 8u),
                                     a01, a23),
                 fp8_e4m3_to_f32(__ldg(w2_s + wb + g)), acc);
    }
    acc = warp_reduce_sum(acc) * nvfp4_load_gscale(w2_gs, e, gs_host) *
          nvfp4_load_expert_scale(per_expert_scale, e);
    if (lane == 0) total = fmaf(__ldg(expert_weights + slot), acc, total);
  }
  if (lane == 0) {
    if (shared_out)
      total = fmaf(nvfp4_shared_gate(shared_gate_logits, tok),
                   __half2float(__ldg(shared_out + static_cast<size_t>(tok) * H +
                                      col)),
                   total);
    output[static_cast<size_t>(tok) * H + col] = __float2half_rn(total);
  }
}

struct Nvfp4HcxTp4LlBufs {
  int32_t rank, device_id;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  float* sq;
  float* dpart;
  uint32_t* bar;
  uint32_t* seq;
};

OnecatStatus skinny_nvfp4_w2_impl(const OnecatMoeSkinnyNvfp4W2Desc* d,
                                  const float* per_expert_scale,
                                  OnecatStream stream) {
  if (!d) {
    onecat::detail::set_last_error("nvfp4_w2: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d->num_tokens == 0) return ONECAT_OK;
  const int32_t M = d->num_tokens;
  const int32_t H = (d->hidden_size > 0) ? d->hidden_size : 2048;
  const int32_t I = (d->inter_size > 0) ? d->inter_size : 128;
  const int32_t tk = (d->top_k > 0) ? d->top_k : 8;
  if (!d->inter_slots || !d->w2_qcodes || !d->w2_qscales || !d->topk_weights ||
      !d->perm || !d->gids || !d->goff || !d->output || M < 0 ||
      (H % 32) != 0 || (I % 16) != 0 || (d->vec4_packed && (I % 32) != 0) ||
      tk <= 0 || tk > 32) {
    onecat::detail::set_last_error("nvfp4_w2: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool flagship_hcx = (H == 2048 && I == 128 && tk == 8 && M <= 64);
  const bool flashnext_hcx = (H == 2560 && tk == 10 && M <= 64);
  if (!flagship_hcx && !flashnext_hcx && d->p2p_ll_handle != nullptr) {
    onecat::detail::set_last_error(
        "nvfp4_w2: direct HCX push requires (H=2048, I=128, K=8) or "
        "(H=2560, K=10) with M<=64");
    return ONECAT_ERR_UNSUPPORTED;
  }
  bool dp = false;
  Nvfp4HcxTp4LlBufs bufs{};
  if (d->p2p_ll_handle != nullptr) {
    OnecatStatus st = onecat_p2p_ll_get_bufs(d->p2p_ll_handle, &bufs);
    if (st != ONECAT_OK) return st;
    dp = true;
  }
  onecat::detail::ScopedDevice dg(
      dp ? bufs.device_id : onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess)
    return onecat::detail::check_cuda(dg.err, "nvfp4_w2");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const int32_t S = M * tk;
  const int32_t mg =
      (d->num_experts > 0 && d->num_experts < S) ? d->num_experts : S;
  const auto* qc = static_cast<const uint8_t*>(d->w2_qcodes);
  const auto* qs = static_cast<const uint8_t*>(d->w2_qscales);
  const auto* inter = static_cast<const half*>(d->inter_slots);
  const auto* hx = static_cast<const half*>(d->hidden_x);
  const auto* sa = static_cast<const half*>(d->shared_act);
  const auto* sd = static_cast<const half*>(d->shared_down_w);
  const auto* sg = static_cast<const half*>(d->shared_gate_w);
  auto* out = static_cast<half*>(d->output);

  uint4* p1 = dp ? bufs.ar[bufs.rank ^ 1] : nullptr;
  uint4* p2 = dp ? bufs.ar[bufs.rank ^ 2] : nullptr;
  uint4* p3 = dp ? bufs.ar[bufs.rank ^ 3] : nullptr;
  const int rk = dp ? bufs.rank : 0;

  // Fast 1-kernel path for M <= 8 flagship (H=2048, I=128, K=8) & Flash-Next
  // (H=2560, I=160, K=10): 450 KiB static scratch, single kernel launch.
  if (M <= 8 && (flagship_hcx || (flashnext_hcx && I == 160))) {
    const uint32_t* seq = dp ? bufs.seq : nullptr;
    if (flagship_hcx) {
      return launch_skinny_nvfp4_w2_fused_m8<2048, 128, 8>(
          d->vec4_packed, dp, qc, qs, d->w2_gscales, d->w2_global_scale_host,
          per_expert_scale, inter, d->topk_weights, d->perm, d->gids, d->goff,
          hx, sa, sd, sg, out, M, mg, p1, p2, p3, seq, rk, cs);
    }
    return launch_skinny_nvfp4_w2_fused_m8<2560, 160, 10>(
        d->vec4_packed, dp, qc, qs, d->w2_gscales, d->w2_global_scale_host,
        per_expert_scale, inter, d->topk_weights, d->perm, d->gids, d->goff, hx,
        sa, sd, sg, out, M, mg, p1, p2, p3, seq, rk, cs);
  }

  // Workspace-backed ZERO-ATOMIC single-pass W2 + parallel multi-warp reduce
  // covering M = 1..512 and BOTH Qwen4 (H=2048, I=128) & Flash-Next (H=2560,
  // I=160) with optional DirectHcxPush for M <= 64 (H=2048/K=8 & H=2560/K=10).
  const bool has_shared = (sa != nullptr && sd != nullptr);
  const int32_t total_tiles = H >> 5;
  const size_t tile_bytes =
      align256(static_cast<size_t>(S) * 32u * sizeof(half)) +
      (has_shared ? align256(static_cast<size_t>(M) * 32u * sizeof(half)) : 0u);
  if (d->workspace != nullptr && d->workspace_bytes >= tile_bytes) {
    const size_t full_y =
        align256(static_cast<size_t>(S) * static_cast<size_t>(H) * sizeof(half));
    const size_t full_sh =
        has_shared
            ? align256(static_cast<size_t>(M) * static_cast<size_t>(H) *
                       sizeof(half))
            : 0u;
    int32_t strip_tiles = total_tiles;
    if (d->workspace_bytes < full_y + full_sh) {
      const size_t bytes_per_tile =
          static_cast<size_t>(S) * 32u * 2u +
          (has_shared ? static_cast<size_t>(M) * 32u * 2u : 0u);
      const size_t usable = d->workspace_bytes > 512u
                                ? (d->workspace_bytes - 512u)
                                : d->workspace_bytes;
      strip_tiles = std::max<int32_t>(
          1, std::min<int32_t>(total_tiles,
                               static_cast<int32_t>(usable / bytes_per_tile)));
      if (strip_tiles >= 4) strip_tiles &= ~3;
    }
    if (dp && strip_tiles < total_tiles) {
      onecat::detail::set_last_error(
          "nvfp4_w2: direct HCX push requires workspace >= full [S,H] + [M,H]");
      return ONECAT_ERR_OOM;
    }

    auto* ws = static_cast<uint8_t*>(d->workspace);
    const int32_t sh_blocks = has_shared ? ((M + 7) >> 3) : 0;
    const int32_t z_split = (M <= 16) ? 1 : ((M <= 256) ? 2 : 4);
    for (int32_t t0 = 0; t0 < total_tiles; t0 += strip_tiles) {
      const int32_t cur_tiles = std::min(strip_tiles, total_tiles - t0);
      const int32_t strip_cols = cur_tiles * 32;
      const size_t y_bytes =
          align256(static_cast<size_t>(S) * strip_cols * sizeof(half));
      auto* ws_y = reinterpret_cast<half*>(ws);
      auto* ws_sh = has_shared ? reinterpret_cast<half*>(ws + y_bytes) : nullptr;
      const dim3 grid_w2(
          static_cast<unsigned>(sh_blocks + std::max(1, mg) * z_split),
          static_cast<unsigned>(ceil_div(cur_tiles, 4)), 1u);
      if (d->vec4_packed) {
        skinny_moe_nvfp4_w2_ws_kernel<true><<<grid_w2, 128, 0, cs>>>(
            qc, qs, d->w2_gscales, d->w2_global_scale_host, per_expert_scale,
            inter, d->perm, d->gids, d->goff, hx, sa, sd, sg, ws_y, ws_sh, M, H,
            I, mg, sh_blocks, t0, cur_tiles, strip_cols, z_split);
      } else {
        skinny_moe_nvfp4_w2_ws_kernel<false><<<grid_w2, 128, 0, cs>>>(
            qc, qs, d->w2_gscales, d->w2_global_scale_host, per_expert_scale,
            inter, d->perm, d->gids, d->goff, hx, sa, sd, sg, ws_y, ws_sh, M, H,
            I, mg, sh_blocks, t0, cur_tiles, strip_cols, z_split);
      }
      OnecatStatus st = check_kernel_launch("skinny_moe_nvfp4_w2_ws_kernel");
      if (st != ONECAT_OK) return st;

      st = launch_skinny_moe_w2_ws_reduce(
          ws_y, ws_sh, d->topk_weights, out, M, H, tk, t0 * 32, strip_cols, dp,
          p1, p2, p3, dp ? ((M <= 8) ? bufs.seq : (bufs.seq + 1)) : nullptr, rk,
          cs);
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }

  if (dp) {
    onecat::detail::set_last_error(
        "nvfp4_w2: workspace direct HCX push requires caller workspace");
    return ONECAT_ERR_OOM;
  }

  // Zero-workspace fallback when caller passes workspace == NULL.
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(H >> 5), 1u);
  if (d->vec4_packed) {
    skinny_moe_nvfp4_w2_generic_kernel<true><<<grid, 256, 0, cs>>>(
        qc, qs, d->w2_gscales, d->w2_global_scale_host, per_expert_scale, inter,
        d->topk_weights, d->perm, d->gids, d->goff, hx, sa, sd, sg, out, M, H,
        I, tk, mg);
  } else {
    skinny_moe_nvfp4_w2_generic_kernel<false><<<grid, 256, 0, cs>>>(
        qc, qs, d->w2_gscales, d->w2_global_scale_host, per_expert_scale, inter,
        d->topk_weights, d->perm, d->gids, d->goff, hx, sa, sd, sg, out, M, H,
        I, tk, mg);
  }
  return check_kernel_launch("skinny_moe_nvfp4_w2_generic_kernel");
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_skinny_nvfp4_w2(const OnecatMoeSkinnyNvfp4W2Desc* d,
                                        OnecatStream stream) {
  return skinny_nvfp4_w2_impl(d, nullptr, stream);
}

OnecatStatus onecat_moe_nvfp4_grouped_forward(
    OnecatSession sess, const OnecatMoeNvfp4GroupedDesc* d,
    OnecatStream stream) {
  if (!d) {
    onecat::detail::set_last_error("nvfp4_grouped: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d->num_tokens == 0) return ONECAT_OK;
  const int32_t M = d->num_tokens, E = d->num_experts, tk = d->top_k;
  const int32_t H = d->hidden_size, I = d->intermediate_size;
  if (!d->hidden_states || !d->w13_codes || !d->w13_scales || !d->w2_codes ||
      !d->w2_scales || !d->expert_ids || !d->expert_weights || !d->output ||
      !d->workspace || M < 0 || E <= 0 || tk <= 0 || tk > 32 || H <= 0 ||
      I <= 0 || (H % 16) != 0 || (I % 16) != 0 ||
      (d->layout != ONECAT_LAYOUT_NVFP4_RAW &&
       d->layout != ONECAT_LAYOUT_NVFP4_QPN2) ||
      (d->activation != ONECAT_MOE_ACT_SWIGLU &&
       d->activation != ONECAT_MOE_ACT_GEGLU)) {
    onecat::detail::set_last_error("nvfp4_grouped: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t act_mode = static_cast<int32_t>(d->activation);
  const int dev_id = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev_id);
  if (dg.err != cudaSuccess)
    return onecat::detail::check_cuda(dg.err, "nvfp4_grouped");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const int32_t S = M * tk;
  auto* ws = static_cast<uint8_t*>(d->workspace);
  const size_t inter_b = align256(static_cast<size_t>(S) * I * sizeof(half));

  // Path A: Direct NVFP4_RAW fallback
  if (d->layout == ONECAT_LAYOUT_NVFP4_RAW) {
    if (d->workspace_bytes < inter_b) {
      onecat::detail::set_last_error("nvfp4_grouped(RAW): workspace too small");
      return ONECAT_ERR_OOM;
    }
    auto* inter = reinterpret_cast<half*>(ws);
    moe_nvfp4_raw_w13_swiglu_kernel<<<
        dim3(static_cast<unsigned>(S), static_cast<unsigned>(ceil_div(I, 4))),
        128, 0, cs>>>(
        static_cast<const half*>(d->hidden_states),
        static_cast<const uint8_t*>(d->w13_codes),
        static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
        d->w13_global_scale_host, d->expert_ids, inter, E, tk, H, I,
        d->swiglu_limit, act_mode);
    OnecatStatus st = check_kernel_launch("moe_nvfp4_raw_w13_swiglu_kernel");
    if (st != ONECAT_OK) return st;
    moe_nvfp4_raw_w2_reduce_kernel<<<
        dim3(static_cast<unsigned>(M), static_cast<unsigned>(ceil_div(H, 4))),
        128, 0, cs>>>(
        inter, static_cast<const uint8_t*>(d->w2_codes),
        static_cast<const uint8_t*>(d->w2_scales), d->w2_gscales,
        d->w2_global_scale_host, d->per_expert_scale, d->expert_ids,
        d->expert_weights, static_cast<const half*>(d->shared_out),
        static_cast<const half*>(d->shared_gate_logits),
        static_cast<half*>(d->output), E, tk, H, I);
    return check_kernel_launch("moe_nvfp4_raw_w2_reduce_kernel");
  }

  // QPN2 / VEC4 validation (I % 32 == 0 for BOTH QPN2 and VEC4!)
  if ((H % 32) != 0 || (I % 32) != 0) {
    onecat::detail::set_last_error(
        "nvfp4_grouped(QPN2): requires H%32==0 and I%32==0");
    return ONECAT_ERR_INVALID_ARG;
  }

  // Path B: Single-pass Skinny Decode + Mid-Batch (M <= 512)
  const int32_t mg = std::min(S, E);
  const size_t cnt_b = align256(static_cast<size_t>(E) * 4u);
  const size_t perm_b = align256(static_cast<size_t>(S) * 4u);
  const size_t gids_b = align256(static_cast<size_t>(mg) * 4u);
  const size_t goff_b = align256(static_cast<size_t>(mg + 1) * 4u);
  const size_t dec_fixed = cnt_b + perm_b + gids_b + goff_b + inter_b;
  const size_t min_w2_tile = align256(static_cast<size_t>(S) * 32u * 2u);
  if (M <= 512 && d->workspace_bytes >= dec_fixed + min_w2_tile) {
    size_t off = 0;
    auto* counts = reinterpret_cast<int32_t*>(ws + off);
    off += cnt_b;
    auto* perm = reinterpret_cast<int32_t*>(ws + off);
    off += perm_b;
    auto* gids = reinterpret_cast<int32_t*>(ws + off);
    off += gids_b;
    auto* goff = reinterpret_cast<int32_t*>(ws + off);
    off += goff_b;
    auto* inter = reinterpret_cast<half*>(ws + off);
    off += inter_b;
    void* w2_ws = ws + off;
    const size_t w2_ws_bytes = d->workspace_bytes - off;

    moe_nvfp4_compact_plan_kernel<<<1, 256, 0, cs>>>(
        d->expert_ids, counts, perm, gids, goff, S, E, mg);
    OnecatStatus st = check_kernel_launch("moe_nvfp4_compact_plan_kernel");
    if (st != ONECAT_OK) return st;

    OnecatMoeSkinnyNvfp4W13Desc w13{};
    w13.x = d->hidden_states;
    w13.w13_qcodes = d->w13_codes;
    w13.w13_qscales = d->w13_scales;
    w13.w13_gscales = d->w13_gscales;
    w13.w13_global_scale_host = d->w13_global_scale_host;
    w13.perm = perm;
    w13.gids = gids;
    w13.goff = goff;
    w13.inter_slots = inter;
    w13.num_tokens = M;
    w13.num_experts = E;
    w13.hidden_size = H;
    w13.inter_size = I;
    w13.top_k = tk;
    w13.swiglu_limit = d->swiglu_limit;
    w13.vec4_interleaved = d->vec4_interleaved;
    st = launch_skinny_nvfp4_w13_ex(&w13, act_mode, stream);
    if (st != ONECAT_OK) return st;

    OnecatMoeSkinnyNvfp4W2Desc w2{};
    w2.inter_slots = inter;
    w2.w2_qcodes = d->w2_codes;
    w2.w2_qscales = d->w2_scales;
    w2.w2_gscales = d->w2_gscales;
    w2.w2_global_scale_host = d->w2_global_scale_host;
    w2.topk_weights = d->expert_weights;
    w2.perm = perm;
    w2.gids = gids;
    w2.goff = goff;
    w2.output = d->output;
    w2.workspace = w2_ws;
    w2.workspace_bytes = w2_ws_bytes;
    w2.num_tokens = M;
    w2.hidden_size = H;
    w2.inter_size = I;
    w2.top_k = tk;
    w2.num_experts = E;
    w2.vec4_packed = d->vec4_interleaved;
    st = skinny_nvfp4_w2_impl(&w2, d->per_expert_scale, stream);
    if (st != ONECAT_OK) return st;

    if (d->shared_out != nullptr) {
      const size_t total = static_cast<size_t>(M) * H;
      const unsigned blks = static_cast<unsigned>(
          std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
      moe_nvfp4_add_shared_kernel<<<blks, 256, 0, cs>>>(
          static_cast<half*>(d->output),
          static_cast<const half*>(d->shared_out),
          static_cast<const half*>(d->shared_gate_logits), M, H);
      return check_kernel_launch("moe_nvfp4_add_shared_kernel");
    }
    return ONECAT_OK;
  }

  // Path C: High-Throughput Double-Buffered SMEM BM64xBN128 Prefill
  // (M > 512 or tight workspace; lives in skinny_moe_nvfp4_prefill.cu).
  return launch_moe_nvfp4_prefill(d, dev_id, cs);
}

}  // extern "C"

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

OnecatStatus launch_moe_nvfp4_grouped_softcap(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream) {
  if (!desc || desc->num_tokens == 0) return ONECAT_OK;
  const int32_t M = desc->num_tokens, E = desc->num_experts, tk = desc->top_k;
  const int32_t H = desc->hidden_size, I = desc->intermediate_size;
  if (desc->layout != ONECAT_LAYOUT_NVFP4_QPN2 || tk > 32 || (H % 32) != 0 ||
      (I % 32) != 0) {
    onecat::detail::set_last_error(
        "nvfp4_softcap(QPN2): requires QPN2 layout, top_k<=32, H%32==0, I%32==0");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dg(dev_id);
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "nvfp4_softcap(QPN2)");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const int32_t S = M * tk;
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  const size_t inter_b = align256(static_cast<size_t>(S) * I * sizeof(half));

  const int32_t mg = std::min(S, E);
  const size_t cnt_b = align256(static_cast<size_t>(E) * 4u);
  const size_t perm_b = align256(static_cast<size_t>(S) * 4u);
  const size_t gids_b = align256(static_cast<size_t>(mg) * 4u);
  const size_t goff_b = align256(static_cast<size_t>(mg + 1) * 4u);
  const size_t dec_fixed = cnt_b + perm_b + gids_b + goff_b + inter_b;
  const size_t min_w2_tile = align256(static_cast<size_t>(S) * 32u * 2u);
  if (M <= 512 && desc->workspace_bytes >= dec_fixed + min_w2_tile) {
    size_t off = 0;
    auto* counts = reinterpret_cast<int32_t*>(ws + off);
    off += cnt_b;
    auto* perm = reinterpret_cast<int32_t*>(ws + off);
    off += perm_b;
    auto* gids = reinterpret_cast<int32_t*>(ws + off);
    off += gids_b;
    auto* goff = reinterpret_cast<int32_t*>(ws + off);
    off += goff_b;
    auto* inter = reinterpret_cast<half*>(ws + off);
    off += inter_b;
    void* w2_ws = ws + off;
    const size_t w2_ws_bytes = desc->workspace_bytes - off;

    moe_nvfp4_compact_plan_kernel<<<1, 256, 0, cs>>>(
        desc->expert_ids, counts, perm, gids, goff, S, E, mg);
    OnecatStatus st = check_kernel_launch("moe_nvfp4_compact_plan_kernel");
    if (st != ONECAT_OK) return st;

    OnecatMoeSkinnyNvfp4W13Desc w13{};
    w13.x = desc->hidden_states;
    w13.w13_qcodes = desc->w13_codes;
    w13.w13_qscales = desc->w13_scales;
    w13.w13_gscales = desc->w13_gscales;
    w13.w13_global_scale_host = desc->w13_global_scale_host;
    w13.perm = perm;
    w13.gids = gids;
    w13.goff = goff;
    w13.inter_slots = inter;
    w13.num_tokens = M;
    w13.num_experts = E;
    w13.hidden_size = H;
    w13.inter_size = I;
    w13.top_k = tk;
    w13.swiglu_limit = 0.0f;
    w13.vec4_interleaved = desc->vec4_interleaved;
    st = launch_skinny_nvfp4_w13_ex(&w13, ONECAT_MOE_ACT_SWIGLU, stream,
                                    desc->gate_softcap, desc->up_softcap);
    if (st != ONECAT_OK) return st;

    OnecatMoeSkinnyNvfp4W2Desc w2{};
    w2.inter_slots = inter;
    w2.w2_qcodes = desc->w2_codes;
    w2.w2_qscales = desc->w2_scales;
    w2.w2_gscales = desc->w2_gscales;
    w2.w2_global_scale_host = desc->w2_global_scale_host;
    w2.topk_weights = desc->expert_weights;
    w2.perm = perm;
    w2.gids = gids;
    w2.goff = goff;
    w2.output = desc->output;
    w2.workspace = w2_ws;
    w2.workspace_bytes = w2_ws_bytes;
    w2.num_tokens = M;
    w2.hidden_size = H;
    w2.inter_size = I;
    w2.top_k = tk;
    w2.num_experts = E;
    w2.vec4_packed = desc->vec4_interleaved;
    return skinny_nvfp4_w2_impl(&w2, nullptr, stream);
  }

  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = desc->hidden_states;
  gd.w13_codes = desc->w13_codes;
  gd.w13_scales = desc->w13_scales;
  gd.w13_gscales = desc->w13_gscales;
  gd.w13_global_scale_host = desc->w13_global_scale_host;
  gd.w2_codes = desc->w2_codes;
  gd.w2_scales = desc->w2_scales;
  gd.w2_gscales = desc->w2_gscales;
  gd.w2_global_scale_host = desc->w2_global_scale_host;
  gd.expert_ids = desc->expert_ids;
  gd.expert_weights = desc->expert_weights;
  gd.output = desc->output;
  gd.workspace = desc->workspace;
  gd.workspace_bytes = desc->workspace_bytes;
  gd.num_tokens = M;
  gd.num_experts = E;
  gd.top_k = tk;
  gd.hidden_size = H;
  gd.intermediate_size = I;
  gd.swiglu_limit = 0.0f;
  gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gd.vec4_interleaved = desc->vec4_interleaved;
  gd.activation = ONECAT_MOE_ACT_SWIGLU;
  return launch_moe_nvfp4_prefill(&gd, dev_id, cs, desc->gate_softcap,
                                  desc->up_softcap);
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat
