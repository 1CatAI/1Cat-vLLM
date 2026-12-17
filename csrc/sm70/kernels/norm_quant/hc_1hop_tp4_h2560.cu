// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 1-Hop TP4 Full-Mesh Fused HyperConnection for H=2560,
// LORA=320, HC=4, NC_T=80 (M<=8, 9<=M<=64, and AR+Combine, SM70).
//
// Mini-PD Green Context Deadlock Safety:
//   - EVERY kernel uses grid=80 (NC_T=80, 32 cols/CTA), block=256 (8 warps),
//     __launch_bounds__(256, 2), and static SMEM <= 35.5 KiB (<= 48 KiB).
//   - On Volta SM70 (96 KiB SMEM carveout, 65536 regs/SM), (256T, 2 CTAs/SM) grants
//     the full 128 regs/thread (lmem == 0B) and fits all 80 CTAs simultaneously on
//     any >=40-SM Mini-PD Main Decode Green Context (unlocking 40P/40D & 24P/56D).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <atomic>

#include "hc_common.cuh"

namespace {

using namespace onecat::sm70::hc_detail;

constexpr int kH2560Hd = 2560;
constexpr int kH2560Kd = 10240;
constexpr int kH2560NcInt = 80;
constexpr int kH2560Lora = 320;
constexpr int kH2560InjCta = kH2560NcInt - 1;
constexpr int kH2560RedLd = 34;

// ============================================================================
// 1. 8-Warp/CTA (<<<80, 256>>>) 1-Hop FP16 HCX Kernel for H=2560, LORA=320,
//    HC=4, 1 <= M <= 8.
//    Static SMEM: 23,392 B (mode 1) / 18,528 B (modes 0, 3, 4) <= 48 KiB.
// ============================================================================
template <int QPN8_MODE = 0>
__global__ __launch_bounds__(256, 2) void hcx_h2560_m8_1hop_w8_kernel(
    Hcx1HopArgs a) {
  constexpr int kOpartW = (QPN8_MODE == 1) ? 16 : 1;
  constexpr int kOscaleK = (QPN8_MODE == 1) ? 12 : 1;

  const int i = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5, lane = t & 31;
  const int M = a.M, rk = a.rank;
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int row = warp, col = 32 * i + lane;
  const bool act = (warp < M);
  const int n_ar4 = M * 4;
  const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int rw_od = rw_ev | 2;
  const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;

  uint32_t base = 0u;
  [[maybe_unused]] uint32_t ep_reg = 0u, ar_ep_w = 0u;
  if constexpr (QPN8_MODE == 3) {
    if (warp < 3 && lane == 0) {
      ar_ep_w = hcx_ld_local_u32(a.seq);
      if (warp == 0) base = hcx_ld_local_u32(a.bar + 3);
    }
  } else if (t == 0) {
    ep_reg = hcx_ld_local_u32(a.seq);
    base = hcx_ld_local_u32(a.bar + 3);
  }

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    struct {
      __align__(16) float o_part[kOpartW][8][kH2560RedLd];
      __align__(16) float oscale_f[kOscaleK][32];
    } s0;
    struct {
      __align__(16) half2 dp_h2[4][8][40];
      __align__(16) half dp_inj[8][4];
    } st3;
    struct {
      __align__(16) float red4[8][4][8];
    } st4;
    struct {
      __align__(16) half ls[8][kH2560Lora + 8];
      __align__(16) float red[8][8][kH2560RedLd];
      __align__(16) uint16_t s_hb[8][8];
    } st5;
  } sh;
  __shared__ float rr[8][4];
  __shared__ __align__(16) uint16_t s_inj_h[8];
  __shared__ __align__(16) uint16_t s_inj_all[4][8];
  __shared__ uint32_t s_ep;

  // ---- Stage 0 & 1a: Optional K=1536 QPN8 out_proj + 3-warp AR push ----
  float v = 0.0f;
  if constexpr (QPN8_MODE == 1) {
    const uint4* const code_ptr =
        a.oproj_codes + static_cast<size_t>(i) * 96 * 32 + lane;
    sh.s0.oscale_f[warp][lane] = __half2float(
        __ldg(a.oproj_scales + static_cast<size_t>(warp) * kH2560Hd + col));
    if (warp < 4) {
      sh.s0.oscale_f[8 + warp][lane] = __half2float(__ldg(
          a.oproj_scales + static_cast<size_t>(8 + warp) * kH2560Hd + col));
    }
    const half* const ox_row =
        a.p0 + static_cast<size_t>((r8 < M) ? r8 : (M - 1)) * 1536;
    {
      float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      h2560_oproj_4grp(acc1, code_ptr, ox_row, warp * 8);
      h2560_oproj_4grp(acc1, code_ptr, ox_row, warp * 8 + 4);
      h2560_store_mma_f2(&sh.s0.o_part[warp][0][0], kH2560RedLd, rw_ev, rw_od,
                         c_lo, acc1);
    }
    {
      float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      h2560_oproj_4grp(acc2, code_ptr, ox_row, 64 + warp * 4);
      h2560_store_mma_f2(&sh.s0.o_part[8 + warp][0][0], kH2560RedLd, rw_ev,
                         rw_od, c_lo, acc2);
    }
    if (t == 0) s_ep = ep_reg;
    __syncthreads();

    uint16_t loc_bits = 0u;
    if (act) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sum = fmaf(sh.s0.o_part[k][row][lane], sh.s0.oscale_f[k][lane], sum);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float pk = sh.s0.o_part[8 + k * 2][row][lane] +
                         sh.s0.o_part[8 + k * 2 + 1][row][lane];
        sum = fmaf(pk, sh.s0.oscale_f[8 + k][lane], sum);
      }
      const half loc_h =
          __float2half_rn(fminf(fmaxf(sum, -65504.0f), 65504.0f));
      v = __half2float(loc_h);
      loc_bits = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    h2560_ar_m8_push(a.ar, s_ar, (s_ep + 1u) & 3u, rk, p1, p2, p3, i, warp,
                     lane, n_ar4);
  } else if constexpr (QPN8_MODE == 0) {
    uint16_t loc_bits = 0u;
    if (act) {
      const half loc_h = __ldg(a.p0 + row * kH2560Hd + col);
      v = __half2float(loc_h);
      loc_bits = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    if (t == 0) s_ep = ep_reg;
    __syncthreads();
    h2560_ar_m8_push(a.ar, s_ar, (s_ep + 1u) & 3u, rk, p1, p2, p3, i, warp,
                     lane, n_ar4);
  } else if constexpr (QPN8_MODE == 3) {
    if (warp < 3) {
      if (t == 0) s_ep = ar_ep_w;
      ar_ep_w = __shfl_sync(0xffffffffu, ar_ep_w, 0);
    }
  } else if (t == 0) {
    s_ep = ep_reg;
  }

  // ---- Stage 1b: Overlap wd_fp16 (dw=0..7) + res/nw/inj/inj_w with NVLink ----
  uint4 wreg[4];
  h2560_load_w4(wreg, a.wd_fp16 + static_cast<size_t>(i * 10 + warp) * 128 + lane);
  half resv[4], nwv[4];
  half p0_h = __float2half_rn(0.0f);
  uint2 inj_raw = make_uint2(0u, 0u);
  const half iw_h =
      __ldg(a.inj_w + static_cast<size_t>(i * 4 + (warp & 3)) * 32 + lane);
  if (act) {
    if constexpr (QPN8_MODE == 3) p0_h = __ldg(a.p0 + row * kH2560Hd + col);
    if constexpr (QPN8_MODE != 4) {
      inj_raw = __ldg(reinterpret_cast<const uint2*>(a.inj + row * 4));
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      resv[b] = a.res[row * kH2560Kd + b * kH2560Hd + col];
      nwv[b] = __ldg(a.nw + (a.nw_full ? b * kH2560Hd + col : col));
    }
  }

  if constexpr (QPN8_MODE != 4) {
    if (warp < 3 && lane < n_ar4) {
      const uint32_t ar_pg = ((QPN8_MODE == 3 ? ar_ep_w : s_ep) + 1u) & 3u;
      const int src_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
      const uint4* const src =
          h2560_ptr4(a.ar, rk) + static_cast<size_t>(ar_pg) * kH2560ArM8PageU4 +
          (src_p * kH2560NcInt + i) * 32;
      reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] =
          h2560_poll_u4(src + lane);
    }
    __syncthreads();
  }

  // ---- Stage 2: Combine + sq4 + locally-scaled xs ----
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  half2 o_h2[2] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  {
    float ob[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sums[4];
    if constexpr (QPN8_MODE == 4) {
      o_h2[0] = __halves2half2(resv[0], resv[1]);
      o_h2[1] = __halves2half2(resv[2], resv[3]);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        ob[b] = __half2float(resv[b]);
        sums[b] = act ? ob[b] * ob[b] : 0.0f;
      }
    } else {
      float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float B = 0.0f;
      if (act) {
        h2560_decode_inj_g(inj_raw, lane, g);
        if constexpr (QPN8_MODE == 3) v = __half2float(p0_h);
        B = h2560_rank4_sum(rk, v, s_peer[0][row][lane], s_peer[1][row][lane],
                            s_peer[2][row][lane]);
      }
      half oh[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        oh[b] = __float2half_rn(
            fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.0f), 65504.0f));
        ob[b] = __half2float(oh[b]);
        sums[b] = act ? ob[b] * ob[b] : 0.0f;
      }
      o_h2[0] = __halves2half2(oh[0], oh[1]);
      o_h2[1] = __halves2half2(oh[2], oh[3]);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b) sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
    if (lane == 0 && act) {
      h2560_st_cg_f4(sq4 + row * kH2560NcInt + i,
                     make_float4(sums[0], sums[1], sums[2], sums[3]));
    }
    const float my_sum = (lane == 0) ? sums[0]
                                     : ((lane == 1) ? sums[1]
                                                    : ((lane == 2) ? sums[2] : sums[3]));
    float inv_lane = 0.0f;
    if (lane < 4) {
      inv_lane = hcx_fast_rsqrtf(my_sum * (1.0f / 32.0f) + a.eps);
      rr[row][lane] = act ? hcx_fast_rcpf(inv_lane) : 0.0f;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float o_sc = ob[b] * __shfl_sync(0xffffffffu, inv_lane, b);
      const float xs_f =
          fminf(fmaxf(o_sc + o_sc * __half2float(nwv[b]), -65504.0f), 65504.0f);
      xs[row][b * 32 + lane] = act ? __float2half_rn(xs_f) : __float2half_rn(0.0f);
    }
  }
  __syncthreads();

  // ---- Stage 3: FP16 wd MMA (dw=0..7 then dw=8..9 || inj) + dpart flush ----
  auto store_dp_h2 = [&](int b_out, int np_lo, const float (&acc)[8]) {
    if (rw_ev < M) {
      const float r_ev = rr[rw_ev][b_out];
      sh.st3.dp_h2[b_out][rw_ev][np_lo] =
          __floats2half2_rn(acc[0] * r_ev, acc[1] * r_ev);
      sh.st3.dp_h2[b_out][rw_ev][np_lo + 2] =
          __floats2half2_rn(acc[4] * r_ev, acc[5] * r_ev);
    }
    if (rw_od < M) {
      const float r_od = rr[rw_od][b_out];
      sh.st3.dp_h2[b_out][rw_od][np_lo] =
          __floats2half2_rn(acc[2] * r_od, acc[3] * r_od);
      sh.st3.dp_h2[b_out][rw_od][np_lo + 2] =
          __floats2half2_rn(acc[6] * r_od, acc[7] * r_od);
    }
  };
  {
    const int tile_d = warp >> 2, b_out = warp & 3;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    h2560_wd_mma_2step(acc, &xs[r8][0], b_out, wreg);
    store_dp_h2(b_out, tile_d * 16 + quad * 4 + ((lane >> 1) & 1), acc);
  }
  if (warp < 2) {
    h2560_load_w4(wreg, a.wd_fp16 + static_cast<size_t>(i * 10 + 8 + warp) * 128 + lane);
    const int b_out = warp * 2 + (quad >> 1);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    h2560_wd_mma_2step(acc, &xs[r8][0], b_out, wreg);
    store_dp_h2(b_out, 32 + (quad & 1) * 4 + ((lane >> 1) & 1), acc);
  } else if (warp >= 4) {
    const int b = warp & 3;
    const float iw = __half2float(iw_h);
    auto run_inj4 = [&](int rw_beg) {
      float a0 = (rw_beg + 0 < M) ? (__half2float(xs[rw_beg + 0][b * 32 + lane]) * iw) : 0.0f;
      float a1 = (rw_beg + 1 < M) ? (__half2float(xs[rw_beg + 1][b * 32 + lane]) * iw) : 0.0f;
      float a2 = (rw_beg + 2 < M) ? (__half2float(xs[rw_beg + 2][b * 32 + lane]) * iw) : 0.0f;
      float a3 = (rw_beg + 3 < M) ? (__half2float(xs[rw_beg + 3][b * 32 + lane]) * iw) : 0.0f;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, s);
        a1 += __shfl_xor_sync(0xffffffffu, a1, s);
        a2 += __shfl_xor_sync(0xffffffffu, a2, s);
        a3 += __shfl_xor_sync(0xffffffffu, a3, s);
      }
      if (lane == 0) {
        if (rw_beg + 0 < M) sh.st3.dp_inj[rw_beg + 0][b] = __float2half_rn(a0 * rr[rw_beg + 0][b]);
        if (rw_beg + 1 < M) sh.st3.dp_inj[rw_beg + 1][b] = __float2half_rn(a1 * rr[rw_beg + 1][b]);
        if (rw_beg + 2 < M) sh.st3.dp_inj[rw_beg + 2][b] = __float2half_rn(a2 * rr[rw_beg + 2][b]);
        if (rw_beg + 3 < M) sh.st3.dp_inj[rw_beg + 3][b] = __float2half_rn(a3 * rr[rw_beg + 3][b]);
      }
    };
    run_inj4(0);
    if (M > 4) run_inj4(4);
  }
  __syncthreads();

  const uint32_t ep = s_ep, tag = ep + 1u;
  const uint32_t page4 = tag & 3u, clr_page4 = (tag + 2u) & 3u;
  const size_t lora_poff = static_cast<size_t>(page4) * kH2560LoraM8PageU4;
  uint4* const lora_rk = h2560_ptr4(a.lora, rk) + lora_poff;

  for (int idx = t; idx < M * 40; idx += 256) {
    const int v_i = idx & 3, slot = idx >> 2;
    const int rw_d = slot / 10, blk8_d = slot - rw_d * 10;
    h2560_st_cg4(reinterpret_cast<uint4*>(a.dpart) +
                     (static_cast<size_t>(slot) * kH2560NcInt + i) * 4 + v_i,
                 *reinterpret_cast<const uint4*>(&sh.st3.dp_h2[v_i][rw_d][blk8_d * 4]));
  }
  if (t < M) {
    h2560_st_cg_u2(reinterpret_cast<uint2*>(a.dpart) + 51200 + t * kH2560NcInt + i,
                   *reinterpret_cast<const uint2*>(&sh.st3.dp_inj[t][0]));
  }
  hcx_grid_bar_epoch(a.bar + 2, base + kH2560NcInt);

  // ---- Stage 4: Deterministic 80-CTA dpart reduction + SiLU(/4) + LoRA push ----
  const int rw4 = i / 10, blk8 = i - rw4 * 10;
  const bool has4 = (rw4 < M);
  if (has4) {
    const uint4* const dpart_slot =
        reinterpret_cast<const uint4*>(a.dpart) + static_cast<size_t>(i) * 320;
    float p[8];
    unpack_u4_to_f32x8(__ldcg(dpart_slot + t), p[0], p[1], p[2], p[3], p[4],
                       p[5], p[6], p[7]);
    if (warp < 2) {
      float q[8];
      unpack_u4_to_f32x8(__ldcg(dpart_slot + 256 + t), q[0], q[1], q[2], q[3],
                         q[4], q[5], q[6], q[7]);
#pragma unroll
      for (int k = 0; k < 8; ++k) p[k] += q[k];
    }
#pragma unroll
    for (int s = 4; s <= 16; s <<= 1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) p[k] += __shfl_xor_sync(0xffffffffu, p[k], s);
    }
    if (lane < 4) {
      *reinterpret_cast<float4*>(&sh.st4.red4[warp][lane][0]) =
          make_float4(p[0], p[1], p[2], p[3]);
      *reinterpret_cast<float4*>(&sh.st4.red4[warp][lane][4]) =
          make_float4(p[4], p[5], p[6], p[7]);
    }
    if (warp == 7) {
      float s0, s1, s2, s3;
      h2560_reduce_sq4_80(sq4 + rw4 * kH2560NcInt, lane, s0, s1, s2, s3);
      const float my_sum =
          (lane == 0) ? s0 : ((lane == 1) ? s1 : ((lane == 2) ? s2 : s3));
      if (lane < 4) rr[rw4][lane] = rsqrtf(my_sum * (1.0f / 2560.0f) + a.eps);
    }
  }
  __syncthreads();

  if (has4 && warp == 0) {
    const int b_l = lane >> 3, c_l = lane & 7;
    const float pb =
        ((sh.st4.red4[0][b_l][c_l] + sh.st4.red4[1][b_l][c_l]) +
         (sh.st4.red4[2][b_l][c_l] + sh.st4.red4[3][b_l][c_l])) +
        ((sh.st4.red4[4][b_l][c_l] + sh.st4.red4[5][b_l][c_l]) +
         (sh.st4.red4[6][b_l][c_l] + sh.st4.red4[7][b_l][c_l]));
    const float r_b = rr[rw4][b_l];
    const float pb1 = __shfl_down_sync(0xffffffffu, pb, 8);
    const float pb2 = __shfl_down_sync(0xffffffffu, pb, 16);
    const float pb3 = __shfl_down_sync(0xffffffffu, pb, 24);
    const float r1 = __shfl_down_sync(0xffffffffu, r_b, 8);
    const float r2 = __shfl_down_sync(0xffffffffu, r_b, 16);
    const float r3 = __shfl_down_sync(0xffffffffu, r_b, 24);
    uint32_t h_lane = 0u;
    if (lane < 8) {
      const float q = fmaf(r3, pb3, fmaf(r2, pb2, fmaf(r1, pb1, r_b * pb)));
      const float xx = q * 0.25f;
      h_lane = hcx_escape_sentinel_u16(
          __half_as_ushort(__float2half_rn(xx * hcx_sigm(xx))));
    }
    const uint32_t p_lo = h_lane | (__shfl_down_sync(0xffffffffu, h_lane, 1) << 16);
    const uint4 pv = make_uint4(
        __shfl_sync(0xffffffffu, p_lo, 0), __shfl_sync(0xffffffffu, p_lo, 2),
        __shfl_sync(0xffffffffu, p_lo, 4), __shfl_sync(0xffffffffu, p_lo, 6));
    if (lane < 4) {
      const int dst_rk = (lane == 0) ? p1 : ((lane == 1) ? p2 : ((lane == 2) ? p3 : rk));
      hcx_st_vol4(h2560_ptr4(a.lora, dst_rk) + lora_poff +
                      hcx_h2560_lora_off_u4(rw4, rk, blk8),
                  pv);
    }
  }
  __syncthreads();

  // ---- Stage 5a: inj push (CTA 79) + wu_fp16 load + xv_reg + LoRA poll ----
  if (i == kH2560InjCta) {
    if (act) {
      const uint2* const dph_inj = reinterpret_cast<const uint2*>(a.dpart) + 51200;
      const uint2 ih0 = hcx_ldcg2(dph_inj + row * kH2560NcInt + lane);
      const uint2 ih1 = hcx_ldcg2(dph_inj + row * kH2560NcInt + 32 + lane);
      const uint2 ih2 = (lane < 16)
                            ? hcx_ldcg2(dph_inj + row * kH2560NcInt + 64 + lane)
                            : make_uint2(0u, 0u);
      const float2 g0a = __half22float2(*reinterpret_cast<const half2*>(&ih0.x));
      const float2 g0b = __half22float2(*reinterpret_cast<const half2*>(&ih0.y));
      const float2 g1a = __half22float2(*reinterpret_cast<const half2*>(&ih1.x));
      const float2 g1b = __half22float2(*reinterpret_cast<const half2*>(&ih1.y));
      const float2 g2a = __half22float2(*reinterpret_cast<const half2*>(&ih2.x));
      const float2 g2b = __half22float2(*reinterpret_cast<const half2*>(&ih2.y));
      float ipb[4] = {(g0a.x + g1a.x) + g2a.x, (g0a.y + g1a.y) + g2a.y,
                      (g0b.x + g1b.x) + g2b.x, (g0b.y + g1b.y) + g2b.y};
      float s0, s1, s2, s3;
      h2560_reduce_sq4_80(sq4 + row * kH2560NcInt, lane, s0, s1, s2, s3);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
      }
      const float my_sum =
          (lane == 0) ? s0 : ((lane == 1) ? s1 : ((lane == 2) ? s2 : s3));
      const float rl =
          (lane < 4) ? rsqrtf(my_sum * (1.0f / 2560.0f) + a.eps) : 0.0f;
      const float iq = fmaf(__shfl_sync(0xffffffffu, rl, 3), ipb[3],
                            fmaf(__shfl_sync(0xffffffffu, rl, 2), ipb[2],
                                 fmaf(__shfl_sync(0xffffffffu, rl, 1), ipb[1],
                                      __shfl_sync(0xffffffffu, rl, 0) * ipb[0])));
      if (lane == 0) {
        s_inj_h[row] =
            hcx_escape_sentinel_u16(__half_as_ushort(__float2half_rn(iq)));
      }
    } else if (lane == 0) {
      s_inj_h[row] = 0u;
    }
    __syncthreads();
    if (warp == 0 && lane < 4) {
      const int dst_rk = (lane == 0) ? p1 : ((lane == 1) ? p2 : ((lane == 2) ? p3 : rk));
      hcx_st_vol4(h2560_ptr4(a.lora, dst_rk) + lora_poff +
                      hcx_h2560_m8_inj_off_u4(rk),
                  *reinterpret_cast<const uint4*>(&s_inj_h[0]));
    }
  }

  uint4 wreg_u[5];
  h2560_load_w5(wreg_u, a.wu_fp16 + static_cast<size_t>(i * 8 + warp) * 160 + lane);

  float xv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (act) {
    float s0, s1, s2, s3;
    h2560_reduce_sq4_80(sq4 + row * kH2560NcInt, lane, s0, s1, s2, s3);
    if ((lane >> 3) == rk) {
      const float2 f01 = __half22float2(o_h2[0]);
      const float2 f23 = __half22float2(o_h2[1]);
      const float fv[4] = {f01.x, f01.y, f23.x, f23.y};
      const float sv[4] = {s0, s1, s2, s3};
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = fv[b] * rsqrtf(sv[b] * (1.0f / 2560.0f) + a.eps);
        y += y * __half2float(nwv[b]);
        xv_reg[b] = __half2float(__float2half_rn(y));
      }
    }
  }

  {
    const int r_ld = (warp + i) & 7, sr_rot = i & 3;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx40 = pass * 32 + lane;
      if (idx40 < 40) {
        const int sr_raw = idx40 / 10, k10 = idx40 - sr_raw * 10;
        const int sr = (sr_raw + sr_rot) & 3;
        const uint4 lv = (r_ld < M)
                             ? h2560_poll_u4<true>(
                                   lora_rk + hcx_h2560_lora_off_u4(r_ld, sr, k10))
                             : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh.st5.ls[r_ld][(sr * 10 + k10) * 8]) = lv;
      }
    }
  }
  __syncthreads();

  // ---- Stage 5b: 8-warp balanced FP16 wu MMA (40 K/warp = 5 u4/warp) ----
  {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    h2560_wu_mma_5step(acc, &sh.st5.ls[r8][0], warp * 40, wreg_u);
    h2560_store_mma_f2(&sh.st5.red[warp][0][0], kH2560RedLd, rw_ev, rw_od, c_lo,
                       acc);
  }
  __syncthreads();

  // ---- Stage 5c: Gate-mix + 3-warp hb push/poll + stores + clears ----
  half out_h = __float2half_rn(0.0f);
  if (act) {
    const float u_lane =
        ((sh.st5.red[0][row][lane] + sh.st5.red[1][row][lane]) +
         (sh.st5.red[2][row][lane] + sh.st5.red[3][row][lane])) +
        ((sh.st5.red[4][row][lane] + sh.st5.red[5][row][lane]) +
         (sh.st5.red[6][row][lane] + sh.st5.red[7][row][lane]));
    const float sg_lane = hcx_sigm(__half2float(__float2half_rn(u_lane)));
    const int h8 = lane & 7;
    float mixed = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
      if ((lane >> 3) == rk) mixed = fmaf(sg, xv_reg[b], mixed);
    }
    if ((lane >> 3) == rk) {
      out_h = __float2half_rn(mixed * 0.25f);
      sh.st5.s_hb[row][h8] = hcx_escape_sentinel_u16(__half_as_ushort(out_h));
    }
  }
  __syncthreads();

  const size_t hb_poff = static_cast<size_t>(page4) * kH2560HbM8PageU4;
  if (warp < 3 && lane < M) {
    const int dst_rk = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(a.hb, dst_rk) + hb_poff + (rk * kH2560NcInt + i) * 8 +
                    lane,
                reinterpret_cast<const uint4*>(&sh.st5.s_hb[0][0])[lane]);
  }
  if (act && (lane >> 3) == rk) a.blk_out[row * kH2560Hd + col] = out_h;
  if (act) {
    if constexpr (QPN8_MODE != 4) {
      a.res_out[row * kH2560Kd + 0 * kH2560Hd + col] = __low2half(o_h2[0]);
      a.res_out[row * kH2560Kd + 1 * kH2560Hd + col] = __high2half(o_h2[0]);
      a.res_out[row * kH2560Kd + 2 * kH2560Hd + col] = __low2half(o_h2[1]);
      a.res_out[row * kH2560Kd + 3 * kH2560Hd + col] = __high2half(o_h2[1]);
    }
  }

  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if (warp >= 3 && warp < 6 && lane < n_ar4) {
    if constexpr (QPN8_MODE != 4) {
      const int src_p = (warp == 3) ? p1 : ((warp == 4) ? p2 : p3);
      hcx_st_vol4(h2560_ptr4(a.ar, rk) +
                      static_cast<size_t>(page4) * kH2560ArM8PageU4 +
                      (src_p * kH2560NcInt + i) * 32 + lane,
                  sent);
    }
  } else if (warp == 6 && lane < 24) {
    const int clr_idx = lane >> 3;
    const int clr_p = (clr_idx == 0) ? p1 : ((clr_idx == 1) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(a.hb, rk) +
                    static_cast<size_t>(clr_page4) * kH2560HbM8PageU4 +
                    (clr_p * kH2560NcInt + i) * 8 + (lane & 7),
                sent);
  } else if (warp == 7) {
    h2560_clear_lora_m8(h2560_ptr4(a.lora, rk), clr_page4, i, lane, sent);
    if (i == kH2560InjCta) {
      if (lane < 4) {
        *reinterpret_cast<uint4*>(&s_inj_all[lane][0]) =
            h2560_poll_u4(lora_rk + hcx_h2560_m8_inj_off_u4(lane));
      }
      __syncwarp();
      if (lane < M * 4) {
        a.inj_out[lane] = __ushort_as_half(s_inj_all[lane & 3][lane >> 2]);
      }
    }
  }

  if (warp < 3 && lane < M) {
    const int src_rk = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    const uint4 pv = h2560_poll_u4(h2560_ptr4(a.hb, rk) + hb_poff +
                                   (src_rk * kH2560NcInt + i) * 8 + lane);
    *reinterpret_cast<uint4*>(a.blk_out + lane * kH2560Hd + 32 * i +
                              8 * src_rk) = pv;
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + kH2560NcInt;
    a.seq[0] = tag;
  }
}

// ============================================================================
// 2. 8-Warp/CTA (<<<80, 256>>>) Bulk 1-Hop FP16 HCX Kernel for H=2560,
//    LORA=320, HC=4, 9 <= M <= 64 (M_TILE in {16, 32, 64}).
//    Static SMEM: M16=18.5 KiB, M32=23.0/22.75 KiB, M64=35.5/33.0 KiB <= 48 KiB.
// ============================================================================
template <int M_TILE, int QPN8_MODE = 0>
__global__ __launch_bounds__(256, 2) void hcx_h2560_m_batch_1hop_w8_kernel(
    Hcx1HopArgs a) {
  constexpr int RED_LD_S2 = 36;
  constexpr int kOsumM = (QPN8_MODE == 1) ? M_TILE : 1;
  constexpr int kOpartW = (QPN8_MODE == 1) ? 8 : 1;
  constexpr int kOscaleK = (QPN8_MODE == 1) ? 12 : 1;

  const int i = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5, lane = t & 31;
  const int M = a.M, rk = a.rank;
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = 32 * i + lane;
  const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int rw_od = rw_ev | 2;
  const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;

  __shared__ __align__(16) half s_xn[M_TILE][128 + 8];
  __shared__ union {
    struct {
      __align__(16) float o_sum[kOsumM][32];
      __align__(16) float o_part[kOpartW][8][kH2560RedLd];
      __align__(16) float oscale_f[kOscaleK][32];
      __align__(16) uint16_t s_ar_rg[8][32];
    } s0;
    struct {
      __align__(16) uint16_t s_ar[M_TILE][32];
      __align__(16) uint16_t s_peer[3][M_TILE][32];
    } s1;
    struct {
      union {
        __align__(16) float a[2][4][8][RED_LD_S2];
        __align__(16) float b[4][4][8][20];
      } red;
      __align__(16) uint16_t s_lora_row[80];
      __align__(16) uint16_t s_inj_vec[64];
    } s2;
    struct {
      __align__(16) half ls[8][kH2560Lora + 8];
      __align__(16) float red[8][8][kH2560RedLd];
      __align__(16) uint16_t s_hb[8][8];
      __align__(16) uint16_t s_inj_all[4][64];
    } s3;
  } sh;

  const uint32_t ep = hcx_ld_local_u32(a.seq + 1), tag = ep + 1u;
  const uint32_t base = hcx_ld_local_u32(a.bar + 3);
  const uint32_t page4 = tag & 3u, clr_page4 = (tag + 2u) & 3u;
  const size_t ar_poff =
      kH2560ArM8TotalU4 + static_cast<size_t>(page4) * kH2560ArM64PageU4;
  const int n_ar4 = M * 4, num_rg = (M + 7) >> 3;

  // ---- Stage 0 & 1a: Optional K=1536 QPN8 out_proj + bulk AR push ----
  if constexpr (QPN8_MODE == 1) {
    sh.s0.oscale_f[warp][lane] = __half2float(
        __ldg(a.oproj_scales + static_cast<size_t>(warp) * kH2560Hd + col));
    if (warp < 4) {
      sh.s0.oscale_f[8 + warp][lane] = __half2float(__ldg(
          a.oproj_scales + static_cast<size_t>(8 + warp) * kH2560Hd + col));
    }
    const uint4* const code_ptr =
        a.oproj_codes + static_cast<size_t>(i) * 96 * 32 + lane;
    {
      uint4 o_code[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        o_code[s] = __ldcs(code_ptr + static_cast<size_t>(warp * 8 + s) * 32);
      }
      auto flush_w1 = [&](const float (&acc)[8], int rg_cur) {
        h2560_store_mma_f2(&sh.s0.o_part[warp][0][0], kH2560RedLd, rw_ev, rw_od,
                           c_lo, acc);
        __syncthreads();
        const int m_row = rg_cur * 8 + warp;
        if (m_row < M) {
          float sum = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            sum = fmaf(sh.s0.o_part[k][warp][lane], sh.s0.oscale_f[k][lane], sum);
          }
          sh.s0.o_sum[m_row][lane] = sum;
        }
        __syncthreads();
      };
#pragma unroll 1
      for (int rg = 0; rg < num_rg; ++rg) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        h2560_oproj_batch_rg<8>(o_code, a.p0, warp * 8, rg, M, r8, acc);
        flush_w1(acc, rg);
      }
    }
    {
      uint4 o_code[4];
      const int g_base = 64 + warp * 4;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        o_code[s] = __ldcs(code_ptr + static_cast<size_t>(g_base + s) * 32);
      }
      auto flush_w2 = [&](const float (&acc)[8], int rg_cur) {
        h2560_store_mma_f2(&sh.s0.o_part[warp][0][0], kH2560RedLd, rw_ev, rw_od,
                           c_lo, acc);
        __syncthreads();
        const int m_row = rg_cur * 8 + warp;
        uint16_t loc_bits = 0u;
        if (m_row < M) {
          float sum = sh.s0.o_sum[m_row][lane];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float pk = sh.s0.o_part[k * 2][warp][lane] +
                             sh.s0.o_part[k * 2 + 1][warp][lane];
            sum = fmaf(pk, sh.s0.oscale_f[8 + k][lane], sum);
          }
          const half loc_h =
              __float2half_rn(fminf(fmaxf(sum, -65504.0f), 65504.0f));
          s_xn[m_row][lane] = loc_h;
          loc_bits = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
        }
        sh.s0.s_ar_rg[warp][lane] = loc_bits;
        __syncwarp();
        if (m_row < M && lane < 4) {
          const uint4 av =
              reinterpret_cast<const uint4*>(&sh.s0.s_ar_rg[warp][0])[lane];
          const size_t off =
              ar_poff + (static_cast<size_t>(rk) * kH2560NcInt + i) * 256u +
              static_cast<size_t>(m_row) * 4u + lane;
          hcx_st_vol4(h2560_ptr4(a.ar, p1) + off, av);
          hcx_st_vol4(h2560_ptr4(a.ar, p2) + off, av);
          hcx_st_vol4(h2560_ptr4(a.ar, p3) + off, av);
        }
        __syncthreads();
      };
#pragma unroll 1
      for (int rg = 0; rg < num_rg; ++rg) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        h2560_oproj_batch_rg<4>(o_code, a.p0, g_base, rg, M, r8, acc);
        flush_w2(acc, rg);
      }
    }
  } else if constexpr (QPN8_MODE == 0) {
    for (int m_row = warp; m_row < M; m_row += 8) {
      const half loc_h = __ldg(a.p0 + static_cast<size_t>(m_row) * kH2560Hd + col);
      s_xn[m_row][lane] = loc_h;
      sh.s1.s_ar[m_row][lane] = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
    }
    __syncthreads();
    if (warp < 6) {
      const int p_idx = warp >> 1, sub_t = (warp & 1) * 32 + lane;
      const int dst_p = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4* const dst = h2560_ptr4(a.ar, dst_p) + ar_poff +
                         (static_cast<size_t>(rk) * kH2560NcInt + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 64) {
        hcx_st_vol4(dst + u, reinterpret_cast<const uint4*>(&sh.s1.s_ar[0][0])[u]);
      }
    }
  } else if constexpr (QPN8_MODE == 3) {
    for (int m_row = warp; m_row < M; m_row += 8) {
      s_xn[m_row][lane] = __ldg(a.p0 + static_cast<size_t>(m_row) * kH2560Hd + col);
    }
  }

  // ---- Stage 1b: Bulk AR poll + Combine + res_out + GemmaRMSNorm -> s_xn ----
  half nwv[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    nwv[b] = __ldg(a.nw + (a.nw_full ? b * kH2560Hd + col : col));
  }
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  if constexpr (QPN8_MODE == 4) {
    for (int m_row = warp; m_row < M; m_row += 8) {
      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const half oh = hcx_ld_res_half(
            a.res + static_cast<size_t>(m_row) * kH2560Kd + b * kH2560Hd + col);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
      if (lane == 0) {
        h2560_st_cg_f4(sq4 + m_row * kH2560NcInt + i,
                       make_float4(sums[0], sums[1], sums[2], sums[3]));
      }
    }
  } else {
    uint4* const ar_rk_base = h2560_ptr4(a.ar, rk) + ar_poff;
    if (warp < 6) {
      const int p_idx = warp >> 1, sub_t = (warp & 1) * 32 + lane;
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4* const src =
          ar_rk_base + (static_cast<size_t>(src_rk) * kH2560NcInt + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 64) {
        reinterpret_cast<uint4*>(&sh.s1.s_peer[p_idx][0][0])[u] =
            h2560_poll_u4(src + u);
      }
    }
    __syncthreads();

    for (int m_row = warp; m_row < M; m_row += 8) {
      float g[4];
      h2560_decode_inj_g(__ldg(reinterpret_cast<const uint2*>(a.inj + m_row * 4)),
                         lane, g);
      const float B = h2560_rank4_sum(rk, __half2float(s_xn[m_row][lane]),
                                      sh.s1.s_peer[0][m_row][lane],
                                      sh.s1.s_peer[1][m_row][lane],
                                      sh.s1.s_peer[2][m_row][lane]);
      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const half rv = hcx_ld_res_half(
            a.res + static_cast<size_t>(m_row) * kH2560Kd + b * kH2560Hd + col);
        const half oh = __float2half_rn(
            fminf(fmaxf(__half2float(rv) + B * g[b], -65504.0f), 65504.0f));
        hcx_st_res_half(
            a.res_out + static_cast<size_t>(m_row) * kH2560Kd + b * kH2560Hd + col,
            oh);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
      if (lane == 0) {
        h2560_st_cg_f4(sq4 + m_row * kH2560NcInt + i,
                       make_float4(sums[0], sums[1], sums[2], sums[3]));
      }
    }
  }

  {
    const char* const wd_pf = reinterpret_cast<const char*>(
        a.wd_fp16 + static_cast<size_t>(i * 10 + warp) * 128);
    hcx_pf_l2(wd_pf + lane * 32);
    hcx_pf_l2(wd_pf + (32 + lane) * 32);
  }
  hcx_grid_bar_epoch(a.bar + 2, base + kH2560NcInt);

  for (int m_row = warp; m_row < M_TILE; m_row += 8) {
    if (m_row < M) {
      float s0, s1, s2, s3;
      h2560_reduce_sq4_80(sq4 + m_row * kH2560NcInt, lane, s0, s1, s2, s3);
      const float my_sum =
          (lane == 0) ? s0 : ((lane == 1) ? s1 : ((lane == 2) ? s2 : s3));
      float rl = 0.0f;
      if (lane < 4) rl = rsqrtf(my_sum * (1.0f / 2560.0f) + a.eps);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = __half2float(s_xn[m_row][b * 32 + lane]) *
                  __shfl_sync(0xffffffffu, rl, b);
        y = fminf(fmaxf(y + y * __half2float(nwv[b]), -65504.0f), 65504.0f);
        s_xn[m_row][b * 32 + lane] = __float2half_rn(y);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) s_xn[m_row][b * 32 + lane] = __float2half_rn(0.0f);
    }
  }
  __syncthreads();

  // ---- Stage 2: Sharded FP16 HC down (Pass A: dw=0..7, Pass B: dw=8..9) + inj ----
  float4* const dpart_f4 = reinterpret_cast<float4*>(a.dpart);
  float* const dpart_inj = a.dpart + 64 * 20 * 80 * 4;
  {
    uint4 wreg[4];
    h2560_load_w4(wreg, a.wd_fp16 + static_cast<size_t>(i * 10 + warp) * 128 + lane);
    const int tile_d = warp >> 2, b_stream = warp & 3;
#pragma unroll 1
    for (int rg = 0; rg < num_rg; ++rg) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      h2560_wd_mma_2step(acc, &s_xn[rg * 8 + r8][0], b_stream, wreg);
      h2560_store_mma_f2(&sh.s2.red.a[tile_d][b_stream][0][0], RED_LD_S2, rw_ev,
                         rw_od, c_lo, acc);
      __syncthreads();
      const int m_out = rg * 8 + warp;
      if (m_out < M && lane < 16) {
        const int td = lane >> 3, c_base = (lane & 7) * 4;
        h2560_st_cg_f4(
            dpart_f4 + (m_out * 20 + lane) * kH2560NcInt + i,
            h2560_sum4_f4(
                *reinterpret_cast<const float4*>(&sh.s2.red.a[td][0][warp][c_base]),
                *reinterpret_cast<const float4*>(&sh.s2.red.a[td][1][warp][c_base]),
                *reinterpret_cast<const float4*>(&sh.s2.red.a[td][2][warp][c_base]),
                *reinterpret_cast<const float4*>(&sh.s2.red.a[td][3][warp][c_base])));
      }
      __syncthreads();
    }
  }
  {
    const int dw_sub = warp & 1, rg_slot = warp >> 1;
    const int b_out = dw_sub * 2 + (quad >> 1);
    const int c_lo_b = (quad & 1) * 8 + ((lane >> 1) & 1) * 2;
    uint4 wreg[4];
    h2560_load_w4(wreg, a.wd_fp16 + static_cast<size_t>(i * 10 + 8 + dw_sub) * 128 + lane);
    const int num_quads_rg = (num_rg + 3) >> 2;
#pragma unroll 1
    for (int rqb = 0; rqb < num_quads_rg; ++rqb) {
      const int rg = rqb * 4 + rg_slot;
      if (rg < num_rg) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        h2560_wd_mma_2step(acc, &s_xn[rg * 8 + r8][0], b_out, wreg);
        h2560_store_mma_f2(&sh.s2.red.b[rg_slot][b_out][0][0], 20, rw_ev, rw_od,
                           c_lo_b, acc);
      }
      __syncthreads();
      if (t < 128) {
        const int r_in_b = t >> 2, rg_s = r_in_b >> 3, r_in_rg = r_in_b & 7;
        const int c4 = t & 3, m_out = (rqb * 4 + rg_s) * 8 + r_in_rg;
        if (m_out < M) {
          const int c_base = c4 * 4;
          h2560_st_cg_f4(
              dpart_f4 + (m_out * 20 + 16 + c4) * kH2560NcInt + i,
              h2560_sum4_f4(
                  *reinterpret_cast<const float4*>(&sh.s2.red.b[rg_s][0][r_in_rg][c_base]),
                  *reinterpret_cast<const float4*>(&sh.s2.red.b[rg_s][1][r_in_rg][c_base]),
                  *reinterpret_cast<const float4*>(&sh.s2.red.b[rg_s][2][r_in_rg][c_base]),
                  *reinterpret_cast<const float4*>(&sh.s2.red.b[rg_s][3][r_in_rg][c_base])));
        }
      }
      if (rqb + 1 < num_quads_rg) __syncthreads();
    }
  }

  float iw_f[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    iw_f[b] = __half2float(__ldg(a.inj_w + static_cast<size_t>(i * 4 + b) * 32 + lane));
  }
  for (int m_row = warp; m_row < M; m_row += 8) {
    float acc_i = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      acc_i = fmaf(__half2float(s_xn[m_row][b * 32 + lane]), iw_f[b], acc_i);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
    if (lane == 0) h2560_st_cg_f32(dpart_inj + m_row * kH2560NcInt + i, acc_i);
  }

  {
    const char* const wu_pf = reinterpret_cast<const char*>(
        a.wu_fp16 + static_cast<size_t>(i * 8 + warp) * 160);
    hcx_pf_l2(wu_pf + lane * 32);
    hcx_pf_l2(wu_pf + (32 + lane) * 32);
  }
  hcx_grid_bar_epoch(a.bar + 2, base + 2u * kH2560NcInt);

  const size_t lora_poff =
      kH2560LoraM8TotalU4 + static_cast<size_t>(page4) * kH2560LoraM64PageU4;
  uint4* const lora_rk = h2560_ptr4(a.lora, rk) + lora_poff;
  uint4* const lora_p1 = h2560_ptr4(a.lora, p1) + lora_poff;
  uint4* const lora_p2 = h2560_ptr4(a.lora, p2) + lora_poff;
  uint4* const lora_p3 = h2560_ptr4(a.lora, p3) + lora_poff;

  if (i < M) {
    for (int grp = warp; grp < 20; grp += 8) {
      float s0, s1, s2_v, s3;
      h2560_reduce_sq4_80(dpart_f4 + (i * 20 + grp) * kH2560NcInt, lane, s0, s1,
                          s2_v, s3);
      if (lane == 0) {
        auto act_lora = [](float q) -> uint16_t {
          const float xx = q * 0.25f;
          return hcx_escape_sentinel_u16(
              __half_as_ushort(__float2half_rn(xx * hcx_sigm(xx))));
        };
        reinterpret_cast<uint2*>(&sh.s2.s_lora_row[0])[grp] = make_uint2(
            static_cast<uint32_t>(act_lora(s0)) |
                (static_cast<uint32_t>(act_lora(s1)) << 16),
            static_cast<uint32_t>(act_lora(s2_v)) |
                (static_cast<uint32_t>(act_lora(s3)) << 16));
      }
    }
  } else if (i == kH2560InjCta) {
    for (int m_row = warp; m_row < M_TILE; m_row += 8) {
      uint16_t bits = 0u;
      if (m_row < M) {
        float ip = (__ldcg(dpart_inj + m_row * kH2560NcInt + lane) +
                    __ldcg(dpart_inj + m_row * kH2560NcInt + 32 + lane)) +
                   ((lane < 16) ? __ldcg(dpart_inj + m_row * kH2560NcInt + 64 + lane)
                                : 0.0f);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) ip += __shfl_xor_sync(0xffffffffu, ip, s);
        bits = hcx_escape_sentinel_u16(__half_as_ushort(__float2half_rn(ip)));
      }
      if (lane == 0) sh.s2.s_inj_vec[m_row] = bits;
    }
  }
  __syncthreads();

  if (i < M && warp == 0 && lane < 10) {
    const uint4 pv = reinterpret_cast<const uint4*>(&sh.s2.s_lora_row[0])[lane];
    const int l_off = hcx_h2560_lora_off_u4(i, rk, lane);
    hcx_st_vol4(lora_p1 + l_off, pv);
    hcx_st_vol4(lora_p2 + l_off, pv);
    hcx_st_vol4(lora_p3 + l_off, pv);
    hcx_st_vol4(lora_rk + l_off, pv);
  }
  if (i == kH2560InjCta) {
    if (warp == 0 && lane < num_rg) {
      const uint4 iv = reinterpret_cast<const uint4*>(&sh.s2.s_inj_vec[0])[lane];
      const int ioff = hcx_h2560_m64_inj_off_u4(rk, lane);
      hcx_st_vol4(lora_p1 + ioff, iv);
      hcx_st_vol4(lora_p2 + ioff, iv);
      hcx_st_vol4(lora_p3 + ioff, iv);
      hcx_st_vol4(lora_rk + ioff, iv);
    }
    __syncthreads();
  }

  // ---- Stage 3a: Preload FP16 wu ONCE overlapped with distributed LoRA poll ----
  uint4 wreg_u[5];
  h2560_load_w5(wreg_u, a.wu_fp16 + static_cast<size_t>(i * 8 + warp) * 160 + lane);

  if (i < M && warp < 2) {
    const int idx40 = warp * 32 + lane;
    if (idx40 < 40) {
      const int sr = idx40 / 10;
      (void)h2560_poll_u4(lora_rk + hcx_h2560_lora_off_u4(i, sr, idx40 - sr * 10));
    }
  } else if (i == kH2560InjCta && warp < 4 && lane < num_rg) {
    reinterpret_cast<uint4*>(&sh.s3.s_inj_all[warp][0])[lane] =
        h2560_poll_u4(lora_rk + hcx_h2560_m64_inj_off_u4(warp, lane));
  }

  hcx_grid_bar_epoch(a.bar + 2, base + 3u * kH2560NcInt);

  if (i == kH2560InjCta && t < M) {
    *reinterpret_cast<uint2*>(a.inj_out + t * 4) = make_uint2(
        static_cast<uint32_t>(sh.s3.s_inj_all[0][t]) |
            (static_cast<uint32_t>(sh.s3.s_inj_all[1][t]) << 16),
        static_cast<uint32_t>(sh.s3.s_inj_all[2][t]) |
            (static_cast<uint32_t>(sh.s3.s_inj_all[3][t]) << 16));
  }

  // ---- Stage 3b & 3c: Sharded HC up + gate-mix + bulk hb 1-hop exchange ----
  const size_t hb_poff =
      kH2560HbM8TotalU4 + static_cast<size_t>(page4) * kH2560HbM64PageU4;
  uint4* const hb_rk_base = h2560_ptr4(a.hb, rk) + hb_poff;
  uint4* const hb_p1 = h2560_ptr4(a.hb, p1) + hb_poff +
                       (static_cast<size_t>(rk) * kH2560NcInt + i) * 64u;
  uint4* const hb_p2 = h2560_ptr4(a.hb, p2) + hb_poff +
                       (static_cast<size_t>(rk) * kH2560NcInt + i) * 64u;
  uint4* const hb_p3 = h2560_ptr4(a.hb, p3) + hb_poff +
                       (static_cast<size_t>(rk) * kH2560NcInt + i) * 64u;
  uint4* const hb_rk_p1 = hb_rk_base + (static_cast<size_t>(p1) * kH2560NcInt + i) * 64u;
  uint4* const hb_rk_p2 = hb_rk_base + (static_cast<size_t>(p2) * kH2560NcInt + i) * 64u;
  uint4* const hb_rk_p3 = hb_rk_base + (static_cast<size_t>(p3) * kH2560NcInt + i) * 64u;

  const int sr_rot = i & 3;
#pragma unroll 1
  for (int r_base = 0; r_base < M; r_base += 8) {
    const int chunk_rows = (M - r_base < 8) ? (M - r_base) : 8;
    const int r_ld = r_base + warp;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx40 = pass * 32 + lane;
      if (idx40 < 40) {
        const int sr_raw = idx40 / 10, k10 = idx40 - sr_raw * 10;
        const int sr = (sr_raw + sr_rot) & 3;
        const uint4 lv = (r_ld < M)
                             ? __ldcg(lora_rk + hcx_h2560_lora_off_u4(r_ld, sr, k10))
                             : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh.s3.ls[warp][(sr * 10 + k10) * 8]) = lv;
      }
    }
    __syncthreads();

    {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      h2560_wu_mma_5step(acc, &sh.s3.ls[r8][0], warp * 40, wreg_u);
      h2560_store_mma_f2(&sh.s3.red[warp][0][0], kH2560RedLd, rw_ev, rw_od,
                         c_lo, acc);
    }
    __syncthreads();

    if (warp < chunk_rows) {
      const int m_out = r_base + warp;
      const float u_lane =
          ((sh.s3.red[0][warp][lane] + sh.s3.red[1][warp][lane]) +
           (sh.s3.red[2][warp][lane] + sh.s3.red[3][warp][lane])) +
          ((sh.s3.red[4][warp][lane] + sh.s3.red[5][warp][lane]) +
           (sh.s3.red[6][warp][lane] + sh.s3.red[7][warp][lane]));
      const float sg_lane = hcx_sigm(__half2float(__float2half_rn(u_lane)));
      const int h8 = lane & 7;
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
        if ((lane >> 3) == rk) {
          mixed = fmaf(sg, __half2float(s_xn[m_out][b * 32 + lane]), mixed);
        }
      }
      if ((lane >> 3) == rk) {
        const half out_h = __float2half_rn(mixed * 0.25f);
        a.blk_out[static_cast<size_t>(m_out) * kH2560Hd + col] = out_h;
        sh.s3.s_hb[warp][h8] = hcx_escape_sentinel_u16(__half_as_ushort(out_h));
      }
    }
    __syncthreads();
    if (warp < 3 && lane < chunk_rows) {
      uint4* const dst = (warp == 0) ? hb_p1 : ((warp == 1) ? hb_p2 : hb_p3);
      hcx_st_vol4(dst + r_base + lane,
                  *reinterpret_cast<const uint4*>(&sh.s3.s_hb[lane][0]));
    }
    if (r_base + 8 < M) __syncthreads();
  }

  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if (warp < 6) {
    const int p_idx = warp >> 1, m_poll = (warp & 1) * 32 + lane;
    if (m_poll < M) {
      uint4* const src = (p_idx == 0) ? hb_rk_p1 : ((p_idx == 1) ? hb_rk_p2 : hb_rk_p3);
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      *reinterpret_cast<uint4*>(a.blk_out + static_cast<size_t>(m_poll) * kH2560Hd +
                                32 * i + 8 * src_rk) = h2560_poll_u4(src + m_poll);
    }
  } else if (warp == 6) {
    if constexpr (QPN8_MODE != 4) {
      uint4* const ar_b = h2560_ptr4(a.ar, rk) + ar_poff;
      uint4* const s1 = ar_b + (static_cast<size_t>(p1) * kH2560NcInt + i) * 256u;
      uint4* const s2 = ar_b + (static_cast<size_t>(p2) * kH2560NcInt + i) * 256u;
      uint4* const s3 = ar_b + (static_cast<size_t>(p3) * kH2560NcInt + i) * 256u;
      for (int u = lane; u < n_ar4; u += 32) {
        hcx_st_vol4(s1 + u, sent);
        hcx_st_vol4(s2 + u, sent);
        hcx_st_vol4(s3 + u, sent);
      }
    }
    uint4* const hb_b = h2560_ptr4(a.hb, rk) + kH2560HbM8TotalU4 +
                        static_cast<size_t>(clr_page4) * kH2560HbM64PageU4;
    uint4* const h1 = hb_b + (static_cast<size_t>(p1) * kH2560NcInt + i) * 64u;
    uint4* const h2 = hb_b + (static_cast<size_t>(p2) * kH2560NcInt + i) * 64u;
    uint4* const h3 = hb_b + (static_cast<size_t>(p3) * kH2560NcInt + i) * 64u;
    hcx_st_vol4(h1 + lane, sent);
    hcx_st_vol4(h1 + 32 + lane, sent);
    hcx_st_vol4(h2 + lane, sent);
    hcx_st_vol4(h2 + 32 + lane, sent);
    hcx_st_vol4(h3 + lane, sent);
    hcx_st_vol4(h3 + 32 + lane, sent);
  } else if (warp == 7) {
    h2560_clear_lora_m64(h2560_ptr4(a.lora, rk), clr_page4, i, lane, sent);
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + 3u * kH2560NcInt;
    a.seq[1] = tag;
  }
}

// ============================================================================
// 3. 1-Hop NVLink LL AR + hc_combine ONLY for H=2560, HC=4 (M<=8 & 9<=M<=64).
//    Both use <<<80, 256>>>, __launch_bounds__(256, 2), SMEM <= 16 KiB.
// ============================================================================
template <bool Prepushed>
__global__ __launch_bounds__(256, 2) void hc_1hop_ar_combine_only_h2560_m8_kernel(
    Hcx1HopArgs a) {
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];

  const int i = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5, lane = t & 31, M = a.M, rk = a.rank;
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int row = warp, col = 32 * i + lane, n_ar4 = M * 4;
  const bool act = (warp < M);

  const uint32_t tag = hcx_ld_local_u32(a.seq) + 1u;
  const uint32_t page4 = tag & 3u, clr_page4 = (tag + 2u) & 3u;
  const size_t ar_poff = static_cast<size_t>(page4) * kH2560ArM8PageU4;
  uint4* const ar_rk = h2560_ptr4(a.ar, rk) + ar_poff;

  float v = 0.0f;
  if constexpr (!Prepushed) {
    uint16_t loc_bits = 0u;
    if (act) {
      const half loc_h = __ldg(a.p0 + row * kH2560Hd + col);
      v = __half2float(loc_h);
      loc_bits = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    h2560_ar_m8_push(a.ar, s_ar, page4, rk, p1, p2, p3, i, warp, lane, n_ar4);
  }

  half resv[4];
  half p0_h = __float2half_rn(0.0f);
  uint2 inj_raw = make_uint2(0u, 0u);
  if (act) {
    if constexpr (Prepushed) p0_h = __ldg(a.p0 + row * kH2560Hd + col);
    inj_raw = __ldg(reinterpret_cast<const uint2*>(a.inj + row * 4));
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      resv[b] = hcx_ld_res_half(a.res + row * kH2560Kd + b * kH2560Hd + col);
    }
  }
  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if (warp >= 3 && warp < 6 && lane < 8) {
    const int clr_p = (warp == 3) ? p1 : ((warp == 4) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(a.hb, rk) +
                    static_cast<size_t>(clr_page4) * kH2560HbM8PageU4 +
                    (clr_p * kH2560NcInt + i) * 8 + lane,
                sent);
  } else if (warp == 6) {
    h2560_clear_lora_m8(h2560_ptr4(a.lora, rk), clr_page4, i, lane, sent);
  }

  if (warp < 3 && lane < n_ar4) {
    const int src_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    uint4* const src = ar_rk + (src_p * kH2560NcInt + i) * 32;
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] =
        h2560_poll_u4(src + lane);
    hcx_st_vol4(src + lane, sent);
  }
  __syncthreads();

  if (act) {
    float gs[4];
    h2560_decode_inj_g(inj_raw, lane, gs);
    if constexpr (Prepushed) v = __half2float(p0_h);
    const float B = h2560_rank4_sum(rk, v, s_peer[0][row][lane],
                                    s_peer[1][row][lane], s_peer[2][row][lane]);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      hcx_st_res_half(a.res_out + row * kH2560Kd + b * kH2560Hd + col,
                      __float2half_rn(fminf(
                          fmaxf(__half2float(resv[b]) + B * gs[b], -65504.0f),
                          65504.0f)));
    }
  }
  h2560_last_cta_commit_seq(a.bar + 5, a.seq, tag, t);
}

template <bool Prepushed>
__global__ __launch_bounds__(256, 2) void hc_1hop_ar_combine_only_h2560_m64_kernel(
    Hcx1HopArgs a) {
  __shared__ __align__(16) uint16_t s_ar[64][32];
  __shared__ __align__(16) uint16_t s_peer[3][64][32];

  const int i = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5, lane = t & 31, M = a.M, rk = a.rank;
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int col = 32 * i + lane, n_ar4 = M * 4;

  const uint32_t tag = hcx_ld_local_u32(a.seq + 1) + 1u;
  const uint32_t page4 = tag & 3u, clr_page4 = (tag + 2u) & 3u;
  const size_t ar_poff =
      kH2560ArM8TotalU4 + static_cast<size_t>(page4) * kH2560ArM64PageU4;

  if constexpr (!Prepushed) {
    for (int m_row = warp; m_row < M; m_row += 8) {
      s_ar[m_row][lane] = hcx_escape_sentinel_u16(__half_as_ushort(
          __ldg(a.p0 + static_cast<size_t>(m_row) * kH2560Hd + col)));
    }
    __syncthreads();
    if (warp < 6) {
      const int p_idx = warp >> 1, sub_t = (warp & 1) * 32 + lane;
      const int dst_p = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4* const dst = h2560_ptr4(a.ar, dst_p) + ar_poff +
                         (static_cast<size_t>(rk) * kH2560NcInt + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 64) {
        hcx_st_vol4(dst + u, reinterpret_cast<const uint4*>(&s_ar[0][0])[u]);
      }
    }
  }

  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  uint4* const ar_rk_base = h2560_ptr4(a.ar, rk) + ar_poff;
  if (warp < 6) {
    const int p_idx = warp >> 1, sub_t = (warp & 1) * 32 + lane;
    const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
    uint4* const src =
        ar_rk_base + (static_cast<size_t>(src_rk) * kH2560NcInt + i) * 256u;
    for (int u = sub_t; u < n_ar4; u += 64) {
      reinterpret_cast<uint4*>(&s_peer[p_idx][0][0])[u] =
          h2560_poll_u4(src + u);
      hcx_st_vol4(src + u, sent);
    }
  }
  __syncthreads();

  for (int m_row = warp; m_row < M; m_row += 8) {
    float gs[4];
    h2560_decode_inj_g(__ldg(reinterpret_cast<const uint2*>(a.inj + m_row * 4)),
                       lane, gs);
    const float v_own =
        __half2float(__ldg(a.p0 + static_cast<size_t>(m_row) * kH2560Hd + col));
    const float B = h2560_rank4_sum(rk, v_own, s_peer[0][m_row][lane],
                                    s_peer[1][m_row][lane],
                                    s_peer[2][m_row][lane]);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const half rv = hcx_ld_res_half(
          a.res + static_cast<size_t>(m_row) * kH2560Kd + b * kH2560Hd + col);
      hcx_st_res_half(
          a.res_out + static_cast<size_t>(m_row) * kH2560Kd + b * kH2560Hd + col,
          __float2half_rn(
              fminf(fmaxf(__half2float(rv) + B * gs[b], -65504.0f), 65504.0f)));
    }
  }

  if (warp < 6) {
    const int clr_p_idx = warp >> 1, m_clr = (warp & 1) * 32 + lane;
    const int clr_rk = (clr_p_idx == 0) ? p1 : ((clr_p_idx == 1) ? p2 : p3);
    hcx_st_vol4(h2560_ptr4(a.hb, rk) + kH2560HbM8TotalU4 +
                    static_cast<size_t>(clr_page4) * kH2560HbM64PageU4 +
                    (static_cast<size_t>(clr_rk) * kH2560NcInt + i) * 64u +
                    m_clr,
                sent);
  } else if (warp == 7) {
    h2560_clear_lora_m64(h2560_ptr4(a.lora, rk), clr_page4, i, lane, sent);
  }
  h2560_last_cta_commit_seq(a.bar + 6, a.seq + 1, tag, t);
}

Hcx1HopArgs make_h2560_args(const OnecatHc1HopDesc* desc,
                            const HcxTp4LlBufs& bufs, int32_t off,
                            int32_t chunk, int32_t p0_stride) {
  Hcx1HopArgs a{};
  a.p0 = desc->partial ? (static_cast<const half*>(desc->partial) + static_cast<size_t>(off) * p0_stride) : nullptr;
  a.res = static_cast<const half*>(desc->res_in) + static_cast<size_t>(off) * kH2560Kd;
  a.inj = desc->inj_in ? (static_cast<const half*>(desc->inj_in) + static_cast<size_t>(off) * 4) : nullptr;
  a.nw = static_cast<const half*>(desc->norm_w);
  a.nw_full = desc->per_branch_norm ? 1 : 0;
  a.eps = desc->eps;
  a.wd_fp16 = static_cast<const uint4*>(desc->wd_fp16);
  a.inj_w = static_cast<const half*>(desc->inj_w);
  a.wu_fp16 = static_cast<const uint4*>(desc->wu_fp16);
  a.res_out = desc->res_out ? (static_cast<half*>(desc->res_out) + static_cast<size_t>(off) * kH2560Kd) : nullptr;
  a.blk_out = desc->blk_out ? (static_cast<half*>(desc->blk_out) + static_cast<size_t>(off) * kH2560Hd) : nullptr;
  a.inj_out = desc->inj_out ? (static_cast<half*>(desc->inj_out) + static_cast<size_t>(off) * 4) : nullptr;
  a.sq = bufs.sq;
  a.dpart = bufs.dpart;
  a.bar = bufs.bar;
  a.seq = bufs.seq;
  for (int r = 0; r < 4; ++r) { a.ar[r] = bufs.ar[r]; a.lora[r] = bufs.lora[r]; a.hb[r] = bufs.hb[r]; }
  a.rank = bufs.rank;
  a.M = chunk;
  a.oproj_codes = static_cast<const uint4*>(desc->oproj_codes);
  a.oproj_scales = static_cast<const half*>(desc->oproj_scales);
  return a;
}

// Guarantee 96 KiB SMEM carveout on Volta SM70 so 2 CTAs/SM (<= 71 KiB) fit on >= 40-SM Green Contexts.
void ensure_h2560_smem_carveout() {
  static std::atomic<bool> done{false};
  if (done.load(std::memory_order_acquire)) return;
  auto set100 = [](const void* fn) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  };
#define SET_H2560_CARVEOUT(MODE)                                                     \
  set100(reinterpret_cast<const void*>(hcx_h2560_m8_1hop_w8_kernel<MODE>));          \
  set100(reinterpret_cast<const void*>(hcx_h2560_m_batch_1hop_w8_kernel<16, MODE>)); \
  set100(reinterpret_cast<const void*>(hcx_h2560_m_batch_1hop_w8_kernel<32, MODE>)); \
  set100(reinterpret_cast<const void*>(hcx_h2560_m_batch_1hop_w8_kernel<64, MODE>))
  SET_H2560_CARVEOUT(0);
  SET_H2560_CARVEOUT(1);
  SET_H2560_CARVEOUT(3);
  SET_H2560_CARVEOUT(4);
#undef SET_H2560_CARVEOUT
  done.store(true, std::memory_order_release);
}

}  // namespace

namespace onecat::sm70::hc_detail {

OnecatStatus launch_hcx_1hop_h2560(const OnecatHc1HopDesc* desc,
                                   const HcxTp4LlBufs& bufs,
                                   cudaStream_t cu_stream) {
  ensure_h2560_smem_carveout();
  const int32_t num_tokens = desc->num_tokens, qpn8_mode = desc->qpn8_mode;
  if (qpn8_mode == 3 && num_tokens > 64) {
    onecat::detail::set_last_error(
        "onecat_hc_1hop_ex(H=2560): qpn8_mode==3 requires num_tokens <= 64");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t p0_stride = (qpn8_mode == 1) ? 1536 : kH2560Hd;
  for (int32_t off = 0; off < num_tokens; off += 64) {
    const int32_t chunk = (num_tokens - off > 64) ? 64 : (num_tokens - off);
    const Hcx1HopArgs args = make_h2560_args(desc, bufs, off, chunk, p0_stride);
#define LAUNCH_HCX_H2560(MODE)                                                     \
  do {                                                                             \
    if (chunk <= 8) hcx_h2560_m8_1hop_w8_kernel<MODE><<<80u, 256u, 0, cu_stream>>>(args); \
    else if (chunk <= 16) hcx_h2560_m_batch_1hop_w8_kernel<16, MODE><<<80u, 256u, 0, cu_stream>>>(args); \
    else if (chunk <= 32) hcx_h2560_m_batch_1hop_w8_kernel<32, MODE><<<80u, 256u, 0, cu_stream>>>(args); \
    else hcx_h2560_m_batch_1hop_w8_kernel<64, MODE><<<80u, 256u, 0, cu_stream>>>(args); \
  } while (0)
    if (qpn8_mode == 1) LAUNCH_HCX_H2560(1);
    else if (qpn8_mode == 3) LAUNCH_HCX_H2560(3);
    else if (qpn8_mode == 4) LAUNCH_HCX_H2560(4);
    else LAUNCH_HCX_H2560(0);
#undef LAUNCH_HCX_H2560
    OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(),
                                                 "onecat_hc_1hop_ex(H=2560)");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_hcx_1hop_ar_combine_h2560(const OnecatHc1HopDesc* desc,
                                              const HcxTp4LlBufs& bufs,
                                              cudaStream_t cu_stream) {
  const int32_t num_tokens = desc->num_tokens;
  if (desc->prepushed && num_tokens > 64) {
    onecat::detail::set_last_error(
        "onecat_hc_1hop_ar_combine(H=2560): prepushed requires num_tokens <= 64");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int32_t off = 0; off < num_tokens; off += 64) {
    const int32_t chunk = (num_tokens - off > 64) ? 64 : (num_tokens - off);
    const Hcx1HopArgs args = make_h2560_args(desc, bufs, off, chunk, kH2560Hd);
    if (chunk <= 8) {
      if (desc->prepushed) hc_1hop_ar_combine_only_h2560_m8_kernel<true><<<80u, 256u, 0, cu_stream>>>(args);
      else hc_1hop_ar_combine_only_h2560_m8_kernel<false><<<80u, 256u, 0, cu_stream>>>(args);
    } else if (desc->prepushed) {
      hc_1hop_ar_combine_only_h2560_m64_kernel<true><<<80u, 256u, 0, cu_stream>>>(args);
    } else {
      hc_1hop_ar_combine_only_h2560_m64_kernel<false><<<80u, 256u, 0, cu_stream>>>(args);
    }
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_1hop_ar_combine(H=2560)");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::hc_detail
