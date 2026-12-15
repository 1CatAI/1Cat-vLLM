// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 1-Hop TP4 Full-Mesh Fused HyperConnection Batch Kernel (M=9..64, SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

namespace {

using onecat::sm70::hc_detail::Hcx1HopArgs;
using onecat::sm70::hc_detail::hcx_dp_swz_np;
using onecat::sm70::hc_detail::hcx_escape_sentinel_u16;
using onecat::sm70::hc_detail::hcx_fast_rcpf;
using onecat::sm70::hc_detail::hcx_fast_rsqrtf;
using onecat::sm70::hc_detail::hcx_grid_bar_epoch;
using onecat::sm70::hc_detail::hcx_has_sentinel_u4;
using onecat::sm70::hc_detail::hcx_inj_off_u4;
using onecat::sm70::hc_detail::hcx_int8x8_to_half2x4;
using onecat::sm70::hc_detail::hcx_ld_local_u32;
using onecat::sm70::hc_detail::hcx_ld_res_half;
using onecat::sm70::hc_detail::hcx_ldcg2;
using onecat::sm70::hc_detail::hcx_ldcsv;
using onecat::sm70::hc_detail::hcx_load_w4;
using onecat::sm70::hc_detail::hcx_lora_off_u4;
using onecat::sm70::hc_detail::hcx_mma;
using onecat::sm70::hc_detail::hcx_pf_l2;
using onecat::sm70::hc_detail::hcx_sigm;
using onecat::sm70::hc_detail::hcx_st_cg_f32;
using onecat::sm70::hc_detail::hcx_st_cg_f4;
using onecat::sm70::hc_detail::hcx_st_res_half;
using onecat::sm70::hc_detail::hcx_st_vol4;

template <int M_TILE, int QPN8_MODE = 0>
__global__ __launch_bounds__(512, 1) void hcx_h2048_m_batch_1hop_w16_kernel(
    Hcx1HopArgs a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int inj_cta = NC_T - 1;
  constexpr int RED_LD = 34;
  constexpr int RED_LD_S2 = 36;
  constexpr size_t kArM8TotalU4 = 524288u / 16u;
  constexpr size_t kArM64PageU4 = 4u * NC_T * 256u;
  constexpr size_t kLoraM8TotalU4 = 32768u / 16u;
  constexpr size_t kLoraM64PageU4 = 4096u;
  constexpr size_t kHbM8TotalU4 = 131072u / 16u;
  constexpr size_t kHbM64PageU4 = 4u * NC_T * 64u;

  const int i = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5;
  const int lane = t & 31;
  const int M = a.M;
  const int rk = a.rank;
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = 32 * i + lane;
  const int half_id = warp >> 3;
  const int dw = warp & 7;

  __shared__ __align__(16) half s_xn[M_TILE][128 + 8];
  __shared__ union {
    struct {
      __align__(16) float o_part[16][8][RED_LD];
      __align__(16) float oscale_f[8][32];
      __align__(16) uint16_t s_ar_rg[8][32];
    } s0;
    struct {
      __align__(16) uint16_t s_ar[M_TILE][32];
      __align__(16) uint16_t s_peer[3][M_TILE][32];
    } s1;
    struct {
      __align__(16) float wd_red[2][2][4][8][RED_LD_S2];
      __align__(16) uint16_t s_lora_row[64];
      __align__(16) uint16_t s_inj_vec[64];
    } s2;
    struct {
      __align__(16) half ls[16][LORA_T + 8];
      __align__(16) float red[2][8][8][RED_LD];
      __align__(16) uint16_t s_hb[16][8];
      __align__(16) uint16_t s_inj_all[4][64];
    } s3;
  } sh;

  const uint32_t ep = hcx_ld_local_u32(a.seq + 1);
  const uint32_t tag = ep + 1u;
  const uint32_t base = hcx_ld_local_u32(a.bar + 3);
  const uint32_t page4 = tag & 3u;
  const uint32_t clr_page4 = (tag + 2u) & 3u;
  const size_t ar_poff =
      kArM8TotalU4 + static_cast<size_t>(page4) * kArM64PageU4;

  // ---- Stage 0 & 1a: Optional fused QPN8 out_proj + bulk NVLink AR push ----
  const int n_ar4 = M * 4;
  if constexpr (QPN8_MODE == 1) {
    const int kb = warp >> 1;
    const int kh_o = warp & 1;
    const int g_base = warp * 4;
    const uint4* const code_ptr =
        a.oproj_codes + static_cast<size_t>(i) * 64 * 32 + lane;
    uint4 o_code[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      o_code[s] = __ldcs(code_ptr + static_cast<size_t>(g_base + s) * 32);
    }
    if (kh_o == 0) {
      sh.s0.oscale_f[kb][lane] = __half2float(
          __ldg(a.oproj_scales + static_cast<size_t>(kb) * HD_T + col));
    }
    const int num_rg = (M + 7) >> 3;
    auto flush_o_rg = [&](const float acc[8], int rg_cur) {
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
      __syncthreads();

      if (warp < 8) {
        const int m_row = rg_cur * 8 + warp;
        uint16_t loc_bits = 0u;
        if (m_row < M) {
          float sum = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float sv = sh.s0.oscale_f[k][lane];
            const float pk = sh.s0.o_part[k * 2][warp][lane] +
                             sh.s0.o_part[k * 2 + 1][warp][lane];
            sum = fmaf(pk, sv, sum);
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
          const size_t off = ar_poff +
                             (static_cast<size_t>(rk) * NC_T + i) * 256u +
                             static_cast<size_t>(m_row) * 4u + lane;
          hcx_st_vol4(a.ar[p1] + off, av);
          hcx_st_vol4(a.ar[p2] + off, av);
          hcx_st_vol4(a.ar[p3] + off, av);
        }
      }
      __syncthreads();
    };

#pragma unroll 1
    for (int rg = 0; rg < num_rg; rg += 2) {
      const bool has_rg1 = (rg + 1 < num_rg);
      const int r_glob0 = rg * 8 + r8;
      const int r_glob1 = (rg + 1) * 8 + r8;
      const half* const ox_row0 =
          (r_glob0 < M) ? (a.p0 + static_cast<size_t>(r_glob0) * 1024)
                        : nullptr;
      const half* const ox_row1 =
          (has_rg1 && r_glob1 < M)
              ? (a.p0 + static_cast<size_t>(r_glob1) * 1024)
              : nullptr;
      float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        half2 bw[8];
        hcx_int8x8_to_half2x4(make_uint2(o_code[step].x, o_code[step].y),
                              bw + 0);
        hcx_int8x8_to_half2x4(make_uint2(o_code[step].z, o_code[step].w),
                              bw + 4);
        const uint32_t* const B = reinterpret_cast<const uint32_t*>(bw);
        uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 a23 = make_uint4(0u, 0u, 0u, 0u);
        if (ox_row0) {
          a01 = __ldg(
              reinterpret_cast<const uint4*>(ox_row0 + (g_base + step) * 16));
          a23 = __ldg(reinterpret_cast<const uint4*>(ox_row0 +
                                                     (g_base + step) * 16 + 8));
        }
        hcx_mma(acc0, a01.x, a01.y, B[0], B[1]);
        hcx_mma(acc0, a01.z, a01.w, B[2], B[3]);
        hcx_mma(acc0, a23.x, a23.y, B[4], B[5]);
        hcx_mma(acc0, a23.z, a23.w, B[6], B[7]);
        if (has_rg1) {
          uint4 b01 = make_uint4(0u, 0u, 0u, 0u);
          uint4 b23 = make_uint4(0u, 0u, 0u, 0u);
          if (ox_row1) {
            b01 = __ldg(
                reinterpret_cast<const uint4*>(ox_row1 + (g_base + step) * 16));
            b23 = __ldg(reinterpret_cast<const uint4*>(
                ox_row1 + (g_base + step) * 16 + 8));
          }
          hcx_mma(acc1, b01.x, b01.y, B[0], B[1]);
          hcx_mma(acc1, b01.z, b01.w, B[2], B[3]);
          hcx_mma(acc1, b23.x, b23.y, B[4], B[5]);
          hcx_mma(acc1, b23.z, b23.w, B[6], B[7]);
        }
      }
      flush_o_rg(acc0, rg);
      if (has_rg1) flush_o_rg(acc1, rg + 1);
    }
  } else if constexpr (QPN8_MODE == 0) {
    for (int m_row = warp; m_row < M; m_row += 16) {
      const half loc_h = __ldg(a.p0 + static_cast<size_t>(m_row) * HD_T + col);
      s_xn[m_row][lane] = loc_h;
      sh.s1.s_ar[m_row][lane] =
          hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
    }
    __syncthreads();
    if (warp < 15) {
      const int p_idx = warp / 5;
      const int sub_t = (warp % 5) * 32 + lane;
      uint4* const dst =
          ((p_idx == 0) ? a.ar[p1] : ((p_idx == 1) ? a.ar[p2] : a.ar[p3])) +
          ar_poff + (static_cast<size_t>(rk) * NC_T + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 160) {
        hcx_st_vol4(dst + u,
                    reinterpret_cast<const uint4*>(&sh.s1.s_ar[0][0])[u]);
      }
    }
  } else if constexpr (QPN8_MODE == 3) {
    for (int m_row = warp; m_row < M; m_row += 16) {
      s_xn[m_row][lane] = __ldg(a.p0 + static_cast<size_t>(m_row) * HD_T + col);
    }
  }

  // ---- Stage 1b: Bulk AR poll + Combine + res_out + GemmaRMSNorm -> s_xn ----
  half nwv[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    nwv[b] = __ldg(a.nw + (a.nw_full ? b * HD_T + col : col));
  }
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  if constexpr (QPN8_MODE == 4) {
    for (int m_row = warp; m_row < M; m_row += 16) {
      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const half oh = hcx_ld_res_half(
            a.res + static_cast<size_t>(m_row) * KD_T + b * HD_T + col);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
        }
      }
      if (lane == 0) {
        hcx_st_cg_f4(sq4 + m_row * NC_T + i,
                     make_float4(sums[0], sums[1], sums[2], sums[3]));
      }
    }
  } else {
    uint4* const ar_rk_base = a.ar[rk] + ar_poff;
    if (warp < 15) {
      const int p_idx = warp / 5;
      const int sub_t = (warp % 5) * 32 + lane;
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4* const src =
          ar_rk_base + (static_cast<size_t>(src_rk) * NC_T + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 160) {
        uint4 pv;
        const long long start = clock64();
        uint32_t iter = 0u;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                       : "l"(src + u));
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
            __trap();
          }
        } while (hcx_has_sentinel_u4(pv));
        reinterpret_cast<uint4*>(&sh.s1.s_peer[p_idx][0][0])[u] = pv;
      }
    }
    __syncthreads();

    for (int m_row = warp; m_row < M; m_row += 16) {
      const uint2 inj_raw =
          __ldg(reinterpret_cast<const uint2*>(a.inj + m_row * 4));
      float g_lane = 0.0f;
      if (lane < 4) {
        const uint32_t iw = (lane & 2) ? inj_raw.y : inj_raw.x;
        const uint16_t ih =
            static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
        g_lane = 2.0f * hcx_sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
      }
      const float g[4] = {__shfl_sync(0xffffffffu, g_lane, 0),
                          __shfl_sync(0xffffffffu, g_lane, 1),
                          __shfl_sync(0xffffffffu, g_lane, 2),
                          __shfl_sync(0xffffffffu, g_lane, 3)};

      const float v_own = __half2float(s_xn[m_row][lane]);
      const float x1 =
          __half2float(__ushort_as_half(sh.s1.s_peer[0][m_row][lane]));
      const float x2 =
          __half2float(__ushort_as_half(sh.s1.s_peer[1][m_row][lane]));
      const float x3 =
          __half2float(__ushort_as_half(sh.s1.s_peer[2][m_row][lane]));
      const float near = (rk & 1) ? x1 + v_own : v_own + x1;
      const float far = (rk & 1) ? x3 + x2 : x2 + x3;
      const float v_sum = (rk & 2) ? far + near : near + far;
      const float B =
          __half2float(__float2half_rn(fminf(fmaxf(v_sum, -65504.0f), 65504.0f)));

      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const half rv = hcx_ld_res_half(
            a.res + static_cast<size_t>(m_row) * KD_T + b * HD_T + col);
        const float h_f =
            fminf(fmaxf(__half2float(rv) + B * g[b], -65504.0f), 65504.0f);
        const half oh = __float2half_rn(h_f);
        hcx_st_res_half(
            a.res_out + static_cast<size_t>(m_row) * KD_T + b * HD_T + col, oh);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
        }
      }
      if (lane == 0) {
        hcx_st_cg_f4(sq4 + m_row * NC_T + i,
                     make_float4(sums[0], sums[1], sums[2], sums[3]));
      }
    }
  }

  if (warp < 8) {
    const char* const wd_pf = reinterpret_cast<const char*>(
        a.wd_fp16 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
    hcx_pf_l2(wd_pf + lane * 32);
    hcx_pf_l2(wd_pf + (32 + lane) * 32);
  }
  hcx_grid_bar_epoch(a.bar + 2, base + NC_T);

  for (int m_row = warp; m_row < M_TILE; m_row += 16) {
    if (m_row < M) {
      const float4 q0 = __ldcg(sq4 + m_row * NC_T + lane);
      const float4 q1 = __ldcg(sq4 + m_row * NC_T + 32 + lane);
      float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
        }
      }
      const float my_sum =
          (lane == 0) ? sums[0]
                      : ((lane == 1) ? sums[1]
                                     : ((lane == 2) ? sums[2] : sums[3]));
      float rrms_lane = 0.0f;
      if (lane < 4) rrms_lane = rsqrtf(my_sum * (1.0f / 2048.0f) + a.eps);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float rrms = __shfl_sync(0xffffffffu, rrms_lane, b);
        float y = __half2float(s_xn[m_row][b * 32 + lane]) * rrms;
        y = fminf(fmaxf(y + y * __half2float(nwv[b]), -65504.0f), 65504.0f);
        s_xn[m_row][b * 32 + lane] = __float2half_rn(y);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        s_xn[m_row][b * 32 + lane] = __float2half_rn(0.0f);
      }
    }
  }
  __syncthreads();

  // ---- Stage 2: Sharded FP16 HC down + inj + ONE bulk LoRA 1-hop exchange ----
  uint4 wreg[4];
  {
    const uint4* const wp =
        a.wd_fp16 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
    hcx_load_w4(wreg, wp);
  }

  float4* const dpart_f4 = reinterpret_cast<float4*>(a.dpart);
  float* const dpart_inj = a.dpart + 64 * 64 * 64;
  const int num_rg = (M + 7) >> 3;
  const int num_pairs = (num_rg + 1) >> 1;
  const int tile_d = dw >> 2;
  const int b_stream = dw & 3;
#pragma unroll 1
  for (int pair = 0; pair < num_pairs; ++pair) {
    const int rg = pair * 2 + half_id;
    if (rg < num_rg) {
      const int r_glob = rg * 8 + r8;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (b_stream * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&s_xn[r_glob][k]);
        const uint4 x1 =
            *reinterpret_cast<const uint4*>(&s_xn[r_glob][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
        hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
        hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
        hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
    __syncthreads();
    if (rg < num_rg) {
      const int m_out = rg * 8 + dw;
      if (m_out < M && lane < 16) {
        const int td = lane >> 3;
        const int c_base = (lane & 7) * 4;
        const float4 v0 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][0][dw][c_base]);
        const float4 v1 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][1][dw][c_base]);
        const float4 v2 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][2][dw][c_base]);
        const float4 v3 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][3][dw][c_base]);
        hcx_st_cg_f4(
            dpart_f4 + (m_out * 16 + lane) * NC_T + i,
            make_float4((v0.x + v1.x) + (v2.x + v3.x),
                        (v0.y + v1.y) + (v2.y + v3.y),
                        (v0.z + v1.z) + (v2.z + v3.z),
                        (v0.w + v1.w) + (v2.w + v3.w)));
      }
    }
    if (pair + 1 < num_pairs) __syncthreads();
  }

  float iw_f[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    iw_f[b] = __half2float(
        __ldg(a.inj_w + static_cast<size_t>(i * 4 + b) * 32 + lane));
  }
  for (int m_row = warp; m_row < M; m_row += 16) {
    float acc_i = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      acc_i = fmaf(__half2float(s_xn[m_row][b * 32 + lane]), iw_f[b], acc_i);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
    }
    if (lane == 0) {
      hcx_st_cg_f32(dpart_inj + m_row * NC_T + i, acc_i);
    }
  }

  if (warp < 8) {
    const char* const wu_pf = reinterpret_cast<const char*>(
        a.wu_fp16 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
    hcx_pf_l2(wu_pf + lane * 32);
    hcx_pf_l2(wu_pf + (32 + lane) * 32);
  }
  hcx_grid_bar_epoch(a.bar + 2, base + 2u * NC_T);

  const size_t lora_poff =
      kLoraM8TotalU4 + static_cast<size_t>(page4) * kLoraM64PageU4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  if (i < M) {
    const float4 f0 = __ldcg(dpart_f4 + (i * 16 + warp) * NC_T + lane);
    const float4 f1 = __ldcg(dpart_f4 + (i * 16 + warp) * NC_T + 32 + lane);
    float s0 = f0.x + f1.x;
    float s1 = f0.y + f1.y;
    float s2_v = f0.z + f1.z;
    float s3 = f0.w + f1.w;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, s);
      s1 += __shfl_xor_sync(0xffffffffu, s1, s);
      s2_v += __shfl_xor_sync(0xffffffffu, s2_v, s);
      s3 += __shfl_xor_sync(0xffffffffu, s3, s);
    }
    if (lane == 0) {
      auto act_lora = [](float q) -> uint16_t {
        const float xx = q * 0.25f;
        return hcx_escape_sentinel_u16(
            __half_as_ushort(__float2half_rn(xx * hcx_sigm(xx))));
      };
      const uint32_t w01 = static_cast<uint32_t>(act_lora(s0)) |
                           (static_cast<uint32_t>(act_lora(s1)) << 16);
      const uint32_t w23 = static_cast<uint32_t>(act_lora(s2_v)) |
                           (static_cast<uint32_t>(act_lora(s3)) << 16);
      reinterpret_cast<uint2*>(&sh.s2.s_lora_row[0])[warp] =
          make_uint2(w01, w23);
    }
  }
  if (i == inj_cta) {
    for (int m_row = warp; m_row < M_TILE; m_row += 16) {
      uint16_t bits = 0u;
      if (m_row < M) {
        float ip = __ldcg(dpart_inj + m_row * NC_T + lane) +
                   __ldcg(dpart_inj + m_row * NC_T + 32 + lane);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          ip += __shfl_xor_sync(0xffffffffu, ip, s);
        }
        bits = hcx_escape_sentinel_u16(__half_as_ushort(__float2half_rn(ip)));
      }
      if (lane == 0) {
        sh.s2.s_inj_vec[m_row] = bits;
      }
    }
  }
  __syncthreads();

  if (i < M && warp == 0 && lane < 8) {
    const uint4 pv =
        reinterpret_cast<const uint4*>(&sh.s2.s_lora_row[0])[lane];
    const int l_off = hcx_lora_off_u4(i, rk * 8 + lane);
    hcx_st_vol4(lora_p1 + l_off, pv);
    hcx_st_vol4(lora_p2 + l_off, pv);
    hcx_st_vol4(lora_p3 + l_off, pv);
    hcx_st_vol4(lora_rk + l_off, pv);
  }
  if (i == inj_cta && warp == 1 && lane < num_rg) {
    const uint4 iv = reinterpret_cast<const uint4*>(&sh.s2.s_inj_vec[0])[lane];
    const int ioff = rk * 16 + 8 + lane;
    hcx_st_vol4(lora_p1 + ioff, iv);
    hcx_st_vol4(lora_p2 + ioff, iv);
    hcx_st_vol4(lora_p3 + ioff, iv);
    hcx_st_vol4(lora_rk + ioff, iv);
  }

  // ---- Stage 3a: Preload FP16 wu ONCE overlapped with distributed LoRA poll ----
  const int uw = dw >> 1;
  const int uh = dw & 1;
  {
    const uint4* const up =
        a.wu_fp16 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
    hcx_load_w4(wreg, up);
  }

  if (i < M && warp == 0) {
    const uint4* const lp = lora_rk + hcx_lora_off_u4(i, lane);
    uint4 lv;
    const long long start = clock64();
    uint32_t iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w)
                   : "l"(lp));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
        __trap();
      }
    } while (hcx_has_sentinel_u4(lv));
  }
  if (i == inj_cta && warp < 4 && lane < num_rg) {
    const uint4* const ip = lora_rk + warp * 16 + 8 + lane;
    uint4 iv;
    const long long start = clock64();
    uint32_t iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                   : "l"(ip));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
        __trap();
      }
    } while (hcx_has_sentinel_u4(iv));
    reinterpret_cast<uint4*>(&sh.s3.s_inj_all[warp][0])[lane] = iv;
  }

  hcx_grid_bar_epoch(a.bar + 2, base + 3u * NC_T);

  if (i == inj_cta && t < M) {
    const uint32_t i01 = static_cast<uint32_t>(sh.s3.s_inj_all[0][t]) |
                         (static_cast<uint32_t>(sh.s3.s_inj_all[1][t]) << 16);
    const uint32_t i23 = static_cast<uint32_t>(sh.s3.s_inj_all[2][t]) |
                         (static_cast<uint32_t>(sh.s3.s_inj_all[3][t]) << 16);
    *reinterpret_cast<uint2*>(a.inj_out + t * 4) = make_uint2(i01, i23);
  }

  // ---- Stage 3b & 3c: Sharded HC up + gate-mix + bulk hb 1-hop exchange ----
  const size_t hb_poff =
      kHbM8TotalU4 + static_cast<size_t>(page4) * kHbM64PageU4;
  uint4* const hb_rk_base = a.hb[rk] + hb_poff;
  uint4* const hb_p1 =
      a.hb[p1] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_p2 =
      a.hb[p2] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_p3 =
      a.hb[p3] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_rk_p1 =
      hb_rk_base + (static_cast<size_t>(p1) * NC_T + i) * 64u;
  uint4* const hb_rk_p2 =
      hb_rk_base + (static_cast<size_t>(p2) * NC_T + i) * 64u;
  uint4* const hb_rk_p3 =
      hb_rk_base + (static_cast<size_t>(p3) * NC_T + i) * 64u;

#pragma unroll 1
  for (int r_base = 0; r_base < M; r_base += 16) {
    const int chunk_rows = (M - r_base < 16) ? (M - r_base) : 16;
    const int r_ld = r_base + warp;
    const int c_ld = (lane + (i << 3)) & 31;
    uint4 lv = make_uint4(0u, 0u, 0u, 0u);
    if (r_ld < M) {
      lv = __ldcg(lora_rk + hcx_lora_off_u4(r_ld, c_ld));
    }
    *reinterpret_cast<uint4*>(&sh.s3.ls[warp][c_ld * 8]) = lv;
    __syncthreads();

    if (r_base + half_id * 8 < M) {
      const int r_sub = half_id * 8 + r8;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (uw * 4 + uh * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k]);
        const uint4 x1 =
            *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
        hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
        hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
        hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
    __syncthreads();

    if (warp < chunk_rows) {
      const int m_out = r_base + warp;
      const float u_lane =
          (sh.s3.red[half_id][0][dw][lane] + sh.s3.red[half_id][1][dw][lane]) +
          (sh.s3.red[half_id][2][dw][lane] + sh.s3.red[half_id][3][dw][lane]) +
          (sh.s3.red[half_id][4][dw][lane] + sh.s3.red[half_id][5][dw][lane]) +
          (sh.s3.red[half_id][6][dw][lane] + sh.s3.red[half_id][7][dw][lane]);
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
        a.blk_out[static_cast<size_t>(m_out) * HD_T + col] = out_h;
        sh.s3.s_hb[warp][h8] =
            hcx_escape_sentinel_u16(__half_as_ushort(out_h));
      }
    }
    __syncthreads();
    if (warp < 3 && lane < chunk_rows) {
      uint4* const dst = (warp == 0) ? hb_p1 : ((warp == 1) ? hb_p2 : hb_p3);
      hcx_st_vol4(dst + r_base + lane,
                  *reinterpret_cast<const uint4*>(&sh.s3.s_hb[lane][0]));
    }
    if (r_base + 16 < M) __syncthreads();
  }

  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if constexpr (QPN8_MODE != 4) {
    if (warp >= 6 && warp < 9) {
      // Overlap consumed ar_m64 page4 reset with hb NVLink polling (0 critical-path cost!).
      const int p_idx = warp - 6;
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4* const src =
          a.ar[rk] + ar_poff + (static_cast<size_t>(src_rk) * NC_T + i) * 256u;
      for (int u = lane; u < n_ar4; u += 32) {
        hcx_st_vol4(src + u, sent);
      }
    }
  }
  if (warp >= 9 && warp < 15) {
    const int sub_w = warp - 9;
    const int clr_p_idx = sub_w >> 1;
    const int m_clr = (sub_w & 1) * 32 + lane;
    const int clr_rk = (clr_p_idx == 0) ? p1 : ((clr_p_idx == 1) ? p2 : p3);
    uint4* const hb_clr = a.hb[rk] + kHbM8TotalU4 +
                          static_cast<size_t>(clr_page4) * kHbM64PageU4 +
                          (static_cast<size_t>(clr_rk) * NC_T + i) * 64u;
    hcx_st_vol4(hb_clr + m_clr, sent);
  } else if (warp == 15) {
    uint4* const lora_clr = a.lora[rk] + kLoraM8TotalU4 +
                            static_cast<size_t>(clr_page4) * kLoraM64PageU4;
    hcx_st_vol4(lora_clr + hcx_lora_off_u4(i, lane), sent);
    if (i < 4 && lane < 8) {
      hcx_st_vol4(lora_clr + i * 16 + 8 + lane, sent);
    }
  }

  if (warp < 6) {
    const int p_idx = warp >> 1;
    const int m_poll = (warp & 1) * 32 + lane;
    if (m_poll < M) {
      uint4* const src =
          (p_idx == 0) ? hb_rk_p1 : ((p_idx == 1) ? hb_rk_p2 : hb_rk_p3);
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4 pv;
      const long long start = clock64();
      uint32_t iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                     : "l"(src + m_poll));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
          __trap();
        }
      } while (hcx_has_sentinel_u4(pv));
      *reinterpret_cast<uint4*>(a.blk_out + static_cast<size_t>(m_poll) * HD_T +
                                32 * i + 8 * src_rk) = pv;
    }
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + 3u * NC_T;
    a.seq[1] = tag;
  }
}

// ============================================================================
// Generic Runtime-Dimension 1-Hop TP4 Fallback Kernels (lmem == 0)
// Supports arbitrary hidden_size % 32 == 0, lora_dim % 32 == 0, hc_count >= 1.
// Uses the M64 P2P-LL sentinel rings + local dpart scratch with auto-chunking.
// ============================================================================

struct HcxGenericArgs {
  const half* partial;
  const half* res_in;
  const half* inj_in;
  const half* norm_w;
  const half* wd_fp16;
  const half* inj_w;
  const half* wu_fp16;
  half* res_out;
  half* blk_out;
  half* inj_out;
  half* x_norm_scratch;
  uint4* ar[4];
  uint4* lora[4];
  uint4* hb[4];
  uint32_t* seq;
  int32_t rank;
  int32_t M;
  int32_t max_chunk;
  int32_t hidden_size;
  int32_t lora_dim;
  int32_t hc_count;
  int32_t per_branch_norm;
  float eps;
};

__device__ __forceinline__ uint4 hcx_ld_u4_safe(const half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
  }
  const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr);
  const uint32_t x = static_cast<uint32_t>(__ldg(p + 0)) |
                     (static_cast<uint32_t>(__ldg(p + 1)) << 16);
  const uint32_t y = static_cast<uint32_t>(__ldg(p + 2)) |
                     (static_cast<uint32_t>(__ldg(p + 3)) << 16);
  const uint32_t z = static_cast<uint32_t>(__ldg(p + 4)) |
                     (static_cast<uint32_t>(__ldg(p + 5)) << 16);
  const uint32_t w = static_cast<uint32_t>(__ldg(p + 6)) |
                     (static_cast<uint32_t>(__ldg(p + 7)) << 16);
  return make_uint4(x, y, z, w);
}

__device__ __forceinline__ void hcx_st_u4_safe(half* ptr, uint4 v) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(ptr) = v;
    return;
  }
  uint16_t* p = reinterpret_cast<uint16_t*>(ptr);
  p[0] = static_cast<uint16_t>(v.x & 0xffffu);
  p[1] = static_cast<uint16_t>(v.x >> 16);
  p[2] = static_cast<uint16_t>(v.y & 0xffffu);
  p[3] = static_cast<uint16_t>(v.y >> 16);
  p[4] = static_cast<uint16_t>(v.z & 0xffffu);
  p[5] = static_cast<uint16_t>(v.z >> 16);
  p[6] = static_cast<uint16_t>(v.w & 0xffffu);
  p[7] = static_cast<uint16_t>(v.w >> 16);
}

__device__ __forceinline__ uint4 hcx_escape_u4(uint4 v) {
  auto esc2 = [](uint32_t pair) -> uint32_t {
    const uint16_t lo = hcx_escape_sentinel_u16(static_cast<uint16_t>(pair & 0xffffu));
    const uint16_t hi = hcx_escape_sentinel_u16(static_cast<uint16_t>(pair >> 16));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };
  return make_uint4(esc2(v.x), esc2(v.y), esc2(v.z), esc2(v.w));
}

__device__ __forceinline__ uint4 hcx_poll_u4(const uint4* ptr) {
  uint4 v;
  const long long start = clock64();
  uint32_t iter = 0u;
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
      __trap();
    }
  } while (hcx_has_sentinel_u4(v));
  return v;
}

__global__ __launch_bounds__(256, 4) void hcx_generic_clear_clr_page_kernel(
    uint4* __restrict__ ar_rk, uint4* __restrict__ lora_rk,
    uint4* __restrict__ hb_rk, const uint32_t* __restrict__ seq) {
  constexpr size_t kArM8TotalU4 = 524288u / 16u;
  constexpr size_t kArM64PageU4 = 4u * 64u * 256u;
  constexpr size_t kLoraM8TotalU4 = 32768u / 16u;
  constexpr size_t kLoraM64PageU4 = 4096u;
  constexpr size_t kHbM8TotalU4 = 131072u / 16u;
  constexpr size_t kHbM64PageU4 = 4u * 64u * 64u;

  const uint32_t tag = hcx_ld_local_u32(seq + 1) + 1u;
  const uint32_t clr_page4 = (tag + 2u) & 3u;
  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t tid =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  uint4* const ar_clr =
      ar_rk + kArM8TotalU4 + static_cast<size_t>(clr_page4) * kArM64PageU4;
  for (size_t idx = tid; idx < kArM64PageU4; idx += stride) {
    hcx_st_vol4(ar_clr + idx, sent);
  }
  uint4* const lora_clr =
      lora_rk + kLoraM8TotalU4 + static_cast<size_t>(clr_page4) * kLoraM64PageU4;
  for (size_t idx = tid; idx < kLoraM64PageU4; idx += stride) {
    hcx_st_vol4(lora_clr + idx, sent);
  }
  uint4* const hb_clr =
      hb_rk + kHbM8TotalU4 + static_cast<size_t>(clr_page4) * kHbM64PageU4;
  for (size_t idx = tid; idx < kHbM64PageU4; idx += stride) {
    hcx_st_vol4(hb_clr + idx, sent);
  }
}

__global__ __launch_bounds__(32, 1) void hcx_generic_advance_seq_kernel(
    uint32_t* seq) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    seq[1] = hcx_ld_local_u32(seq + 1) + 1u;
  }
}

__global__ __launch_bounds__(256, 4) void hcx_generic_ar_combine_kernel(
    HcxGenericArgs a) {
  constexpr size_t kArM8TotalU4 = 524288u / 16u;
  constexpr size_t kArM64PageU4 = 4u * 64u * 256u;
  constexpr size_t kArRankSlotU4 = 64u * 256u;  // 16384 uint4s per rank

  const uint32_t tag = hcx_ld_local_u32(a.seq + 1) + 1u;
  const uint32_t page4 = tag & 3u;
  const size_t page_off = kArM8TotalU4 + static_cast<size_t>(page4) * kArM64PageU4;

  const int32_t rk = a.rank;
  const int32_t vec_h = a.hidden_size >> 3;
  const int64_t total_u4 = static_cast<int64_t>(a.M) * vec_h;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  // Push local partial to all 3 peers' AR page slot for rk.
  for (int64_t idx = tid; idx < total_u4; idx += stride) {
    const uint4 pv = hcx_escape_u4(hcx_ld_u4_safe(a.partial + idx * 8));
    for (int p = 1; p < 4; ++p) {
      const int pr = rk ^ p;
      hcx_st_vol4(a.ar[pr] + page_off + static_cast<size_t>(rk) * kArRankSlotU4 + idx,
                  pv);
    }
  }

  // Poll peers, sum all 4 ranks, and apply HC combine into res_out.
  const float inv_hc = 1.0f / static_cast<float>(a.hc_count);
  for (int64_t idx = tid; idx < total_u4; idx += stride) {
    const int32_t tok = static_cast<int32_t>(idx / vec_h);
    const int32_t vcol = static_cast<int32_t>(idx - static_cast<int64_t>(tok) * vec_h);
    const uint4 v0 = hcx_ld_u4_safe(a.partial + idx * 8);
    const uint4 v1 = hcx_poll_u4(
        a.ar[rk] + page_off + static_cast<size_t>(rk ^ 1) * kArRankSlotU4 + idx);
    const uint4 v2 = hcx_poll_u4(
        a.ar[rk] + page_off + static_cast<size_t>(rk ^ 2) * kArRankSlotU4 + idx);
    const uint4 v3 = hcx_poll_u4(
        a.ar[rk] + page_off + static_cast<size_t>(rk ^ 3) * kArRankSlotU4 + idx);

    float s0, s1, s2, s3, s4, s5, s6, s7;
    float a0, a1, a2, a3, a4, a5, a6, a7;
    onecat::sm70::hc_detail::unpack_u4_to_f32x8(v0, s0, s1, s2, s3, s4, s5, s6, s7);
    onecat::sm70::hc_detail::unpack_u4_to_f32x8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    s0 += a0; s1 += a1; s2 += a2; s3 += a3; s4 += a4; s5 += a5; s6 += a6; s7 += a7;
    onecat::sm70::hc_detail::unpack_u4_to_f32x8(v2, a0, a1, a2, a3, a4, a5, a6, a7);
    s0 += a0; s1 += a1; s2 += a2; s3 += a3; s4 += a4; s5 += a5; s6 += a6; s7 += a7;
    onecat::sm70::hc_detail::unpack_u4_to_f32x8(v3, a0, a1, a2, a3, a4, a5, a6, a7);
    s0 += a0; s1 += a1; s2 += a2; s3 += a3; s4 += a4; s5 += a5; s6 += a6; s7 += a7;

    for (int32_t br = 0; br < a.hc_count; ++br) {
      const float w_inj =
          2.0f * hcx_sigm(__half2float(__ldg(a.inj_in + tok * a.hc_count + br)) *
                          inv_hc);
      const int64_t r_u4 =
          (static_cast<int64_t>(tok) * a.hc_count + br) * vec_h + vcol;
      const uint4 rv = hcx_ld_u4_safe(a.res_in + r_u4 * 8);
      float r0, r1, r2, r3, r4, r5, r6, r7;
      onecat::sm70::hc_detail::unpack_u4_to_f32x8(rv, r0, r1, r2, r3, r4, r5, r6, r7);
      hcx_st_u4_safe(
          a.res_out + r_u4 * 8,
          onecat::sm70::hc_detail::pack_f32x8_to_u4(
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s0, w_inj, r0)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s1, w_inj, r1)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s2, w_inj, r2)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s3, w_inj, r3)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s4, w_inj, r4)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s5, w_inj, r5)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s6, w_inj, r6)),
              onecat::sm70::hc_detail::clamp_fp16_f32(fmaf(s7, w_inj, r7))));
    }
  }
}

__global__ __launch_bounds__(256, 4) void hcx_generic_rmsnorm_kernel(
    const half* __restrict__ src, const half* __restrict__ norm_w,
    half* __restrict__ dst, int32_t total_streams, int32_t hc_count,
    int32_t hidden_size, int32_t per_branch_norm, float eps) {
  __shared__ float s_red[8];
  const int32_t s_idx = static_cast<int32_t>(blockIdx.x);
  if (s_idx >= total_streams) return;
  const int32_t br = s_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row_off = static_cast<int64_t>(s_idx) * hidden_size;
  const int64_t w_off =
      per_branch_norm ? (static_cast<int64_t>(br) * hidden_size) : 0;

  float ss = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const float v = __half2float(__ldg(src + row_off + d));
    ss = fmaf(v, v, ss);
  }
  const float tot = onecat::sm70::hc_detail::block_reduce_sum_256(ss, s_red);
  const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const float v = __half2float(__ldg(src + row_off + d));
    const float w = __half2float(__ldg(norm_w + w_off + d));
    dst[row_off + d] = __float2half_rn(v * inv_rms * (1.0f + w));
  }
}

__global__ __launch_bounds__(256, 4) void hcx_generic_down_inj_push_kernel(
    HcxGenericArgs a) {
  constexpr size_t kLoraM8TotalU4 = 32768u / 16u;
  constexpr size_t kLoraM64PageU4 = 4096u;
  constexpr size_t kLoraRankSlotU4 = 1024u;  // 8192 halves per rank

  __shared__ float s_red[8];
  __shared__ uint16_t s_pack[8];

  const uint32_t tag = hcx_ld_local_u32(a.seq + 1) + 1u;
  const uint32_t page4 = tag & 3u;
  const size_t page_off =
      kLoraM8TotalU4 + static_cast<size_t>(page4) * kLoraM64PageU4;

  const int32_t rk = a.rank;
  const int32_t lora_local = a.lora_dim >> 2;
  const int32_t lora_local_u4 = lora_local >> 3;
  const int32_t total_cols = a.hc_count * a.hidden_size;
  const int32_t own_inj =
      (rk < a.hc_count) ? ((a.hc_count - 1 - rk) / 4 + 1) : 0;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t grp = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= a.M) return;

  const half* x_row = a.x_norm_scratch + static_cast<int64_t>(tok) * total_cols;
  const float inv_hc = 1.0f / static_cast<float>(a.hc_count);

  if (grp < lora_local_u4) {
    for (int32_t j = 0; j < 8; ++j) {
      const int32_t r = grp * 8 + j;
      const half* w_row = a.wd_fp16 + static_cast<int64_t>(r) * total_cols;
      float acc = 0.0f;
      for (int32_t c = tid; c < total_cols; c += 256) {
        acc = fmaf(__half2float(__ldg(x_row + c)),
                   __half2float(__ldg(w_row + c)), acc);
      }
      const float tot = onecat::sm70::hc_detail::block_reduce_sum_256(acc, s_red);
      if (tid == 0) {
        const float sc = __half2float(__float2half_rn(tot)) * inv_hc;
        const half h = __float2half_rn(onecat::sm70::hc_detail::silu_f32(sc));
        s_pack[j] = hcx_escape_sentinel_u16(__half_as_ushort(h));
      }
    }
    __syncthreads();
    if (tid == 0) {
      const uint4 packed = *reinterpret_cast<const uint4*>(s_pack);
      const size_t slot_idx =
          static_cast<size_t>(tok) * lora_local_u4 + grp;
      for (int r = 0; r < 4; ++r) {
        hcx_st_vol4(a.lora[r] + page_off +
                        static_cast<size_t>(rk) * kLoraRankSlotU4 + slot_idx,
                    packed);
      }
    }
  } else if (grp == lora_local_u4) {
    // Fixed inj_base_u4 based on max_chunk so variable M never shifts layout.
    if (own_inj > 0) {
      const size_t inj_base_u4 =
          static_cast<size_t>(a.max_chunk) * lora_local_u4;
      const int32_t inj_u4_cnt = (own_inj + 7) >> 3;
      for (int32_t g = 0; g < inj_u4_cnt; ++g) {
        for (int32_t j = 0; j < 8; ++j) {
          const int32_t lr = g * 8 + j;
          if (lr < own_inj) {
            const half* w_row =
                a.inj_w + static_cast<int64_t>(lr) * total_cols;
            float acc = 0.0f;
            for (int32_t c = tid; c < total_cols; c += 256) {
              acc = fmaf(__half2float(__ldg(x_row + c)),
                         __half2float(__ldg(w_row + c)), acc);
            }
            const float tot =
                onecat::sm70::hc_detail::block_reduce_sum_256(acc, s_red);
            if (tid == 0) {
              s_pack[j] = hcx_escape_sentinel_u16(
                  __half_as_ushort(__float2half_rn(tot)));
            }
          } else if (tid == 0) {
            s_pack[j] = 0u;
          }
        }
        __syncthreads();
        if (tid == 0) {
          const uint4 packed = *reinterpret_cast<const uint4*>(s_pack);
          const size_t slot_idx =
              inj_base_u4 + static_cast<size_t>(tok) * inj_u4_cnt + g;
          for (int r = 0; r < 4; ++r) {
            hcx_st_vol4(a.lora[r] + page_off +
                            static_cast<size_t>(rk) * kLoraRankSlotU4 +
                            slot_idx,
                        packed);
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void hcx_generic_up_mix_exchange_kernel(
    HcxGenericArgs a) {
  constexpr size_t kLoraM8TotalU4 = 32768u / 16u;
  constexpr size_t kLoraM64PageU4 = 4096u;
  constexpr size_t kLoraRankSlotU4 = 1024u;
  constexpr size_t kHbM8TotalU4 = 131072u / 16u;
  constexpr size_t kHbM64PageU4 = 4u * 64u * 64u;
  constexpr size_t kHbRankSlotU4 = 64u * 64u;  // 4096 uint4s per rank

  const uint32_t tag = hcx_ld_local_u32(a.seq + 1) + 1u;
  const uint32_t page4 = tag & 3u;
  const size_t lora_off =
      kLoraM8TotalU4 + static_cast<size_t>(page4) * kLoraM64PageU4;
  const size_t hb_off =
      kHbM8TotalU4 + static_cast<size_t>(page4) * kHbM64PageU4;

  const int32_t rk = a.rank;
  const int32_t lora_local = a.lora_dim >> 2;
  const int32_t lora_local_u4 = lora_local >> 3;
  const int32_t h_local = a.hidden_size >> 2;
  const int32_t h_local_u4 = h_local >> 3;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t col_u4 = static_cast<int32_t>(blockIdx.x) * 32 + (threadIdx.x >> 3);
  const int32_t lane8 = static_cast<int32_t>(threadIdx.x & 7);
  if (tok >= a.M) return;

  // First write gathered inj_out from block (0, tok).
  if (blockIdx.x == 0 && threadIdx.x < 4) {
    const int32_t src_rk = static_cast<int32_t>(threadIdx.x);
    const int32_t own_inj =
        (src_rk < a.hc_count) ? ((a.hc_count - 1 - src_rk) / 4 + 1) : 0;
    if (own_inj > 0) {
      const size_t inj_base_u4 =
          static_cast<size_t>(a.max_chunk) * lora_local_u4;
      const int32_t inj_u4_cnt = (own_inj + 7) >> 3;
      for (int32_t g = 0; g < inj_u4_cnt; ++g) {
        const uint4 iv = hcx_poll_u4(
            a.lora[rk] + lora_off + static_cast<size_t>(src_rk) * kLoraRankSlotU4 +
            inj_base_u4 + static_cast<size_t>(tok) * inj_u4_cnt + g);
        const half* ih = reinterpret_cast<const half*>(&iv);
        for (int32_t j = 0; j < 8; ++j) {
          const int32_t lr = g * 8 + j;
          if (lr < own_inj) {
            const int32_t dst_r = src_rk + lr * 4;
            a.inj_out[static_cast<int64_t>(tok) * a.hc_count + dst_r] = ih[j];
          }
        }
      }
    }
  }

  // Wait for all 4 lora shards for this token on thread 0..31 then sync CTA.
  for (int32_t idx = static_cast<int32_t>(threadIdx.x);
       idx < 4 * lora_local_u4; idx += 256) {
    const int32_t src_rk = idx / lora_local_u4;
    const int32_t g = idx - src_rk * lora_local_u4;
    (void)hcx_poll_u4(a.lora[rk] + lora_off +
                      static_cast<size_t>(src_rk) * kLoraRankSlotU4 +
                      static_cast<size_t>(tok) * lora_local_u4 + g);
  }
  __syncthreads();

  if (col_u4 >= h_local_u4) return;
  const int32_t hl = col_u4 * 8 + lane8;
  const int32_t gcol = rk * h_local + hl;
  const float inv_hc = 1.0f / static_cast<float>(a.hc_count);

  float mixed = 0.0f;
  for (int32_t br = 0; br < a.hc_count; ++br) {
    const half* w_row =
        a.wu_fp16 +
        (static_cast<int64_t>(br) * h_local + hl) * a.lora_dim;
    float gate_acc = 0.0f;
    for (int32_t sr = 0; sr < 4; ++sr) {
      const uint4* l_u4 =
          a.lora[rk] + lora_off + static_cast<size_t>(sr) * kLoraRankSlotU4 +
          static_cast<size_t>(tok) * lora_local_u4;
      const int32_t k_off = sr * lora_local;
      for (int32_t g = 0; g < lora_local_u4; ++g) {
        // Bypass L1 after ld.volatile poll (matches flagship __ldcg).
        const uint4 lv = __ldcg(l_u4 + g);
        float l0, l1, l2, l3, l4, l5, l6, l7;
        onecat::sm70::hc_detail::unpack_u4_to_f32x8(
            lv, l0, l1, l2, l3, l4, l5, l6, l7);
        const int32_t kb = k_off + g * 8;
        gate_acc = fmaf(l0, __half2float(__ldg(w_row + kb + 0)), gate_acc);
        gate_acc = fmaf(l1, __half2float(__ldg(w_row + kb + 1)), gate_acc);
        gate_acc = fmaf(l2, __half2float(__ldg(w_row + kb + 2)), gate_acc);
        gate_acc = fmaf(l3, __half2float(__ldg(w_row + kb + 3)), gate_acc);
        gate_acc = fmaf(l4, __half2float(__ldg(w_row + kb + 4)), gate_acc);
        gate_acc = fmaf(l5, __half2float(__ldg(w_row + kb + 5)), gate_acc);
        gate_acc = fmaf(l6, __half2float(__ldg(w_row + kb + 6)), gate_acc);
        gate_acc = fmaf(l7, __half2float(__ldg(w_row + kb + 7)), gate_acc);
      }
    }
    const float sg = hcx_sigm(__half2float(__float2half_rn(gate_acc)));
    const float xv = __half2float(
        __ldg(a.x_norm_scratch +
              (static_cast<int64_t>(tok) * a.hc_count + br) * a.hidden_size +
              gcol));
    mixed = fmaf(sg, xv, mixed);
  }
  const half out_h = __float2half_rn(mixed * inv_hc);
  a.blk_out[static_cast<int64_t>(tok) * a.hidden_size + gcol] = out_h;

  __shared__ uint16_t s_hb[32][8];
  const int32_t local_u4 = threadIdx.x >> 3;
  s_hb[local_u4][lane8] = hcx_escape_sentinel_u16(__half_as_ushort(out_h));
  __syncwarp();
  if (lane8 == 0) {
    const uint4 pv = *reinterpret_cast<const uint4*>(&s_hb[local_u4][0]);
    const size_t slot = static_cast<size_t>(tok) * h_local_u4 + col_u4;
    for (int p = 1; p < 4; ++p) {
      const int pr = rk ^ p;
      hcx_st_vol4(a.hb[pr] + hb_off + static_cast<size_t>(rk) * kHbRankSlotU4 + slot,
                  pv);
    }
  }
}

__global__ __launch_bounds__(256, 4) void hcx_generic_hb_gather_kernel(
    HcxGenericArgs a) {
  constexpr size_t kHbM8TotalU4 = 131072u / 16u;
  constexpr size_t kHbM64PageU4 = 4u * 64u * 64u;
  constexpr size_t kHbRankSlotU4 = 64u * 64u;

  const uint32_t tag = hcx_ld_local_u32(a.seq + 1) + 1u;
  const uint32_t page4 = tag & 3u;
  const size_t hb_off =
      kHbM8TotalU4 + static_cast<size_t>(page4) * kHbM64PageU4;

  const int32_t rk = a.rank;
  const int32_t h_local_u4 = (a.hidden_size >> 2) >> 3;
  const int64_t total_u4 = static_cast<int64_t>(a.M) * h_local_u4;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  for (int64_t idx = tid; idx < total_u4; idx += stride) {
    const int32_t tok = static_cast<int32_t>(idx / h_local_u4);
    const int32_t cu4 =
        static_cast<int32_t>(idx - static_cast<int64_t>(tok) * h_local_u4);
    for (int p = 1; p < 4; ++p) {
      const int pr = rk ^ p;
      const uint4 pv = hcx_poll_u4(
          a.hb[rk] + hb_off + static_cast<size_t>(pr) * kHbRankSlotU4 + idx);
      hcx_st_u4_safe(
          a.blk_out + static_cast<int64_t>(tok) * a.hidden_size +
              pr * (a.hidden_size >> 2) + cu4 * 8,
          pv);
    }
  }
}

}  // namespace

namespace onecat::sm70::hc_detail {

OnecatStatus launch_hcx_1hop_mbatch(const Hcx1HopArgs& args,
                                    int32_t num_tokens, int32_t qpn8_mode,
                                    cudaStream_t cu_stream) {
#define LAUNCH_HCX_MB(MODE)                                      \
  do {                                                           \
    if (num_tokens <= 16) {                                      \
      hcx_h2048_m_batch_1hop_w16_kernel<16, MODE>                \
          <<<64u, 512u, 0, cu_stream>>>(args);                   \
    } else if (num_tokens <= 32) {                               \
      hcx_h2048_m_batch_1hop_w16_kernel<32, MODE>                \
          <<<64u, 512u, 0, cu_stream>>>(args);                   \
    } else {                                                     \
      hcx_h2048_m_batch_1hop_w16_kernel<64, MODE>                \
          <<<64u, 512u, 0, cu_stream>>>(args);                   \
    }                                                            \
  } while (0)

  if (qpn8_mode == 1) {
    LAUNCH_HCX_MB(1);
  } else if (qpn8_mode == 3) {
    LAUNCH_HCX_MB(3);
  } else if (qpn8_mode == 4) {
    LAUNCH_HCX_MB(4);
  } else {
    LAUNCH_HCX_MB(0);
  }
#undef LAUNCH_HCX_MB

  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_hc_1hop_ex");
}

OnecatStatus launch_hcx_1hop_ar_combine_generic(
    const OnecatHc1HopDesc* desc, const HcxTp4LlBufs& bufs, int32_t hidden_size,
    int32_t hc_count, cudaStream_t cu_stream) {
  if ((hidden_size & 31) != 0 || hc_count <= 0 || desc->prepushed) {
    onecat::detail::set_last_error(
        "onecat_hc_1hop_ar_combine(generic): requires hidden_size % 32 == 0, "
        "hc_count > 0, and prepushed == false");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t max_chunk = std::max<int32_t>(1, 131072 / hidden_size);
  const int64_t hyper_stride = static_cast<int64_t>(hc_count) * hidden_size;
  for (int32_t off = 0; off < desc->num_tokens; off += max_chunk) {
    const int32_t chunk = (desc->num_tokens - off > max_chunk)
                              ? max_chunk
                              : (desc->num_tokens - off);
    HcxGenericArgs a{};
    a.partial = static_cast<const half*>(desc->partial) +
                static_cast<size_t>(off) * hidden_size;
    a.res_in = static_cast<const half*>(desc->res_in) +
               static_cast<size_t>(off) * hyper_stride;
    a.inj_in = static_cast<const half*>(desc->inj_in) +
               static_cast<size_t>(off) * hc_count;
    a.res_out = static_cast<half*>(desc->res_out) +
                static_cast<size_t>(off) * hyper_stride;
    for (int r = 0; r < 4; ++r) {
      a.ar[r] = bufs.ar[r];
      a.lora[r] = bufs.lora[r];
      a.hb[r] = bufs.hb[r];
    }
    a.seq = bufs.seq;
    a.rank = bufs.rank;
    a.M = chunk;
    a.max_chunk = max_chunk;
    a.hidden_size = hidden_size;
    a.hc_count = hc_count;
    const unsigned blocks = static_cast<unsigned>(std::max<int64_t>(
        32, std::min<int64_t>(
                (static_cast<int64_t>(chunk) * (hidden_size >> 3) + 255) / 256,
                256)));
    hcx_generic_ar_combine_kernel<<<blocks, 256u, 0, cu_stream>>>(a);
    hcx_generic_clear_clr_page_kernel<<<64u, 256u, 0, cu_stream>>>(
        bufs.ar[bufs.rank], bufs.lora[bufs.rank], bufs.hb[bufs.rank], bufs.seq);
    hcx_generic_advance_seq_kernel<<<1u, 32u, 0, cu_stream>>>(bufs.seq);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_1hop_ar_combine(generic)");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus launch_hcx_1hop_generic(const OnecatHc1HopDesc* desc,
                                     const HcxTp4LlBufs& bufs,
                                     int32_t hidden_size, int32_t lora_dim,
                                     int32_t hc_count, cudaStream_t cu_stream) {
  if ((hidden_size & 31) != 0 || (lora_dim & 31) != 0 || hc_count <= 0 ||
      (desc->qpn8_mode != 0 && desc->qpn8_mode != 4)) {
    onecat::detail::set_last_error(
        "onecat_hc_1hop_ex(generic): requires hidden_size % 32 == 0, "
        "lora_dim % 32 == 0, hc_count > 0, and qpn8_mode in {0, 4}");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t lora_local_u4 = (lora_dim >> 2) >> 3;
  const int32_t inj_u4_cnt = (((hc_count + 3) / 4) + 7) >> 3;
  const int32_t max_ar_m = 131072 / hidden_size;
  const int32_t max_lora_m = 1024 / (lora_local_u4 + inj_u4_cnt);
  const int32_t max_hb_m = 32768 / (hidden_size >> 2);
  const int32_t max_dpart_m = 1048576 / (hc_count * hidden_size);
  const int32_t max_chunk =
      std::min(std::min(max_ar_m, max_lora_m), std::min(max_hb_m, max_dpart_m));
  if (max_chunk <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_1hop_ex(generic): dimensions exceed P2P-LL ring buffer");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int64_t hyper_stride = static_cast<int64_t>(hc_count) * hidden_size;
  for (int32_t off = 0; off < desc->num_tokens; off += max_chunk) {
    const int32_t chunk = (desc->num_tokens - off > max_chunk)
                              ? max_chunk
                              : (desc->num_tokens - off);
    HcxGenericArgs a{};
    a.partial = (desc->partial != nullptr)
                    ? (static_cast<const half*>(desc->partial) +
                       static_cast<size_t>(off) * hidden_size)
                    : nullptr;
    a.res_in = static_cast<const half*>(desc->res_in) +
               static_cast<size_t>(off) * hyper_stride;
    a.inj_in = (desc->inj_in != nullptr)
                   ? (static_cast<const half*>(desc->inj_in) +
                      static_cast<size_t>(off) * hc_count)
                   : nullptr;
    a.norm_w = static_cast<const half*>(desc->norm_w);
    a.wd_fp16 = static_cast<const half*>(desc->wd_fp16);
    a.inj_w = static_cast<const half*>(desc->inj_w);
    a.wu_fp16 = static_cast<const half*>(desc->wu_fp16);
    a.res_out = (desc->res_out != nullptr)
                    ? (static_cast<half*>(desc->res_out) +
                       static_cast<size_t>(off) * hyper_stride)
                    : nullptr;
    a.blk_out = static_cast<half*>(desc->blk_out) +
                static_cast<size_t>(off) * hidden_size;
    a.inj_out = static_cast<half*>(desc->inj_out) +
                static_cast<size_t>(off) * hc_count;
    a.x_norm_scratch = reinterpret_cast<half*>(bufs.dpart);
    for (int r = 0; r < 4; ++r) {
      a.ar[r] = bufs.ar[r];
      a.lora[r] = bufs.lora[r];
      a.hb[r] = bufs.hb[r];
    }
    a.seq = bufs.seq;
    a.rank = bufs.rank;
    a.M = chunk;
    a.max_chunk = max_chunk;
    a.hidden_size = hidden_size;
    a.lora_dim = lora_dim;
    a.hc_count = hc_count;
    a.per_branch_norm = desc->per_branch_norm ? 1 : 0;
    a.eps = desc->eps;

    if (desc->qpn8_mode != 4) {
      const unsigned ar_blocks = static_cast<unsigned>(std::max<int64_t>(
          32, std::min<int64_t>(
                  (static_cast<int64_t>(chunk) * (hidden_size >> 3) + 255) /
                      256,
                  256)));
      hcx_generic_ar_combine_kernel<<<ar_blocks, 256u, 0, cu_stream>>>(a);
    }
    const half* norm_src = (desc->qpn8_mode == 4) ? a.res_in : a.res_out;
    hcx_generic_rmsnorm_kernel<<<static_cast<unsigned>(chunk * hc_count), 256u,
                                 0, cu_stream>>>(
        norm_src, a.norm_w, a.x_norm_scratch, chunk * hc_count, hc_count,
        hidden_size, a.per_branch_norm, a.eps);

    const dim3 down_grid(static_cast<unsigned>(lora_local_u4 + 1),
                         static_cast<unsigned>(chunk));
    hcx_generic_down_inj_push_kernel<<<down_grid, 256u, 0, cu_stream>>>(a);

    const int32_t h_local_u4 = (hidden_size >> 2) >> 3;
    const dim3 up_grid(static_cast<unsigned>((h_local_u4 + 31) / 32),
                       static_cast<unsigned>(chunk));
    hcx_generic_up_mix_exchange_kernel<<<up_grid, 256u, 0, cu_stream>>>(a);

    const unsigned hb_blocks = static_cast<unsigned>(std::min<int64_t>(
        (static_cast<int64_t>(chunk) * h_local_u4 + 255) / 256, 256));
    hcx_generic_hb_gather_kernel<<<hb_blocks, 256u, 0, cu_stream>>>(a);
    hcx_generic_clear_clr_page_kernel<<<64u, 256u, 0, cu_stream>>>(
        bufs.ar[bufs.rank], bufs.lora[bufs.rank], bufs.hb[bufs.rank], bufs.seq);
    hcx_generic_advance_seq_kernel<<<1u, 32u, 0, cu_stream>>>(bufs.seq);

    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_1hop_ex(generic)");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::hc_detail
