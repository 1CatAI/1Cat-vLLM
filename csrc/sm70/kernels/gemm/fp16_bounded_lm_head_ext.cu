// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Extended Bounded W8A16 HMMA884 LM Head (M = 41..256, v2).
//
// Extends lossless Cauchy-Schwarz certified `BoundedW8A8` target verify argmax
// from M <= 40 up to M <= 256 (`C=8/16` DFlash2-7 M=64/128, `C=16/32` MTP-4
// M=80/160):
//   - BM in {64, 80}, BN = 128, BK = 64 (2x2 warp tiles = 4 MmaAcc8, 64 HMMA
//     per K64 step, zero-bank-conflict swiz32 STS.128 & LDS.128!)
//   - Compact ~29 KiB static SMEM -> 2 CTAs/SM (16-20 warps/SM), lmem == 0.
//   - Zero row padding at M=64, 80, 128, 160, 192, 256.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_common.cuh"

namespace {

constexpr float kNegInfF32 = -3.402823466e38f;

__device__ __forceinline__ int32_t lm_ext_swiz32(int32_t row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

__device__ __forceinline__ uint32_t lm_ext_i8x2_scaled_h2(uint32_t word,
                                                          uint32_t sel,
                                                          half2 sw2) {
  const uint32_t biased = __byte_perm(word, 0x64646464u, sel) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;
  const half2 q_h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                             *reinterpret_cast<const half2*>(&bias_bits));
  const half2 scaled = __hmul2(q_h2, sw2);
  return *reinterpret_cast<const uint32_t*>(&scaled);
}

__device__ __forceinline__ uint4 lm_ext_i8x8_scaled_u4(uint2 w8, half sw_h) {
  const half2 sw2 = __half2half2(sw_h);
  return make_uint4(lm_ext_i8x2_scaled_h2(w8.x, 0x4140u, sw2),
                    lm_ext_i8x2_scaled_h2(w8.x, 0x4342u, sw2),
                    lm_ext_i8x2_scaled_h2(w8.y, 0x4140u, sw2),
                    lm_ext_i8x2_scaled_h2(w8.y, 0x4342u, sw2));
}

__device__ __forceinline__ void lm_ext_update_top2(float cand_u, int32_t row,
                                                   float& best_u,
                                                   int32_t& best_id,
                                                   float& sec_u) {
  if (cand_u > best_u || (cand_u == best_u && row < best_id)) {
    sec_u = best_u;
    best_u = cand_u;
    best_id = row;
  } else if (cand_u > sec_u) {
    sec_u = cand_u;
  }
}

__device__ __forceinline__ void lm_ext_merge_top2_8lanes(float& bu, int32_t& bi,
                                                         float& su) {
#pragma unroll
  for (int mask = 2; mask <= 8; mask <<= 1) {
    const float ob = __shfl_xor_sync(0xFFFFFFFFu, bu, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
    const float os = __shfl_xor_sync(0xFFFFFFFFu, su, mask);
    if (ob > bu || (ob == bu && oi < bi)) {
      su = fmaxf(bu, os);
      bu = ob;
      bi = oi;
    } else {
      su = fmaxf(su, ob);
    }
  }
}

template <int BM>
__global__ __launch_bounds__((BM / 16) * 64, 2)
    void bounded_lm_head_w8a16_hmma_ext_kernel(
        const half* __restrict__ x_fp16, const float* __restrict__ x_l2,
        const int8_t* __restrict__ w_i8, const half* __restrict__ s_g128,
        const float2* __restrict__ ew_row_l2, float* __restrict__ cta_best_u,
        int32_t* __restrict__ cta_best_id, float* __restrict__ cta_sec_u,
        int32_t m_chunk, int32_t n_local, int32_t k, int32_t num_ctas) {
  static_assert(BM == 64 || BM == 80);
  constexpr int kRowWarps = BM / 16;  // 4 or 5
  constexpr int kHalfM = BM / 2;      // 32 or 40

  __shared__ alignas(16) half s_x[2][BM][32];
  __shared__ alignas(16) half s_w[2][128][32];
  __shared__ float s_xl2[BM];
  __shared__ float s_ew[128];
  __shared__ float s_top_u[2][BM];
  __shared__ int32_t s_top_id[2][BM];
  __shared__ float s_top_sec[2][BM];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t cta = static_cast<int32_t>(blockIdx.x);

  const int32_t wn = warp / kRowWarps;  // 0..1 (64 vocab rows/warp)
  const int32_t wm = warp % kRowWarps;  // 0..kRowWarps-1 (16 tokens/warp)
  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t x_row0 = wm * 16 + in_quad;
  const int32_t w_row0 = wn * 64 + quad * 8 + in_quad;

  if (tid < BM) {
    s_xl2[tid] = (tid < m_chunk) ? __ldg(x_l2 + tid) : 0.0f;
    s_top_u[0][tid] = kNegInfF32;
    s_top_id[0][tid] = 0;
    s_top_sec[0][tid] = kNegInfF32;
    s_top_u[1][tid] = kNegInfF32;
    s_top_id[1][tid] = 0;
    s_top_sec[1][tid] = kNegInfF32;
  }
  __syncthreads();

  const int32_t num_k64 = k >> 6;
  const int32_t num_k128 = k >> 7;
  const int32_t k_u4 = k >> 3;
  const int32_t k_w_u2 = k >> 3;

  // X load coordinates (keep only xp0 + k_u4 live -> saves 6 regs).
  const int32_t xr0 = tid >> 3;
  const int32_t xc8 = tid & 7;
  const int32_t x_kh = xc8 >> 2;
  const int32_t x_k8 = xc8 & 3;
  const uint4* xp0 = reinterpret_cast<const uint4*>(x_fp16) +
                     static_cast<size_t>(xr0) * k_u4 + xc8;
  const size_t x_row_step = static_cast<size_t>(kHalfM) * k_u4;

  // W load coordinates (warps 0..7, 4 passes x 8 rows/warp = 128 rows).
  const bool is_w_loader = (tid < 256);
  const int32_t w_kh = warp & 1;
  const int32_t w_c8 = lane & 3;
  const int32_t wr0 = (warp >> 1) * 32 + (lane >> 2);

  const int32_t num_tiles = (n_local + 127) >> 7;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);
  const half z_h = __ushort_as_half(0u);
  const size_t w_step8 = static_cast<size_t>(k_w_u2) * 8u;
  const size_t s_step8 = static_cast<size_t>(num_k128) * 8u;

  for (int32_t tile = cta; tile < num_tiles; tile += num_ctas) {
    const int32_t n_base = tile << 7;
    if (tid < 128) {
      const int32_t row_i = n_base + tid;
      if (row_i < n_local) {
        const float2 ew = __ldg(ew_row_l2 + row_i);
        s_ew[tid] = fmaf(5.2e-4f, ew.y, ew.x * 1.001f);
      } else {
        s_ew[tid] = 0.0f;
      }
    }

    const int32_t gr0 = n_base + wr0;
    const uint2* wp0 = reinterpret_cast<const uint2*>(w_i8) +
                       static_cast<size_t>(gr0) * k_w_u2 + w_kh * 4 + w_c8;
    const half* sp0 = s_g128 + static_cast<size_t>(gr0) * num_k128;

    uint4 x_pf0 = (xr0 < m_chunk) ? __ldg(xp0) : z4;
    uint4 x_pf1 = ((xr0 + kHalfM) < m_chunk) ? __ldg(xp0 + x_row_step) : z4;
    uint2 w_pf0 = (is_w_loader && gr0 < n_local) ? __ldcs(wp0) : z2;
    uint2 w_pf1 =
        (is_w_loader && (gr0 + 8) < n_local) ? __ldcs(wp0 + w_step8) : z2;
    uint2 w_pf2 =
        (is_w_loader && (gr0 + 16) < n_local) ? __ldcs(wp0 + w_step8 * 2u) : z2;
    uint2 w_pf3 =
        (is_w_loader && (gr0 + 24) < n_local) ? __ldcs(wp0 + w_step8 * 3u) : z2;
    half sw_pf0 = (is_w_loader && gr0 < n_local) ? __ldg(sp0) : z_h;
    half sw_pf1 =
        (is_w_loader && (gr0 + 8) < n_local) ? __ldg(sp0 + s_step8) : z_h;
    half sw_pf2 =
        (is_w_loader && (gr0 + 16) < n_local) ? __ldg(sp0 + s_step8 * 2u) : z_h;
    half sw_pf3 =
        (is_w_loader && (gr0 + 24) < n_local) ? __ldg(sp0 + s_step8 * 3u) : z_h;

    onecat::sm70::MmaAcc8 c00, c01, c10, c11;
    c00.zero();
    c01.zero();
    c10.zero();
    c11.zero();

#pragma unroll 1
    for (int32_t ks = 0; ks < num_k64; ++ks) {
      *reinterpret_cast<uint4*>(&s_x[x_kh][xr0][(x_k8 ^ lm_ext_swiz32(xr0)) * 8]) =
          x_pf0;
      *reinterpret_cast<uint4*>(
          &s_x[x_kh][xr0 + kHalfM][(x_k8 ^ lm_ext_swiz32(xr0 + kHalfM)) * 8]) =
          x_pf1;
      if (is_w_loader) {
        const int32_t w_sw0 = lm_ext_swiz32(wr0);
        const int32_t wo_e = (w_c8 ^ w_sw0) * 8;
        const int32_t wo_o = (w_c8 ^ (w_sw0 ^ 2)) * 8;
        *reinterpret_cast<uint4*>(&s_w[w_kh][wr0 + 0][wo_e]) =
            (gr0 < n_local) ? lm_ext_i8x8_scaled_u4(w_pf0, sw_pf0) : z4;
        *reinterpret_cast<uint4*>(&s_w[w_kh][wr0 + 8][wo_o]) =
            ((gr0 + 8) < n_local) ? lm_ext_i8x8_scaled_u4(w_pf1, sw_pf1) : z4;
        *reinterpret_cast<uint4*>(&s_w[w_kh][wr0 + 16][wo_e]) =
            ((gr0 + 16) < n_local) ? lm_ext_i8x8_scaled_u4(w_pf2, sw_pf2) : z4;
        *reinterpret_cast<uint4*>(&s_w[w_kh][wr0 + 24][wo_o]) =
            ((gr0 + 24) < n_local) ? lm_ext_i8x8_scaled_u4(w_pf3, sw_pf3) : z4;
      }
      __syncthreads();

      const int32_t nks = ks + 1;
      if (nks < num_k64) {
        const size_t step8 = static_cast<size_t>(nks) * 8u;
        if (xr0 < m_chunk) x_pf0 = __ldg(xp0 + step8);
        if ((xr0 + kHalfM) < m_chunk) x_pf1 = __ldg(xp0 + x_row_step + step8);
        if (is_w_loader) {
          if (gr0 < n_local) w_pf0 = __ldcs(wp0 + step8);
          if ((gr0 + 8) < n_local) w_pf1 = __ldcs(wp0 + w_step8 + step8);
          if ((gr0 + 16) < n_local) w_pf2 = __ldcs(wp0 + w_step8 * 2u + step8);
          if ((gr0 + 24) < n_local) w_pf3 = __ldcs(wp0 + w_step8 * 3u + step8);
          if ((nks & 1) == 0) {
            const int32_t kb = nks >> 1;
            if (gr0 < n_local) sw_pf0 = __ldg(sp0 + kb);
            if ((gr0 + 8) < n_local) sw_pf1 = __ldg(sp0 + s_step8 + kb);
            if ((gr0 + 16) < n_local) sw_pf2 = __ldg(sp0 + s_step8 * 2u + kb);
            if ((gr0 + 24) < n_local) sw_pf3 = __ldg(sp0 + s_step8 * 3u + kb);
          }
        }
      }

      const int32_t sx0 = lm_ext_swiz32(x_row0);
      const int32_t sw_m = lm_ext_swiz32(w_row0);
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
#pragma unroll
        for (int32_t k8 = 0; k8 < 4; ++k8) {
          const uint4 bv0 = *reinterpret_cast<const uint4*>(
              &s_w[h][w_row0][(k8 ^ sw_m) * 8]);
          const uint4 bv1 = *reinterpret_cast<const uint4*>(
              &s_w[h][w_row0 + 32][(k8 ^ sw_m) * 8]);
          const uint4 av0 = *reinterpret_cast<const uint4*>(
              &s_x[h][x_row0][(k8 ^ sx0) * 8]);
          const uint4 av1 = *reinterpret_cast<const uint4*>(
              &s_x[h][x_row0 + 8][(k8 ^ (sx0 ^ 2)) * 8]);
          c00.mma(av0.x, av0.y, bv0.x, bv0.y);
          c01.mma(av0.x, av0.y, bv1.x, bv1.y);
          c10.mma(av1.x, av1.y, bv0.x, bv0.y);
          c11.mma(av1.x, av1.y, bv1.x, bv1.y);
          c00.mma(av0.z, av0.w, bv0.z, bv0.w);
          c01.mma(av0.z, av0.w, bv1.z, bv1.w);
          c10.mma(av1.z, av1.w, bv0.z, bv0.w);
          c11.mma(av1.z, av1.w, bv1.z, bv1.w);
        }
      }

      if (nks < num_k64) {
        __syncthreads();
      }
    }

    // Reduce this 128-col tile's top-2 per token directly into s_top_*[wn][r].
    const int32_t r_e0 = wm * 16 + ((lane & 16) >> 2) + (lane & 1);
    const int32_t c_a = wn * 64 + quad * 8 + (lane & 2);
    auto reduce_row = [&](int32_t r_tok, float a0, float a1, float a4, float a5,
                          float b0, float b1, float b4, float b5) {
      float bu = kNegInfF32, su = kNegInfF32;
      int32_t bi = 0;
      if (r_tok < m_chunk) {
        const float xl2 = s_xl2[r_tok];
        const int32_t ra = n_base + c_a;
        const int32_t rb = ra + 32;
        if (ra + 0 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 0], xl2, a0), ra + 0, bu, bi, su);
        if (ra + 1 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 1], xl2, a1), ra + 1, bu, bi, su);
        if (ra + 4 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 4], xl2, a4), ra + 4, bu, bi, su);
        if (ra + 5 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 5], xl2, a5), ra + 5, bu, bi, su);
        if (rb + 0 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 32], xl2, b0), rb + 0, bu, bi, su);
        if (rb + 1 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 33], xl2, b1), rb + 1, bu, bi, su);
        if (rb + 4 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 36], xl2, b4), rb + 4, bu, bi, su);
        if (rb + 5 < n_local)
          lm_ext_update_top2(fmaf(s_ew[c_a + 37], xl2, b5), rb + 5, bu, bi, su);
      }
      lm_ext_merge_top2_8lanes(bu, bi, su);
      if ((lane & 14) == 0 && r_tok < m_chunk) {
        float prev_b = s_top_u[wn][r_tok];
        int32_t prev_i = s_top_id[wn][r_tok];
        float prev_s = s_top_sec[wn][r_tok];
        if (bu > prev_b || (bu == prev_b && bi < prev_i)) {
          prev_s = fmaxf(prev_b, su);
          prev_b = bu;
          prev_i = bi;
        } else {
          prev_s = fmaxf(prev_s, bu);
        }
        s_top_u[wn][r_tok] = prev_b;
        s_top_id[wn][r_tok] = prev_i;
        s_top_sec[wn][r_tok] = prev_s;
      }
    };
    reduce_row(r_e0, c00.v0, c00.v1, c00.v4, c00.v5, c01.v0, c01.v1, c01.v4,
               c01.v5);
    reduce_row(r_e0 + 2, c00.v2, c00.v3, c00.v6, c00.v7, c01.v2, c01.v3, c01.v6,
               c01.v7);
    reduce_row(r_e0 + 8, c10.v0, c10.v1, c10.v4, c10.v5, c11.v0, c11.v1, c11.v4,
               c11.v5);
    reduce_row(r_e0 + 10, c10.v2, c10.v3, c10.v6, c10.v7, c11.v2, c11.v3,
               c11.v6, c11.v7);
    __syncthreads();
  }

  if (tid < m_chunk) {
    float b0 = s_top_u[0][tid];
    int32_t i0 = s_top_id[0][tid];
    float s0 = s_top_sec[0][tid];
    const float b1 = s_top_u[1][tid];
    const int32_t i1 = s_top_id[1][tid];
    const float s1 = s_top_sec[1][tid];
    if (b1 > b0 || (b1 == b0 && i1 < i0)) {
      s0 = fmaxf(b0, s1);
      b0 = b1;
      i0 = i1;
    } else {
      s0 = fmaxf(s0, b1);
    }
    const size_t out_off = static_cast<size_t>(tid) * num_ctas + cta;
    cta_best_u[out_off] = b0;
    cta_best_id[out_off] = i0;
    cta_sec_u[out_off] = s0;
  }
}

}  // namespace

namespace onecat::sm70::fp16_detail {

OnecatStatus launch_bounded_lm_head_w8a16_ext(
    const half* x_fp16, const float* x_l2, const int8_t* w_i8,
    const half* s_g128, const float2* ew_row_l2, float* cta_best_u,
    int32_t* cta_best_id, float* cta_sec_u, int32_t m, int32_t n_local,
    int32_t k, int32_t num_ctas, cudaStream_t cu_stream) {
  const bool use_bm80 = (m > 64 && m <= 80) || (m > 128 && m <= 160);
  const int32_t step = use_bm80 ? 80 : 64;
  for (int32_t m_off = 0; m_off < m; m_off += step) {
    const int32_t cur = ((m - m_off) > step) ? step : (m - m_off);
    const half* x_sub = x_fp16 + static_cast<size_t>(m_off) * k;
    const float* xl2_sub = x_l2 + m_off;
    const size_t cta_off = static_cast<size_t>(m_off) * num_ctas;
    if (use_bm80) {
      bounded_lm_head_w8a16_hmma_ext_kernel<80>
          <<<num_ctas, 320, 0, cu_stream>>>(
              x_sub, xl2_sub, w_i8, s_g128, ew_row_l2, cta_best_u + cta_off,
              cta_best_id + cta_off, cta_sec_u + cta_off, cur, n_local, k,
              num_ctas);
    } else {
      bounded_lm_head_w8a16_hmma_ext_kernel<64>
          <<<num_ctas, 256, 0, cu_stream>>>(
              x_sub, xl2_sub, w_i8, s_g128, ew_row_l2, cta_best_u + cta_off,
              cta_best_id + cta_off, cta_sec_u + cta_off, cur, n_local, k,
              num_ctas);
    }
    OnecatStatus st = onecat::sm70::check_kernel_launch(
        "bounded_lm_head_w8a16_hmma_ext_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::fp16_detail
