// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Shared NVFP4 QPN2 / VEC4 Device Helpers (SM70).
// Built on canonical `sm70_weight_loaders.cuh` (`wload::mma_k16_nvfp4_qpn2`,
// `wload::decode_fp8_scale_pair_pow7`).
// VEC4 W2 packs 2 FP8 scales (`uint16_t`) per K-pair -> exact E*N*G byte size
// supporting ALL `(I % 32) == 0` (Qwen4 I=128 AND Flash-Next I=160!).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include "../common/sm70_weight_loaders.cuh"
#include "skinny_moe_w2_ws.cuh"

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::e2m1_to_f32;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::moe_gated_act_f32;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;

__device__ __forceinline__ float nvfp4_softcap_swiglu_f32(float g, float u,
                                                          float gate_cap,
                                                          float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * sigmoid_f32(g) * uf;
}
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using onecat::sm70::wload::decode_fp8_scale_pair_pow7;
using onecat::sm70::wload::mma_k16_nvfp4_qpn2;

__device__ __forceinline__ uint32_t nvfp4_pack_qpn2_word(uint32_t w) {
  return (w & 0x0000000Fu) | ((w & 0x00000F00u) >> 4) |
         ((w & 0x000F0000u) >> 8) | ((w & 0x0F000000u) >> 12) |
         ((w & 0x000000F0u) << 12) | ((w & 0x0000F000u) << 8) |
         ((w & 0x00F00000u) << 4) | (w & 0xF0000000u);
}

__device__ __forceinline__ uint2 nvfp4_load_u2_safe(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return *reinterpret_cast<const uint2*>(p);
  }
  const uint32_t lo = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                      (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  const uint32_t hi = uint32_t(p[4]) | (uint32_t(p[5]) << 8) |
                      (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24);
  return make_uint2(lo, hi);
}

__device__ __forceinline__ float nvfp4_load_gscale(const float* gs, int e,
                                                   float fallback) {
  return (gs != nullptr) ? __ldg(gs + e) : fallback;
}

__device__ __forceinline__ float nvfp4_load_expert_scale(const float* es,
                                                         int e) {
  return (es != nullptr) ? __ldg(es + e) : 1.0f;
}

__device__ __forceinline__ float nvfp4_shared_gate(const half* logits,
                                                   int tok) {
  return logits
             ? __fdividef(1.0f, 1.0f + __expf(-__half2float(__ldg(logits + tok))))
             : 1.0f;
}

__device__ __forceinline__ float nvfp4_dot16_raw_f32(uint2 raw8, uint4 a01,
                                                     uint4 a23) {
  float s = 0.0f;
  auto step = [&](unsigned u, uint32_t w, int sh) {
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
    s = fmaf(f.y, e2m1_to_f32(w >> (sh + 4)),
             fmaf(f.x, e2m1_to_f32(w >> sh), s));
  };
  step(a01.x, raw8.x, 0);
  step(a01.y, raw8.x, 8);
  step(a01.z, raw8.x, 16);
  step(a01.w, raw8.x, 24);
  step(a23.x, raw8.y, 0);
  step(a23.y, raw8.y, 8);
  step(a23.z, raw8.y, 16);
  step(a23.w, raw8.y, 24);
  return s;
}

template <int TOPK_STATIC>
__device__ __forceinline__ int nvfp4_tok_from_slot(int slot, int top_k) {
  if constexpr (TOPK_STATIC == 8) {
    return slot >> 3;
  } else if constexpr (TOPK_STATIC == 10) {
    return slot / 10;
  } else {
    return slot / top_k;
  }
}

struct Nvfp4W13Smem {
  alignas(16) float cs[8][256];  // 8,192 B -> 4 CTAs/SM in 32 KiB SMEM
};

__device__ __forceinline__ void nvfp4_w13_flush_half_rows(
    float (&cs)[8][256], const float cg[8], const float cu[8], bool write_lanes,
    int warp, int lane, int tid, int c0_swz, int c4_swz, int tile_col,
    int inter_size, const int* __restrict__ perm, int slot_base, int row_off,
    int rows_cur, float ep_scale, float swiglu_limit, int32_t activation,
    half* __restrict__ inter_slots, float gate_softcap = 0.0f,
    float up_softcap = 0.0f) {
  if (write_lanes) {
    const int r0 = lane & 1, r2 = r0 + 2;
    auto st2 = [&](int off, float a, float b) {
      *reinterpret_cast<float2*>(&cs[warp][off]) = make_float2(a, b);
    };
    st2(r0 * 32 + c0_swz, cg[0], cg[1]);
    st2(r0 * 32 + c4_swz, cg[4], cg[5]);
    st2(r2 * 32 + c0_swz, cg[2], cg[3]);
    st2(r2 * 32 + c4_swz, cg[6], cg[7]);
    st2(128 + r0 * 32 + c0_swz, cu[0], cu[1]);
    st2(128 + r0 * 32 + c4_swz, cu[4], cu[5]);
    st2(128 + r2 * 32 + c0_swz, cu[2], cu[3]);
    st2(128 + r2 * 32 + c4_swz, cu[6], cu[7]);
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
    float gf = vg * ep_scale, uf = vu * ep_scale;
    float y;
    if (gate_softcap > 0.0f || up_softcap > 0.0f) {
      y = nvfp4_softcap_swiglu_f32(gf, uf, gate_softcap, up_softcap);
    } else {
      apply_swiglu_limit(gf, uf, swiglu_limit);
      y = moe_gated_act_f32(gf, uf, activation);
    }
    inter_slots[static_cast<size_t>(out_slot) * inter_size + tile_col + lane] =
        __float2half_rn(y);
  }
}

__device__ __forceinline__ void nvfp4_w13_flush_8rows(
    float (&cs)[8][256], const float cg[8], const float cu[8], int warp,
    int lane, int tid, int c0_swz, int c4_swz, int tile_col, int inter_size,
    const int* __restrict__ perm, int slot_base, int rows_cur, float ep_scale,
    float swiglu_limit, int32_t activation, half* __restrict__ inter_slots,
    float gate_softcap = 0.0f, float up_softcap = 0.0f) {
  nvfp4_w13_flush_half_rows(cs, cg, cu, lane < 16, warp, lane, tid, c0_swz,
                            c4_swz, tile_col, inter_size, perm, slot_base, 0,
                            rows_cur, ep_scale, swiglu_limit, activation,
                            inter_slots, gate_softcap, up_softcap);
  if (rows_cur > 4) {
    __syncthreads();
    nvfp4_w13_flush_half_rows(cs, cg, cu, lane >= 16, warp, lane, tid, c0_swz,
                              c4_swz, tile_col, inter_size, perm, slot_base, 4,
                              rows_cur, ep_scale, swiglu_limit, activation,
                              inter_slots, gate_softcap, up_softcap);
  }
}

// Shared W13 K-loop for both skinny generic (Step=8, start=warp, CacheL1=false)
// and BM64 prefill (Step=1, start=0, CacheL1=true).
template <bool Vec4, int Step, bool CacheL1>
__device__ __forceinline__ void nvfp4_w13_kloop(
    float cg[8], float cu[8], const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales, const half* __restrict__ x_row, int e,
    int tile, int half_tiles, int G, int start, int lane) {
  if constexpr (Vec4) {
    const size_t tb = static_cast<size_t>(e) * half_tiles + tile;
    const uint4* cb =
        reinterpret_cast<const uint4*>(qcodes) + tb * G * 32u + lane;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(qscales) +
                         tb * (G >> 1) * 32u + lane;
    for (int gp = start; gp < (G >> 1); gp += Step) {
      const int g = gp << 1;
      const uint4 q0 = CacheL1 ? __ldg(cb + static_cast<size_t>(g) * 32u)
                               : __ldcs(cb + static_cast<size_t>(g) * 32u);
      const uint4 q1 = CacheL1 ? __ldg(cb + static_cast<size_t>(g + 1) * 32u)
                               : __ldcs(cb + static_cast<size_t>(g + 1) * 32u);
      const uint32_t s4 = CacheL1 ? __ldg(sb + static_cast<size_t>(gp) * 32u)
                                  : __ldcs(sb + static_cast<size_t>(gp) * 32u);
      half2 scg0, scu0, scg1, scu1;
      decode_fp8_scale_pair_pow7(s4, 0, scg0, scu0);
      decode_fp8_scale_pair_pow7(s4, 1, scg1, scu1);
      const uint4 ae0 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
      const uint4 ae1 =
          __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      mma_k16_nvfp4_qpn2(cg, q0.x, q0.y, scg0, ae0, ae1);
      mma_k16_nvfp4_qpn2(cu, q0.z, q0.w, scu0, ae0, ae1);
      const uint4 ao0 =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g + 1) * 16));
      const uint4 ao1 =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g + 1) * 16 + 8));
      mma_k16_nvfp4_qpn2(cg, q1.x, q1.y, scg1, ao0, ao1);
      mma_k16_nvfp4_qpn2(cu, q1.z, q1.w, scu1, ao0, ao1);
    }
  } else {
    const size_t eb = static_cast<size_t>(e) * (half_tiles * 2);
    const uint2* cbg =
        reinterpret_cast<const uint2*>(qcodes) + (eb + tile) * G * 32u + lane;
    const uint2* cbu = reinterpret_cast<const uint2*>(qcodes) +
                       (eb + tile + half_tiles) * G * 32u + lane;
    const uint8_t* sbg = qscales + (eb + tile) * G * 32u + lane;
    const uint8_t* sbu = qscales + (eb + tile + half_tiles) * G * 32u + lane;
    for (int g = start; g < G; g += Step) {
      const uint2 qg = CacheL1 ? __ldg(cbg + static_cast<size_t>(g) * 32u)
                               : __ldcs(cbg + static_cast<size_t>(g) * 32u);
      const uint2 qu = CacheL1 ? __ldg(cbu + static_cast<size_t>(g) * 32u)
                               : __ldcs(cbu + static_cast<size_t>(g) * 32u);
      const half2 scg =
          fp8_e4m3_to_half2_pow7_dup(__ldg(sbg + static_cast<size_t>(g) * 32u));
      const half2 scu =
          fp8_e4m3_to_half2_pow7_dup(__ldg(sbu + static_cast<size_t>(g) * 32u));
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
      const uint4 a23 =
          __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));
      mma_k16_nvfp4_qpn2(cg, qg.x, qg.y, scg, a01, a23);
      mma_k16_nvfp4_qpn2(cu, qu.x, qu.y, scu, a01, a23);
    }
  }
}

// Double-buffered W2 K-loop for both VEC4 (uint16_t scale pair per K-pair,
// supports ALL I%32==0!) and QPN2. Supports 1-row-group (8 rows) AND 2-row-group
// (16 rows) register weight reuse.
template <bool Vec4, bool TwoRowGroups>
__device__ __forceinline__ void nvfp4_w2_kloop(
    float c0[8], float c1[8], const uint8_t* __restrict__ qcodes,
    const uint8_t* __restrict__ qscales, const uint4* xr0, const uint4* xr1,
    int e, int tile, int n_tiles, int G, int lane, bool cache_l1) {
  if constexpr (Vec4) {
    const int G2 = G >> 1;
    const size_t base_off =
        (static_cast<size_t>(e) * n_tiles + tile) * G2 * 32u + lane;
    const uint4* cb = reinterpret_cast<const uint4*>(qcodes) + base_off;
    const uint16_t* sb = reinterpret_cast<const uint16_t*>(qscales) + base_off;
    uint4 q_cur = cache_l1 ? __ldg(cb) : __ldcs(cb);
    uint16_t s_cur = cache_l1 ? __ldg(sb) : __ldcs(sb);
    for (int gp = 0; gp < G2; ++gp) {
      uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_nxt = 0u;
      if (gp + 1 < G2) {
        const size_t noff = static_cast<size_t>(gp + 1) * 32u;
        q_nxt = cache_l1 ? __ldg(cb + noff) : __ldcs(cb + noff);
        s_nxt = cache_l1 ? __ldg(sb + noff) : __ldcs(sb + noff);
      }
      half2 sc0, sc1;
      decode_fp8_scale_pair_pow7(static_cast<uint32_t>(s_cur), 0, sc0, sc1);
      const int g = gp << 1;
      if constexpr (TwoRowGroups) {
        auto dual_k16 = [&](uint32_t qx, uint32_t qy, half2 sc, uint4 a0,
                            uint4 a1, uint4 b0, uint4 b1) {
          half2 h0, h1, h2, h3;
          onecat::sm70::wload::dequant_nvfp4_qpn2_x8(qx, sc, h0, h1, h2, h3);
          const uint32_t p0 = onecat::sm70::wload::h2_bits(h0);
          const uint32_t p1 = onecat::sm70::wload::h2_bits(h1);
          const uint32_t p2 = onecat::sm70::wload::h2_bits(h2);
          const uint32_t p3 = onecat::sm70::wload::h2_bits(h3);
          onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.x, a0.y, p0, p1);
          onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.z, a0.w, p2, p3);
          onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.x, b0.y, p0, p1);
          onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.z, b0.w, p2, p3);
          onecat::sm70::wload::dequant_nvfp4_qpn2_x8(qy, sc, h0, h1, h2, h3);
          const uint32_t u0 = onecat::sm70::wload::h2_bits(h0);
          const uint32_t u1 = onecat::sm70::wload::h2_bits(h1);
          const uint32_t u2 = onecat::sm70::wload::h2_bits(h2);
          const uint32_t u3 = onecat::sm70::wload::h2_bits(h3);
          onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.x, a1.y, u0, u1);
          onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.z, a1.w, u2, u3);
          onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.x, b1.y, u0, u1);
          onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.z, b1.w, u2, u3);
        };
        dual_k16(q_cur.x, q_cur.y, sc0, __ldg(xr0 + g * 2),
                 __ldg(xr0 + g * 2 + 1), __ldg(xr1 + g * 2),
                 __ldg(xr1 + g * 2 + 1));
        dual_k16(q_cur.z, q_cur.w, sc1, __ldg(xr0 + (g + 1) * 2),
                 __ldg(xr0 + (g + 1) * 2 + 1), __ldg(xr1 + (g + 1) * 2),
                 __ldg(xr1 + (g + 1) * 2 + 1));
      } else {
        mma_k16_nvfp4_qpn2(c0, q_cur.x, q_cur.y, sc0, __ldg(xr0 + g * 2),
                           __ldg(xr0 + g * 2 + 1));
        mma_k16_nvfp4_qpn2(c0, q_cur.z, q_cur.w, sc1, __ldg(xr0 + (g + 1) * 2),
                           __ldg(xr0 + (g + 1) * 2 + 1));
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  } else {
    const size_t base_off =
        (static_cast<size_t>(e) * n_tiles + tile) * G * 32u + lane;
    const uint2* cb = reinterpret_cast<const uint2*>(qcodes) + base_off;
    const uint8_t* sb = qscales + base_off;
    uint2 q_cur = cache_l1 ? __ldg(cb) : __ldcs(cb);
    uint8_t s_cur = cache_l1 ? __ldg(sb) : __ldcs(sb);
    for (int g = 0; g < G; ++g) {
      uint2 q_nxt = make_uint2(0u, 0u);
      uint8_t s_nxt = 0u;
      if (g + 1 < G) {
        const size_t noff = static_cast<size_t>(g + 1) * 32u;
        q_nxt = cache_l1 ? __ldg(cb + noff) : __ldcs(cb + noff);
        s_nxt = cache_l1 ? __ldg(sb + noff) : __ldcs(sb + noff);
      }
      const half2 sc = fp8_e4m3_to_half2_pow7_dup(s_cur);
      if constexpr (TwoRowGroups) {
        const uint4 a0 = __ldg(xr0 + g * 2);
        const uint4 a1 = __ldg(xr0 + g * 2 + 1);
        const uint4 b0 = __ldg(xr1 + g * 2);
        const uint4 b1 = __ldg(xr1 + g * 2 + 1);
        half2 h0, h1, h2, h3;
        onecat::sm70::wload::dequant_nvfp4_qpn2_x8(q_cur.x, sc, h0, h1, h2, h3);
        const uint32_t p0 = onecat::sm70::wload::h2_bits(h0);
        const uint32_t p1 = onecat::sm70::wload::h2_bits(h1);
        const uint32_t p2 = onecat::sm70::wload::h2_bits(h2);
        const uint32_t p3 = onecat::sm70::wload::h2_bits(h3);
        onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.x, a0.y, p0, p1);
        onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.z, a0.w, p2, p3);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.x, b0.y, p0, p1);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.z, b0.w, p2, p3);
        onecat::sm70::wload::dequant_nvfp4_qpn2_x8(q_cur.y, sc, h0, h1, h2, h3);
        const uint32_t u0 = onecat::sm70::wload::h2_bits(h0);
        const uint32_t u1 = onecat::sm70::wload::h2_bits(h1);
        const uint32_t u2 = onecat::sm70::wload::h2_bits(h2);
        const uint32_t u3 = onecat::sm70::wload::h2_bits(h3);
        onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.x, a1.y, u0, u1);
        onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.z, a1.w, u2, u3);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.x, b1.y, u0, u1);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.z, b1.w, u2, u3);
      } else {
        mma_k16_nvfp4_qpn2(c0, q_cur.x, q_cur.y, sc, __ldg(xr0 + g * 2),
                           __ldg(xr0 + g * 2 + 1));
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }
}

__device__ __forceinline__ void nvfp4_w2_store_hmma(half (&s_y)[4][8][32],
                                                    const float c[8],
                                                    float ep_sc, int warp,
                                                    int lane, int qp,
                                                    int rows) {
  const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1), row2 = row0 | 2;
  const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
  if (row0 < rows) {
    *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
        __floats2half2_rn(c[0] * ep_sc, c[1] * ep_sc);
    *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
        __floats2half2_rn(c[4] * ep_sc, c[5] * ep_sc);
  }
  if (row2 < rows) {
    *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
        __floats2half2_rn(c[2] * ep_sc, c[3] * ep_sc);
    *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
        __floats2half2_rn(c[6] * ep_sc, c[7] * ep_sc);
  }
  __syncwarp();
}

OnecatStatus launch_skinny_nvfp4_w13_ex(const OnecatMoeSkinnyNvfp4W13Desc* d,
                                        int32_t activation,
                                        OnecatStream stream,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f);

OnecatStatus launch_moe_nvfp4_prefill(const OnecatMoeNvfp4GroupedDesc* d,
                                      int dev_id, cudaStream_t cs,
                                      float gate_softcap = 0.0f,
                                      float up_softcap = 0.0f);

OnecatStatus launch_moe_nvfp4_grouped_softcap(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream);

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat
