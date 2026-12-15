// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Native NVFP4 MoE Prepack & Single-Pass W13 Kernels (SM70).
// Covers:
//   - QPN2 & VEC4-interleaved prepack (`onecat_moe_nvfp4_qpn_prepack`), with
//     `uint16_t` K-pair scales on W2 supporting ALL `(I % 32) == 0`
//     (Qwen4-35B `H=2048, I=128, K=8` AND Flash-Next 123B `H=2560, I=160, K=10`).
//   - High-ILP double-buffered W13 + SwiGLU for `M = 1..512`:
//     * `M <= 8` (`C=1`): 3-CTA/SM single-pass 8-row `__ldcs` prefetched
//     * `9 <= M <= 128` (`C=2..16`): 3-CTA/SM pipelined 8-row loop with
//       double-buffered software prefetch (ZERO occupancy drop on `cnt <= 8`!)
//     * `129 <= M <= 512` (`C=32, 64`): pipelined 16-row weight-reuse loop
//       with double-buffered software prefetch AND fast `cnt <= 8` path.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "skinny_moe_nvfp4_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::nvfp4_moe_detail::decode_fp8_scale_pair_pow7;
using onecat::sm70::nvfp4_moe_detail::mma_k16_nvfp4_qpn2;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_u2_safe;
using onecat::sm70::nvfp4_moe_detail::nvfp4_pack_qpn2_word;
using onecat::sm70::nvfp4_moe_detail::nvfp4_tok_from_slot;
using onecat::sm70::nvfp4_moe_detail::nvfp4_w13_flush_8rows;
using onecat::sm70::nvfp4_moe_detail::nvfp4_w13_kloop;
using onecat::sm70::nvfp4_moe_detail::Nvfp4W13Smem;
using onecat::sm70::nvfp4_moe_detail::qpn2_col_from_lane;

// ============================================================================
// 1. NVFP4 MoE Prepack Kernels (RAW -> QPN2 or VEC4-Interleaved QPN2)
// ============================================================================

__global__ __launch_bounds__(256, 4) void moe_nvfp4_prepack_qpn2_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales, int E, int N, int K) {
  const int n_tiles = N >> 5, G = K >> 4;
  const size_t total = static_cast<size_t>(E) * n_tiles * G * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t t0 = idx >> 5, t1 = t0 / static_cast<size_t>(G);
    const int g = static_cast<int>(t0 % static_cast<size_t>(G));
    const int tile = static_cast<int>(t1 % static_cast<size_t>(n_tiles));
    const int e = static_cast<int>(t1 / static_cast<size_t>(n_tiles));
    const size_t off =
        (static_cast<size_t>(e) * N + tile * 32 + qpn2_col_from_lane(lane)) *
            G +
        g;
    const uint2 r8 = nvfp4_load_u2_safe(raw_codes + off * 8u);
    dst_codes[idx] =
        make_uint2(nvfp4_pack_qpn2_word(r8.x), nvfp4_pack_qpn2_word(r8.y));
    dst_scales[idx] = __ldg(raw_scales + off);
  }
}

__global__ __launch_bounds__(256, 4) void moe_nvfp4_prepack_vec4_w13_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint4* __restrict__ dst_codes,
    uint32_t* __restrict__ dst_scales, int E, int N_half, int K) {
  const int half_tiles = N_half >> 5, G = K >> 4, N_full = N_half * 2;
  const size_t total = static_cast<size_t>(E) * half_tiles * G * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t t0 = idx >> 5, t1 = t0 / static_cast<size_t>(G);
    const int g = static_cast<int>(t0 % static_cast<size_t>(G));
    const int tile = static_cast<int>(t1 % static_cast<size_t>(half_tiles));
    const int e = static_cast<int>(t1 / static_cast<size_t>(half_tiles));
    const int rg_row = tile * 32 + qpn2_col_from_lane(lane);
    const size_t og = (static_cast<size_t>(e) * N_full + rg_row) * G + g;
    const size_t ou =
        (static_cast<size_t>(e) * N_full + N_half + rg_row) * G + g;
    const uint2 rg = nvfp4_load_u2_safe(raw_codes + og * 8u);
    const uint2 ru = nvfp4_load_u2_safe(raw_codes + ou * 8u);
    dst_codes[idx] = make_uint4(
        nvfp4_pack_qpn2_word(rg.x), nvfp4_pack_qpn2_word(rg.y),
        nvfp4_pack_qpn2_word(ru.x), nvfp4_pack_qpn2_word(ru.y));
    if ((g & 1) == 0) {
      const size_t si =
          (((static_cast<size_t>(e) * half_tiles + tile) * (G >> 1)) +
           (g >> 1)) *
              32u +
          lane;
      dst_scales[si] =
          static_cast<uint32_t>(__ldg(raw_scales + og)) |
          (static_cast<uint32_t>(__ldg(raw_scales + ou)) << 8) |
          (static_cast<uint32_t>(__ldg(raw_scales + og + 1u)) << 16) |
          (static_cast<uint32_t>(__ldg(raw_scales + ou + 1u)) << 24);
    }
  }
}

// VEC4 W2 prepack: packs 2 K-groups (32 cols) into 1 uint4 code + 1 uint16_t
// scale pair -> exact E * N * (K/16) scale bytes for ALL (K % 32) == 0!
__global__ __launch_bounds__(256, 4) void moe_nvfp4_prepack_vec4_w2_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint4* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales, int E, int N, int K) {
  const int n_tiles = N >> 5, G = K >> 4, G2 = G >> 1;
  const size_t total = static_cast<size_t>(E) * n_tiles * G2 * 32u;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t t0 = idx >> 5, t1 = t0 / static_cast<size_t>(G2);
    const int gp = static_cast<int>(t0 % static_cast<size_t>(G2));
    const int tile = static_cast<int>(t1 % static_cast<size_t>(n_tiles));
    const int e = static_cast<int>(t1 / static_cast<size_t>(n_tiles));
    const size_t o0 =
        (static_cast<size_t>(e) * N + tile * 32 + qpn2_col_from_lane(lane)) *
            G +
        (gp << 1);
    const uint2 r0 = nvfp4_load_u2_safe(raw_codes + o0 * 8u);
    const uint2 r1 = nvfp4_load_u2_safe(raw_codes + (o0 + 1u) * 8u);
    dst_codes[idx] = make_uint4(
        nvfp4_pack_qpn2_word(r0.x), nvfp4_pack_qpn2_word(r0.y),
        nvfp4_pack_qpn2_word(r1.x), nvfp4_pack_qpn2_word(r1.y));
    dst_scales[idx] =
        static_cast<uint16_t>(__ldg(raw_scales + o0)) |
        (static_cast<uint16_t>(__ldg(raw_scales + o0 + 1u)) << 8);
  }
}

// ============================================================================
// 2. High-ILP Double-Buffered Skinny W13 + SwiGLU (M=1..512, Qwen4 + Flash-Next)
// ============================================================================

// Mode 0 (SingleChunk8): M <= 8, 1 pass of <=8 rows, __ldcs, MIN_BLOCKS=3
// Mode 1 (Pipe8)       : 9 <= M <= 128, double-buffered 8-row loop, MIN_BLOCKS=3
//                        (>90% experts have cnt <= 8 -> ZERO occupancy drop!)
// Mode 2 (Reuse16)     : 129 <= M <= 512, double-buffered 16-row weight reuse
//                        + fast cnt <= 8 path, MIN_BLOCKS=2
template <int MIN_BLOCKS, int MODE, int K_ITERS, int TOPK_STATIC>
__global__ __launch_bounds__(256, MIN_BLOCKS)
void skinny_moe_nvfp4_w13_vec4_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ inter_slots,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int H, int N_half, int top_k,
    float swiglu_limit, int32_t activation, int z_shift, float gate_softcap,
    float up_softcap) {
  __shared__ Nvfp4W13Smem smem;
  const int by = static_cast<int>(blockIdx.y);
  const int grp = by >> z_shift;
  const int z = by & ((1 << z_shift) - 1);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  if constexpr (MODE == 1) {
    if ((z << 3) >= cnt) return;
  } else if constexpr (MODE == 2) {
    if ((z << 4) >= cnt) return;
  }
  const int e = __ldg(gids + grp);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = (K_ITERS > 0) ? (K_ITERS * 16) : (H >> 4);
  const int iters = (K_ITERS > 0) ? K_ITERS : (G >> 4);
  const size_t tb = static_cast<size_t>(e) * (N_half >> 5) + blockIdx.x;
  const uint4* cb_v4 =
      reinterpret_cast<const uint4*>(qcodes) +
      (tb * static_cast<size_t>(G) + static_cast<size_t>(warp) * iters * 2u) *
          32u +
      lane;
  const uint32_t* sb_v4 =
      reinterpret_cast<const uint32_t*>(qscales) +
      (tb * static_cast<size_t>(G >> 1) + static_cast<size_t>(warp) * iters) *
          32u +
      lane;
  const int warp_k_off = warp * (iters * 32);

  auto flush_cur = [&](const float cg[8], const float cu[8], int slot_base,
                       int rows) {
    const int qp = (lane >> 2) & 3;
    const int swz = (lane & 1) << 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f;
    nvfp4_w13_flush_8rows(smem.cs, cg, cu, warp, lane, tid, col0 ^ swz,
                          (col0 + 4) ^ swz, static_cast<int>(blockIdx.x) * 32,
                          N_half, perm, slot_base, rows, ep_sc, swiglu_limit,
                          activation, inter_slots, gate_softcap, up_softcap);
  };

  if constexpr (MODE == 0) {
    const int si = (lane < cnt) ? __ldg(perm + beg + lane) : 0;
    const int sl = (r < cnt) ? __shfl_sync(0xFFFFFFFFu, si, r)
                             : __shfl_sync(0xFFFFFFFFu, si, 0);
    const int tok = nvfp4_tok_from_slot<TOPK_STATIC>(sl, top_k);
    const uint4* xr4 = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(tok) * H + warp_k_off);
    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 q0_cur = __ldcs(cb_v4);
    uint4 q1_cur = __ldcs(cb_v4 + 32);
    uint32_t s4_cur = __ldcs(sb_v4);
#pragma unroll
    for (int it = 0; it < iters; ++it) {
      uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
      uint32_t s4_nxt = 0u;
      if (it + 1 < iters) {
        q0_nxt = __ldcs(cb_v4 + (2 * it + 2) * 32);
        q1_nxt = __ldcs(cb_v4 + (2 * it + 3) * 32);
        s4_nxt = __ldcs(sb_v4 + (it + 1) * 32);
      }
      half2 scg0, scu0, scg1, scu1;
      decode_fp8_scale_pair_pow7(s4_cur, 0, scg0, scu0);
      decode_fp8_scale_pair_pow7(s4_cur, 1, scg1, scu1);
      const uint4 ae0 = __ldg(xr4 + it * 4 + 0);
      const uint4 ae1 = __ldg(xr4 + it * 4 + 1);
      mma_k16_nvfp4_qpn2(cg, q0_cur.x, q0_cur.y, scg0, ae0, ae1);
      mma_k16_nvfp4_qpn2(cu, q0_cur.z, q0_cur.w, scu0, ae0, ae1);
      const uint4 ao0 = __ldg(xr4 + it * 4 + 2);
      const uint4 ao1 = __ldg(xr4 + it * 4 + 3);
      mma_k16_nvfp4_qpn2(cg, q1_cur.x, q1_cur.y, scg1, ao0, ao1);
      mma_k16_nvfp4_qpn2(cu, q1_cur.z, q1_cur.w, scu1, ao0, ao1);
      q0_cur = q0_nxt;
      q1_cur = q1_nxt;
      s4_cur = s4_nxt;
    }
    flush_cur(cg, cu, beg, cnt);
    return;
  } else if constexpr (MODE == 1) {
    const bool reuse_l1 = (cnt > 8);
    const int step_rows = 8 << z_shift;
    for (int base = z << 3; base < cnt; base += step_rows) {
      if (base >= step_rows) __syncthreads();
      const int rows = min(8, cnt - base);
      const int si = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
      const int sl = (r < rows) ? __shfl_sync(0xFFFFFFFFu, si, r)
                                : __shfl_sync(0xFFFFFFFFu, si, 0);
      const int tok = nvfp4_tok_from_slot<TOPK_STATIC>(sl, top_k);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(tok) * H + warp_k_off);
      float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      uint4 q0_cur = reuse_l1 ? __ldg(cb_v4) : __ldcs(cb_v4);
      uint4 q1_cur = reuse_l1 ? __ldg(cb_v4 + 32) : __ldcs(cb_v4 + 32);
      uint32_t s4_cur = reuse_l1 ? __ldg(sb_v4) : __ldcs(sb_v4);
#pragma unroll
      for (int it = 0; it < iters; ++it) {
        uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
        uint32_t s4_nxt = 0u;
        if (it + 1 < iters) {
          q0_nxt = reuse_l1 ? __ldg(cb_v4 + (2 * it + 2) * 32)
                            : __ldcs(cb_v4 + (2 * it + 2) * 32);
          q1_nxt = reuse_l1 ? __ldg(cb_v4 + (2 * it + 3) * 32)
                            : __ldcs(cb_v4 + (2 * it + 3) * 32);
          s4_nxt = reuse_l1 ? __ldg(sb_v4 + (it + 1) * 32)
                            : __ldcs(sb_v4 + (it + 1) * 32);
        }
        half2 scg0, scu0, scg1, scu1;
        decode_fp8_scale_pair_pow7(s4_cur, 0, scg0, scu0);
        decode_fp8_scale_pair_pow7(s4_cur, 1, scg1, scu1);
        const uint4 ae0 = __ldg(xr4 + it * 4 + 0);
        const uint4 ae1 = __ldg(xr4 + it * 4 + 1);
        mma_k16_nvfp4_qpn2(cg, q0_cur.x, q0_cur.y, scg0, ae0, ae1);
        mma_k16_nvfp4_qpn2(cu, q0_cur.z, q0_cur.w, scu0, ae0, ae1);
        const uint4 ao0 = __ldg(xr4 + it * 4 + 2);
        const uint4 ao1 = __ldg(xr4 + it * 4 + 3);
        mma_k16_nvfp4_qpn2(cg, q1_cur.x, q1_cur.y, scg1, ao0, ao1);
        mma_k16_nvfp4_qpn2(cu, q1_cur.z, q1_cur.w, scu1, ao0, ao1);
        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
        s4_cur = s4_nxt;
      }
      flush_cur(cg, cu, beg + base, rows);
    }
    return;
  } else {
    // MODE == 2: M = 129..512 (C=32, 64) — fast cnt <= 8 path + double-buffered
    // 16-row single-dequant weight reuse for cnt > 8 with L2-coherent z_split.
    if (cnt <= 8) {
      const int si = (lane < cnt) ? __ldg(perm + beg + lane) : 0;
      const int sl = (r < cnt) ? __shfl_sync(0xFFFFFFFFu, si, r)
                               : __shfl_sync(0xFFFFFFFFu, si, 0);
      const int tok = nvfp4_tok_from_slot<TOPK_STATIC>(sl, top_k);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(tok) * H + warp_k_off);
      float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      uint4 q0_cur = __ldcs(cb_v4);
      uint4 q1_cur = __ldcs(cb_v4 + 32);
      uint32_t s4_cur = __ldcs(sb_v4);
      for (int it = 0; it < iters; ++it) {
        uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
        uint32_t s4_nxt = 0u;
        if (it + 1 < iters) {
          q0_nxt = __ldcs(cb_v4 + (2 * it + 2) * 32);
          q1_nxt = __ldcs(cb_v4 + (2 * it + 3) * 32);
          s4_nxt = __ldcs(sb_v4 + (it + 1) * 32);
        }
        half2 scg0, scu0, scg1, scu1;
        decode_fp8_scale_pair_pow7(s4_cur, 0, scg0, scu0);
        decode_fp8_scale_pair_pow7(s4_cur, 1, scg1, scu1);
        const uint4 ae0 = __ldg(xr4 + it * 4 + 0);
        const uint4 ae1 = __ldg(xr4 + it * 4 + 1);
        mma_k16_nvfp4_qpn2(cg, q0_cur.x, q0_cur.y, scg0, ae0, ae1);
        mma_k16_nvfp4_qpn2(cu, q0_cur.z, q0_cur.w, scu0, ae0, ae1);
        const uint4 ao0 = __ldg(xr4 + it * 4 + 2);
        const uint4 ao1 = __ldg(xr4 + it * 4 + 3);
        mma_k16_nvfp4_qpn2(cg, q1_cur.x, q1_cur.y, scg1, ao0, ao1);
        mma_k16_nvfp4_qpn2(cu, q1_cur.z, q1_cur.w, scu1, ao0, ao1);
        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
        s4_cur = s4_nxt;
      }
      flush_cur(cg, cu, beg, cnt);
      return;
    }

    auto mma_dual_k16 = [&](float c0[8], float c1[8], uint32_t qx, uint32_t qy,
                            half2 sc7, uint4 a0, uint4 a1, uint4 b0, uint4 b1,
                            bool has_r1) {
      half2 h0, h1, h2, h3;
      onecat::sm70::wload::dequant_nvfp4_qpn2_x8(qx, sc7, h0, h1, h2, h3);
      const uint32_t p0 = onecat::sm70::wload::h2_bits(h0);
      const uint32_t p1 = onecat::sm70::wload::h2_bits(h1);
      const uint32_t p2 = onecat::sm70::wload::h2_bits(h2);
      const uint32_t p3 = onecat::sm70::wload::h2_bits(h3);
      onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.x, a0.y, p0, p1);
      onecat::sm70::wload::mma_m8n8k4_f32(c0, a0.z, a0.w, p2, p3);
      if (has_r1) {
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.x, b0.y, p0, p1);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b0.z, b0.w, p2, p3);
      }
      onecat::sm70::wload::dequant_nvfp4_qpn2_x8(qy, sc7, h0, h1, h2, h3);
      const uint32_t q0 = onecat::sm70::wload::h2_bits(h0);
      const uint32_t q1 = onecat::sm70::wload::h2_bits(h1);
      const uint32_t q2 = onecat::sm70::wload::h2_bits(h2);
      const uint32_t q3 = onecat::sm70::wload::h2_bits(h3);
      onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.x, a1.y, q0, q1);
      onecat::sm70::wload::mma_m8n8k4_f32(c0, a1.z, a1.w, q2, q3);
      if (has_r1) {
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.x, b1.y, q0, q1);
        onecat::sm70::wload::mma_m8n8k4_f32(c1, b1.z, b1.w, q2, q3);
      }
    };

    const bool cache_w = (cnt > 32);
    const int step_rows = 16 << z_shift;
#pragma unroll 1
    for (int base = z << 4; base < cnt; base += step_rows) {
      if (base >= step_rows) __syncthreads();
      const int rem = cnt - base;
      const int rows0 = min(8, rem);
      const int rows1 = (rem > 8) ? min(8, rem - 8) : 0;
      const bool has_r1 = (rows1 > 0);
      const int s0 = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
      const int sl0 = (r < rows0) ? __shfl_sync(0xFFFFFFFFu, s0, r)
                                  : __shfl_sync(0xFFFFFFFFu, s0, 0);
      const uint4* xr0 = reinterpret_cast<const uint4*>(
          x +
          static_cast<size_t>(nvfp4_tok_from_slot<TOPK_STATIC>(sl0, top_k)) *
              H +
          warp_k_off);
      const uint4* xr1 = xr0;
      if (has_r1) {
        const int s1 =
            (lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
        const int sl1 = (r < rows1) ? __shfl_sync(0xFFFFFFFFu, s1, r)
                                    : __shfl_sync(0xFFFFFFFFu, s1, 0);
        xr1 = reinterpret_cast<const uint4*>(
            x +
            static_cast<size_t>(nvfp4_tok_from_slot<TOPK_STATIC>(sl1, top_k)) *
                H +
            warp_k_off);
      }
      float cg0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cg1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      uint4 q0_cur = cache_w ? __ldg(cb_v4) : __ldcs(cb_v4);
      uint4 q1_cur = cache_w ? __ldg(cb_v4 + 32) : __ldcs(cb_v4 + 32);
      uint32_t s4_cur = cache_w ? __ldg(sb_v4) : __ldcs(sb_v4);
      for (int it = 0; it < iters; ++it) {
        uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
        uint32_t s4_nxt = 0u;
        if (it + 1 < iters) {
          q0_nxt = cache_w ? __ldg(cb_v4 + (2 * it + 2) * 32)
                           : __ldcs(cb_v4 + (2 * it + 2) * 32);
          q1_nxt = cache_w ? __ldg(cb_v4 + (2 * it + 3) * 32)
                           : __ldcs(cb_v4 + (2 * it + 3) * 32);
          s4_nxt = cache_w ? __ldg(sb_v4 + (it + 1) * 32)
                           : __ldcs(sb_v4 + (it + 1) * 32);
        }
        half2 scg0, scu0, scg1, scu1;
        decode_fp8_scale_pair_pow7(s4_cur, 0, scg0, scu0);
        decode_fp8_scale_pair_pow7(s4_cur, 1, scg1, scu1);
        const uint4 ae0 = __ldg(xr0 + it * 4 + 0);
        const uint4 ae1 = __ldg(xr0 + it * 4 + 1);
        const uint4 be0 = has_r1 ? __ldg(xr1 + it * 4 + 0)
                                 : make_uint4(0u, 0u, 0u, 0u);
        const uint4 be1 = has_r1 ? __ldg(xr1 + it * 4 + 1)
                                 : make_uint4(0u, 0u, 0u, 0u);
        mma_dual_k16(cg0, cg1, q0_cur.x, q0_cur.y, scg0, ae0, ae1, be0, be1,
                     has_r1);
        mma_dual_k16(cu0, cu1, q0_cur.z, q0_cur.w, scu0, ae0, ae1, be0, be1,
                     has_r1);
        const uint4 ao0 = __ldg(xr0 + it * 4 + 2);
        const uint4 ao1 = __ldg(xr0 + it * 4 + 3);
        const uint4 bo0 = has_r1 ? __ldg(xr1 + it * 4 + 2)
                                 : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bo1 = has_r1 ? __ldg(xr1 + it * 4 + 3)
                                 : make_uint4(0u, 0u, 0u, 0u);
        mma_dual_k16(cg0, cg1, q1_cur.x, q1_cur.y, scg1, ao0, ao1, bo0, bo1,
                     has_r1);
        mma_dual_k16(cu0, cu1, q1_cur.z, q1_cur.w, scu1, ao0, ao1, bo0, bo1,
                     has_r1);
        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
        s4_cur = s4_nxt;
      }
      flush_cur(cg0, cu0, beg + base, rows0);
      if (has_r1) {
        __syncthreads();
        flush_cur(cg1, cu1, beg + base + 8, rows1);
      }
    }
  }
}

template <bool Vec4>
__global__ __launch_bounds__(256, 3) void skinny_moe_nvfp4_w13_generic_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ inter_slots,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int hidden_size, int inter_size, int top_k,
    float swiglu_limit, int32_t activation, float gate_softcap,
    float up_softcap) {
  __shared__ Nvfp4W13Smem smem;
  const int tile = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const int e = __ldg(gids + grp);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f;
  const int swz = (lane & 1) << 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int c0_swz = col0 ^ swz, c4_swz = (col0 + 4) ^ swz;

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    const int si = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
    const int sl = (r < rows) ? __shfl_sync(0xFFFFFFFFu, si, r)
                              : __shfl_sync(0xFFFFFFFFu, si, 0);
    const half* x_row = x + static_cast<size_t>(sl / top_k) * hidden_size;
    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nvfp4_w13_kloop<Vec4, 8, false>(cg, cu, qcodes, qscales, x_row, e, tile,
                                    inter_size >> 5, hidden_size >> 4, warp,
                                    lane);
    nvfp4_w13_flush_8rows(smem.cs, cg, cu, warp, lane, tid, c0_swz, c4_swz,
                          tile * 32, inter_size, perm, beg + base, rows, ep_sc,
                          swiglu_limit, activation, inter_slots, gate_softcap,
                          up_softcap);
  }
}

template <int K_ITERS, int TOPK_STATIC>
inline OnecatStatus launch_nvfp4_w13_vec4_dispatch(
    dim3 grid, int num_tokens, const uint8_t* qc, const uint8_t* qs,
    const float* gs, float gs_host, const half* x, half* inter,
    const int* perm, const int* gids, const int* goff, int H, int I, int tk,
    float swiglu_limit, int32_t activation, float gate_softcap, float up_softcap,
    cudaStream_t cs) {
  if (num_tokens <= 8) {
    skinny_moe_nvfp4_w13_vec4_kernel<3, 0, K_ITERS, TOPK_STATIC>
        <<<grid, 256, 0, cs>>>(qc, qs, gs, gs_host, x, inter, perm, gids, goff,
                               H, I, tk, swiglu_limit, activation, 0,
                               gate_softcap, up_softcap);
  } else {
    const int z_shift =
        (num_tokens <= 16) ? 0 : ((num_tokens <= 64) ? 1 : ((num_tokens <= 256) ? 2 : 3));
    const dim3 grid_z(grid.x, grid.y << z_shift, 1u);
    skinny_moe_nvfp4_w13_vec4_kernel<2, 2, K_ITERS, TOPK_STATIC>
        <<<grid_z, 256, 0, cs>>>(qc, qs, gs, gs_host, x, inter, perm, gids,
                                 goff, H, I, tk, swiglu_limit, activation,
                                 z_shift, gate_softcap, up_softcap);
  }
  return check_kernel_launch("skinny_moe_nvfp4_w13_vec4_kernel");
}

}  // namespace

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

OnecatStatus launch_skinny_nvfp4_w13_ex(const OnecatMoeSkinnyNvfp4W13Desc* d,
                                        int32_t activation,
                                        OnecatStream stream,
                                        float gate_softcap, float up_softcap) {
  if (!d) {
    onecat::detail::set_last_error("nvfp4_w13: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d->num_tokens == 0) return ONECAT_OK;
  const int32_t H = (d->hidden_size > 0) ? d->hidden_size : 2048;
  const int32_t I = d->inter_size;
  const int32_t tk = (d->top_k > 0) ? d->top_k : 8;
  if (!d->x || !d->w13_qcodes || !d->w13_qscales || !d->perm || !d->gids ||
      !d->goff || !d->inter_slots || d->num_tokens < 0 || d->num_experts <= 0 ||
      I <= 0 || (I % 32) != 0 || (H % 16) != 0 ||
      (d->vec4_interleaved && (H % 32) != 0) ||
      (activation != ONECAT_MOE_ACT_SWIGLU &&
       activation != ONECAT_MOE_ACT_GEGLU)) {
    onecat::detail::set_last_error("nvfp4_w13: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess)
    return onecat::detail::check_cuda(dg.err, "nvfp4_w13");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned>(I >> 5),
                  static_cast<unsigned>(std::min(d->num_tokens * tk, d->num_experts)),
                  1u);
  const auto* qc = static_cast<const uint8_t*>(d->w13_qcodes);
  const auto* qs = static_cast<const uint8_t*>(d->w13_qscales);
  const auto* x = static_cast<const half*>(d->x);
  auto* inter = static_cast<half*>(d->inter_slots);

  if (d->vec4_interleaved && (H % 256) == 0 && d->num_tokens <= 512) {
    if (H == 2048 && tk == 8) {
      return launch_nvfp4_w13_vec4_dispatch<8, 8>(
          grid, d->num_tokens, qc, qs, d->w13_gscales, d->w13_global_scale_host,
          x, inter, d->perm, d->gids, d->goff, H, I, tk, d->swiglu_limit,
          activation, gate_softcap, up_softcap, cs);
    }
    if (H == 2560 && tk == 10) {
      return launch_nvfp4_w13_vec4_dispatch<10, 10>(
          grid, d->num_tokens, qc, qs, d->w13_gscales, d->w13_global_scale_host,
          x, inter, d->perm, d->gids, d->goff, H, I, tk, d->swiglu_limit,
          activation, gate_softcap, up_softcap, cs);
    }
    return launch_nvfp4_w13_vec4_dispatch<0, 0>(
        grid, d->num_tokens, qc, qs, d->w13_gscales, d->w13_global_scale_host,
        x, inter, d->perm, d->gids, d->goff, H, I, tk, d->swiglu_limit,
        activation, gate_softcap, up_softcap, cs);
  }
  if (d->vec4_interleaved) {
    skinny_moe_nvfp4_w13_generic_kernel<true><<<grid, 256, 0, cs>>>(
        qc, qs, d->w13_gscales, d->w13_global_scale_host, x, inter, d->perm,
        d->gids, d->goff, H, I, tk, d->swiglu_limit, activation, gate_softcap,
        up_softcap);
  } else {
    skinny_moe_nvfp4_w13_generic_kernel<false><<<grid, 256, 0, cs>>>(
        qc, qs, d->w13_gscales, d->w13_global_scale_host, x, inter, d->perm,
        d->gids, d->goff, H, I, tk, d->swiglu_limit, activation, gate_softcap,
        up_softcap);
  }
  return check_kernel_launch("skinny_moe_nvfp4_w13_generic_kernel");
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat

extern "C" {

OnecatStatus onecat_moe_nvfp4_qpn_prepack(
    const OnecatMoeNvfp4PrepackDesc* d, OnecatStream stream) {
  if (!d || !d->raw_codes || !d->raw_scales || !d->dst_qcodes ||
      !d->dst_qscales || d->num_experts <= 0 || d->n_rows <= 0 ||
      d->k_cols <= 0 || (d->n_rows % 32) != 0 || (d->k_cols % 16) != 0 ||
      (d->vec4_interleaved &&
       ((d->is_w13 && ((d->n_rows % 64) != 0 || (d->k_cols % 32) != 0)) ||
        (!d->is_w13 && (d->k_cols % 32) != 0)))) {
    onecat::detail::set_last_error("onecat_moe_nvfp4_qpn_prepack: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess)
    return onecat::detail::check_cuda(dg.err, "onecat_moe_nvfp4_qpn_prepack");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const auto* rc = static_cast<const uint8_t*>(d->raw_codes);
  const auto* rs = static_cast<const uint8_t*>(d->raw_scales);
  const size_t G = static_cast<size_t>(d->k_cols >> 4);
  auto gblk = [](size_t n) {
    return static_cast<unsigned>(
        std::min<size_t>(ceil_div<size_t>(n, 256u), 65535u));
  };
  if (!d->vec4_interleaved) {
    moe_nvfp4_prepack_qpn2_kernel<<<gblk(static_cast<size_t>(d->num_experts) *
                                         d->n_rows * G),
                                    256, 0, cs>>>(
        rc, rs, static_cast<uint2*>(d->dst_qcodes),
        static_cast<uint8_t*>(d->dst_qscales), d->num_experts, d->n_rows,
        d->k_cols);
    return check_kernel_launch("moe_nvfp4_prepack_qpn2_kernel");
  }
  if (d->is_w13) {
    const int32_t nh = d->n_rows >> 1;
    moe_nvfp4_prepack_vec4_w13_kernel<<<
        gblk(static_cast<size_t>(d->num_experts) * nh * G), 256, 0, cs>>>(
        rc, rs, static_cast<uint4*>(d->dst_qcodes),
        static_cast<uint32_t*>(d->dst_qscales), d->num_experts, nh, d->k_cols);
    return check_kernel_launch("moe_nvfp4_prepack_vec4_w13_kernel");
  }
  moe_nvfp4_prepack_vec4_w2_kernel<<<
      gblk(static_cast<size_t>(d->num_experts) * d->n_rows * (G >> 1)), 256, 0,
      cs>>>(rc, rs, static_cast<uint4*>(d->dst_qcodes),
            static_cast<uint16_t*>(d->dst_qscales), d->num_experts, d->n_rows,
            d->k_cols);
  return check_kernel_launch("moe_nvfp4_prepack_vec4_w2_kernel");
}

OnecatStatus onecat_moe_skinny_nvfp4_w13_swiglu(
    const OnecatMoeSkinnyNvfp4W13Desc* d, OnecatStream stream) {
  return onecat::sm70::nvfp4_moe_detail::launch_skinny_nvfp4_w13_ex(
      d, ONECAT_MOE_ACT_SWIGLU, stream);
}

}  // extern "C"
