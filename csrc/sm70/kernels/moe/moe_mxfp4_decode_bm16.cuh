// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SM70 Concurrent Decode/Verify (M=17..64) BM=16 MXFP4/NVFP4
// LatentMoE HMMA884 QPN Kernel. Streams each active expert's 835.6 KB MXFP4
// weights ONCE per 16 tokens (instead of once per 8 tokens), cutting hot-expert
// HBM re-reads 2x at C=8/C=12/C=16 while preserving 0-ULP bit-exact parity with
// the M<=16 kernel (exact same kSplit=2 reduction order), lmem == 0B, regs <= 128.
#pragma once

#include "moe_fused_common.cuh"
#include "moe_latent_router.cuh"

namespace onecat::sm70::moe_detail {

__device__ __forceinline__ float bm16_apply_clamped_relu2(float x,
                                                          float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

__device__ __forceinline__ int bm16_fast_div_topk(int slot, int topk) {
  if (topk == 10) return slot / 10;
  if (topk == 8) return slot >> 3;
  if (topk == 6) return slot / 6;
  if (topk == 4) return slot >> 2;
  if (topk == 2) return slot >> 1;
  if (topk == 1) return slot;
  return slot / topk;
}

template <bool IsNvfp4>
__device__ __forceinline__ float bm16_ep_scale(const float* gscales, int e) {
  if constexpr (IsNvfp4) {
    return ((gscales != nullptr) ? __ldg(gscales + e) : 1.0f) * 128.0f;
  } else {
    return __ldg(gscales + e) * 16384.0f;
  }
}

__device__ __forceinline__ void bm16_mma_k8_qpn_pair(float c0[8], float c1[8],
                                                     bool has_g1,
                                                     uint32_t qword, half2 sc2,
                                                     uint4 av0, uint4 av1) {
  half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
  const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
  const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&b2);
  const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&b3);
  ONECAT_QPN_MMA_8N8K4(c0, av0.x, av0.y, w0, w1);
  ONECAT_QPN_MMA_8N8K4(c0, av0.z, av0.w, w2, w3);
  if (has_g1) {
    ONECAT_QPN_MMA_8N8K4(c1, av1.x, av1.y, w0, w1);
    ONECAT_QPN_MMA_8N8K4(c1, av1.z, av1.w, w2, w3);
  }
}

template <bool IsW1, bool IsNvfp4>
__global__ __launch_bounds__(128, 4) void moe_latent_qpn_decode_bm16_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    void* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int N,
    int K, int topk, float clamp_limit) {
  __shared__ __align__(16) float cs[2][2][128];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int e = __ldg(gids + grp);
  const float ep_sc = bm16_ep_scale<IsNvfp4>(gscales, e);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t_loc = warp >> 1;
  const int ks = warp & 1;
  const int tile = (static_cast<int>(blockIdx.x) << 1) + t_loc;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int n_tiles = N >> 5;
  const int SG = K >> 5;
  const int n_iters = SG >> 1;
  const int sg_start = ks * n_iters;
  const size_t tile_sg_base =
      (static_cast<size_t>(e) * n_tiles + tile) * static_cast<size_t>(SG) +
      static_cast<size_t>(sg_start);
  const uint2* cb_base =
      reinterpret_cast<const uint2*>(qcodes) + tile_sg_base * 64u + lane;
  const uint8_t* sb_base =
      qscales + tile_sg_base * (IsNvfp4 ? 64u : 32u) + lane;

#pragma unroll 1
  for (int base = 0; base < cnt; base += 16) {
    const int total_rows = min(16, cnt - base);
    const int rows0 = min(8, total_rows);
    const int rows1 = max(0, total_rows - 8);
    const bool has_g1 = (rows1 > 0);

    const int si0 = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
    const int si1 =
        (has_g1 && lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
    const int my_slot0 = __shfl_sync(0xFFFFFFFFu, si0, (r < rows0) ? r : 0);
    const int my_slot1 =
        has_g1 ? __shfl_sync(0xFFFFFFFFu, si1, (r < rows1) ? r : 0) : 0;
    const int src_row0 = IsW1 ? bm16_fast_div_topk(my_slot0, topk) : my_slot0;
    const int src_row1 =
        has_g1 ? (IsW1 ? bm16_fast_div_topk(my_slot1, topk) : my_slot1) : 0;

    const uint4* xr0 =
        reinterpret_cast<const uint4*>(src_act +
                                       static_cast<size_t>(src_row0) * K) +
        (static_cast<size_t>(sg_start) << 2);
    const uint4* xr1 =
        has_g1 ? (reinterpret_cast<const uint4*>(
                      src_act + static_cast<size_t>(src_row1) * K) +
                  (static_cast<size_t>(sg_start) << 2))
               : xr0;

    float c0[8], c1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c0[i] = 0.0f;
      c1[i] = 0.0f;
    }

    const uint2* cb = cb_base;
    const uint8_t* sb = sb_base;

#pragma unroll 1
    for (int it = 0; it < n_iters; ++it) {
      const uint2 q0 = __ldcs(cb);
      const uint2 q1 = __ldcs(cb + 32);
      const uint8_t s0 = __ldg(sb);
      const uint8_t s1 = IsNvfp4 ? __ldg(sb + 32) : s0;
      cb += 64;
      sb += (IsNvfp4 ? 64 : 32);

      const half2 sc2_0 = IsNvfp4
                              ? onecat::sm70::fp8_e4m3_to_half2_pow7_dup(s0)
                              : qpn_e8m0_to_half2(s0);
      const half2 sc2_1 = IsNvfp4
                              ? onecat::sm70::fp8_e4m3_to_half2_pow7_dup(s1)
                              : sc2_0;

      const uint4 a0_0 = __ldg(xr0 + 0);
      const uint4 a1_0 = has_g1 ? __ldg(xr1 + 0) : a0_0;
      bm16_mma_k8_qpn_pair(c0, c1, has_g1, q0.x, sc2_0, a0_0, a1_0);

      const uint4 a0_1 = __ldg(xr0 + 1);
      const uint4 a1_1 = has_g1 ? __ldg(xr1 + 1) : a0_1;
      bm16_mma_k8_qpn_pair(c0, c1, has_g1, q0.y, sc2_0, a0_1, a1_1);

      const uint4 a0_2 = __ldg(xr0 + 2);
      const uint4 a1_2 = has_g1 ? __ldg(xr1 + 2) : a0_2;
      bm16_mma_k8_qpn_pair(c0, c1, has_g1, q1.x, sc2_1, a0_2, a1_2);

      const uint4 a0_3 = __ldg(xr0 + 3);
      const uint4 a1_3 = has_g1 ? __ldg(xr1 + 3) : a0_3;
      bm16_mma_k8_qpn_pair(c0, c1, has_g1, q1.y, sc2_1, a0_3, a1_3);

      xr0 += 4;
      xr1 += 4;
    }

    const int qp = (lane >> 2) & 3;
    const int rl0 = lane & 1;
    const int rl2 = rl0 + 2;
    const int col0 = qp * 8 + (lane & 2);
    const int swz = rl0 << 2;
    const int my_row_off = (lane & 16) >> 2;
    float* wcs = cs[t_loc][ks];

    auto flush_group = [&](const float acc[8], int rows, int si_reg,
                           bool need_pre_sync) {
#pragma unroll 1
      for (int row_off = 0; row_off < rows; row_off += 4) {
        if (need_pre_sync || row_off > 0) __syncthreads();
        const int pass_rows = min(4, rows - row_off);
        if (my_row_off == row_off) {
          if (rl0 < pass_rows) {
            *reinterpret_cast<float2*>(wcs + rl0 * 32 + (col0 ^ swz)) =
                make_float2(acc[0], acc[1]);
            *reinterpret_cast<float2*>(wcs + rl0 * 32 + ((col0 + 4) ^ swz)) =
                make_float2(acc[4], acc[5]);
          }
          if (rl2 < pass_rows) {
            *reinterpret_cast<float2*>(wcs + rl2 * 32 + (col0 ^ swz)) =
                make_float2(acc[2], acc[3]);
            *reinterpret_cast<float2*>(wcs + rl2 * 32 + ((col0 + 4) ^ swz)) =
                make_float2(acc[6], acc[7]);
          }
        }
        __syncthreads();

#pragma unroll 1
        for (int rl = ks; rl < pass_rows; rl += 2) {
          const int idx = rl * 32 + (lane ^ ((rl & 1) << 2));
          const float val = (cs[t_loc][0][idx] + cs[t_loc][1][idx]) * ep_sc;
          const int out_slot = __shfl_sync(0xFFFFFFFFu, si_reg, row_off + rl);
          const size_t dst_idx = static_cast<size_t>(out_slot) * N +
                                 static_cast<size_t>(tile) * 32u + lane;
          if constexpr (IsW1) {
            static_cast<half*>(dst_out)[dst_idx] =
                __float2half_rn(bm16_apply_clamped_relu2(val, clamp_limit));
          } else {
            static_cast<float*>(dst_out)[dst_idx] = val;
          }
        }
      }
    };

    flush_group(c0, rows0, si0, base > 0);
    if (has_g1) {
      flush_group(c1, rows1, si1, true);
    }
  }
}

}  // namespace onecat::sm70::moe_detail
