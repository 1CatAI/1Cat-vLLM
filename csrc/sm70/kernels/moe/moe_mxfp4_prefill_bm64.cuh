// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Zero-Spill Adaptive-MB BM=64 MXFP4 QPN Prefill GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include <type_traits>

#include "moe_fused_common.cuh"

namespace onecat::sm70::moe_detail {

// Volta HMMA884 QPN MXFP4 Prefill V8 (WM=1, WN=4, BM=64, BN=128, BK=64,
// 128 threads, 4 CTAs/SM, <=128 regs, 0B stack/spill):
//   - Each warp owns 1 N-tile (32 cols) and computes all 64 M-rows with a
//     single weight load + single dequant per 64 rows (2x less weight BW and
//     dequant ALU than WM=2 V7!).
//   - Specialized outer K-loop for active_mb in {1, 2, 4, 6, 8} eliminates
//     wasted HMMA/LDS cycles on partial tail tiles (`rows <= 48`), beating V7
//     across M=1024..4096 on both uniform and skewed expert routing.
template <bool IsW13>
__global__ __launch_bounds__(128, 4) void moe_qpn_pf_v8_bm64_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk) {
  constexpr int BM = 64;
  constexpr int WN = 4;
  constexpr int THREADS = 128;
  constexpr int AS_STRIDE = 72;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wn = tid >> 5;
  const int n_tiles = N >> 5;
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = bx_n * WN + wn;
  const bool valid = (tn < n_tiles);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ int32_t s_meta[3];

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      xrows[tid] = IsW13 ? (src_act + static_cast<size_t>(perm[pos] / topk) * K)
                         : (src_act + static_cast<size_t>(pos) * K);
    } else {
      xrows[tid] = nullptr;
    }
  }
  __syncthreads();

  {
    const int ac = (tid & 7) << 3;
    const int ar0 = tid >> 3;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int ar = ar0 + v * 16;
      const half* p = xrows[ar];
      *reinterpret_cast<uint4*>(&As[0][ar][ac]) =
          (p != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p + ac))
                         : make_uint4(0, 0, 0, 0);
    }
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales + w_row * static_cast<size_t>(K >> 5) * 32u + lane;
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  const int n_ksteps = K >> 6;

  auto run_sub = [&](const half* as_p, uint32_t qword, half2 sca, auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
#pragma unroll
    for (int mb = 0; mb < AMB; ++mb) {
      const uint4 av =
          *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.x, av.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.z, av.w, u2, u3);
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    int cur = 0;
    uint2 qa0 = valid ? __ldcs(cb) : make_uint2(0, 0);
    uint8_t sa = valid ? __ldg(sb) : 0u;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const bool has_nxt = (ks + 1 < n_ksteps);
      const int nxt_b = cur ^ 1;
      const int ac = (tid & 7) << 3;
      const int ar0 = tid >> 3;

      if (has_nxt) {
        const int nk = (ks + 1) << 6;
        const half* p0 = xrows[ar0];
        const half* p1 = xrows[ar0 + 16];
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0][ac]) =
            (p0 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p0 + nk + ac))
                            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 16][ac]) =
            (p1 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p1 + nk + ac))
                            : make_uint4(0, 0, 0, 0);
      }

      if (valid) {
        const half2 sca = qpn_e8m0_to_half2(sa);
        const uint2 qa1 = __ldcs(cb + 32);
        const half* as0 = &As[cur][r][0];
        run_sub(as0, qa0.x, sca, mb_tag);
        run_sub(as0 + 8, qa0.y, sca, mb_tag);
        qa0 = __ldcs(cb + 64);
        sa = __ldg(sb + 32);
        run_sub(as0 + 16, qa1.x, sca, mb_tag);
        run_sub(as0 + 24, qa1.y, sca, mb_tag);
      }

      if (has_nxt) {
        const int nk = (ks + 1) << 6;
        const half* p2 = xrows[ar0 + 32];
        const half* p3 = xrows[ar0 + 48];
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 32][ac]) =
            (p2 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p2 + nk + ac))
                            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 48][ac]) =
            (p3 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p3 + nk + ac))
                            : make_uint4(0, 0, 0, 0);
      }

      if (valid) {
        const half2 sca = qpn_e8m0_to_half2(sa);
        const uint2 qa1 = __ldcs(cb + 96);
        const half* as1 = &As[cur][r][32];
        run_sub(as1, qa0.x, sca, mb_tag);
        run_sub(as1 + 8, qa0.y, sca, mb_tag);
        if (has_nxt) {
          qa0 = __ldcs(cb + 128);
          sa = __ldg(sb + 64);
        }
        run_sub(as1 + 16, qa1.x, sca, mb_tag);
        run_sub(as1 + 24, qa1.y, sca, mb_tag);
      }
      cb += 128;
      sb += 64;
      if (has_nxt) {
        __syncthreads();
        cur = nxt_b;
      }
    }
  };

  if (rows > 48) {
    run_kloop(std::integral_constant<int, 8>{});
  } else if (rows > 32) {
    run_kloop(std::integral_constant<int, 6>{});
  } else if (rows > 16) {
    run_kloop(std::integral_constant<int, 4>{});
  } else if (rows > 8) {
    run_kloop(std::integral_constant<int, 2>{});
  } else {
    run_kloop(std::integral_constant<int, 1>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wn_ep = tid >> 5;
  constexpr int CS_STRIDE = 136;
  __syncthreads();
  half* cs = &As[0][0][0];
  if (valid) {
    const float ep_sc = gscales[e_ep] * 16384.0f;
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int c_loc = wn_ep * 32 + qp_ep * 8;
#pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
      const int r0 = mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows_ep) {
        half* dst = cs + r0 * CS_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
      }
      if (r2 < rows_ep) {
        half* dst = cs + r2 * CS_STRIDE + c_loc;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
      }
    }
  }
  __syncthreads();
  const int bn_base = bx_n * 128;
  const int n_vecs = rows_ep * 16;
  for (int idx = tid; idx < n_vecs; idx += THREADS) {
    const int ar = idx >> 4;
    const int ac = (idx & 15) * 8;
    if (bn_base + ac < N) {
      *reinterpret_cast<uint4*>(
          dst_out + static_cast<size_t>(beg_base_ep + ar) * N + bn_base + ac) =
          *reinterpret_cast<const uint4*>(cs + ar * CS_STRIDE + ac);
    }
  }
}

}  // namespace onecat::sm70::moe_detail
