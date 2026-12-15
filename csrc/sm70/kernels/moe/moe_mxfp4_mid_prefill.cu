// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Native MXFP4 QPN Mid-Batch / Prefill MoE & V41 Router (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "moe_fused_common.cuh"
#include "moe_mxfp4_prefill_bm64.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::launch_moe_count_experts;
using onecat::sm70::moe_detail::launch_moe_qpn_decode_fused;
using onecat::sm70::moe_detail::launch_moe_qpn_route_small_or_mid;
using onecat::sm70::moe_detail::launch_moe_qpn_w13_k5120;
using onecat::sm70::moe_detail::launch_moe_scatter_slots;
using onecat::sm70::moe_detail::launch_v41_router_hmma_scores;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

__global__ __launch_bounds__(256, 4) void moe_qpn_compact_prefix_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int num_experts, int ngroups_max) {
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int prev_ng = 0;
  int prev_pos = 0;
  for (int base = 0; base < num_experts; base += 256) {
    const int e = base + tid;
    const int c = (e < num_experts) ? __ldg(expert_counts + e) : 0;
    const int act = (c > 0) ? 1 : 0;

    int a_inc = act;
    int c_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) {
        a_inc += na;
        c_inc += nc;
      }
    }
    if (lane == 31) {
      s_w_act[warp] = a_inc;
      s_w_cnt[warp] = c_inc;
    }
    __syncthreads();

    if (warp == 0) {
      const int wa = (lane < 8) ? s_w_act[lane] : 0;
      const int wc = (lane < 8) ? s_w_cnt[lane] : 0;
      int wa_inc = wa;
      int wc_inc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
        const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
        if (lane >= off) {
          wa_inc += na;
          wc_inc += nc;
        }
      }
      if (lane < 8) {
        s_w_act[lane] = wa_inc - wa;
        s_w_cnt[lane] = wc_inc - wc;
      }
      if (lane == 7) {
        s_next_ng = prev_ng + wa_inc;
        s_next_pos = prev_pos + wc_inc;
      }
    }
    __syncthreads();

    if (e < num_experts) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      expert_cursors[e] = p_exc;
      if (act) {
        const int g_exc = prev_ng + s_w_act[warp] + a_inc - act;
        gids[g_exc] = e;
        goff[g_exc] = p_exc;
      }
    }
    prev_ng = s_next_ng;
    prev_pos = s_next_pos;
    __syncthreads();
  }

  for (int g = prev_ng + tid; g <= ngroups_max; g += 256) {
    goff[g] = prev_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

template <int BM>
__global__ void moe_qpn_build_mtiles_kernel(const int32_t* __restrict__ goff,
                                            int num_groups,
                                            int32_t* __restrict__ tile_grp,
                                            int32_t* __restrict__ tile_base,
                                            int32_t* __restrict__ tile_cnt) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;
  const int cnt = goff[g + 1] - goff[g];
  if (cnt <= 0) return;
  const int nt = (cnt + BM - 1) / BM;
  const int off = atomicAdd(tile_cnt, nt);
  for (int i = 0; i < nt; ++i) {
    tile_grp[off + i] = g;
    tile_base[off + i] = i * BM;
  }
}

// Decode & Mid-batch K=5120 Fused Gate+Up + Clipped SwiGLU + Route Weight
// (256 threads = 4 warps gate + 4 warps up sharing SMEM activation chunks).

template <int K, int W2SK>
__global__ __launch_bounds__(W2SK * 32, 2) void moe_qpn_w2_mid_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    half* __restrict__ down_slots, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int N) {
  constexpr int MMAX = 8;
  constexpr int G = K >> 4;
  constexpr int GW = G / W2SK;
  constexpr int SG = G >> 1;
  constexpr int SGW = GW >> 1;
  constexpr int XROW = K + 8;
  constexpr int PIECES = K >> 3;
  constexpr int BLOCK = W2SK * 32;
  constexpr int XPT = (MMAX * PIECES) / BLOCK;
  static_assert((MMAX * PIECES) % BLOCK == 0, "XPT must divide evenly");

  const int grp = static_cast<int>(blockIdx.x);
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;

  __shared__ __align__(16) half xs[MMAX][XROW];
  __shared__ float cs[W2SK][256];
  __shared__ int32_t slots[MMAX];

  const int e = gids[grp];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.y);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int g0 = warp * GW;

  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;
  const float ep_sc = gscales[e] * 16384.0f;

  uint2 q[GW];
  uint8_t s[SGW];
#pragma unroll
  for (int i = 0; i < GW; ++i) {
    q[i] = __ldcs(cb + static_cast<size_t>(g0 + i) * 32);
  }
#pragma unroll
  for (int i = 0; i < SGW; ++i) {
    s[i] = __ldg(sb + static_cast<size_t>((g0 >> 1) + i) * 32);
  }

  for (int base = 0; base < cnt; base += MMAX) {
    const int rows = min(MMAX, cnt - base);
    if (tid < MMAX) {
      slots[tid] = (tid < rows) ? perm[beg + base + tid] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < XPT; ++i) {
      const int idx = tid + i * BLOCK;
      const int row = idx / PIECES;
      const int pc = idx % PIECES;
      *reinterpret_cast<uint4*>(&xs[row][pc * 8]) =
          (row < rows)
              ? *reinterpret_cast<const uint4*>(
                    act_slots + static_cast<size_t>(slots[row]) * K + pc * 8)
              : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < GW; ++i) {
      const int g = g0 + i;
      const half2 sc2 = qpn_e8m0_to_half2(s[i >> 1]);
      half2 b0, b1, b2, b3, b4, b5, b6, b7;
      qpn_dequant8_tm(q[i].x, sc2, b0, b1, b2, b3);
      qpn_dequant8_tm(q[i].y, sc2, b4, b5, b6, b7);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&xs[r][g * 16]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&xs[r][g * 16 + 8]);
      ONECAT_QPN_MMA_8N8K4(c, a01.x, a01.y,
                           *reinterpret_cast<const uint32_t*>(&b0),
                           *reinterpret_cast<const uint32_t*>(&b1));
      ONECAT_QPN_MMA_8N8K4(c, a01.z, a01.w,
                           *reinterpret_cast<const uint32_t*>(&b2),
                           *reinterpret_cast<const uint32_t*>(&b3));
      ONECAT_QPN_MMA_8N8K4(c, a23.x, a23.y,
                           *reinterpret_cast<const uint32_t*>(&b4),
                           *reinterpret_cast<const uint32_t*>(&b5));
      ONECAT_QPN_MMA_8N8K4(c, a23.z, a23.w,
                           *reinterpret_cast<const uint32_t*>(&b6),
                           *reinterpret_cast<const uint32_t*>(&b7));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      const int row = t >> 5;
      const int col = t & 31;
      if (row < rows) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < W2SK; ++w) v += cs[w][t];
        down_slots[static_cast<size_t>(slots[row]) * N +
                   static_cast<size_t>(tile) * 32 + col] =
            __float2half_rn(v * ep_sc);
      }
    }
    __syncthreads();
  }
}

// Prefill V7: Unified Volta HMMA884 QPN MXFP4 GEMM for BOTH W13 (IsW13=true:
// gathers x[perm[pos]/topk] -> gate_up[pos, 2*I]) and W2 (IsW13=false: reads
// act_sorted[pos] -> down_slots[pos or perm[pos], H]).
// MB=8 (WM=1, WN=4, BM=64, BN=128, 128 threads, 4 CTAs/SM): loads & dequants
// each weight ONCE across all 64 rows (16 HMMAs/dequant, 2x less weight BW &
// dequant ALU!) and stages output through bank-free SMEM for 128B coalesced stores.
template <int WM, int WN, int MB, int BK, bool IsW13, bool ContigOut>
__global__ __launch_bounds__(32 * WM * WN, (WM == 1) ? 4 : 2)
void moe_qpn_pf_v7_gemm_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk) {
  constexpr int BM_W = MB * 8;
  constexpr int BM = WM * BM_W;
  constexpr int THREADS = 32 * WM * WN;
  constexpr int AS_STRIDE = BK + 8;
  constexpr int SG_STEP = BK / 32;
  constexpr int VECS_PER_ROW = BK / 8;
  constexpr int TOTAL_VECS = BM * VECS_PER_ROW;
  constexpr int VECS_PER_T = (TOTAL_VECS + THREADS - 1) / THREADS;
  constexpr int VECS_PER_SGI = (VECS_PER_T + SG_STEP - 1) / SG_STEP;
  static_assert(VECS_PER_SGI <= 2, "moe_qpn_pf_v7_gemm_kernel VECS_PER_SGI<=2");

  // N-tiles on blockIdx.x, M-tiles on blockIdx.y so all N-tiles of the same
  // expert run concurrently and share activations in L2 (9x W13 / 40x W2).
  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int m_off = (WM == 1) ? 0 : ((wid / WN) * BM_W);
  const int wn = wid % WN;

  const int n_tiles = N >> 5;
  const int tn = static_cast<int>(blockIdx.x) * WN + wn;
  const int w_rows = min(BM_W, max(0, rows - m_off));
  const bool valid = (tn < n_tiles) && (w_rows > 0);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ int32_t out_rows[(IsW13 || ContigOut) ? 1 : BM];
  __shared__ int32_t s_meta[3];

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      if constexpr (IsW13) {
        const int s = perm[pos];
        xrows[tid] = src_act + static_cast<size_t>(s / topk) * K;
      } else {
        xrows[tid] = src_act + static_cast<size_t>(pos) * K;
        if constexpr (!ContigOut) {
          out_rows[tid] = perm[pos];
        }
      }
    } else {
      xrows[tid] = nullptr;
      if constexpr (!IsW13 && !ContigOut) {
        out_rows[tid] = 0;
      }
    }
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4;
  const int SG = G >> 1;

  const uint2* cb0 = reinterpret_cast<const uint2*>(qcodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tn) * G * 32 +
                     lane;
  const uint8_t* sb0 =
      qscales + (static_cast<size_t>(e) * n_tiles + safe_tn) * SG * 32 + lane;

  float c0[MB][8];
#pragma unroll
  for (int m = 0; m < MB; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c0[m][i] = 0.0f;
    }
  }

  auto load_a_one = [&](int k_off, int v) -> uint4 {
    const int idx = tid + v * THREADS;
    if (v < VECS_PER_T && idx < TOTAL_VECS) {
      const int ar = idx / VECS_PER_ROW;
      const int ac = (idx % VECS_PER_ROW) * 8;
      const half* ptr = xrows[ar];
      return (ptr != nullptr && (k_off + ac < K))
                 ? __ldg(reinterpret_cast<const uint4*>(ptr + k_off + ac))
                 : make_uint4(0, 0, 0, 0);
    }
    return make_uint4(0, 0, 0, 0);
  };
  auto store_a_one = [&](int buf, int v, const uint4& val) {
    const int idx = tid + v * THREADS;
    if (v < VECS_PER_T && idx < TOTAL_VECS) {
      const int ar = idx / VECS_PER_ROW;
      const int ac = (idx % VECS_PER_ROW) * 8;
      *reinterpret_cast<uint4*>(&As[buf][ar][ac]) = val;
    }
  };

#pragma unroll
  for (int v = 0; v < VECS_PER_T; ++v) {
    store_a_one(0, v, load_a_one(0, v));
  }
  uint2 qa0 = valid ? __ldg(cb0) : make_uint2(0, 0);
  uint2 qa1 = valid ? __ldg(cb0 + 32) : make_uint2(0, 0);
  uint8_t sa = valid ? __ldg(sb0) : 0u;
  cb0 += 64;
  sb0 += 32;
  __syncthreads();

  int cur_buf = 0;
  const int n_ksteps = (K + BK - 1) / BK;

  for (int ks = 0; ks < n_ksteps; ++ks) {
#pragma unroll
    for (int sgi = 0; sgi < SG_STEP; ++sgi) {
      const int sg = ks * SG_STEP + sgi;
      const int k_loc = sgi * 32;
      uint4 a_reg = make_uint4(0, 0, 0, 0);
      if (ks + 1 < n_ksteps) {
        a_reg = load_a_one((ks + 1) * BK, sgi * VECS_PER_SGI);
      }
      half2 sca{};
      if (sg < SG && valid) {
        sca = qpn_e8m0_to_half2(sa);
        const half* as_base = &As[cur_buf][m_off + r][k_loc];
        half2 b0, b1, b2, b3;
        uint4 a_buf[MB];
        qpn_dequant8_tm(qa0.x, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        qpn_dequant8_tm(qa0.y, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE + 8);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        if (sg + 1 < SG) {
          qa0 = __ldg(cb0);
          sa = __ldg(sb0);
        }
      }
      if (ks + 1 < n_ksteps) {
        store_a_one(cur_buf ^ 1, sgi * VECS_PER_SGI, a_reg);
      }
      if constexpr (VECS_PER_SGI >= 2) {
        if (ks + 1 < n_ksteps) {
          a_reg = load_a_one((ks + 1) * BK, sgi * VECS_PER_SGI + 1);
        }
      }
      if (sg < SG && valid) {
        const half* as_base = &As[cur_buf][m_off + r][k_loc + 16];
        half2 b0, b1, b2, b3;
        uint4 a_buf[MB];
        qpn_dequant8_tm(qa1.x, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        qpn_dequant8_tm(qa1.y, sca, b0, b1, b2, b3);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          a_buf[mb] = *reinterpret_cast<const uint4*>(
              as_base + mb * 8 * AS_STRIDE + 8);
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].x, a_buf[mb].y,
                               *reinterpret_cast<const uint32_t*>(&b0),
                               *reinterpret_cast<const uint32_t*>(&b1));
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          ONECAT_QPN_MMA_8N8K4(c0[mb], a_buf[mb].z, a_buf[mb].w,
                               *reinterpret_cast<const uint32_t*>(&b2),
                               *reinterpret_cast<const uint32_t*>(&b3));
        }
        if (sg + 1 < SG) {
          qa1 = __ldg(cb0 + 32);
          cb0 += 64;
          sb0 += 32;
        }
      }
      if constexpr (VECS_PER_SGI >= 2) {
        if (ks + 1 < n_ksteps) {
          store_a_one(cur_buf ^ 1, sgi * VECS_PER_SGI + 1, a_reg);
        }
      }
    }

    if (ks + 1 < n_ksteps) {
      __syncthreads();
      cur_buf ^= 1;
    }
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const int wid_ep = tid >> 5;
  const int wn_ep = wid_ep % WN;
  const int m_off_ep = (WM == 1) ? 0 : ((wid_ep / WN) * BM_W);

  // Coalesced 128-bit SMEM-staged epilogue when BK >= 64 (reuses As[] with 0 extra SMEM!).
  if constexpr (BK >= 64 && WN == 4 && (IsW13 || ContigOut)) {
    constexpr int CS_STRIDE = 136;  // 128 + 8 bank-free padding; BM*136 <= 2*BM*72
    __syncthreads();
    half* cs = &As[0][0][0];
    if (valid) {
      const float ep_sc = gscales[e_ep] * 16384.0f;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int c_loc = wn_ep * 32 + qp_ep * 8;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int r0 = m_off_ep + mb * 8 + row_a;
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
    const int bn_base = static_cast<int>(blockIdx.x) * 128;
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) * 8;
      if (bn_base + ac < N) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * N + bn_base +
            ac) = *reinterpret_cast<const uint4*>(cs + ar * CS_STRIDE + ac);
      }
    }
  } else if (valid) {
    const float ep_sc = gscales[e_ep] * 16384.0f;
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nb0 = (static_cast<int>(blockIdx.x) * WN + wn_ep) * 32 + qp_ep * 8;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off_ep + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows_ep) {
        const int dst_r0 =
            (IsW13 || ContigOut) ? (beg_base_ep + r0) : out_rows[r0];
        half* dst = dst_out + static_cast<size_t>(dst_r0) * N + nb0;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
      }
      if (r2 < rows_ep) {
        const int dst_r2 =
            (IsW13 || ContigOut) ? (beg_base_ep + r2) : out_rows[r2];
        half* dst = dst_out + static_cast<size_t>(dst_r2) * N + nb0;
        *reinterpret_cast<half2*>(dst + col_a) =
            __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
        *reinterpret_cast<half2*>(dst + col_a + 4) =
            __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
      }
    }
  }
}

// Vectorized 128-bit Clipped SwiGLU + Route Weight (gate_up[S, 2*I] -> act[S, I], ~45 us).
__global__ __launch_bounds__(128, 8) void moe_qpn_swiglu_prob_kernel(
    const half* __restrict__ gate_up, const float* __restrict__ probs,
    const int32_t* __restrict__ perm, half* __restrict__ act_sorted,
    int num_slots, int inter, float swiglu_limit) {
  const int pos = static_cast<int>(blockIdx.x);
  if (pos >= num_slots) return;
  const float p = __ldg(probs + __ldg(perm + pos));
  const int i8 = inter >> 3;
  const half* g_row = gate_up + static_cast<size_t>(pos) * (2 * inter);
  const half* u_row = g_row + inter;
  half* dst_row = act_sorted + static_cast<size_t>(pos) * inter;
  for (int i = static_cast<int>(threadIdx.x); i < i8; i += 128) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_row) + i);
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_row) + i);
    const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t oa[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&ga[j]));
      const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&ua[j]));
      float g0 = gf.x, g1 = gf.y, u0 = uf.x, u1 = uf.y;
      if (swiglu_limit > 0.0f) {
        g0 = fminf(g0, swiglu_limit);
        g1 = fminf(g1, swiglu_limit);
        u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
        u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
      }
      const half2 out2 = __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * u0 * p,
                                           (g1 / (1.0f + __expf(-g1))) * u1 * p);
      oa[j] = *reinterpret_cast<const uint32_t*>(&out2);
    }
    reinterpret_cast<uint4*>(dst_row)[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
  }
}

// Coalesced vectorized route-sum: sums top_k FP16 slots (optionally gathered
// via `inv_perm` from contiguous sorted W2 output) + optional FP16 shared
// expert output into FP32 output[M, H] with ZERO atomics.
__global__ __launch_bounds__(256) void moe_qpn_route_sum_fp32_kernel(
    const half* __restrict__ down_slots, const int32_t* __restrict__ inv_perm,
    const half* __restrict__ shared_fp16, float* __restrict__ out_f32,
    int num_tokens, int top_k, int hidden_size) {
  const int col4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int col = col4 * 4;
  if (col >= hidden_size) return;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
      const int32_t row_idx =
          (inv_perm != nullptr) ? __ldg(inv_perm + base_slot + k)
                                : static_cast<int32_t>(base_slot + k);
      if (row_idx < 0) continue;
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(
          down_slots + static_cast<size_t>(row_idx) * hidden_size + col));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      sum.x += a.x;
      sum.y += a.y;
      sum.z += b.x;
      sum.w += b.y;
    }
    if (shared_fp16 != nullptr) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(
          shared_fp16 + static_cast<size_t>(tok) * hidden_size + col));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      sum.x += a.x;
      sum.y += a.y;
      sum.z += b.x;
      sum.w += b.y;
    }
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(tok) * hidden_size +
                               col) = sum;
  }
}


OnecatStatus moe_mxfp4_qpn_chunk_fp32(
    const half* hidden, const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights,
    const half* shared_fp16, OnecatEvent shared_done_ev, float* out_f32,
    uint8_t* ws, size_t ws_bytes, int M, int E, int top_k, int H, int I,
    float swiglu_limit, OnecatStream stream, cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  OnecatStatus st = ONECAT_OK;

  // Fast 3-launch decode & mid-batch verify path (M <= 64, S <= 384, H=5120,
  // I in {576, 640}): ZERO cudaMemsetAsync, ZERO down_slots HBM traffic, ZERO
  // separate SwiGLU or route_sum launch!
  const bool use_fused_route_w2 =
      (H == 5120 && (I == 576 || I == 640)) &&
      ((M <= 8 && S <= 64) || (M <= 64 && S <= 384 && E <= 512));
  if (use_fused_route_w2) {
    return launch_moe_qpn_decode_fused(
        hidden, w13_qcodes, w13_qscales, w13_gscales, w2_qcodes, w2_qscales,
        w2_gscales, expert_ids, expert_weights, shared_fp16, shared_done_ev,
        out_f32, ws, ws_bytes, M, E, top_k, H, I, swiglu_limit, stream,
        cu_stream);
  }

  // Mid-batch & Prefill workspace partitioning.
  const bool use_mid = (M <= 192 && H == 5120 && (I == 576 || I == 640));
  const bool use_inv_perm = (!use_mid && !(S <= 64 || (S <= 512 && E <= 512)));
  const int max_tiles = (S + 31) / 32 + ngroups_max;
  const size_t act_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      static_cast<size_t>(S) * static_cast<size_t>(std::max(H, 2 * I)) *
          sizeof(half),
      256u);
  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t cursors_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t gids_bytes =
      align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
  const size_t goff_bytes = align_up_size(
      static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
  const size_t perm_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t inv_perm_bytes = use_inv_perm ? perm_bytes : 0u;
  const size_t mtile_bytes =
      use_mid ? 0u
              : (2u * align_up_size(
                          static_cast<size_t>(max_tiles) * sizeof(int32_t),
                          256u) +
                 256u);
  const size_t need = act_bytes + down_bytes + counts_bytes + cursors_bytes +
                      gids_bytes + goff_bytes + perm_bytes + inv_perm_bytes +
                      mtile_bytes;
  if (ws_bytes < need) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "onecat_moe_mxfp4_qpn_forward_fp32: workspace too small "
                  "(got %zu B, need %zu B for M=%d)",
                  ws_bytes, need, M);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  size_t off = 0;
  auto* act_buf = reinterpret_cast<half*>(ws + off);
  off += act_bytes;
  auto* down_slots = reinterpret_cast<half*>(ws + off);
  off += down_bytes;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += counts_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cursors_bytes;
  auto* gids = reinterpret_cast<int32_t*>(ws + off);
  off += gids_bytes;
  auto* goff = reinterpret_cast<int32_t*>(ws + off);
  off += goff_bytes;
  auto* perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;
  int32_t* inv_perm = nullptr;
  if (use_inv_perm) {
    inv_perm = reinterpret_cast<int32_t*>(ws + off);
    off += inv_perm_bytes;
  }

  // Route planning (small vs mid vs wide).
  if (S <= 64 || (S <= 512 && E <= 512)) {
    st = launch_moe_qpn_route_small_or_mid(expert_ids, perm, gids, goff, S, E,
                                           ngroups_max, cu_stream);
    if (st != ONECAT_OK) return st;
  } else {
    st = onecat::detail::check_cuda(
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                        cu_stream),
        "moe_qpn cudaMemsetAsync(counts)");
    if (st != ONECAT_OK) return st;

    st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
    if (st != ONECAT_OK) return st;

    moe_qpn_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
        counts, cursors, gids, goff, E, ngroups_max);
    st = check_kernel_launch("moe_qpn_compact_prefix_kernel");
    if (st != ONECAT_OK) return st;

    st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                  cu_stream);
    if (st != ONECAT_OK) return st;
  }

  if (use_mid) {
    st = launch_moe_qpn_w13_k5120(w13_qcodes, w13_qscales, w13_gscales, hidden,
                                  expert_weights, act_buf, perm, gids, goff, I,
                                  top_k, ngroups_max, swiglu_limit, cu_stream);
    if (st != ONECAT_OK) return st;

    const dim3 grid_w2(static_cast<unsigned>(ngroups_max),
                       static_cast<unsigned>(H >> 5));
    if (I == 576) {
      moe_qpn_w2_mid_kernel<576, 6><<<grid_w2, 192, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
          goff, H);
    } else {
      moe_qpn_w2_mid_kernel<640, 10><<<grid_w2, 320, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
          goff, H);
    }
    st = check_kernel_launch("moe_qpn_w2_mid_kernel");
    if (st != ONECAT_OK) return st;
  } else {
    const size_t tg_bytes =
        align_up_size(static_cast<size_t>(max_tiles) * sizeof(int32_t), 256u);
    auto* tile_grp = reinterpret_cast<int32_t*>(ws + off);
    off += tg_bytes;
    auto* tile_base = reinterpret_cast<int32_t*>(ws + off);
    off += tg_bytes;
    auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off);

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(tile_cnt, 0, sizeof(int32_t), cu_stream),
        "moe_qpn cudaMemsetAsync(tile_cnt)");
    if (st != ONECAT_OK) return st;

    const bool use_bm64 =
        use_inv_perm && (S >= 16 * E) && ((H % 64) == 0) && ((I % 64) == 0);
    if (use_bm64) {
      moe_qpn_build_mtiles_kernel<64>
          <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
             cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
      st = check_kernel_launch("moe_qpn_build_mtiles_kernel(64)");
      if (st != ONECAT_OK) return st;

      const int mt64 = (S + 63) / 64 + ngroups_max;
      const dim3 grid_w13(static_cast<unsigned>((((2 * I) >> 5) + 3) / 4),
                          static_cast<unsigned>(mt64));
      onecat::sm70::moe_detail::moe_qpn_pf_v8_bm64_kernel<true>
          <<<grid_w13, 128, 0, cu_stream>>>(
              w13_qcodes, w13_qscales, w13_gscales, hidden, down_slots, perm,
              gids, goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k);
      st = check_kernel_launch("moe_qpn_pf_v8_bm64_kernel(w13)");
      if (st != ONECAT_OK) return st;

      moe_qpn_swiglu_prob_kernel<<<static_cast<unsigned>(S), 128, 0, cu_stream>>>(
          down_slots, expert_weights, perm, act_buf, S, I, swiglu_limit);
      st = check_kernel_launch("moe_qpn_swiglu_prob_kernel");
      if (st != ONECAT_OK) return st;

      const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4),
                         static_cast<unsigned>(mt64));
      onecat::sm70::moe_detail::moe_qpn_pf_v8_bm64_kernel<false>
          <<<grid_w2, 128, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm,
              gids, goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
      st = check_kernel_launch("moe_qpn_pf_v8_bm64_kernel(w2)");
      if (st != ONECAT_OK) return st;
    } else {
      moe_qpn_build_mtiles_kernel<32>
          <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
             cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
      st = check_kernel_launch("moe_qpn_build_mtiles_kernel(32)");
      if (st != ONECAT_OK) return st;

      const dim3 grid_w13(static_cast<unsigned>((((2 * I) >> 5) + 3) / 4),
                          static_cast<unsigned>(max_tiles));
      if ((H % 64) == 0) {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, true, true><<<grid_w13, 128, 0, cu_stream>>>(
            w13_qcodes, w13_qscales, w13_gscales, hidden, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k);
      } else {
        moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, true, true><<<grid_w13, 128, 0, cu_stream>>>(
            w13_qcodes, w13_qscales, w13_gscales, hidden, down_slots, perm, gids,
            goff, tile_grp, tile_base, tile_cnt, 2 * I, H, top_k);
      }
      st = check_kernel_launch("moe_qpn_pf_v7_gemm_kernel(w13)");
      if (st != ONECAT_OK) return st;

      moe_qpn_swiglu_prob_kernel<<<static_cast<unsigned>(S), 128, 0, cu_stream>>>(
          down_slots, expert_weights, perm, act_buf, S, I, swiglu_limit);
      st = check_kernel_launch("moe_qpn_swiglu_prob_kernel");
      if (st != ONECAT_OK) return st;

      const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4),
                         static_cast<unsigned>(max_tiles));
      if ((I % 64) == 0) {
        if (use_inv_perm) {
          moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, false, true><<<grid_w2, 128, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
              goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
        } else {
          moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 64, false, false><<<grid_w2, 128, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
              goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
        }
      } else {
        if (use_inv_perm) {
          moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, false, true><<<grid_w2, 128, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
              goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
        } else {
          moe_qpn_pf_v7_gemm_kernel<1, 4, 4, 32, false, false><<<grid_w2, 128, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_buf, down_slots, perm, gids,
              goff, tile_grp, tile_base, tile_cnt, H, I, top_k);
        }
      }
      st = check_kernel_launch("moe_qpn_pf_v7_gemm_kernel(w2)");
      if (st != ONECAT_OK) return st;
    }
  }

  if (shared_done_ev != nullptr) {
    st = onecat_stream_wait_event(stream, shared_done_ev);
    if (st != ONECAT_OK) return st;
  }

  const dim3 grid_sum(static_cast<unsigned>(ceil_div(H / 4, 256)),
                      static_cast<unsigned>(std::min(M, 65535)));
  moe_qpn_route_sum_fp32_kernel<<<grid_sum, 256, 0, cu_stream>>>(
      down_slots, inv_perm, shared_fp16, out_f32, M, top_k, H);
  return check_kernel_launch("moe_qpn_route_sum_fp32_kernel");
}

// Zero-SMEM, Zero-Barrier 1-warp-per-token DeepSeek-V4.1 sqrt(softplus) router
// (E=384 K=6 and DSpark5 E=128 K=3):
//   - Precomputed=true  (M<=16): 1 warp/CTA (M SMs in parallel), reads float2
//     (sc, ch) from L2, zero exp/log/sqrt, zero __syncthreads()!
//   - Precomputed=false (M>16) : 8 warps/CTA, 128-bit float4 coalesced loads,
//     zero SMEM, zero __syncthreads(), lmem == 0!
template <int E, int K, bool Precomputed>
__global__ __launch_bounds__(Precomputed ? 32 : 256, Precomputed ? 16 : 4) void
v41_router_topk_sqrtsoftplus_kernel(
    const float* __restrict__ logits_or_pairs_fp32,
    const float* __restrict__ bias_fp32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens,
    float routed_scaling_factor, bool norm_topk_prob) {
  constexpr int ITEMS = E / 32;
  const int warp = Precomputed ? 0 : (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tok = Precomputed ? static_cast<int>(blockIdx.x)
                              : (static_cast<int>(blockIdx.x) * 8 + warp);
  if (tok >= num_tokens) return;

  float sc[ITEMS];
  float ch[ITEMS];
  if constexpr (Precomputed) {
    const float2* row = reinterpret_cast<const float2*>(logits_or_pairs_fp32) +
                        static_cast<size_t>(tok) * E;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const float2 p = __ldg(row + i * 32 + lane);
      sc[i] = p.x;
      ch[i] = p.y;
    }
  } else {
    constexpr int VEC4S = ITEMS / 4;
    const float4* r4 = reinterpret_cast<const float4*>(
        logits_or_pairs_fp32 + static_cast<size_t>(tok) * E);
    const float4* b4 = reinterpret_cast<const float4*>(bias_fp32);
#pragma unroll
    for (int v = 0; v < VEC4S; ++v) {
      const int idx4 = v * 32 + lane;
      const float4 xv = __ldg(r4 + idx4);
      const float4 bv =
          (b4 != nullptr) ? __ldg(b4 + idx4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
      const float bs[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float x = xs[c];
        const float sp =
            (x > 20.0f) ? x
                        : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
        const float s = sqrtf(fmaxf(sp, 0.0f));
        sc[v * 4 + c] = s;
        ch[v * 4 + c] = s + bs[c];
      }
    }
  }

  int32_t win_ids[K];
  float win_ws[K];
  float sum_w = 0.0f;

#pragma unroll
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t be = E;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int e = Precomputed ? (i * 32 + lane)
                                : (((i >> 2) * 32 + lane) * 4 + (i & 3));
      const float v = ch[i];
      if (v > bv || (v == bv && e < be)) {
        bv = v;
        be = e;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, mask);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (be < 0 || be >= E) be = 0;
    float w_owner = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int e = Precomputed ? (i * 32 + lane)
                                : (((i >> 2) * 32 + lane) * 4 + (i & 3));
      if (e == be) {
        w_owner = sc[i];
        ch[i] = -INFINITY;
      }
    }
    const int owner_lane = Precomputed ? (be & 31) : ((be >> 2) & 31);
    const float w_val = __shfl_sync(0xFFFFFFFFu, w_owner, owner_lane);
    win_ids[k] = be;
    win_ws[k] = w_val;
    sum_w += w_val;
  }

  if (lane == 0) {
    float scale = routed_scaling_factor;
    if (norm_topk_prob) {
      scale /= fmaxf(sum_w, 1e-20f);
    }
    const size_t out_off = static_cast<size_t>(tok) * K;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      out_ids[out_off + k] = win_ids[k];
      out_weights[out_off + k] = win_ws[k] * scale;
    }
  }
}

// Ultra-fast 1-CTA-per-expert Router GEMV + sqrt(softplus) + bias for M <= 16:
// grid=(E, ceil_div(M, 8)), 128 threads (4 warps cooperating on K=5120 -> ONLY
// 5 uint4 loads/thread, ZERO SMEM & ZERO __syncthreads() in K-loop!).
// Bit-exact deterministic accumulation order across all M = 1..16!
__global__ __launch_bounds__(128, 8) void v41_router_gemv_scores_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ float s_w[4][8];

  const int e = static_cast<int>(blockIdx.x);
  if (e >= num_experts) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const half* w_row = w_fp16 + static_cast<size_t>(e) * hidden_size;

  for (int tok_base = static_cast<int>(blockIdx.y) * 8; tok_base < num_tokens;
       tok_base += static_cast<int>(gridDim.y) * 8) {
    const int bm = min(8, num_tokens - tok_base);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = tid * 8; k < hidden_size; k += 1024) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
      const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < bm) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
              x_fp16 + static_cast<size_t>(tok_base + m) * hidden_size + k));
          const float2 xf0 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.x));
          const float2 xf1 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.y));
          const float2 xf2 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.z));
          const float2 xf3 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.w));
          float a = acc[m];
          a = fmaf(xf0.x, wf0.x, a);
          a = fmaf(xf0.y, wf0.y, a);
          a = fmaf(xf1.x, wf1.x, a);
          a = fmaf(xf1.y, wf1.y, a);
          a = fmaf(xf2.x, wf2.x, a);
          a = fmaf(xf2.y, wf2.y, a);
          a = fmaf(xf3.x, wf3.x, a);
          a = fmaf(xf3.y, wf3.y, a);
          acc[m] = a;
        }
      }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < bm) {
        float x = acc[m];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          x += __shfl_xor_sync(0xFFFFFFFFu, x, mask);
        }
        if (lane == 0) s_w[warp][m] = x;
      }
    }
    __syncthreads();

    if (warp == 0 && lane < bm) {
      const float x =
          (s_w[0][lane] + s_w[1][lane]) + (s_w[2][lane] + s_w[3][lane]);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      out_pairs[static_cast<size_t>(tok_base + lane) * num_experts + e] =
          make_float2(s, s + b);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void moe_router_gemv_scores_generic_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ float s_red[8];
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (e >= num_experts) return;

  const half* w_row = w_fp16 + static_cast<size_t>(e) * hidden_size;
  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int32_t>(gridDim.y)) {
    const half* x_row = x_fp16 + static_cast<size_t>(tok) * hidden_size;
    float acc = 0.0f;
    for (int32_t k = tid; k < hidden_size; k += 256) {
      acc = fmaf(__half2float(__ldg(x_row + k)), __half2float(__ldg(w_row + k)),
                 acc);
    }
    const float x = onecat::sm70::block_reduce_sum<8>(acc, s_red);
    if (tid == 0) {
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      out_pairs[static_cast<size_t>(tok) * num_experts + e] =
          make_float2(s, s + b);
    }
    __syncthreads();
  }
}

template <bool Precomputed>
__global__
__launch_bounds__(256, 4) void moe_router_topk_sqrtsoftplus_generic_kernel(
    const float* __restrict__ logits_or_pairs_fp32,
    const float* __restrict__ bias_fp32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t num_tokens, int32_t num_experts,
    int32_t top_k, float routed_scaling_factor, bool norm_topk_prob) {
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ float s_ws[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t out_off = static_cast<size_t>(tok) * top_k;

  auto eval_pair = [&](int32_t e) -> float2 {
    if constexpr (Precomputed) {
      return __ldg(reinterpret_cast<const float2*>(logits_or_pairs_fp32) +
                   static_cast<size_t>(tok) * num_experts + e);
    } else {
      const float x = __ldg(logits_or_pairs_fp32 +
                            static_cast<size_t>(tok) * num_experts + e);
      const float sp =
          (x > 20.0f) ? x
                      : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
      const float s = sqrtf(fmaxf(sp, 0.0f));
      const float b = (bias_fp32 != nullptr) ? __ldg(bias_fp32 + e) : 0.0f;
      return make_float2(s, s + b);
    }
  };

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  float sum_w = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -INFINITY;
    int32_t bi = num_experts;
    float bs = 0.0f;
    for (int32_t e = tid; e < num_experts; e += 256) {
      const float2 p = eval_pair(e);
      if (p.y < prev_val || (p.y == prev_val && e > prev_id)) {
        if (p.y > bv || (p.y == bv && e < bi)) {
          bv = p.y;
          bi = e;
          bs = p.x;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const float os = __shfl_xor_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_wi[warp] = bi;
      s_ws[warp] = bs;
    }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_wv[lane] : -INFINITY;
      int32_t id = (lane < 8) ? s_wi[lane] : num_experts;
      float sc = (lane < 8) ? s_ws[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        const float os = __shfl_xor_sync(0xffffffffu, sc, off);
        if (ov > v || (ov == v && oi < id)) {
          v = ov;
          id = oi;
          sc = os;
        }
      }
      if (lane == 0) {
        s_wv[0] = v;
        s_wi[0] = id;
        s_ws[0] = sc;
      }
    }
    __syncthreads();
    prev_val = s_wv[0];
    prev_id = s_wi[0];
    sum_w += s_ws[0];
    if (tid == 0) {
      const int32_t safe_id =
          (prev_id >= 0 && prev_id < num_experts) ? prev_id : 0;
      out_ids[out_off + k] = safe_id;
      out_weights[out_off + k] = s_ws[0];
    }
    __syncthreads();
  }

  const float scale =
      (norm_topk_prob && sum_w > 0.0f)
          ? (routed_scaling_factor / (sum_w + 1e-20f))
          : routed_scaling_factor;
  for (int32_t k = tid; k < top_k; k += 256) {
    out_weights[out_off + k] *= scale;
  }
}

}  // namespace

static OnecatStatus moe_mxfp4_qpn_forward_impl(
    OnecatSession sess, const void* hidden_states, const void* w13_qcodes,
    const void* w13_qscales, const float* w13_gscales, const void* w2_qcodes,
    const void* w2_qscales, const float* w2_gscales, const int32_t* expert_ids,
    const float* expert_weights, const void* shared_out_fp16,
    OnecatEvent shared_done_event, float* output_fp32, void* workspace,
    size_t workspace_bytes, int32_t num_tokens, int32_t num_experts,
    int32_t top_k, int32_t hidden_size, int32_t intermediate_size,
    float swiglu_limit, OnecatStream stream) {
  if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || hidden_size <= 0 ||
      intermediate_size <= 0 || (hidden_size % 32) != 0 ||
      (intermediate_size % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_fp32: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (hidden_states == nullptr || w13_qcodes == nullptr ||
      w13_qscales == nullptr || w13_gscales == nullptr ||
      w2_qcodes == nullptr || w2_qscales == nullptr || w2_gscales == nullptr ||
      expert_ids == nullptr || expert_weights == nullptr ||
      output_fp32 == nullptr || workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_mxfp4_qpn_forward_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* x_h = static_cast<const half*>(hidden_states);
  const auto* sh_h = static_cast<const half*>(shared_out_fp16);
  const auto* w13c = static_cast<const uint8_t*>(w13_qcodes);
  const auto* w13s = static_cast<const uint8_t*>(w13_qscales);
  const auto* w2c = static_cast<const uint8_t*>(w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(w2_qscales);
  auto* ws = static_cast<uint8_t*>(workspace);

  // Compute max tokens per chunk that fits workspace_bytes (avoiding OOM for
  // any prompt length).
  const size_t fixed_meta =
      align_up_size(static_cast<size_t>(num_experts) * 4u, 256u) * 6u + 4096u;
  const size_t per_tok_bytes =
      static_cast<size_t>(top_k) *
          (static_cast<size_t>(intermediate_size +
                               std::max(hidden_size, 2 * intermediate_size)) *
               sizeof(half) +
           16u) +
      64u;
  int max_chunk = num_tokens;
  if (num_tokens > 8 && workspace_bytes > fixed_meta) {
    const size_t fit = (workspace_bytes - fixed_meta) / per_tok_bytes;
    if (fit < static_cast<size_t>(max_chunk)) {
      max_chunk = std::max(1, static_cast<int>(fit));
    }
  }

  for (int t0 = 0; t0 < num_tokens; t0 += max_chunk) {
    const int cm = std::min(max_chunk, num_tokens - t0);
    OnecatStatus st = moe_mxfp4_qpn_chunk_fp32(
        x_h + static_cast<size_t>(t0) * hidden_size, w13c, w13s, w13_gscales,
        w2c, w2s, w2_gscales, expert_ids + static_cast<size_t>(t0) * top_k,
        expert_weights + static_cast<size_t>(t0) * top_k,
        sh_h ? (sh_h + static_cast<size_t>(t0) * hidden_size) : nullptr,
        (t0 == 0) ? shared_done_event : nullptr,
        output_fp32 + static_cast<size_t>(t0) * hidden_size, ws,
        workspace_bytes, cm, num_experts, top_k, hidden_size, intermediate_size,
        swiglu_limit, stream, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  return moe_mxfp4_qpn_forward_impl(
      sess, desc->hidden_states, desc->w13_qcodes, desc->w13_qscales,
      desc->w13_gscales, desc->w2_qcodes, desc->w2_qscales, desc->w2_gscales,
      desc->expert_ids, desc->expert_weights, desc->shared_out_fp16, nullptr,
      desc->output_fp32, desc->workspace, desc->workspace_bytes,
      desc->num_tokens, desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->swiglu_limit, stream);
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_forward_overlap_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  return moe_mxfp4_qpn_forward_impl(
      sess, desc->hidden_states, desc->w13_qcodes, desc->w13_qscales,
      desc->w13_gscales, desc->w2_qcodes, desc->w2_qscales, desc->w2_gscales,
      desc->expert_ids, desc->expert_weights, desc->shared_out_fp16,
      desc->shared_done_event, desc->output_fp32, desc->workspace,
      desc->workspace_bytes, desc->num_tokens, desc->num_experts, desc->top_k,
      desc->hidden_size, desc->intermediate_size, desc->swiglu_limit, stream);
}

extern "C" OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk_sqrtsoftplus_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t top_k = desc->top_k;
  if (num_tokens <= 0) return ONECAT_OK;
  if (desc->logits_fp32 == nullptr || desc->out_ids == nullptr ||
      desc->out_weights == nullptr || num_experts <= 0 || top_k <= 0 ||
      top_k > num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk_sqrtsoftplus_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_topk_sqrtsoftplus_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned blocks = static_cast<unsigned>(ceil_div(num_tokens, 8));
  if (num_experts == 384 && top_k == 6) {
    v41_router_topk_sqrtsoftplus_kernel<384, 6, false>
        <<<blocks, 256, 0, cu_stream>>>(
            desc->logits_fp32, desc->bias_fp32, desc->out_ids,
            desc->out_weights, num_tokens, desc->routed_scaling_factor,
            desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_sqrtsoftplus_kernel<384,6>");
  }
  if (num_experts == 128 && top_k == 3) {
    v41_router_topk_sqrtsoftplus_kernel<128, 3, false>
        <<<blocks, 256, 0, cu_stream>>>(
            desc->logits_fp32, desc->bias_fp32, desc->out_ids,
            desc->out_weights, num_tokens, desc->routed_scaling_factor,
            desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_sqrtsoftplus_kernel<128,3>");
  }
  moe_router_topk_sqrtsoftplus_generic_kernel<false>
      <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
          desc->logits_fp32, desc->bias_fp32, desc->out_ids, desc->out_weights,
          num_tokens, num_experts, top_k, desc->routed_scaling_factor,
          desc->norm_topk_prob);
  return check_kernel_launch(
      "moe_router_topk_sqrtsoftplus_generic_kernel<false>");
}

extern "C" OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t top_k = desc->top_k;
  if (num_tokens <= 0) return ONECAT_OK;
  if (desc->x_fp16 == nullptr || desc->w_fp16 == nullptr ||
      desc->ws_scores_fp32 == nullptr || desc->out_ids == nullptr ||
      desc->out_weights == nullptr || num_experts <= 0 || hidden_size <= 0 ||
      top_k <= 0 || top_k > num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_moe_router_gemv_topk_sqrtsoftplus_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* xh = static_cast<const half*>(desc->x_fp16);
  const auto* wh = static_cast<const half*>(desc->w_fp16);
  auto* pairs = reinterpret_cast<float2*>(desc->ws_scores_fp32);

  OnecatStatus st = ONECAT_OK;
  if (num_tokens <= 64 && (hidden_size & 255) == 0 && (num_experts & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(xh) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(wh) & 15u) == 0u)) {
    st = launch_v41_router_hmma_scores(xh, wh, desc->bias_fp32, pairs,
                                       num_tokens, num_experts, hidden_size,
                                       cu_stream);
  } else if ((hidden_size & 255) == 0) {
    const dim3 g1(static_cast<unsigned>(num_experts),
                  static_cast<unsigned>(
                      std::min(ceil_div(num_tokens, 8), 65535)));
    v41_router_gemv_scores_kernel<<<g1, 128, 0, cu_stream>>>(
        xh, wh, desc->bias_fp32, pairs, num_tokens, num_experts, hidden_size);
    st = check_kernel_launch("moe_router_gemv_scores_kernel");
  } else {
    const dim3 g1(static_cast<unsigned>(num_experts),
                  static_cast<unsigned>(std::min(num_tokens, 65535)));
    moe_router_gemv_scores_generic_kernel<<<g1, 256, 0, cu_stream>>>(
        xh, wh, desc->bias_fp32, pairs, num_tokens, num_experts, hidden_size);
    st = check_kernel_launch("moe_router_gemv_scores_kernel");
  }
  if (st != ONECAT_OK) return st;

  if (num_experts == 384 && top_k == 6) {
    v41_router_topk_sqrtsoftplus_kernel<384, 6, true>
        <<<static_cast<unsigned>(num_tokens), 32, 0, cu_stream>>>(
            desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
            num_tokens, desc->routed_scaling_factor, desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_precomputed<384,6>");
  }
  if (num_experts == 128 && top_k == 3) {
    v41_router_topk_sqrtsoftplus_kernel<128, 3, true>
        <<<static_cast<unsigned>(num_tokens), 32, 0, cu_stream>>>(
            desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
            num_tokens, desc->routed_scaling_factor, desc->norm_topk_prob);
    return check_kernel_launch("v41_router_topk_precomputed<128,3>");
  }
  moe_router_topk_sqrtsoftplus_generic_kernel<true>
      <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
          desc->ws_scores_fp32, nullptr, desc->out_ids, desc->out_weights,
          num_tokens, num_experts, top_k, desc->routed_scaling_factor,
          desc->norm_topk_prob);
  return check_kernel_launch(
      "moe_router_topk_sqrtsoftplus_generic_kernel<true>");
}
