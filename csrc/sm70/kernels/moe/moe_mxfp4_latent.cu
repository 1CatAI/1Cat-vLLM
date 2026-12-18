// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Native SM70 MXFP4/NVFP4 Non-Gated Clamped-ReLU^2
// 2-Matrix LatentMoE Kernels (Decode/Verify HMMA884 + Prefill BM64 HMMA884).
//
// Exact computation per token t and routed slot k in [0..top_k):
//   e = expert_ids[t, k],  w = expert_weights[t, k]
//   y = W1[e] @ x[t]                                        ([I])
//   a = max((limit > 0 ? limit * tanh(y / limit) : y), 0)^2 ([I], FP16)
//   out[t] = sum_k w * (W2[e] @ a)                          ([H], FP16/FP32)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
// Zero cudaMalloc / host sync (100% CUDA-Graph safe). lmem == 0B, regs <= 128.

#include "moe_fused_common.cuh"

#include <atomic>
#include <type_traits>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::moe_detail::launch_moe_count_experts;
using onecat::sm70::moe_detail::launch_moe_qpn_route_small_or_mid;
using onecat::sm70::moe_detail::launch_moe_scatter_slots;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

constexpr int kDecodeMaxTokens = 16;

// Exact Clamped Squared-ReLU activation:
//   limit > 0 -> max(limit * tanh(x / limit), 0)^2
//   limit <= 0 -> max(x, 0)^2
__device__ __forceinline__ float apply_clamped_relu2(float x, float limit) {
  const float c = (limit > 0.0f) ? (limit * tanhf(x / limit)) : x;
  const float p = fmaxf(c, 0.0f);
  return p * p;
}

__device__ __forceinline__ int fast_div_topk(int slot, int topk) {
  if (topk == 10) return slot / 10;
  if (topk == 8) return slot >> 3;
  if (topk == 6) return slot / 6;
  if (topk == 4) return slot >> 2;
  if (topk == 2) return slot >> 1;
  if (topk == 1) return slot;
  return slot / topk;
}

__device__ __forceinline__ uint2 load_u2_mode(const uint2* p, bool cache_l1) {
  return cache_l1 ? __ldg(p) : __ldcs(p);
}

template <bool IsNvfp4>
__device__ __forceinline__ float ep_scale_for_expert(const float* gscales,
                                                     int e) {
  if constexpr (IsNvfp4) {
    return ((gscales != nullptr) ? __ldg(gscales + e) : 1.0f) * 128.0f;
  } else {
    return __ldg(gscales + e) * 16384.0f;
  }
}

// Consumes 8 QPN-ordered E2M1 weights (`qword`, 1 `uint32_t`) against 8 FP16
// activations (`av`, 1 `uint4`) via two SM70 HMMA884 instructions, keeping
// peak temporary registers to 4 `half2` (zero spill at 4 CTAs/SM).
__device__ __forceinline__ void mma_k8_qpn(float c[8], uint32_t qword,
                                           half2 sc2, uint4 av) {
  half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  ONECAT_QPN_MMA_8N8K4(c, av.x, av.y,
                       *reinterpret_cast<const uint32_t*>(&b0),
                       *reinterpret_cast<const uint32_t*>(&b1));
  ONECAT_QPN_MMA_8N8K4(c, av.z, av.w,
                       *reinterpret_cast<const uint32_t*>(&b2),
                       *reinterpret_cast<const uint32_t*>(&b3));
}

// ============================================================================
// 1. Wide Route Planner Helpers (Prefill & Large-E / Large-S Fallback)
// ============================================================================

__global__ __launch_bounds__(256, 4) void moe_latent_compact_prefix_kernel(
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
__global__ __launch_bounds__(256, 4) void moe_latent_build_mtiles_kernel(
    const int32_t* __restrict__ goff, int num_groups,
    int32_t* __restrict__ tile_grp, int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_cnt) {
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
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

// ============================================================================
// 2. Decode / Verify HMMA884 QPN Kernel (M <= 16)
//    - Grid: (N/32, ngroups_max), 256 threads (8 warps K-split), 4 CTAs/SM
//      -> 320 CTAs/wave on 80-SM V100 (256 CTAs/wave on 64-SM Mini-PD),
//         saturating ALL SMs even for compact latent H = 768 (24 N-tiles)!
//    - Single __syncthreads() for cnt <= 8, bank-free swizzled 8 KiB SMEM
//      reduction (leaves 64 KiB L1 for hidden_states / inter_slots),
//      1-deep software prefetch, <= 64 regs, lmem == 0B.
//    - IsW1 == true : gathers x[slot / topk], fuses apply_clamped_relu2 into
//                     half inter_slots[slot, I].
//    - IsW1 == false: reads inter_slots[slot, I], writes FP32 down_slots[slot, H]
//                     (L2-resident for M <= 16 -> bit-exact deterministic sum).
// ============================================================================

template <bool IsW1, bool IsNvfp4>
__global__ __launch_bounds__(256, 4) void moe_latent_qpn_decode_gemm_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    void* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int N,
    int K, int topk, float clamp_limit) {
  __shared__ __align__(16) float cs[8][256];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int e = __ldg(gids + grp);
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int n_tiles = N >> 5;
  const int G = K >> 4;
  const int SG = K >> 5;
  const bool reuse_l1 = (cnt > 8);
  const size_t tile_base = static_cast<size_t>(e) * n_tiles + tile;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    tile_base * static_cast<size_t>(G) * 32u + lane;
  const uint8_t* sb =
      qscales + tile_base * static_cast<size_t>(IsNvfp4 ? G : SG) * 32u + lane;

  for (int base = 0; base < cnt; base += 8) {
    if (base > 0) __syncthreads();
    const int rows = min(8, cnt - base);
    const int si = (lane < rows) ? __ldg(perm + beg + base + lane) : -1;
    const int my_slot = __shfl_sync(0xFFFFFFFFu, si, r);
    const int src_row =
        (my_slot >= 0) ? (IsW1 ? fast_div_topk(my_slot, topk) : my_slot) : -1;
    const half* const xr =
        (src_row >= 0) ? (src_act + static_cast<size_t>(src_row) * K) : nullptr;

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;

    uint2 q0 = make_uint2(0u, 0u);
    uint2 q1 = make_uint2(0u, 0u);
    uint8_t sc0 = 0u;
    uint8_t sc1 = 0u;
    if (warp < SG) {
      q0 = load_u2_mode(cb + static_cast<size_t>(warp) * 64u, reuse_l1);
      q1 = load_u2_mode(cb + static_cast<size_t>(warp) * 64u + 32u, reuse_l1);
      if constexpr (IsNvfp4) {
        sc0 = __ldg(sb + static_cast<size_t>(warp) * 64u);
        sc1 = __ldg(sb + static_cast<size_t>(warp) * 64u + 32u);
      } else {
        sc0 = __ldg(sb + static_cast<size_t>(warp) * 32u);
      }
    }

#pragma unroll 1
    for (int sg = warp; sg < SG; sg += 8) {
      uint2 nq0 = make_uint2(0u, 0u);
      uint2 nq1 = make_uint2(0u, 0u);
      uint8_t nsc0 = 0u;
      uint8_t nsc1 = 0u;
      const int next_sg = sg + 8;
      if (next_sg < SG) {
        nq0 = load_u2_mode(cb + static_cast<size_t>(next_sg) * 64u, reuse_l1);
        nq1 = load_u2_mode(cb + static_cast<size_t>(next_sg) * 64u + 32u,
                           reuse_l1);
        if constexpr (IsNvfp4) {
          nsc0 = __ldg(sb + static_cast<size_t>(next_sg) * 64u);
          nsc1 = __ldg(sb + static_cast<size_t>(next_sg) * 64u + 32u);
        } else {
          nsc0 = __ldg(sb + static_cast<size_t>(next_sg) * 32u);
        }
      }

      const half2 sc2_0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sc0)
                                  : qpn_e8m0_to_half2(sc0);
      const half2 sc2_1 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sc1) : sc2_0;
      const int k0 = sg << 5;

      auto load_a = [&](int k_off) -> uint4 {
        return (xr != nullptr)
                   ? __ldg(reinterpret_cast<const uint4*>(xr + k_off))
                   : make_uint4(0u, 0u, 0u, 0u);
      };

      mma_k8_qpn(c, q0.x, sc2_0, load_a(k0 + 0));
      mma_k8_qpn(c, q0.y, sc2_0, load_a(k0 + 8));
      mma_k8_qpn(c, q1.x, sc2_1, load_a(k0 + 16));
      mma_k8_qpn(c, q1.y, sc2_1, load_a(k0 + 24));

      if (next_sg < SG) {
        q0 = nq0;
        q1 = nq1;
        sc0 = nsc0;
        if constexpr (IsNvfp4) sc1 = nsc1;
      }
    }

    const int qp = (lane >> 2) & 3;
    const int r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int r2 = r0 | 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int swz = (r0 & 1) << 2;
    float* wcs = cs[warp];
    *reinterpret_cast<float2*>(wcs + r0 * 32 + (col0 ^ swz)) =
        make_float2(c[0], c[1]);
    *reinterpret_cast<float2*>(wcs + r0 * 32 + ((col0 + 4) ^ swz)) =
        make_float2(c[4], c[5]);
    *reinterpret_cast<float2*>(wcs + r2 * 32 + (col0 ^ swz)) =
        make_float2(c[2], c[3]);
    *reinterpret_cast<float2*>(wcs + r2 * 32 + ((col0 + 4) ^ swz)) =
        make_float2(c[6], c[7]);
    __syncthreads();

    if (warp < rows) {
      const int idx = warp * 32 + (lane ^ ((warp & 1) << 2));
      const float sum = ((cs[0][idx] + cs[1][idx]) + (cs[2][idx] + cs[3][idx])) +
                        ((cs[4][idx] + cs[5][idx]) + (cs[6][idx] + cs[7][idx]));
      const float val = sum * ep_scale_for_expert<IsNvfp4>(gscales, e);
      const int out_slot = __ldg(perm + beg + base + warp);
      const size_t dst_idx = static_cast<size_t>(out_slot) * N +
                             static_cast<size_t>(tile) * 32u + lane;
      if constexpr (IsW1) {
        static_cast<half*>(dst_out)[dst_idx] =
            __float2half_rn(apply_clamped_relu2(val, clamp_limit));
      } else {
        static_cast<float*>(dst_out)[dst_idx] = val;
      }
    }
  }
}

// ============================================================================
// 3. Prefill Adaptive-MB BM=64 BN=128 BK=64 Volta HMMA884 QPN Kernel (M > 16)
//    - 128 threads (4 warps, 1 N-tile/warp), 4 CTAs/SM, <= 128 regs, lmem == 0B.
//    - IsW1 == true : gathers x[perm[pos] / topk], runs 2-pass FP32 SMEM
//      epilogue (reusing As[] with 0 extra SMEM) fusing apply_clamped_relu2
//      directly into sorted half inter_sorted[pos, I] (0 extra launches!).
//    - IsW1 == false: reads inter_sorted[pos, I], writes coalesced 128-bit
//      half down_sorted[pos, H].
// ============================================================================

template <bool IsW1, bool IsNvfp4>
__global__ __launch_bounds__(128, 4) void moe_latent_pf_bm64_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk,
    float clamp_limit) {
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
  static_assert(32 * 132 * sizeof(float) <= sizeof(As),
                "FP32 32-row epilogue scratch must fit in As");
  static_assert(64 * 136 * sizeof(half) <= sizeof(As),
                "FP16 64-row epilogue scratch must fit in As");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      xrows[tid] =
          IsW1 ? (src_act +
                  static_cast<size_t>(fast_div_topk(perm[pos], topk)) * K)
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
                         : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales +
      w_row * static_cast<size_t>(IsNvfp4 ? (K >> 4) : (K >> 5)) * 32u + lane;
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
    uint2 qa0 = valid ? __ldcs(cb) : make_uint2(0u, 0u);
    uint8_t sa0 = valid ? __ldg(sb) : 0u;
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
                            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 16][ac]) =
            (p1 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p1 + nk + ac))
                            : make_uint4(0u, 0u, 0u, 0u);
      }

      if (valid) {
        const half2 sca0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa0)
                                   : qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldcs(cb + 32);
        const uint8_t sa1 = IsNvfp4 ? __ldg(sb + 32) : 0u;
        const half* as0 = &As[cur][r][0];
        run_sub(as0, qa0.x, sca0, mb_tag);
        run_sub(as0 + 8, qa0.y, sca0, mb_tag);
        qa0 = __ldcs(cb + 64);
        sa0 = __ldg(sb + (IsNvfp4 ? 64 : 32));
        const half2 sca1 =
            IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa1) : sca0;
        run_sub(as0 + 16, qa1.x, sca1, mb_tag);
        run_sub(as0 + 24, qa1.y, sca1, mb_tag);
      }

      if (has_nxt) {
        const int nk = (ks + 1) << 6;
        const half* p2 = xrows[ar0 + 32];
        const half* p3 = xrows[ar0 + 48];
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 32][ac]) =
            (p2 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p2 + nk + ac))
                            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&As[nxt_b][ar0 + 48][ac]) =
            (p3 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p3 + nk + ac))
                            : make_uint4(0u, 0u, 0u, 0u);
      }

      if (valid) {
        const half2 sca0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa0)
                                   : qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldcs(cb + 96);
        const uint8_t sa1 = IsNvfp4 ? __ldg(sb + 96) : 0u;
        const half* as1 = &As[cur][r][32];
        run_sub(as1, qa0.x, sca0, mb_tag);
        run_sub(as1 + 8, qa0.y, sca0, mb_tag);
        if (has_nxt) {
          qa0 = __ldcs(cb + 128);
          sa0 = __ldg(sb + (IsNvfp4 ? 128 : 64));
        }
        const half2 sca1 =
            IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa1) : sca0;
        run_sub(as1 + 16, qa1.x, sca1, mb_tag);
        run_sub(as1 + 24, qa1.y, sca1, mb_tag);
      }
      cb += 128;
      sb += (IsNvfp4 ? 128 : 64);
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
  const float ep_sc = ep_scale_for_expert<IsNvfp4>(gscales, e_ep);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int bn_base = bx_n * 128;

  if constexpr (IsW1) {
    // 2-pass FP32 SMEM epilogue: stages 32 rows at a time in full FP32 inside
    // As[] so `apply_clamped_relu2` runs without holding all 64 accumulators
    // live across `tanhf` (keeps regs <= 128, lmem == 0B, zero extra launch!).
    constexpr int CS_F32_STRIDE = 132;
    float* cs_f32 = reinterpret_cast<float*>(&As[0][0][0]);
    const int c_loc = wn_ep * 32 + qp_ep * 8;
    const int ac = lane * 4;

    auto flush_w1_half = [&](auto mb_base_tag, int row_base, int pass_rows) {
      constexpr int MB_BASE = decltype(mb_base_tag)::value;
      __syncthreads();
      if (valid) {
#pragma unroll
        for (int mbl = 0; mbl < 4; ++mbl) {
          const int mb = MB_BASE + mbl;
          const int r0 = mbl * 8 + row_a;
          const int r2 = r0 + 2;
          if (r0 < pass_rows) {
            float* dst = cs_f32 + r0 * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a) =
                make_float2(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) =
                make_float2(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
          }
          if (r2 < pass_rows) {
            float* dst = cs_f32 + r2 * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a) =
                make_float2(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) =
                make_float2(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
          }
        }
      }
      __syncthreads();
      if (bn_base + ac < N) {
        for (int ar = wn_ep; ar < pass_rows; ar += WN) {
          const float4 v = *reinterpret_cast<const float4*>(
              cs_f32 + ar * CS_F32_STRIDE + ac);
          const half2 h01 =
              __floats2half2_rn(apply_clamped_relu2(v.x, clamp_limit),
                                apply_clamped_relu2(v.y, clamp_limit));
          const half2 h23 =
              __floats2half2_rn(apply_clamped_relu2(v.z, clamp_limit),
                                apply_clamped_relu2(v.w, clamp_limit));
          const uint2 packed =
              make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
          *reinterpret_cast<uint2*>(
              dst_out + static_cast<size_t>(beg_base_ep + row_base + ar) * N +
              bn_base + ac) = packed;
        }
      }
    };

    flush_w1_half(std::integral_constant<int, 0>{}, 0, min(32, rows_ep));
    if (rows_ep > 32) {
      flush_w1_half(std::integral_constant<int, 4>{}, 32, rows_ep - 32);
    }
  } else {
    constexpr int CS_STRIDE = 136;
    __syncthreads();
    half* cs = &As[0][0][0];
    if (valid) {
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
  }
}

// ============================================================================
// 4. Deterministic Weighted Route-Sum (Zero Atomics, FP16 or FP32 Output)
// ============================================================================

template <bool DownIsFp32, bool OutFp32>
__global__ __launch_bounds__(64, 8) void moe_latent_route_sum_kernel(
    const void* __restrict__ down_slots, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int32_t* __restrict__ inv_perm, void* __restrict__ output,
    int num_tokens, int num_experts, int top_k, int hidden_size) {
  const int col4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int col = col4 * 4;
  if (col >= hidden_size) return;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
      const size_t slot = base_slot + k;
      int32_t row_idx = -1;
      if constexpr (DownIsFp32) {
        const int32_t e = __ldg(expert_ids + slot);
        if (e < 0 || e >= num_experts) continue;
        row_idx = static_cast<int32_t>(slot);
      } else {
        row_idx = __ldg(inv_perm + slot);
        if (row_idx < 0) continue;
      }
      const float w = __ldg(expert_weights + slot);
      if constexpr (DownIsFp32) {
        const auto* down_f32 = static_cast<const float*>(down_slots);
        const float4 d = __ldg(reinterpret_cast<const float4*>(
            down_f32 + static_cast<size_t>(row_idx) * hidden_size + col));
        sum.x = fmaf(w, d.x, sum.x);
        sum.y = fmaf(w, d.y, sum.y);
        sum.z = fmaf(w, d.z, sum.z);
        sum.w = fmaf(w, d.w, sum.w);
      } else {
        const auto* down_h = static_cast<const half*>(down_slots);
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(
            down_h + static_cast<size_t>(row_idx) * hidden_size + col));
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        sum.x = fmaf(w, a.x, sum.x);
        sum.y = fmaf(w, a.y, sum.y);
        sum.z = fmaf(w, b.x, sum.z);
        sum.w = fmaf(w, b.y, sum.w);
      }
    }
    const size_t out_off = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OutFp32) {
      *reinterpret_cast<float4*>(static_cast<float*>(output) + out_off) = sum;
    } else {
      const half2 h01 = __floats2half2_rn(sum.x, sum.y);
      const half2 h23 = __floats2half2_rn(sum.z, sum.w);
      *reinterpret_cast<uint2*>(static_cast<half*>(output) + out_off) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
  }
}

// ============================================================================
// 5. Exact Workspace Sizing & Chunked Host Dispatcher
// ============================================================================

inline size_t latent_chunk_workspace_bytes(int M, int E, int top_k, int H,
                                           int I) {
  const size_t S = static_cast<size_t>(M) * static_cast<size_t>(top_k);
  const size_t ngroups_max = std::min(S, static_cast<size_t>(E));
  const bool use_decode = (M <= kDecodeMaxTokens);

  const size_t inter_bytes = align_up_size(S * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      S * H * (use_decode ? sizeof(float) : sizeof(half)), 256u);
  const size_t perm_bytes = align_up_size(S * sizeof(int32_t), 256u);
  const size_t gids_bytes = align_up_size(ngroups_max * sizeof(int32_t), 256u);
  const size_t goff_bytes =
      align_up_size((ngroups_max + 1u) * sizeof(int32_t), 256u);

  if (use_decode) {
    const bool wide_route = !(S <= 64u || (S <= 512u && E <= 512));
    const size_t wide_bytes =
        wide_route
            ? (2u * align_up_size(static_cast<size_t>(E) * sizeof(int32_t),
                                  256u))
            : 0u;
    return inter_bytes + down_bytes + perm_bytes + gids_bytes + goff_bytes +
           wide_bytes;
  }

  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t cursors_bytes = counts_bytes;
  const size_t inv_perm_bytes = perm_bytes;
  const size_t mt64 = (S + 63u) / 64u + ngroups_max;
  const size_t mtile_bytes =
      2u * align_up_size(mt64 * sizeof(int32_t), 256u) + 256u;
  return inter_bytes + down_bytes + counts_bytes + cursors_bytes + gids_bytes +
         goff_bytes + perm_bytes + inv_perm_bytes + mtile_bytes;
}

inline bool latent_chunk_grid_ok(int M, int E, int top_k) {
  const size_t S = static_cast<size_t>(M) * static_cast<size_t>(top_k);
  const size_t ngroups_max = std::min(S, static_cast<size_t>(E));
  if (S > static_cast<size_t>(INT32_MAX / 2)) return false;
  if (M <= kDecodeMaxTokens) {
    return ngroups_max <= 65535u;
  }
  const size_t mt64 = (S + 63u) / 64u + ngroups_max;
  return mt64 <= 65535u;
}

template <bool IsW1, bool IsNvfp4>
inline void ensure_pf_bm64_max_smem() {
  static std::atomic<uint32_t> carve_mask{0u};
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  const uint32_t dbit =
      (cur_dev >= 0 && cur_dev < 32) ? (1u << cur_dev) : 0u;
  if (dbit == 0u ||
      (carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    (void)cudaFuncSetAttribute(moe_latent_pf_bm64_kernel<IsW1, IsNvfp4>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (dbit != 0u) carve_mask.fetch_or(dbit, std::memory_order_relaxed);
  }
}

template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_run_chunk(
    const half* hidden, const uint8_t* w1_qcodes, const uint8_t* w1_qscales,
    const float* w1_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights, void* output,
    uint8_t* ws, int M, int E, int top_k, int H, int I, float clamp_limit,
    cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const bool use_decode = (M <= kDecodeMaxTokens);
  OnecatStatus st = ONECAT_OK;

  const size_t inter_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      static_cast<size_t>(S) * H * (use_decode ? sizeof(float) : sizeof(half)),
      256u);
  const size_t perm_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t gids_bytes =
      align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
  const size_t goff_bytes = align_up_size(
      static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);

  size_t off = 0;
  auto* inter_buf = reinterpret_cast<half*>(ws + off);
  off += inter_bytes;
  void* down_buf = ws + off;
  off += down_bytes;
  auto* gids = reinterpret_cast<int32_t*>(ws + off);
  off += gids_bytes;
  auto* goff = reinterpret_cast<int32_t*>(ws + off);
  off += goff_bytes;
  auto* perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;

  if (use_decode) {
    if (S <= 64 || (S <= 512 && E <= 512)) {
      st = launch_moe_qpn_route_small_or_mid(expert_ids, perm, gids, goff, S, E,
                                             ngroups_max, cu_stream);
      if (st != ONECAT_OK) return st;
    } else {
      const size_t e_bytes =
          align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
      auto* counts = reinterpret_cast<int32_t*>(ws + off);
      off += e_bytes;
      auto* cursors = reinterpret_cast<int32_t*>(ws + off);

      st = onecat::detail::check_cuda(
          cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                          cu_stream),
          "moe_latent cudaMemsetAsync(counts)");
      if (st != ONECAT_OK) return st;

      st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
      if (st != ONECAT_OK) return st;

      moe_latent_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
          counts, cursors, gids, goff, E, ngroups_max);
      st = check_kernel_launch("moe_latent_compact_prefix_kernel");
      if (st != ONECAT_OK) return st;

      st = launch_moe_scatter_slots(expert_ids, cursors, perm, nullptr, S, E,
                                    cu_stream);
      if (st != ONECAT_OK) return st;
    }

    const dim3 grid_w1(static_cast<unsigned>(I >> 5),
                       static_cast<unsigned>(ngroups_max));
    moe_latent_qpn_decode_gemm_kernel<true, IsNvfp4>
        <<<grid_w1, 256, 0, cu_stream>>>(w1_qcodes, w1_qscales, w1_gscales,
                                         hidden, inter_buf, perm, gids, goff, I,
                                         H, top_k, clamp_limit);
    st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w1)");
    if (st != ONECAT_OK) return st;

    const dim3 grid_w2(static_cast<unsigned>(H >> 5),
                       static_cast<unsigned>(ngroups_max));
    moe_latent_qpn_decode_gemm_kernel<false, IsNvfp4>
        <<<grid_w2, 256, 0, cu_stream>>>(w2_qcodes, w2_qscales, w2_gscales,
                                         inter_buf, down_buf, perm, gids, goff,
                                         H, I, top_k, 0.0f);
    st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w2)");
    if (st != ONECAT_OK) return st;

    const dim3 grid_sum(static_cast<unsigned>(ceil_div(H / 4, 64)),
                        static_cast<unsigned>(M));
    moe_latent_route_sum_kernel<true, OutFp32><<<grid_sum, 64, 0, cu_stream>>>(
        down_buf, expert_ids, expert_weights, nullptr, output, M, E, top_k, H);
    return check_kernel_launch("moe_latent_route_sum_kernel(decode)");
  }

  // Prefill path (M > 16): wide planner + BM64xBN128xBK64 Volta HMMA884
  // with fused clamped-ReLU^2 W1 epilogue + zero-atomic route-sum.
  const size_t e_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += e_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += e_bytes;
  auto* inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;

  const int mt64 = (S + 63) / 64 + ngroups_max;
  const size_t tg_bytes =
      align_up_size(static_cast<size_t>(mt64) * sizeof(int32_t), 256u);
  auto* tile_grp = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_base = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off);

  st = onecat::detail::check_cuda(
      cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                      cu_stream),
      "moe_latent cudaMemsetAsync(counts)");
  if (st != ONECAT_OK) return st;

  st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
  if (st != ONECAT_OK) return st;

  moe_latent_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
      counts, cursors, gids, goff, E, ngroups_max);
  st = check_kernel_launch("moe_latent_compact_prefix_kernel");
  if (st != ONECAT_OK) return st;

  st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                cu_stream);
  if (st != ONECAT_OK) return st;

  st = onecat::detail::check_cuda(
      cudaMemsetAsync(tile_cnt, 0, sizeof(int32_t), cu_stream),
      "moe_latent cudaMemsetAsync(tile_cnt)");
  if (st != ONECAT_OK) return st;

  moe_latent_build_mtiles_kernel<64>
      <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
         cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
  st = check_kernel_launch("moe_latent_build_mtiles_kernel(64)");
  if (st != ONECAT_OK) return st;

  ensure_pf_bm64_max_smem<true, IsNvfp4>();
  ensure_pf_bm64_max_smem<false, IsNvfp4>();

  const dim3 grid_w1(static_cast<unsigned>(((I >> 5) + 3) / 4),
                     static_cast<unsigned>(mt64));
  moe_latent_pf_bm64_kernel<true, IsNvfp4><<<grid_w1, 128, 0, cu_stream>>>(
      w1_qcodes, w1_qscales, w1_gscales, hidden, inter_buf, perm, gids, goff,
      tile_grp, tile_base, tile_cnt, I, H, top_k, clamp_limit);
  st = check_kernel_launch("moe_latent_pf_bm64_kernel(w1)");
  if (st != ONECAT_OK) return st;

  const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4),
                     static_cast<unsigned>(mt64));
  moe_latent_pf_bm64_kernel<false, IsNvfp4><<<grid_w2, 128, 0, cu_stream>>>(
      w2_qcodes, w2_qscales, w2_gscales, inter_buf,
      static_cast<half*>(down_buf), perm, gids, goff, tile_grp, tile_base,
      tile_cnt, H, I, top_k, 0.0f);
  st = check_kernel_launch("moe_latent_pf_bm64_kernel(w2)");
  if (st != ONECAT_OK) return st;

  const dim3 grid_sum(static_cast<unsigned>(ceil_div(H / 4, 64)),
                      static_cast<unsigned>(std::min(M, 65535)));
  moe_latent_route_sum_kernel<false, OutFp32><<<grid_sum, 64, 0, cu_stream>>>(
      down_buf, expert_ids, expert_weights, inv_perm, output, M, E, top_k, H);
  return check_kernel_launch("moe_latent_route_sum_kernel(prefill)");
}

template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_forward_dispatch(const OnecatMoeMxfp4LatentDesc* desc,
                                         cudaStream_t cu_stream) {
  const int M = desc->num_tokens;
  const int E = desc->num_experts;
  const int top_k = desc->top_k;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const size_t ws_bytes = desc->workspace_bytes;

  // Binary search largest chunk cm in [1..M] fitting workspace & CUDA grid.
  const size_t min_need = latent_chunk_workspace_bytes(1, E, top_k, H, I);
  if (ws_bytes < min_need || !latent_chunk_grid_ok(1, E, top_k)) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "onecat_moe_mxfp4_qpn_latent_forward: workspace too small "
                  "(got %zu B, need >= %zu B for 1 token)",
                  ws_bytes, min_need);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  int max_chunk = M;
  if (latent_chunk_workspace_bytes(M, E, top_k, H, I) > ws_bytes ||
      !latent_chunk_grid_ok(M, E, top_k)) {
    // Note: decode (M <= 16) uses FP32 down_slots while prefill (M > 16) uses
    // FP16 down_slots + metadata; check both regimes monotonically.
    int best = 1;
    // Check decode range [1..min(M, kDecodeMaxTokens)]
    {
      int lo = 1;
      int hi = std::min(M, kDecodeMaxTokens);
      while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (latent_chunk_workspace_bytes(mid, E, top_k, H, I) <= ws_bytes &&
            latent_chunk_grid_ok(mid, E, top_k)) {
          best = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
    }
    // Check prefill range [kDecodeMaxTokens + 1..M]
    if (M > kDecodeMaxTokens) {
      int lo = kDecodeMaxTokens + 1;
      int hi = M;
      while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (latent_chunk_workspace_bytes(mid, E, top_k, H, I) <= ws_bytes &&
            latent_chunk_grid_ok(mid, E, top_k)) {
          if (mid > best) best = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
    }
    max_chunk = best;
  }

  const auto* x_h = static_cast<const half*>(desc->hidden_states);
  const auto* w1c = static_cast<const uint8_t*>(desc->w1_qcodes);
  const auto* w1s = static_cast<const uint8_t*>(desc->w1_qscales);
  const auto* w2c = static_cast<const uint8_t*>(desc->w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(desc->w2_qscales);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  const size_t out_elem_bytes = OutFp32 ? sizeof(float) : sizeof(half);

  for (int t0 = 0; t0 < M; t0 += max_chunk) {
    const int cm = std::min(max_chunk, M - t0);
    // Guard against tail cm landing in decode regime when workspace only fit
    // prefill's FP16 down_buf for larger cm (extremely rare edge case):
    if (latent_chunk_workspace_bytes(cm, E, top_k, H, I) > ws_bytes) {
      int sub_chunk = 1;
      int lo = 1, hi = cm;
      while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (latent_chunk_workspace_bytes(mid, E, top_k, H, I) <= ws_bytes &&
            latent_chunk_grid_ok(mid, E, top_k)) {
          sub_chunk = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      for (int st0 = 0; st0 < cm; st0 += sub_chunk) {
        const int scm = std::min(sub_chunk, cm - st0);
        const int tok_off = t0 + st0;
        void* out_ptr = static_cast<uint8_t*>(desc->output) +
                        static_cast<size_t>(tok_off) * H * out_elem_bytes;
        OnecatStatus st = moe_latent_run_chunk<IsNvfp4, OutFp32>(
            x_h + static_cast<size_t>(tok_off) * H, w1c, w1s, desc->w1_gscales,
            w2c, w2s, desc->w2_gscales,
            desc->expert_ids + static_cast<size_t>(tok_off) * top_k,
            desc->expert_weights + static_cast<size_t>(tok_off) * top_k,
            out_ptr, ws, scm, E, top_k, H, I, desc->clamp_limit, cu_stream);
        if (st != ONECAT_OK) return st;
      }
      continue;
    }

    void* out_ptr = static_cast<uint8_t*>(desc->output) +
                    static_cast<size_t>(t0) * H * out_elem_bytes;
    OnecatStatus st = moe_latent_run_chunk<IsNvfp4, OutFp32>(
        x_h + static_cast<size_t>(t0) * H, w1c, w1s, desc->w1_gscales, w2c, w2s,
        desc->w2_gscales, desc->expert_ids + static_cast<size_t>(t0) * top_k,
        desc->expert_weights + static_cast<size_t>(t0) * top_k, out_ptr, ws, cm,
        E, top_k, H, I, desc->clamp_limit, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_latent_forward(
    const OnecatMoeMxfp4LatentDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0 ||
      (desc->hidden_size % 64) != 0 || (desc->intermediate_size % 64) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: invalid dimensions "
        "(requires H%64==0 and I%64==0)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->scale_mode != 0 && desc->scale_mode != 1) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: unsupported scale_mode "
        "(expected 0=MXFP4_E8M0_32 or 1=NVFP4_FP8_16)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w1_qcodes == nullptr ||
      desc->w1_qscales == nullptr || desc->w2_qcodes == nullptr ||
      desc->w2_qscales == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->scale_mode == 0 &&
      (desc->w1_gscales == nullptr || desc->w2_gscales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null gscales in MXFP4 mode");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dg.err, "onecat_moe_mxfp4_qpn_latent_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->scale_mode == 0) {
    if (desc->out_fp32) {
      return moe_latent_forward_dispatch<false, true>(desc, cu_stream);
    }
    return moe_latent_forward_dispatch<false, false>(desc, cu_stream);
  }
  if (desc->out_fp32) {
    return moe_latent_forward_dispatch<true, true>(desc, cu_stream);
  }
  return moe_latent_forward_dispatch<true, false>(desc, cu_stream);
}
