// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Native MXFP4 QPN Prepack & Fused Decode Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "moe_fused_common.cuh"
#include <atomic>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;
using onecat::sm70::moe_detail::qpn_permute_nibbles_even_odd;

// Pass 1 of QPN prepack: per-expert E8M0 scale rebase into FP16 normal window
// [113..142] so `e8m0_to_half2(b') * (gscale * 2^14)` is 100% exact in FP16.
__global__ __launch_bounds__(256) void moe_qpn_find_e8m0_shift_kernel(
    const uint8_t* __restrict__ scales_in, int32_t* __restrict__ shifts_out,
    float* __restrict__ gscales_out, int num_experts, size_t elems_per_expert) {
  const int e = blockIdx.x;
  if (e >= num_experts) return;

  const uint8_t* ptr = scales_in + static_cast<size_t>(e) * elems_per_expert;
  int lo = 255;
  int hi = 0;
  for (size_t i = threadIdx.x; i < elems_per_expert; i += blockDim.x) {
    const int v = static_cast<int>(ptr[i]);
    if (v > 0 && v < 255) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  __shared__ int s_lo[8];
  __shared__ int s_hi[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_lo[warp] = lo;
    s_hi[warp] = hi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int glo = 255;
    int ghi = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_lo[w] < glo) glo = s_lo[w];
      if (s_hi[w] > ghi) ghi = s_hi[w];
    }
    int shift = 0;
    if (glo <= ghi) {
      // Rebase so the expert's maximum finite E8M0 scale lands at 142 (2^15).
      // Keeps qpn_e8m0_to_half2(sr) <= 32768.0 (never overflows FP16 even for
      // raw E8M0 s >= 129) while gscales_out[e] * 2^14 is applied in FP32.
      shift = 142 - ghi;
    }
    shifts_out[e] = shift;
    gscales_out[e] = ldexpf(1.0f, -shift);
  }
}

// Pass 2 of QPN prepack: permute [batch_e, N, K/2] codes + [batch_e, N, K/32]
// scales into QPN fragment layout into scratch buffers.
__global__ __launch_bounds__(128) void moe_qpn_prepack_batch_kernel(
    const uint8_t* __restrict__ codes_in, const uint8_t* __restrict__ scales_in,
    const int32_t* __restrict__ shifts, uint8_t* __restrict__ codes_out,
    uint8_t* __restrict__ scales_out, int e_beg, int batch_e, int N, int K) {
  const int e_loc = blockIdx.y;
  if (e_loc >= batch_e) return;
  const int e = e_beg + e_loc;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_tiles = N >> 5;
  const int G = K >> 4;
  const int SG = K >> 5;
  const int unit = blockIdx.x * 4 + warp;
  if (unit >= n_tiles * G) return;

  const int tile = unit / G;
  const int cg = unit % G;
  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row = tile * 32 + col;

  const uint2 raw = *reinterpret_cast<const uint2*>(
      codes_in + (static_cast<size_t>(e) * N + row) * (K >> 1) +
      static_cast<size_t>(cg) * 8);
  const uint2 packed = make_uint2(qpn_permute_nibbles_even_odd(raw.x),
                                  qpn_permute_nibbles_even_odd(raw.y));
  const size_t dst_code_idx =
      ((static_cast<size_t>(e_loc) * n_tiles + tile) * G + cg) * 32 + lane;
  reinterpret_cast<uint2*>(codes_out)[dst_code_idx] = packed;

  if ((cg & 1) == 0) {
    const int sg = cg >> 1;
    const uint8_t s =
        scales_in[(static_cast<size_t>(e) * N + row) * SG + sg];
    const int shift = shifts[e];
    uint8_t sr = 0u;
    if (s == 255u) {
      sr = 255u;
    } else if (s > 0u) {
      const int v = static_cast<int>(s) + shift;
      if (v >= 103) {
        sr = static_cast<uint8_t>(v > 254 ? 254 : v);
      }
    }
    const size_t dst_sc_idx =
        ((static_cast<size_t>(e_loc) * n_tiles + tile) * SG + sg) * 32 + lane;
    scales_out[dst_sc_idx] = sr;
  }
}

// Parallel 2-warp first-occurrence route planner for decode/verify (S <= 64).
// 3 barriers total (~3 us vs 24.4 us serial), exact first-occurrence order!
__global__ __launch_bounds__(64, 8) void moe_qpn_route_plan_small_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  __shared__ int32_t s_ids[64];
  __shared__ int32_t s_gid_idx[64];
  __shared__ int32_t s_goff_head[64];
  __shared__ int32_t s_w0_heads;
  __shared__ int32_t s_w0_cnt;
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int32_t my_e = -1;
  if (tid < S) {
    const int32_t e = __ldg(expert_ids + tid);
    my_e = (e >= 0 && e < E) ? e : -1;
  }
  s_ids[tid] = my_e;
  __syncthreads();

  int first_idx = tid;
  int rank_in_grp = 0;
  int grp_cnt = 0;
  if (my_e >= 0) {
    for (int j = 0; j < S; ++j) {
      if (s_ids[j] == my_e) {
        if (j < first_idx) first_idx = j;
        if (j < tid) ++rank_in_grp;
        ++grp_cnt;
      }
    }
  }
  const bool is_head = (my_e >= 0) && (first_idx == tid);
  int head_val = is_head ? 1 : 0;
  int cnt_val = is_head ? grp_cnt : 0;

  // 2-warp inclusive prefix sum of head_val & cnt_val across 64 lanes.
  int h_inc = head_val;
  int c_inc = cnt_val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int nh = __shfl_up_sync(0xFFFFFFFFu, h_inc, off);
    const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
    if (lane >= off) {
      h_inc += nh;
      c_inc += nc;
    }
  }
  if (warp == 0 && lane == 31) {
    s_w0_heads = h_inc;
    s_w0_cnt = c_inc;
  }
  __syncthreads();

  const int h_base = (warp == 1) ? s_w0_heads : 0;
  const int c_base = (warp == 1) ? s_w0_cnt : 0;
  const int h_exc = h_base + h_inc - head_val;
  const int c_exc = c_base + c_inc - cnt_val;
  s_gid_idx[tid] = h_exc;
  s_goff_head[tid] = c_exc;
  if (warp == 1 && lane == 31) {
    s_tot_ng = h_base + h_inc;
    s_tot_pos = c_base + c_inc;
  }
  __syncthreads();

  if (my_e >= 0) {
    const int base = s_goff_head[first_idx];
    perm[base + rank_in_grp] = tid;
    if (is_head) {
      const int g = s_gid_idx[tid];
      gids[g] = my_e;
      goff[g] = base;
    }
  }
  const int tot_ng = s_tot_ng;
  const int tot_pos = s_tot_pos;
  for (int g = tot_ng + tid; g <= ngroups_max; g += 64) {
    goff[g] = tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

// Fast single-CTA parallel route planner for mid-batch decode/verify
// (64 < S <= 512, E <= 512): zeroes SMEM counts, computes histogram, runs
// 256-thread warp-prefix compaction into gids/goff, and scatters perm in 1
// launch with zero cudaMemsetAsync and zero global count/cursor traffic.
__global__ __launch_bounds__(256, 4) void moe_qpn_route_plan_mid_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int e = tid; e < E; e += 256) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < S; i += 256) {
    const int32_t e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int prev_ng = 0;
  int prev_pos = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tid;
    const int c = (e < E) ? s_cnt[e] : 0;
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

    if (e < E) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      s_cur[e] = p_exc;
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

  for (int i = tid; i < S; i += 256) {
    const int32_t e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = i;
    }
  }
}

// Parallel 256-thread compact prefix sum for wide route planner (S > 512):
// packs active experts into gids[0..n_active-1] and goff[0..ngroups_max]
// with empty padding groups (~15x faster than single-thread loop).

template <int XCH>
__global__ __launch_bounds__(256) void moe_qpn_w13_swiglu_k5120_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    const float* __restrict__ probs, half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, int intermediate, int topk,
    float swiglu_limit) {
  constexpr int K = 5120;
  constexpr int SPLITK = 4;
  constexpr int MMAX = 8;
  constexpr int XROW = XCH * 16 + 8;
  constexpr int XV = XCH * 2;
  constexpr int XPL = XV * MMAX / 32;
  constexpr int XS_BYTES = SPLITK * 2 * MMAX * XROW * 2;
  constexpr int CS_BYTES = 2 * SPLITK * 256 * 4;
  __shared__ const half* xrows[MMAX];
  __shared__ int32_t slots[MMAX];
  __shared__ float prob_sh[MMAX];
  __shared__ __align__(16) unsigned char
      smem[XS_BYTES > CS_BYTES ? XS_BYTES : CS_BYTES];
  auto xs = reinterpret_cast<half(*)[2][MMAX][XROW]>(smem);
  auto cs = reinterpret_cast<float (*)[256]>(smem);

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];
  const int N = 2 * intermediate;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int proj = warp / SPLITK;
  const int local_warp = warp % SPLITK;
  const int tile = blockIdx.x + proj * (intermediate >> 5);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int G = K >> 4;
  constexpr int Gq = G / SPLITK;
  constexpr int SG = G >> 1;
  const int g0 = local_warp * Gq;
  const int gend = g0 + Gq;

  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 + lane;
  const uint8_t* sb =
      qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;

  uint2 qv[XCH];
  uint8_t sv[XCH / 2];
  auto load_weights = [&](int gc) {
#pragma unroll
    for (int gi = 0; gi < XCH; ++gi) {
      qv[gi] = __ldcs(cb + static_cast<size_t>(gc + gi) * 32);
    }
#pragma unroll
    for (int si = 0; si < XCH / 2; ++si) {
      sv[si] = __ldg(sb + static_cast<size_t>((gc >> 1) + si) * 32);
    }
  };
  load_weights(g0);

  for (int base = 0; base < cnt; base += MMAX) {
    const int rows = min(MMAX, cnt - base);
    __syncthreads();
    if (threadIdx.x < MMAX) {
      const int m = threadIdx.x;
      const int slot = (m < rows) ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + static_cast<size_t>(slot / topk) * K;
      prob_sh[m] = (m < rows) ? probs[slot] : 0.0f;
    }
    __syncthreads();
    if (base > 0) load_weights(g0);

    uint4 xp[XPL];
    auto load_x = [&](int gc) {
#pragma unroll
      for (int i = 0; i < XPL; ++i) {
        const int idx = lane + 32 * i;
        const int row = idx / XV;
        const int piece = idx % XV;
        const int k = gc * 16 + piece * 8;
        xp[i] = (row < rows)
                    ? *reinterpret_cast<const uint4*>(xrows[row] + k)
                    : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_x = [&](int buf) {
#pragma unroll
      for (int i = 0; i < XPL; ++i) {
        const int idx = lane + 32 * i;
        const int row = idx / XV;
        const int piece = idx % XV;
        *reinterpret_cast<uint4*>(&xs[local_warp][buf][row][piece * 8]) = xp[i];
      }
    };
    if (proj == 0) {
      load_x(g0);
      store_x(0);
    }
    __syncthreads();

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;
    int buf = 0;
    for (int gc = g0; gc < gend; gc += XCH) {
      uint2 q[XCH];
      uint8_t sc[XCH / 2];
#pragma unroll
      for (int gi = 0; gi < XCH; ++gi) q[gi] = qv[gi];
#pragma unroll
      for (int si = 0; si < XCH / 2; ++si) sc[si] = sv[si];
      const bool more = (gc + XCH) < gend;
      if (more) {
        load_weights(gc + XCH);
        if (proj == 0) load_x(gc + XCH);
      }
#pragma unroll
      for (int gi = 0; gi < XCH; ++gi) {
        const half2 sc2 = qpn_e8m0_to_half2(sc[gi >> 1]);
        half2 b0, b1, b2, b3, b4, b5, b6, b7;
        qpn_dequant8_tm(q[gi].x, sc2, b0, b1, b2, b3);
        qpn_dequant8_tm(q[gi].y, sc2, b4, b5, b6, b7);
        const uint4 a01 =
            *reinterpret_cast<const uint4*>(&xs[local_warp][buf][r][gi * 16]);
        const uint4 a23 = *reinterpret_cast<const uint4*>(
            &xs[local_warp][buf][r][gi * 16 + 8]);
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
      if (more) {
        if (proj == 0) store_x(buf ^ 1);
        __syncthreads();
        buf ^= 1;
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    const float ep_sc = gscales[e] * 16384.0f;
    for (int t = threadIdx.x; t < 256; t += blockDim.x) {
      float gsum = 0.0f;
      float usum = 0.0f;
#pragma unroll
      for (int w = 0; w < SPLITK; ++w) {
        gsum += cs[w][t];
        usum += cs[w + SPLITK][t];
      }
      const int row = t >> 5;
      const int col = t & 31;
      if (row < rows) {
        float gate = __half2float(__float2half_rn(gsum * ep_sc));
        float up = __half2float(__float2half_rn(usum * ep_sc));
        if (swiglu_limit > 0.0f) {
          gate = fminf(gate, swiglu_limit);
          up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        }
        const float val = (gate / (1.0f + __expf(-gate))) * up * prob_sh[row];
        act_slots[static_cast<size_t>(slots[row]) * intermediate +
                  static_cast<size_t>(blockIdx.x) * 32 + col] =
            __float2half_rn(val);
      }
    }
  }
}

// Expert-Striped Zero-Barrier High-Occupancy W2 + Fused Route Sum + Optional
// Shared Expert Fold (T <= 64, S <= 384, I in {576, 640}):
//   - 160 CTAs (2 CTAs/SM) x NW in {12, 16} warps/CTA = 24..32 warps/SM!
//   - Each warp streams ALL K-groups (36 for I=576, 40 for I=640) of its own
//     disjoint experts contiguously with 1-deep 2-group __ldcs prefetch ->
//     100% DRAM row-buffer locality, 9x fewer SMEM atomics, ZERO K-split
//     barriers, 63-70 regs, lmem == 0B!
template <int K_DIM, int NW, int MAX_TOK, int MAX_GRP>
__global__ __launch_bounds__(NW * 32, 2) void
moe_qpn_w2_route_zb_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_slots,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff, const half* __restrict__ shared_fp16,
    float* __restrict__ out_f32, int N, int topk, int ngroups_max, int tokens) {
  constexpr int K = K_DIM;
  constexpr int MMAX = 8;
  constexpr int G = K >> 4;
  constexpr int SG = G >> 1;
  static_assert((K & 31) == 0);

  __shared__ float acc[MAX_TOK][33];
  __shared__ int32_t sgoff[MAX_GRP + 1];
  __shared__ int32_t sgid[MAX_GRP];
  __shared__ int32_t s_ngroups;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int row2 = row0 | 2;
  const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
  const int lane_r0 = (lane & ~3) | (lane & 1);
  const int lane_r2 = lane_r0 | 2;

  for (int i = tid; i < tokens * 32; i += NW * 32) {
    acc[i >> 5][i & 31] = 0.0f;
  }
  for (int i = tid; i <= ngroups_max; i += NW * 32) {
    sgoff[i] = goff[i];
    if (i < ngroups_max) sgid[i] = gids[i];
  }
  __syncthreads();
  if (warp == 0) {
    int n = 0;
    for (int b = 0; b < ngroups_max; b += 32) {
      const int i = b + lane;
      n += __popc(__ballot_sync(0xFFFFFFFFu,
                                i < ngroups_max && sgoff[i + 1] > sgoff[i]));
    }
    if (lane == 0) s_ngroups = n;
  }
  __syncthreads();
  const int ngroups = s_ngroups;

  auto fast_div_tok = [&](int slot) -> int {
    if (topk == 6) return slot / 6;
    if (topk == 3) return slot / 3;
    return slot / topk;
  };

  for (int grp = warp; grp < ngroups; grp += NW) {
    const int beg = sgoff[grp];
    const int cnt = sgoff[grp + 1] - beg;
    if (cnt <= 0) continue;
    const int e = sgid[grp];
    const float ep_sc = __ldg(gscales + e) * 16384.0f;
    const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                      (static_cast<size_t>(e) * (N >> 5) + tile) * G * 32 +
                      lane;
    const uint8_t* sb =
        qscales + (static_cast<size_t>(e) * (N >> 5) + tile) * SG * 32 + lane;

    for (int base = 0; base < cnt; base += MMAX) {
      const int rows = min(MMAX, cnt - base);
      const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : -1;
      const int my_tok = (my_slot >= 0) ? fast_div_tok(my_slot) : -1;
      const half* const xr =
          (my_slot >= 0) ? (act_slots + static_cast<size_t>(my_slot) * K)
                         : nullptr;
      float c[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) c[i] = 0.0f;

      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t sc = __ldg(sb);
#pragma unroll 1
      for (int sg = 0; sg < SG; ++sg) {
        uint2 nq0, nq1;
        uint8_t nsc;
        if (sg + 1 < SG) {
          nq0 = __ldcs(cb + static_cast<size_t>(sg + 1) * 64);
          nq1 = __ldcs(cb + static_cast<size_t>(sg + 1) * 64 + 32);
          nsc = __ldg(sb + static_cast<size_t>(sg + 1) * 32);
        }
        const half2 sc2 = qpn_e8m0_to_half2(sc);
        const int k0 = sg * 32;
        {
          half2 b0, b1, b2, b3, b4, b5, b6, b7;
          qpn_dequant8_tm(q0.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q0.y, sc2, b4, b5, b6, b7);
          const uint4 a01 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0))
                  : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a23 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 8))
                  : make_uint4(0u, 0u, 0u, 0u);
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
        {
          half2 b0, b1, b2, b3, b4, b5, b6, b7;
          qpn_dequant8_tm(q1.x, sc2, b0, b1, b2, b3);
          qpn_dequant8_tm(q1.y, sc2, b4, b5, b6, b7);
          const uint4 a01 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 16))
                  : make_uint4(0u, 0u, 0u, 0u);
          const uint4 a23 =
              (xr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(xr + k0 + 24))
                  : make_uint4(0u, 0u, 0u, 0u);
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
        if (sg + 1 < SG) {
          q0 = nq0;
          q1 = nq1;
          sc = nsc;
        }
      }

      const int tok0 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r0);
      const int tok2 = __shfl_sync(0xFFFFFFFFu, my_tok, lane_r2);
      if (row0 < rows && tok0 >= 0) {
        float* const dst0 = &acc[tok0][col0];
        atomicAdd(dst0 + 0, c[0] * ep_sc);
        atomicAdd(dst0 + 1, c[1] * ep_sc);
        atomicAdd(dst0 + 4, c[4] * ep_sc);
        atomicAdd(dst0 + 5, c[5] * ep_sc);
      }
      if (row2 < rows && tok2 >= 0) {
        float* const dst2 = &acc[tok2][col0];
        atomicAdd(dst2 + 0, c[2] * ep_sc);
        atomicAdd(dst2 + 1, c[3] * ep_sc);
        atomicAdd(dst2 + 4, c[6] * ep_sc);
        atomicAdd(dst2 + 5, c[7] * ep_sc);
      }
    }
  }

  __syncthreads();
  for (int t = tid; t < tokens * 32; t += NW * 32) {
    const int tok = t >> 5;
    const int col = t & 31;
    float v = acc[tok][col];
    if (shared_fp16 != nullptr) {
      v += __half2float(
          shared_fp16[static_cast<size_t>(tok) * N + tile * 32 + col]);
    }
    out_f32[static_cast<size_t>(tok) * N + tile * 32 + col] = v;
  }
}

// Volta HMMA884 Split-M Router GEMM + sqrt(softplus) + bias (M <= 64,
// K % 256 == 0, E % 8 == 0): L2-cached W_fp16[E, K] with Split-M grid
// saturating all 80 V100 SMs (MT in {1, 2}, <= 64 regs, lmem == 0B).
template <int MT>
__global__ __launch_bounds__(256, 3) void v41_router_hmma_scores_kernel(
    const half* __restrict__ x_fp16, const half* __restrict__ w_fp16,
    const float* __restrict__ bias_fp32, float2* __restrict__ out_pairs,
    int32_t num_tokens, int32_t num_experts, int32_t hidden_size) {
  __shared__ union {
    __align__(16) half w[2][8][264];
    float red[8][8][9];
  } s_mem;

  const int e0 = static_cast<int>(blockIdx.x) * 8;
  const int m_base = static_cast<int>(blockIdx.y) * (MT * 8);
  if (e0 >= num_experts || m_base >= num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int w_ld_row = tid >> 5;       // 0..7 (8 experts)
  const int w_ld_c8 = (tid & 31) * 8;  // 0..248 (256 halfs = 32 uint4s/row)
  const int k_sub = warp * 32 + qp * 8;

  auto load_w_tile = [&](int buf, int k_base) {
    *reinterpret_cast<uint4*>(&s_mem.w[buf][w_ld_row][w_ld_c8]) = __ldg(
        reinterpret_cast<const uint4*>(
            w_fp16 + static_cast<size_t>(e0 + w_ld_row) * hidden_size + k_base +
            w_ld_c8));
  };

  float c[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[mt][i] = 0.0f;
  }

  load_w_tile(0, 0);
  __syncthreads();
  int buf = 0;

  for (int k_base = 0; k_base < hidden_size; k_base += 256) {
    const bool more = (k_base + 256) < hidden_size;
    uint4 next_w = make_uint4(0u, 0u, 0u, 0u);
    if (more) {
      next_w = __ldg(reinterpret_cast<const uint4*>(
          w_fp16 + static_cast<size_t>(e0 + w_ld_row) * hidden_size + k_base +
          256 + w_ld_c8));
    }
    const uint4 b01 = *reinterpret_cast<const uint4*>(&s_mem.w[buf][r][k_sub]);
    const int k_off = k_base + k_sub;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int tok = m_base + mt * 8 + r;
      const uint4 a01 =
          (tok < num_tokens)
              ? __ldg(reinterpret_cast<const uint4*>(
                    x_fp16 + static_cast<size_t>(tok) * hidden_size + k_off))
              : make_uint4(0u, 0u, 0u, 0u);
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.x, a01.y, b01.x, b01.y);
      ONECAT_QPN_MMA_8N8K4(c[mt], a01.z, a01.w, b01.z, b01.w);
    }
    if (more) {
      *reinterpret_cast<uint4*>(&s_mem.w[buf ^ 1][w_ld_row][w_ld_c8]) = next_w;
      __syncthreads();
      buf ^= 1;
    }
  }
  __syncthreads();

  const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int out_col = (((lane >> 1) & 1) << 1);
  const float b_e =
      (tid < 64 && bias_fp32 != nullptr) ? __ldg(bias_fp32 + e0 + (tid & 7))
                                         : 0.0f;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = c[mt][i];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      if (qp == 0) {
        const int r_loc = out_row | (i & 2);
        const int c_loc = out_col | (i & 1) | ((i >> 2) << 2);
        s_mem.red[warp][r_loc][c_loc] = v;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int r_loc = tid >> 3;
      const int c_loc = tid & 7;
      const int tok = m_base + mt * 8 + r_loc;
      if (tok < num_tokens) {
        const float x =
            (s_mem.red[0][r_loc][c_loc] + s_mem.red[1][r_loc][c_loc]) +
            (s_mem.red[2][r_loc][c_loc] + s_mem.red[3][r_loc][c_loc]) +
            (s_mem.red[4][r_loc][c_loc] + s_mem.red[5][r_loc][c_loc]) +
            (s_mem.red[6][r_loc][c_loc] + s_mem.red[7][r_loc][c_loc]);
        const float sp =
            (x > 20.0f) ? x
                        : ((x < -20.0f) ? __expf(x) : __logf(1.0f + __expf(x)));
        const float s = sqrtf(fmaxf(sp, 0.0f));
        out_pairs[static_cast<size_t>(tok) * num_experts + e0 + c_loc] =
            make_float2(s, s + b_e);
      }
    }
    if (mt + 1 < MT) __syncthreads();
  }
}

}  // namespace

namespace onecat::sm70::moe_detail {

OnecatStatus launch_moe_qpn_decode_fused(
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
    const size_t act_bytes =
        align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
    const size_t perm_bytes =
        align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
    const size_t gids_bytes =
        align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
    const size_t goff_bytes = align_up_size(
        static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);
    const size_t need = act_bytes + perm_bytes + gids_bytes + goff_bytes;
    if (ws_bytes < need) {
      onecat::detail::set_last_error(
          "onecat_moe_mxfp4_qpn_forward_fp32: workspace too small for decode");
      return ONECAT_ERR_OOM;
    }
    size_t off = 0;
    auto* act_slots = reinterpret_cast<half*>(ws + off);
    off += act_bytes;
    auto* perm = reinterpret_cast<int32_t*>(ws + off);
    off += perm_bytes;
    auto* gids = reinterpret_cast<int32_t*>(ws + off);
    off += gids_bytes;
    auto* goff = reinterpret_cast<int32_t*>(ws + off);

    if (S <= 64) {
      moe_qpn_route_plan_small_kernel<<<1, 64, 0, cu_stream>>>(
          expert_ids, perm, gids, goff, S, E, ngroups_max);
      st = check_kernel_launch("moe_qpn_route_plan_small_kernel");
    } else {
      moe_qpn_route_plan_mid_kernel<<<1, 256, 0, cu_stream>>>(
          expert_ids, perm, gids, goff, S, E, ngroups_max);
      st = check_kernel_launch("moe_qpn_route_plan_mid_kernel");
    }
    if (st != ONECAT_OK) return st;

    const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                        static_cast<unsigned>(ngroups_max));
    static std::atomic<uint32_t> w13_carve_mask{0u};
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    const uint32_t dbit =
        (cur_dev >= 0 && cur_dev < 32) ? (1u << cur_dev) : 0u;
    if (dbit == 0u ||
        (w13_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
      (void)cudaFuncSetAttribute(
          moe_qpn_w13_swiglu_k5120_kernel<8>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (dbit != 0u) w13_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
    }
    moe_qpn_w13_swiglu_k5120_kernel<8><<<grid_w13, 256, 0, cu_stream>>>(
        w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_slots,
        perm, gids, goff, I, top_k, swiglu_limit);
    st = check_kernel_launch("moe_qpn_w13_swiglu_k5120_kernel");
    if (st != ONECAT_OK) return st;

    if (shared_done_ev != nullptr) {
      st = onecat_stream_wait_event(stream, shared_done_ev);
      if (st != ONECAT_OK) return st;
    }

    const unsigned w2_blocks = static_cast<unsigned>(H >> 5);
    const bool use_nw12 = (M <= 16 && S > 30);
    if (I == 640) {
      if (M <= 8 && S <= 64) {
        if (use_nw12) {
          moe_qpn_w2_route_zb_kernel<640, 12, 8, 64><<<w2_blocks, 384, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else {
          moe_qpn_w2_route_zb_kernel<640, 16, 8, 64><<<w2_blocks, 512, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        }
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<640,8,64>");
      }
      if (M <= 16 && S <= 96) {
        if (use_nw12) {
          moe_qpn_w2_route_zb_kernel<640, 12, 16, 96><<<w2_blocks, 384, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        } else {
          moe_qpn_w2_route_zb_kernel<640, 16, 16, 96><<<w2_blocks, 512, 0, cu_stream>>>(
              w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
              shared_fp16, out_f32, H, top_k, ngroups_max, M);
        }
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<640,16,96>");
      }
      if (M <= 32 && S <= 192) {
        moe_qpn_w2_route_zb_kernel<640, 16, 32, 192><<<w2_blocks, 512, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
            shared_fp16, out_f32, H, top_k, ngroups_max, M);
        return check_kernel_launch("moe_qpn_w2_route_zb_kernel<640,16,32,192>");
      }
      moe_qpn_w2_route_zb_kernel<640, 16, 64, 384><<<w2_blocks, 512, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
          shared_fp16, out_f32, H, top_k, ngroups_max, M);
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<640,16,64,384>");
    }

    if (M <= 8 && S <= 64) {
      if (use_nw12) {
        moe_qpn_w2_route_zb_kernel<576, 12, 8, 64><<<w2_blocks, 384, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
            shared_fp16, out_f32, H, top_k, ngroups_max, M);
      } else {
        moe_qpn_w2_route_zb_kernel<576, 16, 8, 64><<<w2_blocks, 512, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
            shared_fp16, out_f32, H, top_k, ngroups_max, M);
      }
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<576,8,64>");
    }
    if (M <= 16 && S <= 96) {
      if (use_nw12) {
        moe_qpn_w2_route_zb_kernel<576, 12, 16, 96><<<w2_blocks, 384, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
            shared_fp16, out_f32, H, top_k, ngroups_max, M);
      } else {
        moe_qpn_w2_route_zb_kernel<576, 16, 16, 96><<<w2_blocks, 512, 0, cu_stream>>>(
            w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
            shared_fp16, out_f32, H, top_k, ngroups_max, M);
      }
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<576,16,96>");
    }
    if (M <= 32 && S <= 192) {
      moe_qpn_w2_route_zb_kernel<576, 16, 32, 192><<<w2_blocks, 512, 0, cu_stream>>>(
          w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
          shared_fp16, out_f32, H, top_k, ngroups_max, M);
      return check_kernel_launch("moe_qpn_w2_route_zb_kernel<576,16,32,192>");
    }
    moe_qpn_w2_route_zb_kernel<576, 16, 64, 384><<<w2_blocks, 512, 0, cu_stream>>>(
        w2_qcodes, w2_qscales, w2_gscales, act_slots, perm, gids, goff,
        shared_fp16, out_f32, H, top_k, ngroups_max, M);
    return check_kernel_launch("moe_qpn_w2_route_zb_kernel<576,16,64,384>");
  }

OnecatStatus launch_v41_router_hmma_scores(
    const half* x_fp16, const half* w_fp16, const float* bias_fp32,
    float2* out_pairs, int32_t num_tokens, int32_t num_experts,
    int32_t hidden_size, cudaStream_t cu_stream) {
  const unsigned gx = static_cast<unsigned>(num_experts >> 3);
  if (num_tokens <= 8) {
    v41_router_hmma_scores_kernel<1><<<dim3(gx, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else if (num_tokens <= 16) {
    v41_router_hmma_scores_kernel<2><<<dim3(gx, 1u), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else if (num_tokens <= 24) {
    const unsigned gy = static_cast<unsigned>((num_tokens + 7) >> 3);
    v41_router_hmma_scores_kernel<1><<<dim3(gx, gy), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  } else {
    const unsigned gy = static_cast<unsigned>((num_tokens + 15) >> 4);
    v41_router_hmma_scores_kernel<2><<<dim3(gx, gy), 256, 0, cu_stream>>>(
        x_fp16, w_fp16, bias_fp32, out_pairs, num_tokens, num_experts,
        hidden_size);
  }
  return check_kernel_launch("v41_router_hmma_scores_kernel");
}

OnecatStatus launch_moe_qpn_route_small_or_mid(
    const int32_t* expert_ids, int32_t* perm, int32_t* gids, int32_t* goff,
    int S, int E, int ngroups_max, cudaStream_t cu_stream) {
  if (S <= 64) {
    moe_qpn_route_plan_small_kernel<<<1, 64, 0, cu_stream>>>(
        expert_ids, perm, gids, goff, S, E, ngroups_max);
    return check_kernel_launch("moe_qpn_route_plan_small_kernel");
  }
  moe_qpn_route_plan_mid_kernel<<<1, 256, 0, cu_stream>>>(
      expert_ids, perm, gids, goff, S, E, ngroups_max);
  return check_kernel_launch("moe_qpn_route_plan_mid_kernel");
}

OnecatStatus launch_moe_qpn_w13_k5120(
    const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const half* hidden, const float* expert_weights,
    half* act_buf, const int32_t* perm, const int32_t* gids,
    const int32_t* goff, int I, int top_k, int ngroups_max, float swiglu_limit,
    cudaStream_t cu_stream) {
  const dim3 grid_w13(static_cast<unsigned>(I >> 5),
                      static_cast<unsigned>(ngroups_max));
  moe_qpn_w13_swiglu_k5120_kernel<8><<<grid_w13, 256, 0, cu_stream>>>(
      w13_qcodes, w13_qscales, w13_gscales, hidden, expert_weights, act_buf,
      perm, gids, goff, I, top_k, swiglu_limit);
  return check_kernel_launch("moe_qpn_w13_swiglu_k5120_kernel");
}

}  // namespace onecat::sm70::moe_detail

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_prepack(
    OnecatSession sess, const OnecatMoeMxfp4PrepackDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_qpn_prepack: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* codes_inout = desc->codes_inout;
  void* scales_inout = desc->scales_inout;
  float* gscales_out = desc->gscales_out;
  void* workspace = desc->workspace;
  const size_t workspace_bytes = desc->workspace_bytes;
  const int32_t num_experts = desc->num_experts;
  const int32_t n_rows = desc->n_rows;
  const int32_t k_cols = desc->k_cols;
  if (codes_inout == nullptr || scales_inout == nullptr ||
      gscales_out == nullptr || workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_experts <= 0 || n_rows <= 0 || k_cols <= 0 || (n_rows % 32) != 0 ||
      (k_cols % 64) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: requires N%32==0 and K%64==0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const size_t expert_code_bytes =
      static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols >> 1);
  const size_t expert_scale_bytes =
      static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols >> 5);
  const size_t shifts_bytes =
      align_up_size(static_cast<size_t>(num_experts) * sizeof(int32_t), 256u);
  const size_t min_need =
      shifts_bytes + align_up_size(expert_code_bytes, 256u) +
      align_up_size(expert_scale_bytes, 256u);
  if (workspace_bytes < min_need) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_prepack: workspace smaller than 1 expert");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_mxfp4_qpn_prepack");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  auto* ws = static_cast<uint8_t*>(workspace);
  auto* shifts = reinterpret_cast<int32_t*>(ws);
  auto* codes_u8 = static_cast<uint8_t*>(codes_inout);
  auto* scales_u8 = static_cast<uint8_t*>(scales_inout);

  moe_qpn_find_e8m0_shift_kernel<<<static_cast<unsigned>(num_experts), 256, 0,
                                   cu_stream>>>(
      scales_u8, shifts, gscales_out, num_experts, expert_scale_bytes);
  OnecatStatus st = check_kernel_launch("moe_qpn_find_e8m0_shift_kernel");
  if (st != ONECAT_OK) return st;

  const size_t avail = workspace_bytes - shifts_bytes;
  const size_t per_e = expert_code_bytes + expert_scale_bytes;
  int max_batch = static_cast<int>(avail / (per_e + 512u));
  if (max_batch < 1) max_batch = 1;
  if (max_batch > num_experts) max_batch = num_experts;
  if (max_batch > 65535) max_batch = 65535;
  // Ensure aligned sub-buffers fit inside avail.
  while (max_batch > 1 &&
         align_up_size(static_cast<size_t>(max_batch) * expert_code_bytes,
                       256u) +
                 align_up_size(
                     static_cast<size_t>(max_batch) * expert_scale_bytes,
                     256u) >
             avail) {
    max_batch /= 2;
  }

  uint8_t* scratch_codes = ws + shifts_bytes;
  uint8_t* scratch_scales =
      scratch_codes +
      align_up_size(static_cast<size_t>(max_batch) * expert_code_bytes, 256u);

  const int total_units = (n_rows >> 5) * (k_cols >> 4);
  const int gx = ceil_div(total_units, 4);

  for (int e0 = 0; e0 < num_experts; e0 += max_batch) {
    const int be = std::min(max_batch, num_experts - e0);
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(be));
    moe_qpn_prepack_batch_kernel<<<grid, 128, 0, cu_stream>>>(
        codes_u8, scales_u8, shifts, scratch_codes, scratch_scales, e0, be,
        n_rows, k_cols);
    st = check_kernel_launch("moe_qpn_prepack_batch_kernel");
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(
            codes_u8 + static_cast<size_t>(e0) * expert_code_bytes,
            scratch_codes, static_cast<size_t>(be) * expert_code_bytes,
            cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpn_prepack memcpy codes");
    if (st != ONECAT_OK) return st;

    st = onecat::detail::check_cuda(
        cudaMemcpyAsync(
            scales_u8 + static_cast<size_t>(e0) * expert_scale_bytes,
            scratch_scales, static_cast<size_t>(be) * expert_scale_bytes,
            cudaMemcpyDeviceToDevice, cu_stream),
        "onecat_moe_mxfp4_qpn_prepack memcpy scales");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}
