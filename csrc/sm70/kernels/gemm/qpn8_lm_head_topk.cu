// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Persistent HMMA884 QPN8 Full-Vocab Top-K LM Head with
// Optional Exact FP16 Candidate Re-Scoring (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;

constexpr int kQpn8TopkGridX = 320;
constexpr int kQpn8TopkMaxM = 64;
constexpr int kQpn8TopkFlatCap = 1280;  // 320 * 4 == 40 * 32
constexpr int kQpn8TopkCertCap = 64;   // 64/rank = 256 exact-FP16 certified globally across TP4
constexpr int kQpn8TopkMaxOutK = 32;
constexpr float kQpn8NegInf = -3.402823466e+38f;

__device__ float g_qpn8_topk_flat_val[kQpn8TopkMaxM][kQpn8TopkFlatCap];
__device__ int32_t g_qpn8_topk_flat_id[kQpn8TopkMaxM][kQpn8TopkFlatCap];
__device__ float g_qpn8_cert_val[kQpn8TopkMaxM][kQpn8TopkCertCap];
__device__ int32_t g_qpn8_cert_id[kQpn8TopkMaxM][kQpn8TopkCertCap];

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb,
                                            int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk_insert4(float val, int32_t id, float& b1,
                                             int32_t& i1, float& b2,
                                             int32_t& i2, float& b3,
                                             int32_t& i3, float& b4,
                                             int32_t& i4) {
  if (topk_better(val, id, b1, i1)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = b1;
    i2 = i1;
    b1 = val;
    i1 = id;
  } else if (topk_better(val, id, b2, i2)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = val;
    i2 = id;
  } else if (topk_better(val, id, b3, i3)) {
    b4 = b3;
    i4 = i3;
    b3 = val;
    i3 = id;
  } else if (topk_better(val, id, b4, i4)) {
    b4 = val;
    i4 = id;
  }
}

// Stage 1: Persistent HMMA884 QPN8 full-vocab projection.
// - When `kDirectAll == true` (`n_tiles32 <= 40`, i.e., `n <= 1280`), each CTA
//   computes one 32-column tile and stores all 32 scores directly so tiny
//   vocabularies return 100% exact top-K for any `top_k <= 32`.
// - When `kDirectAll == false` (`n_tiles32 > 40`), 320 CTAs stripe over tiles
//   and each CTA retains its exact top-4 candidates (1280 candidates/row).
template <bool kDirectAll>
__global__ __launch_bounds__(256, 4) void lm_head_int8_qpn8_topk_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int k, int vocab_offset) {
  alignas(16) __shared__ float s_part[8][8][33];

  const int bid = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  float rb1 = kQpn8NegInf;
  float rb2 = kQpn8NegInf;
  float rb3 = kQpn8NegInf;
  float rb4 = kQpn8NegInf;
  int32_t ri1 = 0x7fffffff;
  int32_t ri2 = 0x7fffffff;
  int32_t ri3 = 0x7fffffff;
  int32_t ri4 = 0x7fffffff;

  const int n_tiles32 = n >> 5;
  const int groups_k16 = k >> 4;
  const int num_kb = k >> 7;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);
  const half* xp_row = input + static_cast<size_t>(safe_row) * k;

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += num_ctas) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = warp; kb < num_kb; kb += 8) {
      const int group_begin = kb * 8;
      const uint4* cp =
          reinterpret_cast<const uint4*>(codes) +
          (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 + lane;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb) * n + col_base + lane));
      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);

      float sub[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 cur_p = __ldcs(cp + step * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const half* xp = xp_row + (group_begin + step) * 16;
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        FP16_MMA_8N8K4(sub, in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(sub, in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(sub, in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(sub, in23.z, in23.w, b6, b7);
      }
      tot[0] = fmaf(sub[0], sc0, tot[0]);
      tot[1] = fmaf(sub[1], sc1, tot[1]);
      tot[2] = fmaf(sub[2], sc0, tot[2]);
      tot[3] = fmaf(sub[3], sc1, tot[3]);
      tot[4] = fmaf(sub[4], sc4, tot[4]);
      tot[5] = fmaf(sub[5], sc5, tot[5]);
      tot[6] = fmaf(sub[6], sc4, tot[6]);
      tot[7] = fmaf(sub[7], sc5, tot[7]);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      s_part[warp][out_r][out_c] = tot[i];
    }
    __syncthreads();

    const int out_row = row_tile_base + warp;
    if (out_row < m) {
      float val = (s_part[0][warp][lane] + s_part[1][warp][lane]) +
                  (s_part[2][warp][lane] + s_part[3][warp][lane]) +
                  (s_part[4][warp][lane] + s_part[5][warp][lane]) +
                  (s_part[6][warp][lane] + s_part[7][warp][lane]);
      if (isnan(val)) val = kQpn8NegInf;
      const int32_t id = vocab_offset + col_base + lane;
      if constexpr (kDirectAll) {
        g_qpn8_topk_flat_val[out_row][col_base + lane] = val;
        g_qpn8_topk_flat_id[out_row][col_base + lane] = id;
      } else {
        // Extract exact top-4 from the 32 lanes with early-exit once tile max <= rb4.
        const float thr_v = __shfl_sync(0xffffffffu, rb4, 0);
        const int32_t thr_i = __shfl_sync(0xffffffffu, ri4, 0);
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
          float mv = val;
          int32_t mi = id;
          int ml = lane;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
            const int ol = __shfl_xor_sync(0xffffffffu, ml, mask);
            if (topk_better(ov, oi, mv, mi)) {
              mv = ov;
              mi = oi;
              ml = ol;
            }
          }
          if (pass == 0 && !topk_better(mv, mi, thr_v, thr_i)) {
            break;
          }
          const int win_lane = __shfl_sync(0xffffffffu, ml, 0);
          if (lane == 0) {
            topk_insert4(mv, mi, rb1, ri1, rb2, ri2, rb3, ri3, rb4, ri4);
          }
          if (lane == win_lane) {
            val = kQpn8NegInf;
          }
        }
      }
    }
    if (tile32 + num_ctas < n_tiles32) {
      __syncthreads();
    }
  }

  if constexpr (!kDirectAll) {
    const int out_row = row_tile_base + warp;
    if (lane == 0 && out_row < m) {
      const int base = bid * 4;
      g_qpn8_topk_flat_val[out_row][base + 0] = rb1;
      g_qpn8_topk_flat_id[out_row][base + 0] = ri1;
      g_qpn8_topk_flat_val[out_row][base + 1] = rb2;
      g_qpn8_topk_flat_id[out_row][base + 1] = ri2;
      g_qpn8_topk_flat_val[out_row][base + 2] = rb3;
      g_qpn8_topk_flat_id[out_row][base + 2] = ri3;
      g_qpn8_topk_flat_val[out_row][base + 3] = rb4;
      g_qpn8_topk_flat_id[out_row][base + 3] = ri4;
    }
  }
}

__device__ __forceinline__ void qpn8_warp_bitonic32(
    float& v, int32_t& id, bool want_desc, int lane, int start_j) {
#pragma unroll
  for (int j = start_j; j > 0; j >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, j);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
    const bool pick_better = (((lane & j) != 0) != want_desc);
    if (pick_better ? topk_better(ov, oi, v, id) : topk_better(v, id, ov, oi)) {
      v = ov;
      id = oi;
    }
  }
}

// Stage 2: Exact top-`keep` selection over `total_cands <= 1280` candidates per
// row. Fast 4-barrier 256-bin FP32-ordered histogram + tie sort when
// `kWriteCert && total_cands <= 1280 && keep <= 64` (exact fallback on wide ties).
template <bool kWriteCert>
__global__ __launch_bounds__(256, 4) void lm_head_qpn8_topk_stage2_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int total_cands,
    int keep) {
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ float s_wmax[8];
  __shared__ float s_vmax;
  __shared__ uint32_t s_b_thr, s_gt_cnt, s_tie_tot, s_gt_wr, s_tie_wr;
  __shared__ float s_tv[256];
  __shared__ int32_t s_ti[256];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if constexpr (kWriteCert) {
    if (total_cands <= 1280 && keep <= 64) {
      s_hist[tid] = 0u;
      if (tid == 0) { s_b_thr = 0u; s_gt_cnt = 0u; s_tie_tot = 0u; s_gt_wr = 0u; s_tie_wr = 0u; }

      auto load_item = [&](int idx, float& vo, int32_t& io) {
        const bool ok = (idx < total_cands);
        vo = ok ? g_qpn8_topk_flat_val[row][idx] : kQpn8NegInf;
        io = ok ? g_qpn8_topk_flat_id[row][idx] : 0x7fffffff;
      };
      float v0, v1, v2, v3, v4;
      int32_t i0, i1, i2, i3, i4;
      load_item(tid + 0, v0, i0);
      load_item(tid + 256, v1, i1);
      load_item(tid + 512, v2, i2);
      load_item(tid + 768, v3, i3);
      load_item(tid + 1024, v4, i4);

      float mx = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), v4);
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
      }
      if (lane == 0) s_wmax[warp] = mx;
      __syncthreads();
      if (warp == 0) {
        float bm = (lane < 8) ? s_wmax[lane] : kQpn8NegInf;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
          bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, mask));
        }
        if (lane == 0) s_vmax = bm;
      }
      __syncthreads();

      const float lo = s_vmax - 31.875f;
      auto hist_item = [&](int idx, float vo, uint32_t& bo) {
        const bool ok = (idx < total_cands);
        uint32_t b = 0u;
        if (ok && isfinite(vo) && vo > lo) {
          const int bi = 1 + __float2int_rd((vo - lo) * 8.0f);
          b = (bi >= 255) ? 255u : ((bi <= 1) ? 1u : static_cast<uint32_t>(bi));
        }
        bo = b;
        const uint32_t am = __ballot_sync(0xffffffffu, ok);
        if (ok) {
          const uint32_t m = __match_any_sync(am, bo);
          if (lane == (__ffs(m) - 1)) atomicAdd(&s_hist[bo], __popc(m));
        }
      };
      uint32_t b0, b1, b2, b3, b4;
      hist_item(tid + 0, v0, b0);
      hist_item(tid + 256, v1, b1);
      hist_item(tid + 512, v2, b2);
      hist_item(tid + 768, v3, b3);
      hist_item(tid + 1024, v4, b4);
      __syncthreads();

      const uint32_t bin_id = static_cast<uint32_t>(255 - tid);
      const uint32_t my_c = s_hist[bin_id];
      uint32_t ws = my_c;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pv = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= off) ws += pv;
      }
      if (lane == 31) s_wsum[warp] = ws;
      __syncthreads();
      uint32_t wbase = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) if (w < warp) wbase += s_wsum[w];
      const uint32_t inc = wbase + ws, exc = inc - my_c;
      const uint32_t K = static_cast<uint32_t>(keep);
      if (my_c > 0u && exc < K && inc >= K) {
        s_b_thr = bin_id;
        s_gt_cnt = exc;
        s_tie_tot = my_c;
      }
      __syncthreads();

      const uint32_t b_thr = s_b_thr;
      const uint32_t gt_cnt = s_gt_cnt;
      const uint32_t tie_tot = s_tie_tot;
      const uint32_t rem = K - gt_cnt;
      if (tie_tot <= 256u && gt_cnt + tie_tot >= K) {
        const bool accept_eq = (rem == tie_tot);
        auto emit_item = [&](int idx, float vv, int32_t ii, uint32_t bb) {
          const bool ok = (idx < total_cands);
          const bool is_gt = ok && (accept_eq ? (bb >= b_thr) : (bb > b_thr));
          const bool is_eq = ok && !accept_eq && (bb == b_thr);
          const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
          if (is_gt) {
            const int ldr = __ffs(gm) - 1;
            uint32_t base = 0u;
            if (lane == ldr) base = atomicAdd(&s_gt_wr, static_cast<uint32_t>(__popc(gm)));
            base = __shfl_sync(gm, base, ldr);
            const uint32_t pos = base + static_cast<uint32_t>(__popc(gm & ((1u << lane) - 1u)));
            if (pos < K) g_qpn8_cert_id[row][pos] = ii;
          }
          if (!accept_eq) {
            const uint32_t tm = __ballot_sync(0xffffffffu, is_eq);
            if (is_eq) {
              const int ldr = __ffs(tm) - 1;
              uint32_t base = 0u;
              if (lane == ldr) base = atomicAdd(&s_tie_wr, static_cast<uint32_t>(__popc(tm)));
              base = __shfl_sync(tm, base, ldr);
              const uint32_t tp = base + static_cast<uint32_t>(__popc(tm & ((1u << lane) - 1u)));
              if (tp < 256u) { s_tv[tp] = vv; s_ti[tp] = ii; }
            }
          }
        };
        emit_item(tid + 0, v0, i0, b0);
        emit_item(tid + 256, v1, i1, b1);
        emit_item(tid + 512, v2, i2, b2);
        emit_item(tid + 768, v3, i3, b3);
        emit_item(tid + 1024, v4, i4, b4);
        __syncthreads();
        if (!accept_eq && rem > 0u) {
          const uint32_t nt = (s_tie_wr < 256u) ? s_tie_wr : 256u;
          float tv = (static_cast<uint32_t>(tid) < nt) ? s_tv[tid] : kQpn8NegInf;
          int32_t ti = (static_cast<uint32_t>(tid) < nt) ? s_ti[tid] : 0x7fffffff;
          const bool w_desc = ((warp & 1) == 0);
#pragma unroll
          for (int sz = 2; sz <= 32; sz <<= 1) {
            qpn8_warp_bitonic32(tv, ti, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
          }
          s_tv[tid] = tv;
          s_ti[tid] = ti;
          __syncthreads();
          for (int kb = 64; kb <= 256; kb <<= 1) {
            const bool want_desc = (kb == 256) || ((tid & kb) == 0);
            for (int j = kb >> 1; j >= 32; j >>= 1) {
              const int ixj = tid ^ j;
              const float ov = s_tv[ixj];
              const int32_t oi = s_ti[ixj];
              const bool pick_better = (((tid & j) != 0) != want_desc);
              if (pick_better ? topk_better(ov, oi, tv, ti) : topk_better(tv, ti, ov, oi)) {
                tv = ov; ti = oi;
              }
              if (j > 32) { __syncthreads(); s_tv[tid] = tv; s_ti[tid] = ti; __syncthreads(); }
            }
            qpn8_warp_bitonic32(tv, ti, want_desc, lane, 16);
            __syncthreads(); s_tv[tid] = tv; s_ti[tid] = ti; __syncthreads();
          }
          if (static_cast<uint32_t>(tid) < rem) {
            g_qpn8_cert_id[row][gt_cnt + tid] = s_ti[tid];
          }
        }
        return;
      }
    }
  }

  __shared__ float s_val[kQpn8TopkFlatCap];
  __shared__ int32_t s_id[kQpn8TopkFlatCap];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_wp[8];

  for (int i = tid; i < total_cands; i += 256) {
    s_val[i] = g_qpn8_topk_flat_val[row][i];
    s_id[i] = g_qpn8_topk_flat_id[row][i];
  }
  __syncthreads();

  for (int p = 0; p < keep; ++p) {
    float bv = kQpn8NegInf;
    int32_t bi = 0x7fffffff;
    int32_t bp = -1;
    for (int i = tid; i < total_cands; i += 256) {
      const float v = s_val[i];
      const int32_t id = s_id[i];
      if (topk_better(v, id, bv, bi)) {
        bv = v;
        bi = id;
        bp = i;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
      const int32_t op = __shfl_xor_sync(0xffffffffu, bp, mask);
      if (topk_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_wi[warp] = bi;
      s_wp[warp] = bp;
    }
    __syncthreads();

    if (warp == 0) {
      float fv = (lane < 8) ? s_wv[lane] : kQpn8NegInf;
      int32_t fi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
      int32_t fp = (lane < 8) ? s_wp[lane] : -1;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, mask);
        const int32_t op = __shfl_xor_sync(0xffffffffu, fp, mask);
        if (topk_better(ov, oi, fv, fi)) {
          fv = ov;
          fi = oi;
          fp = op;
        }
      }
      if (lane == 0) {
        if constexpr (kWriteCert) {
          g_qpn8_cert_id[row][p] = fi;
        } else {
          out_vals[static_cast<size_t>(row) * keep + p] = fv;
          out_ids[static_cast<size_t>(row) * keep + p] = fi;
        }
        if (fp >= 0) {
          s_val[fp] = kQpn8NegInf;
        }
      }
    }
    __syncthreads();
  }
}

// Stage 3a: Exact FP32 dot product over FP16 LM head rows for top-`keep <= 32`
// local candidates per row (128 threads/CTA, vectorized uint4 = 8 halves/iter).
__global__ __launch_bounds__(128, 4) void lm_head_fp16_rescore_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight, int k,
    int n, int vocab_offset) {
  __shared__ float s_warp[4];
  const int cand = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t local_id = g_qpn8_cert_id[row][cand] - vocab_offset;
  if (local_id < 0 || local_id >= n) {
    if (tid == 0) g_qpn8_cert_val[row][cand] = kQpn8NegInf;
    return;
  }

  const half* x_row = input + static_cast<size_t>(row) * k;
  const half* w_row = fp16_weight + static_cast<size_t>(local_id) * k;
  float acc = 0.0f;
  for (int c8 = tid * 8; c8 < k; c8 += 128 * 8) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + c8));
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_row + c8));
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    acc = fmaf(x0.x, w0.x, acc);
    acc = fmaf(x0.y, w0.y, acc);
    acc = fmaf(x1.x, w1.x, acc);
    acc = fmaf(x1.y, w1.y, acc);
    acc = fmaf(x2.x, w2.x, acc);
    acc = fmaf(x2.y, w2.y, acc);
    acc = fmaf(x3.x, w3.x, acc);
    acc = fmaf(x3.y, w3.y, acc);
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, mask);
  }
  if (lane == 0) s_warp[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    const float tot = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
    g_qpn8_cert_val[row][cand] = isnan(tot) ? kQpn8NegInf : tot;
  }
}

// Stage 2+3 Fused (K <= 4096, total_cands <= 1280): 1 single 256-thread CTA/row!
//   1. Loads `input[row]` into SMEM `s_x4` once (eliminates 64x HBM re-reads).
//   2. Each of 8 warps selects its exact top-32 out of <= 160 candidates (256
//      total, mathematically guaranteed to contain the exact global top-32 + 32
//      margin), sorts all 256 in SMEM via 256-thread bitonic sort, and takes the
//      exact global top-`keep <= 64` candidates.
//   3. All 8 warps certify those 64 candidates via 2 passes of 4-way interleaved
//      exact FP16-weight FP32 dot products against SMEM `s_x4`.
//   4. 64-thread SMEM bitonic sort emits exact descending `(out_vals, out_ids)`.
__global__ __launch_bounds__(256, 4) void lm_head_qpn8_certify_topk_fused_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int total_cands,
    int k, int n, int vocab_offset, int keep, int top_k) {
  __shared__ __align__(16) uint4 s_x4[512];  // up to K = 4096 (8 KiB)
  __shared__ float s_cv[256];
  __shared__ int32_t s_ci[256];
  __shared__ float s_wv[64];
  __shared__ int32_t s_wi[64];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int k8 = k >> 3;
  const uint4* const in_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * k);
  for (int idx = tid; idx < k8; idx += 256) {
    s_x4[idx] = __ldg(in_u4 + idx);
  }

  // Each warp owns 160 interleaved slots (5 per lane, zero lmem).
  float v0 = kQpn8NegInf, v1 = kQpn8NegInf, v2 = kQpn8NegInf, v3 = kQpn8NegInf,
        v4 = kQpn8NegInf;
  int32_t i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff,
          i4 = 0x7fffffff;
  const int base0 = warp * 160 + lane;
  if (base0 < total_cands) {
    v0 = g_qpn8_topk_flat_val[row][base0];
    i0 = g_qpn8_topk_flat_id[row][base0];
  }
  if (base0 + 32 < total_cands) {
    v1 = g_qpn8_topk_flat_val[row][base0 + 32];
    i1 = g_qpn8_topk_flat_id[row][base0 + 32];
  }
  if (base0 + 64 < total_cands) {
    v2 = g_qpn8_topk_flat_val[row][base0 + 64];
    i2 = g_qpn8_topk_flat_id[row][base0 + 64];
  }
  if (base0 + 96 < total_cands) {
    v3 = g_qpn8_topk_flat_val[row][base0 + 96];
    i3 = g_qpn8_topk_flat_id[row][base0 + 96];
  }
  if (base0 + 128 < total_cands) {
    v4 = g_qpn8_topk_flat_val[row][base0 + 128];
    i4 = g_qpn8_topk_flat_id[row][base0 + 128];
  }

  for (int p = 0; p < 32; ++p) {
    float mv = v0;
    int32_t mi = i0;
    if (topk_better(v1, i1, mv, mi)) { mv = v1; mi = i1; }
    if (topk_better(v2, i2, mv, mi)) { mv = v2; mi = i2; }
    if (topk_better(v3, i3, mv, mi)) { mv = v3; mi = i3; }
    if (topk_better(v4, i4, mv, mi)) { mv = v4; mi = i4; }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (topk_better(ov, oi, mv, mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) {
      s_cv[warp * 32 + p] = mv;
      s_ci[warp * 32 + p] = mi;
    }
    if (i0 == mi && v0 == mv) { v0 = kQpn8NegInf; i0 = 0x7fffffff; }
    else if (i1 == mi && v1 == mv) { v1 = kQpn8NegInf; i1 = 0x7fffffff; }
    else if (i2 == mi && v2 == mv) { v2 = kQpn8NegInf; i2 = 0x7fffffff; }
    else if (i3 == mi && v3 == mv) { v3 = kQpn8NegInf; i3 = 0x7fffffff; }
    else if (i4 == mi && v4 == mv) { v4 = kQpn8NegInf; i4 = 0x7fffffff; }
  }
  __syncthreads();

  // 256-element descending bitonic sort in SMEM -> exact global top-`keep <= 64`.
  for (int kb = 2; kb <= 256; kb <<= 1) {
    for (int j = kb >> 1; j > 0; j >>= 1) {
      if (tid < 128) {
        const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
        const int hi = lo | j;
        const float va = s_cv[lo], vb = s_cv[hi];
        const int32_t ia = s_ci[lo], ib = s_ci[hi];
        const bool desc = ((lo & kb) == 0);
        const bool swap = desc ? topk_better(vb, ib, va, ia) : topk_better(va, ia, vb, ib);
        if (swap) {
          s_cv[lo] = vb; s_ci[lo] = ib;
          s_cv[hi] = va; s_ci[hi] = ia;
        }
      }
      __syncthreads();
    }
  }

  // Certify global top-`keep <= 64` (8 candidates/warp in 2 passes of 4-way FMA).
  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3, const uint4& w4) -> float {
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w4.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w4.w));
    dot = fmaf(x0.x, w0.x, dot); dot = fmaf(x0.y, w0.y, dot);
    dot = fmaf(x1.x, w1.x, dot); dot = fmaf(x1.y, w1.y, dot);
    dot = fmaf(x2.x, w2.x, dot); dot = fmaf(x2.y, w2.y, dot);
    dot = fmaf(x3.x, w3.x, dot); dot = fmaf(x3.y, w3.y, dot);
    return dot;
  };

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int sbase = warp * 8 + pass * 4;
    const int32_t mi0 = (sbase + 0 < keep) ? s_ci[sbase + 0] : 0x7fffffff;
    const int32_t mi1 = (sbase + 1 < keep) ? s_ci[sbase + 1] : 0x7fffffff;
    const int32_t mi2 = (sbase + 2 < keep) ? s_ci[sbase + 2] : 0x7fffffff;
    const int32_t mi3 = (sbase + 3 < keep) ? s_ci[sbase + 3] : 0x7fffffff;
    const int c0 = mi0 - vocab_offset, c1 = mi1 - vocab_offset;
    const int c2 = mi2 - vocab_offset, c3 = mi3 - vocab_offset;
    const bool ok0 = (mi0 != 0x7fffffff && c0 >= 0 && c0 < n);
    const bool ok1 = (mi1 != 0x7fffffff && c1 >= 0 && c1 < n);
    const bool ok2 = (mi2 != 0x7fffffff && c2 >= 0 && c2 < n);
    const bool ok3 = (mi3 != 0x7fffffff && c3 >= 0 && c3 < n);
    const uint4* w0 = ok0 ? reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(c0) * k) : nullptr;
    const uint4* w1 = ok1 ? reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(c1) * k) : nullptr;
    const uint4* w2 = ok2 ? reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(c2) * k) : nullptr;
    const uint4* w3 = ok3 ? reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(c3) * k) : nullptr;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 4
    for (int idx = lane; idx < k8; idx += 32) {
      const uint4 w4_0 = ok0 ? __ldcs(w0 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_1 = ok1 ? __ldcs(w1 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_2 = ok2 ? __ldcs(w2 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_3 = ok3 ? __ldcs(w3 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 x4 = s_x4[idx];
      const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
      const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
      const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
      if (ok0) d0 = acc_dot(d0, x0, x1, x2, x3, w4_0);
      if (ok1) d1 = acc_dot(d1, x0, x1, x2, x3, w4_1);
      if (ok2) d2 = acc_dot(d2, x0, x1, x2, x3, w4_2);
      if (ok3) d3 = acc_dot(d3, x0, x1, x2, x3, w4_3);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      if (ok0) d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
      if (ok1) d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
      if (ok2) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      if (ok3) d3 += __shfl_xor_sync(0xffffffffu, d3, mask);
    }
    if (lane == 0) {
      s_wv[sbase + 0] = (ok0 && !isnan(d0)) ? d0 : kQpn8NegInf;
      s_wi[sbase + 0] = ok0 ? mi0 : 0x7fffffff;
      s_wv[sbase + 1] = (ok1 && !isnan(d1)) ? d1 : kQpn8NegInf;
      s_wi[sbase + 1] = ok1 ? mi1 : 0x7fffffff;
      s_wv[sbase + 2] = (ok2 && !isnan(d2)) ? d2 : kQpn8NegInf;
      s_wi[sbase + 2] = ok2 ? mi2 : 0x7fffffff;
      s_wv[sbase + 3] = (ok3 && !isnan(d3)) ? d3 : kQpn8NegInf;
      s_wi[sbase + 3] = ok3 ? mi3 : 0x7fffffff;
    }
  }
  __syncthreads();

  // 64-element descending bitonic sort over certified scores -> write top_k.
  for (int kb = 2; kb <= 64; kb <<= 1) {
    for (int j = kb >> 1; j > 0; j >>= 1) {
      if (tid < 32) {
        const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
        const int hi = lo | j;
        const float va = s_wv[lo], vb = s_wv[hi];
        const int32_t ia = s_wi[lo], ib = s_wi[hi];
        const bool desc = ((lo & kb) == 0);
        const bool swap = desc ? topk_better(vb, ib, va, ia) : topk_better(va, ia, vb, ib);
        if (swap) {
          s_wv[lo] = vb; s_wi[lo] = ib;
          s_wv[hi] = va; s_wi[hi] = ia;
        }
      }
      __syncthreads();
    }
  }
  if (tid < top_k) {
    out_vals[static_cast<size_t>(row) * top_k + tid] = s_wv[tid];
    out_ids[static_cast<size_t>(row) * top_k + tid] = s_wi[tid];
  }
}

// Stage 3b: 64-thread 1-barrier exact descending top-`top_k` sort over
// `keep <= 64` FP16-rescored candidates (2x warp-32 bitonic + 1 cross-warp merge).
__global__ __launch_bounds__(64, 4) void lm_head_sort_top64_write_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int keep,
    int top_k) {
  __shared__ float s_v[64];
  __shared__ int32_t s_i[64];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = (tid < keep) ? g_qpn8_cert_val[row][tid] : kQpn8NegInf;
  int32_t id = (tid < keep) ? g_qpn8_cert_id[row][tid] : 0x7fffffff;
  const bool w_desc = (warp == 0);
#pragma unroll
  for (int sz = 2; sz <= 32; sz <<= 1) {
    qpn8_warp_bitonic32(v, id, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
  }
  s_v[tid] = v;
  s_i[tid] = id;
  __syncthreads();
  if (warp == 0) {
    const float ov = s_v[lane + 32];
    const int32_t oi = s_i[lane + 32];
    if (topk_better(ov, oi, v, id)) { v = ov; id = oi; }
    qpn8_warp_bitonic32(v, id, true, lane, 16);
    if (lane < top_k) {
      out_vals[static_cast<size_t>(row) * top_k + lane] = v;
      out_ids[static_cast<size_t>(row) * top_k + lane] = id;
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_lm_head_int8_qpn8_topk_sm70: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  if (m < 0 || m > kQpn8TopkMaxM || top_k < 1 || top_k > kQpn8TopkMaxOutK ||
      n < top_k || (n & 31) != 0 || k < 128 || (k & 127) != 0 ||
      desc->input == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->out_vals == nullptr ||
      desc->out_ids == nullptr) {
    onecat::detail::set_last_error(
        "onecat_lm_head_int8_qpn8_topk_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0) return ONECAT_OK;

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_lm_head_int8_qpn8_topk_sm70");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int n_tiles32 = n >> 5;
  const int row_tiles = (m + 7) >> 3;
  int total_cands = 0;
  if (n_tiles32 <= 40) {
    total_cands = n;
    lm_head_int8_qpn8_topk_stage1_kernel<true>
        <<<dim3(n_tiles32, row_tiles), 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->codes),
            static_cast<const half*>(desc->scales_f16),
            static_cast<const half*>(desc->input), n, m, k, desc->vocab_offset);
  } else {
    const int num_ctas =
        (n_tiles32 < kQpn8TopkGridX) ? n_tiles32 : kQpn8TopkGridX;
    total_cands = num_ctas * 4;
    lm_head_int8_qpn8_topk_stage1_kernel<false>
        <<<dim3(num_ctas, row_tiles), 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(desc->codes),
            static_cast<const half*>(desc->scales_f16),
            static_cast<const half*>(desc->input), n, m, k, desc->vocab_offset);
  }
  OnecatStatus st = check_kernel_launch("lm_head_int8_qpn8_topk_stage1");
  if (st != ONECAT_OK) return st;

  const bool has_fp16 = (desc->fp16_weight != nullptr);
  const int keep =
      has_fp16 ? ((n < kQpn8TopkCertCap) ? n : kQpn8TopkCertCap) : top_k;
  if (has_fp16) {
    if (k <= 4096 && m * keep < 128) {
      lm_head_qpn8_certify_topk_fused_kernel<<<m, 256, 0, cu_stream>>>(
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->fp16_weight), desc->out_vals,
          desc->out_ids, total_cands, k, n, desc->vocab_offset, keep, top_k);
      return check_kernel_launch("lm_head_qpn8_certify_topk_fused");
    }
    lm_head_qpn8_topk_stage2_kernel<true><<<m, 256, 0, cu_stream>>>(
        desc->out_vals, desc->out_ids, total_cands, keep);
    st = check_kernel_launch("lm_head_qpn8_topk_stage2(cert)");
    if (st != ONECAT_OK) return st;

    lm_head_fp16_rescore_kernel<<<dim3(keep, m), 128, 0, cu_stream>>>(
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->fp16_weight), k, n, desc->vocab_offset);
    st = check_kernel_launch("lm_head_fp16_rescore");
    if (st != ONECAT_OK) return st;

    lm_head_sort_top64_write_kernel<<<m, 64, 0, cu_stream>>>(
        desc->out_vals, desc->out_ids, keep, top_k);
    return check_kernel_launch("lm_head_sort_top64_write");
  }

  lm_head_qpn8_topk_stage2_kernel<false><<<m, 256, 0, cu_stream>>>(
      desc->out_vals, desc->out_ids, total_cands, top_k);
  return check_kernel_launch("lm_head_qpn8_topk_stage2");
}
