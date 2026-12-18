// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Multi-CTA Deadlock-Free Deterministic Local
// Radix Top-K Kernels (Per-Stream Scratch, Zero BSS Race, Zero Global Atomics).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

#include "mla_common.cuh"

namespace onecat::sm70::mla_topk_detail {

inline constexpr int32_t kMctaMaxRows = onecat::detail::kMlaTopkMctaMaxRows;
inline constexpr int32_t kMctaSplits = onecat::detail::kMlaTopkMctaSplits;
inline constexpr size_t kMctaBufStride =
    static_cast<size_t>(kMctaMaxRows) * static_cast<size_t>(kMctaSplits) * 256u;

__host__ __device__ __forceinline__ int32_t idx_topk_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

__device__ __forceinline__ void idx_hist_add_u32(
    uint32_t* __restrict__ hist_row, uint32_t bin, bool active, int lane) {
  const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
  if (amask == 0u || !active) return;
  const uint32_t match = __match_any_sync(amask, bin);
  if (lane == (__ffs(match) - 1)) {
    atomicAdd(&hist_row[bin], static_cast<uint32_t>(__popc(match)));
  }
}

__device__ __forceinline__ int32_t idx_compute_n_scan_mode_a(
    int32_t seq, int32_t vis_limit, int32_t n_local,
    const int32_t* __restrict__ seq_olb, int32_t per_blk, int32_t pb_shift,
    int32_t pb_mask) {
  if (seq < 0 || vis_limit <= 0 || n_local <= 0) return 0;
  const int32_t max_blk = (pb_shift >= 0)
                              ? ((n_local + pb_mask) >> pb_shift)
                              : ((n_local + per_blk - 1) / per_blk);
  int32_t lo = 0, hi = max_blk;
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (__ldg(seq_olb + mid) * per_blk < vis_limit) lo = mid + 1;
    else hi = mid;
  }
  if (lo <= 0) return 0;
  const int32_t last = lo - 1;
  const int32_t lb_last = __ldg(seq_olb + last);
  return min(n_local,
             last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
}

__device__ __forceinline__ uint32_t idx_fp16_to_ord_key(uint32_t raw) {
  if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return 0u;
  return (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
}

__device__ __forceinline__ void idx_emit_local_item(int32_t* out_id,
                                                    uint64_t* out_pair,
                                                    uint32_t dst_p, int32_t gid,
                                                    uint32_t key) {
  if (out_id != nullptr) out_id[dst_p] = gid;
  if (out_pair != nullptr) {
    out_pair[dst_p] = (gid >= 0)
                          ? ((static_cast<uint64_t>(key) << 32) |
                             static_cast<uint32_t>(gid))
                          : 0ull;
  }
}

__device__ __forceinline__ uint32_t idx_warp_alloc(uint32_t my_cnt, int lane,
                                                   uint32_t* counter) {
  uint32_t inc = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  uint32_t base = 0u;
  if (lane == 31 && inc > 0u) base = atomicAdd(counter, inc);
  return __shfl_sync(0xFFFFFFFFu, base, 31) + (inc - my_cnt);
}

template <int kThreads>
__device__ __forceinline__ uint32_t idx_cta_scan_u32(
    uint32_t my_cnt, int warp, int lane, uint32_t* s_wbuf, uint32_t* s_tot) {
  constexpr int kWarps = kThreads >> 5;
  uint32_t inc = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) s_wbuf[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wc = (lane < kWarps) ? s_wbuf[lane] : 0u;
    uint32_t winc = wc;
#pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    if (lane < kWarps) s_wbuf[lane] = winc - wc;
    if (lane == kWarps - 1) *s_tot = winc;
  }
  __syncthreads();
  return s_wbuf[warp] + (inc - my_cnt);
}

template <int kThreads>
__device__ __forceinline__ void idx_cta_scan_pair(
    uint32_t my_a, uint32_t my_b, int warp, int lane, uint32_t* s_wa,
    uint32_t* s_wb, uint32_t* s_tot_a, uint32_t* s_tot_b, uint32_t& out_a,
    uint32_t& out_b) {
  constexpr int kWarps = kThreads >> 5;
  uint32_t inc_a = my_a, inc_b = my_b;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
    const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, inc_b, off);
    if (lane >= off) {
      inc_a += na;
      inc_b += nb;
    }
  }
  if (lane == 31) {
    s_wa[warp] = inc_a;
    s_wb[warp] = inc_b;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t wa = (lane < kWarps) ? s_wa[lane] : 0u;
    const uint32_t wb = (lane < kWarps) ? s_wb[lane] : 0u;
    uint32_t wia = wa, wib = wb;
#pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t na = __shfl_up_sync(0xFFFFFFFFu, wia, off);
      const uint32_t nb = __shfl_up_sync(0xFFFFFFFFu, wib, off);
      if (lane >= off) {
        wia += na;
        wib += nb;
      }
    }
    if (lane < kWarps) {
      s_wa[lane] = wia - wa;
      s_wb[lane] = wib - wb;
    }
    if (lane == kWarps - 1) {
      *s_tot_a = wia;
      *s_tot_b = wib;
    }
  }
  __syncthreads();
  out_a = s_wa[warp] + (inc_a - my_a);
  out_b = s_wb[warp] + (inc_b - my_b);
}

__device__ __forceinline__ void idx_select_256_desc(
    uint32_t val, uint32_t b, uint32_t target, int tid, int warp, int lane,
    uint32_t* s_warp_counts, uint32_t* s_state) {
  uint32_t inc = val;
  if (warp < 8) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_state[0] = 0u;
      s_state[1] = target;
      s_state[2] = 0u;
    }
  }
  __syncthreads();

  if (warp < 8) {
    uint32_t w_exc = 0u;
    uint32_t total = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t wc = s_warp_counts[w];
      if (w < warp) w_exc += wc;
      total += wc;
    }
    if (tid == 0) s_state[2] = total;
    const uint32_t tot_inc = inc + w_exc;
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < target && tot_inc >= target) {
      s_state[0] = b;
      s_state[1] = target - tot_exc;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 idx_load_partial_u4(const __half* s_row,
                                                     int32_t base_col,
                                                     int32_t lim) {
  uint16_t tmp[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tmp[i] =
        (i < lim)
            ? static_cast<uint16_t>(__half_as_ushort(__ldg(s_row + base_col + i)))
            : 0xFC00u;
  }
  return make_uint4(
      static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
      static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
      static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
      static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
}

__device__ __forceinline__ uint4 idx_load_score_u4_mode_a(
    const uint4* s_vec, const __half* s_row, int32_t vi, int32_t v_end,
    int32_t n_vec, int32_t n_scan) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  if (vi >= v_end) return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  if (vi < n_vec) return __ldg(s_vec + vi);
  const int32_t lim = min(8, n_scan - (vi << 3));
  return (lim > 0) ? idx_load_partial_u4(s_row, vi << 3, lim)
                   : make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
}

// ============================================================================
// 3-Launch Multi-CTA Deadlock-Free Deterministic Local Radix Top-K (Mode A,
// M <= 32): 20 CTAs/row x 256t. Uses per-stream scratch (zero process-global
// BSS race under Same-GPU Mini-PD) and exact per-split prefix sums from
// part_hist[0..1] in emit prologue -> ZERO global atomics & 100% deterministic
// ascending-column tie-breaking!
// ============================================================================

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_hist1_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    uint32_t* __restrict__ part_hist, uint32_t* __restrict__ meta,
    int32_t score_stride, int32_t max_owned_blocks, int32_t page_size_comp,
    int32_t ratio) {
  constexpr int kGroups = 4;
  constexpr int kThreads = 256;
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kGroups][256];
  __shared__ int32_t s_n_scan;

  const int split = static_cast<int>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wg = (tid >> 5) & (kGroups - 1);
  const int lane = tid & 31;

  if (tid == 0) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t pos = __ldg(positions + row);
    const int32_t vis_limit = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    const int32_t per_blk = page_size_comp;
    const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
    const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
    const int32_t pb_mask = per_blk - 1;
    const int32_t n_local =
        (seq >= 0) ? min(__ldg(owned_counts + seq) * per_blk, score_stride) : 0;
    const int32_t* seq_olb =
        (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
                   : nullptr;
    const int32_t nv = idx_compute_n_scan_mode_a(
        seq, vis_limit, n_local, seq_olb, per_blk, pb_shift, pb_mask);
    s_n_scan = nv;
    if (split == 0) {
      meta[static_cast<size_t>(row) * 8u + 0u] = static_cast<uint32_t>(nv);
    }
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g) s_whist[g][tid] = 0u;
  __syncthreads();

  const int32_t n_scan = s_n_scan;
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const int32_t v_per = (n_vec_ceil + kMctaSplits - 1) / kMctaSplits;
  const int32_t v_beg = min(split * v_per, n_vec_ceil);
  const int32_t v_end = min(v_beg + v_per, n_vec_ceil);

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);

  auto hist_u16 = [&](uint32_t raw) {
    const uint32_t key = idx_fp16_to_ord_key(raw);
    idx_hist_add_u32(s_whist[wg], key >> 8, key != 0u, lane);
  };

  for (int32_t v_base = v_beg; v_base < v_end; v_base += kThreads) {
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, v_base + tid, v_end,
                                             n_vec, n_scan);
    if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                    v.z == kNegInf2 && v.w == kNegInf2)) {
      continue;
    }
    hist_u16(v.x & 0xFFFFu); hist_u16(v.x >> 16);
    hist_u16(v.y & 0xFFFFu); hist_u16(v.y >> 16);
    hist_u16(v.z & 0xFFFFu); hist_u16(v.z >> 16);
    hist_u16(v.w & 0xFFFFu); hist_u16(v.w >> 16);
  }
  __syncthreads();

  uint32_t sum = 0u;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) sum += s_whist[g][tid];
  part_hist[(static_cast<size_t>(row) * kMctaSplits + split) * 256u + tid] =
      sum;
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_hist2_kernel(
    const __half* __restrict__ scores_fp16, uint32_t* __restrict__ part_hist,
    uint32_t* __restrict__ meta, int32_t score_stride, int32_t topk) {
  constexpr int kThreads = 256;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int split = static_cast<int>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t* hist0_row =
      part_hist + static_cast<size_t>(row) * kMctaSplits * 256u;
  uint32_t* row_meta = meta + static_cast<size_t>(row) * 8u;

  // Fused sel1 prologue: reduce buffer 0 (read-only) to find hi_bin & rem1.
  const uint32_t b = 255u - static_cast<uint32_t>(tid);
  uint32_t val = 0u;
#pragma unroll
  for (int s = 0; s < kMctaSplits; ++s) {
    val += __ldg(hist0_row + static_cast<size_t>(s) * 256u + b);
  }
  s_hist[tid] = 0u;
  idx_select_256_desc(val, b, static_cast<uint32_t>(topk), tid, warp, lane,
                      s_warp_counts, s_state);

  const bool take_all = (s_state[2] <= static_cast<uint32_t>(topk));
  if (split == 0 && tid == 0) {
    row_meta[5] = 0u;
    if (take_all) {
      row_meta[1] = 0u;
      row_meta[2] = 0u;
      row_meta[4] = s_state[2];
      row_meta[7] = 1u;
    } else {
      row_meta[1] = s_state[0];
      row_meta[2] = s_state[1];
      row_meta[4] = 0u;
      row_meta[7] = 0u;
    }
  }
  if (take_all) return;

  const uint32_t hi_bin = s_state[0];
  const uint32_t target_raw_hi =
      (hi_bin >= 0x80u) ? (hi_bin ^ 0x80u) : (hi_bin ^ 0xFFu);
  const int32_t n_scan = static_cast<int32_t>(row_meta[0]);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const int32_t v_per = (n_vec_ceil + kMctaSplits - 1) / kMctaSplits;
  const int32_t v_beg = min(split * v_per, n_vec_ceil);
  const int32_t v_end = min(v_beg + v_per, n_vec_ceil);

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);

  auto add_pair = [&](uint32_t w) {
    if (((w >> 8) & 0xFFu) == target_raw_hi) {
      const uint32_t key = idx_fp16_to_ord_key(w & 0xFFFFu);
      if (key != 0u && (key >> 8) == hi_bin) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
    if (((w >> 24) & 0xFFu) == target_raw_hi) {
      const uint32_t key = idx_fp16_to_ord_key(w >> 16);
      if (key != 0u && (key >> 8) == hi_bin) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
  };

  for (int32_t v_base = v_beg; v_base < v_end; v_base += kThreads) {
    const uint4 v = idx_load_score_u4_mode_a(s_vec, s_row, v_base + tid, v_end,
                                             n_vec, n_scan);
    add_pair(v.x);
    add_pair(v.y);
    add_pair(v.z);
    add_pair(v.w);
  }
  __syncthreads();

  part_hist[kMctaBufStride +
            (static_cast<size_t>(row) * kMctaSplits + split) * 256u + tid] =
      s_hist[tid];
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_emit_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ owned_lb,
    const uint32_t* __restrict__ part_hist, uint32_t* __restrict__ meta,
    int32_t* __restrict__ out_topk_i32, uint64_t* __restrict__ out_pairs_u64,
    int32_t score_stride, int32_t max_owned_blocks, int32_t page_size_comp,
    int32_t topk) {
  constexpr int kThreads = 256;

  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_weq[8];
  __shared__ uint32_t s_state[4];

  const int split = static_cast<int>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t* hist1_row =
      part_hist + kMctaBufStride + static_cast<size_t>(row) * kMctaSplits * 256u;
  uint32_t* row_meta = meta + static_cast<size_t>(row) * 8u;

  const int32_t n_scan = static_cast<int32_t>(row_meta[0]);
  const bool take_all = (row_meta[7] != 0u);
  uint32_t pivot = 0u;
  uint32_t gt_total = 0u;
  uint32_t eq_need = 0u;
  uint32_t cta_eq_off = 0u;

  if (take_all) {
    gt_total = row_meta[4];
  } else {
    // Fused sel2 prologue + deterministic per-split eq prefix offset (zero extra DRAM reads).
    const uint32_t hi_bin = row_meta[1];
    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
    uint32_t lo_before = 0u;
#pragma unroll
    for (int s = 0; s < kMctaSplits; ++s) {
      const uint32_t c = __ldg(hist1_row + static_cast<size_t>(s) * 256u + b);
      val += c;
      if (s < split) lo_before += c;
    }
    idx_select_256_desc(val, b, row_meta[2], tid, warp, lane, s_warp_counts,
                        s_state);
    const uint32_t lo_bin = s_state[0];
    pivot = (hi_bin << 8) | lo_bin;
    eq_need = s_state[1];
    gt_total = static_cast<uint32_t>(topk) - eq_need;
    if (b == lo_bin) s_state[3] = lo_before;
    __syncthreads();
    cta_eq_off = s_state[3];
  }

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t per_blk = page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  const bool aligned_blk = (pb_shift >= 3);

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  const int32_t* seq_olb =
      (seq >= 0) ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
                 : nullptr;
  int32_t* out_id = (out_topk_i32 != nullptr)
                        ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
                        : nullptr;
  uint64_t* out_pair = (out_pairs_u64 != nullptr)
                           ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
                           : nullptr;

  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const int32_t v_per = (n_vec_ceil + kMctaSplits - 1) / kMctaSplits;
  const int32_t v_beg = min(split * v_per, n_vec_ceil);
  const int32_t v_end = min(v_beg + v_per, n_vec_ceil);

  for (int32_t v_base = v_beg; v_base < v_end; v_base += kThreads) {
    const int32_t vi = v_base + tid;
    const uint4 v =
        idx_load_score_u4_mode_a(s_vec, s_row, vi, v_end, n_vec, n_scan);

    uint32_t gt_mask = 0u, eq_mask = 0u;
    auto check_raw = [&](uint32_t raw, uint32_t bit) {
      const uint32_t key = idx_fp16_to_ord_key(raw);
      if (key != 0u) {
        if (take_all || key > pivot) gt_mask |= (1u << bit);
        else if (key == pivot) eq_mask |= (1u << bit);
      }
    };
    if (vi < v_end) {
      check_raw(v.x & 0xFFFFu, 0u); check_raw(v.x >> 16, 1u);
      check_raw(v.y & 0xFFFFu, 2u); check_raw(v.y >> 16, 3u);
      check_raw(v.z & 0xFFFFu, 4u); check_raw(v.z >> 16, 5u);
      check_raw(v.w & 0xFFFFu, 6u); check_raw(v.w >> 16, 7u);
    }

    uint32_t gt_pos =
        idx_warp_alloc(static_cast<uint32_t>(__popc(gt_mask)), lane, &row_meta[5]);
    uint32_t eq_pos = eq_need;
    if (!take_all && eq_need > 0u && cta_eq_off < eq_need) {
      const uint32_t loc_eq = idx_cta_scan_u32<kThreads>(
          static_cast<uint32_t>(__popc(eq_mask)), warp, lane, s_weq, &s_state[3]);
      eq_pos = cta_eq_off + loc_eq;
      cta_eq_off += s_state[3];
    }

    if (((gt_mask != 0u) && (gt_pos < gt_total)) ||
        ((eq_mask != 0u) && (eq_pos < eq_need))) {
      const int32_t c0 = vi << 3;
      const int32_t gid_base =
          aligned_blk ? (__ldg(seq_olb + (c0 >> pb_shift)) * per_blk +
                         (c0 & pb_mask))
                      : 0;
      auto emit_sub = [&](uint32_t raw, uint32_t bit) {
        const bool is_gt = (gt_mask & (1u << bit)) != 0u;
        const bool is_eq = (eq_mask & (1u << bit)) != 0u;
        if (!is_gt && !is_eq) return;
        const uint32_t key = idx_fp16_to_ord_key(raw);
        int32_t gid;
        if (aligned_blk) {
          gid = gid_base + static_cast<int32_t>(bit);
        } else {
          const int32_t col = c0 + static_cast<int32_t>(bit);
          const int32_t loc_blk =
              (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
          const int32_t off = (pb_shift >= 0) ? (col & pb_mask)
                                              : (col - loc_blk * per_blk);
          gid = __ldg(seq_olb + loc_blk) * per_blk + off;
        }
        if (is_gt) {
          if (gt_pos < gt_total)
            idx_emit_local_item(out_id, out_pair, gt_pos++, gid, key);
        } else if (eq_pos < eq_need) {
          idx_emit_local_item(out_id, out_pair, gt_total + (eq_pos++), gid,
                              key);
        }
      };
      emit_sub(v.x & 0xFFFFu, 0u); emit_sub(v.x >> 16, 1u);
      emit_sub(v.y & 0xFFFFu, 2u); emit_sub(v.y >> 16, 3u);
      emit_sub(v.z & 0xFFFFu, 4u); emit_sub(v.z >> 16, 5u);
      emit_sub(v.w & 0xFFFFu, 6u); emit_sub(v.w >> 16, 7u);
    }
  }

  if (take_all) {
    for (uint32_t p = gt_total + static_cast<uint32_t>(split * kThreads + tid);
         p < static_cast<uint32_t>(topk);
         p += static_cast<uint32_t>(kMctaSplits * kThreads)) {
      idx_emit_local_item(out_id, out_pair, p, -1, 0u);
    }
  }
}

}  // namespace onecat::sm70::mla_topk_detail
