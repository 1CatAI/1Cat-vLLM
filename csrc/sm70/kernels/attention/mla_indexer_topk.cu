// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Local Per-Rank 2-Pass FP16 Radix Top-K
// (Multi-CTA Deadlock-Free Cooperative Path for Mode A Decode/Verify,
// 1024-Thread Register-Cached Path, Streaming Prefill Fallback) and Exact
// Global DCP Top-K Merge (1024-Thread Register-Cached Unsorted Fast Path +
// 256-Thread Bitonic-Sorted Path).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

namespace {

constexpr int kMctaMaxRows = 16;
constexpr int kMctaSplits = 20;
__device__ uint32_t g_topk_part_hist[2][kMctaMaxRows][kMctaSplits][256];
__device__ uint32_t g_topk_meta[kMctaMaxRows][8];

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
                                                   uint32_t* ctr) {
  uint32_t inc = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  uint32_t wb = 0u;
  if (lane == 31 && inc > 0u) wb = atomicAdd(ctr, inc);
  wb = __shfl_sync(0xFFFFFFFFu, wb, 31);
  return wb + (inc - my_cnt);
}

__device__ __forceinline__ uint32_t idx_warp_alloc_capped(uint32_t my_cnt,
                                                          int lane,
                                                          uint32_t* ctr,
                                                          uint32_t cap) {
  uint32_t inc = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  uint32_t wb = cap;
  if (lane == 31 && inc > 0u) {
    if (*static_cast<const volatile uint32_t*>(ctr) < cap) {
      wb = atomicAdd(ctr, inc);
    }
  }
  wb = __shfl_sync(0xFFFFFFFFu, wb, 31);
  return wb + (inc - my_cnt);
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

__device__ __forceinline__ void idx_select_256_desc_1warp(
    const uint32_t* __restrict__ hist256, uint32_t hi_prefix, uint32_t target,
    int warp, int lane, uint32_t* __restrict__ s_state) {
  if (warp == 0) {
    if (lane == 0) {
      s_state[0] = hi_prefix; s_state[1] = target;
      s_state[2] = 0u; s_state[3] = 0u;
    }
    __syncwarp();
    uint32_t acc = 0u;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t b = 255u - static_cast<uint32_t>((c << 5) + lane);
      const uint32_t v = hist256[b];
      uint32_t inc = v;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
      }
      const uint32_t tot_inc = acc + inc, tot_exc = tot_inc - v;
      if (tot_exc < target && tot_inc >= target) {
        s_state[0] = hi_prefix | b; s_state[1] = target - tot_exc;
      }
      acc += __shfl_sync(0xFFFFFFFFu, inc, 31);
      if (acc >= target) break;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 idx_mask_tail_u4(uint4 v, int32_t lim) {
  if (lim >= 8) return v;
  if (lim <= 0) {
    return make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  }
  if (lim <= 1) v.x = (v.x & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 2) v.y = 0xFC00FC00u;
  else if (lim == 3) v.y = (v.y & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 4) v.z = 0xFC00FC00u;
  else if (lim == 5) v.z = (v.z & 0x0000FFFFu) | 0xFC000000u;
  if (lim <= 6) v.w = 0xFC00FC00u;
  else if (lim == 7) v.w = (v.w & 0x0000FFFFu) | 0xFC000000u;
  return v;
}

__device__ __forceinline__ uint4 idx_load_partial_u4(const __half* s_row,
                                                     int32_t base_col,
                                                     int32_t lim) {
  uint16_t tmp[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    tmp[i] = (i < lim)
                 ? static_cast<uint16_t>(__half_as_ushort(__ldg(s_row + base_col + i)))
                 : 0xFC00u;
  }
  return make_uint4(static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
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

__device__ __forceinline__ uint4 idx_load_local_u4(
    const uint4* s_vec, const __half* s_row, const int32_t* row_cb, int32_t vi,
    int32_t n_vec, int32_t n_vec_ceil, int32_t n_scan, int32_t vis_limit,
    bool mode_b, int32_t& cb_out) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  cb_out = 0;
  if (vi >= n_vec_ceil) return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  int32_t lim = min(8, n_scan - (vi << 3));
  if (mode_b) {
    cb_out = __ldg(row_cb + vi);
    lim = (cb_out >= 0 && cb_out * 8 < vis_limit)
              ? min(lim, vis_limit - cb_out * 8)
              : 0;
  }
  if (lim <= 0) return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  return (vi < n_vec) ? idx_mask_tail_u4(__ldg(s_vec + vi), lim)
                      : idx_load_partial_u4(s_row, vi << 3, lim);
}

template <int kThreads>
__device__ __forceinline__ void idx_emit_streaming_local(
    const __half* s_row, const uint4* s_vec, const int32_t* seq_olb,
    const int32_t* row_cb, int32_t* out_id, uint64_t* out_pair,
    uint32_t* s_state, int32_t n_scan, int32_t n_vec, int32_t n_vec_ceil,
    int32_t vis_limit, int32_t per_blk, int32_t pb_shift, int32_t pb_mask,
    bool mode_b, bool vec_ok, bool take_all_valid, uint32_t pivot,
    uint32_t gt_total, uint32_t eq_need, int tid, int lane) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  auto emit_warp = [&](bool flag, uint32_t& ctr, uint32_t base_dst,
                       uint32_t lim, int32_t gid, uint32_t key) {
    const uint32_t b = __ballot_sync(0xFFFFFFFFu, flag);
    if (b == 0u) return;
    uint32_t bp = 0u;
    if (lane == 0) bp = atomicAdd(&ctr, __popc(b));
    bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
    if (flag) {
      const uint32_t p = bp + __popc(b & ((1u << lane) - 1u));
      if (p < lim) idx_emit_local_item(out_id, out_pair, base_dst + p, gid, key);
    }
  };
  auto emit_checked = [&](uint32_t raw, int32_t col, int32_t cb_hint) {
    bool is_gt = false, is_eq = false;
    const uint32_t key = idx_fp16_to_ord_key(raw);
    int32_t gid = -1;
    if (key != 0u && (take_all_valid || key >= pivot)) {
      if (mode_b) {
        gid = cb_hint * 8 + (col & 7);
      } else {
        const int32_t loc_blk =
            (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
        const int32_t off = (pb_shift >= 0) ? (col & pb_mask)
                                            : (col - loc_blk * per_blk);
        gid = __ldg(seq_olb + loc_blk) * per_blk + off;
      }
      if (gid >= 0 && gid < vis_limit) {
        is_gt = (take_all_valid || key > pivot);
        is_eq = !is_gt;
      }
    }
    emit_warp(is_gt, s_state[2], 0u, gt_total, gid, key);
    emit_warp(is_eq, s_state[3], gt_total, eq_need, gid, key);
  };
  if (vec_ok) {
    for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
      const int32_t vi = base + tid;
      int32_t cb = 0;
      const uint4 v = idx_load_local_u4(s_vec, s_row, row_cb, vi, n_vec,
                                        n_vec_ceil, n_scan, vis_limit, mode_b,
                                        cb);
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) {
        continue;
      }
      const int32_t c0 = vi << 3;
      emit_checked(v.x & 0xFFFFu, c0 + 0, cb); emit_checked(v.x >> 16, c0 + 1, cb);
      emit_checked(v.y & 0xFFFFu, c0 + 2, cb); emit_checked(v.y >> 16, c0 + 3, cb);
      emit_checked(v.z & 0xFFFFu, c0 + 4, cb); emit_checked(v.z >> 16, c0 + 5, cb);
      emit_checked(v.w & 0xFFFFu, c0 + 6, cb); emit_checked(v.w >> 16, c0 + 7, cb);
    }
  } else {
    for (int32_t base = 0; base < n_scan; base += kThreads) {
      const int32_t col = base + tid;
      int32_t cb = 0;
      uint32_t raw = 0xFC00u;
      if (col < n_scan) {
        bool ok = true;
        if (mode_b) {
          cb = __ldg(row_cb + (col >> 3));
          ok = (cb >= 0 && cb * 8 + (col & 7) < vis_limit);
        }
        if (ok) raw = static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
      }
      emit_checked(raw, col, cb);
    }
  }
}

template <bool kAllowRegCache>
struct IdxRegBuf {
  uint4 v[5];
};
template <>
struct IdxRegBuf<false> {};

// ============================================================================
// 1 & 2. Single-CTA Local Per-Rank 2-Pass FP16 Radix Top-K Body:
//   - <1024, 16, true>: Register-cached (n_scan <= 40,960, ZERO Pass2/Emit HBM2)
//   - <256, 8, false>:  High-occupancy streaming prefill (M > 80)
// ============================================================================

template <int kThreads, int kHistGroups, bool kAllowRegCache>
__device__ __forceinline__ void idx_local_radix_body(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  constexpr int kMaxRegIters = 5;  // 5 * 1024 * 8 = 40,960 scores in registers.
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kHistGroups][256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int wg = warp & (kHistGroups - 1);
  const int lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t pos = __ldg(positions + row);
  const int32_t raw_vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
  const int32_t vis_limit = (elem_group_size == 8) ? ((raw_vis + 7) >> 3) : raw_vis;

  const bool mode_b = (cand_blocks != nullptr);
  const int32_t per_blk =
      (elem_group_size == 8) ? max(1, page_size_comp >> 3) : page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  int32_t n_local = 0;
  if (mode_b) n_local = min(num_cand_blocks * 8, score_stride);
  else if (seq >= 0) n_local = min(__ldg(owned_counts + seq) * per_blk, score_stride);

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const int32_t* seq_olb =
      (!mode_b && seq >= 0)
          ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
          : nullptr;
  const int32_t* row_cb =
      mode_b ? (cand_blocks + static_cast<int64_t>(row) * num_cand_blocks)
             : nullptr;
  int32_t* out_id = (out_topk_i32 != nullptr)
                        ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
                        : nullptr;
  uint64_t* out_pair = (out_pairs_u64 != nullptr)
                           ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
                           : nullptr;

  if (tid == 0) {
    const int32_t nv = mode_b
                           ? n_local
                           : idx_compute_n_scan_mode_a(seq, vis_limit, n_local,
                                                       seq_olb, per_blk,
                                                       pb_shift, pb_mask);
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();

  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  const bool use_reg =
      kAllowRegCache && vec_ok && (n_vec_ceil <= kMaxRegIters * kThreads);
  const int32_t n_iters = (n_vec_ceil + kThreads - 1) / kThreads;

  [[maybe_unused]] IdxRegBuf<kAllowRegCache> reg;
  if constexpr (kAllowRegCache) {
    if (use_reg) {
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        int32_t cb_unused = 0;
        reg.v[it] =
            (it < n_iters)
                ? idx_load_local_u4(s_vec, s_row, row_cb, it * kThreads + tid,
                                    n_vec, n_vec_ceil, n_scan, vis_limit,
                                    mode_b, cb_unused)
                : make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      }
    }
  }

  auto scan_scores = [&](auto on_u4, auto on_u16) {
    if (use_reg) {
      if constexpr (kAllowRegCache) {
#pragma unroll
        for (int it = 0; it < kMaxRegIters; ++it) {
          if (it < n_iters) on_u4(reg.v[it]);
        }
      }
    } else if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        int32_t cb_unused = 0;
        on_u4(idx_load_local_u4(s_vec, s_row, row_cb, base + tid, n_vec,
                                n_vec_ceil, n_scan, vis_limit, mode_b,
                                cb_unused));
      }
    } else {
      for (int32_t base = 0; base < n_scan; base += kThreads) {
        const int32_t col = base + tid;
        uint32_t raw = 0xFC00u;
        if (col < n_scan) {
          bool ok = true;
          if (mode_b) {
            const int32_t cb = __ldg(row_cb + (col >> 3));
            ok = (cb >= 0 && cb * 8 + (col & 7) < vis_limit);
          }
          if (ok) raw = static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
        }
        on_u16(raw);
      }
    }
  };

  uint32_t pivot = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all_valid = false;

  // Pass 1 (upper 8 bits): warp-group-banked histogram + 2-barrier select.
  {
    uint4* wz = reinterpret_cast<uint4*>(s_whist);
    constexpr int kZeroU4 = (kHistGroups * 256) >> 2;
#pragma unroll
    for (int i = tid; i < kZeroU4; i += kThreads) wz[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    auto p1_u16 = [&](uint32_t raw) {
      const uint32_t key = idx_fp16_to_ord_key(raw);
      idx_hist_add_u32(s_whist[wg], key >> 8, key != 0u, lane);
    };
    auto p1_u4 = [&](uint4 v) {
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) {
        return;
      }
      p1_u16(v.x & 0xFFFFu); p1_u16(v.x >> 16);
      p1_u16(v.y & 0xFFFFu); p1_u16(v.y >> 16);
      p1_u16(v.z & 0xFFFFu); p1_u16(v.z >> 16);
      p1_u16(v.w & 0xFFFFu); p1_u16(v.w >> 16);
    };
    scan_scores(p1_u4, p1_u16);
    __syncthreads();

    uint32_t b = 0u, val = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kHistGroups; ++w) val += s_whist[w][b];
    }
    idx_select_256_desc(val, b, rem, tid, warp, lane, s_warp_counts, s_state);
    if (s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
    } else {
      const uint32_t hi_bin = s_state[0];
      rem = s_state[1];
      // Pass 2 (lower 8 bits): sparse 1 KiB histogram (zero MATCH.ANY) + 1-warp select.
      if (tid < 256) s_whist[0][tid] = 0u;
      __syncthreads();

      auto p2_u16 = [&](uint32_t raw) {
        const uint32_t key = idx_fp16_to_ord_key(raw);
        if (key != 0u && (key >> 8) == hi_bin) {
          atomicAdd(&s_whist[0][key & 0xFFu], 1u);
        }
      };
      auto p2_u4 = [&](uint4 v) {
        p2_u16(v.x & 0xFFFFu); p2_u16(v.x >> 16);
        p2_u16(v.y & 0xFFFFu); p2_u16(v.y >> 16);
        p2_u16(v.z & 0xFFFFu); p2_u16(v.z >> 16);
        p2_u16(v.w & 0xFFFFu); p2_u16(v.w >> 16);
      };
      scan_scores(p2_u4, p2_u16);
      __syncthreads();
      idx_select_256_desc_1warp(s_whist[0], hi_bin << 8, rem, warp, lane,
                                s_state);
      pivot = s_state[0];
      rem = s_state[1];
    }
  }

  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  if (take_all_valid) {
    if (tid == 0) { s_state[2] = 0u; s_state[3] = 0u; }
    __syncthreads();
  }

  if (use_reg) {
    if constexpr (kAllowRegCache) {
      uint64_t gt_mask = 0ull, eq_mask = 0ull;
      auto check_raw = [&](uint32_t raw, int bit) {
        const uint32_t key = idx_fp16_to_ord_key(raw);
        if (key != 0u) {
          if (take_all_valid || key > pivot) gt_mask |= (1ull << bit);
          else if (key == pivot) eq_mask |= (1ull << bit);
        }
      };
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        if (it < n_iters) {
          const uint4 v = reg.v[it];
          const int b0 = it * 8;
          check_raw(v.x & 0xFFFFu, b0 + 0); check_raw(v.x >> 16, b0 + 1);
          check_raw(v.y & 0xFFFFu, b0 + 2); check_raw(v.y >> 16, b0 + 3);
          check_raw(v.z & 0xFFFFu, b0 + 4); check_raw(v.z >> 16, b0 + 5);
          check_raw(v.w & 0xFFFFu, b0 + 6); check_raw(v.w >> 16, b0 + 7);
        }
      }
      const uint32_t gt_pos = idx_warp_alloc(
          static_cast<uint32_t>(__popcll(gt_mask)), lane, &s_state[2]);
      const uint32_t eq_pos = idx_warp_alloc(
          static_cast<uint32_t>(__popcll(eq_mask)), lane, &s_state[3]);

      auto emit_from_mask = [&](uint64_t mask, uint32_t pos, uint32_t base_dst,
                                uint32_t lim) {
        if (mask == 0ull || pos >= lim) return;
#pragma unroll
        for (int it = 0; it < kMaxRegIters; ++it) {
          uint32_t m8 = static_cast<uint32_t>((mask >> (it * 8)) & 0xFFull);
          if (m8 == 0u) continue;
          const uint4 v = reg.v[it];
          const int32_t vi = it * kThreads + tid;
          const int32_t cb = mode_b ? __ldg(row_cb + vi) : 0;
          while (m8 != 0u && pos < lim) {
            const int sub = __ffs(m8) - 1;
            m8 &= (m8 - 1u);
            const uint32_t word =
                (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
            const uint32_t raw = (sub & 1) ? (word >> 16) : (word & 0xFFFFu);
            const uint32_t key =
                (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
            const int32_t col = (vi << 3) + sub;
            int32_t gid;
            if (mode_b) {
              gid = cb * 8 + sub;
            } else {
              const int32_t loc_blk =
                  (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
              const int32_t off = (pb_shift >= 0) ? (col & pb_mask)
                                                  : (col - loc_blk * per_blk);
              gid = __ldg(seq_olb + loc_blk) * per_blk + off;
            }
            idx_emit_local_item(out_id, out_pair, base_dst + pos, gid, key);
            ++pos;
          }
        }
      };
      emit_from_mask(gt_mask, gt_pos, 0u, gt_total);
      emit_from_mask(eq_mask, eq_pos, gt_total, eq_need);
    }
  } else {
    idx_emit_streaming_local<kThreads>(
        s_row, s_vec, seq_olb, row_cb, out_id, out_pair, s_state, n_scan, n_vec,
        n_vec_ceil, vis_limit, per_blk, pb_shift, pb_mask, mode_b, vec_ok,
        take_all_valid, pivot, gt_total, eq_need, tid, lane);
  }
  __syncthreads();
  const uint32_t written = min(s_state[2], gt_total) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    idx_emit_local_item(out_id, out_pair, p, -1, 0u);
  }
}

__global__ __launch_bounds__(1024, 1) void mla_index_topk_local_reg_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  idx_local_radix_body<1024, 16, true>(
      scores_fp16, token_to_seq, positions, owned_lb, owned_counts, cand_blocks,
      out_topk_i32, out_pairs_u64, score_stride, max_owned_blocks,
      page_size_comp, ratio, elem_group_size, num_cand_blocks, topk);
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_local_prefill_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  idx_local_radix_body<256, 8, false>(
      scores_fp16, token_to_seq, positions, owned_lb, owned_counts, cand_blocks,
      out_topk_i32, out_pairs_u64, score_stride, max_owned_blocks,
      page_size_comp, ratio, elem_group_size, num_cand_blocks, topk);
}

// ============================================================================
// 2b. 3-Launch Multi-CTA Deadlock-Free Cooperative Local Radix Top-K (Mode A,
//     M <= 16): 20 CTAs/row x 256t (80 CTAs @ M=4 = 100% V100 SM saturation).
//     Fuses sel1 into hist2 prologue & sel2 into emit prologue (eliminates 2
//     kernel launches/layer!), uses double-buffered L2 partial histograms for
//     zero-race reads, 1 KiB single-pass SMEM in hist2 (zero MATCH.ANY), and
//     CTA-aggregated global atomics in emit (8x less global atomic contention).
// ============================================================================

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_hist1_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio) {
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
      g_topk_meta[row][0] = static_cast<uint32_t>(nv);
      g_topk_meta[row][5] = 0u;
      g_topk_meta[row][6] = 0u;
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
    const uint4 v =
        idx_load_score_u4_mode_a(s_vec, s_row, v_base + tid, v_end, n_vec, n_scan);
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
  g_topk_part_hist[0][row][split][tid] = sum;
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_hist2_kernel(
    const __half* __restrict__ scores_fp16, int32_t score_stride, int32_t topk) {
  constexpr int kThreads = 256;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int split = static_cast<int>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Fused sel1 prologue: reduce buffer 0 (read-only) to find hi_bin & rem1.
  const uint32_t b = 255u - static_cast<uint32_t>(tid);
  uint32_t val = 0u;
#pragma unroll
  for (int s = 0; s < kMctaSplits; ++s) {
    val += __ldg(&g_topk_part_hist[0][row][s][b]);
  }
  s_hist[tid] = 0u;
  idx_select_256_desc(val, b, static_cast<uint32_t>(topk), tid, warp, lane,
                      s_warp_counts, s_state);

  const bool take_all = (s_state[2] <= static_cast<uint32_t>(topk));
  if (split == 0 && tid == 0) {
    if (take_all) {
      g_topk_meta[row][1] = 0u;
      g_topk_meta[row][2] = 0u;
      g_topk_meta[row][4] = s_state[2];
      g_topk_meta[row][7] = 1u;
    } else {
      g_topk_meta[row][1] = s_state[0];
      g_topk_meta[row][2] = s_state[1];
      g_topk_meta[row][4] = 0u;
      g_topk_meta[row][7] = 0u;
    }
  }
  if (take_all) return;

  const uint32_t hi_bin = s_state[0];
  const uint32_t target_raw_hi =
      (hi_bin >= 0x80u) ? (hi_bin ^ 0x80u) : (hi_bin ^ 0xFFu);
  const int32_t n_scan = static_cast<int32_t>(g_topk_meta[row][0]);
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
    const uint4 v =
        idx_load_score_u4_mode_a(s_vec, s_row, v_base + tid, v_end, n_vec, n_scan);
    add_pair(v.x);
    add_pair(v.y);
    add_pair(v.z);
    add_pair(v.w);
  }
  __syncthreads();

  g_topk_part_hist[1][row][split][tid] = s_hist[tid];
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_mcta_emit_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ owned_lb, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t topk) {
  constexpr int kThreads = 256;

  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_weq[8];
  __shared__ uint32_t s_state[4];

  const int split = static_cast<int>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t n_scan = static_cast<int32_t>(g_topk_meta[row][0]);
  const bool take_all = (g_topk_meta[row][7] != 0u);
  uint32_t pivot = 0u;
  uint32_t gt_total = 0u;
  uint32_t eq_need = 0u;

  if (take_all) {
    gt_total = g_topk_meta[row][4];
  } else {
    // Fused sel2 prologue: reduce buffer 1 (read-only) to find lo_bin & eq_need.
    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int s = 0; s < kMctaSplits; ++s) {
      val += __ldg(&g_topk_part_hist[1][row][s][b]);
    }
    idx_select_256_desc(val, b, g_topk_meta[row][2], tid, warp, lane,
                        s_warp_counts, s_state);
    pivot = (g_topk_meta[row][1] << 8) | s_state[0];
    eq_need = s_state[1];
    gt_total = static_cast<uint32_t>(topk) - eq_need;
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
  int32_t* out_id =
      (out_topk_i32 != nullptr)
          ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
          : nullptr;
  uint64_t* out_pair =
      (out_pairs_u64 != nullptr)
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

    // CTA-aggregated allocation: 1 global atomicAdd per CTA (8x less contention!).
    const uint32_t my_gt = static_cast<uint32_t>(__popc(gt_mask));
    const uint32_t my_eq = static_cast<uint32_t>(__popc(eq_mask));
    uint32_t gt_inc = my_gt, eq_inc = my_eq;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t ng = __shfl_up_sync(0xFFFFFFFFu, gt_inc, off);
      const uint32_t ne = __shfl_up_sync(0xFFFFFFFFu, eq_inc, off);
      if (lane >= off) { gt_inc += ng; eq_inc += ne; }
    }
    if (lane == 31) {
      s_warp_counts[warp] = gt_inc;
      s_weq[warp] = eq_inc;
    }
    __syncthreads();

    if (warp == 0) {
      const uint32_t wg = (lane < 8) ? s_warp_counts[lane] : 0u;
      const uint32_t we = (lane < 8) ? s_weq[lane] : 0u;
      uint32_t wgi = wg, wei = we;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t ng = __shfl_up_sync(0xFFFFFFFFu, wgi, off);
        const uint32_t ne = __shfl_up_sync(0xFFFFFFFFu, wei, off);
        if (lane >= off) { wgi += ng; wei += ne; }
      }
      if (lane < 8) {
        s_warp_counts[lane] = wgi - wg;
        s_weq[lane] = wei - we;
      }
      if (lane == 7) {
        s_state[2] = (wgi > 0u) ? atomicAdd(&g_topk_meta[row][5], wgi) : gt_total;
        uint32_t eq_b = eq_need;
        if (wei > 0u && eq_need > 0u &&
            *static_cast<const volatile uint32_t*>(&g_topk_meta[row][6]) < eq_need) {
          eq_b = atomicAdd(&g_topk_meta[row][6], wei);
        }
        s_state[3] = eq_b;
      }
    }
    __syncthreads();

    uint32_t gt_pos = s_state[2] + s_warp_counts[warp] + (gt_inc - my_gt);
    uint32_t eq_pos = s_state[3] + s_weq[warp] + (eq_inc - my_eq);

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
          idx_emit_local_item(out_id, out_pair, gt_total + (eq_pos++), gid, key);
        }
      };
      emit_sub(v.x & 0xFFFFu, 0u); emit_sub(v.x >> 16, 1u);
      emit_sub(v.y & 0xFFFFu, 2u); emit_sub(v.y >> 16, 3u);
      emit_sub(v.z & 0xFFFFu, 4u); emit_sub(v.z >> 16, 5u);
      emit_sub(v.w & 0xFFFFu, 6u); emit_sub(v.w >> 16, 7u);
    }
    if (v_base + kThreads < v_end) __syncthreads();
  }

  if (take_all) {
    for (uint32_t p = gt_total + static_cast<uint32_t>(split * kThreads + tid);
         p < static_cast<uint32_t>(topk);
         p += static_cast<uint32_t>(kMctaSplits * kThreads)) {
      idx_emit_local_item(out_id, out_pair, p, -1, 0u);
    }
  }
}

// ============================================================================
// 3. Global DCP Top-K Merge
//    3a. 1024-Thread Register-Cached Unsorted Fast Path (total_in <= 8192,
//        sort_ascending == 0): vectorized ulonglong2 (128b) loads into p0..p7,
//        11-bit (2048-bin, 8 KiB) + optional 5-bit (32-bin, 1-warp!) radix
//        selection, and coalesced SMEM-staged int2 output flush (lmem == 0B).
//    3b. 256-Thread Streaming + Optional Bitonic Asc Sort Fallback.
// ============================================================================

__global__ __launch_bounds__(1024, 1) void mla_index_topk_merge_reg_unsorted_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk) {
  constexpr int kThreads = 1024;

  __shared__ union {
    uint32_t hist11[2048];
    int32_t out_ids[2048];
  } s_buf;
  __shared__ uint32_t s_hist5[32];
  __shared__ uint32_t s_warp_counts[32];
  __shared__ uint32_t s_state[6];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  const uint32_t target = static_cast<uint32_t>(topk);
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  const bool tk_pow2 = ((topk & (topk - 1)) == 0);
  const int32_t tk_shift = tk_pow2 ? idx_topk_pow2_shift(topk) : -1;
  const int32_t tk_mask = topk - 1;
  const bool vec2_ok =
      ((reinterpret_cast<uintptr_t>(gathered_pairs_u64) & 15u) == 0u) &&
      ((topk & 1) == 0);

  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  if (vec2_ok) {
    const int32_t topk_p2 = topk >> 1;
    const int32_t total_p2 = total_in >> 1;
    const int32_t tk2_shift = (tk_shift > 0) ? (tk_shift - 1) : -1;
    const int32_t tk2_mask = topk_p2 - 1;
    const ulonglong2* base_v2 =
        reinterpret_cast<const ulonglong2*>(gathered_pairs_u64);
    auto load_v2 = [&](int32_t pi) -> ulonglong2 {
      if (pi >= total_p2) return make_ulonglong2(0ull, 0ull);
      const int32_t r = (tk2_shift >= 0) ? (pi >> tk2_shift) : (pi / topk_p2);
      const int32_t j2 =
          (tk2_shift >= 0) ? (pi & tk2_mask) : (pi - r * topk_p2);
      return __ldg(base_v2 +
                   (static_cast<int64_t>(r) * num_rows + row) * topk_p2 + j2);
    };
    const ulonglong2 u0 = load_v2(tid), u1 = load_v2(1024 + tid);
    const ulonglong2 u2 = load_v2(2048 + tid), u3 = load_v2(3072 + tid);
    p0 = u0.x; p1 = u0.y; p2 = u1.x; p3 = u1.y;
    p4 = u2.x; p5 = u2.y; p6 = u3.x; p7 = u3.y;
  } else {
    auto load_p = [&](int32_t idx) -> uint64_t {
      if (idx >= total_in) return 0ull;
      const int32_t r = (tk_shift >= 0) ? (idx >> tk_shift) : (idx / topk);
      const int32_t j = (tk_shift >= 0) ? (idx & tk_mask) : (idx - r * topk);
      return __ldg(gathered_pairs_u64 +
                   (static_cast<int64_t>(r) * num_rows + row) * topk + j);
    };
    p0 = load_p(tid);        p1 = load_p(1024 + tid);
    p2 = load_p(2048 + tid); p3 = load_p(3072 + tid);
    p4 = load_p(4096 + tid); p5 = load_p(5120 + tid);
    p6 = load_p(6144 + tid); p7 = load_p(7168 + tid);
  }

  s_buf.hist11[tid] = 0u;
  s_buf.hist11[tid + 1024] = 0u;
  if (tid < 32) s_hist5[tid] = 0u;
  if (tid < 6) s_state[tid] = 0u;
  __syncthreads();

  auto hist11_p = [&](uint64_t p) {
    const uint32_t key = static_cast<uint32_t>(p >> 32);
    idx_hist_add_u32(s_buf.hist11, (key >> 5) & 0x7FFu, p != 0ull, lane);
  };
  hist11_p(p0); hist11_p(p1);
  if (total_in > 2048) { hist11_p(p2); hist11_p(p3); }
  if (total_in > 4096) { hist11_p(p4); hist11_p(p5); }
  if (total_in > 6144) { hist11_p(p6); hist11_p(p7); }
  __syncthreads();

  const uint32_t b_hi = 2047u - static_cast<uint32_t>(tid << 1);
  const uint32_t b_lo = b_hi - 1u;
  const uint32_t v_hi = s_buf.hist11[b_hi];
  const uint32_t v_lo = s_buf.hist11[b_lo];
  const uint32_t val = v_hi + v_lo;
  uint32_t inc = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
    if (lane >= off) inc += n;
  }
  if (lane == 31) s_warp_counts[warp] = inc;
  __syncthreads();

  if (warp == 0) {
    const uint32_t wc = s_warp_counts[lane];
    uint32_t winc = wc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    s_warp_counts[lane] = winc - wc;
    if (lane == 31) s_state[2] = winc;
  }
  __syncthreads();

  const uint32_t total_valid = s_state[2];
  const uint32_t tot_inc = inc + s_warp_counts[warp];
  const uint32_t tot_exc = tot_inc - val;
  if (total_valid > target && tot_exc < target && tot_inc >= target) {
    if (tot_exc + v_hi >= target) {
      s_state[0] = b_hi; s_state[1] = target - tot_exc; s_state[3] = v_hi;
    } else {
      s_state[0] = b_lo; s_state[1] = target - (tot_exc + v_hi); s_state[3] = v_lo;
    }
  }
  __syncthreads();

  const bool take_all = (total_valid <= target);
  const uint32_t pivot11 = s_state[0];
  const uint32_t rem5 = s_state[1];
  const bool exact_11 = (!take_all) && (rem5 == s_state[3]);

  uint32_t pivot = 0u, gt_total = target, eq_need = 0u;
  if (exact_11) {
    pivot = pivot11 << 5;
  } else if (!take_all) {
    auto hist5_p = [&](uint64_t p) {
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key >> 5) == pivot11) atomicAdd(&s_hist5[key & 31u], 1u);
      }
    };
    hist5_p(p0); hist5_p(p1);
    if (total_in > 2048) { hist5_p(p2); hist5_p(p3); }
    if (total_in > 4096) { hist5_p(p4); hist5_p(p5); }
    if (total_in > 6144) { hist5_p(p6); hist5_p(p7); }
    __syncthreads();

    if (warp == 0) {
      const uint32_t b5 = 31u - static_cast<uint32_t>(lane);
      const uint32_t v5 = s_hist5[b5];
      uint32_t inc5 = v5;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc5, off);
        if (lane >= off) inc5 += n;
      }
      const uint32_t exc5 = inc5 - v5;
      if (exc5 < rem5 && inc5 >= rem5) {
        s_state[0] = (pivot11 << 5) | b5;
        s_state[1] = rem5 - exc5;
      }
    }
    __syncthreads();
    pivot = s_state[0];
    eq_need = s_state[1];
    gt_total = target - eq_need;
  }

  uint32_t gt_mask = 0u, eq_mask = 0u;
  auto check_p = [&](uint64_t p, uint32_t bit) {
    if (p != 0ull) {
      const uint32_t key = static_cast<uint32_t>(p >> 32);
      if (take_all || (exact_11 ? (key >= pivot) : (key > pivot))) gt_mask |= (1u << bit);
      else if (!exact_11 && key == pivot) eq_mask |= (1u << bit);
    }
  };
  check_p(p0, 0u); check_p(p1, 1u);
  if (total_in > 2048) { check_p(p2, 2u); check_p(p3, 3u); }
  if (total_in > 4096) { check_p(p4, 4u); check_p(p5, 5u); }
  if (total_in > 6144) { check_p(p6, 6u); check_p(p7, 7u); }

  uint32_t gt_pos =
      idx_warp_alloc(static_cast<uint32_t>(__popc(gt_mask)), lane, &s_state[4]);
  uint32_t eq_pos = idx_warp_alloc_capped(
      static_cast<uint32_t>(__popc(eq_mask)), lane, &s_state[5], eq_need);

  const bool use_smem_stage = (topk <= 2048);
  int32_t* dst = use_smem_stage ? s_buf.out_ids : out_row;
  if ((gt_mask | eq_mask) != 0u) {
    auto emit_p = [&](uint64_t p, uint32_t bit) {
      if (gt_mask & (1u << bit)) {
        if (gt_pos < gt_total) dst[gt_pos++] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      } else if (eq_mask & (1u << bit)) {
        if (eq_pos < eq_need) dst[gt_total + (eq_pos++)] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      }
    };
    emit_p(p0, 0u); emit_p(p1, 1u); emit_p(p2, 2u); emit_p(p3, 3u);
    emit_p(p4, 4u); emit_p(p5, 5u); emit_p(p6, 6u); emit_p(p7, 7u);
  }
  __syncthreads();

  const uint32_t written = min(s_state[4], gt_total) + min(s_state[5], eq_need);
  if (use_smem_stage) {
    if (((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) && ((topk & 1) == 0)) {
      const uint32_t p2 = static_cast<uint32_t>(tid << 1);
      if (p2 < target) {
        const int32_t v0 = (p2 < written) ? s_buf.out_ids[p2] : -1;
        const int32_t v1 = (p2 + 1u < written) ? s_buf.out_ids[p2 + 1u] : -1;
        reinterpret_cast<int2*>(out_row)[tid] = make_int2(v0, v1);
      }
    } else {
      for (uint32_t p = static_cast<uint32_t>(tid); p < target; p += kThreads) {
        out_row[p] = (p < written) ? s_buf.out_ids[p] : -1;
      }
    }
  } else {
    for (uint32_t p = written + static_cast<uint32_t>(tid); p < target;
         p += kThreads) {
      out_row[p] = -1;
    }
  }
}

__global__ __launch_bounds__(256, 4) void mla_index_topk_merge_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk, int32_t sort_ascending) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kMaxSort = 2048;

  // Alias warp-private histogram (8 KB) & bitonic sort scratch (8 KB) -> 8 KB SMEM total!
  __shared__ union {
    uint32_t whist[kWarps][256];
    int32_t ids[kMaxSort];
  } s_mem;
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  const bool tk_pow2 = ((topk & (topk - 1)) == 0);
  const int32_t tk_shift = tk_pow2 ? idx_topk_pow2_shift(topk) : -1;
  const int32_t tk_mask = topk - 1;
  auto load_pair = [&](int32_t idx) -> uint64_t {
    const int32_t r = (tk_shift >= 0) ? (idx >> tk_shift) : (idx / topk);
    const int32_t j = (tk_shift >= 0) ? (idx & tk_mask) : (idx - r * topk);
    return __ldg(gathered_pairs_u64 +
                 (static_cast<int64_t>(r) * num_rows + row) * topk + j);
  };

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s_mem.whist[w][tid] = 0u;
    __syncthreads();

    for (int32_t idx = tid; idx < total_in; idx += kThreads) {
      const uint64_t p = load_pair(idx);
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&s_mem.whist[warp][(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) val += s_mem.whist[w][b];
    idx_select_256_desc(val, b, rem, tid, warp, lane, s_warp_counts, s_state);

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all = true;
      break;
    }

    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  if (tid == 0) s_state[2] = 0u;
  __syncthreads();

  const bool use_smem_sort = (sort_ascending != 0) && (topk <= kMaxSort);
  int32_t* dst_buf = use_smem_sort ? s_mem.ids : out_row;

  auto collect_merge = [&](bool gt_only) {
    for (int32_t base = 0; base < total_in; base += kThreads) {
      const int32_t idx = base + tid;
      uint64_t p = 0ull;
      bool take = false;
      if (idx < total_in) {
        p = load_pair(idx);
        if (p != 0ull) {
          const uint32_t key = static_cast<uint32_t>(p >> 32);
          take = take_all ? true : (gt_only ? (key > pivot) : (key == pivot));
        }
      }
      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
      const uint32_t wcnt = __popc(ballot);
      if (wcnt > 0u) {
        uint32_t wbase = 0u;
        if (lane == 0) wbase = atomicAdd(&s_state[2], wcnt);
        wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
        if (take) {
          const uint32_t dst_p = wbase + __popc(ballot & ((1u << lane) - 1u));
          if (dst_p < static_cast<uint32_t>(topk)) {
            dst_buf[dst_p] = static_cast<int32_t>(p & 0xFFFFFFFFu);
          }
        }
      }
    }
  };

  if (take_all) {
    collect_merge(true);
  } else {
    collect_merge(true);
    __syncthreads();
    if (s_state[2] < static_cast<uint32_t>(topk)) collect_merge(false);
  }
  __syncthreads();

  const uint32_t written = min(s_state[2], static_cast<uint32_t>(topk));
  if (!use_smem_sort) {
    for (uint32_t p = written + static_cast<uint32_t>(tid);
         p < static_cast<uint32_t>(topk); p += kThreads) {
      out_row[p] = -1;
    }
    return;
  }

  // Round up to next power-of-2 for hybrid register-shuffle + SMEM bitonic sort.
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2;
       p += kThreads) {
    s_mem.ids[p] = INT_MAX;
  }
  __syncthreads();

  auto warp_bitonic_merge = [&](int32_t v, bool asc, int32_t j_start) {
    for (int32_t j = j_start; j > 0; j >>= 1) {
      const int32_t partner = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool take_max = (((lane & j) != 0) == asc);
      v = take_max ? max(v, partner) : min(v, partner);
    }
    return v;
  };

  // Stages k = 2..32: 100% in-register warp shuffle (eliminates 15 __syncthreads()!).
  for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
    int32_t v = s_mem.ids[base + lane];
#pragma unroll
    for (int32_t k = 2; k <= 32 && k <= n_pow2; k <<= 1) {
      const bool asc = (((base + lane) & k) == 0);
      v = warp_bitonic_merge(v, asc, k >> 1);
    }
    s_mem.ids[base + lane] = v;
  }
  __syncthreads();

  // Stages k = 64..n_pow2: SMEM for j >= 32, register warp-shuffle for j = 16..1!
  for (int32_t k = 64; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < n_pow2; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_mem.ids[i], b = s_mem.ids[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            s_mem.ids[i] = b;
            s_mem.ids[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    const bool final_stage = (k == n_pow2);
    for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
      const int32_t v =
          warp_bitonic_merge(s_mem.ids[base + lane], (base & k) == 0, 16);
      if (final_stage) {
        if (base + lane < topk) out_row[base + lane] = (v == INT_MAX) ? -1 : v;
      } else {
        s_mem.ids[base + lane] = v;
      }
    }
    if (!final_stage) __syncthreads();
  }
  if (n_pow2 < 64) {
    for (int32_t p = tid; p < topk; p += kThreads) {
      out_row[p] = (s_mem.ids[p] == INT_MAX) ? -1 : s_mem.ids[p];
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_local: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  const bool mode_b = (desc->cand_blocks != nullptr);
  if (!desc->scores_fp16 || !desc->token_to_seq || !desc->positions ||
      (!desc->out_topk_i32 && !desc->out_pairs_u64) ||
      desc->score_stride <= 0 || (desc->ratio != 1 && desc->ratio != 2) ||
      (desc->elem_group_size != 1 && desc->elem_group_size != 8) ||
      (!mode_b && (!desc->owned_lb || !desc->owned_counts ||
                   desc->max_owned_blocks <= 0 || desc->page_size_comp <= 0)) ||
      (mode_b && desc->num_cand_blocks <= 0)) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_local: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_index_topk_local");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool mcta_vec_ok =
      ((reinterpret_cast<uintptr_t>(desc->scores_fp16) & 15u) == 0u) &&
      ((desc->score_stride & 7) == 0);
  if (!mode_b && desc->elem_group_size == 1 && desc->num_rows <= kMctaMaxRows &&
      desc->score_stride > 4096 && mcta_vec_ok) {
    const dim3 split_grid(static_cast<unsigned int>(kMctaSplits),
                          static_cast<unsigned int>(desc->num_rows));
    const __half* s_ptr = static_cast<const __half*>(desc->scores_fp16);
    mla_index_topk_mcta_hist1_kernel<<<split_grid, 256u, 0, cu_stream>>>(
        s_ptr, desc->token_to_seq, desc->positions, desc->owned_lb,
        desc->owned_counts, desc->score_stride, desc->max_owned_blocks,
        desc->page_size_comp, desc->ratio);
    mla_index_topk_mcta_hist2_kernel<<<split_grid, 256u, 0, cu_stream>>>(
        s_ptr, desc->score_stride, desc->topk);
    mla_index_topk_mcta_emit_kernel<<<split_grid, 256u, 0, cu_stream>>>(
        s_ptr, desc->token_to_seq, desc->owned_lb, desc->out_topk_i32,
        desc->out_pairs_u64, desc->score_stride, desc->max_owned_blocks,
        desc->page_size_comp, desc->topk);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_local(mcta)");
  }
  auto launch_tk = [&](auto fn, unsigned int nth) {
    fn<<<static_cast<unsigned int>(desc->num_rows), nth, 0, cu_stream>>>(
        static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq,
        desc->positions, desc->owned_lb, desc->owned_counts, desc->cand_blocks,
        desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride,
        desc->max_owned_blocks, desc->page_size_comp, desc->ratio,
        desc->elem_group_size, desc->num_cand_blocks, desc->topk);
  };
  if (desc->num_rows <= 80) launch_tk(mla_index_topk_local_reg_kernel, 1024u);
  else launch_tk(mla_index_topk_local_prefill_kernel, 256u);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_local");
}

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_merge: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (!desc->gathered_pairs_u64 || !desc->out_topk_i32 || desc->dcp_size <= 0 ||
      desc->dcp_size > 8) {
    onecat::detail::set_last_error("onecat_attn_mla_index_topk_merge: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_index_topk_merge");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total_in = static_cast<int64_t>(desc->dcp_size) * desc->topk;
  if (desc->sort_ascending == 0 && desc->num_rows <= 80 && total_in <= 8192) {
    mla_index_topk_merge_reg_unsorted_kernel<<<
        static_cast<unsigned int>(desc->num_rows), 1024u, 0, cu_stream>>>(
        desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
        desc->dcp_size, desc->topk);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_merge(reg1024)");
  }
  mla_index_topk_merge_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                0, cu_stream>>>(
      desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
      desc->dcp_size, desc->topk, desc->sort_ascending);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_index_topk_merge");
}

}  // extern "C"
