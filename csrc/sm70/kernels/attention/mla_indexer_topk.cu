// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Local Per-Rank 2-Pass FP16 Radix Top-K
// (Multi-CTA Deadlock-Free Cooperative Path in mla_indexer_topk_mcta.cuh,
// 1024-Thread Register-Cached Path, Streaming Prefill Fallback) and Exact
// Deterministic Global DCP Top-K Merge (1024-Thread Register-Cached Unsorted
// Fast Path + 256-Thread Bitonic-Sorted Path).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_indexer_topk_mcta.cuh"

namespace {

using onecat::sm70::mla_topk_detail::idx_compute_n_scan_mode_a;
using onecat::sm70::mla_topk_detail::idx_cta_scan_pair;
using onecat::sm70::mla_topk_detail::idx_cta_scan_u32;
using onecat::sm70::mla_topk_detail::idx_emit_local_item;
using onecat::sm70::mla_topk_detail::idx_fp16_to_ord_key;
using onecat::sm70::mla_topk_detail::idx_hist_add_u32;
using onecat::sm70::mla_topk_detail::idx_load_partial_u4;
using onecat::sm70::mla_topk_detail::idx_select_256_desc;
using onecat::sm70::mla_topk_detail::idx_topk_pow2_shift;
using onecat::sm70::mla_topk_detail::idx_warp_alloc;
using onecat::sm70::mla_topk_detail::kMctaMaxRows;
using onecat::sm70::mla_topk_detail::kMctaSplits;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_emit_kernel;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_hist1_kernel;
using onecat::sm70::mla_topk_detail::mla_index_topk_mcta_hist2_kernel;

__device__ __forceinline__ void idx_select_256_desc_1warp(
    const uint32_t* __restrict__ hist256, uint32_t hi_prefix, uint32_t target,
    int warp, int lane, uint32_t* __restrict__ s_state) {
  if (warp == 0) {
    if (lane == 0) {
      s_state[0] = hi_prefix;
      s_state[1] = target;
      s_state[2] = 0u;
      s_state[3] = 0u;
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
        s_state[0] = hi_prefix | b;
        s_state[1] = target - tot_exc;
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

__device__ __forceinline__ uint4 idx_load_local_u4(
    const uint4* s_vec, const __half* s_row, const int32_t* row_cb, int32_t vi,
    int32_t n_vec, int32_t n_vec_ceil, int32_t n_scan, int32_t vis_limit,
    bool mode_b, int32_t& cb_out) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  cb_out = 0;
  if (vi >= n_vec_ceil) {
    return make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
  }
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

__device__ __forceinline__ int32_t idx_resolve_local_gid(
    int32_t col, int32_t cb_hint, const int32_t* seq_olb, int32_t per_blk,
    int32_t pb_shift, int32_t pb_mask, bool mode_b) {
  if (mode_b) return cb_hint * 8 + (col & 7);
  const int32_t loc_blk =
      (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
  const int32_t off =
      (pb_shift >= 0) ? (col & pb_mask) : (col - loc_blk * per_blk);
  return __ldg(seq_olb + loc_blk) * per_blk + off;
}

// Deterministic CTA-scanned streaming local emit (zero atomics, exact
// ascending-column tie-breaking matching MCTA & register-cached paths).
template <int kThreads>
__device__ __forceinline__ void idx_emit_streaming_local(
    const __half* s_row, const uint4* s_vec, const int32_t* seq_olb,
    const int32_t* row_cb, int32_t* out_id, uint64_t* out_pair,
    uint32_t* s_wbuf, uint32_t* s_state, int32_t n_scan, int32_t n_vec,
    int32_t n_vec_ceil, int32_t vis_limit, int32_t per_blk, int32_t pb_shift,
    int32_t pb_mask, bool mode_b, bool vec_ok, bool take_all_valid,
    uint32_t pivot, uint32_t gt_total, uint32_t eq_need, int tid, int warp,
    int lane, uint32_t& gt_done, uint32_t& eq_done) {
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;
  uint32_t* s_wgt = s_wbuf;
  uint32_t* s_weq = s_wbuf + 32;

  if (vec_ok) {
    for (int32_t base = 0;
         base < n_vec_ceil && (gt_done < gt_total || eq_done < eq_need);
         base += kThreads) {
      const int32_t vi = base + tid;
      int32_t cb = 0;
      const uint4 v = idx_load_local_u4(s_vec, s_row, row_cb, vi, n_vec,
                                        n_vec_ceil, n_scan, vis_limit, mode_b,
                                        cb);
      uint32_t gt_mask = 0u, eq_mask = 0u;
      if (v.x != kNegInf2 || v.y != kNegInf2 || v.z != kNegInf2 ||
          v.w != kNegInf2) {
        auto chk = [&](uint32_t raw, uint32_t bit) {
          const uint32_t key = idx_fp16_to_ord_key(raw);
          if (key != 0u) {
            if (take_all_valid || key > pivot) gt_mask |= (1u << bit);
            else if (key == pivot) eq_mask |= (1u << bit);
          }
        };
        chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u);
        chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u);
        chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u);
        chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);
      }

      uint32_t loc_gt = 0u, loc_eq = 0u;
      idx_cta_scan_pair<kThreads>(
          static_cast<uint32_t>(__popc(gt_mask)),
          static_cast<uint32_t>(__popc(eq_mask)), warp, lane, s_wgt, s_weq,
          &s_state[2], &s_state[3], loc_gt, loc_eq);
      uint32_t gt_pos = gt_done + loc_gt;
      uint32_t eq_pos = eq_done + loc_eq;
      gt_done += s_state[2];
      eq_done += s_state[3];

      if (((gt_mask != 0u) && (gt_pos < gt_total)) ||
          ((eq_mask != 0u) && (eq_pos < eq_need))) {
        const int32_t c0 = vi << 3;
        auto emit_sub = [&](uint32_t raw, uint32_t bit) {
          const bool is_gt = (gt_mask & (1u << bit)) != 0u;
          const bool is_eq = (eq_mask & (1u << bit)) != 0u;
          if (!is_gt && !is_eq) return;
          const uint32_t key = idx_fp16_to_ord_key(raw);
          const int32_t gid = idx_resolve_local_gid(
              c0 + static_cast<int32_t>(bit), cb, seq_olb, per_blk, pb_shift,
              pb_mask, mode_b);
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
      __syncthreads();
    }
  } else {
    for (int32_t base = 0;
         base < n_scan && (gt_done < gt_total || eq_done < eq_need);
         base += kThreads) {
      const int32_t col = base + tid;
      int32_t cb = 0;
      uint32_t key = 0u;
      int32_t gid = -1;
      bool is_gt = false, is_eq = false;
      if (col < n_scan) {
        bool ok = true;
        if (mode_b) {
          cb = __ldg(row_cb + (col >> 3));
          ok = (cb >= 0 && cb * 8 + (col & 7) < vis_limit);
        }
        if (ok) {
          const uint32_t raw =
              static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
          key = idx_fp16_to_ord_key(raw);
          if (key != 0u && (take_all_valid || key >= pivot)) {
            gid = idx_resolve_local_gid(col, cb, seq_olb, per_blk, pb_shift,
                                        pb_mask, mode_b);
            if (gid >= 0 && gid < vis_limit) {
              is_gt = (take_all_valid || key > pivot);
              is_eq = !is_gt;
            }
          }
        }
      }
      uint32_t loc_gt = 0u, loc_eq = 0u;
      idx_cta_scan_pair<kThreads>(is_gt ? 1u : 0u, is_eq ? 1u : 0u, warp, lane,
                                  s_wgt, s_weq, &s_state[2], &s_state[3],
                                  loc_gt, loc_eq);
      const uint32_t gt_pos = gt_done + loc_gt;
      const uint32_t eq_pos = eq_done + loc_eq;
      gt_done += s_state[2];
      eq_done += s_state[3];
      if (is_gt && gt_pos < gt_total) {
        idx_emit_local_item(out_id, out_pair, gt_pos, gid, key);
      } else if (is_eq && eq_pos < eq_need) {
        idx_emit_local_item(out_id, out_pair, gt_total + eq_pos, gid, key);
      }
      __syncthreads();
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
  const int32_t vis_limit =
      (elem_group_size == 8) ? ((raw_vis + 7) >> 3) : raw_vis;

  const bool mode_b = (cand_blocks != nullptr);
  const int32_t per_blk =
      (elem_group_size == 8) ? max(1, page_size_comp >> 3) : page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_topk_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  int32_t n_local = 0;
  if (mode_b) n_local = min(num_cand_blocks * 8, score_stride);
  else if (seq >= 0) {
    n_local = min(__ldg(owned_counts + seq) * per_blk, score_stride);
  }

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
    const int32_t nv =
        mode_b ? n_local
               : idx_compute_n_scan_mode_a(seq, vis_limit, n_local, seq_olb,
                                           per_blk, pb_shift, pb_mask);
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
          if (ok) {
            raw = static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col)));
          }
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
    for (int i = tid; i < kZeroU4; i += kThreads) {
      wz[i] = make_uint4(0u, 0u, 0u, 0u);
    }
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
      // Pass 2 (lower 8 bits): sparse 1 KiB histogram + 1-warp select.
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
  uint32_t gt_done = 0u, eq_done = 0u;

  if (use_reg) {
    if constexpr (kAllowRegCache) {
      // Deterministic per-iteration CTA prefix scan: exact ascending-column
      // tie-breaking with explicit constant reg.v[0..4] (zero lmem spill!).
      auto emit_iter = [&](int it, uint4 v) {
        if (it >= n_iters || (gt_done >= gt_total && eq_done >= eq_need)) return;
        uint32_t g8 = 0u, e8 = 0u;
        auto chk = [&](uint32_t raw, uint32_t bit) {
          const uint32_t key = idx_fp16_to_ord_key(raw);
          if (key != 0u) {
            if (take_all_valid || key > pivot) g8 |= (1u << bit);
            else if (key == pivot) e8 |= (1u << bit);
          }
        };
        chk(v.x & 0xFFFFu, 0u); chk(v.x >> 16, 1u);
        chk(v.y & 0xFFFFu, 2u); chk(v.y >> 16, 3u);
        chk(v.z & 0xFFFFu, 4u); chk(v.z >> 16, 5u);
        chk(v.w & 0xFFFFu, 6u); chk(v.w >> 16, 7u);

        uint32_t loc_gt = 0u, loc_eq = 0u;
        idx_cta_scan_pair<kThreads>(
            static_cast<uint32_t>(__popc(g8)),
            static_cast<uint32_t>(__popc(e8)), warp, lane, s_whist[0],
            s_whist[0] + 32, &s_state[2], &s_state[3], loc_gt, loc_eq);
        uint32_t gt_pos = gt_done + loc_gt;
        uint32_t eq_pos = eq_done + loc_eq;
        gt_done += s_state[2];
        eq_done += s_state[3];

        if (((g8 != 0u) && (gt_pos < gt_total)) ||
            ((e8 != 0u) && (eq_pos < eq_need))) {
          const int32_t vi = it * kThreads + tid;
          const int32_t cb = mode_b ? __ldg(row_cb + vi) : 0;
          auto emit_m8 = [&](uint32_t m8, uint32_t pos, uint32_t base_dst,
                             uint32_t lim) {
            while (m8 != 0u && pos < lim) {
              const int sub = __ffs(m8) - 1;
              m8 &= (m8 - 1u);
              const uint32_t word =
                  (sub < 2) ? v.x : ((sub < 4) ? v.y : ((sub < 6) ? v.z : v.w));
              const uint32_t raw = (sub & 1) ? (word >> 16) : (word & 0xFFFFu);
              const uint32_t key =
                  (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
              const int32_t gid = idx_resolve_local_gid(
                  (vi << 3) + sub, cb, seq_olb, per_blk, pb_shift, pb_mask,
                  mode_b);
              idx_emit_local_item(out_id, out_pair, base_dst + pos, gid, key);
              ++pos;
            }
          };
          emit_m8(g8, gt_pos, 0u, gt_total);
          emit_m8(e8, eq_pos, gt_total, eq_need);
        }
        __syncthreads();
      };
      emit_iter(0, reg.v[0]);
      emit_iter(1, reg.v[1]);
      emit_iter(2, reg.v[2]);
      emit_iter(3, reg.v[3]);
      emit_iter(4, reg.v[4]);
    }
  } else {
    idx_emit_streaming_local<kThreads>(
        s_row, s_vec, seq_olb, row_cb, out_id, out_pair, s_whist[0], s_state,
        n_scan, n_vec, n_vec_ceil, vis_limit, per_blk, pb_shift, pb_mask,
        mode_b, vec_ok, take_all_valid, pivot, gt_total, eq_need, tid, warp,
        lane, gt_done, eq_done);
  }
  const uint32_t written = min(gt_done, gt_total) + min(eq_done, eq_need);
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
// 3. Global DCP Top-K Merge (100% Deterministic Ascending (rank, slot) Order)
//    3a. 1024-Thread Register-Cached Unsorted Fast Path (total_in <= 8192,
//        sort_ascending == 0): vectorized ulonglong2 (128b) loads into p0..p7,
//        11-bit (2048-bin, 8 KiB) + optional 5-bit (32-bin, 1-warp!) radix
//        selection, deterministic CTA prefix-scan emit, and coalesced SMEM-
//        staged int2 output flush (lmem == 0B).
//    3b. 256-Thread Streaming + Optional Bitonic Asc Sort Fallback.
// ============================================================================

__global__
__launch_bounds__(1024, 1) void mla_index_topk_merge_reg_unsorted_kernel(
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
  __shared__ uint32_t s_warp_eq[32];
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
      if (take_all || (exact_11 ? (key >= pivot) : (key > pivot))) {
        gt_mask |= (1u << bit);
      } else if (!exact_11 && key == pivot) {
        eq_mask |= (1u << bit);
      }
    }
  };
  check_p(p0, 0u); check_p(p1, 1u);
  if (total_in > 2048) { check_p(p2, 2u); check_p(p3, 3u); }
  if (total_in > 4096) { check_p(p4, 4u); check_p(p5, 5u); }
  if (total_in > 6144) { check_p(p6, 6u); check_p(p7, 7u); }

  const bool use_smem_stage = (topk <= 2048);
  int32_t* dst = use_smem_stage ? s_buf.out_ids : out_row;

  // All `gt` elements are emitted unconditionally (permutation-invariant set),
  // so 0-barrier warp allocation preserves full speed. Tied `eq` elements use
  // deterministic ascending (rank, slot) CTA prefix-scan ONLY when `eq_need > 0`
  // so every DCP rank selects the bit-identical 2048-token set.
  uint32_t gt_pos =
      idx_warp_alloc(static_cast<uint32_t>(__popc(gt_mask)), lane, &s_state[4]);
  if (gt_mask != 0u) {
    auto emit_gt = [&](uint64_t p, uint32_t bit) {
      if ((gt_mask & (1u << bit)) != 0u && gt_pos < gt_total) {
        dst[gt_pos++] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      }
    };
    emit_gt(p0, 0u); emit_gt(p1, 1u);
    if (total_in > 2048) { emit_gt(p2, 2u); emit_gt(p3, 3u); }
    if (total_in > 4096) { emit_gt(p4, 4u); emit_gt(p5, 5u); }
    if (total_in > 6144) { emit_gt(p6, 6u); emit_gt(p7, 7u); }
  }

  uint32_t eq_done = 0u;
  if (eq_need > 0u) {
    if (vec2_ok) {
      auto emit_eq_pair = [&](uint64_t pa, uint64_t pb, uint32_t e2) {
        if (eq_done >= eq_need) return;
        const uint32_t loc_eq = idx_cta_scan_u32<kThreads>(
            static_cast<uint32_t>(__popc(e2)), warp, lane, s_warp_eq,
            &s_state[5]);
        uint32_t eq_pos = eq_done + loc_eq;
        eq_done += s_state[5];
        if ((e2 & 1u) != 0u && eq_pos < eq_need) {
          dst[gt_total + (eq_pos++)] = static_cast<int32_t>(pa & 0xFFFFFFFFu);
        }
        if ((e2 & 2u) != 0u && eq_pos < eq_need) {
          dst[gt_total + (eq_pos++)] = static_cast<int32_t>(pb & 0xFFFFFFFFu);
        }
      };
      emit_eq_pair(p0, p1, (eq_mask >> 0) & 3u);
      if (total_in > 2048) emit_eq_pair(p2, p3, (eq_mask >> 2) & 3u);
      if (total_in > 4096) emit_eq_pair(p4, p5, (eq_mask >> 4) & 3u);
      if (total_in > 6144) emit_eq_pair(p6, p7, (eq_mask >> 6) & 3u);
    } else {
      auto emit_eq_one = [&](uint64_t px, bool is_eq) {
        if (eq_done >= eq_need) return;
        const uint32_t loc_eq = idx_cta_scan_u32<kThreads>(
            is_eq ? 1u : 0u, warp, lane, s_warp_eq, &s_state[5]);
        const uint32_t eq_pos = eq_done + loc_eq;
        eq_done += s_state[5];
        if (is_eq && eq_pos < eq_need) {
          dst[gt_total + eq_pos] = static_cast<int32_t>(px & 0xFFFFFFFFu);
        }
      };
      emit_eq_one(p0, (eq_mask & 1u) != 0u);
      if (total_in > 1024) emit_eq_one(p1, (eq_mask & 2u) != 0u);
      if (total_in > 2048) emit_eq_one(p2, (eq_mask & 4u) != 0u);
      if (total_in > 3072) emit_eq_one(p3, (eq_mask & 8u) != 0u);
      if (total_in > 4096) emit_eq_one(p4, (eq_mask & 16u) != 0u);
      if (total_in > 5120) emit_eq_one(p5, (eq_mask & 32u) != 0u);
      if (total_in > 6144) emit_eq_one(p6, (eq_mask & 64u) != 0u);
      if (total_in > 7168) emit_eq_one(p7, (eq_mask & 128u) != 0u);
    }
  }
  __syncthreads();

  const uint32_t written = min(s_state[4], gt_total) + min(eq_done, eq_need);
  if (use_smem_stage) {
    if (((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) &&
        ((topk & 1) == 0)) {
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

  // Alias warp-private histogram (8 KB) & bitonic sort scratch (8 KB) -> 8 KB SMEM!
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
  const bool use_smem_sort = (sort_ascending != 0) && (topk <= kMaxSort);
  int32_t* dst_buf = use_smem_sort ? s_mem.ids : out_row;
  uint32_t out_written = 0u;

  auto collect_merge = [&](bool gt_only) {
    for (int32_t base = 0;
         base < total_in && out_written < static_cast<uint32_t>(topk);
         base += kThreads) {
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
      const uint32_t loc = idx_cta_scan_u32<kThreads>(
          take ? 1u : 0u, warp, lane, s_warp_counts, &s_state[2]);
      const uint32_t dst_p = out_written + loc;
      out_written += s_state[2];
      if (take && dst_p < static_cast<uint32_t>(topk)) {
        dst_buf[dst_p] = static_cast<int32_t>(p & 0xFFFFFFFFu);
      }
      __syncthreads();
    }
  };

  if (take_all) {
    collect_merge(true);
  } else {
    collect_merge(true);
    if (out_written < static_cast<uint32_t>(topk)) collect_merge(false);
  }

  const uint32_t written = min(out_written, static_cast<uint32_t>(topk));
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

  // Stages k = 2..32: 100% in-register warp shuffle.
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

  // Stages k = 64..n_pow2: SMEM for j >= 32, register warp-shuffle for j = 16..1.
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
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_local: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_local");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool mcta_vec_ok =
      ((reinterpret_cast<uintptr_t>(desc->scores_fp16) & 15u) == 0u) &&
      ((desc->score_stride & 7) == 0);
  if (!mode_b && desc->elem_group_size == 1 && desc->num_rows <= kMctaMaxRows &&
      desc->score_stride > 4096 && mcta_vec_ok) {
    uint32_t* part_hist = nullptr;
    uint32_t* meta = nullptr;
    onecat::detail::unwrap_mla_topk_mcta_scratch(stream, &part_hist, &meta);
    if (part_hist != nullptr && meta != nullptr) {
      const dim3 split_grid(static_cast<unsigned int>(kMctaSplits),
                            static_cast<unsigned int>(desc->num_rows));
      const __half* s_ptr = static_cast<const __half*>(desc->scores_fp16);
      mla_index_topk_mcta_hist1_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, desc->token_to_seq, desc->positions, desc->owned_lb,
          desc->owned_counts, part_hist, meta, desc->score_stride,
          desc->max_owned_blocks, desc->page_size_comp, desc->ratio);
      mla_index_topk_mcta_hist2_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, part_hist, meta, desc->score_stride, desc->topk);
      mla_index_topk_mcta_emit_kernel<<<split_grid, 256u, 0, cu_stream>>>(
          s_ptr, desc->token_to_seq, desc->owned_lb, part_hist, meta,
          desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride,
          desc->max_owned_blocks, desc->page_size_comp, desc->topk);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_attn_mla_index_topk_local(mcta)");
    }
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
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_local");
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
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_merge");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int64_t total_in = static_cast<int64_t>(desc->dcp_size) * desc->topk;
  if (desc->sort_ascending == 0 && desc->num_rows <= 4096 && total_in <= 8192) {
    mla_index_topk_merge_reg_unsorted_kernel<<<
        static_cast<unsigned int>(desc->num_rows), 1024u, 0, cu_stream>>>(
        desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
        desc->dcp_size, desc->topk);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_topk_merge(reg1024)");
  }
  mla_index_topk_merge_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                0, cu_stream>>>(
      desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
      desc->dcp_size, desc->topk, desc->sort_ascending);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_merge");
}

}  // extern "C"
