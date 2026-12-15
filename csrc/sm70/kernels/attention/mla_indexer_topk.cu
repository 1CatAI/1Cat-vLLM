// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Local Per-Rank 2-Pass FP16 Radix Top-K
// (1024-Thread Register-Cached + Single-Atomic-Per-Warp Bitmask Emit for
// n_scan <= 40,960, plus Streaming Fallback) and Exact Global DCP Top-K Merge.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

namespace {

__host__ __device__ __forceinline__ int32_t idx_topk_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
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

// ============================================================================
// 1. 1024-Thread Register-Cached Local Per-Rank 2-Pass FP16 Radix Top-K
//    Covers n_scan <= 40,960 (all 128K Mode A/B & cand-2048 buckets) with
//    ZERO HBM2 reads in Pass 2 & Emit + single warp-wide atomic per emit!
//    Automatically streams from HBM2 when n_scan > 40,960 (256K+ L20).
// ============================================================================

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
  constexpr int kWarps = 32;
  constexpr int kThreads = 1024;
  constexpr int kMaxRegIters = 5;  // 5 * 1024 * 8 = 40,960 scores in registers!
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kWarps][256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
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
  if (mode_b) {
    n_local = min(num_cand_blocks * 8, score_stride);
  } else if (seq >= 0) {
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
  int32_t* out_id =
      (out_topk_i32 != nullptr)
          ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
          : nullptr;
  uint64_t* out_pair =
      (out_pairs_u64 != nullptr)
          ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
          : nullptr;

  if (tid == 0) {
    int32_t nv = 0;
    if (mode_b) {
      nv = n_local;
    } else if (seq >= 0 && vis_limit > 0 && n_local > 0) {
      const int32_t max_blk =
          (pb_shift >= 0) ? ((n_local + pb_mask) >> pb_shift)
                          : ((n_local + per_blk - 1) / per_blk);
      int32_t lo = 0, hi = max_blk;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (__ldg(seq_olb + mid) * per_blk < vis_limit) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0) {
        const int32_t last = lo - 1;
        const int32_t lb_last = __ldg(seq_olb + last);
        nv = min(n_local,
                 last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
      }
    }
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();

  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);
  const bool use_reg = vec_ok && (n_vec_ceil <= kMaxRegIters * kThreads);
  const int32_t n_iters = (n_vec_ceil + kThreads - 1) >> 10;

  auto emit_item = [&](uint32_t dst_p, int32_t gid, uint32_t key) {
    if (out_id != nullptr) out_id[dst_p] = gid;
    if (out_pair != nullptr) {
      out_pair[dst_p] = (gid >= 0)
                            ? ((static_cast<uint64_t>(key) << 32) |
                               static_cast<uint32_t>(gid))
                            : 0ull;
    }
  };

  // Load up to 40,960 scores once into registers (with out-of-range/causal lanes masked to -inf).
  uint4 reg_v[kMaxRegIters];
  if (use_reg) {
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (it < n_iters) {
        const int32_t vi = (it << 10) + tid;
        if (vi < n_vec_ceil) {
          int32_t lim = min(8, n_scan - (vi << 3));
          if (mode_b) {
            const int32_t cb = __ldg(row_cb + vi);
            lim = (cb >= 0 && cb * 8 < vis_limit) ? min(lim, vis_limit - cb * 8) : 0;
          }
          if (lim > 0) {
            if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
            else v = idx_load_partial_u4(s_row, vi << 3, lim);
          }
        }
      }
      reg_v[it] = v;
    }
  }

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all_valid = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = tid; i < kWarps * 256; i += kThreads) {
      s_whist[i >> 8][i & 255] = 0u;
    }
    __syncthreads();

    auto warp_hist_u16 = [&](uint32_t raw) {
      uint32_t bin = 256u;
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key =
            (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (key & prefix_mask) == prefix) {
          bin = (key >> shift) & 0xFFu;
        }
      }
      const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, bin, 0);
      if (__all_sync(0xFFFFFFFFu, bin == b0)) {
        if (lane == 0 && b0 < 256u) atomicAdd(&s_whist[warp][b0], 32u);
      } else if (bin < 256u) {
        atomicAdd(&s_whist[warp][bin], 1u);
      }
    };
    auto hist_u4 = [&](uint4 v) {
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) {
        return;
      }
      warp_hist_u16(v.x & 0xFFFFu); warp_hist_u16(v.x >> 16);
      warp_hist_u16(v.y & 0xFFFFu); warp_hist_u16(v.y >> 16);
      warp_hist_u16(v.z & 0xFFFFu); warp_hist_u16(v.z >> 16);
      warp_hist_u16(v.w & 0xFFFFu); warp_hist_u16(v.w >> 16);
    };

    if (use_reg) {
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        if (it < n_iters) hist_u4(reg_v[it]);
      }
    } else if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        const int32_t vi = base + tid;
        uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
        if (vi < n_vec_ceil) {
          int32_t lim = min(8, n_scan - (vi << 3));
          if (mode_b) {
            const int32_t cb = __ldg(row_cb + vi);
            lim = (cb >= 0 && cb * 8 < vis_limit) ? min(lim, vis_limit - cb * 8) : 0;
          }
          if (lim > 0) {
            if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
            else v = idx_load_partial_u4(s_row, vi << 3, lim);
          }
        }
        hist_u4(v);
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
        warp_hist_u16(raw);
      }
    }
    __syncthreads();

    uint32_t b = 0u, val = 0u, inc = 0u;
    if (warp < 8) {
      b = 255u - static_cast<uint32_t>(tid);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val += s_whist[w][b];
      inc = val;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
      }
      if (lane == 31) s_warp_counts[warp] = inc;
      if (tid == 0) {
        s_state[0] = 0u;
        s_state[1] = rem;
        s_state[2] = 0u;
      }
    }
    __syncthreads();

    if (warp == 0) {
      uint32_t wc = (lane < 8) ? s_warp_counts[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < 8) s_warp_counts[lane] = winc - wc;
      if (lane == 7) s_state[2] = winc;
    }
    __syncthreads();

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
      break;
    }

    if (warp < 8) {
      const uint32_t tot_inc = inc + s_warp_counts[warp];
      const uint32_t tot_exc = tot_inc - val;
      if (tot_exc < rem && tot_inc >= rem) {
        s_state[0] = b;
        s_state[1] = rem - tot_exc;
      }
    }
    __syncthreads();

    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  if (tid == 0) {
    s_state[2] = 0u;
    s_state[3] = 0u;
  }
  __syncthreads();

  if (use_reg) {
    // Pass 3a: Build 40-bit gt/eq bitmasks purely from registers (ZERO HBM2 reads!).
    uint64_t gt_mask = 0ull, eq_mask = 0ull;
    auto check_raw = [&](uint32_t raw, int bit) {
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key =
            (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u) {
          if (take_all_valid || key > pivot) gt_mask |= (1ull << bit);
          else if (key == pivot) eq_mask |= (1ull << bit);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxRegIters; ++it) {
      if (it < n_iters) {
        const uint4 v = reg_v[it];
        const int b0 = it * 8;
        check_raw(v.x & 0xFFFFu, b0 + 0); check_raw(v.x >> 16, b0 + 1);
        check_raw(v.y & 0xFFFFu, b0 + 2); check_raw(v.y >> 16, b0 + 3);
        check_raw(v.z & 0xFFFFu, b0 + 4); check_raw(v.z >> 16, b0 + 5);
        check_raw(v.w & 0xFFFFu, b0 + 6); check_raw(v.w >> 16, b0 + 7);
      }
    }

    // Pass 3b: Single warp-wide atomicAdd for ALL >pivot and ==pivot outputs!
    const uint32_t my_gt = static_cast<uint32_t>(__popcll(gt_mask));
    uint32_t gt_inc = my_gt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, gt_inc, off);
      if (lane >= off) gt_inc += n;
    }
    uint32_t gt_wb = 0u;
    if (lane == 31 && gt_inc > 0u) gt_wb = atomicAdd(&s_state[2], gt_inc);
    gt_wb = __shfl_sync(0xFFFFFFFFu, gt_wb, 31);
    const uint32_t gt_pos = gt_wb + (gt_inc - my_gt);

    const uint32_t my_eq = static_cast<uint32_t>(__popcll(eq_mask));
    uint32_t eq_inc = my_eq;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, eq_inc, off);
      if (lane >= off) eq_inc += n;
    }
    uint32_t eq_wb = 0u;
    if (lane == 31 && eq_inc > 0u) eq_wb = atomicAdd(&s_state[3], eq_inc);
    eq_wb = __shfl_sync(0xFFFFFFFFu, eq_wb, 31);
    const uint32_t eq_pos = eq_wb + (eq_inc - my_eq);

    auto emit_from_mask = [&](uint64_t mask, uint32_t pos, uint32_t base_dst,
                              uint32_t lim) {
      if (mask == 0ull || pos >= lim) return;
#pragma unroll
      for (int it = 0; it < kMaxRegIters; ++it) {
        uint32_t m8 = static_cast<uint32_t>((mask >> (it * 8)) & 0xFFull);
        if (m8 == 0u) continue;
        const uint4 v = reg_v[it];
        const int32_t vi = (it << 10) + tid;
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
            const int32_t off = (pb_shift >= 0)
                                    ? (col & pb_mask)
                                    : (col - loc_blk * per_blk);
            gid = __ldg(seq_olb + loc_blk) * per_blk + off;
          }
          emit_item(base_dst + pos, gid, key);
          ++pos;
        }
      }
    };
    emit_from_mask(gt_mask, gt_pos, 0u, gt_total);
    emit_from_mask(eq_mask, eq_pos, gt_total, eq_need);
  } else {
    auto emit_warp = [&](bool flag, uint32_t& ctr, uint32_t base_dst,
                         uint32_t lim, int32_t gid, uint32_t key) {
      const uint32_t b = __ballot_sync(0xFFFFFFFFu, flag);
      if (b == 0u) return;
      uint32_t bp = 0u;
      if (lane == 0) bp = atomicAdd(&ctr, __popc(b));
      bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
      if (flag) {
        const uint32_t p = bp + __popc(b & ((1u << lane) - 1u));
        if (p < lim) emit_item(base_dst + p, gid, key);
      }
    };
    auto emit_checked = [&](uint32_t raw, int32_t col, int32_t cb_hint) {
      bool is_gt = false, is_eq = false;
      uint32_t key = 0u;
      int32_t gid = -1;
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (take_all_valid || key >= pivot)) {
          if (mode_b) {
            gid = cb_hint * 8 + (col & 7);
          } else {
            const int32_t loc_blk =
                (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
            const int32_t off = (pb_shift >= 0)
                                    ? (col & pb_mask)
                                    : (col - loc_blk * per_blk);
            gid = __ldg(seq_olb + loc_blk) * per_blk + off;
          }
          if (gid >= 0 && gid < vis_limit) {
            is_gt = (take_all_valid || key > pivot);
            is_eq = !is_gt;
          }
        }
      }
      emit_warp(is_gt, s_state[2], 0u, gt_total, gid, key);
      emit_warp(is_eq, s_state[3], gt_total, eq_need, gid, key);
    };

    if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        const int32_t vi = base + tid;
        int32_t cb = 0;
        uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
        if (vi < n_vec_ceil) {
          int32_t lim = min(8, n_scan - (vi << 3));
          if (mode_b) {
            cb = __ldg(row_cb + vi);
            lim = (cb >= 0 && cb * 8 < vis_limit) ? min(lim, vis_limit - cb * 8) : 0;
          }
          if (lim > 0) {
            if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
            else v = idx_load_partial_u4(s_row, vi << 3, lim);
          }
        }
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
  __syncthreads();
  const uint32_t written = min(s_state[2], gt_total) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    emit_item(p, -1, 0u);
  }
}

// ============================================================================
// 2. High-Occupancy 256-Thread Streaming Local Radix Top-K (Prefill M > 80)
// ============================================================================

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
  constexpr int kWarps = 8;
  constexpr int kThreads = 256;
  constexpr uint32_t kNegInf2 = 0xFC00FC00u;

  __shared__ uint32_t s_whist[kWarps][256];
  __shared__ uint32_t s_warp_counts[8];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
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
  int32_t* out_id =
      (out_topk_i32 != nullptr) ? (out_topk_i32 + static_cast<int64_t>(row) * topk) : nullptr;
  uint64_t* out_pair =
      (out_pairs_u64 != nullptr) ? (out_pairs_u64 + static_cast<int64_t>(row) * topk) : nullptr;

  if (tid == 0) {
    int32_t nv = 0;
    if (mode_b) {
      nv = n_local;
    } else if (seq >= 0 && vis_limit > 0 && n_local > 0) {
      const int32_t max_blk = (pb_shift >= 0) ? ((n_local + pb_mask) >> pb_shift)
                                              : ((n_local + per_blk - 1) / per_blk);
      int32_t lo = 0, hi = max_blk;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (__ldg(seq_olb + mid) * per_blk < vis_limit) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0) {
        const int32_t last = lo - 1;
        const int32_t lb_last = __ldg(seq_olb + last);
        nv = min(n_local, last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
      }
    }
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();
  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);
  const int32_t n_vec = n_scan >> 3;
  const int32_t n_vec_ceil = (n_scan + 7) >> 3;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);

  auto emit_item = [&](uint32_t dst_p, int32_t gid, uint32_t key) {
    if (out_id != nullptr) out_id[dst_p] = gid;
    if (out_pair != nullptr) {
      out_pair[dst_p] = (gid >= 0)
                            ? ((static_cast<uint64_t>(key) << 32) |
                               static_cast<uint32_t>(gid))
                            : 0ull;
    }
  };

  uint32_t prefix = 0u, prefix_mask = 0u, rem = static_cast<uint32_t>(topk);
  bool take_all_valid = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s_whist[w][tid] = 0u;
    __syncthreads();

    auto warp_hist_u16 = [&](uint32_t raw) {
      uint32_t bin = 256u;
      if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
        const uint32_t key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
        if (key != 0u && (key & prefix_mask) == prefix) bin = (key >> shift) & 0xFFu;
      }
      const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, bin, 0);
      if (__all_sync(0xFFFFFFFFu, bin == b0)) {
        if (lane == 0 && b0 < 256u) atomicAdd(&s_whist[warp][b0], 32u);
      } else if (bin < 256u) {
        atomicAdd(&s_whist[warp][bin], 1u);
      }
    };

    if (vec_ok) {
      for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
        const int32_t vi = base + tid;
        uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
        if (vi < n_vec_ceil) {
          int32_t lim = min(8, n_scan - (vi << 3));
          if (mode_b) {
            const int32_t cb = __ldg(row_cb + vi);
            lim = (cb >= 0 && cb * 8 < vis_limit) ? min(lim, vis_limit - cb * 8) : 0;
          }
          if (lim > 0) {
            if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
            else v = idx_load_partial_u4(s_row, vi << 3, lim);
          }
        }
        if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                        v.z == kNegInf2 && v.w == kNegInf2)) continue;
        warp_hist_u16(v.x & 0xFFFFu); warp_hist_u16(v.x >> 16);
        warp_hist_u16(v.y & 0xFFFFu); warp_hist_u16(v.y >> 16);
        warp_hist_u16(v.z & 0xFFFFu); warp_hist_u16(v.z >> 16);
        warp_hist_u16(v.w & 0xFFFFu); warp_hist_u16(v.w >> 16);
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
        warp_hist_u16(raw);
      }
    }
    __syncthreads();

    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) val += s_whist[w][b];
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) { s_state[0] = 0u; s_state[1] = rem; s_state[2] = 0u; }
    __syncthreads();

    if (warp == 0) {
      uint32_t wc = (lane < 8) ? s_warp_counts[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < 8) s_warp_counts[lane] = winc - wc;
      if (lane == 7) s_state[2] = winc;
    }
    __syncthreads();

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
      break;
    }
    const uint32_t tot_inc = inc + s_warp_counts[warp];
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < rem && tot_inc >= rem) {
      s_state[0] = b;
      s_state[1] = rem - tot_exc;
    }
    __syncthreads();
    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  if (tid == 0) { s_state[2] = 0u; s_state[3] = 0u; }
  __syncthreads();

  auto emit_warp = [&](bool flag, uint32_t& ctr, uint32_t base_dst,
                       uint32_t lim, int32_t gid, uint32_t key) {
    const uint32_t b = __ballot_sync(0xFFFFFFFFu, flag);
    if (b == 0u) return;
    uint32_t bp = 0u;
    if (lane == 0) bp = atomicAdd(&ctr, __popc(b));
    bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
    if (flag) {
      const uint32_t p = bp + __popc(b & ((1u << lane) - 1u));
      if (p < lim) emit_item(base_dst + p, gid, key);
    }
  };
  auto emit_checked = [&](uint32_t raw, int32_t col, int32_t cb_hint) {
    bool is_gt = false, is_eq = false;
    uint32_t key = 0u;
    int32_t gid = -1;
    if (raw != 0xFC00u && (raw & 0x7FFFu) <= 0x7C00u) {
      key = (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
      if (key != 0u && (take_all_valid || key >= pivot)) {
        if (mode_b) {
          gid = cb_hint * 8 + (col & 7);
        } else {
          const int32_t loc_blk = (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
          const int32_t off = (pb_shift >= 0) ? (col & pb_mask) : (col - loc_blk * per_blk);
          gid = __ldg(seq_olb + loc_blk) * per_blk + off;
        }
        if (gid >= 0 && gid < vis_limit) {
          is_gt = (take_all_valid || key > pivot);
          is_eq = !is_gt;
        }
      }
    }
    emit_warp(is_gt, s_state[2], 0u, gt_total, gid, key);
    emit_warp(is_eq, s_state[3], gt_total, eq_need, gid, key);
  };

  if (vec_ok) {
    for (int32_t base = 0; base < n_vec_ceil; base += kThreads) {
      const int32_t vi = base + tid;
      int32_t cb = 0;
      uint4 v = make_uint4(kNegInf2, kNegInf2, kNegInf2, kNegInf2);
      if (vi < n_vec_ceil) {
        int32_t lim = min(8, n_scan - (vi << 3));
        if (mode_b) {
          cb = __ldg(row_cb + vi);
          lim = (cb >= 0 && cb * 8 < vis_limit) ? min(lim, vis_limit - cb * 8) : 0;
        }
        if (lim > 0) {
          if (vi < n_vec) v = idx_mask_tail_u4(__ldg(s_vec + vi), lim);
          else v = idx_load_partial_u4(s_row, vi << 3, lim);
        }
      }
      if (__all_sync(0xFFFFFFFFu, v.x == kNegInf2 && v.y == kNegInf2 &&
                                      v.z == kNegInf2 && v.w == kNegInf2)) continue;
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
  __syncthreads();
  const uint32_t written = min(s_state[2], gt_total) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    emit_item(p, -1, 0u);
  }
}

// ============================================================================
// 3. Global DCP Top-K Merge (2-Pass Radix Select + Optional Bitonic Asc Sort)
//    Input: gathered_pairs_u64[dcp_size, num_rows, topk] (from 1 AllGather!)
// ============================================================================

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
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_state[0] = 0u;
      s_state[1] = rem;
      s_state[2] = 0u;
    }
    __syncthreads();

    if (warp == 0) {
      uint32_t wc = (lane < kWarps) ? s_warp_counts[lane] : 0u;
      uint32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      if (lane < kWarps) s_warp_counts[lane] = winc - wc;
      if (lane == kWarps - 1) s_state[2] = winc;
    }
    __syncthreads();

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all = true;
      break;
    }

    const uint32_t tot_inc = inc + s_warp_counts[warp];
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < rem && tot_inc >= rem) {
      s_state[0] = b;
      s_state[1] = rem - tot_exc;
    }
    __syncthreads();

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
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_local: null desc");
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
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: null desc");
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
  mla_index_topk_merge_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
      desc->dcp_size, desc->topk, desc->sort_ascending);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_merge");
}

}  // extern "C"
