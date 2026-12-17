// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Qwen4 QSA Page-Level Top-K Selector
// (4-Pass Radix Select & Multi-CTA Variants). Zero getenv, LOCAL == 0 on SM70.

#include "qsa_common.cuh"

#include <atomic>

namespace {

// ============================================================================
// 3. Qwen4 QSA Page-Level Top-K Selector (512-Bin Coarse + Radix, LOCAL == 0)
//    Aggregates causal compressed-block scores per logical KV page, pins the
//    query's own tail page (+INFINITY), and emits exact topk_num_pages indices.
// ============================================================================

__device__ __forceinline__ float compute_page_score(
    const float* __restrict__ score_row, int32_t page, int32_t tail_page,
    int32_t causal_cblocks, int32_t page_size_idx) {
  if (page == tail_page) return INFINITY;
  const int32_t cb_base = page * page_size_idx;
  if (page_size_idx == 4 && (cb_base + 3) < causal_cblocks &&
      ((reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u)) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(score_row + cb_base));
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
  }
  float best = -INFINITY;
  for (int32_t j = 0; j < page_size_idx; ++j) {
    const int32_t cb = cb_base + j;
    if (cb < causal_cblocks) {
      const float s = __ldg(score_row + cb);
      if (s > best) best = s;
    }
  }
  return best;
}

// Strictly monotone 512-bin mapper from all 2^32 ordered FP32 keys into
// [0..491] plus bin 511 for +INFINITY (tail page). Dedicated bin 32 for +0.0f.
__device__ __forceinline__ uint32_t qsa_coarse_bin_512(uint32_t ord) {
  if (ord >= 0xFF800000u) return 511u;
  if (ord < 0x80000000u) return ord >> 26;
  if (ord == 0x80000000u) return 32u;
  if (ord < 0xBA800000u) return 33u + ((ord - 0x80000000u) >> 25);
  if (ord < 0xC7000000u) return 63u + ((ord - 0xBA800000u) >> 19);
  return 463u + ((ord - 0xC7000000u) >> 25);
}

__device__ __forceinline__ uint32_t qsa_ldcg_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void qsa_stcg_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t qsa_warp_alloc_pos(uint32_t mask, int32_t lane, uint32_t* counter) {
  const int leader = __ffs(mask) - 1;
  uint32_t base_pos = (lane == leader) ? atomicAdd(counter, static_cast<uint32_t>(__popc(mask))) : 0u;
  return __shfl_sync(mask, base_pos, leader) + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
}

__device__ __forceinline__ void qsa_hist_add_u32(
    uint32_t* __restrict__ s_hist, uint32_t bin, bool active, int32_t lane) {
  const uint32_t amask = __ballot_sync(0xffffffffu, active);
  if (!active) return;
  const uint32_t match = __match_any_sync(amask, bin);
  if (lane == (__ffs(match) - 1)) atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(match)));
}

__device__ __forceinline__ bool qsa_resolve_tok_meta(
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ seq_lens, int32_t tok, int32_t num_seqs,
    int32_t max_pages, int32_t block_size, int32_t min_sparse_kv_len,
    int32_t& num_valid_pages, int32_t& tail_page, int32_t& causal_cblocks) {
  const int32_t seq = __ldg(token_to_seq + tok), q_pos = __ldg(query_positions + tok);
  const int32_t slen = (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
  if (min_sparse_kv_len > 0 && slen <= min_sparse_kv_len) return false;
  const int32_t eff_len = (q_pos + 1 < slen) ? (q_pos + 1) : slen;
  int32_t nvp = (eff_len > 0) ? ((eff_len + block_size - 1) / block_size) : 0;
  num_valid_pages = (nvp > max_pages) ? max_pages : nvp;
  tail_page = (q_pos >= 0) ? (q_pos / block_size) : -1;
  causal_cblocks = (eff_len > 0) ? (eff_len >> 2) : 0;
  return true;
}

__device__ __forceinline__ void qsa_find_256bin_bucket(
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_remaining,
    volatile uint32_t* s_chosen_cnt, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t r_cur = *s_remaining, my_cnt = (tid < 256) ? s_hist[255 - tid] : 0u;
  if (tid < 256) s_hist[255 - tid] = 0u;
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (tid < 256 && lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  if (tid < 256) {
    uint32_t warp_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) warp_base += s_warp_tot[w];
    const uint32_t cur_inc = warp_base + w_sum, cur_exc = cur_inc - my_cnt;
    if (my_cnt > 0u && cur_exc < r_cur && cur_inc >= r_cur) {
      *s_chosen = static_cast<uint32_t>(255 - tid); *s_remaining = r_cur - cur_exc; *s_chosen_cnt = my_cnt;
    } else if (tid == 255 && cur_inc < r_cur) {
      *s_chosen = 0u; *s_remaining = 0u; *s_chosen_cnt = 0u;
    }
  }
  __syncthreads();
}

template <int kNumSlots>
__device__ __forceinline__ void qsa_radix_select_u64(
    uint64_t v0, bool a0, uint64_t v1, bool a1, uint64_t v2, bool a2, uint64_t v3, bool a3,
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_chosen_cnt, volatile uint32_t* s_remaining,
    uint32_t* s_out_cnt, int32_t* __restrict__ out_base, uint32_t out_limit,
    int start_shift, int32_t tid, int32_t warp, int32_t lane) {
  auto emit_val = [&](uint64_t v, uint32_t pos) {
    if (pos < out_limit) out_base[pos] = (v == 0ULL) ? -1 : static_cast<int32_t>(~static_cast<uint32_t>(v));
  };
  auto filter_slot = [&](uint64_t v, bool& a, int shift, uint32_t chosen, bool accept_eq) {
    const uint32_t bkt = static_cast<uint32_t>((v >> shift) & 0xFFu);
    const bool emit = a && (accept_eq ? (bkt >= chosen) : (bkt > chosen));
    const uint32_t mask = __ballot_sync(0xffffffffu, emit);
    if (emit) { emit_val(v, qsa_warp_alloc_pos(mask, lane, s_out_cnt)); a = false; }
    else if (a && bkt < chosen) { a = false; }
  };
  int shift = start_shift;
  for (int iter = 0; iter < 8; ++iter) {
    qsa_hist_add_u32(s_hist, static_cast<uint32_t>((v0 >> shift) & 0xFFu), a0, lane);
    qsa_hist_add_u32(s_hist, static_cast<uint32_t>((v1 >> shift) & 0xFFu), a1, lane);
    if constexpr (kNumSlots > 2) {
      qsa_hist_add_u32(s_hist, static_cast<uint32_t>((v2 >> shift) & 0xFFu), a2, lane);
      qsa_hist_add_u32(s_hist, static_cast<uint32_t>((v3 >> shift) & 0xFFu), a3, lane);
    }
    __syncthreads();
    qsa_find_256bin_bucket(s_hist, s_warp_tot, s_chosen, s_remaining, s_chosen_cnt, tid, warp, lane);
    const uint32_t chosen = *s_chosen, c_cnt = *s_chosen_cnt, rem_cur = *s_remaining;
    const bool accept_eq = (rem_cur == c_cnt);
    filter_slot(v0, a0, shift, chosen, accept_eq);
    filter_slot(v1, a1, shift, chosen, accept_eq);
    if constexpr (kNumSlots > 2) { filter_slot(v2, a2, shift, chosen, accept_eq); filter_slot(v3, a3, shift, chosen, accept_eq); }
    if (accept_eq || rem_cur == 0u) return;
    if (shift == 0) {
      auto emit_eq = [&](uint64_t v, bool a) {
        const uint32_t mask = __ballot_sync(0xffffffffu, a);
        if (a) emit_val(v, qsa_warp_alloc_pos(mask, lane, s_out_cnt));
      };
      emit_eq(v0, a0); emit_eq(v1, a1);
      if constexpr (kNumSlots > 2) { emit_eq(v2, a2); emit_eq(v3, a3); }
      return;
    }
    shift = (shift >= 8) ? (shift - 8) : 0;
  }
}

template <int kWarps, typename EmitFn>
__device__ __forceinline__ void qsa_emit_zero_bin_chunk(
    int32_t idx, uint32_t key, bool valid, uint32_t K, uint32_t gt_target,
    uint32_t rem, uint32_t& eq_done, uint32_t* s_gt_count, uint32_t* s_warp_tot,
    int32_t warp, int32_t lane, EmitFn emit_fn) {
  const bool is_gt = valid && (key > 0x80000000u);
  const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
  if (is_gt) {
    const uint32_t pos = qsa_warp_alloc_pos(gm, lane, s_gt_count);
    if (pos < K) emit_fn(pos, idx, key);
  }
  if (eq_done < rem) {
    const bool is_eq = valid && (key == 0x80000000u);
    const uint32_t em = __ballot_sync(0xffffffffu, is_eq);
    const uint32_t loff = static_cast<uint32_t>(__popc(em & ((1u << lane) - 1u)));
    if (lane == 31) s_warp_tot[warp] = static_cast<uint32_t>(__popc(em));
    __syncthreads();
    uint32_t woff = 0u, ctot = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const uint32_t wc = s_warp_tot[w];
      if (w < warp) woff += wc;
      ctot += wc;
    }
    if (is_eq) {
      const uint32_t ep = eq_done + woff + loff;
      if (ep < rem) emit_fn(gt_target + ep, idx, 0x80000000u);
    }
    eq_done += ctot;
    if (eq_done < rem) __syncthreads();
  }
}

__device__ __forceinline__ void qsa_radix_select_ties_smem(
    const uint32_t* __restrict__ s_tie_key, const int32_t* __restrict__ s_tie_id,
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_chosen_cnt, volatile uint32_t* s_remaining,
    uint32_t* s_out_cnt, int32_t* __restrict__ out_base, uint32_t n_ties, uint32_t rem,
    uint32_t b_thr, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t i0 = static_cast<uint32_t>(tid), i1 = i0 + 256u;
  const bool a0 = (i0 < n_ties), a1 = (i1 < n_ties);
  const uint64_t v0 = a0 ? ((static_cast<uint64_t>(s_tie_key[i0]) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(s_tie_id[i0]))) : 0ULL;
  const uint64_t v1 = a1 ? ((static_cast<uint64_t>(s_tie_key[i1]) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(s_tie_id[i1]))) : 0ULL;
  const int start_shift = (b_thr >= 63u && b_thr < 463u) ? 43 : 56;
  qsa_radix_select_u64<2>(v0, a0, v1, a1, 0ULL, false, 0ULL, false, s_hist, s_warp_tot,
                          s_chosen, s_chosen_cnt, s_remaining, s_out_cnt, out_base, rem,
                          start_shift, tid, warp, lane);
}

template <int kThreads = 256, typename LoadKeyFn, typename EmitFn>
__device__ __forceinline__ uint32_t qsa_radix_fallback_4pass(
    LoadKeyFn load_key, EmitFn emit_item, int32_t num_items, uint32_t K,
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_chosen_cnt, volatile uint32_t* s_remaining,
    uint32_t* s_gt_count, volatile uint32_t* s_eq_written, int32_t tid, int32_t warp, int32_t lane) {
  constexpr int kWarps = kThreads / 32;
  if (tid < 256) s_hist[tid] = 0u;
  if (tid == 0) {
    *s_remaining = K; *s_chosen = 0u; *s_chosen_cnt = 0u;
    *static_cast<volatile uint32_t*>(s_gt_count) = 0u; *s_eq_written = 0u;
  }
  __syncthreads();
  uint32_t cur_prefix = 0u;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
    for (int32_t base = 0; base < num_items; base += kThreads) {
      const int32_t p = base + tid;
      const uint32_t key = (p < num_items) ? load_key(p) : 0u;
      qsa_hist_add_u32(s_hist, (key >> shift) & 0xFFu, (p < num_items) && ((key & prefix_mask) == cur_prefix), lane);
    }
    __syncthreads();
    qsa_find_256bin_bucket(s_hist, s_warp_tot, s_chosen, s_remaining, s_chosen_cnt, tid, warp, lane);
    cur_prefix |= ((*s_chosen) << shift);
    if (*s_chosen_cnt <= 1u || *s_remaining == *s_chosen_cnt) break;
  }
  const uint32_t pivot = cur_prefix;
  for (int32_t base = 0; base < num_items; base += kThreads) {
    const int32_t p = base + tid;
    const uint32_t key = (p < num_items) ? load_key(p) : 0u;
    const bool hit = (p < num_items) && (key > pivot);
    const uint32_t mask = __ballot_sync(0xffffffffu, hit);
    if (hit) { const uint32_t pos = qsa_warp_alloc_pos(mask, lane, s_gt_count); if (pos < K) emit_item(pos, p, key); }
  }
  __syncthreads();
  const uint32_t gt_cnt = *static_cast<volatile uint32_t*>(s_gt_count);
  const uint32_t need_eq = (gt_cnt < K) ? (K - gt_cnt) : 0u;
  for (int32_t base = 0; base < num_items && *s_eq_written < need_eq; base += kThreads) {
    const int32_t p = base + tid;
    const bool hit = (p < num_items) && (load_key(p) == pivot);
    const uint32_t mask = __ballot_sync(0xffffffffu, hit);
    const uint32_t loff = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    if (lane == 31) s_warp_tot[warp] = static_cast<uint32_t>(__popc(mask));
    __syncthreads();
    uint32_t woff = 0u, step = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { const uint32_t wc = s_warp_tot[w]; if (w < warp) woff += wc; step += wc; }
    const uint32_t eq_base = *s_eq_written;
    if (hit) { const uint32_t ep = eq_base + woff + loff; if (ep < need_eq) emit_item(gt_cnt + ep, p, pivot); }
    __syncthreads();
    if (tid == 0) *s_eq_written = eq_base + step;
    __syncthreads();
  }
  const uint32_t eq_w = *s_eq_written;
  return gt_cnt + ((eq_w < need_eq) ? eq_w : need_eq);
}

constexpr int32_t kTopkMaxBatchTokens = 128;
constexpr int32_t kTopkMaxCachedPages = 16448;
constexpr int32_t kTopkCtaBudget = 160;
constexpr int32_t kTopkSingleCtaMaxPages = 1024;

__device__ uint32_t g_qsa_topk_keys[kTopkMaxBatchTokens][kTopkMaxCachedPages];
__device__ uint32_t g_qsa_topk_hist[kTopkMaxBatchTokens][512];
__device__ uint32_t g_qsa_topk_arr[kTopkMaxBatchTokens];

__device__ __forceinline__ uint32_t qsa_load_page_key_p4(
    const float* __restrict__ score_row, int32_t p, int32_t tail_page,
    int32_t causal_cblocks) {
  float sc;
  if (p == tail_page) {
    sc = INFINITY;
  } else if ((p * 4 + 3) < causal_cblocks) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(score_row + p * 4));
    sc = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
  } else {
    sc = compute_page_score(score_row, p, tail_page, causal_cblocks, 4);
  }
  return float_to_ordered_u32(sc);
}

__device__ __forceinline__ void qsa_hist_add_packed_u16(
    uint32_t* __restrict__ warp_hist_packed, uint32_t bin, bool valid,
    int32_t lane) {
  const uint32_t active = __ballot_sync(0xffffffffu, valid);
  if (!valid) return;
  const uint32_t match = __match_any_sync(active, bin);
  if (lane == (__ffs(match) - 1)) {
    const uint32_t cnt = static_cast<uint32_t>(__popc(match));
    atomicAdd(&warp_hist_packed[bin >> 1], (bin & 1u) ? (cnt << 16) : cnt);
  }
}

__device__ __forceinline__ void qsa_find_512bin_threshold(
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_b_thr, volatile uint32_t* s_gt_target,
    volatile uint32_t* s_rem, volatile uint32_t* s_tie_total,
    uint32_t K, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t b0 = static_cast<uint32_t>(511 - tid * 2), b1 = b0 - 1u;
  const uint32_t c0 = s_hist[b0], c1 = s_hist[b1];
  s_hist[b0] = 0u; s_hist[b1] = 0u;
  const uint32_t pair_sum = c0 + c1;
  uint32_t w_sum = pair_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  uint32_t warp_base = 0u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < warp) warp_base += s_warp_tot[w];
  }
  const uint32_t exc0 = warp_base + w_sum - pair_sum;
  const uint32_t inc0 = exc0 + c0, inc1 = inc0 + c1;
  if (c0 > 0u && exc0 < K && inc0 >= K) {
    *s_b_thr = b0; *s_gt_target = exc0; *s_rem = K - exc0; *s_tie_total = c0;
  } else if (c1 > 0u && inc0 < K && inc1 >= K) {
    *s_b_thr = b1; *s_gt_target = inc0; *s_rem = K - inc0; *s_tie_total = c1;
  } else if (tid == 255 && inc1 < K) {
    *s_b_thr = 0u; *s_gt_target = inc1; *s_rem = 0u; *s_tie_total = 0u;
  }
  __syncthreads();
}

__global__ __launch_bounds__(256, 2) void qsa_scores_to_topk_pages_multicta_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_topk_pages, int32_t num_seqs, int32_t num_tokens,
    int32_t max_pages, int32_t block_size, int32_t topk_num_pages, int32_t min_sparse_kv_len) {
  constexpr int kThreads = 256;
  constexpr uint32_t kMaxTieSort = 512u;
  __shared__ __align__(16) uint32_t s_hist_packed[8][256];
  __shared__ uint32_t s_hist[512], s_tie_key[kMaxTieSort];
  __shared__ int32_t s_tie_id[kMaxTieSort];
  __shared__ uint32_t s_warp_tot[8], s_b_thr, s_gt_target, s_rem, s_tie_total;
  __shared__ uint32_t s_gt_count, s_tie_written, s_chosen, s_chosen_cnt, s_remaining, s_eq_written;
  __shared__ bool s_is_last;

  const int32_t part = static_cast<int32_t>(blockIdx.x), parts = static_cast<int32_t>(gridDim.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;

  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok, num_seqs,
                            max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) return;
  int32_t* out_row = out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    if (part == 0)
      for (int32_t i = tid; i < topk_num_pages; i += kThreads)
        out_row[i] = (i < num_valid_pages) ? i : -1;
    return;
  }

  const float* score_row = scores + static_cast<int64_t>(tok) * (max_pages * 4);
  const bool use_key_cache = (num_valid_pages <= kTopkMaxCachedPages);
  const bool single_cta = (parts == 1) || (num_valid_pages <= kTopkSingleCtaMaxPages);
  if (single_cta && part != 0) return;
  const bool reg_cache_1pass = single_cta && (num_valid_pages <= kTopkSingleCtaMaxPages);

  uint4* hv = reinterpret_cast<uint4*>(s_hist_packed);
  hv[tid] = make_uint4(0u, 0u, 0u, 0u);
  hv[tid + 256] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  uint32_t* const my_hist = s_hist_packed[warp];
  uint32_t* const tok_keys = &g_qsa_topk_keys[tok][0];
  uint32_t rk0 = 0u, rk1 = 0u, rk2 = 0u, rk3 = 0u;
  uint16_t rb0 = 0u, rb1 = 0u, rb2 = 0u, rb3 = 0u;
  if (reg_cache_1pass) {
    auto load_reg_p4 = [&](int32_t p, uint32_t& rk, uint16_t& rb) {
      const bool ok = (p < num_valid_pages);
      uint32_t b = 0u;
      if (ok) { rk = qsa_load_page_key_p4(score_row, p, tail_page, causal_cblocks); b = qsa_coarse_bin_512(rk); rb = static_cast<uint16_t>(b); }
      qsa_hist_add_packed_u16(my_hist, b, ok, lane);
    };
    load_reg_p4(tid, rk0, rb0);
    if (num_valid_pages > 256) load_reg_p4(tid + 256, rk1, rb1);
    if (num_valid_pages > 512) load_reg_p4(tid + 512, rk2, rb2);
    if (num_valid_pages > 768) load_reg_p4(tid + 768, rk3, rb3);
  } else {
    const int32_t p_beg = single_cta ? 0 : ((part * num_valid_pages) / parts);
    const int32_t p_end = single_cta ? num_valid_pages : (((part + 1) * num_valid_pages) / parts);
    for (int32_t base = p_beg; base < p_end; base += kThreads) {
      const int32_t p = base + tid;
      const bool ok = (p < p_end);
      uint32_t bin = 0u;
      if (ok) {
        const uint32_t key = qsa_load_page_key_p4(score_row, p, tail_page, causal_cblocks);
        if (use_key_cache) qsa_stcg_u32(tok_keys + p, key);
        bin = qsa_coarse_bin_512(key);
      }
      qsa_hist_add_packed_u16(my_hist, bin, ok, lane);
    }
  }
  __syncthreads();

  uint32_t sum_even = 0u, sum_odd = 0u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint32_t pk = s_hist_packed[w][tid];
    sum_even += (pk & 0xFFFFu); sum_odd += (pk >> 16);
  }
  if (single_cta) {
    s_hist[tid * 2] = sum_even; s_hist[tid * 2 + 1] = sum_odd;
  } else {
    if (sum_even > 0u) atomicAdd(&g_qsa_topk_hist[tok][tid * 2], sum_even);
    if (sum_odd > 0u) atomicAdd(&g_qsa_topk_hist[tok][tid * 2 + 1], sum_odd);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      uint32_t prev;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(prev) : "l"(&g_qsa_topk_arr[tok]) : "memory");
      s_is_last = (prev == static_cast<uint32_t>(parts - 1));
      if (s_is_last) qsa_stcg_u32(&g_qsa_topk_arr[tok], 0u);
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();
    s_hist[tid] = qsa_ldcg_u32(&g_qsa_topk_hist[tok][tid]);
    s_hist[tid + 256] = qsa_ldcg_u32(&g_qsa_topk_hist[tok][tid + 256]);
    qsa_stcg_u32(&g_qsa_topk_hist[tok][tid], 0u);
    qsa_stcg_u32(&g_qsa_topk_hist[tok][tid + 256], 0u);
  }

  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  if (tid == 0) {
    s_b_thr = 0u; s_gt_target = 0u; s_rem = K;
    s_tie_total = 0u; s_gt_count = 0u; s_tie_written = 0u;
  }
  __syncthreads();
  qsa_find_512bin_threshold(s_hist, s_warp_tot, &s_b_thr, &s_gt_target, &s_rem,
                            &s_tie_total, K, tid, warp, lane);
  const uint32_t b_thr = s_b_thr, gt_target = s_gt_target, rem = s_rem, tie_total = s_tie_total;
  auto load_key = [&](int32_t p) -> uint32_t {
    return use_key_cache ? qsa_ldcg_u32(tok_keys + p)
                         : qsa_load_page_key_p4(score_row, p, tail_page, causal_cblocks);
  };
  auto emit_page = [&](uint32_t pos, int32_t p, uint32_t) { out_row[pos] = p; };

  if (b_thr == 32u) {
    uint32_t eq_done = 0u;
    auto ez = [&](int32_t p, uint32_t key, bool ok) {
      qsa_emit_zero_bin_chunk<8>(p, key, ok, K, gt_target, rem, eq_done,
                                 &s_gt_count, s_warp_tot, warp, lane, emit_page);
    };
    if (reg_cache_1pass) {
      ez(tid, rk0, tid < num_valid_pages);
      if (num_valid_pages > 256) ez(tid + 256, rk1, tid + 256 < num_valid_pages);
      if (num_valid_pages > 512) ez(tid + 512, rk2, tid + 512 < num_valid_pages);
      if (num_valid_pages > 768) ez(tid + 768, rk3, tid + 768 < num_valid_pages);
    } else {
      for (int32_t base = 0; base < num_valid_pages; base += kThreads) {
        const int32_t p = base + tid; const bool ok = (p < num_valid_pages);
        ez(p, ok ? load_key(p) : 0u, ok);
      }
    }
    return;
  }

  if (tie_total <= kMaxTieSort || rem == tie_total) {
    const bool accept_eq = (rem == tie_total);
    auto emit_one = [&](int32_t p, uint32_t key, uint32_t bin, bool valid) {
      const bool is_gt = valid && (accept_eq ? (bin >= b_thr) : (bin > b_thr));
      const bool is_tie = valid && (!accept_eq) && (bin == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) { const uint32_t pos = qsa_warp_alloc_pos(gm, lane, &s_gt_count); if (pos < K) out_row[pos] = p; }
      const uint32_t tm = __ballot_sync(0xffffffffu, is_tie);
      if (is_tie) { const uint32_t tpos = qsa_warp_alloc_pos(tm, lane, &s_tie_written); if (tpos < kMaxTieSort) { s_tie_key[tpos] = key; s_tie_id[tpos] = p; } }
    };
    if (reg_cache_1pass) {
      emit_one(tid, rk0, rb0, tid < num_valid_pages);
      if (num_valid_pages > 256) emit_one(tid + 256, rk1, rb1, tid + 256 < num_valid_pages);
      if (num_valid_pages > 512) emit_one(tid + 512, rk2, rb2, tid + 512 < num_valid_pages);
      if (num_valid_pages > 768) emit_one(tid + 768, rk3, rb3, tid + 768 < num_valid_pages);
    } else {
      for (int32_t base = 0; base < num_valid_pages; base += kThreads) {
        const int32_t p = base + tid; const bool ok = (p < num_valid_pages);
        const uint32_t key = ok ? load_key(p) : 0u;
        emit_one(p, key, ok ? qsa_coarse_bin_512(key) : 0u, ok);
      }
    }
    if (tid == 0) { s_remaining = rem; s_eq_written = 0u; }
    __syncthreads();
    if (!accept_eq && rem > 0u) {
      const uint32_t nt = (s_tie_written < kMaxTieSort) ? s_tie_written : kMaxTieSort;
      qsa_radix_select_ties_smem(s_tie_key, s_tie_id, s_hist, s_warp_tot, &s_chosen,
                                 &s_chosen_cnt, &s_remaining, &s_eq_written,
                                 out_row + gt_target, nt, rem, b_thr, tid, warp, lane);
    }
    return;
  }

  if (reg_cache_1pass) {
    if (tid < num_valid_pages) qsa_stcg_u32(tok_keys + tid, rk0);
    if (tid + 256 < num_valid_pages) qsa_stcg_u32(tok_keys + tid + 256, rk1);
    if (tid + 512 < num_valid_pages) qsa_stcg_u32(tok_keys + tid + 512, rk2);
    if (tid + 768 < num_valid_pages) qsa_stcg_u32(tok_keys + tid + 768, rk3);
    __syncthreads();
  }
  (void)qsa_radix_fallback_4pass(load_key, emit_page, num_valid_pages, K, s_hist,
                                 s_warp_tot, &s_chosen, &s_chosen_cnt, &s_remaining,
                                 &s_gt_count, &s_eq_written, tid, warp, lane);
}

__global__ __launch_bounds__(256, 2) void qsa_scores_to_topk_pages_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_topk_pages, int32_t num_seqs, int32_t num_tokens,
    int32_t max_pages, int32_t page_size_idx, int32_t block_size,
    int32_t topk_num_pages, int32_t min_sparse_kv_len, int32_t smem_keys_cap) {
  constexpr int kThreads = 256;
  constexpr uint32_t kMaxTieSort = 512u;
  extern __shared__ uint32_t s_keys[];
  __shared__ uint32_t s_hist[512], s_tie_key[kMaxTieSort];
  __shared__ int32_t s_tie_id[kMaxTieSort];
  __shared__ uint32_t s_warp_tot[8], s_remaining, s_chosen, s_chosen_cnt;
  __shared__ uint32_t s_gt_count, s_eq_written, s_b_thr, s_gt_target, s_rem, s_tie_total, s_tie_written;

  const int32_t tok = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;
  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok, num_seqs,
                            max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) return;
  int32_t* out_row = out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    for (int32_t i = tid; i < topk_num_pages; i += kThreads) out_row[i] = (i < num_valid_pages) ? i : -1;
    return;
  }
  const float* score_row = scores + static_cast<int64_t>(tok) * (max_pages * page_size_idx);
  const bool use_smem_keys = (num_valid_pages <= smem_keys_cap);
  const bool aligned_p4 = (page_size_idx == 4) && ((reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u);
  auto load_page_key = [&](int32_t p) -> uint32_t {
    float sc;
    if (p == tail_page) sc = INFINITY;
    else if (aligned_p4 && (p * 4 + 3) < causal_cblocks) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(score_row + p * 4));
      sc = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    } else sc = compute_page_score(score_row, p, tail_page, causal_cblocks, page_size_idx);
    return float_to_ordered_u32(sc);
  };
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  s_hist[tid] = 0u; s_hist[tid + 256] = 0u;
  if (tid == 0) { s_b_thr = 0u; s_gt_target = 0u; s_rem = K; s_tie_total = 0u; s_gt_count = 0u; s_tie_written = 0u; }
  __syncthreads();
  for (int32_t base = 0; base < num_valid_pages; base += kThreads) {
    const int32_t p = base + tid; const bool ok = (p < num_valid_pages);
    uint32_t bin = 0u;
    if (ok) { const uint32_t key = load_page_key(p); if (use_smem_keys) s_keys[p] = key; bin = qsa_coarse_bin_512(key); }
    qsa_hist_add_u32(s_hist, bin, ok, lane);
  }
  __syncthreads();
  qsa_find_512bin_threshold(s_hist, s_warp_tot, &s_b_thr, &s_gt_target, &s_rem, &s_tie_total, K, tid, warp, lane);
  const uint32_t b_thr = s_b_thr, gt_target = s_gt_target, rem = s_rem, tie_total = s_tie_total;
  auto load_key = [&](int32_t p) -> uint32_t { return use_smem_keys ? s_keys[p] : load_page_key(p); };
  auto emit_page = [&](uint32_t pos, int32_t p, uint32_t) { out_row[pos] = p; };
  if (b_thr == 32u) {
    uint32_t eq_done = 0u;
    for (int32_t base = 0; base < num_valid_pages; base += kThreads) {
      const int32_t p = base + tid; const bool ok = (p < num_valid_pages);
      qsa_emit_zero_bin_chunk<8>(p, ok ? load_key(p) : 0u, ok, K, gt_target, rem, eq_done, &s_gt_count, s_warp_tot, warp, lane, emit_page);
    }
    return;
  }
  if (tie_total <= kMaxTieSort || rem == tie_total) {
    const bool accept_eq = (rem == tie_total);
    for (int32_t base = 0; base < num_valid_pages; base += kThreads) {
      const int32_t p = base + tid; const bool ok = (p < num_valid_pages);
      const uint32_t key = ok ? load_key(p) : 0u, bin = ok ? qsa_coarse_bin_512(key) : 0u;
      const bool is_gt = ok && (accept_eq ? (bin >= b_thr) : (bin > b_thr));
      const bool is_tie = ok && (!accept_eq) && (bin == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) { const uint32_t pos = qsa_warp_alloc_pos(gm, lane, &s_gt_count); if (pos < K) out_row[pos] = p; }
      const uint32_t tm = __ballot_sync(0xffffffffu, is_tie);
      if (is_tie) { const uint32_t tp = qsa_warp_alloc_pos(tm, lane, &s_tie_written); if (tp < kMaxTieSort) { s_tie_key[tp] = key; s_tie_id[tp] = p; } }
    }
    if (tid == 0) { s_remaining = rem; s_eq_written = 0u; }
    __syncthreads();
    if (!accept_eq && rem > 0u) {
      const uint32_t nt = (s_tie_written < kMaxTieSort) ? s_tie_written : kMaxTieSort;
      qsa_radix_select_ties_smem(s_tie_key, s_tie_id, s_hist, s_warp_tot, &s_chosen, &s_chosen_cnt, &s_remaining, &s_eq_written, out_row + gt_target, nt, rem, b_thr, tid, warp, lane);
    }
    return;
  }
  const uint32_t written = qsa_radix_fallback_4pass(load_key, emit_page, num_valid_pages, K, s_hist, s_warp_tot, &s_chosen, &s_chosen_cnt, &s_remaining, &s_gt_count, &s_eq_written, tid, warp, lane);
  for (int32_t i = static_cast<int32_t>(written) + tid; i < topk_num_pages; i += kThreads) out_row[i] = -1;
}

template <typename KernelFn>
inline void qsa_ensure_carveout_once(int dev_id, std::atomic<uint32_t>& done,
                                     KernelFn fn) {
  const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
  if (bit != 0u && (done.load(std::memory_order_acquire) & bit) != 0u) return;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                           100) == cudaSuccess &&
      bit != 0u) {
    done.fetch_or(bit, std::memory_order_release);
  }
}

// ============================================================================
// 4. TP-Column-Sharded Decode QSA Local Top-K + 1-CTA P2P Merge (Zero BSS!)
//    Each rank scores only 1/TP of 8-page HMMA chunks -> <=2048 local pages at
//    128K fits 100% in registers (zero dynamic SMEM / global atomics), emits
//    packed uint64_t (ordered_key<<32 | ~global_page), AllGathers 8 KiB, and
//    merges <=1024 candidates via 2-pass MSB radix-histogram Top-K selection.
// ============================================================================

__device__ __forceinline__ int32_t qsa_sharded_local_to_global_page(
    int32_t lp_loc, int32_t shard_rank, int32_t shard_count) {
  return (((lp_loc >> 3) * shard_count + shard_rank) << 3) | (lp_loc & 7);
}

__device__ __forceinline__ uint64_t qsa_pack_key_page(uint32_t key,
                                                      int32_t global_page) {
  return (static_cast<uint64_t>(key) << 32) |
         static_cast<uint64_t>(~static_cast<uint32_t>(global_page));
}

__device__ __forceinline__ uint32_t qsa_load_sharded_page_key_p4(
    const float* __restrict__ score_row, int32_t lp_loc, int32_t gp,
    int32_t tail_page, int32_t causal_cblocks) {
  float sc;
  if (gp == tail_page) {
    sc = INFINITY;
  } else if ((gp * 4 + 3) < causal_cblocks) {
    const float4 v =
        __ldg(reinterpret_cast<const float4*>(score_row + lp_loc * 4));
    sc = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
  } else {
    float best = -INFINITY;
    const int32_t g_cb = gp * 4;
    const int32_t l_cb = lp_loc * 4;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (g_cb + j < causal_cblocks) {
        const float s = __ldg(score_row + l_cb + j);
        if (s > best) best = s;
      }
    }
    sc = best;
  }
  return float_to_ordered_u32(sc);
}

__device__ __forceinline__ void qsa_hist16_find_thr_512(
    const uint32_t (&s_hist_packed)[16][256], uint32_t* __restrict__ s_warp_tot,
    uint32_t* s_b_thr, uint32_t* s_gt_target, uint32_t* s_rem,
    uint32_t* s_tie_total, uint32_t target_k, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t bin_id = static_cast<uint32_t>(511 - tid);
  const uint32_t word_idx = bin_id >> 1, shift_bit = (bin_id & 1u) << 4;
  uint32_t my_cnt = 0u;
#pragma unroll
  for (int w = 0; w < 16; ++w) my_cnt += (s_hist_packed[w][word_idx] >> shift_bit) & 0xFFFFu;
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  uint32_t warp_base = 0u;
#pragma unroll
  for (int w = 0; w < 16; ++w) if (w < warp) warp_base += s_warp_tot[w];
  const uint32_t inc = warp_base + w_sum, exc = inc - my_cnt;
  if (my_cnt > 0u && exc < target_k && inc >= target_k) {
    *s_b_thr = bin_id; *s_gt_target = exc; *s_rem = target_k - exc; *s_tie_total = my_cnt;
  } else if (tid == 511 && inc < target_k) {
    *s_b_thr = 0u; *s_gt_target = inc; *s_rem = 0u; *s_tie_total = 0u;
  }
  __syncthreads();
}

__device__ __forceinline__ void qsa_hist_add_fast_u32(
    uint32_t* __restrict__ s_hist, uint32_t bin, bool ok, int32_t lane) {
  const uint32_t zmask = __ballot_sync(0xffffffffu, ok && bin == 32u);
  if (zmask != 0u && lane == (__ffs(zmask) - 1)) {
    atomicAdd(&s_hist[32], static_cast<uint32_t>(__popc(zmask)));
  }
  if (ok && bin != 32u) atomicAdd(&s_hist[bin], 1u);
}

__device__ __forceinline__ void qsa_bitonic_sort_u64_512_emit(
    uint64_t* __restrict__ s_t64, uint64_t tv, uint32_t nt, uint32_t rem,
    uint64_t* __restrict__ out_dst, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t n_pow2 = (nt <= 32u) ? 32u : ((nt <= 64u) ? 64u : ((nt <= 128u) ? 128u : ((nt <= 256u) ? 256u : 512u)));
  const bool wdesc = (n_pow2 == 32u) ? true : ((warp & 1) == 0);
  if (static_cast<uint32_t>(tid) < n_pow2) {
#pragma unroll 1
    for (int k = 2; k <= 32; k <<= 1) tv = qsa_warp_bitonic_merge_compact(tv, (((lane & k) != 0) != wdesc), lane, k >> 1);
    if (n_pow2 == 32u) {
      if (out_dst != nullptr) { if (static_cast<uint32_t>(tid) < rem) out_dst[tid] = tv; return; }
      s_t64[tid] = tv;
    } else {
      s_t64[tid] = tv;
    }
  } else if (out_dst == nullptr && static_cast<uint32_t>(tid) < 256u) {
    s_t64[tid] = 0ULL;
  }
  __syncthreads();
  if (n_pow2 == 32u) return;
#pragma unroll 1
  for (uint32_t kbit = 64u; kbit <= n_pow2; kbit <<= 1) {
#pragma unroll 1
    for (uint32_t j = kbit >> 1; j >= 32u; j >>= 1) {
      if (static_cast<uint32_t>(tid) < (n_pow2 >> 1)) {
        const uint32_t i = ((static_cast<uint32_t>(tid) & ~(j - 1u)) << 1) | (static_cast<uint32_t>(tid) & (j - 1u)), ixj = i | j;
        const uint64_t a = s_t64[i], b = s_t64[ixj];
        if (((kbit == n_pow2) ? true : ((i & kbit) == 0u)) ? (b > a) : (a > b)) { s_t64[i] = b; s_t64[ixj] = a; }
      }
      __syncthreads();
    }
    if (static_cast<uint32_t>(tid) < n_pow2) {
      const uint64_t mv = qsa_warp_bitonic_merge_compact(s_t64[tid], (kbit == n_pow2) ? true : ((static_cast<uint32_t>(tid) & kbit) == 0u), lane, 16);
      if (kbit == n_pow2 && out_dst != nullptr) { if (static_cast<uint32_t>(tid) < rem) out_dst[tid] = mv; }
      else s_t64[tid] = mv;
    }
    if (kbit < n_pow2 || out_dst == nullptr) __syncthreads();
  }
}

__global__ __launch_bounds__(512, 1) void qsa_scores_to_local_topk_pairs_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ seq_lens,
    uint64_t* __restrict__ out_local_pairs, int32_t num_seqs,
    int32_t num_tokens, int32_t max_pages, int32_t local_total_cols,
    int32_t block_size, int32_t topk_num_pages, int32_t min_sparse_kv_len,
    int32_t shard_rank, int32_t shard_count, int32_t smem_keys_cap) {
  constexpr int kThreads = 512;
  constexpr uint32_t kMaxTieSort = 512u;
  extern __shared__ uint32_t s_keys[];
  __shared__ __align__(16) uint32_t s_hist_packed[16][256];
  __shared__ uint32_t s_tie_key[kMaxTieSort];
  __shared__ int32_t s_tie_id[kMaxTieSort];
  __shared__ uint32_t s_warp_tot[16], s_b_thr, s_gt_target, s_rem, s_tie_total;
  __shared__ uint32_t s_gt_count, s_tie_written, s_chosen, s_chosen_cnt;
  __shared__ uint32_t s_remaining, s_eq_written;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;

  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok,
                            num_seqs, max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) {
    return;
  }
  if (num_valid_pages <= topk_num_pages) return;

  const int32_t full_chunks = num_valid_pages >> 3;
  const int32_t my_full_chunks =
      (full_chunks + shard_count - 1 - shard_rank) / shard_count;
  const int32_t my_valid_pages =
      (my_full_chunks << 3) +
      (((full_chunks % shard_count) == shard_rank) ? (num_valid_pages & 7) : 0);
  uint64_t* out_row = out_local_pairs + static_cast<int64_t>(tok) * topk_num_pages;
  const float* score_row = scores + static_cast<int64_t>(tok) * local_total_cols;

  if (my_valid_pages <= topk_num_pages) {
    for (int32_t i = tid; i < topk_num_pages; i += kThreads) {
      const int32_t gp = (i < my_valid_pages) ? qsa_sharded_local_to_global_page(i, shard_rank, shard_count) : 0;
      out_row[i] = (i < my_valid_pages) ? qsa_pack_key_page(qsa_load_sharded_page_key_p4(score_row, i, gp, tail_page, causal_cblocks), gp) : 0ULL;
    }
    return;
  }
  if (my_valid_pages <= 512 && topk_num_pages <= 256) {
    uint64_t* s_a = reinterpret_cast<uint64_t*>(s_hist_packed);
    const int32_t gp = (tid < my_valid_pages) ? qsa_sharded_local_to_global_page(tid, shard_rank, shard_count) : 0;
    const uint64_t tv = (tid < my_valid_pages)
                            ? qsa_pack_key_page(qsa_load_sharded_page_key_p4(score_row, tid, gp, tail_page, causal_cblocks), gp)
                            : 0ULL;
    qsa_bitonic_sort_u64_512_emit(s_a, tv, static_cast<uint32_t>(my_valid_pages), static_cast<uint32_t>(topk_num_pages), out_row, tid, warp, lane);
    return;
  }

  const bool use_smem_keys = (my_valid_pages <= smem_keys_cap);
  uint4* hv = reinterpret_cast<uint4*>(s_hist_packed);
  hv[tid] = make_uint4(0u, 0u, 0u, 0u);
  hv[tid + 512] = make_uint4(0u, 0u, 0u, 0u);
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  if (tid == 0) {
    s_b_thr = 0u; s_gt_target = 0u; s_rem = K;
    s_tie_total = 0u; s_gt_count = 0u; s_tie_written = 0u;
  }
  __syncthreads();

  uint32_t* const my_hist = s_hist_packed[warp];
  auto hist_add = [&](uint32_t bin, bool ok) {
    qsa_hist_add_packed_u16(my_hist, bin, ok, lane);
  };
  auto load_key_at = [&](int32_t lp) -> uint32_t {
    const int32_t gp = qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
    return qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks);
  };

  for (int32_t base = 0; base < my_valid_pages; base += kThreads) {
    const int32_t lp = base + tid;
    const bool ok = (lp < my_valid_pages);
    const uint32_t key = ok ? load_key_at(lp) : 0u;
    if (use_smem_keys && ok) s_keys[lp] = key;
    hist_add(ok ? qsa_coarse_bin_512(key) : 0u, ok);
  }
  __syncthreads();

  qsa_hist16_find_thr_512(s_hist_packed, s_warp_tot, &s_b_thr, &s_gt_target,
                          &s_rem, &s_tie_total, K, tid, warp, lane);
  const uint32_t b_thr = s_b_thr, gt_target = s_gt_target, rem = s_rem, tie_total = s_tie_total;
  auto emit_pair = [&](uint32_t pos, int32_t lp, uint32_t key) {
    out_row[pos] = qsa_pack_key_page(key, qsa_sharded_local_to_global_page(lp, shard_rank, shard_count));
  };

  if (b_thr == 32u) {
    uint32_t eq_done = 0u;
    for (int32_t base = 0; base < my_valid_pages; base += kThreads) {
      const int32_t lp = base + tid;
      const bool ok = (lp < my_valid_pages);
      qsa_emit_zero_bin_chunk<16>(
          lp, ok ? (use_smem_keys ? s_keys[lp] : load_key_at(lp)) : 0u, ok, K,
          gt_target, rem, eq_done, &s_gt_count, s_warp_tot, warp, lane, emit_pair);
    }
    return;
  }

  if (tie_total <= kMaxTieSort || rem == tie_total) {
    const bool accept_eq = (rem == tie_total);
    for (int32_t base = 0; base < my_valid_pages; base += kThreads) {
      const int32_t lp = base + tid;
      const bool ok = (lp < my_valid_pages);
      const uint32_t key = ok ? (use_smem_keys ? s_keys[lp] : load_key_at(lp)) : 0u;
      const uint32_t bin = ok ? qsa_coarse_bin_512(key) : 0u;
      const bool is_gt = ok && (accept_eq ? (bin >= b_thr) : (bin > b_thr));
      const bool is_tie = ok && (!accept_eq) && (bin == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) {
        const uint32_t pos = qsa_warp_alloc_pos(gm, lane, &s_gt_count);
        if (pos < K) emit_pair(pos, lp, key);
      }
      const uint32_t tm = __ballot_sync(0xffffffffu, is_tie);
      if (is_tie) {
        const uint32_t tp = qsa_warp_alloc_pos(tm, lane, &s_tie_written);
        if (tp < kMaxTieSort) {
          s_tie_key[tp] = key;
          s_tie_id[tp] = qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
        }
      }
    }
    __syncthreads();
    if (!accept_eq && rem > 0u) {
      const uint32_t nt = (s_tie_written < kMaxTieSort) ? s_tie_written : kMaxTieSort;
      const uint64_t tv = (static_cast<uint32_t>(tid) < nt)
                              ? qsa_pack_key_page(s_tie_key[tid], s_tie_id[tid]) : 0ULL;
      qsa_bitonic_sort_u64_512_emit(reinterpret_cast<uint64_t*>(s_hist_packed),
                                    tv, nt, rem, out_row + gt_target, tid, warp, lane);
    }
    return;
  }

  uint32_t* s_hist = s_hist_packed[0];
  auto load_key = [&](int32_t lp) -> uint32_t {
    return use_smem_keys ? s_keys[lp] : load_key_at(lp);
  };
  (void)qsa_radix_fallback_4pass<kThreads>(
      load_key, emit_pair, my_valid_pages, K, s_hist, s_warp_tot, &s_chosen,
      &s_chosen_cnt, &s_remaining, &s_gt_count, &s_eq_written, tid, warp, lane);
}

// Compact 1-warp exact 8-pass 4-bit radix fallback for rare tie_tot > 512 or zero-bin
// plateaus (~1.8 KB SASS, zero __syncthreads, 100% deterministic ascending-gp order).
__device__ __forceinline__ void qsa_warp0_exact_fallback(
    const float* __restrict__ score_row, uint64_t* __restrict__ out_row,
    uint32_t* __restrict__ s_fhist, int32_t my_valid_pages, uint32_t K,
    int32_t tail_page, int32_t causal_cblocks, int32_t shard_rank,
    int32_t shard_count, int32_t lane) {
  uint32_t prefix = 0u, rem_k = K, out_gt = 0u;
#pragma unroll 1
  for (int shift = 28; shift >= 0; shift -= 4) {
    const uint32_t pmask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
    if (lane < 16) reinterpret_cast<volatile uint32_t*>(s_fhist)[lane] = 0u;
    __syncwarp();
#pragma unroll 1
    for (int32_t lp = lane; lp < my_valid_pages; lp += 32) {
      const int32_t gp = qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
      const uint32_t key = qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks);
      if ((key & pmask) == prefix) atomicAdd(&s_fhist[(key >> shift) & 15u], 1u);
    }
    __syncwarp();
    uint32_t ch = 0u, cc = 0u, gt_pass = 0u;
    if (lane == 0) {
      uint32_t acc = 0u;
      for (int b = 15; b >= 0; --b) {
        const uint32_t c = reinterpret_cast<volatile uint32_t*>(s_fhist)[b];
        if (acc + c >= rem_k) { ch = static_cast<uint32_t>(b); cc = c; gt_pass = acc; break; }
        acc += c;
      }
    }
    ch = __shfl_sync(0xffffffffu, ch, 0);
    cc = __shfl_sync(0xffffffffu, cc, 0);
    gt_pass = __shfl_sync(0xffffffffu, gt_pass, 0);
    const uint32_t eq_need = rem_k - gt_pass;
    const bool done_eq = (shift == 0) || (eq_need == cc);
    uint32_t eq_done = 0u;
    const uint32_t eq_base = K - eq_need;
#pragma unroll 1
    for (int32_t base = 0; base < my_valid_pages; base += 32) {
      const int32_t lp = base + lane;
      const bool ok = (lp < my_valid_pages);
      int32_t gp = 0; uint32_t key = 0u;
      if (ok) {
        gp = qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
        key = qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks);
      }
      const bool match = ok && ((key & pmask) == prefix);
      const uint32_t bv = (key >> shift) & 15u;
      const uint32_t gm = __ballot_sync(0xffffffffu, match && (bv > ch));
      if (match && (bv > ch)) {
        const uint32_t pos = out_gt + static_cast<uint32_t>(__popc(gm & ((1u << lane) - 1u)));
        if (pos < K) out_row[pos] = qsa_pack_key_page(key, gp);
      }
      out_gt += static_cast<uint32_t>(__popc(gm));
      if (done_eq && eq_done < eq_need) {
        const uint32_t em = __ballot_sync(0xffffffffu, match && (bv == ch));
        if (match && (bv == ch)) {
          const uint32_t pos = eq_done + static_cast<uint32_t>(__popc(em & ((1u << lane) - 1u)));
          if (pos < eq_need) out_row[eq_base + pos] = qsa_pack_key_page(key, gp);
        }
        eq_done += static_cast<uint32_t>(__popc(em));
      }
    }
    if (done_eq) return;
    prefix |= (ch << shift);
    rem_k = eq_need;
  }
}

constexpr int32_t kQsaLoc4MaxTok = 8;
__device__ uint32_t g_qsa_loc4_hist[kQsaLoc4MaxTok][512];
__device__ uint64_t g_qsa_loc4_ties[kQsaLoc4MaxTok][512];
__device__ uint32_t g_qsa_loc4_ctrl[kQsaLoc4MaxTok][8];

// 4-CTA x 512t sharded local top-K (32 CTAs on 80 SMs for M=8; Green-Context safe on >=16 SMs).
// Dynamic even 4-way split (<=2048 1-reg, <=4096 2-reg, >4096 loop), REG<=32, zero carveout flip.
__global__ __launch_bounds__(512, 2) void qsa_scores_to_local_topk_4cta_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ seq_lens,
    uint64_t* __restrict__ out_local_pairs, int32_t num_seqs, int32_t num_tokens,
    int32_t max_pages, int32_t local_total_cols, int32_t block_size,
    int32_t topk_num_pages, int32_t min_sparse_kv_len,
    int32_t shard_rank, int32_t shard_count) {
  constexpr uint32_t kParts = 4u;
  __shared__ uint32_t s_fhist[16], s_warp_tot[16], s_b_thr, s_rem, s_tie_tot, s_is_last;
  __shared__ __align__(16) uint64_t s_t64[512];
  __shared__ __align__(16) uint64_t s_ex[32];

  const uint32_t part = blockIdx.x;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;

  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok,
                            num_seqs, max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) return;
  if (num_valid_pages <= topk_num_pages) return;

  const int32_t full_chunks = num_valid_pages >> 3;
  const int32_t my_full_chunks = (full_chunks + shard_count - 1 - shard_rank) / shard_count;
  const int32_t my_valid_pages = (my_full_chunks << 3) +
      (((full_chunks % shard_count) == shard_rank) ? (num_valid_pages & 7) : 0);
  uint64_t* out_row = out_local_pairs + static_cast<int64_t>(tok) * topk_num_pages;
  const float* score_row = scores + static_cast<int64_t>(tok) * local_total_cols;

  if (my_valid_pages <= topk_num_pages) {
    if (part == 0u && tid < topk_num_pages) {
      if (tid < my_valid_pages) {
        const int32_t gp = qsa_sharded_local_to_global_page(tid, shard_rank, shard_count);
        out_row[tid] = qsa_pack_key_page(
            qsa_load_sharded_page_key_p4(score_row, tid, gp, tail_page, causal_cblocks), gp);
      } else {
        out_row[tid] = 0ULL;
      }
    }
    return;
  }
  if (my_valid_pages <= 256 && topk_num_pages <= 256) {
    if (part == 0u) {
      const int32_t gp = (tid < my_valid_pages) ? qsa_sharded_local_to_global_page(tid, shard_rank, shard_count) : 0;
      const uint64_t tv = (tid < my_valid_pages) ? qsa_pack_key_page(qsa_load_sharded_page_key_p4(score_row, tid, gp, tail_page, causal_cblocks), gp) : 0ULL;
      qsa_bitonic_sort_u64_512_emit(s_t64, tv, static_cast<uint32_t>(my_valid_pages), static_cast<uint32_t>(topk_num_pages), out_row, tid, warp, lane);
    }
    return;
  }
  if (topk_num_pages <= 256 &&
      (my_valid_pages <= 512 || (my_valid_pages <= 544 && (my_valid_pages - 512) <= topk_num_pages))) {
    if (part == 0u) {
      auto ld_p = [&](int32_t lp) -> uint64_t {
        if (lp >= my_valid_pages) return 0ULL;
        const int32_t gp = qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
        return qsa_pack_key_page(qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks), gp);
      };
      const uint64_t v = ld_p(tid);
      const uint64_t vex = (warp == 8 && my_valid_pages > 512) ? ld_p(512 + lane) : 0ULL;
      const uint64_t win = qsa_bitonic_top256_of_544(
          s_t64, s_ex, v, vex, static_cast<uint32_t>(my_valid_pages), topk_num_pages, tid, warp, lane);
      if (tid < topk_num_pages) out_row[tid] = win;
    }
    return;
  }

  const int32_t chunk = (my_valid_pages + 3) >> 2;
  const int32_t p_beg = static_cast<int32_t>(part) * chunk;
  const int32_t p_end = min(my_valid_pages, p_beg + chunk);
  const bool one_chunk = (chunk <= 512);
  const bool two_chunks = (!one_chunk && chunk <= 1024);

  int32_t gp0 = 0, gp1 = 0;
  uint32_t k0 = 0u, b0 = 0u, k1 = 0u, b1 = 0u;
  bool ok0 = false, ok1 = false;
  if (one_chunk || two_chunks) {
    const int32_t lp0 = p_beg + tid;
    ok0 = (lp0 < p_end);
    gp0 = ok0 ? qsa_sharded_local_to_global_page(lp0, shard_rank, shard_count) : 0;
    k0 = ok0 ? qsa_load_sharded_page_key_p4(score_row, lp0, gp0, tail_page, causal_cblocks) : 0u;
    b0 = ok0 ? qsa_coarse_bin_512(k0) : 0u;
    qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok], b0, ok0, lane);
    if (two_chunks) {
      const int32_t lp1 = p_beg + 512 + tid;
      ok1 = (lp1 < p_end);
      gp1 = ok1 ? qsa_sharded_local_to_global_page(lp1, shard_rank, shard_count) : 0;
      k1 = ok1 ? qsa_load_sharded_page_key_p4(score_row, lp1, gp1, tail_page, causal_cblocks) : 0u;
      b1 = ok1 ? qsa_coarse_bin_512(k1) : 0u;
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok], b1, ok1, lane);
    }
  } else {
    for (int32_t base = p_beg; base < p_end; base += 512) {
      const int32_t lp = base + tid;
      const bool ok = (lp < p_end);
      const int32_t gp = ok ? qsa_sharded_local_to_global_page(lp, shard_rank, shard_count) : 0;
      const uint32_t key = ok ? qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks) : 0u;
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok], ok ? qsa_coarse_bin_512(key) : 0u, ok, lane);
    }
  }
  __threadfence();
  __syncthreads();

  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t target = (qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][4]) + 1u) * kParts;
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(&g_qsa_loc4_ctrl[tok][0]) : "memory");
    if (static_cast<int32_t>((prev + 1u) - target) < 0) {
      const long long start = clock64();
      uint32_t iter = 0u, v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(v) : "l"(&g_qsa_loc4_ctrl[tok][0]) : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL)) __trap();
      } while (static_cast<int32_t>(v - target) < 0);
    }
  }
  __syncthreads();

  const uint32_t bin_id = static_cast<uint32_t>(511 - tid);
  const uint32_t my_cnt = qsa_ldcg_u32(&g_qsa_loc4_hist[tok][bin_id]);
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  uint32_t warp_base = 0u;
#pragma unroll 4
  for (int w = 0; w < 16; ++w) if (w < warp) warp_base += s_warp_tot[w];
  const uint32_t inc = warp_base + w_sum, exc = inc - my_cnt;
  if (my_cnt > 0u && exc < K && inc >= K) {
    s_b_thr = bin_id; s_rem = K - exc; s_tie_tot = my_cnt;
  } else if (tid == 511 && inc < K) {
    s_b_thr = 0u; s_rem = 0u; s_tie_tot = 0u;
  }
  __syncthreads();

  const uint32_t b_thr = s_b_thr, rem = s_rem, tie_tot = s_tie_tot;
  const bool accept_eq = (rem == tie_tot);
  const bool fast_ok = accept_eq || (b_thr != 32u && tie_tot <= 512u);

  if (fast_ok) {
    auto emit_chk = [&](uint32_t key, int32_t gp, uint32_t bin, bool ok) {
      const bool is_gt = ok && (accept_eq ? (bin >= b_thr) : (bin > b_thr));
      const bool is_eq = ok && (!accept_eq) && (bin == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) {
        const uint32_t pos = qsa_warp_alloc_pos(gm, lane, &g_qsa_loc4_ctrl[tok][1]);
        if (pos < K) out_row[pos] = qsa_pack_key_page(key, gp);
      }
      if (!accept_eq) {
        const uint32_t tm = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
          const uint32_t tp = qsa_warp_alloc_pos(tm, lane, &g_qsa_loc4_ctrl[tok][2]);
          if (tp < 512u) {
            const uint64_t packed = qsa_pack_key_page(key, gp);
            asm volatile("st.global.cg.u64 [%0], %1;"
                         :
                         : "l"(&g_qsa_loc4_ties[tok][tp]), "l"(packed)
                         : "memory");
          }
        }
      }
    };
    if (one_chunk || two_chunks) {
      emit_chk(k0, gp0, b0, ok0);
      if (two_chunks) emit_chk(k1, gp1, b1, ok1);
    } else {
      for (int32_t base = p_beg; base < p_end; base += 512) {
        const int32_t lp = base + tid;
        const bool ok = (lp < p_end);
        const int32_t gp = ok ? qsa_sharded_local_to_global_page(lp, shard_rank, shard_count) : 0;
        const uint32_t key = ok ? qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page, causal_cblocks) : 0u;
        emit_chk(key, gp, ok ? qsa_coarse_bin_512(key) : 0u, ok);
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(&g_qsa_loc4_ctrl[tok][3]) : "memory");
    s_is_last = (prev + 1u == target) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  qsa_stcg_u32(&g_qsa_loc4_hist[tok][tid], 0u);
  const uint32_t raw_nt = qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][2]);
  const uint32_t nt = (raw_nt < 512u) ? raw_nt : 512u;
  if (tid == 0) {
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][1], 0u);
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][2], 0u);
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][4],
                 qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][4]) + 1u);
  }
  if (!fast_ok) {
    if (warp == 0) {
      qsa_warp0_exact_fallback(score_row, out_row, s_fhist, my_valid_pages, K,
                               tail_page, causal_cblocks, shard_rank, shard_count, lane);
    }
    return;
  }
  if (accept_eq || rem == 0u) return;

  const uint64_t tv = (static_cast<uint32_t>(tid) < nt)
      ? static_cast<uint64_t>(__ldcg(reinterpret_cast<const unsigned long long*>(&g_qsa_loc4_ties[tok][tid]))) : 0ULL;
  qsa_bitonic_sort_u64_512_emit(s_t64, tv, nt, rem, out_row + (K - rem), tid, warp, lane);
}

// Compact 512-thread Bitonic Top-K merge for <=544 candidates (6.4 KB SASS, REG:22,
// fits inside Volta 12 KB L1I; covers TP4 Qwen4 4x129=516 with overlapped extras warp).
__global__ __launch_bounds__(512, 2) void qsa_merge_sharded_topk_544_bitonic_kernel(
    const uint64_t* __restrict__ gathered_pairs, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_topk_pages, int32_t num_seqs, int32_t num_tokens,
    int32_t max_pages, int32_t block_size, int32_t topk_num_pages,
    int32_t min_sparse_kv_len, int32_t shard_count) {
  __shared__ __align__(16) uint64_t s_a[512];
  __shared__ __align__(16) uint64_t s_ex[32];
  const int32_t tok = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;
  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok, num_seqs,
                            max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) return;
  int32_t* out_row = out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    if (tid < topk_num_pages) out_row[tid] = (tid < num_valid_pages) ? tid : -1;
    return;
  }
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t total = static_cast<uint32_t>(shard_count * topk_num_pages);
  auto ld_c = [&](uint32_t idx) -> uint64_t {
    if (idx >= total) return 0ULL;
    uint32_t r = 0u, k = idx;
    if (k >= K) { k -= K; r = 1u; }
    if (k >= K) { k -= K; r = 2u; }
    if (k >= K) { k -= K; r = 3u; }
    return __ldg(gathered_pairs + (static_cast<int64_t>(r) * num_tokens + tok) * topk_num_pages + k);
  };
  const uint64_t v = ld_c(static_cast<uint32_t>(tid));
  const uint64_t vex = (warp == 8 && total > 512u) ? ld_c(static_cast<uint32_t>(512 + lane)) : 0ULL;
  const uint64_t win = qsa_bitonic_top256_of_544(s_a, s_ex, v, vex, total, topk_num_pages, tid, warp, lane);
  if (tid < topk_num_pages)
    out_row[tid] = (win == 0ULL) ? -1 : static_cast<int32_t>(~static_cast<uint32_t>(win));
}

__global__ __launch_bounds__(256, 4) void qsa_merge_sharded_topk_pages_kernel(
    const uint64_t* __restrict__ gathered_pairs, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions, const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_topk_pages, int32_t num_seqs, int32_t num_tokens,
    int32_t max_pages, int32_t block_size, int32_t topk_num_pages,
    int32_t min_sparse_kv_len, int32_t shard_count) {
  constexpr int kThreads = 256;
  __shared__ uint32_t s_hist[512], s_warp_tot[8], s_b_thr, s_gt_target, s_rem, s_tie_total;
  __shared__ uint32_t s_chosen, s_chosen_cnt, s_out_cnt;
  const int32_t tok = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;
  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok, num_seqs,
                            max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks)) return;
  int32_t* out_row = out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    for (int32_t i = tid; i < topk_num_pages; i += kThreads) out_row[i] = (i < num_valid_pages) ? i : -1;
    return;
  }
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t total_cands = static_cast<uint32_t>(shard_count * topk_num_pages);
  auto load_cand = [&](uint32_t idx, uint64_t& v, bool& act) {
    if (idx < total_cands) {
      const uint32_t r = idx / K, k = idx - r * K;
      v = __ldg(gathered_pairs + (static_cast<int64_t>(r) * num_tokens + tok) * topk_num_pages + k);
      act = (v != 0ULL);
    } else { v = 0ULL; act = false; }
  };
  uint64_t v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
  bool a0 = false, a1 = false, a2 = false, a3 = false;
  load_cand(static_cast<uint32_t>(tid), v0, a0);
  if (total_cands > 256u) load_cand(static_cast<uint32_t>(tid) + 256u, v1, a1);
  if (total_cands > 512u) load_cand(static_cast<uint32_t>(tid) + 512u, v2, a2);
  if (total_cands > 768u) load_cand(static_cast<uint32_t>(tid) + 768u, v3, a3);

  s_hist[tid] = 0u; s_hist[tid + 256] = 0u;
  if (tid == 0) { s_b_thr = 0u; s_gt_target = 0u; s_rem = K; s_tie_total = 0u; s_out_cnt = 0u; }
  __syncthreads();
  auto coarse_add = [&](uint64_t v, bool a) {
    qsa_hist_add_u32(s_hist, a ? qsa_coarse_bin_512(static_cast<uint32_t>(v >> 32)) : 0u, a, lane);
  };
  coarse_add(v0, a0);
  if (total_cands > 256u) coarse_add(v1, a1);
  if (total_cands > 512u) coarse_add(v2, a2);
  if (total_cands > 768u) coarse_add(v3, a3);
  __syncthreads();
  qsa_find_512bin_threshold(s_hist, s_warp_tot, &s_b_thr, &s_gt_target, &s_rem, &s_tie_total, K, tid, warp, lane);
  const uint32_t b_thr = s_b_thr, rem = s_rem, tie_total = s_tie_total;
  const bool accept_eq = (rem == tie_total);
  auto coarse_filter = [&](uint64_t v, bool& a) {
    const uint32_t b = a ? qsa_coarse_bin_512(static_cast<uint32_t>(v >> 32)) : 0u;
    const bool emit = a && (accept_eq ? (b >= b_thr) : (b > b_thr));
    const uint32_t mask = __ballot_sync(0xffffffffu, emit);
    if (emit) {
      const uint32_t pos = qsa_warp_alloc_pos(mask, lane, &s_out_cnt);
      if (pos < K) out_row[pos] = static_cast<int32_t>(~static_cast<uint32_t>(v));
      a = false;
    } else if (a && b < b_thr) { a = false; }
  };
  coarse_filter(v0, a0);
  if (total_cands > 256u) coarse_filter(v1, a1);
  if (total_cands > 512u) coarse_filter(v2, a2);
  if (total_cands > 768u) coarse_filter(v3, a3);
  if (tie_total == 0u && rem == 0u) {
    __syncthreads();
    for (uint32_t i = s_out_cnt + static_cast<uint32_t>(tid); i < K; i += static_cast<uint32_t>(kThreads))
      out_row[i] = -1;
    return;
  }
  if (accept_eq || rem == 0u) return;
  const int start_shift = (b_thr == 32u) ? ((max_pages <= 256) ? 0 : ((max_pages <= 65536) ? 8 : 16))
                                         : ((b_thr >= 63u && b_thr < 463u) ? 43 : 56);
  qsa_radix_select_u64<4>(v0, a0, v1, a1, v2, a2, v3, a3, s_hist, s_warp_tot,
                          &s_chosen, &s_chosen_cnt, &s_rem, &s_out_cnt, out_row,
                          K, start_shift, tid, warp, lane);
}

}  // namespace

extern "C" {

static OnecatStatus launch_qsa_topk_pages_impl(
    const OnecatQsaTopkPagesDesc* desc, int32_t min_sparse_kv_len,
    const char* tag, OnecatStream stream) {
  if (desc == nullptr || desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->max_pages <= 0 || desc->page_size_idx <= 0 ||
      desc->block_size <= 0 || desc->topk_num_pages <= 0) {
    onecat::detail::set_last_error("onecat_attn_qsa_scores_to_topk_pages: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) return ONECAT_OK;
  if (desc->scores == nullptr || desc->token_to_seq == nullptr ||
      desc->query_positions == nullptr || desc->seq_lens == nullptr ||
      desc->out_topk_pages == nullptr) {
    onecat::detail::set_last_error("onecat_attn_qsa_scores_to_topk_pages: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, tag);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (min_sparse_kv_len > 0 && desc->num_tokens <= kTopkMaxBatchTokens &&
      desc->page_size_idx == 4 && desc->topk_num_pages <= 512 &&
      ((reinterpret_cast<uintptr_t>(desc->scores) & 15u) == 0u)) {
    int32_t parts = (desc->max_pages <= kTopkSingleCtaMaxPages)
                        ? 1 : (kTopkCtaBudget / desc->num_tokens);
    parts = (parts < 1) ? 1 : ((parts > 20) ? 20 : parts);
    const dim3 grid(static_cast<unsigned int>(parts),
                    static_cast<unsigned int>(desc->num_tokens), 1u);
    qsa_scores_to_topk_pages_multicta_kernel<<<grid, 256, 0, cu_stream>>>(
        desc->scores, desc->token_to_seq, desc->query_positions, desc->seq_lens,
        desc->out_topk_pages, desc->num_seqs, desc->num_tokens, desc->max_pages,
        desc->block_size, desc->topk_num_pages, min_sparse_kv_len);
    return onecat::detail::check_cuda(cudaGetLastError(), tag);
  }
  constexpr int32_t kSmemMaxPages = 8704;
  const int32_t smem_keys_cap = (desc->max_pages < kSmemMaxPages) ? desc->max_pages : kSmemMaxPages;
  const size_t smem_bytes = static_cast<size_t>(smem_keys_cap) * sizeof(uint32_t);
  if (smem_bytes > 16384u) {
    static std::atomic<uint32_t> s_done_main{0u};
    qsa_ensure_carveout_once(dev_id, s_done_main, qsa_scores_to_topk_pages_kernel);
  }
  qsa_scores_to_topk_pages_kernel<<<static_cast<unsigned int>(desc->num_tokens), 256, smem_bytes, cu_stream>>>(
      desc->scores, desc->token_to_seq, desc->query_positions, desc->seq_lens, desc->out_topk_pages,
      desc->num_seqs, desc->num_tokens, desc->max_pages, desc->page_size_idx, desc->block_size,
      desc->topk_num_pages, min_sparse_kv_len, smem_keys_cap);
  return onecat::detail::check_cuda(cudaGetLastError(), tag);
}

OnecatStatus onecat_attn_qsa_scores_to_topk_pages(const OnecatQsaTopkPagesDesc* desc, OnecatStream stream) {
  return launch_qsa_topk_pages_impl(desc, 0, "onecat_attn_qsa_scores_to_topk_pages", stream);
}
OnecatStatus onecat_qsa_scores_to_topk_pages_gated(const OnecatQsaTopkPagesDesc* desc, OnecatStream stream) {
  return launch_qsa_topk_pages_impl(desc, (desc != nullptr) ? desc->min_sparse_kv_len : 0, "onecat_qsa_scores_to_topk_pages_gated", stream);
}

OnecatStatus onecat_qsa_topk_pages_local_sharded(
    const OnecatQsaTopkPagesDesc* desc, void* out_local_pairs,
    int32_t shard_rank, int32_t shard_count, OnecatStream stream) {
  if (!desc || desc->num_seqs < 0 || desc->num_tokens < 0 || desc->max_pages <= 0 ||
      desc->page_size_idx != 4 || desc->block_size <= 0 || desc->topk_num_pages <= 0 ||
      desc->topk_num_pages > 512 || shard_count <= 0 || shard_rank < 0 || shard_rank >= shard_count) {
    onecat::detail::set_last_error("onecat_qsa_topk_pages_local_sharded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->scores || !desc->token_to_seq || !desc->query_positions || !desc->seq_lens || !out_local_pairs) {
    onecat::detail::set_last_error("onecat_qsa_topk_pages_local_sharded: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "onecat_qsa_topk_pages_local_sharded");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t local_col_tiles = ((desc->max_pages * 4 + 31) / 32 + shard_count - 1) / shard_count;
  const int32_t local_total_cols = local_col_tiles * 32, local_max_pages = local_col_tiles * 8;
  if (desc->num_tokens <= kQsaLoc4MaxTok) {
    const dim3 grid(4u, static_cast<unsigned int>(desc->num_tokens), 1u);
    auto* dst = static_cast<uint64_t*>(out_local_pairs);
    qsa_scores_to_local_topk_4cta_kernel<<<grid, 512, 0, cu_stream>>>(
        desc->scores, desc->token_to_seq, desc->query_positions, desc->seq_lens, dst, desc->num_seqs, desc->num_tokens,
        desc->max_pages, local_total_cols, desc->block_size, desc->topk_num_pages, desc->min_sparse_kv_len, shard_rank, shard_count);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_qsa_topk_pages_local_sharded");
  }
  constexpr int32_t kLocalSmemMaxPages = 8192;
  const int32_t smem_keys_cap = (local_max_pages < kLocalSmemMaxPages) ? local_max_pages : kLocalSmemMaxPages;
  const size_t smem_bytes = static_cast<size_t>(smem_keys_cap) * sizeof(uint32_t);
  if (smem_bytes > 0u) {
    static std::atomic<uint32_t> s_done_local{0u};
    const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
    if (bit == 0u || (s_done_local.load(std::memory_order_acquire) & bit) == 0u) {
      const cudaError_t e1 = cudaFuncSetAttribute(qsa_scores_to_local_topk_pairs_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      const cudaError_t e2 = cudaFuncSetAttribute(qsa_scores_to_local_topk_pairs_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kLocalSmemMaxPages * sizeof(uint32_t)));
      if (bit != 0u && e1 == cudaSuccess && e2 == cudaSuccess) s_done_local.fetch_or(bit, std::memory_order_release);
    }
  }
  qsa_scores_to_local_topk_pairs_kernel<<<static_cast<unsigned int>(desc->num_tokens), 512, smem_bytes, cu_stream>>>(
      desc->scores, desc->token_to_seq, desc->query_positions, desc->seq_lens, static_cast<uint64_t*>(out_local_pairs),
      desc->num_seqs, desc->num_tokens, desc->max_pages, local_total_cols, desc->block_size, desc->topk_num_pages,
      desc->min_sparse_kv_len, shard_rank, shard_count, smem_keys_cap);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_qsa_topk_pages_local_sharded");
}

OnecatStatus onecat_qsa_topk_pages_merge_sharded(
    const OnecatQsaTopkPagesDesc* desc, const void* gathered_pairs,
    int32_t shard_count, OnecatStream stream) {
  if (!desc || desc->num_seqs < 0 || desc->num_tokens < 0 || desc->max_pages <= 0 ||
      desc->block_size <= 0 || desc->topk_num_pages <= 0 || shard_count <= 0 || shard_count * desc->topk_num_pages > 1024) {
    onecat::detail::set_last_error("onecat_qsa_topk_pages_merge_sharded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) return ONECAT_OK;
  if (!gathered_pairs || !desc->token_to_seq || !desc->query_positions || !desc->seq_lens || !desc->out_topk_pages) {
    onecat::detail::set_last_error("onecat_qsa_topk_pages_merge_sharded: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, "onecat_qsa_topk_pages_merge_sharded");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->topk_num_pages <= 256 && shard_count <= 4 && shard_count * desc->topk_num_pages <= 544) {
    qsa_merge_sharded_topk_544_bitonic_kernel<<<static_cast<unsigned int>(desc->num_tokens), 512, 0, cu_stream>>>(
        static_cast<const uint64_t*>(gathered_pairs), desc->token_to_seq, desc->query_positions, desc->seq_lens,
        desc->out_topk_pages, desc->num_seqs, desc->num_tokens, desc->max_pages, desc->block_size, desc->topk_num_pages,
        desc->min_sparse_kv_len, shard_count);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_qsa_topk_pages_merge_sharded");
  }
  qsa_merge_sharded_topk_pages_kernel<<<static_cast<unsigned int>(desc->num_tokens), 256, 0, cu_stream>>>(
      static_cast<const uint64_t*>(gathered_pairs), desc->token_to_seq, desc->query_positions, desc->seq_lens,
      desc->out_topk_pages, desc->num_seqs, desc->num_tokens, desc->max_pages, desc->block_size, desc->topk_num_pages,
      desc->min_sparse_kv_len, shard_count);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_qsa_topk_pages_merge_sharded");
}

}  // extern "C"
