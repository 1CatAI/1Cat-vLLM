// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SpecDecode & GPU Sampling:
//   - onecat_apply_penalties_and_mask_fp16: in-place GPU repetition/presence/
//     frequency penalties (+ speculative prefix drafts), logit_bias, and u32
//     grammar bitmask directly on TP-sharded FP16/FP32 logits.
//   - onecat_local_topk_fp16: fast 1-2 pass SM70 FP16 (and exact 4-pass FP32)
//     local Top-K (K <= 64) + exact local logsumexp + optional draft probe.
//   - onecat_tp_merge_topk_and_sample: TP-sharded Top-K + logsumexp merge,
//     temperature/top_k/min_p/top_p filtering, Philox-4x32-10 sampling, and
//     exact full-vocab logprobs / top_logprobs.
//   - onecat_spec_rejection_sample_topk: exact GPU-fused speculative
//     verification rejection sampling (Leviathan et al. exact residual
//     resampling + bonus token, greedy-exact at temp <= 0, CUDA-Graph safe).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python / CUB headers. Zero
// getenv() lookups. Zero local/stack spills (LOCAL == 0, STACK == 0), <= 128
// regs on Volta SM70.

#include "../common/sm70_common.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

constexpr int32_t kMaxTopK = 64;
constexpr uint16_t kFp16NegInfOrd = 0x03FFu;
constexpr uint32_t kF32NegInfOrd = 0x007FFFFFu;

// ============================================================================
// Self-Contained SM70 Device Helpers (All __forceinline__, Zero Local Memory)
// ============================================================================

__device__ __forceinline__ uint16_t fp16_to_ordered_u16(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7C00u) return 0u;  // NaN < -INFINITY (0x03FF)
  if ((bits & 0x7FFFu) == 0u) bits = 0u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ float ordered_u16_to_f32(uint16_t ord) {
  if (ord == 0u) return -INFINITY;
  const uint16_t bits = (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                                        : static_cast<uint16_t>(~ord);
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  if (isnan(v)) return 0u;  // NaN < -INFINITY (0x007FFFFF)
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ord) {
  if (ord == 0u) return -INFINITY;
  const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(u);
}

__device__ __forceinline__ void hist_add_bin_coalesced(uint32_t* s_hist,
                                                       uint32_t bin,
                                                       bool active_item,
                                                       int32_t lane) {
  const uint32_t mask = __ballot_sync(__activemask(), active_item);
  if (!active_item) return;
  const uint32_t match = __match_any_sync(mask, bin);
  if (lane == (__ffs(match) - 1)) {
    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(match)));
  }
}

// Philox-4x32-10 producing two independent uniform floats strictly in (0, 1).
__device__ __forceinline__ float2 philox4x32_10_pair(uint64_t seed,
                                                     uint64_t step_offset,
                                                     uint32_t row_idx) {
  constexpr uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
  uint32_t c0 = static_cast<uint32_t>(step_offset & 0xFFFFFFFFULL);
  uint32_t c1 = static_cast<uint32_t>(step_offset >> 32);
  uint32_t c2 = row_idx, c3 = 0u;
  uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(kM0, c0), lo0 = kM0 * c0;
    const uint32_t hi1 = __umulhi(kM1, c2), lo1 = kM1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return make_float2(
      fminf((static_cast<float>(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f),
            0x1.fffffep-1f),
      fminf((static_cast<float>(c1 >> 9) + 0.5f) * (1.0f / 8388608.0f),
            0x1.fffffep-1f));
}

template <typename KeyT>
__device__ __forceinline__ bool cand_is_better(KeyT ka, int32_t ia, KeyT kb,
                                               int32_t ib) {
  const bool a_ok = (ia >= 0), b_ok = (ib >= 0);
  if (a_ok != b_ok) return a_ok;
  return a_ok && ((ka > kb) || (ka == kb && ia < ib));
}

template <>
__device__ __forceinline__ bool cand_is_better<float>(float va, int32_t ia,
                                                      float vb, int32_t ib) {
  const bool a_ok = (ia >= 0) && !isnan(va);
  const bool b_ok = (ib >= 0) && !isnan(vb);
  if (a_ok != b_ok) return a_ok;
  return a_ok && ((va > vb) || (va == vb && ia < ib));
}

// Parallel SMEM bitonic sort descending by (key, -id). Zero local memory.
template <typename KeyT>
__device__ __forceinline__ void bitonic_sort_desc(KeyT* s_key, int32_t* s_id,
                                                  uint32_t n_pow2, int32_t tid,
                                                  int32_t nthreads) {
  for (uint32_t k = 2u; k <= n_pow2; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
      for (uint32_t i = static_cast<uint32_t>(tid); i < n_pow2;
           i += static_cast<uint32_t>(nthreads)) {
        const uint32_t ixj = i ^ j;
        if (ixj > i) {
          const KeyT ka = s_key[i], kb = s_key[ixj];
          const int32_t ia = s_id[i], ib = s_id[ixj];
          const bool want_best_first = ((i & k) == 0u);
          const bool do_swap = want_best_first
                                   ? cand_is_better<KeyT>(kb, ib, ka, ia)
                                   : cand_is_better<KeyT>(ka, ia, kb, ib);
          if (do_swap) {
            s_key[i] = kb;
            s_key[ixj] = ka;
            s_id[i] = ib;
            s_id[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <bool kFp32>
__device__ __forceinline__ float load_logit_row(const void* row_ptr,
                                                int32_t idx) {
  if constexpr (kFp32) return static_cast<const float*>(row_ptr)[idx];
  return __half2float(static_cast<const __half*>(row_ptr)[idx]);
}

template <bool kFp32>
__device__ __forceinline__ void store_logit_row(void* row_ptr, int32_t idx,
                                                float val) {
  if constexpr (kFp32) {
    static_cast<float*>(row_ptr)[idx] = val;
  } else {
    static_cast<__half*>(row_ptr)[idx] = __float2half_rn(val);
  }
}

template <bool kFp32>
__device__ __forceinline__ void store_neginf_row(void* row_ptr, int32_t idx) {
  if constexpr (kFp32) {
    static_cast<float*>(row_ptr)[idx] = -INFINITY;
  } else {
    static_cast<__half*>(row_ptr)[idx] = __ushort_as_half(0xFC00u);
  }
}

__device__ __forceinline__ float apply_penalties_scalar(float v, float rep,
                                                        float pres, float freq,
                                                        int32_t out_cnt) {
  if (isnan(v) || isinf(v)) return v;
  if (rep != 1.0f && rep > 0.0f) v = (v > 0.0f) ? (v / rep) : (v * rep);
  if (out_cnt > 0) {
    v -= pres;
    v -= freq * static_cast<float>(out_cnt);
  }
  return v;
}

// Cooperative ascending tie-index collector across a kThreads-wide chunk.
template <int kWarps, uint32_t kMaxCand>
__device__ __forceinline__ void collect_chunk_ties(
    bool eq, uint32_t ord, int32_t idx, uint32_t ties_needed, int32_t tid,
    int32_t warp, int32_t lane, int32_t* s_warp_i, uint32_t* s_ties_taken,
    uint32_t* s_chunk_tot, uint32_t* s_cand_cnt, uint32_t* s_cand_key,
    int32_t* s_cand_id) {
  const uint32_t seen_before = *s_ties_taken;
  const bool active_eq = eq && (seen_before < ties_needed);
  const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active_eq);
  const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
  if (lane == 31) s_warp_i[warp] = static_cast<int32_t>(__popc(ballot));
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < kWarps; ++w) {
      const int32_t c = s_warp_i[w];
      s_warp_i[w] = acc;
      acc += c;
    }
    *s_chunk_tot = static_cast<uint32_t>(acc);
  }
  __syncthreads();
  if (active_eq) {
    const uint32_t rank =
        seen_before + static_cast<uint32_t>(s_warp_i[warp]) + lane_off;
    if (rank < ties_needed) {
      const uint32_t pos = atomicAdd(s_cand_cnt, 1u);
      if (pos < kMaxCand) {
        s_cand_key[pos] = ord;
        s_cand_id[pos] = idx;
      }
    }
  }
  __syncthreads();
  if (tid == 0) *s_ties_taken = seen_before + *s_chunk_tot;
  __syncthreads();
}

// ============================================================================
// Kernel 1: In-Place Penalties + Logit Bias + Compact u32 Grammar Bitmask
// ============================================================================

template <bool kFp32>
__global__ __launch_bounds__(256, 2) void apply_penalties_and_mask_kernel(
    OnecatPenaltyMaskDesc a) {
  constexpr int kThreads = 256;
  __shared__ uint32_t s_found;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  void* row_ptr =
      kFp32 ? static_cast<void*>(static_cast<float*>(a.logits) +
                                 static_cast<int64_t>(row) * a.local_vocab_size)
            : static_cast<void*>(static_cast<__half*>(a.logits) +
                                 static_cast<int64_t>(row) * a.local_vocab_size);

  int32_t seq = row;
  if (a.row_to_seq != nullptr) {
    seq = __ldg(a.row_to_seq + row);
  } else if (a.verify_k > 1) {
    seq = row / a.verify_k;
  }
  const int32_t local_pos = (a.verify_k > 1) ? (row % a.verify_k) : 0;

  if (seq >= 0 && seq < a.num_seqs) {
    const float rep = (a.repetition_penalties != nullptr)
                          ? __ldg(a.repetition_penalties + seq)
                          : 1.0f;
    const float pres = (a.presence_penalties != nullptr)
                           ? __ldg(a.presence_penalties + seq)
                           : 0.0f;
    const float freq = (a.frequency_penalties != nullptr)
                           ? __ldg(a.frequency_penalties + seq)
                           : 0.0f;
    const bool has_pen = (rep != 1.0f) || (pres != 0.0f) || (freq != 0.0f);

    const int32_t h_beg =
        (a.hist_offsets != nullptr) ? __ldg(a.hist_offsets + seq) : 0;
    const int32_t h_end =
        (a.hist_offsets != nullptr) ? __ldg(a.hist_offsets + seq + 1) : 0;
    const int32_t* seq_drafts =
        (a.spec_draft_tokens != nullptr && a.verify_k > 1)
            ? (a.spec_draft_tokens +
               static_cast<int64_t>(seq) * a.draft_row_stride +
               a.draft_col_offset)
            : nullptr;

    if (has_pen) {
      if (a.hist_token_ids != nullptr && a.hist_token_counts != nullptr &&
          h_end > h_beg) {
        for (int32_t e = h_beg + tid; e < h_end; e += kThreads) {
          const int32_t gid = __ldg(a.hist_token_ids + e);
          const int32_t loc = gid - a.vocab_offset;
          if (loc >= 0 && loc < a.local_vocab_size) {
            int32_t cnt = __ldg(a.hist_token_counts + e);
            if (seq_drafts != nullptr && local_pos > 0) {
              for (int32_t m = 0; m < local_pos; ++m) {
                if (__ldg(seq_drafts + m) == gid) ++cnt;
              }
            }
            const float v = load_logit_row<kFp32>(row_ptr, loc);
            store_logit_row<kFp32>(
                row_ptr, loc, apply_penalties_scalar(v, rep, pres, freq, cnt));
          }
        }
      }
      __syncthreads();

      if (seq_drafts != nullptr && local_pos > 0) {
        for (int32_t m = 0; m < local_pos; ++m) {
          const int32_t d_gid = __ldg(seq_drafts + m);
          const int32_t loc = d_gid - a.vocab_offset;
          bool skip = (loc < 0 || loc >= a.local_vocab_size);
          for (int32_t prev = 0; !skip && prev < m; ++prev) {
            if (__ldg(seq_drafts + prev) == d_gid) skip = true;
          }
          if (!skip) {
            if (tid == 0) s_found = 0u;
            __syncthreads();
            if (a.hist_token_ids != nullptr && h_end > h_beg) {
              for (int32_t e = h_beg + tid; e < h_end; e += kThreads) {
                if (__ldg(a.hist_token_ids + e) == d_gid) s_found = 1u;
              }
            }
            __syncthreads();
            if (tid == 0 && s_found == 0u) {
              int32_t extra = 0;
              for (int32_t m2 = m; m2 < local_pos; ++m2) {
                if (__ldg(seq_drafts + m2) == d_gid) ++extra;
              }
              const float v = load_logit_row<kFp32>(row_ptr, loc);
              store_logit_row<kFp32>(
                  row_ptr, loc,
                  apply_penalties_scalar(v, rep, pres, freq, extra));
            }
          }
          __syncthreads();
        }
      }
    }

    if (a.bias_offsets != nullptr && a.bias_token_ids != nullptr &&
        a.bias_values != nullptr) {
      const int32_t b_beg = __ldg(a.bias_offsets + seq);
      const int32_t b_end = __ldg(a.bias_offsets + seq + 1);
      for (int32_t e = b_beg + tid; e < b_end; e += kThreads) {
        const int32_t gid = __ldg(a.bias_token_ids + e);
        const int32_t loc = gid - a.vocab_offset;
        if (loc >= 0 && loc < a.local_vocab_size) {
          const float v = load_logit_row<kFp32>(row_ptr, loc);
          const float bv = __ldg(a.bias_values + e);
          if (!isnan(v) && !isinf(v))
            store_logit_row<kFp32>(row_ptr, loc, v + bv);
        }
      }
      __syncthreads();
    }
  }

  // Compact u32 grammar bitmask applied last so disallowed tokens remain -inf.
  if (a.grammar_bitmask != nullptr && a.bitmask_words > 0) {
    const int32_t mask_row = (a.row_bitmask_indices != nullptr)
                                 ? __ldg(a.row_bitmask_indices + row)
                                 : row;
    if (mask_row >= 0) {
      const uint32_t* mask_ptr =
          a.grammar_bitmask + static_cast<int64_t>(mask_row) * a.bitmask_words;
      for (int32_t loc = tid; loc < a.local_vocab_size; loc += kThreads) {
        const int32_t gid = a.vocab_offset + loc;
        const int32_t widx = gid >> 5;
        const uint32_t word = (widx >= 0 && widx < a.bitmask_words)
                                  ? __ldg(mask_ptr + widx)
                                  : 0u;
        if (((word >> (gid & 31)) & 1u) == 0u)
          store_neginf_row<kFp32>(row_ptr, loc);
      }
    }
  }
}

// ============================================================================
// Kernel 2A & 2B: Local Top-K (K <= 64) + Exact Local LSE + Probe (FP16/FP32)
// ============================================================================

__device__ __forceinline__ void emit_local_topk_row(
    const OnecatLocalTopkDesc& a, int32_t row, int32_t tid, int32_t k_eff,
    uint32_t cand_cnt, const uint32_t* s_cand_key, const int32_t* s_cand_id,
    float local_lse, float probe_val, bool is_fp32) {
  const int32_t k = a.k;
  const int32_t pack_stride = 2 * k + 2;
  if (tid < k) {
    float val = -INFINITY;
    int32_t gid = -1;
    if (tid < k_eff && static_cast<uint32_t>(tid) < cand_cnt &&
        s_cand_id[tid] >= 0) {
      val = is_fp32 ? ordered_u32_to_f32(s_cand_key[tid])
                    : ordered_u16_to_f32(static_cast<uint16_t>(s_cand_key[tid]));
      gid = a.vocab_offset + s_cand_id[tid];
    }
    if (a.out_topk_vals != nullptr)
      a.out_topk_vals[static_cast<int64_t>(row) * k + tid] = val;
    if (a.out_topk_ids != nullptr)
      a.out_topk_ids[static_cast<int64_t>(row) * k + tid] = gid;
    if (a.out_packed != nullptr) {
      uint32_t* prow = a.out_packed + static_cast<int64_t>(row) * pack_stride;
      prow[tid] = __float_as_uint(val);
      prow[k + tid] = static_cast<uint32_t>(gid);
    }
  }
  if (tid == 0) {
    if (a.out_local_lse != nullptr) a.out_local_lse[row] = local_lse;
    if (a.out_probe_vals != nullptr) a.out_probe_vals[row] = probe_val;
    if (a.out_packed != nullptr) {
      uint32_t* prow = a.out_packed + static_cast<int64_t>(row) * pack_stride;
      prow[2 * k] = __float_as_uint(local_lse);
      prow[2 * k + 1] = __float_as_uint(probe_val);
    }
  }
}

__device__ __forceinline__ void fp16_pass1_elem(uint16_t bits, uint32_t* s_hist,
                                                float& local_max,
                                                int32_t& local_valid,
                                                int32_t lane) {
  const uint16_t ord = fp16_to_ordered_u16(bits);
  const bool valid = (ord > kFp16NegInfOrd);
  if (valid) {
    local_max = fmaxf(local_max, __half2float(__ushort_as_half(bits)));
    local_valid = 1;
  }
  hist_add_bin_coalesced(s_hist, static_cast<uint32_t>(ord >> 8), valid, lane);
}

__device__ __forceinline__ void fp16_pass2_elem(
    uint16_t bits, int32_t idx, uint32_t hi_cut, bool fast_path, bool calc_lse,
    float max_val, float inv_t, uint32_t* s_hist, uint32_t* s_cand_key,
    int32_t* s_cand_id, uint32_t* s_cand_cnt, float& local_sumexp,
    int32_t lane) {
  const uint16_t ord = fp16_to_ordered_u16(bits);
  const bool valid = (ord > kFp16NegInfOrd);
  if (valid && calc_lse) {
    local_sumexp += expf((__half2float(__ushort_as_half(bits)) - max_val) * inv_t);
  }
  const uint32_t hi = static_cast<uint32_t>(ord >> 8);
  if (valid && (fast_path ? (hi >= hi_cut) : (hi > hi_cut))) {
    const uint32_t pos = atomicAdd(s_cand_cnt, 1u);
    if (pos < 512u) {
      s_cand_key[pos] = static_cast<uint32_t>(ord);
      s_cand_id[pos] = idx;
    }
  }
  if (!fast_path) {
    hist_add_bin_coalesced(s_hist, static_cast<uint32_t>(ord & 0xFFu),
                           valid && (hi == hi_cut), lane);
  }
}

__global__ __launch_bounds__(512, 1) void local_topk_fp16_kernel(
    OnecatLocalTopkDesc a) {
  constexpr int kThreads = 512, kWarps = kThreads / 32;
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_cand_key[512];
  __shared__ int32_t s_cand_id[512];
  __shared__ float s_warp_f[kWarps];
  __shared__ int32_t s_warp_i[kWarps];
  __shared__ uint32_t s_state[8];
  __shared__ float s_fstate[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const __half* row_ptr = static_cast<const __half*>(a.logits) +
                          static_cast<int64_t>(row) * a.local_vocab_size;
  const int32_t seq = (a.rows_per_seq > 1) ? (row / a.rows_per_seq) : row;
  const float raw_temp =
      (a.temperatures != nullptr) ? __ldg(a.temperatures + seq) : 1.0f;
  const float inv_t = (raw_temp > 0.0f) ? (1.0f / raw_temp) : 1.0f;
  const bool need_lse =
      (a.out_local_lse != nullptr) || (a.out_packed != nullptr);

  if (tid < 256) s_hist[tid] = 0u;
  if (tid == 0) {
    float pval = -INFINITY;
    if (a.probe_token_ids != nullptr) {
      const int32_t loc = __ldg(a.probe_token_ids + row) - a.vocab_offset;
      if (loc >= 0 && loc < a.local_vocab_size) {
        const float pv = __half2float(__ldg(row_ptr + loc));
        if (!isnan(pv)) pval = pv;
      }
    }
    s_fstate[2] = pval;
  }
  __syncthreads();

  float local_max = -FLT_MAX;
  int32_t local_valid = 0;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  const int32_t vec_n = aligned16 ? (a.local_vocab_size >> 3) : 0;
  if (vec_n > 0) {
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const uint4 r = __ldg(vptr + i);
      fp16_pass1_elem(r.x & 0xFFFFu, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.x >> 16, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.y & 0xFFFFu, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.y >> 16, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.z & 0xFFFFu, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.z >> 16, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.w & 0xFFFFu, s_hist, local_max, local_valid, lane);
      fp16_pass1_elem(r.w >> 16, s_hist, local_max, local_valid, lane);
    }
  }
  for (int32_t i = (vec_n << 3) + tid; i < a.local_vocab_size; i += kThreads) {
    fp16_pass1_elem(__half_as_ushort(__ldg(row_ptr + i)), s_hist, local_max,
                    local_valid, lane);
  }

  local_max = warp_reduce_max(local_max);
  local_valid = (__ballot_sync(0xFFFFFFFFu, local_valid != 0) != 0u) ? 1 : 0;
  if (lane == 0) {
    s_warp_f[warp] = local_max;
    s_warp_i[warp] = local_valid;
  }
  __syncthreads();

  if (tid == 0) {
    float m = -FLT_MAX;
    uint32_t any_v = 0u, tot_fin = 0u;
    for (int w = 0; w < kWarps; ++w) {
      if (s_warp_i[w] != 0) {
        m = fmaxf(m, s_warp_f[w]);
        any_v = 1u;
      }
    }
    for (int b = 0; b < 256; ++b) tot_fin += s_hist[b];
    const uint32_t k_eff =
        (tot_fin < static_cast<uint32_t>(a.k)) ? tot_fin : static_cast<uint32_t>(a.k);
    uint32_t hi_cut = 0u, gt_hi = 0u, eq_hi = 0u;
    if (k_eff > 0u) {
      uint32_t running = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (running + c >= k_eff) {
          hi_cut = static_cast<uint32_t>(b);
          gt_hi = running;
          eq_hi = c;
          break;
        }
        running += c;
      }
    }
    s_fstate[0] = m;
    s_state[0] = any_v;
    s_state[1] = k_eff;
    s_state[2] = hi_cut;
    s_state[3] = gt_hi;
    s_state[4] = eq_hi;
    s_state[5] = 0u;
  }
  __syncthreads();

  const uint32_t k_eff = s_state[1];
  if (s_state[0] == 0u || k_eff == 0u) {
    emit_local_topk_row(a, row, tid, 0, 0u, s_cand_key, s_cand_id, -INFINITY,
                        s_fstate[2], false);
    return;
  }

  const float max_val = s_fstate[0];
  const uint32_t hi_cut = s_state[2], gt_hi = s_state[3], eq_hi = s_state[4];
  const bool fast_path = (gt_hi + eq_hi <= 512u);
  const bool calc_lse = need_lse && isfinite(max_val);
  if (!fast_path && tid < 256) s_hist[tid] = 0u;
  __syncthreads();

  float local_sumexp = 0.0f;
  if (vec_n > 0) {
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const uint4 r = __ldg(vptr + i);
      const int32_t base = i << 3;
      fp16_pass2_elem(r.x & 0xFFFFu, base + 0, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.x >> 16, base + 1, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.y & 0xFFFFu, base + 2, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.y >> 16, base + 3, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.z & 0xFFFFu, base + 4, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.z >> 16, base + 5, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.w & 0xFFFFu, base + 6, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
      fp16_pass2_elem(r.w >> 16, base + 7, hi_cut, fast_path, calc_lse,
                      max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                      &s_state[5], local_sumexp, lane);
    }
  }
  for (int32_t i = (vec_n << 3) + tid; i < a.local_vocab_size; i += kThreads) {
    fp16_pass2_elem(__half_as_ushort(__ldg(row_ptr + i)), i, hi_cut, fast_path,
                    calc_lse, max_val, inv_t, s_hist, s_cand_key, s_cand_id,
                    &s_state[5], local_sumexp, lane);
  }

  local_sumexp = warp_reduce_sum(local_sumexp);
  if (lane == 0) s_warp_f[warp] = local_sumexp;
  __syncthreads();

  if (tid == 0) {
    float lse = -INFINITY;
    if (need_lse) {
      if (isinf(max_val)) {
        lse = (max_val > 0.0f) ? INFINITY : -INFINITY;
      } else {
        float tot = 0.0f;
        for (int w = 0; w < kWarps; ++w) tot += s_warp_f[w];
        lse = max_val * inv_t + logf(fmaxf(tot, 1e-38f));
      }
    }
    s_fstate[1] = lse;
    if (!fast_path) {
      const uint32_t need_hi = k_eff - gt_hi;
      uint32_t running = 0u, lo_cut = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (running + c >= need_hi) {
          lo_cut = static_cast<uint32_t>(b);
          break;
        }
        running += c;
      }
      s_state[6] = (hi_cut << 8) | lo_cut;
      s_state[7] = need_hi - running;
      s_state[4] = 0u;
    }
  }
  __syncthreads();

  if (!fast_path) {
    const uint32_t exact_cut = s_state[6], ties_needed = s_state[7];
    for (int32_t base = 0; base < a.local_vocab_size; base += kThreads) {
      const int32_t idx = base + tid;
      uint16_t ord = 0u;
      if (idx < a.local_vocab_size) {
        ord = fp16_to_ordered_u16(__half_as_ushort(__ldg(row_ptr + idx)));
        if (ord > kFp16NegInfOrd && (ord >> 8) == hi_cut && ord > exact_cut) {
          const uint32_t pos = atomicAdd(&s_state[5], 1u);
          if (pos < 512u) {
            s_cand_key[pos] = static_cast<uint32_t>(ord);
            s_cand_id[pos] = idx;
          }
        }
      }
      collect_chunk_ties<kWarps, 512u>(
          (idx < a.local_vocab_size) && (ord == exact_cut),
          static_cast<uint32_t>(ord), idx, ties_needed, tid, warp, lane,
          s_warp_i, &s_state[4], &s_state[3], &s_state[5], s_cand_key,
          s_cand_id);
    }
  }

  const uint32_t cand_cnt = (s_state[5] < 512u) ? s_state[5] : 512u;
  uint32_t n_pow2 = 1u;
  while (n_pow2 < cand_cnt) n_pow2 <<= 1;
  for (uint32_t i = cand_cnt + static_cast<uint32_t>(tid); i < n_pow2;
       i += static_cast<uint32_t>(kThreads)) {
    s_cand_key[i] = 0u;
    s_cand_id[i] = -1;
  }
  __syncthreads();

  bitonic_sort_desc<uint32_t>(s_cand_key, s_cand_id, n_pow2, tid, kThreads);
  emit_local_topk_row(a, row, tid, static_cast<int32_t>(k_eff), cand_cnt,
                      s_cand_key, s_cand_id, s_fstate[1], s_fstate[2], false);
}

__global__ __launch_bounds__(256, 2) void local_topk_f32_kernel(
    OnecatLocalTopkDesc a) {
  constexpr int kThreads = 256, kWarps = kThreads / 32;
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_cand_key[64];
  __shared__ int32_t s_cand_id[64];
  __shared__ float s_warp_f[kWarps];
  __shared__ int32_t s_warp_i[kWarps];
  __shared__ uint32_t s_state[8];
  __shared__ float s_fstate[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const float* row_ptr = static_cast<const float*>(a.logits) +
                         static_cast<int64_t>(row) * a.local_vocab_size;
  const int32_t seq = (a.rows_per_seq > 1) ? (row / a.rows_per_seq) : row;
  const float raw_temp =
      (a.temperatures != nullptr) ? __ldg(a.temperatures + seq) : 1.0f;
  const float inv_t = (raw_temp > 0.0f) ? (1.0f / raw_temp) : 1.0f;
  const bool need_lse =
      (a.out_local_lse != nullptr) || (a.out_packed != nullptr);

  if (tid == 0) {
    float pval = -INFINITY;
    if (a.probe_token_ids != nullptr) {
      const int32_t loc = __ldg(a.probe_token_ids + row) - a.vocab_offset;
      if (loc >= 0 && loc < a.local_vocab_size) {
        const float pv = __ldg(row_ptr + loc);
        if (!isnan(pv)) pval = pv;
      }
    }
    s_fstate[2] = pval;
  }

  float local_max = -FLT_MAX;
  int32_t local_fin = 0;
  for (int32_t i = tid; i < a.local_vocab_size; i += kThreads) {
    const float v = __ldg(row_ptr + i);
    if (f32_to_ordered_u32(v) > kF32NegInfOrd) {
      local_max = fmaxf(local_max, v);
      ++local_fin;
    }
  }
  local_max = warp_reduce_max(local_max);
  int32_t w_fin = local_fin;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1)
    w_fin += __shfl_xor_sync(0xFFFFFFFFu, w_fin, m);
  if (lane == 0) {
    s_warp_f[warp] = local_max;
    s_warp_i[warp] = w_fin;
  }
  __syncthreads();

  if (tid == 0) {
    float m = -FLT_MAX;
    int32_t tot_fin = 0;
    for (int w = 0; w < kWarps; ++w) {
      if (s_warp_i[w] > 0) {
        m = fmaxf(m, s_warp_f[w]);
        tot_fin += s_warp_i[w];
      }
    }
    s_fstate[0] = m;
    s_state[1] = static_cast<uint32_t>(tot_fin < a.k ? tot_fin : a.k);
    s_state[5] = 0u;
  }
  __syncthreads();

  const uint32_t k_eff = s_state[1];
  if (k_eff == 0u) {
    emit_local_topk_row(a, row, tid, 0, 0u, s_cand_key, s_cand_id, -INFINITY,
                        s_fstate[2], true);
    return;
  }

  const float max_val = s_fstate[0];
  float local_sumexp = 0.0f;
  if (need_lse && isfinite(max_val)) {
    for (int32_t i = tid; i < a.local_vocab_size; i += kThreads) {
      const float v = __ldg(row_ptr + i);
      if (f32_to_ordered_u32(v) > kF32NegInfOrd) {
        local_sumexp += expf((v - max_val) * inv_t);
      }
    }
  }
  local_sumexp = warp_reduce_sum(local_sumexp);
  if (lane == 0) s_warp_f[warp] = local_sumexp;
  __syncthreads();
  if (tid == 0) {
    float lse = -INFINITY;
    if (need_lse) {
      if (isinf(max_val)) {
        lse = (max_val > 0.0f) ? INFINITY : -INFINITY;
      } else {
        float tot = 0.0f;
        for (int w = 0; w < kWarps; ++w) tot += s_warp_f[w];
        lse = max_val * inv_t + logf(fmaxf(tot, 1e-38f));
      }
    }
    s_fstate[1] = lse;
  }
  __syncthreads();

  uint32_t prefix = 0u, prefix_mask = 0u, rem = k_eff;
  for (int32_t shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t i = tid; i < a.local_vocab_size; i += kThreads) {
      const uint32_t ord = f32_to_ordered_u32(__ldg(row_ptr + i));
      const bool ok =
          (ord > kF32NegInfOrd) && ((ord & prefix_mask) == prefix);
      hist_add_bin_coalesced(s_hist, (ord >> shift) & 0xFFu, ok, lane);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t running = 0u, chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (running + c >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        running += c;
      }
      s_state[2] = chosen;
      s_state[3] = rem - running;
    }
    __syncthreads();
    prefix |= (s_state[2] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[3];
  }

  const uint32_t k_pivot = prefix, ties_needed = rem;
  if (tid == 0) s_state[4] = 0u;
  __syncthreads();

  for (int32_t base = 0; base < a.local_vocab_size; base += kThreads) {
    const int32_t idx = base + tid;
    uint32_t ord = 0u;
    if (idx < a.local_vocab_size) {
      ord = f32_to_ordered_u32(__ldg(row_ptr + idx));
      if (ord > k_pivot) {
        const uint32_t pos = atomicAdd(&s_state[5], 1u);
        if (pos < 64u) {
          s_cand_key[pos] = ord;
          s_cand_id[pos] = idx;
        }
      }
    }
    collect_chunk_ties<kWarps, 64u>(
        (idx < a.local_vocab_size) && (ord == k_pivot), ord, idx, ties_needed,
        tid, warp, lane, s_warp_i, &s_state[4], &s_state[6], &s_state[5],
        s_cand_key, s_cand_id);
  }

  const uint32_t cand_cnt = (s_state[5] < 64u) ? s_state[5] : 64u;
  for (uint32_t i = cand_cnt + static_cast<uint32_t>(tid); i < 64u;
       i += static_cast<uint32_t>(kThreads)) {
    s_cand_key[i] = 0u;
    s_cand_id[i] = -1;
  }
  __syncthreads();

  bitonic_sort_desc<uint32_t>(s_cand_key, s_cand_id, 64u, tid, kThreads);
  emit_local_topk_row(a, row, tid, static_cast<int32_t>(k_eff), cand_cnt,
                      s_cand_key, s_cand_id, s_fstate[1], s_fstate[2], true);
}

// ============================================================================
// Shared SMEM Helpers for TP Merge + Filtered Distribution
// ============================================================================

__device__ __forceinline__ void warp_bitonic_merge32_f32(
    float& v, int32_t& id, bool want_desc, int32_t lane, int32_t start_j) {
#pragma unroll
  for (int32_t j = start_j; j > 0; j >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, j);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
    const bool upper = ((lane & j) != 0);
    const bool pick_better = (upper != want_desc);
    const bool swap = pick_better ? cand_is_better<float>(ov, oi, v, id)
                                  : cand_is_better<float>(v, id, ov, oi);
    if (swap) { v = ov; id = oi; }
  }
}

__device__ __forceinline__ void tp_merge_row_topk_smem(
    const uint32_t* gathered_packed, const float* gathered_vals,
    const int32_t* gathered_ids, const float* gathered_lse,
    const float* gathered_probe, int32_t tp_size, int32_t total_rows,
    int32_t row, int32_t k, int32_t tid, float* s_val, int32_t* s_id,
    float* s_lse_out, float* s_probe_out, bool* s_has_lse_out) {
  constexpr int kThreads = 128;
  const int32_t pack_stride = 2 * k + 2;
  const bool pair_packed =
      (gathered_packed == nullptr) && (tp_size > 1) &&
      (gathered_ids ==
       reinterpret_cast<const int32_t*>(gathered_vals +
                                        static_cast<int64_t>(total_rows) * k));
  const int64_t rank_stride =
      static_cast<int64_t>(total_rows) * k * (pair_packed ? 2 : 1);

  auto load_rs = [&](int32_t r, int32_t slot, float& vo, int32_t& io) {
    if (slot >= k) { vo = -INFINITY; io = -1; return; }
    if (gathered_packed != nullptr) {
      const uint32_t* prow = gathered_packed + (static_cast<int64_t>(r) * total_rows + row) * pack_stride;
      vo = __uint_as_float(__ldg(prow + slot));
      io = static_cast<int32_t>(__ldg(prow + k + slot));
    } else {
      const int64_t base = static_cast<int64_t>(r) * rank_stride + static_cast<int64_t>(row) * k + slot;
      vo = __ldg(gathered_vals + base);
      io = __ldg(gathered_ids + base);
    }
  };
  if (tp_size * k <= 128) {
    const int32_t total_items = tp_size * k;
    float v = -INFINITY;
    int32_t id = -1;
    if (tid < total_items) {
      const int32_t r = tid / k;
      load_rs(r, tid - r * k, v, id);
    }
    const int32_t warp = tid >> 5, lane = tid & 31;
    const bool w_desc = ((warp & 1) == 0);
#pragma unroll
    for (int32_t sz = 2; sz <= 32; sz <<= 1) {
      warp_bitonic_merge32_f32(v, id, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
    }
    s_val[tid] = v; s_id[tid] = id;
    __syncthreads();
    for (int32_t kb = 64; kb <= 128; kb <<= 1) {
      if (total_items <= (kb >> 1)) break;
      const bool want_desc = (kb == 128) || ((tid & kb) == 0);
      for (int32_t j = kb >> 1; j >= 32; j >>= 1) {
        const int32_t ixj = tid ^ j;
        const float ov = s_val[ixj]; const int32_t oi = s_id[ixj];
        const bool pick_better = (((tid & j) != 0) != want_desc);
        if (pick_better ? cand_is_better<float>(ov, oi, v, id) : cand_is_better<float>(v, id, ov, oi)) {
          v = ov; id = oi;
        }
        if (j > 32) { __syncthreads(); s_val[tid] = v; s_id[tid] = id; __syncthreads(); }
      }
      warp_bitonic_merge32_f32(v, id, want_desc, lane, 16);
      __syncthreads(); s_val[tid] = v; s_id[tid] = id; __syncthreads();
    }
  } else {
    float v0 = -INFINITY; int32_t i0 = -1;
    load_rs(0, tid, v0, i0);
    s_val[tid] = v0; s_id[tid] = i0;
    __syncthreads();
    for (int32_t r = 1; r < tp_size; ++r) {
      if (tid >= 64) { load_rs(r, tid - 64, v0, i0); s_val[tid] = v0; s_id[tid] = i0; }
      __syncthreads();
      bitonic_sort_desc<float>(s_val, s_id, 128u, tid, kThreads);
    }
  }

  if (tid == 0) {
    const bool has_lse =
        (gathered_packed != nullptr) || (gathered_lse != nullptr);
    *s_has_lse_out = has_lse;
    float global_lse = -INFINITY;
    if (has_lse) {
      float max_lse = -INFINITY;
      for (int32_t r = 0; r < tp_size; ++r) {
        const int64_t r_row = static_cast<int64_t>(r) * total_rows + row;
        const float lv =
            (gathered_packed != nullptr)
                ? __uint_as_float(
                      __ldg(gathered_packed + r_row * pack_stride + 2 * k))
                : __ldg(gathered_lse + r_row);
        if (!isnan(lv) && lv > max_lse) max_lse = lv;
      }
      if (isfinite(max_lse)) {
        float acc = 0.0f;
        for (int32_t r = 0; r < tp_size; ++r) {
          const int64_t r_row = static_cast<int64_t>(r) * total_rows + row;
          const float lv =
              (gathered_packed != nullptr)
                  ? __uint_as_float(
                        __ldg(gathered_packed + r_row * pack_stride + 2 * k))
                  : __ldg(gathered_lse + r_row);
          if (isfinite(lv)) acc += expf(lv - max_lse);
        }
        global_lse = max_lse + logf(fmaxf(acc, 1e-38f));
      } else {
        global_lse = max_lse;
      }
    }
    *s_lse_out = global_lse;

    float best_probe = -INFINITY;
    if (gathered_packed != nullptr || gathered_probe != nullptr) {
      for (int32_t r = 0; r < tp_size; ++r) {
        const int64_t r_row = static_cast<int64_t>(r) * total_rows + row;
        const float pv =
            (gathered_packed != nullptr)
                ? __uint_as_float(
                      __ldg(gathered_packed + r_row * pack_stride + 2 * k + 1))
                : __ldg(gathered_probe + r_row);
        if (!isnan(pv) && pv > best_probe) best_probe = pv;
      }
    }
    *s_probe_out = best_probe;
  }
  __syncthreads();
}

__device__ __forceinline__ void compute_filtered_probs_t0(
    const float* s_val, const int32_t* s_id, float* s_prob, int32_t k,
    float temp, float top_p, int32_t top_k_req, float min_p, float global_lse,
    bool has_lse, float& out_lse_eff, int32_t& out_n_valid, int32_t& out_kept,
    const float* pre_exp = nullptr, bool need_lse = true) {
  int32_t n_valid = 0;
  for (int32_t i = 0; i < k; ++i) {
    s_prob[i] = 0.0f;
    if (s_id[i] >= 0 && isfinite(s_val[i])) {
      ++n_valid;
    } else {
      break;
    }
  }
  out_n_valid = n_valid;
  if (n_valid == 0) {
    out_lse_eff = -INFINITY;
    out_kept = 0;
    return;
  }

  const float max_v = s_val[0];
  const int32_t eff_k = (top_k_req > 0 && top_k_req < k) ? top_k_req : k;
  const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

  if (has_lse && isfinite(global_lse)) {
    out_lse_eff = global_lse;
  } else if (need_lse) {
    float sum_all = 0.0f;
    for (int32_t i = 0; i < n_valid; ++i)
      sum_all += expf((s_val[i] - max_v) * inv_t);
    out_lse_eff = max_v * inv_t + logf(fmaxf(sum_all, 1e-38f));
  } else {
    out_lse_eff = -INFINITY;
  }

  if (temp <= 0.0f || eff_k == 1) {
    s_prob[0] = 1.0f;
    out_kept = 1;
    return;
  }

  const int32_t n_cand = (eff_k < n_valid) ? eff_k : n_valid;
  float sum_w = 0.0f;
  for (int32_t i = 0; i < n_cand; ++i) {
    float w = (pre_exp != nullptr) ? pre_exp[i]
                                   : expf((s_val[i] - max_v) * inv_t);
    if (min_p > 0.0f && i > 0 && w < min_p) w = 0.0f;
    s_prob[i] = w;
    sum_w += w;
  }

  if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
    const bool use_full_basis =
        (top_k_req <= 0) && (min_p <= 0.0f) && has_lse && isfinite(global_lse);
    const float inv_sum_w = 1.0f / sum_w;
    float cum = 0.0f;
    for (int32_t i = 0; i < n_cand; ++i) {
      if (s_prob[i] <= 0.0f) continue;
      // The dense radix selector keeps every top-k candidate tied at the
      // nucleus pivot. Cutting through an FP16 tie changes the distribution.
      const bool keep = (i == 0) || (cum < top_p) ||
                        (s_val[i] == s_val[i - 1] && s_prob[i - 1] > 0.0f);
      cum += use_full_basis ? expf(s_val[i] * inv_t - global_lse)
                            : (s_prob[i] * inv_sum_w);
      if (!keep) s_prob[i] = 0.0f;
    }
  }

  float filt_sum = 0.0f;
  int32_t kept = 0;
  for (int32_t i = 0; i < n_cand; ++i) {
    if (s_prob[i] > 0.0f) {
      filt_sum += s_prob[i];
      kept = i + 1;
    }
  }
  if (filt_sum <= 0.0f || kept == 0) {
    s_prob[0] = 1.0f;
    out_kept = 1;
    return;
  }
  const float inv_filt = 1.0f / filt_sum;
  for (int32_t i = 0; i < kept; ++i) s_prob[i] *= inv_filt;
  out_kept = kept;
}

__device__ __forceinline__ int32_t sample_categorical_t0(const float* probs,
                                                         int32_t count,
                                                         float u) {
  float acc = 0.0f;
  int32_t last_pos = 0;
  for (int32_t i = 0; i < count; ++i) {
    const float p = probs[i];
    if (p > 0.0f) {
      last_pos = i;
      acc += p;
      if (acc >= u) return i;
    }
  }
  return last_pos;
}

// ============================================================================
// Kernel 3: TP Merge Top-K + Standard Sampling + Exact Full-Vocab Logprobs
// ============================================================================

__global__ __launch_bounds__(128, 4) void tp_merge_topk_and_sample_kernel(
    OnecatTpMergeSampleDesc a) {
  __shared__ float s_val[128];
  __shared__ int32_t s_id[128];
  __shared__ float s_prob[64];
  __shared__ float s_exp[64];
  __shared__ int32_t s_by_id[kMaxTopK];
  __shared__ float s_lse, s_probe;
  __shared__ bool s_has_lse;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  tp_merge_row_topk_smem(a.gathered_packed, a.gathered_vals, a.gathered_ids,
                         a.gathered_lse, nullptr, a.tp_size, a.num_rows, row,
                         a.k, tid, s_val, s_id, &s_lse, &s_probe, &s_has_lse);

  if (tid < a.k) {
    if (a.out_merged_vals != nullptr)
      a.out_merged_vals[static_cast<int64_t>(row) * a.k + tid] = s_val[tid];
    if (a.out_merged_ids != nullptr)
      a.out_merged_ids[static_cast<int64_t>(row) * a.k + tid] = s_id[tid];
  }

  const float temp =
      (a.temperatures != nullptr) ? __ldg(a.temperatures + row) : 0.0f;
  const int32_t top_k = (a.top_ks != nullptr) ? __ldg(a.top_ks + row) : 0;
  const int32_t limit = (top_k > 0 && top_k < a.k) ? top_k : a.k;
  // Filtering and top logprobs use descending score order. For the draw,
  // traverse the CDF in token ID order just like the full-vocabulary kernel.
  // Compute exact `expf((s_val[i] - max_v) * inv_t)` in parallel across `tid < limit`
  // so thread 0 never serializes 32+ IEEE `expf` evaluations!
  if (temp > 0.0f && limit > 1) {
    if (tid < limit) {
      const float max_v = s_val[0];
      const float inv_t = 1.0f / temp;
      s_exp[tid] = (s_id[tid] >= 0 && isfinite(s_val[tid]))
                       ? expf((s_val[tid] - max_v) * inv_t)
                       : 0.0f;
      const int32_t id = s_id[tid];
      int32_t rank = 0;
      for (int32_t i = 0; i < limit; ++i) {
        rank += s_id[i] < id || (s_id[i] == id && i < tid);
      }
      s_by_id[rank] = tid;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float top_p = (a.top_ps != nullptr) ? __ldg(a.top_ps + row) : 1.0f;
    const float min_p = (a.min_ps != nullptr) ? __ldg(a.min_ps + row) : 0.0f;
    const bool need_lse =
        (a.out_global_lse != nullptr) ||
        (a.out_token_logprobs != nullptr) ||
        (a.top_logprobs_n > 0 && a.out_top_logprob_vals != nullptr);
    const float* pre_exp = (temp > 0.0f && limit > 1) ? s_exp : nullptr;

    float lse_eff = -INFINITY;
    int32_t n_valid = 0, kept = 0;
    compute_filtered_probs_t0(s_val, s_id, s_prob, a.k, temp, top_p, top_k,
                              min_p, s_lse, s_has_lse, lse_eff, n_valid, kept,
                              pre_exp, need_lse);
    if (a.out_global_lse != nullptr) a.out_global_lse[row] = lse_eff;

    const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
    if (a.top_logprobs_n > 0 && a.out_top_logprob_vals != nullptr &&
        a.out_top_logprob_ids != nullptr) {
      const int64_t base = static_cast<int64_t>(row) * a.top_logprobs_n;
      for (int32_t i = 0; i < a.top_logprobs_n; ++i) {
        if (i < n_valid && isfinite(lse_eff)) {
          a.out_top_logprob_vals[base + i] = s_val[i] * inv_t - lse_eff;
          a.out_top_logprob_ids[base + i] = s_id[i];
        } else {
          a.out_top_logprob_vals[base + i] = -INFINITY;
          a.out_top_logprob_ids[base + i] = -1;
        }
      }
    }

    if (n_valid == 0 || kept == 0) {
      a.out_token_ids[row] = (s_id[0] >= 0) ? s_id[0] : 0;
      if (a.out_token_logprobs != nullptr) a.out_token_logprobs[row] = -INFINITY;
      return;
    }

    int32_t chosen_idx = 0;
    if (kept > 1) {
      const uint64_t row_seed =
          (a.seeds != nullptr) ? __ldg(a.seeds + row) : a.seed;
      const uint32_t rng_idx =
          (a.seeds != nullptr) ? 0u : static_cast<uint32_t>(row);
      const float2 u = philox4x32_10_pair(row_seed, a.step_offset, rng_idx);
      float cdf = 0.0f;
      for (int32_t i = 0; i < limit; ++i) {
        const int32_t idx = s_by_id[i];
        if (idx >= kept || s_prob[idx] <= 0.0f) continue;
        chosen_idx = idx;
        cdf += s_prob[idx];
        if (cdf >= u.x) break;
      }
    }
    a.out_token_ids[row] = s_id[chosen_idx];
    if (a.out_token_logprobs != nullptr) {
      a.out_token_logprobs[row] =
          isfinite(lse_eff) ? (s_val[chosen_idx] * inv_t - lse_eff) : -INFINITY;
    }
  }
}

// ============================================================================
// Kernel 4: GPU-Fused Speculative Verification Rejection Sampling (Sparse TopK)
// ============================================================================

__global__ __launch_bounds__(128, 4) void spec_rejection_sample_topk_kernel(
    OnecatSpecRejectionTopkDesc a) {
  __shared__ float s_val[128];
  __shared__ int32_t s_id[128];
  __shared__ float s_prob[64];
  __shared__ float s_lse, s_probe;
  __shared__ bool s_has_lse;
  __shared__ int32_t s_stop;

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total_rows = a.num_seqs * a.verify_k;

  const float temp =
      (a.temperatures != nullptr) ? __ldg(a.temperatures + seq) : 0.0f;
  const float top_p = (a.top_ps != nullptr) ? __ldg(a.top_ps + seq) : 1.0f;
  const int32_t top_k = (a.top_ks != nullptr) ? __ldg(a.top_ks + seq) : 0;
  const float min_p = (a.min_ps != nullptr) ? __ldg(a.min_ps + seq) : 0.0f;
  const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

  if (tid == 0) s_stop = 0;
  __syncthreads();

  for (int32_t j = 0; j < a.verify_k; ++j) {
    if (s_stop != 0) break;
    const int32_t row = seq * a.verify_k + j;

    tp_merge_row_topk_smem(a.gathered_packed, a.gathered_vals, a.gathered_ids,
                           a.gathered_lse, a.gathered_probe_vals, a.tp_size,
                           total_rows, row, a.k, tid, s_val, s_id, &s_lse,
                           &s_probe, &s_has_lse);

    if (tid == 0) {
      float lse_eff = -INFINITY;
      int32_t n_valid = 0, kept = 0;
      compute_filtered_probs_t0(s_val, s_id, s_prob, a.k, temp, top_p, top_k,
                                min_p, s_lse, s_has_lse, lse_eff, n_valid,
                                kept);
      const uint64_t seq_seed =
          (a.seeds != nullptr) ? __ldg(a.seeds + seq) : a.seed;
      const uint32_t rng_idx = (a.seeds != nullptr)
                                   ? static_cast<uint32_t>(j)
                                   : static_cast<uint32_t>(row);
      const float2 u = philox4x32_10_pair(seq_seed, a.step_offset, rng_idx);
      const int64_t out_off = static_cast<int64_t>(seq) * a.verify_k;

      if (j < a.verify_k - 1) {
        const int32_t draft_tok =
            __ldg(a.draft_tokens +
                  static_cast<int64_t>(seq) * a.draft_row_stride +
                  a.draft_col_offset + j);
        int32_t draft_slot = -1;
        for (int32_t i = 0; i < kept; ++i) {
          if (s_id[i] == draft_tok && s_prob[i] > 0.0f) {
            draft_slot = i;
            break;
          }
        }
        const float p_draft = (draft_slot >= 0) ? s_prob[draft_slot] : 0.0f;
        const float q_draft =
            (a.draft_probs != nullptr)
                ? fmaxf(__ldg(a.draft_probs +
                              static_cast<int64_t>(seq) * (a.verify_k - 1) + j),
                        1e-12f)
                : 1.0f;
        const float accept_prob = fminf(1.0f, p_draft / q_draft);

        if (n_valid > 0 && u.x < accept_prob) {
          a.out_accepted_tokens[out_off + j] = draft_tok;
          if (a.out_accepted_logprobs != nullptr) {
            const float dv = (draft_slot >= 0) ? s_val[draft_slot] : s_probe;
            a.out_accepted_logprobs[out_off + j] =
                (isfinite(dv) && isfinite(lse_eff)) ? (dv * inv_t - lse_eff)
                                                    : -INFINITY;
          }
        } else {
          int32_t chosen_tok = (s_id[0] >= 0) ? s_id[0] : 0;
          int32_t chosen_idx = 0;
          if (n_valid > 0 && kept > 0) {
            float res_sum = 0.0f;
            for (int32_t i = 0; i < kept; ++i) {
              const float r = (i == draft_slot)
                                  ? fmaxf(0.0f, s_prob[i] - q_draft)
                                  : s_prob[i];
              s_prob[i] = r;
              res_sum += r;
            }
            if (res_sum > 0.0f) {
              const float inv_r = 1.0f / res_sum;
              for (int32_t i = 0; i < kept; ++i) s_prob[i] *= inv_r;
              chosen_idx = sample_categorical_t0(s_prob, kept, u.y);
              chosen_tok = s_id[chosen_idx];
            } else {
              chosen_idx = 0;
              chosen_tok = s_id[0];
            }
          }
          a.out_accepted_tokens[out_off + j] = chosen_tok;
          if (a.out_accepted_logprobs != nullptr) {
            a.out_accepted_logprobs[out_off + j] =
                (n_valid > 0 && isfinite(lse_eff))
                    ? (s_val[chosen_idx] * inv_t - lse_eff)
                    : -INFINITY;
          }
          for (int32_t m = j + 1; m < a.verify_k; ++m) {
            a.out_accepted_tokens[out_off + m] = -1;
            if (a.out_accepted_logprobs != nullptr)
              a.out_accepted_logprobs[out_off + m] = -INFINITY;
          }
          a.out_accepted_counts[seq] = j + 1;
          s_stop = 1;
        }
      } else {
        int32_t chosen_idx = 0;
        if (n_valid > 0 && kept > 1) {
          chosen_idx = sample_categorical_t0(s_prob, kept, u.x);
        }
        a.out_accepted_tokens[out_off + j] =
            (n_valid > 0) ? s_id[chosen_idx] : ((s_id[0] >= 0) ? s_id[0] : 0);
        if (a.out_accepted_logprobs != nullptr) {
          a.out_accepted_logprobs[out_off + j] =
              (n_valid > 0 && isfinite(lse_eff))
                  ? (s_val[chosen_idx] * inv_t - lse_eff)
                  : -INFINITY;
        }
        a.out_accepted_counts[seq] = a.verify_k;
        s_stop = 1;
      }
    }
    __syncthreads();
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_apply_penalties_and_mask_fp16(
    const OnecatPenaltyMaskDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->num_rows < 0 || desc->local_vocab_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_apply_penalties_and_mask_fp16: invalid desc/dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) return ONECAT_OK;
  if (desc->logits == nullptr) {
    onecat::detail::set_last_error(
        "onecat_apply_penalties_and_mask_fp16: null logits");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatPenaltyMaskDesc d = *desc;
  d.verify_k = (d.verify_k > 1) ? d.verify_k : 1;
  d.num_seqs = (d.num_seqs > 0)
                   ? d.num_seqs
                   : ((d.verify_k > 1) ? (d.num_rows / d.verify_k) : d.num_rows);
  const int32_t full_v = (d.full_vocab_size > 0)
                             ? d.full_vocab_size
                             : (d.vocab_offset + d.local_vocab_size);
  d.bitmask_words =
      (d.bitmask_words > 0) ? d.bitmask_words : ((full_v + 31) / 32);
  d.draft_row_stride =
      (d.draft_row_stride > 0) ? d.draft_row_stride : (d.verify_k - 1);

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_apply_penalties_and_mask_fp16(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (d.logits_fp32) {
    apply_penalties_and_mask_kernel<true>
        <<<static_cast<unsigned int>(d.num_rows), 256, 0, cu_stream>>>(d);
  } else {
    apply_penalties_and_mask_kernel<false>
        <<<static_cast<unsigned int>(d.num_rows), 256, 0, cu_stream>>>(d);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_apply_penalties_and_mask_fp16");
}

OnecatStatus onecat_local_topk_fp16(const OnecatLocalTopkDesc* desc,
                                    OnecatStream stream) {
  if (desc == nullptr || desc->num_rows < 0 || desc->local_vocab_size <= 0) {
    onecat::detail::set_last_error("onecat_local_topk_fp16: invalid desc/dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) return ONECAT_OK;
  OnecatLocalTopkDesc d = *desc;
  d.k = (d.k > 0) ? d.k : kMaxTopK;
  d.rows_per_seq = (d.rows_per_seq > 1) ? d.rows_per_seq : 1;
  if (d.k < 1 || d.k > kMaxTopK || d.logits == nullptr ||
      (d.out_packed == nullptr &&
       (d.out_topk_vals == nullptr || d.out_topk_ids == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_local_topk_fp16: invalid k or null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_local_topk_fp16(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (d.logits_fp32) {
    local_topk_f32_kernel<<<static_cast<unsigned int>(d.num_rows), 256, 0,
                            cu_stream>>>(d);
  } else {
    local_topk_fp16_kernel<<<static_cast<unsigned int>(d.num_rows), 512, 0,
                             cu_stream>>>(d);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_local_topk_fp16");
}

OnecatStatus onecat_tp_merge_topk_and_sample(
    const OnecatTpMergeSampleDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->num_rows < 0 || desc->tp_size <= 0 ||
      desc->k < 1 || desc->k > kMaxTopK) {
    onecat::detail::set_last_error(
        "onecat_tp_merge_topk_and_sample: invalid desc/dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) return ONECAT_OK;
  if (desc->out_token_ids == nullptr ||
      (desc->gathered_packed == nullptr &&
       (desc->gathered_vals == nullptr || desc->gathered_ids == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_tp_merge_topk_and_sample: null required pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatTpMergeSampleDesc d = *desc;
  if (d.top_logprobs_n > d.k) d.top_logprobs_n = d.k;
  if (d.top_logprobs_n < 0) d.top_logprobs_n = 0;

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_tp_merge_topk_and_sample(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  tp_merge_topk_and_sample_kernel<<<static_cast<unsigned int>(d.num_rows), 128,
                                    0, cu_stream>>>(d);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_tp_merge_topk_and_sample");
}

OnecatStatus onecat_spec_rejection_sample_topk(
    const OnecatSpecRejectionTopkDesc* desc, OnecatStream stream) {
  if (desc == nullptr || desc->num_seqs < 0 || desc->verify_k < 1 ||
      desc->tp_size <= 0 || desc->k < 1 || desc->k > kMaxTopK) {
    onecat::detail::set_last_error(
        "onecat_spec_rejection_sample_topk: invalid desc/dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  if (desc->out_accepted_counts == nullptr ||
      desc->out_accepted_tokens == nullptr ||
      (desc->verify_k > 1 && desc->draft_tokens == nullptr) ||
      (desc->gathered_packed == nullptr &&
       (desc->gathered_vals == nullptr || desc->gathered_ids == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_spec_rejection_sample_topk: null required pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatSpecRejectionTopkDesc d = *desc;
  d.draft_row_stride =
      (d.draft_row_stride > 0) ? d.draft_row_stride : (d.verify_k - 1);

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_rejection_sample_topk(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_rejection_sample_topk_kernel<<<static_cast<unsigned int>(d.num_seqs),
                                      128, 0, cu_stream>>>(d);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_rejection_sample_topk");
}

}  // extern "C"
