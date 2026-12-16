// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SpecDecode & GPU Sampling: Deterministic Argmax + Philox
// Sampler. Implements:
//   - onecat_argmax_fp16: vectorized single-CTA argmax (FP16/FP32) with
//   lowest-index
//     tie-breaking for vocab sizes up to 248,320+.
//   - onecat_sample_tokens: greedy (temp <= 0) + Philox-4x32-10 PRNG +
//   temperature
//     softmax + exact O(V) radix top-K and nucleus top-P sampling with zero
//     workspace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "../common/sm70_common.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::argmax_is_better;
using onecat::sm70::float_to_ordered_u32;
using onecat::sm70::warp_reduce_argmax;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

__device__ __forceinline__ float warp_inclusive_scan_sum(float val, int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float up = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (lane >= offset) {
      val += up;
    }
  }
  return val;
}

// Standard Philox-4x32-10 counter-based PRNG -> uniform float strictly in (0,
// 1).
__device__ __forceinline__ float philox4x32_10_uniform(uint64_t seed,
                                                       uint64_t step_offset,
                                                       uint32_t batch_idx) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;

  uint32_t c0 = static_cast<uint32_t>(step_offset & 0xFFFFFFFFULL);
  uint32_t c1 = static_cast<uint32_t>(step_offset >> 32);
  uint32_t c2 = batch_idx;
  uint32_t c3 = 0u;
  uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);

#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(kM0, c0);
    const uint32_t lo0 = kM0 * c0;
    const uint32_t hi1 = __umulhi(kM1, c2);
    const uint32_t lo1 = kM1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }

  return fminf((static_cast<float>(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f),
               0x1.fffffep-1f);
}

__device__ __forceinline__ float safe_exp_logit(float v, float max_logit,
                                                float inv_temp) {
  if (isnan(v)) {
    return 0.0f;
  }
  if (isinf(max_logit)) {
    return (max_logit > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
  }
  const float diff = v - max_logit;
  if (diff == 0.0f) {
    return 1.0f;
  }
  return expf(diff * inv_temp);
}

template <bool kFp32>
__device__ __forceinline__ float load_logit(const void* row_ptr, int32_t idx) {
  if constexpr (kFp32) {
    return __ldg(static_cast<const float*>(row_ptr) + idx);
  } else {
    return __half2float(__ldg(static_cast<const __half*>(row_ptr) + idx));
  }
}

// ============================================================================
// Kernel 1: Deterministic Argmax (FP16 & FP32, Vectorized, Lowest-Index Wins)
// ============================================================================

template <bool kFp32>
__global__ __launch_bounds__(512, 1) void argmax_row_kernel(
    const void* __restrict__ logits, int32_t* __restrict__ out_token_ids,
    int32_t vocab_size) {
  constexpr int kThreads = 512;
  constexpr int kWarps = kThreads / 32;

  __shared__ float s_val[kWarps];
  __shared__ int32_t s_idx[kWarps];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  float best_val = -FLT_MAX;
  int32_t best_idx = -1;

  if constexpr (kFp32) {
    const float* row_ptr = static_cast<const float*>(logits) +
                           static_cast<int64_t>(row) * vocab_size;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
    const int32_t vec_n = aligned16 ? (vocab_size >> 2) : 0;
    if (vec_n > 0) {
      const auto* vptr = reinterpret_cast<const float4*>(row_ptr);
      for (int32_t i = tid; i < vec_n; i += kThreads) {
        const float4 v = __ldg(vptr + i);
        const int32_t base = i << 2;
        if (argmax_is_better(v.x, base + 0, best_val, best_idx)) {
          best_val = v.x;
          best_idx = base + 0;
        }
        if (argmax_is_better(v.y, base + 1, best_val, best_idx)) {
          best_val = v.y;
          best_idx = base + 1;
        }
        if (argmax_is_better(v.z, base + 2, best_val, best_idx)) {
          best_val = v.z;
          best_idx = base + 2;
        }
        if (argmax_is_better(v.w, base + 3, best_val, best_idx)) {
          best_val = v.w;
          best_idx = base + 3;
        }
      }
    }
    for (int32_t i = (vec_n << 2) + tid; i < vocab_size; i += kThreads) {
      const float v = __ldg(row_ptr + i);
      if (argmax_is_better(v, i, best_val, best_idx)) {
        best_val = v;
        best_idx = i;
      }
    }
  } else {
    const __half* row_ptr = static_cast<const __half*>(logits) +
                            static_cast<int64_t>(row) * vocab_size;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
    const int32_t vec_n = aligned16 ? (vocab_size >> 3) : 0;
    if (vec_n > 0) {
      const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
      for (int32_t i = tid; i < vec_n; i += kThreads) {
        const uint4 raw = __ldg(vptr + i);
        const int32_t base = i << 3;
        const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
        const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
        const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
        const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
        const float v0 = __low2float(h01);
        const float v1 = __high2float(h01);
        const float v2 = __low2float(h23);
        const float v3 = __high2float(h23);
        const float v4 = __low2float(h45);
        const float v5 = __high2float(h45);
        const float v6 = __low2float(h67);
        const float v7 = __high2float(h67);
        if (argmax_is_better(v0, base + 0, best_val, best_idx)) {
          best_val = v0;
          best_idx = base + 0;
        }
        if (argmax_is_better(v1, base + 1, best_val, best_idx)) {
          best_val = v1;
          best_idx = base + 1;
        }
        if (argmax_is_better(v2, base + 2, best_val, best_idx)) {
          best_val = v2;
          best_idx = base + 2;
        }
        if (argmax_is_better(v3, base + 3, best_val, best_idx)) {
          best_val = v3;
          best_idx = base + 3;
        }
        if (argmax_is_better(v4, base + 4, best_val, best_idx)) {
          best_val = v4;
          best_idx = base + 4;
        }
        if (argmax_is_better(v5, base + 5, best_val, best_idx)) {
          best_val = v5;
          best_idx = base + 5;
        }
        if (argmax_is_better(v6, base + 6, best_val, best_idx)) {
          best_val = v6;
          best_idx = base + 6;
        }
        if (argmax_is_better(v7, base + 7, best_val, best_idx)) {
          best_val = v7;
          best_idx = base + 7;
        }
      }
    }
    for (int32_t i = (vec_n << 3) + tid; i < vocab_size; i += kThreads) {
      const float v = __half2float(__ldg(row_ptr + i));
      if (argmax_is_better(v, i, best_val, best_idx)) {
        best_val = v;
        best_idx = i;
      }
    }
  }

  warp_reduce_argmax(best_val, best_idx);
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();

  if (warp == 0) {
    float w_val = (lane < kWarps) ? s_val[lane] : -FLT_MAX;
    int32_t w_idx = (lane < kWarps) ? s_idx[lane] : -1;
    warp_reduce_argmax(w_val, w_idx);
    if (lane == 0) {
      out_token_ids[row] = (w_idx >= 0) ? w_idx : 0;
    }
  }
}

// ============================================================================
// Kernel 2: Full GPU Sampler (Greedy / Temperature / Top-K / Min-P / Top-P /
// Per-Row Seeds / Exact Logprobs & Top-Logprobs / Philox)
// ============================================================================

template <bool kFp32>
__device__ __forceinline__ void radix_select_topk_pivot(
    const void* __restrict__ row_ptr, int32_t vocab_size, int32_t k_req,
    int32_t tid, int32_t warp, int32_t lane, uint32_t* s_hist_u32,
    int32_t* s_warp_i, uint32_t* s_u32_state, uint32_t& out_pivot,
    int32_t& out_max_tie_idx) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(k_req);

  for (int32_t shift = 24; shift >= 0; shift -= 8) {
    s_hist_u32[tid] = 0u;
    __syncthreads();

    // NB: do NOT let the compiler unroll/hoist these loads past the
    // `i < vocab_size` bound. Under -O2 it unrolls the stride-256 loop and
    // issues unpredicated LDG.E.U16 for i = tid, tid+256, tid+512, reading
    // past the FP16 logits row (compute-sanitizer: invalid 2-byte __global__
    // read). -G does not reproduce, confirming speculation, not a source OOB.
#pragma unroll 1
    for (int32_t i = tid; i < vocab_size; i += kThreads) {
      const uint32_t key =
          float_to_ordered_u32(load_logit<kFp32>(row_ptr, i));
      if ((key & prefix_mask) == prefix) {
        atomicAdd(&s_hist_u32[(key >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t running = 0u;
      uint32_t chosen = 0u;
      for (int32_t b = 255; b >= 0; --b) {
        const uint32_t c = s_hist_u32[b];
        if (running + c >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        running += c;
      }
      s_u32_state[1] = chosen;
      s_u32_state[2] = rem - running;
    }
    __syncthreads();

    prefix |= (s_u32_state[1] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_u32_state[2];
  }

  out_pivot = prefix;
  const uint32_t ties_needed = rem;
  if (tid == 0) {
    s_u32_state[3] = 0u;
    s_u32_state[4] = static_cast<uint32_t>(vocab_size);
  }
  __syncthreads();

  for (int32_t base = 0; base < vocab_size && s_u32_state[3] < ties_needed;
       base += kThreads) {
    const int32_t i = base + tid;
    const bool eq =
        (i < vocab_size) &&
        (float_to_ordered_u32(load_logit<kFp32>(row_ptr, i)) == out_pivot);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, eq);
    const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) {
      s_warp_i[warp] = static_cast<int32_t>(__popc(ballot));
    }
    __syncthreads();

    if (tid == 0) {
      int32_t acc = 0;
      for (int w = 0; w < kWarps; ++w) {
        const int32_t c = s_warp_i[w];
        s_warp_i[w] = acc;
        acc += c;
      }
      s_u32_state[5] = static_cast<uint32_t>(acc);
    }
    __syncthreads();

    const uint32_t seen_before = s_u32_state[3];
    if (eq) {
      const uint32_t rank =
          seen_before + static_cast<uint32_t>(s_warp_i[warp]) + lane_off + 1u;
      if (rank == ties_needed) {
        s_u32_state[4] = static_cast<uint32_t>(i);
      }
    }
    __syncthreads();
    if (tid == 0) {
      s_u32_state[3] = seen_before + s_u32_state[5];
    }
    __syncthreads();
  }
  out_max_tie_idx = static_cast<int32_t>(s_u32_state[4]);
}

template <bool kFp32>
__device__ __forceinline__ void emit_top_logprobs_block(
    const void* __restrict__ row_ptr, int32_t vocab_size, int32_t row,
    int32_t top_lp_n, float inv_temp_lp, float global_lse,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int32_t tid,
    int32_t warp, int32_t lane, uint32_t* s_hist_u32, int32_t* s_warp_i,
    uint32_t* s_u32_state, float* s_tlp_val, int32_t* s_tlp_id) {
  constexpr int kThreads = 256;
  constexpr int32_t kMaxTopLp = 20;
  const int32_t n_want = (top_lp_n < vocab_size) ? top_lp_n : vocab_size;
  uint32_t pivot = 0u;
  int32_t max_tie_idx = vocab_size;
  if (n_want < vocab_size) {
    radix_select_topk_pivot<kFp32>(row_ptr, vocab_size, n_want, tid, warp, lane,
                                   s_hist_u32, s_warp_i, s_u32_state, pivot,
                                   max_tie_idx);
  }
  if (tid == 0) {
    s_u32_state[0] = 0u;
  }
  __syncthreads();

  for (int32_t i = tid; i < vocab_size; i += kThreads) {
    const float v = load_logit<kFp32>(row_ptr, i);
    if (isfinite(v)) {
      const uint32_t key = float_to_ordered_u32(v);
      const bool take = (n_want >= vocab_size) || (key > pivot) ||
                        (key == pivot && i <= max_tie_idx);
      if (take) {
        const uint32_t pos = atomicAdd(&s_u32_state[0], 1u);
        if (pos < static_cast<uint32_t>(kMaxTopLp)) {
          s_tlp_val[pos] = v;
          s_tlp_id[pos] = i;
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t n_got = static_cast<int32_t>(s_u32_state[0]);
    if (n_got > n_want) n_got = n_want;
    if (n_got > kMaxTopLp) n_got = kMaxTopLp;
    for (int32_t i = 1; i < n_got; ++i) {
      const float kv = s_tlp_val[i];
      const int32_t ki = s_tlp_id[i];
      int32_t j = i - 1;
      while (j >= 0 &&
             (s_tlp_val[j] < kv || (s_tlp_val[j] == kv && s_tlp_id[j] > ki))) {
        s_tlp_val[j + 1] = s_tlp_val[j];
        s_tlp_id[j + 1] = s_tlp_id[j];
        --j;
      }
      s_tlp_val[j + 1] = kv;
      s_tlp_id[j + 1] = ki;
    }
    const int64_t base = static_cast<int64_t>(row) * top_lp_n;
    for (int32_t i = 0; i < top_lp_n; ++i) {
      if (i < n_got && isfinite(global_lse)) {
        out_vals[base + i] = s_tlp_val[i] * inv_temp_lp - global_lse;
        out_ids[base + i] = s_tlp_id[i];
      } else {
        out_vals[base + i] = -INFINITY;
        out_ids[base + i] = -1;
      }
    }
  }
  __syncthreads();
}

template <bool kFp32>
__global__ __launch_bounds__(256, 2) void sample_tokens_kernel(
    OnecatSampleDesc d) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  constexpr int32_t kMaxTopLp = 20;

  __shared__ union {
    uint32_t u32[256];
    float f32[256];
  } s_hist;
  __shared__ float s_warp_f[kWarps];
  __shared__ int32_t s_warp_i[kWarps];
  __shared__ uint32_t s_u32_state[6];
  __shared__ float s_f32_state[5];
  __shared__ float s_tlp_val[kMaxTopLp];
  __shared__ int32_t s_tlp_id[kMaxTopLp];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t vocab_size = d.vocab_size;

  const void* row_ptr =
      kFp32 ? static_cast<const void*>(static_cast<const float*>(d.logits) +
                                       static_cast<int64_t>(row) * vocab_size)
            : static_cast<const void*>(static_cast<const __half*>(d.logits) +
                                       static_cast<int64_t>(row) * vocab_size);

  const float temp =
      (d.temperatures != nullptr) ? __ldg(d.temperatures + row) : 0.0f;
  const float top_p = (d.top_ps != nullptr) ? __ldg(d.top_ps + row) : 1.0f;
  const int32_t top_k = (d.top_ks != nullptr) ? __ldg(d.top_ks + row) : 0;
  const float min_p = (d.min_ps != nullptr) ? __ldg(d.min_ps + row) : 0.0f;
  const bool want_tok_lp = (d.out_token_logprobs != nullptr);
  const bool want_top_lp =
      (d.top_logprobs_n > 0 && d.out_top_logprob_vals != nullptr &&
       d.out_top_logprob_ids != nullptr);
  const bool want_any_lp = want_tok_lp || want_top_lp;
  const float inv_temp_lp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

  // 1. Greedy fast path (temp <= 0.0f or top_k == 1): exact lowest-index
  // argmax, with optional exact full-vocab logprobs / top_logprobs.
  if (temp <= 0.0f || top_k == 1) {
    float best_val = -FLT_MAX;
    int32_t best_idx = -1;
    for (int32_t i = tid; i < vocab_size; i += kThreads) {
      const float v = load_logit<kFp32>(row_ptr, i);
      if (argmax_is_better(v, i, best_val, best_idx)) {
        best_val = v;
        best_idx = i;
      }
    }
    warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
      s_warp_f[warp] = best_val;
      s_warp_i[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
      float w_val = (lane < kWarps) ? s_warp_f[lane] : -FLT_MAX;
      int32_t w_idx = (lane < kWarps) ? s_warp_i[lane] : -1;
      warp_reduce_argmax(w_val, w_idx);
      if (lane == 0) {
        const int32_t chosen = (w_idx >= 0) ? w_idx : 0;
        d.out_token_ids[row] = chosen;
        s_f32_state[0] = (w_idx >= 0) ? w_val : -INFINITY;
        s_u32_state[0] = static_cast<uint32_t>(w_idx >= 0 ? 1 : 0);
      }
    }
    if (!want_any_lp) {
      return;
    }
    __syncthreads();
    const float max_v = s_f32_state[0];
    float local_full = 0.0f;
    if (s_u32_state[0] != 0u && isfinite(max_v)) {
      for (int32_t i = tid; i < vocab_size; i += kThreads) {
        const float v = load_logit<kFp32>(row_ptr, i);
        if (isfinite(v)) {
          local_full += expf((v - max_v) * inv_temp_lp);
        }
      }
    }
    local_full = warp_reduce_sum(local_full);
    if (lane == 0) {
      s_warp_f[warp] = local_full;
    }
    __syncthreads();
    if (tid == 0) {
      float global_lse = -INFINITY;
      if (s_u32_state[0] != 0u) {
        if (isfinite(max_v)) {
          float tot = 0.0f;
          for (int w = 0; w < kWarps; ++w) tot += s_warp_f[w];
          global_lse = max_v * inv_temp_lp + logf(fmaxf(tot, 1e-38f));
        } else if (max_v > 0.0f) {
          global_lse = INFINITY;
        }
      }
      s_f32_state[4] = global_lse;
      if (want_tok_lp) {
        d.out_token_logprobs[row] =
            (isfinite(max_v) && isfinite(global_lse))
                ? (max_v * inv_temp_lp - global_lse)
                : -INFINITY;
      }
    }
    __syncthreads();
    if (want_top_lp) {
      emit_top_logprobs_block<kFp32>(
          row_ptr, vocab_size, row, d.top_logprobs_n, inv_temp_lp,
          s_f32_state[4], d.out_top_logprob_vals, d.out_top_logprob_ids, tid,
          warp, lane, s_hist.u32, s_warp_i, s_u32_state, s_tlp_val, s_tlp_id);
    }
    return;
  }

  // 2. Compute max_logit across vocab_size (ignoring NaNs).
  float local_max = -INFINITY;
  int32_t local_valid = 0;
  for (int32_t i = tid; i < vocab_size; i += kThreads) {
    const float v = load_logit<kFp32>(row_ptr, i);
    if (!isnan(v)) {
      local_max = fmaxf(local_max, v);
      local_valid = 1;
    }
  }
  local_max = warp_reduce_max(local_max);
  local_valid = (__ballot_sync(0xFFFFFFFFu, local_valid != 0) != 0u) ? 1 : 0;
  if (lane == 0) {
    s_warp_f[warp] = local_max;
    s_warp_i[warp] = local_valid;
  }
  __syncthreads();
  if (tid == 0) {
    float m = -INFINITY;
    int32_t any_valid = 0;
    for (int w = 0; w < kWarps; ++w) {
      if (s_warp_i[w] != 0) {
        m = fmaxf(m, s_warp_f[w]);
        any_valid = 1;
      }
    }
    s_f32_state[0] = m;
    s_u32_state[0] = static_cast<uint32_t>(any_valid);
  }
  __syncthreads();

  if (s_u32_state[0] == 0u) {
    if (tid == 0) {
      d.out_token_ids[row] = 0;
      if (want_tok_lp) d.out_token_logprobs[row] = -INFINITY;
      if (want_top_lp) {
        const int64_t base = static_cast<int64_t>(row) * d.top_logprobs_n;
        for (int32_t i = 0; i < d.top_logprobs_n; ++i) {
          d.out_top_logprob_vals[base + i] = -INFINITY;
          d.out_top_logprob_ids[base + i] = -1;
        }
      }
    }
    return;
  }
  const float max_logit = s_f32_state[0];
  const float inv_temp = 1.0f / temp;
  const bool use_minp = (min_p > 0.0f);

  // 3. Optional Top-K exact radix-select (4 passes, 256 bins).
  uint32_t k_pivot = 0u;
  int32_t k_max_tie_idx = vocab_size;
  const bool use_topk = (top_k > 0 && top_k < vocab_size);

  if (use_topk) {
    radix_select_topk_pivot<kFp32>(row_ptr, vocab_size, top_k, tid, warp, lane,
                                   s_hist.u32, s_warp_i, s_u32_state, k_pivot,
                                   k_max_tie_idx);
  }

  // 4. Compute softmax denominator over Top-K + Min-P eligible tokens, AND
  // exact full-vocab logsumexp when logprobs are requested.
  float local_sum = 0.0f;
  float local_full_sum = 0.0f;
  for (int32_t i = tid; i < vocab_size; i += kThreads) {
    const float v = load_logit<kFp32>(row_ptr, i);
    if (!isnan(v)) {
      const float w = safe_exp_logit(v, max_logit, inv_temp);
      if (want_any_lp && isfinite(v)) {
        local_full_sum += w;
      }
      const uint32_t key = float_to_ordered_u32(v);
      const bool ok_k = (!use_topk) || (key > k_pivot) ||
                        (key == k_pivot && i <= k_max_tie_idx);
      const bool ok_m = (!use_minp) || (v == max_logit) || (w >= min_p);
      if (ok_k && ok_m) {
        local_sum += w;
      }
    }
  }
  local_sum = warp_reduce_sum(local_sum);
  if (lane == 0) {
    s_warp_f[warp] = local_sum;
  }
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      tot += s_warp_f[w];
    }
    s_f32_state[1] = tot;
  }
  __syncthreads();

  if (want_any_lp) {
    local_full_sum = warp_reduce_sum(local_full_sum);
    if (lane == 0) {
      s_warp_f[warp] = local_full_sum;
    }
    __syncthreads();
    if (tid == 0) {
      float global_lse = -INFINITY;
      if (isfinite(max_logit)) {
        float tot_full = 0.0f;
        for (int w = 0; w < kWarps; ++w) tot_full += s_warp_f[w];
        global_lse = max_logit * inv_temp + logf(fmaxf(tot_full, 1e-38f));
      } else if (max_logit > 0.0f) {
        global_lse = INFINITY;
      }
      s_f32_state[4] = global_lse;
    }
    __syncthreads();
  }

  const float sum_exp = s_f32_state[1];

  // 5. Optional Top-P (nucleus) float-weighted 4-pass radix-select.
  uint32_t p_pivot = 0u;
  float filtered_sum_exp = sum_exp;
  const bool use_topp = (top_p > 0.0f && top_p < 1.0f && sum_exp > 0.0f);

  if (use_topp) {
    const float target_mass = top_p * sum_exp;
    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    float accum_above = 0.0f;

    for (int32_t shift = 24; shift >= 0; shift -= 8) {
      s_hist.f32[tid] = 0.0f;
      __syncthreads();

      for (int32_t i = tid; i < vocab_size; i += kThreads) {
        const float v = load_logit<kFp32>(row_ptr, i);
        if (!isnan(v)) {
          const uint32_t key = float_to_ordered_u32(v);
          const bool ok_k = (!use_topk) || (key > k_pivot) ||
                            (key == k_pivot && i <= k_max_tie_idx);
          if (ok_k && ((key & prefix_mask) == prefix)) {
            const float w = safe_exp_logit(v, max_logit, inv_temp);
            const bool ok_m = (!use_minp) || (v == max_logit) || (w >= min_p);
            if (ok_m) {
              atomicAdd(&s_hist.f32[(key >> shift) & 0xFFu], w);
            }
          }
        }
      }
      __syncthreads();

      if (tid == 0) {
        float running = accum_above;
        uint32_t chosen = 0u;
        float next_above = accum_above;
        for (int32_t b = 255; b >= 0; --b) {
          const float mass = s_hist.f32[b];
          if (mass > 0.0f) {
            chosen = static_cast<uint32_t>(b);
            next_above = running;
          }
          if (running + mass >= target_mass) {
            break;
          }
          running += mass;
        }
        s_u32_state[1] = chosen;
        s_f32_state[2] = next_above;
      }
      __syncthreads();

      prefix |= (s_u32_state[1] << shift);
      prefix_mask |= (0xFFu << shift);
      accum_above = s_f32_state[2];
    }
    p_pivot = prefix;

    // Recompute exact sum over nucleus-filtered eligible tokens.
    float fsum = 0.0f;
    for (int32_t i = tid; i < vocab_size; i += kThreads) {
      const float v = load_logit<kFp32>(row_ptr, i);
      if (!isnan(v)) {
        const uint32_t key = float_to_ordered_u32(v);
        const bool ok_k = (!use_topk) || (key > k_pivot) ||
                          (key == k_pivot && i <= k_max_tie_idx);
        if (ok_k && key >= p_pivot) {
          const float w = safe_exp_logit(v, max_logit, inv_temp);
          const bool ok_m = (!use_minp) || (v == max_logit) || (w >= min_p);
          if (ok_m) {
            fsum += w;
          }
        }
      }
    }
    fsum = warp_reduce_sum(fsum);
    if (lane == 0) {
      s_warp_f[warp] = fsum;
    }
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < kWarps; ++w) {
        tot += s_warp_f[w];
      }
      s_f32_state[3] = tot;
    }
    __syncthreads();
    filtered_sum_exp = s_f32_state[3];
  }

  // 6. Inverse-CDF multinomial draw using Philox-4x32-10 uniform u in (0, 1).
  if (tid == 0) {
    const uint64_t row_seed =
        (d.seeds != nullptr) ? __ldg(d.seeds + row) : d.seed;
    const uint32_t rng_idx =
        (d.seeds != nullptr) ? 0u : static_cast<uint32_t>(row);
    const float u = philox4x32_10_uniform(row_seed, d.step_offset, rng_idx);
    s_f32_state[2] = u * filtered_sum_exp;
    s_u32_state[3] = 0u;  // sampled flag
    s_u32_state[4] = 0u;  // fallback last valid token
  }
  __syncthreads();

  const float target = s_f32_state[2];
  float running_cdf = 0.0f;

  for (int32_t base = 0; base < vocab_size; base += kThreads) {
    const int32_t i = base + tid;
    float w = 0.0f;
    if (i < vocab_size) {
      const float v = load_logit<kFp32>(row_ptr, i);
      if (!isnan(v)) {
        const uint32_t key = float_to_ordered_u32(v);
        const bool ok_k = (!use_topk) || (key > k_pivot) ||
                          (key == k_pivot && i <= k_max_tie_idx);
        const bool ok_p = (!use_topp) || (key >= p_pivot);
        if (ok_k && ok_p) {
          const float raw_w = safe_exp_logit(v, max_logit, inv_temp);
          const bool ok_m = (!use_minp) || (v == max_logit) || (raw_w >= min_p);
          if (ok_m) {
            w = raw_w;
          }
        }
      }
    }

    // Block-wide inclusive prefix sum of w across 256 threads.
    float w_scan = warp_inclusive_scan_sum(w, lane);
    if (lane == 31) {
      s_warp_f[warp] = w_scan;
    }
    const uint32_t pos_ballot = __ballot_sync(0xFFFFFFFFu, w > 0.0f);
    if (lane == 31) {
      s_warp_i[warp] = (pos_ballot != 0u) ? (31 - __clz(pos_ballot)) : -1;
    }
    __syncthreads();

    if (tid == 0) {
      float acc = 0.0f;
      int32_t last_in_chunk = -1;
      for (int wp = 0; wp < kWarps; ++wp) {
        const float wt = s_warp_f[wp];
        s_warp_f[wp] = acc;
        acc += wt;
        if (s_warp_i[wp] >= 0) {
          last_in_chunk = base + wp * 32 + s_warp_i[wp];
        }
      }
      s_f32_state[3] = acc;
      if (last_in_chunk >= 0) {
        s_u32_state[4] = static_cast<uint32_t>(last_in_chunk);
      }
    }
    __syncthreads();

    const float chunk_sum = s_f32_state[3];
    if (running_cdf + chunk_sum >= target) {
      const float my_cdf = running_cdf + s_warp_f[warp] + w_scan;
      const bool hit = (w > 0.0f) && (my_cdf >= target);
      const uint32_t hit_ballot = __ballot_sync(0xFFFFFFFFu, hit);
      if (lane == 0) {
        s_warp_i[warp] = (hit_ballot != 0u) ? (__ffs(hit_ballot) - 1) : -1;
      }
      __syncthreads();

      if (tid == 0) {
        int32_t chosen_tok = static_cast<int32_t>(s_u32_state[4]);
        for (int wp = 0; wp < kWarps; ++wp) {
          if (s_warp_i[wp] >= 0) {
            chosen_tok = base + wp * 32 + s_warp_i[wp];
            break;
          }
        }
        d.out_token_ids[row] = chosen_tok;
        s_u32_state[3] = 1u;
        s_u32_state[4] = static_cast<uint32_t>(chosen_tok);
      }
      __syncthreads();
      break;
    }

    running_cdf += chunk_sum;
    __syncthreads();
  }

  if (tid == 0) {
    const int32_t chosen_tok = static_cast<int32_t>(s_u32_state[4]);
    if (s_u32_state[3] == 0u) {
      d.out_token_ids[row] = chosen_tok;
    }
    if (want_tok_lp) {
      const float cv = load_logit<kFp32>(row_ptr, chosen_tok);
      const float glse = s_f32_state[4];
      d.out_token_logprobs[row] =
          (isfinite(cv) && isfinite(glse)) ? (cv * inv_temp - glse) : -INFINITY;
    }
  }
  __syncthreads();

  if (want_top_lp) {
    emit_top_logprobs_block<kFp32>(
        row_ptr, vocab_size, row, d.top_logprobs_n, inv_temp, s_f32_state[4],
        d.out_top_logprob_vals, d.out_top_logprob_ids, tid, warp, lane,
        s_hist.u32, s_warp_i, s_u32_state, s_tlp_val, s_tlp_id);
  }
}

// ============================================================================
// Kernel 3: Vocab-Parallel TP Local Argmax (FP16 Shard -> (max_val, global_id))
// Vectorized uint4 (8xFP16) / half2 / scalar tail, deterministic lowest-index.
// ============================================================================

__global__ __launch_bounds__(512, 2) void local_argmax_fp16_kernel(
    const __half* __restrict__ logits, float* __restrict__ out_max_vals,
    int32_t* __restrict__ out_max_ids, int32_t local_vocab_size,
    int32_t vocab_offset) {
  constexpr int kThreads = 512;
  constexpr int kWarps = kThreads / 32;

  __shared__ float s_val[kWarps];
  __shared__ int32_t s_idx[kWarps];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __half* row_ptr = logits + static_cast<int64_t>(row) * local_vocab_size;

  float best_val = -INFINITY;
  int32_t best_idx = -1;

  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  const bool aligned4 = (reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u;
  int32_t tail_start = 0;

  if (aligned16 && local_vocab_size >= 8) {
    const int32_t vec_n = local_vocab_size >> 3;
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const uint4 raw = __ldg(vptr + i);
      const int32_t base = i << 3;
      const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
      const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
      const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
      const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
      const float v0 = __low2float(h01);
      const float v1 = __high2float(h01);
      const float v2 = __low2float(h23);
      const float v3 = __high2float(h23);
      const float v4 = __low2float(h45);
      const float v5 = __high2float(h45);
      const float v6 = __low2float(h67);
      const float v7 = __high2float(h67);
      if (argmax_is_better(v0, base + 0, best_val, best_idx)) {
        best_val = v0;
        best_idx = base + 0;
      }
      if (argmax_is_better(v1, base + 1, best_val, best_idx)) {
        best_val = v1;
        best_idx = base + 1;
      }
      if (argmax_is_better(v2, base + 2, best_val, best_idx)) {
        best_val = v2;
        best_idx = base + 2;
      }
      if (argmax_is_better(v3, base + 3, best_val, best_idx)) {
        best_val = v3;
        best_idx = base + 3;
      }
      if (argmax_is_better(v4, base + 4, best_val, best_idx)) {
        best_val = v4;
        best_idx = base + 4;
      }
      if (argmax_is_better(v5, base + 5, best_val, best_idx)) {
        best_val = v5;
        best_idx = base + 5;
      }
      if (argmax_is_better(v6, base + 6, best_val, best_idx)) {
        best_val = v6;
        best_idx = base + 6;
      }
      if (argmax_is_better(v7, base + 7, best_val, best_idx)) {
        best_val = v7;
        best_idx = base + 7;
      }
    }
    tail_start = vec_n << 3;
  } else if (aligned4 && local_vocab_size >= 2) {
    const int32_t vec_n = local_vocab_size >> 1;
    const auto* vptr = reinterpret_cast<const half2*>(row_ptr);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const half2 h = __ldg(vptr + i);
      const int32_t base = i << 1;
      const float v0 = __low2float(h);
      const float v1 = __high2float(h);
      if (argmax_is_better(v0, base + 0, best_val, best_idx)) {
        best_val = v0;
        best_idx = base + 0;
      }
      if (argmax_is_better(v1, base + 1, best_val, best_idx)) {
        best_val = v1;
        best_idx = base + 1;
      }
    }
    tail_start = vec_n << 1;
  }

  for (int32_t i = tail_start + tid; i < local_vocab_size; i += kThreads) {
    const float v = __half2float(__ldg(row_ptr + i));
    if (argmax_is_better(v, i, best_val, best_idx)) {
      best_val = v;
      best_idx = i;
    }
  }

  warp_reduce_argmax(best_val, best_idx);
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();

  if (warp == 0) {
    float w_val = (lane < kWarps) ? s_val[lane] : -INFINITY;
    int32_t w_idx = (lane < kWarps) ? s_idx[lane] : -1;
    warp_reduce_argmax(w_val, w_idx);
    if (lane == 0) {
      if (w_idx >= 0) {
        out_max_vals[row] = w_val;
        out_max_ids[row] = vocab_offset + w_idx;
      } else {
        out_max_vals[row] = __int_as_float(0x7FC00000);  // NaN loses in reduce
        out_max_ids[row] = vocab_offset;
      }
    }
  }
}

// ============================================================================
// Kernel 4: Reduce TP-Gathered [world_size, batch_size] (val, global_id) Pairs
// 1 warp per batch item, deterministic lowest global ID tie-breaking.
// ============================================================================

__global__ __launch_bounds__(128, 4) void reduce_local_argmax_kernel(
    const float* __restrict__ gathered_vals,
    const int32_t* __restrict__ gathered_ids,
    int32_t* __restrict__ out_token_ids, int32_t world_size,
    int32_t batch_size) {
  const int32_t b = (static_cast<int32_t>(blockIdx.x) << 2) +
                    (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (b >= batch_size) {
    return;
  }

  float best_val = -INFINITY;
  int32_t best_id = -1;
  for (int32_t r = lane; r < world_size; r += 32) {
    const int64_t off = static_cast<int64_t>(r) * batch_size + b;
    const float v = __ldg(gathered_vals + off);
    const int32_t id = __ldg(gathered_ids + off);
    if (argmax_is_better(v, id, best_val, best_id)) {
      best_val = v;
      best_id = id;
    }
  }

  warp_reduce_argmax(best_val, best_id);
  if (lane == 0) {
    out_token_ids[b] = (best_id >= 0) ? best_id : 0;
  }
}

// ============================================================================
// Kernel 5 & 6: Vectorized FP16 4-Way Row Split & 2-Way Row Concat (lmem == 0)
// ============================================================================

__device__ __forceinline__ void copy_row_u16_vec(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int32_t dim,
    int32_t tid) {
  if (dim <= 0 || dst == nullptr) {
    return;
  }
  const bool vec8 = ((dim & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  if (vec8) {
    const int32_t n8 = dim >> 3;
    const auto* sv = reinterpret_cast<const uint4*>(src);
    auto* dv = reinterpret_cast<uint4*>(dst);
    for (int32_t i = tid; i < n8; i += 256) {
      dv[i] = __ldg(sv + i);
    }
    return;
  }
  const bool vec2 = ((dim & 1) == 0) &&
                    ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
  if (vec2) {
    const int32_t n2 = dim >> 1;
    const auto* sv = reinterpret_cast<const uint32_t*>(src);
    auto* dv = reinterpret_cast<uint32_t*>(dst);
    for (int32_t i = tid; i < n2; i += 256) {
      dv[i] = __ldg(sv + i);
    }
    return;
  }
  for (int32_t i = tid; i < dim; i += 256) {
    dst[i] = __ldg(src + i);
  }
}

__global__ __launch_bounds__(256, 4) void split_4way_fp16_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ out0,
    uint16_t* __restrict__ out1, uint16_t* __restrict__ out2,
    uint16_t* __restrict__ out3, int32_t d0, int32_t d1, int32_t d2,
    int32_t d3) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total_d = static_cast<int64_t>(d0) + d1 + d2 + d3;
  const uint16_t* src_row = src + row * total_d;

  if (d0 > 0) {
    copy_row_u16_vec(src_row, out0 + row * d0, d0, tid);
  }
  if (d1 > 0) {
    copy_row_u16_vec(src_row + d0, out1 + row * d1, d1, tid);
  }
  if (d2 > 0) {
    copy_row_u16_vec(src_row + d0 + d1, out2 + row * d2, d2, tid);
  }
  if (d3 > 0) {
    copy_row_u16_vec(src_row + d0 + d1 + d2, out3 + row * d3, d3, tid);
  }
}

__global__ __launch_bounds__(256, 4) void concat_2way_fp16_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, int32_t da, int32_t db) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total_d = static_cast<int64_t>(da) + db;
  uint16_t* out_row = out + row * total_d;

  if (da > 0) {
    copy_row_u16_vec(a + row * da, out_row, da, tid);
  }
  if (db > 0) {
    copy_row_u16_vec(b + row * db, out_row + da, db, tid);
  }
}

// ============================================================================
// Kernel 7: 1-CTA Device-Side Decode Token-Ring Advance (< 1.5 us, lmem == 0)
// ============================================================================

__global__ __launch_bounds__(256, 4) void decode_ring_advance_kernel(
    const int32_t* d_sampled_tokens, const int32_t* d_positions,
    const int32_t* d_seq_lens, const int32_t* __restrict__ block_table,
    int32_t* d_next_token_ids, int32_t* d_next_positions,
    int32_t* d_next_seq_lens, int32_t* __restrict__ d_next_slot_mapping,
    int32_t batch_size, int32_t max_blocks_per_seq, int32_t block_size) {
  const int32_t seq =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  if (seq >= batch_size) {
    return;
  }

  const int32_t next_tok = d_sampled_tokens[seq];
  const int32_t next_pos = d_positions[seq] + 1;
  const int32_t kv_pos = d_seq_lens[seq];
  const int32_t next_seq_len = kv_pos + 1;

  d_next_token_ids[seq] = next_tok;
  d_next_positions[seq] = next_pos;
  d_next_seq_lens[seq] = next_seq_len;

  if (d_next_slot_mapping != nullptr) {
    int32_t slot = -1;
    if (kv_pos >= 0 && block_size > 0) {
      const int32_t logical_blk = kv_pos / block_size;
      const int32_t blk_off = kv_pos - logical_blk * block_size;
      if (logical_blk < max_blocks_per_seq) {
        const int32_t phys_blk =
            __ldg(block_table +
                  static_cast<int64_t>(seq) * max_blocks_per_seq + logical_blk);
        if (phys_blk >= 0) {
          slot = phys_blk * block_size + blk_off;
        }
      }
    }
    d_next_slot_mapping[seq] = slot;
  }
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_argmax_fp16(const void* logits, int32_t* out_token_ids,
                                int32_t batch_size, int32_t vocab_size,
                                bool logits_fp32, OnecatStream stream) {
  if (batch_size < 0 || vocab_size <= 0) {
    onecat::detail::set_last_error("onecat_argmax_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (batch_size == 0) {
    return ONECAT_OK;
  }
  if (logits == nullptr || out_token_ids == nullptr) {
    onecat::detail::set_last_error("onecat_argmax_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (logits_fp32) {
    argmax_row_kernel<true>
        <<<static_cast<unsigned int>(batch_size), 512, 0, cu_stream>>>(
            logits, out_token_ids, vocab_size);
  } else {
    argmax_row_kernel<false>
        <<<static_cast<unsigned int>(batch_size), 512, 0, cu_stream>>>(
            logits, out_token_ids, vocab_size);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_argmax_fp16");
}

OnecatStatus onecat_local_argmax_fp16(const void* logits, float* out_max_vals,
                                      int32_t* out_max_ids, int32_t batch_size,
                                      int32_t local_vocab_size,
                                      int32_t vocab_offset,
                                      OnecatStream stream) {
  if (batch_size < 0 || local_vocab_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_local_argmax_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (batch_size == 0) {
    return ONECAT_OK;
  }
  if (logits == nullptr || out_max_vals == nullptr || out_max_ids == nullptr) {
    onecat::detail::set_last_error("onecat_local_argmax_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  local_argmax_fp16_kernel<<<static_cast<unsigned int>(batch_size), 512, 0,
                             cu_stream>>>(static_cast<const __half*>(logits),
                                          out_max_vals, out_max_ids,
                                          local_vocab_size, vocab_offset);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_local_argmax_fp16");
}

OnecatStatus onecat_reduce_local_argmax(const float* gathered_vals,
                                        const int32_t* gathered_ids,
                                        int32_t* out_token_ids,
                                        int32_t world_size, int32_t batch_size,
                                        OnecatStream stream) {
  if (world_size <= 0 || batch_size < 0) {
    onecat::detail::set_last_error(
        "onecat_reduce_local_argmax: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (batch_size == 0) {
    return ONECAT_OK;
  }
  if (gathered_vals == nullptr || gathered_ids == nullptr ||
      out_token_ids == nullptr) {
    onecat::detail::set_last_error("onecat_reduce_local_argmax: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned int blocks = static_cast<unsigned int>((batch_size + 3) / 4);
  reduce_local_argmax_kernel<<<blocks, 128, 0, cu_stream>>>(
      gathered_vals, gathered_ids, out_token_ids, world_size, batch_size);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_reduce_local_argmax");
}

OnecatStatus onecat_split_4way_fp16(const OnecatSplit4WayDesc* desc,
                                    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_split_4way_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t d0 = desc->d0;
  const int32_t d1 = desc->d1;
  const int32_t d2 = desc->d2;
  const int32_t d3 = desc->d3;
  if (num_tokens < 0 || d0 < 0 || d1 < 0 || d2 < 0 || d3 < 0) {
    onecat::detail::set_last_error(
        "onecat_split_4way_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || (d0 + d1 + d2 + d3) == 0) {
    return ONECAT_OK;
  }
  if (desc->src == nullptr || (d0 > 0 && desc->out0 == nullptr) ||
      (d1 > 0 && desc->out1 == nullptr) || (d2 > 0 && desc->out2 == nullptr) ||
      (d3 > 0 && desc->out3 == nullptr)) {
    onecat::detail::set_last_error("onecat_split_4way_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  split_4way_fp16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0,
                           cu_stream>>>(
      static_cast<const uint16_t*>(desc->src),
      static_cast<uint16_t*>(desc->out0), static_cast<uint16_t*>(desc->out1),
      static_cast<uint16_t*>(desc->out2), static_cast<uint16_t*>(desc->out3),
      d0, d1, d2, d3);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_split_4way_fp16");
}

OnecatStatus onecat_concat_2way_fp16(const void* a, const void* b, void* out,
                                     int32_t num_tokens, int32_t da, int32_t db,
                                     OnecatStream stream) {
  if (num_tokens < 0 || da < 0 || db < 0) {
    onecat::detail::set_last_error(
        "onecat_concat_2way_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || (da == 0 && db == 0)) {
    return ONECAT_OK;
  }
  if (out == nullptr || (da > 0 && a == nullptr) || (db > 0 && b == nullptr)) {
    onecat::detail::set_last_error("onecat_concat_2way_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  concat_2way_fp16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0,
                            cu_stream>>>(static_cast<const uint16_t*>(a),
                                         static_cast<const uint16_t*>(b),
                                         static_cast<uint16_t*>(out), da, db);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_concat_2way_fp16");
}

OnecatStatus onecat_sample_tokens(const OnecatSampleDesc* desc,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_sample_tokens: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size < 0 || desc->vocab_size <= 0) {
    onecat::detail::set_last_error("onecat_sample_tokens: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size == 0) {
    return ONECAT_OK;
  }
  if (desc->logits == nullptr || desc->out_token_ids == nullptr) {
    onecat::detail::set_last_error("onecat_sample_tokens: null logits/output");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->top_logprobs_n < 0 || desc->top_logprobs_n > 20) {
    onecat::detail::set_last_error(
        "onecat_sample_tokens: top_logprobs_n must be in [0, 20]");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->top_logprobs_n > 0 &&
      (desc->out_top_logprob_vals == nullptr ||
       desc->out_top_logprob_ids == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_sample_tokens: top_logprobs_n > 0 requires output buffers");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_sample_tokens");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->logits_fp32) {
    sample_tokens_kernel<true>
        <<<static_cast<unsigned int>(desc->batch_size), 256, 0, cu_stream>>>(
            *desc);
  } else {
    sample_tokens_kernel<false>
        <<<static_cast<unsigned int>(desc->batch_size), 256, 0, cu_stream>>>(
            *desc);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_sample_tokens");
}

OnecatStatus onecat_spec_advance_decode_ring(
    const OnecatDecodeRingAdvanceDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_advance_decode_ring: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size < 0) {
    onecat::detail::set_last_error(
        "onecat_spec_advance_decode_ring: negative batch_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size == 0) {
    return ONECAT_OK;
  }
  if (desc->d_sampled_tokens == nullptr || desc->d_positions == nullptr ||
      desc->d_seq_lens == nullptr || desc->d_next_token_ids == nullptr ||
      desc->d_next_positions == nullptr || desc->d_next_seq_lens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_advance_decode_ring: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->d_next_slot_mapping != nullptr &&
      (desc->block_table == nullptr || desc->max_blocks_per_seq <= 0 ||
       desc->block_size <= 0)) {
    onecat::detail::set_last_error(
        "onecat_spec_advance_decode_ring: invalid block_table/block_size");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned int blocks =
      static_cast<unsigned int>((desc->batch_size + 255) / 256);
  decode_ring_advance_kernel<<<blocks, 256, 0, cu_stream>>>(
      desc->d_sampled_tokens, desc->d_positions, desc->d_seq_lens,
      desc->block_table, desc->d_next_token_ids, desc->d_next_positions,
      desc->d_next_seq_lens, desc->d_next_slot_mapping, desc->batch_size,
      desc->max_blocks_per_seq, desc->block_size);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_advance_decode_ring");
}

}  // extern "C"
