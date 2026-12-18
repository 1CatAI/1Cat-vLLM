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

__device__ __forceinline__ uint32_t warp_inclusive_scan_u32(uint32_t val,
                                                            int32_t lane) {
#pragma unroll
  for (int32_t offset = 1; offset < 32; offset <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (lane >= offset) {
      val += up;
    }
  }
  return val;
}

// Bijective, order-preserving IEEE FP16 -> uint16 ordered key (matches
// float_to_ordered_u32(__half2float(h)) across all 65,536 bit patterns).
__device__ __forceinline__ uint32_t fp16_bits_to_ordered_u16(uint16_t u) {
  const uint32_t mag = static_cast<uint32_t>(u) & 0x7FFFu;
  if (mag > 0x7C00u) {
    return 0x03FFu;  // NaN -> -Inf ordered key
  }
  if (mag == 0u) {
    return 0x8000u;  // Canonicalize +/-0.0 -> +0.0 ordered key
  }
  return (u & 0x8000u) ? (static_cast<uint32_t>(u) ^ 0xFFFFu)
                       : (static_cast<uint32_t>(u) ^ 0x8000u);
}

// SM70 warp-aggregated u32 histogram increment (0xFFFFFFFFu converged mask).
__device__ __forceinline__ void warp_hist_add_u32(uint32_t* s_hist,
                                                  uint32_t bucket, bool active,
                                                  int32_t lane) {
  if (__all_sync(0xFFFFFFFFu, !active)) {
    return;
  }
  const uint32_t key = active ? bucket : 256u;
  const uint32_t peers = __match_any_sync(0xFFFFFFFFu, key);
  if (active && (__ffs(peers) - 1 == lane)) {
    atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(peers)));
  }
}

// SM70 warp-aggregated FP32 histogram increment: exact 5-step binary-interval
// subset reduction over __match_any_sync equivalence classes (zero SMEM atomic
// contention, zero inline PTX, zero local memory, 0xFFFFFFFFu converged).
__device__ __forceinline__ void warp_hist_add_f32(float* s_hist,
                                                  uint32_t bucket, float w,
                                                  bool active, int32_t lane) {
  if (__all_sync(0xFFFFFFFFu, !active)) {
    return;
  }
  const uint32_t key = active ? bucket : 256u;
  const uint32_t peers = __match_any_sync(0xFFFFFFFFu, key);
#pragma unroll
  for (int32_t s = 1; s <= 16; s <<= 1) {
    const uint32_t block_start = static_cast<uint32_t>(lane & ~((s << 1) - 1));
    const uint32_t left_bits = ((1u << s) - 1u) << block_start;
    const uint32_t right_bits = left_bits << s;
    const uint32_t lm = peers & left_bits;
    const uint32_t rm = peers & right_bits;
    const int32_t src = (rm != 0u) ? (__ffs(rm) - 1) : lane;
    const float other = __shfl_sync(0xFFFFFFFFu, w, src);
    if (active && lm != 0u && (__ffs(lm) - 1 == lane) && rm != 0u) {
      w += other;
    }
  }
  if (active && (__ffs(peers) - 1 == lane)) {
    atomicAdd(&s_hist[bucket], w);
  }
}

__device__ __forceinline__ void argmax_h2_word(uint32_t word, int32_t base,
                                               float& best_val,
                                               int32_t& best_idx) {
  const half2 h = *reinterpret_cast<const half2*>(&word);
  const float v0 = __low2float(h);
  const float v1 = __high2float(h);
  if (argmax_is_better(v0, base, best_val, best_idx)) {
    best_val = v0;
    best_idx = base;
  }
  if (argmax_is_better(v1, base + 1, best_val, best_idx)) {
    best_val = v1;
    best_idx = base + 1;
  }
}

__device__ __forceinline__ void argmax_u4_fp16(uint4 raw, int32_t base,
                                               float& best_val,
                                               int32_t& best_idx) {
  argmax_h2_word(raw.x, base + 0, best_val, best_idx);
  argmax_h2_word(raw.y, base + 2, best_val, best_idx);
  argmax_h2_word(raw.z, base + 4, best_val, best_idx);
  argmax_h2_word(raw.w, base + 6, best_val, best_idx);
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
  if (isnan(v) || (isinf(v) && v < 0.0f)) {
    return 0.0f;
  }
  if (isinf(max_logit)) {
    return (max_logit > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f;
  }
  const float diff = v - max_logit;
  if (diff == 0.0f) {
    return 1.0f;
  }
  const float scaled = diff * inv_temp;
  if (isnan(scaled) || scaled <= -104.0f) {
    return 0.0f;
  }
  return expf(scaled);
}

template <bool kFp32>
__device__ __forceinline__ float load_logit(const void* row_ptr, int32_t idx) {
  if constexpr (kFp32) {
    return __ldg(static_cast<const float*>(row_ptr) + idx);
  } else {
    return __half2float(__ldg(static_cast<const __half*>(row_ptr) + idx));
  }
}

template <bool kFp32>
__device__ __forceinline__ uint32_t load_ordered_key(const void* row_ptr,
                                                     int32_t idx) {
  if constexpr (kFp32) {
    return float_to_ordered_u32(
        __ldg(static_cast<const float*>(row_ptr) + idx));
  } else {
    return fp16_bits_to_ordered_u16(
        __ldg(static_cast<const uint16_t*>(row_ptr) + idx));
  }
}

// ============================================================================
// Kernel 1: Deterministic Argmax (FP16 & FP32, Vectorized, Lowest-Index Wins)
// ============================================================================

template <bool kFp32>
__device__ __forceinline__ void cta_argmax_512(
    const void* __restrict__ row_ptr, int32_t vocab_size, int32_t tid,
    int32_t warp, int32_t lane, float* s_val, int32_t* s_idx, float& out_val,
    int32_t& out_idx) {
  constexpr int kThreads = 512;
  constexpr int kWarps = 16;
  float best_val = -INFINITY;
  int32_t best_idx = -1;
  if constexpr (kFp32) {
    const float* fp = static_cast<const float*>(row_ptr);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(fp) & 15u) == 0u;
    const int32_t vec_n = aligned16 ? (vocab_size >> 2) : 0;
    const auto* vptr = reinterpret_cast<const float4*>(fp);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const float4 v = __ldg(vptr + i);
      const int32_t b = i << 2;
      if (argmax_is_better(v.x, b + 0, best_val, best_idx)) { best_val = v.x; best_idx = b + 0; }
      if (argmax_is_better(v.y, b + 1, best_val, best_idx)) { best_val = v.y; best_idx = b + 1; }
      if (argmax_is_better(v.z, b + 2, best_val, best_idx)) { best_val = v.z; best_idx = b + 2; }
      if (argmax_is_better(v.w, b + 3, best_val, best_idx)) { best_val = v.w; best_idx = b + 3; }
    }
    for (int32_t i = (vec_n << 2) + tid; i < vocab_size; i += kThreads) {
      const float v = __ldg(fp + i);
      if (argmax_is_better(v, i, best_val, best_idx)) { best_val = v; best_idx = i; }
    }
  } else {
    const __half* hp = static_cast<const __half*>(row_ptr);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(hp) & 15u) == 0u;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(hp) & 3u) == 0u;
    int32_t tail_start = 0;
    if (aligned16 && vocab_size >= 8) {
      const int32_t vec_n = vocab_size >> 3;
      const auto* vptr = reinterpret_cast<const uint4*>(hp);
      for (int32_t i = tid; i < vec_n; i += kThreads) {
        argmax_u4_fp16(__ldg(vptr + i), i << 3, best_val, best_idx);
      }
      tail_start = vec_n << 3;
    } else if (aligned4 && vocab_size >= 2) {
      const int32_t vec_n = vocab_size >> 1;
      const auto* vptr = reinterpret_cast<const uint32_t*>(hp);
      for (int32_t i = tid; i < vec_n; i += kThreads) {
        argmax_h2_word(__ldg(vptr + i), i << 1, best_val, best_idx);
      }
      tail_start = vec_n << 1;
    }
    for (int32_t i = tail_start + tid; i < vocab_size; i += kThreads) {
      const float v = __half2float(__ldg(hp + i));
      if (argmax_is_better(v, i, best_val, best_idx)) { best_val = v; best_idx = i; }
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
      out_val = w_val;
      out_idx = w_idx;
    }
  }
}

template <bool kFp32>
__global__ __launch_bounds__(512, 1) void argmax_row_kernel(
    const void* __restrict__ logits, int32_t* __restrict__ out_token_ids,
    int32_t vocab_size) {
  __shared__ float s_val[16];
  __shared__ int32_t s_idx[16];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const void* row_ptr =
      kFp32 ? static_cast<const void*>(static_cast<const float*>(logits) +
                                       static_cast<int64_t>(row) * vocab_size)
            : static_cast<const void*>(static_cast<const __half*>(logits) +
                                       static_cast<int64_t>(row) * vocab_size);
  float w_val = -INFINITY;
  int32_t w_idx = -1;
  cta_argmax_512<kFp32>(row_ptr, vocab_size, tid, tid >> 5, tid & 31, s_val,
                        s_idx, w_val, w_idx);
  if (tid == 0) {
    out_token_ids[row] = (w_idx >= 0) ? w_idx : 0;
  }
}

// ============================================================================
// Kernel 2: Full GPU Sampler (Greedy / Temperature / Top-K / Min-P / Top-P /
// Per-Row Seeds / Exact Logprobs & Top-Logprobs / Philox)
// ============================================================================

template <bool kFp32>
__device__ __forceinline__ bool raw_bits_is_nan(uint32_t bits) {
  if constexpr (kFp32) {
    return isnan(__uint_as_float(bits));
  } else {
    return (bits & 0x7FFFu) > 0x7C00u;
  }
}

template <bool kFp32>
__device__ __forceinline__ float raw_bits_to_f32(uint32_t bits) {
  if constexpr (kFp32) {
    return __uint_as_float(bits);
  } else {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
  }
}

// Converged vectorized FP16 (uint4 = 8x FP16) / scalar FP32 row traversal:
// every thread in the 512-thread CTA invokes `fn(raw_bits, key, idx, in_b)`
// the exact same number of times so warp-collective ops are 100% converged.
template <bool kFp32, typename Fn>
__device__ __forceinline__ void for_each_logit_converged(
    const void* __restrict__ row_ptr, int32_t vocab_size, int32_t tid,
    Fn&& fn) {
  constexpr int kThreads = 512;
  if constexpr (!kFp32) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
    const int32_t vec_n = aligned16 ? (vocab_size >> 3) : 0;
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    auto step_h2 = [&](uint32_t word, int32_t b_idx, bool in_b) {
      const uint16_t u0 = static_cast<uint16_t>(word & 0xFFFFu);
      const uint16_t u1 = static_cast<uint16_t>(word >> 16);
      fn(static_cast<uint32_t>(u0), fp16_bits_to_ordered_u16(u0), b_idx + 0,
         in_b);
      fn(static_cast<uint32_t>(u1), fp16_bits_to_ordered_u16(u1), b_idx + 1,
         in_b);
    };
#pragma unroll 1
    for (int32_t base = 0; base < vec_n; base += kThreads) {
      const int32_t vi = base + tid;
      const bool in_b = (vi < vec_n);
      const uint4 raw = in_b ? __ldg(vptr + vi) : make_uint4(0u, 0u, 0u, 0u);
      const int32_t b_idx = vi << 3;
      step_h2(raw.x, b_idx + 0, in_b);
      step_h2(raw.y, b_idx + 2, in_b);
      step_h2(raw.z, b_idx + 4, in_b);
      step_h2(raw.w, b_idx + 6, in_b);
    }
#pragma unroll 1
    for (int32_t base = (vec_n << 3); base < vocab_size; base += kThreads) {
      const int32_t i = base + tid;
      const bool in_b = (i < vocab_size);
      const uint16_t u =
          in_b ? __ldg(static_cast<const uint16_t*>(row_ptr) + i) : 0u;
      fn(static_cast<uint32_t>(u), fp16_bits_to_ordered_u16(u), i, in_b);
    }
  } else {
#pragma unroll 1
    for (int32_t base = 0; base < vocab_size; base += kThreads) {
      const int32_t i = base + tid;
      const bool in_b = (i < vocab_size);
      const float v = in_b ? __ldg(static_cast<const float*>(row_ptr) + i) : 0.0f;
      fn(__float_as_uint(v), float_to_ordered_u32(v), i, in_b);
    }
  }
}

__device__ __forceinline__ float cta_reduce_sum_512(float val, int32_t tid,
                                                    int32_t warp, int32_t lane,
                                                    float* s_warp_f,
                                                    float* s_out) {
  val = warp_reduce_sum(val);
  if (lane == 0) s_warp_f[warp] = val;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 16; ++w) tot += s_warp_f[w];
    *s_out = tot;
  }
  __syncthreads();
  return *s_out;
}

__device__ __forceinline__ uint32_t cta_scan_warp_counts_512(
    int32_t warp_cnt, int32_t tid, int32_t warp, int32_t lane,
    int32_t* s_warp_i, uint32_t* s_tot) {
  if (lane == 31) s_warp_i[warp] = warp_cnt;
  __syncthreads();
  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < 16; ++w) {
      const int32_t c = s_warp_i[w];
      s_warp_i[w] = acc;
      acc += c;
    }
    *s_tot = static_cast<uint32_t>(acc);
  }
  __syncthreads();
  return *s_tot;
}

template <bool kFp32>
__device__ __forceinline__ void radix_select_topk_pivot(
    const void* __restrict__ row_ptr, int32_t vocab_size, int32_t k_req,
    int32_t tid, int32_t warp, int32_t lane, uint32_t* s_hist_u32,
    int32_t* s_warp_i, uint32_t* s_u32_state, uint32_t& out_pivot,
    int32_t& out_max_tie_idx) {
  constexpr int kThreads = 512;
  constexpr int32_t kStartShift = kFp32 ? 24 : 8;
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(k_req);

  for (int32_t shift = kStartShift; shift >= 0; shift -= 8) {
    if (tid < 256) s_hist_u32[tid] = 0u;
    __syncthreads();
    for_each_logit_converged<kFp32>(
        row_ptr, vocab_size, tid,
        [&](uint32_t, uint32_t key, int32_t, bool in_b) {
          warp_hist_add_u32(s_hist_u32, (key >> shift) & 0xFFu,
                            in_b && ((key & prefix_mask) == prefix), lane);
        });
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

  int32_t tail_start = 0;
  if constexpr (!kFp32) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
    const int32_t vec_n = aligned16 ? (vocab_size >> 3) : 0;
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t vbase = 0; vbase < vec_n && s_u32_state[3] < ties_needed;
         vbase += kThreads) {
      const int32_t vi = vbase + tid;
      uint32_t eq_mask = 0u;
      if (vi < vec_n) {
        const uint4 raw = __ldg(vptr + vi);
        auto chk = [&](uint32_t word, int32_t b0) {
          if (fp16_bits_to_ordered_u16(static_cast<uint16_t>(word & 0xFFFFu)) ==
              out_pivot)
            eq_mask |= (1u << b0);
          if (fp16_bits_to_ordered_u16(static_cast<uint16_t>(word >> 16)) ==
              out_pivot)
            eq_mask |= (1u << (b0 + 1));
        };
        chk(raw.x, 0);
        chk(raw.y, 2);
        chk(raw.z, 4);
        chk(raw.w, 6);
      }
      const uint32_t local_cnt = static_cast<uint32_t>(__popc(eq_mask));
      const uint32_t cnt_scan = warp_inclusive_scan_u32(local_cnt, lane);
      const uint32_t chunk_tot = cta_scan_warp_counts_512(
          static_cast<int32_t>(cnt_scan), tid, warp, lane, s_warp_i,
          &s_u32_state[5]);
      const uint32_t seen_before = s_u32_state[3];
      if (seen_before + chunk_tot >= ties_needed) {
        const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, cnt_scan, 1);
        const uint32_t my_before = seen_before +
                                   static_cast<uint32_t>(s_warp_i[warp]) +
                                   ((lane > 0) ? prev : 0u);
        if (local_cnt > 0u && my_before < ties_needed &&
            my_before + local_cnt >= ties_needed) {
          uint32_t need = ties_needed - my_before;
          uint32_t m = eq_mask;
          int32_t hit_j = 0;
          while (need > 0u) {
            hit_j = __ffs(m) - 1;
            m &= (m - 1u);
            --need;
          }
          s_u32_state[4] = static_cast<uint32_t>((vi << 3) + hit_j);
        }
      }
      __syncthreads();
      if (tid == 0) s_u32_state[3] = seen_before + chunk_tot;
      __syncthreads();
    }
    tail_start = vec_n << 3;
  }

  for (int32_t base = tail_start;
       base < vocab_size && s_u32_state[3] < ties_needed; base += kThreads) {
    const int32_t i = base + tid;
    const bool eq =
        (i < vocab_size) && (load_ordered_key<kFp32>(row_ptr, i) == out_pivot);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, eq);
    const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    const uint32_t chunk_tot = cta_scan_warp_counts_512(
        static_cast<int32_t>(__popc(ballot)), tid, warp, lane, s_warp_i,
        &s_u32_state[5]);
    const uint32_t seen_before = s_u32_state[3];
    if (eq &&
        seen_before + static_cast<uint32_t>(s_warp_i[warp]) + lane_off + 1u ==
            ties_needed) {
      s_u32_state[4] = static_cast<uint32_t>(i);
    }
    __syncthreads();
    if (tid == 0) s_u32_state[3] = seen_before + chunk_tot;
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
  constexpr int kThreads = 512;
  constexpr int32_t kMaxTopLp = 20;
  const int32_t n_want = (top_lp_n < vocab_size) ? top_lp_n : vocab_size;
  uint32_t pivot = 0u;
  int32_t max_tie_idx = vocab_size;
  if (n_want < vocab_size) {
    radix_select_topk_pivot<kFp32>(row_ptr, vocab_size, n_want, tid, warp, lane,
                                   s_hist_u32, s_warp_i, s_u32_state, pivot,
                                   max_tie_idx);
  }
  if (tid == 0) s_u32_state[0] = 0u;
  __syncthreads();

  for (int32_t i = tid; i < vocab_size; i += kThreads) {
    const float v = load_logit<kFp32>(row_ptr, i);
    if (isfinite(v)) {
      const uint32_t key = load_ordered_key<kFp32>(row_ptr, i);
      if ((n_want >= vocab_size) || (key > pivot) ||
          (key == pivot && i <= max_tie_idx)) {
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

// Block-wide CDF chunk scan helper shared by vectorized & scalar draw loops.
__device__ __forceinline__ float cta_cdf_chunk_prefix_512(
    float w_scan, int32_t local_last, int32_t tid, int32_t warp, int32_t lane,
    float* s_warp_f, int32_t* s_warp_i, float* s_chunk_sum,
    uint32_t* s_fallback_tok) {
  const uint32_t pos_ballot = __ballot_sync(0xFFFFFFFFu, local_last >= 0);
  const int32_t last_lane =
      (pos_ballot != 0u) ? (31 - __clz(pos_ballot)) : -1;
  const int32_t warp_last =
      __shfl_sync(0xFFFFFFFFu, local_last, (last_lane >= 0) ? last_lane : 0);
  if (lane == 31) {
    s_warp_f[warp] = w_scan;
    s_warp_i[warp] = (last_lane >= 0) ? warp_last : -1;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    int32_t last_in_chunk = -1;
    for (int wp = 0; wp < 16; ++wp) {
      const float wt = s_warp_f[wp];
      s_warp_f[wp] = acc;
      acc += wt;
      if (s_warp_i[wp] >= 0) last_in_chunk = s_warp_i[wp];
    }
    *s_chunk_sum = acc;
    if (last_in_chunk >= 0) {
      *s_fallback_tok = static_cast<uint32_t>(last_in_chunk);
    }
  }
  __syncthreads();
  return *s_chunk_sum;
}

__device__ __forceinline__ void cta_cdf_commit_hit_512(
    int32_t my_hit_tok, int32_t row, int32_t tid, int32_t warp, int32_t lane,
    int32_t* s_warp_i, uint32_t* s_u32_state, int32_t* out_token_ids) {
  const uint32_t hit_ballot = __ballot_sync(0xFFFFFFFFu, my_hit_tok >= 0);
  const int32_t first_lane =
      (hit_ballot != 0u) ? (__ffs(hit_ballot) - 1) : -1;
  const int32_t warp_hit =
      __shfl_sync(0xFFFFFFFFu, my_hit_tok, (first_lane >= 0) ? first_lane : 0);
  if (lane == 0) s_warp_i[warp] = (first_lane >= 0) ? warp_hit : -1;
  __syncthreads();
  if (tid == 0) {
    int32_t chosen_tok = static_cast<int32_t>(s_u32_state[4]);
    for (int wp = 0; wp < 16; ++wp) {
      if (s_warp_i[wp] >= 0) {
        chosen_tok = s_warp_i[wp];
        break;
      }
    }
    out_token_ids[row] = chosen_tok;
    s_u32_state[3] = 1u;
    s_u32_state[4] = static_cast<uint32_t>(chosen_tok);
  }
  __syncthreads();
}

template <bool kFp32>
__global__ __launch_bounds__(512, 1) void sample_tokens_kernel(
    OnecatSampleDesc d) {
  constexpr int kThreads = 512;
  constexpr int kWarps = kThreads / 32;
  constexpr int32_t kMaxTopLp = 20;
  constexpr int32_t kStartShift = kFp32 ? 24 : 8;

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
  const float raw_inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
  const bool temp_is_greedy =
      isnan(temp) || (temp <= 0.0f) || !isfinite(raw_inv_temp);
  const float inv_temp_lp = temp_is_greedy ? 1.0f : raw_inv_temp;

  // 1. Greedy fast path (temp <= 0 / NaN / subnormal overflow or top_k == 1):
  if (temp_is_greedy || top_k == 1) {
    float w_val = -INFINITY;
    int32_t w_idx = -1;
    cta_argmax_512<kFp32>(row_ptr, vocab_size, tid, warp, lane, s_warp_f,
                          s_warp_i, w_val, w_idx);
    if (tid == 0) {
      d.out_token_ids[row] = (w_idx >= 0) ? w_idx : 0;
      s_f32_state[0] = (w_idx >= 0) ? w_val : -INFINITY;
      s_u32_state[0] = static_cast<uint32_t>(w_idx >= 0 ? 1 : 0);
    }
    if (!want_any_lp) return;
    __syncthreads();
    const float max_v = s_f32_state[0];
    float local_full = 0.0f;
    if (s_u32_state[0] != 0u && isfinite(max_v)) {
      for (int32_t i = tid; i < vocab_size; i += kThreads) {
        const float v = load_logit<kFp32>(row_ptr, i);
        if (isfinite(v)) {
          const float scaled = (v - max_v) * inv_temp_lp;
          if (scaled > -104.0f) local_full += expf(scaled);
        }
      }
    }
    const float tot_full = cta_reduce_sum_512(local_full, tid, warp, lane,
                                              s_warp_f, &s_f32_state[1]);
    if (tid == 0) {
      float global_lse = -INFINITY;
      if (s_u32_state[0] != 0u) {
        if (isfinite(max_v)) {
          global_lse = max_v * inv_temp_lp + logf(fmaxf(tot_full, 1e-38f));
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

  // 2. Vectorized max_logit across vocab_size (ignoring NaNs).
  {
    float w_val = -INFINITY;
    int32_t w_idx = -1;
    cta_argmax_512<kFp32>(row_ptr, vocab_size, tid, warp, lane, s_warp_f,
                          s_warp_i, w_val, w_idx);
    if (tid == 0) {
      s_f32_state[0] = (w_idx >= 0) ? w_val : -INFINITY;
      s_u32_state[0] = static_cast<uint32_t>(w_idx >= 0 ? 1 : 0);
    }
    __syncthreads();
  }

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
  const float inv_temp = inv_temp_lp;
  const bool use_minp = (min_p > 0.0f);

  // 3. Optional Top-K exact radix-select (2 passes FP16 / 4 passes FP32).
  uint32_t k_pivot = 0u;
  int32_t k_max_tie_idx = vocab_size;
  const bool use_topk = (top_k > 0 && top_k < vocab_size);
  if (use_topk) {
    radix_select_topk_pivot<kFp32>(row_ptr, vocab_size, top_k, tid, warp, lane,
                                   s_hist.u32, s_warp_i, s_u32_state, k_pivot,
                                   k_max_tie_idx);
  }

  // 4. Fused pass: sum_exp + optional full-vocab LSE + Top-P high-byte hist.
  const bool want_topp_cand = (top_p > 0.0f && top_p < 1.0f);
  if (want_topp_cand) {
    if (tid < 256) s_hist.f32[tid] = 0.0f;
    __syncthreads();
  }
  float local_sum = 0.0f;
  float local_full_sum = 0.0f;
  for_each_logit_converged<kFp32>(
      row_ptr, vocab_size, tid,
      [&](uint32_t raw_bits, uint32_t key, int32_t idx, bool in_b) {
        bool h_act = false;
        float h_w = 0.0f;
        uint32_t h_b = 0u;
        if (in_b && !raw_bits_is_nan<kFp32>(raw_bits)) {
          const bool ok_k = (!use_topk) || (key > k_pivot) ||
                            (key == k_pivot && idx <= k_max_tie_idx);
          if (want_any_lp || ok_k) {
            const float v = raw_bits_to_f32<kFp32>(raw_bits);
            const float w = safe_exp_logit(v, max_logit, inv_temp);
            if (want_any_lp && isfinite(v)) local_full_sum += w;
            if (ok_k && (!use_minp || v == max_logit || w >= min_p)) {
              local_sum += w;
              if (want_topp_cand && w > 0.0f) {
                h_act = true;
                h_w = w;
                h_b = (key >> kStartShift) & 0xFFu;
              }
            }
          }
        }
        if (want_topp_cand) {
          warp_hist_add_f32(s_hist.f32, h_b, h_w, h_act, lane);
        }
      });
  const float sum_exp = cta_reduce_sum_512(local_sum, tid, warp, lane, s_warp_f,
                                           &s_f32_state[1]);
  if (want_any_lp) {
    const float tot_full = cta_reduce_sum_512(local_full_sum, tid, warp, lane,
                                              s_warp_f, &s_f32_state[3]);
    if (tid == 0) {
      float global_lse = -INFINITY;
      if (isfinite(max_logit)) {
        global_lse = max_logit * inv_temp + logf(fmaxf(tot_full, 1e-38f));
      } else if (max_logit > 0.0f) {
        global_lse = INFINITY;
      }
      s_f32_state[4] = global_lse;
    }
    __syncthreads();
  }

  // 5. Optional Top-P nucleus radix-select (1 remaining pass FP16 / 3 FP32).
  uint32_t p_pivot = 0u;
  float filtered_sum_exp = sum_exp;
  const bool use_topp = (want_topp_cand && sum_exp > 0.0f);
  if (use_topp) {
    const float target_mass = top_p * sum_exp;
    auto pick_topp_bucket = [&](float base_above) {
      if (tid == 0) {
        float running = base_above;
        uint32_t chosen = 0u;
        float next_above = base_above;
        for (int32_t b = 255; b >= 0; --b) {
          const float mass = s_hist.f32[b];
          if (mass > 0.0f) {
            chosen = static_cast<uint32_t>(b);
            next_above = running;
          }
          if (running + mass >= target_mass) break;
          running += mass;
        }
        s_u32_state[1] = chosen;
        s_f32_state[2] = next_above;
        s_f32_state[3] = next_above + s_hist.f32[chosen];
      }
      __syncthreads();
    };

    pick_topp_bucket(0.0f);
    uint32_t prefix = s_u32_state[1] << kStartShift;
    uint32_t prefix_mask = 0xFFu << kStartShift;
    float accum_above = s_f32_state[2];

    for (int32_t shift = kStartShift - 8; shift >= 0; shift -= 8) {
      if (tid < 256) s_hist.f32[tid] = 0.0f;
      __syncthreads();
      for_each_logit_converged<kFp32>(
          row_ptr, vocab_size, tid,
          [&](uint32_t raw_bits, uint32_t key, int32_t idx, bool in_b) {
            bool h_act = false;
            float h_w = 0.0f;
            uint32_t h_b = 0u;
            if (in_b && !raw_bits_is_nan<kFp32>(raw_bits) &&
                ((key & prefix_mask) == prefix)) {
              const bool ok_k = (!use_topk) || (key > k_pivot) ||
                                (key == k_pivot && idx <= k_max_tie_idx);
              if (ok_k) {
                const float v = raw_bits_to_f32<kFp32>(raw_bits);
                const float w = safe_exp_logit(v, max_logit, inv_temp);
                if (w > 0.0f && (!use_minp || v == max_logit || w >= min_p)) {
                  h_act = true;
                  h_w = w;
                  h_b = (key >> shift) & 0xFFu;
                }
              }
            }
            warp_hist_add_f32(s_hist.f32, h_b, h_w, h_act, lane);
          });
      __syncthreads();
      pick_topp_bucket(accum_above);
      prefix |= (s_u32_state[1] << shift);
      prefix_mask |= (0xFFu << shift);
      accum_above = s_f32_state[2];
    }
    p_pivot = prefix;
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
  int32_t scalar_start = 0;

  // Vectorized 4096-token/chunk ascending CDF draw for aligned FP16 logits.
  if constexpr (!kFp32) {
    const bool fp16_vec =
        ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
        (vocab_size >= 8);
    const int32_t vec_n = fp16_vec ? (vocab_size >> 3) : 0;
    const auto* vptr = reinterpret_cast<const uint4*>(row_ptr);
    if (vec_n > 0) {
      auto eval_w_u16 = [&](uint16_t bits, int32_t idx) -> float {
        if ((bits & 0x7FFFu) > 0x7C00u) return 0.0f;
        const uint32_t key = fp16_bits_to_ordered_u16(bits);
        if (use_topp && key < p_pivot) return 0.0f;
        if (use_topk &&
            (key < k_pivot || (key == k_pivot && idx > k_max_tie_idx))) {
          return 0.0f;
        }
        const float v = __half2float(__ushort_as_half(bits));
        const float raw_w = safe_exp_logit(v, max_logit, inv_temp);
        if (use_minp && v != max_logit && raw_w < min_p) return 0.0f;
        return raw_w;
      };

      for (int32_t vbase = 0; vbase < vec_n; vbase += kThreads) {
        const int32_t vi = vbase + tid;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
        int32_t local_last = -1;
        if (vi < vec_n) {
          const uint4 raw = __ldg(vptr + vi);
          const int32_t b_idx = vi << 3;
          const float w0 = eval_w_u16(static_cast<uint16_t>(raw.x & 0xFFFFu), b_idx + 0);
          const float w1 = eval_w_u16(static_cast<uint16_t>(raw.x >> 16), b_idx + 1);
          const float w2 = eval_w_u16(static_cast<uint16_t>(raw.y & 0xFFFFu), b_idx + 2);
          const float w3 = eval_w_u16(static_cast<uint16_t>(raw.y >> 16), b_idx + 3);
          const float w4 = eval_w_u16(static_cast<uint16_t>(raw.z & 0xFFFFu), b_idx + 4);
          const float w5 = eval_w_u16(static_cast<uint16_t>(raw.z >> 16), b_idx + 5);
          const float w6 = eval_w_u16(static_cast<uint16_t>(raw.w & 0xFFFFu), b_idx + 6);
          const float w7 = eval_w_u16(static_cast<uint16_t>(raw.w >> 16), b_idx + 7);
          if (w7 > 0.0f) local_last = b_idx + 7;
          else if (w6 > 0.0f) local_last = b_idx + 6;
          else if (w5 > 0.0f) local_last = b_idx + 5;
          else if (w4 > 0.0f) local_last = b_idx + 4;
          else if (w3 > 0.0f) local_last = b_idx + 3;
          else if (w2 > 0.0f) local_last = b_idx + 2;
          else if (w1 > 0.0f) local_last = b_idx + 1;
          else if (w0 > 0.0f) local_last = b_idx + 0;
          c0 = w0;
          c1 = c0 + w1;
          c2 = c1 + w2;
          c3 = c2 + w3;
          c4 = c3 + w4;
          c5 = c4 + w5;
          c6 = c5 + w6;
          c7 = c6 + w7;
        }
        const float w_scan = warp_inclusive_scan_sum(c7, lane);
        const float chunk_sum = cta_cdf_chunk_prefix_512(
            w_scan, local_last, tid, warp, lane, s_warp_f, s_warp_i,
            &s_f32_state[3], &s_u32_state[4]);
        if (running_cdf + chunk_sum >= target) {
          const float prev_in_warp = __shfl_up_sync(0xFFFFFFFFu, w_scan, 1);
          const float my_start = running_cdf + s_warp_f[warp] +
                                 ((lane > 0) ? prev_in_warp : 0.0f);
          int32_t my_hit_tok = -1;
          if (c7 > 0.0f && my_start + c7 >= target) {
            const int32_t b_idx = vi << 3;
            if (c0 > 0.0f && my_start + c0 >= target) my_hit_tok = b_idx + 0;
            else if (c1 > c0 && my_start + c1 >= target) my_hit_tok = b_idx + 1;
            else if (c2 > c1 && my_start + c2 >= target) my_hit_tok = b_idx + 2;
            else if (c3 > c2 && my_start + c3 >= target) my_hit_tok = b_idx + 3;
            else if (c4 > c3 && my_start + c4 >= target) my_hit_tok = b_idx + 4;
            else if (c5 > c4 && my_start + c5 >= target) my_hit_tok = b_idx + 5;
            else if (c6 > c5 && my_start + c6 >= target) my_hit_tok = b_idx + 6;
            else if (c7 > c6 && my_start + c7 >= target) my_hit_tok = b_idx + 7;
          }
          cta_cdf_commit_hit_512(my_hit_tok, row, tid, warp, lane, s_warp_i,
                                 s_u32_state, d.out_token_ids);
          break;
        }
        running_cdf += chunk_sum;
        __syncthreads();
      }
      scalar_start = vec_n << 3;
    }
  }

  for (int32_t base = scalar_start; base < vocab_size && s_u32_state[3] == 0u;
       base += kThreads) {
    const int32_t i = base + tid;
    float w = 0.0f;
    if (i < vocab_size) {
      const float v = load_logit<kFp32>(row_ptr, i);
      if (!isnan(v)) {
        const uint32_t key =
            kFp32 ? float_to_ordered_u32(v)
                  : load_ordered_key<false>(row_ptr, i);
        const bool ok_k = (!use_topk) || (key > k_pivot) ||
                          (key == k_pivot && i <= k_max_tie_idx);
        if (ok_k && (!use_topp || key >= p_pivot)) {
          const float raw_w = safe_exp_logit(v, max_logit, inv_temp);
          if (!use_minp || v == max_logit || raw_w >= min_p) w = raw_w;
        }
      }
    }
    const float w_scan = warp_inclusive_scan_sum(w, lane);
    const float chunk_sum = cta_cdf_chunk_prefix_512(
        w_scan, (w > 0.0f) ? i : -1, tid, warp, lane, s_warp_f, s_warp_i,
        &s_f32_state[3], &s_u32_state[4]);
    if (running_cdf + chunk_sum >= target) {
      const float my_cdf = running_cdf + s_warp_f[warp] + w_scan;
      const int32_t my_hit_tok = (w > 0.0f && my_cdf >= target) ? i : -1;
      cta_cdf_commit_hit_512(my_hit_tok, row, tid, warp, lane, s_warp_i,
                             s_u32_state, d.out_token_ids);
      break;
    }
    running_cdf += chunk_sum;
    __syncthreads();
  }

  if (tid == 0) {
    const int32_t chosen_tok = static_cast<int32_t>(s_u32_state[4]);
    if (s_u32_state[3] == 0u) d.out_token_ids[row] = chosen_tok;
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
  __shared__ float s_val[16];
  __shared__ int32_t s_idx[16];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __half* row_ptr = logits + static_cast<int64_t>(row) * local_vocab_size;
  float w_val = -INFINITY;
  int32_t w_idx = -1;
  cta_argmax_512<false>(row_ptr, local_vocab_size, tid, tid >> 5, tid & 31,
                        s_val, s_idx, w_val, w_idx);
  if (tid == 0) {
    if (w_idx >= 0) {
      out_max_vals[row] = w_val;
      out_max_ids[row] = vocab_offset + w_idx;
    } else {
      out_max_vals[row] = __int_as_float(0x7FC00000);  // NaN loses in reduce
      out_max_ids[row] = vocab_offset;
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

inline OnecatStatus invalid_arg(const char* msg) {
  onecat::detail::set_last_error("%s", msg);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_argmax_fp16(const void* logits, int32_t* out_token_ids,
                                int32_t batch_size, int32_t vocab_size,
                                bool logits_fp32, OnecatStream stream) {
  if (batch_size < 0 || vocab_size <= 0)
    return invalid_arg("onecat_argmax_fp16: invalid dimensions");
  if (batch_size == 0) return ONECAT_OK;
  if (logits == nullptr || out_token_ids == nullptr)
    return invalid_arg("onecat_argmax_fp16: null pointer");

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
  if (batch_size < 0 || local_vocab_size <= 0)
    return invalid_arg("onecat_local_argmax_fp16: invalid dimensions");
  if (batch_size == 0) return ONECAT_OK;
  if (logits == nullptr || out_max_vals == nullptr || out_max_ids == nullptr)
    return invalid_arg("onecat_local_argmax_fp16: null pointer");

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
  if (world_size <= 0 || batch_size < 0)
    return invalid_arg("onecat_reduce_local_argmax: invalid dimensions");
  if (batch_size == 0) return ONECAT_OK;
  if (gathered_vals == nullptr || gathered_ids == nullptr ||
      out_token_ids == nullptr)
    return invalid_arg("onecat_reduce_local_argmax: null pointer");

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
  if (desc == nullptr) return invalid_arg("onecat_split_4way_fp16: null desc");
  const int32_t num_tokens = desc->num_tokens;
  const int32_t d0 = desc->d0, d1 = desc->d1, d2 = desc->d2, d3 = desc->d3;
  if (num_tokens < 0 || d0 < 0 || d1 < 0 || d2 < 0 || d3 < 0)
    return invalid_arg("onecat_split_4way_fp16: negative dimensions");
  if (num_tokens == 0 || (d0 + d1 + d2 + d3) == 0) return ONECAT_OK;
  if (desc->src == nullptr || (d0 > 0 && desc->out0 == nullptr) ||
      (d1 > 0 && desc->out1 == nullptr) || (d2 > 0 && desc->out2 == nullptr) ||
      (d3 > 0 && desc->out3 == nullptr))
    return invalid_arg("onecat_split_4way_fp16: null pointer");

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
  if (num_tokens < 0 || da < 0 || db < 0)
    return invalid_arg("onecat_concat_2way_fp16: negative dimensions");
  if (num_tokens == 0 || (da == 0 && db == 0)) return ONECAT_OK;
  if (out == nullptr || (da > 0 && a == nullptr) || (db > 0 && b == nullptr))
    return invalid_arg("onecat_concat_2way_fp16: null pointer");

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
  if (desc == nullptr) return invalid_arg("onecat_sample_tokens: null desc");
  if (desc->batch_size < 0 || desc->vocab_size <= 0)
    return invalid_arg("onecat_sample_tokens: invalid dimensions");
  if (desc->batch_size == 0) return ONECAT_OK;
  if (desc->logits == nullptr || desc->out_token_ids == nullptr)
    return invalid_arg("onecat_sample_tokens: null logits/output");
  if (desc->top_logprobs_n < 0 || desc->top_logprobs_n > 20)
    return invalid_arg("onecat_sample_tokens: top_logprobs_n must be in [0, 20]");
  if (desc->top_logprobs_n > 0 &&
      (desc->out_top_logprob_vals == nullptr ||
       desc->out_top_logprob_ids == nullptr))
    return invalid_arg(
        "onecat_sample_tokens: top_logprobs_n > 0 requires output buffers");

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_sample_tokens");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->logits_fp32) {
    sample_tokens_kernel<true>
        <<<static_cast<unsigned int>(desc->batch_size), 512, 0, cu_stream>>>(
            *desc);
  } else {
    sample_tokens_kernel<false>
        <<<static_cast<unsigned int>(desc->batch_size), 512, 0, cu_stream>>>(
            *desc);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_sample_tokens");
}

OnecatStatus onecat_spec_advance_decode_ring(
    const OnecatDecodeRingAdvanceDesc* desc, OnecatStream stream) {
  if (desc == nullptr)
    return invalid_arg("onecat_spec_advance_decode_ring: null desc");
  if (desc->batch_size < 0)
    return invalid_arg("onecat_spec_advance_decode_ring: negative batch_size");
  if (desc->batch_size == 0) return ONECAT_OK;
  if (desc->d_sampled_tokens == nullptr || desc->d_positions == nullptr ||
      desc->d_seq_lens == nullptr || desc->d_next_token_ids == nullptr ||
      desc->d_next_positions == nullptr || desc->d_next_seq_lens == nullptr)
    return invalid_arg("onecat_spec_advance_decode_ring: null pointer");
  if (desc->d_next_slot_mapping != nullptr &&
      (desc->block_table == nullptr || desc->max_blocks_per_seq <= 0 ||
       desc->block_size <= 0))
    return invalid_arg(
        "onecat_spec_advance_decode_ring: invalid block_table/block_size");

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
