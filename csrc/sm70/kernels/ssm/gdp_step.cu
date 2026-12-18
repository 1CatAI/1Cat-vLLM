// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM / Gated DeltaProduct (GDP, Rank-R Householder
// Linear Attention + Causal Conv1D + Gated RMSNorm).
// 100% Pure AOT SM70 CUDA — ZERO Triton JIT, ZERO Torch/Python, ZERO getenv.
// Compile-time silicon invariants: max_lmem == 0B, regs <= 128, CUDA-Graph safe.

#include "gdn_common.cuh"

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::resolve_device;

// ============================================================================
// Common Device Helpers (Zero Local Memory, Zero __syncthreads)
// ============================================================================

// Returns the sequence index `s` in [0, num_seqs) such that
// query_start_loc[s] <= tok < query_start_loc[s + 1], or -1 if out of range.
__device__ __forceinline__ int32_t gdp_find_seq_for_token(
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t tok) {
  if (num_seqs <= 0 || tok < __ldg(query_start_loc) ||
      tok >= __ldg(query_start_loc + num_seqs)) {
    return -1;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(query_start_loc + mid + 1) <= tok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ void gdp_load_conv_w4(
    const __half* __restrict__ w_row, bool aligned8, float& w0, float& w1,
    float& w2, float& w3) {
  if (aligned8) {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_row));
    const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    w0 = w01.x;
    w1 = w01.y;
    w2 = w23.x;
    w3 = w23.y;
  } else {
    w0 = __half2float(__ldg(w_row + 0));
    w1 = __half2float(__ldg(w_row + 1));
    w2 = __half2float(__ldg(w_row + 2));
    w3 = __half2float(__ldg(w_row + 3));
  }
}

__device__ __forceinline__ float gdp_compute_decay_mul(
    float decay_raw_val, float dt_b, float neg_exp_a, float decay_lower_bound,
    bool clamp_decay) {
  const float x = decay_raw_val + dt_b;
  const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
  float g = neg_exp_a * sp;
  if (clamp_decay && g < decay_lower_bound) {
    g = decay_lower_bound;
  }
  return expf(g);
}

// ============================================================================
// Stage 1A: Fused Causal Conv1D (K=4) + SiLU + Alias-Safe Conv State Update
// Used for decode, speculative verify (out_state_slots != nullptr), and short
// prefills. Loads the 3-tap history into explicit scalar registers before the
// token loop so arbitrary aliasing of out_state_slots[t] == state_slots[seq]
// is 100% race-free and lmem == 0B.
// ============================================================================

__global__ __launch_bounds__(256, 4) void gdp_conv1d_k4_seq_kernel(
    const __half* __restrict__ qkv_raw,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    __half* __restrict__ qkv_conv_scratch, int32_t num_seqs, int32_t conv_dim,
    int32_t qkv_row_stride, int32_t num_c_blocks, bool cw_aligned8) {
  const int32_t linear_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t c_block = linear_cta % num_c_blocks;
  const int32_t seq = linear_cta / num_c_blocks;
  if (seq >= num_seqs) {
    return;
  }

  const int32_t c = c_block * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= conv_dim) {
    return;
  }

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (eos <= bos) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    return;
  }

  float w0 = 0.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  float w3 = 0.0f;
  gdp_load_conv_w4(conv_weight + static_cast<int64_t>(c) * 4, cw_aligned8, w0,
                   w1, w2, w3);
  const float cb =
      (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  // Read initial 3-tap history from read-write conv_state BEFORE any writes.
  __half* st_in =
      conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * 3;
  __half h0 = st_in[0];
  __half h1 = st_in[1];
  __half h2 = st_in[2];
  float s0 = __half2float(h0);
  float s1 = __half2float(h1);
  float s2 = __half2float(h2);

  for (int32_t t = bos; t < eos; ++t) {
    const int64_t tok = static_cast<int64_t>(t);
    const __half xh = __ldg(qkv_raw + tok * qkv_row_stride + c);
    const float x = __half2float(xh);
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, cb))));
    const float y = silu_f32(acc);
    qkv_conv_scratch[tok * conv_dim + c] = __float2half_rn(y);

    h0 = h1;
    h1 = h2;
    h2 = xh;
    s0 = s1;
    s1 = s2;
    s2 = x;

    if (out_state_slots != nullptr) {
      const int32_t oslot = __ldg(out_state_slots + tok);
      if (oslot >= 0) {
        __half* st_out =
            conv_state + (static_cast<int64_t>(oslot) * conv_dim + c) * 3;
        st_out[0] = h0;
        st_out[1] = h1;
        st_out[2] = h2;
      }
    }
  }

  if (out_state_slots == nullptr) {
    st_in[0] = h0;
    st_in[1] = h1;
    st_in[2] = h2;
  }
}

// ============================================================================
// Stage 1B: Token-Tiled Parallel Prefill Causal Conv1D (K=4, Read-Only State)
// Saturates all 80 V100 SMs on long prefills (T >= 32*num_seqs) with exact
// bit-for-bit parity against gdp_conv1d_k4_seq_kernel. Handles packed
// multi-sequence tiles, empty sequences, and padding slots (slot < 0).
// ============================================================================

constexpr int32_t kConvPrefillTileT = 16;

__global__ __launch_bounds__(256, 4) void gdp_conv1d_k4_prefill_kernel(
    const __half* __restrict__ qkv_raw,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias,
    const __half* __restrict__ conv_state_ro,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    __half* __restrict__ qkv_conv_scratch, int32_t num_seqs, int32_t num_tokens,
    int32_t conv_dim, int32_t qkv_row_stride, bool cw_aligned8) {
  const int32_t c =
      static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= conv_dim) {
    return;
  }

  const int32_t qsl0 = __ldg(query_start_loc);
  const int32_t qsl_end = __ldg(query_start_loc + num_seqs);
  int32_t t_start = static_cast<int32_t>(blockIdx.x) * kConvPrefillTileT;
  int32_t t_end = t_start + kConvPrefillTileT;
  if (t_end > num_tokens) {
    t_end = num_tokens;
  }
  if (t_start < qsl0) {
    t_start = qsl0;
  }
  if (t_end > qsl_end) {
    t_end = qsl_end;
  }
  if (t_start >= t_end) {
    return;
  }

  float w0 = 0.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  float w3 = 0.0f;
  gdp_load_conv_w4(conv_weight + static_cast<int64_t>(c) * 4, cw_aligned8, w0,
                   w1, w2, w3);
  const float cb =
      (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;

  int32_t seq = gdp_find_seq_for_token(query_start_loc, num_seqs, t_start);
  if (seq < 0) {
    return;
  }
  int32_t cur_bos = __ldg(query_start_loc + seq);
  int32_t cur_eos = __ldg(query_start_loc + seq + 1);
  int32_t cur_slot = __ldg(state_slots + seq);

  auto load_tap = [&](int32_t bos_s, int32_t slot_s, int32_t rel_pos) -> float {
    if (rel_pos < 0) {
      const int32_t st_idx = 3 + rel_pos;
      return __half2float(__ldg(
          conv_state_ro +
          (static_cast<int64_t>(slot_s) * conv_dim + c) * 3 + st_idx));
    }
    return __half2float(
        __ldg(qkv_raw + static_cast<int64_t>(bos_s + rel_pos) * qkv_row_stride +
              c));
  };

  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  if (cur_slot >= 0) {
    const int32_t rel0 = t_start - cur_bos;
    s0 = load_tap(cur_bos, cur_slot, rel0 - 3);
    s1 = load_tap(cur_bos, cur_slot, rel0 - 2);
    s2 = load_tap(cur_bos, cur_slot, rel0 - 1);
  }

  for (int32_t t = t_start; t < t_end; ++t) {
    if (t >= cur_eos) {
      while (seq < num_seqs && __ldg(query_start_loc + seq + 1) <= t) {
        ++seq;
      }
      if (seq >= num_seqs) {
        break;
      }
      cur_eos = __ldg(query_start_loc + seq + 1);
      cur_slot = __ldg(state_slots + seq);
      if (cur_slot >= 0) {
        const __half* st_base =
            conv_state_ro +
            (static_cast<int64_t>(cur_slot) * conv_dim + c) * 3;
        s0 = __half2float(__ldg(st_base + 0));
        s1 = __half2float(__ldg(st_base + 1));
        s2 = __half2float(__ldg(st_base + 2));
      }
    }

    if (cur_slot < 0) {
      continue;
    }

    const int64_t tok = static_cast<int64_t>(t);
    const float x = __half2float(__ldg(qkv_raw + tok * qkv_row_stride + c));
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, cb))));
    qkv_conv_scratch[tok * conv_dim + c] = __float2half_rn(silu_f32(acc));
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
}

// ============================================================================
// Stage 1C: General Causal Conv1D (Arbitrary conv_kernel >= 1) + Alias-Safe
// Post-Step Conv State Updater (Zero Local Memory).
// ============================================================================

__global__ __launch_bounds__(256, 4) void gdp_conv1d_general_kernel(
    const __half* __restrict__ qkv_raw,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias,
    const __half* __restrict__ conv_state_ro,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    __half* __restrict__ qkv_conv_scratch, int32_t num_seqs, int32_t conv_dim,
    int32_t qkv_row_stride, int32_t conv_kernel, int32_t num_c_blocks) {
  const int32_t linear_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t c_block = linear_cta % num_c_blocks;
  const int32_t seq = linear_cta / num_c_blocks;
  if (seq >= num_seqs) {
    return;
  }

  const int32_t c = c_block * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= conv_dim) {
    return;
  }

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    return;
  }

  const int32_t state_len = conv_kernel - 1;
  const float cb =
      (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + c)) : 0.0f;
  const __half* w_row =
      conv_weight + static_cast<int64_t>(c) * conv_kernel;
  const __half* st_in =
      (state_len > 0)
          ? (conv_state_ro +
             (static_cast<int64_t>(slot) * conv_dim + c) * state_len)
          : nullptr;

  for (int32_t t = 0; t < seq_len; ++t) {
    float acc = cb;
    for (int32_t j = 0; j < conv_kernel; ++j) {
      const int32_t hpos = t - state_len + j;
      float x = 0.0f;
      if (hpos < 0) {
        x = __half2float(__ldg(st_in + (state_len + hpos)));
      } else {
        x = __half2float(
            __ldg(qkv_raw + static_cast<int64_t>(bos + hpos) * qkv_row_stride +
                  c));
      }
      acc = fmaf(x, __half2float(__ldg(w_row + j)), acc);
    }
    qkv_conv_scratch[static_cast<int64_t>(bos + t) * conv_dim + c] =
        __float2half_rn(silu_f32(acc));
  }
}

// Updates conv_state after read-only conv1d (used by Stage 1B prefill and
// Stage 1C general). For out_state_slots != nullptr, defers any self-aliasing
// write (oslot == slot) until after all non-aliasing snapshots have read src,
// then performs an ascending-j shift in-place -> 100% alias-safe for all K!
__global__ __launch_bounds__(256, 4) void gdp_update_conv_state_kernel(
    const __half* __restrict__ qkv_raw, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t conv_dim, int32_t qkv_row_stride, int32_t state_len,
    int32_t num_c_blocks) {
  const int32_t linear_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t c_block = linear_cta % num_c_blocks;
  const int32_t seq = linear_cta / num_c_blocks;
  if (seq >= num_seqs) {
    return;
  }

  const int32_t c = c_block * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= conv_dim) {
    return;
  }

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0 || seq_len <= 0) {
    return;
  }

  __half* src =
      conv_state + (static_cast<int64_t>(slot) * conv_dim + c) * state_len;

  if (out_state_slots != nullptr) {
    int32_t last_alias_t = -1;
    for (int32_t t = 0; t < seq_len; ++t) {
      const int32_t oslot = __ldg(out_state_slots + bos + t);
      if (oslot < 0) {
        continue;
      }
      if (oslot == slot) {
        last_alias_t = t;
        continue;
      }
      __half* dst =
          conv_state + (static_cast<int64_t>(oslot) * conv_dim + c) * state_len;
      for (int32_t j = 0; j < state_len; ++j) {
        const int32_t h_idx = (t + 1) + j;
        dst[j] =
            (h_idx < state_len)
                ? src[h_idx]
                : __ldg(qkv_raw +
                        static_cast<int64_t>(bos + h_idx - state_len) *
                            qkv_row_stride +
                        c);
      }
    }
    if (last_alias_t >= 0) {
      for (int32_t j = 0; j < state_len; ++j) {
        const int32_t h_idx = (last_alias_t + 1) + j;
        src[j] =
            (h_idx < state_len)
                ? src[h_idx]
                : __ldg(qkv_raw +
                        static_cast<int64_t>(bos + h_idx - state_len) *
                            qkv_row_stride +
                        c);
      }
    }
    return;
  }

  if (seq_len >= state_len) {
    const int32_t start = eos - state_len;
    for (int32_t j = 0; j < state_len; ++j) {
      src[j] =
          __ldg(qkv_raw + static_cast<int64_t>(start + j) * qkv_row_stride + c);
    }
  } else {
    const int32_t keep = state_len - seq_len;
    for (int32_t j = 0; j < keep; ++j) {
      src[j] = src[j + seq_len];
    }
    for (int32_t j = 0; j < seq_len; ++j) {
      src[keep + j] =
          __ldg(qkv_raw + static_cast<int64_t>(bos + j) * qkv_row_stride + c);
    }
  }
}

// ============================================================================
// Stage 2A: Fast Register-Resident GDP Recurrence (k_head_dim in {64, 128})
// 1 warp (32 lanes) per v_row; 4 warps (128 threads) per CTA -> 4 v_rows/CTA.
// Each lane holds 4 contiguous FP32 elements of S[v_row, :] in float4 (Dk=128)
// or 2 in float2 (Dk=64). ZERO shared memory, ZERO __syncthreads(), ZERO local
// memory spills (lmem == 0B).
// ============================================================================

template <int32_t kKDim>
struct GdpStateLane;

template <>
struct GdpStateLane<128> {
  float4 s;

  __device__ __forceinline__ void load(const float* row_base, int32_t lane) {
    s = reinterpret_cast<const float4*>(row_base)[lane];
  }

  __device__ __forceinline__ void store(float* row_base, int32_t lane) const {
    reinterpret_cast<float4*>(row_base)[lane] = s;
  }

  __device__ __forceinline__ void scale(float decay_mul) {
    s.x *= decay_mul;
    s.y *= decay_mul;
    s.z *= decay_mul;
    s.w *= decay_mul;
  }

  __device__ __forceinline__ void householder_update(
      const __half* __restrict__ k_ptr, float v_r, float beta_r,
      float qk_l2_eps, int32_t lane) {
    const uint2 kh4 = __ldg(reinterpret_cast<const uint2*>(k_ptr) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kh4.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2*>(&kh4.y));
    const float k_sq = warp_reduce_sum(fmaf(
        k01.x, k01.x, fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y))));
    const float k_inv = rsqrtf(k_sq + qk_l2_eps);
    const float kn0 = k01.x * k_inv;
    const float kn1 = k01.y * k_inv;
    const float kn2 = k23.x * k_inv;
    const float kn3 = k23.y * k_inv;
    const float dot_sk = warp_reduce_sum(
        fmaf(s.x, kn0, fmaf(s.y, kn1, fmaf(s.z, kn2, s.w * kn3))));
    const float delta = beta_r * (v_r - dot_sk);
    s.x = fmaf(delta, kn0, s.x);
    s.y = fmaf(delta, kn1, s.y);
    s.z = fmaf(delta, kn2, s.z);
    s.w = fmaf(delta, kn3, s.w);
  }

  __device__ __forceinline__ float q_readout(const __half* __restrict__ q_ptr,
                                             float qk_l2_eps,
                                             int32_t lane) const {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(q_ptr) + lane);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh4.x));
    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qh4.y));
    const float q_sq = warp_reduce_sum(fmaf(
        q01.x, q01.x, fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y))));
    const float q_inv = rsqrtf(q_sq + qk_l2_eps) * kInvSqrt128;
    const float qn0 = q01.x * q_inv;
    const float qn1 = q01.y * q_inv;
    const float qn2 = q23.x * q_inv;
    const float qn3 = q23.y * q_inv;
    return warp_reduce_sum(
        fmaf(s.x, qn0, fmaf(s.y, qn1, fmaf(s.z, qn2, s.w * qn3))));
  }
};

template <>
struct GdpStateLane<64> {
  float2 s;

  __device__ __forceinline__ void load(const float* row_base, int32_t lane) {
    s = reinterpret_cast<const float2*>(row_base)[lane];
  }

  __device__ __forceinline__ void store(float* row_base, int32_t lane) const {
    reinterpret_cast<float2*>(row_base)[lane] = s;
  }

  __device__ __forceinline__ void scale(float decay_mul) {
    s.x *= decay_mul;
    s.y *= decay_mul;
  }

  __device__ __forceinline__ void householder_update(
      const __half* __restrict__ k_ptr, float v_r, float beta_r,
      float qk_l2_eps, int32_t lane) {
    const uint32_t kh2 = __ldg(reinterpret_cast<const uint32_t*>(k_ptr) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kh2));
    const float k_sq = warp_reduce_sum(fmaf(k01.x, k01.x, k01.y * k01.y));
    const float k_inv = rsqrtf(k_sq + qk_l2_eps);
    const float kn0 = k01.x * k_inv;
    const float kn1 = k01.y * k_inv;
    const float dot_sk = warp_reduce_sum(fmaf(s.x, kn0, s.y * kn1));
    const float delta = beta_r * (v_r - dot_sk);
    s.x = fmaf(delta, kn0, s.x);
    s.y = fmaf(delta, kn1, s.y);
  }

  __device__ __forceinline__ float q_readout(const __half* __restrict__ q_ptr,
                                             float qk_l2_eps,
                                             int32_t lane) const {
    constexpr float kInvSqrt64 = 0.125f;
    const uint32_t qh2 = __ldg(reinterpret_cast<const uint32_t*>(q_ptr) + lane);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh2));
    const float q_sq = warp_reduce_sum(fmaf(q01.x, q01.x, q01.y * q01.y));
    const float q_inv = rsqrtf(q_sq + qk_l2_eps) * kInvSqrt64;
    const float qn0 = q01.x * q_inv;
    const float qn1 = q01.y * q_inv;
    return warp_reduce_sum(fmaf(s.x, qn0, s.y * qn1));
  }
};

template <int32_t kKDim, int32_t kRank>
__global__ __launch_bounds__(128, 4) void gdp_recurrence_vec_kernel(
    const __half* __restrict__ qkv_conv, const __half* __restrict__ decay_raw,
    const __half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, __half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, int32_t v_head_dim,
    int32_t householder_rank, int32_t conv_dim, int32_t decay_row_stride,
    int32_t beta_row_stride, int32_t out_row_stride, int32_t num_v_tiles,
    float qk_l2_eps, float decay_lower_bound, bool clamp_decay,
    bool dt_bias_fp32) {
  static_assert(kKDim == 64 || kKDim == 128, "kKDim must be 64 or 128");
  constexpr int32_t kVTile = 4;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t linear_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t v_tile = linear_cta % num_v_tiles;
  const int32_t cta_hv_seq = linear_cta / num_v_tiles;
  const int32_t vh = cta_hv_seq % num_v_heads;
  const int32_t seq = cta_hv_seq / num_v_heads;

  const int32_t v_row = v_tile * kVTile + warp;
  if (v_row >= v_head_dim) {
    return;
  }

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (eos <= bos) {
    return;
  }

  const int32_t out_dim = num_v_heads * v_head_dim;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (lane == 0) {
      for (int32_t t = bos; t < eos; ++t) {
        const int64_t tok = static_cast<int64_t>(t);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim +
                        static_cast<int64_t>(vh) * v_head_dim + v_row] = 0.0f;
        }
        output[tok * out_row_stride + static_cast<int64_t>(vh) * v_head_dim +
               v_row] = __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t rank = (kRank > 0) ? kRank : householder_rank;
  const int32_t gqa_ratio = num_v_heads / num_k_heads;
  const int32_t kh = vh / gqa_ratio;
  const int32_t q_dim = num_k_heads * kKDim;
  const int32_t k_dim = q_dim * rank;
  const int32_t q_ch_base = kh * kKDim;
  const int32_t k_ch_base = q_dim + kh * rank * kKDim;
  const int32_t v_ch_base = q_dim + k_dim + vh * rank * v_head_dim;
  const int32_t beta_head_base = vh * rank;

  const float neg_exp_a = -expf(__ldg(a_log + vh));
  const float dt_b =
      (dt_bias == nullptr)
          ? 0.0f
          : (dt_bias_fp32
                 ? __ldg(static_cast<const float*>(dt_bias) + vh)
                 : __half2float(
                       __ldg(static_cast<const __half*>(dt_bias) + vh)));

  const int64_t state_slot_stride =
      static_cast<int64_t>(num_v_heads) * v_head_dim * kKDim;
  const int64_t state_row_offset =
      (static_cast<int64_t>(vh) * v_head_dim + v_row) * kKDim;

  GdpStateLane<kKDim> st;
  st.load(ssm_state + static_cast<int64_t>(slot) * state_slot_stride +
              state_row_offset,
          lane);

  for (int32_t t = bos; t < eos; ++t) {
    const int64_t tok = static_cast<int64_t>(t);
    const __half* qkv_tok = qkv_conv + tok * conv_dim;

    // 1. Decay applied ONCE before r = 0 (steps r >= 1 have zero decay).
    const float d_raw =
        __half2float(__ldg(decay_raw + tok * decay_row_stride + vh));
    const float decay_mul = gdp_compute_decay_mul(
        d_raw, dt_b, neg_exp_a, decay_lower_bound, clamp_decay);
    st.scale(decay_mul);

    // 2. Rank-R Householder updates (r = 0 .. rank - 1).
    if constexpr (kRank > 0) {
#pragma unroll
      for (int32_t r = 0; r < kRank; ++r) {
        const __half* k_ptr = qkv_tok + k_ch_base + r * kKDim;
        const float v_r = __half2float(
            __ldg(qkv_tok + v_ch_base + r * v_head_dim + v_row));
        const float b_raw = __half2float(
            __ldg(beta_raw + tok * beta_row_stride + beta_head_base + r));
        st.householder_update(k_ptr, v_r, sigmoid_f32(b_raw), qk_l2_eps, lane);
      }
    } else {
      for (int32_t r = 0; r < rank; ++r) {
        const __half* k_ptr = qkv_tok + k_ch_base + r * kKDim;
        const float v_r = __half2float(
            __ldg(qkv_tok + v_ch_base + r * v_head_dim + v_row));
        const float b_raw = __half2float(
            __ldg(beta_raw + tok * beta_row_stride + beta_head_base + r));
        st.householder_update(k_ptr, v_r, sigmoid_f32(b_raw), qk_l2_eps, lane);
      }
    }

    // 3. Readout ONCE after r = R - 1.
    const float o_val =
        st.q_readout(qkv_tok + q_ch_base, qk_l2_eps, lane);
    if (lane == 0) {
      if (o_f32_scratch != nullptr) {
        o_f32_scratch[tok * out_dim +
                      static_cast<int64_t>(vh) * v_head_dim + v_row] = o_val;
      } else {
        output[tok * out_row_stride + static_cast<int64_t>(vh) * v_head_dim +
               v_row] = __float2half_rn(o_val);
      }
    }

    // 4. Optional per-token snapshot (speculative verify).
    if (out_state_slots != nullptr) {
      const int32_t oslot = __ldg(out_state_slots + tok);
      if (oslot >= 0) {
        st.store(ssm_state + static_cast<int64_t>(oslot) * state_slot_stride +
                     state_row_offset,
                 lane);
      }
    }
  }

  // 5. Persist final state once in-place when out_state_slots == nullptr.
  if (out_state_slots == nullptr) {
    st.store(ssm_state + static_cast<int64_t>(slot) * state_slot_stride +
                 state_row_offset,
             lane);
  }
}

// ============================================================================
// Stage 2B: General GDP Recurrence Fallback (Arbitrary Dk, Dv, R, Alignment)
// 1 warp (32 threads) per (seq, vh, v_row). Holds S[v_row, 0..Dk-1] in dynamic
// shared memory (zero bank conflicts, zero __syncthreads, lmem == 0B).
// ============================================================================

__global__ __launch_bounds__(32, 8) void gdp_recurrence_general_kernel(
    const __half* __restrict__ qkv_conv, const __half* __restrict__ decay_raw,
    const __half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, __half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, int32_t k_head_dim,
    int32_t v_head_dim, int32_t householder_rank, int32_t conv_dim,
    int32_t decay_row_stride, int32_t beta_row_stride, int32_t out_row_stride,
    float qk_l2_eps, float decay_lower_bound, bool clamp_decay,
    bool dt_bias_fp32) {
  extern __shared__ float s_row[];

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t linear_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t v_row = linear_cta % v_head_dim;
  const int32_t cta_hv_seq = linear_cta / v_head_dim;
  const int32_t vh = cta_hv_seq % num_v_heads;
  const int32_t seq = cta_hv_seq / num_v_heads;

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  if (eos <= bos) {
    return;
  }

  const int32_t out_dim = num_v_heads * v_head_dim;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (lane == 0) {
      for (int32_t t = bos; t < eos; ++t) {
        const int64_t tok = static_cast<int64_t>(t);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim +
                        static_cast<int64_t>(vh) * v_head_dim + v_row] = 0.0f;
        }
        output[tok * out_row_stride + static_cast<int64_t>(vh) * v_head_dim +
               v_row] = __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t gqa_ratio = num_v_heads / num_k_heads;
  const int32_t kh = vh / gqa_ratio;
  const int32_t q_dim = num_k_heads * k_head_dim;
  const int32_t k_dim = q_dim * householder_rank;
  const int32_t q_ch_base = kh * k_head_dim;
  const int32_t k_ch_base = q_dim + kh * householder_rank * k_head_dim;
  const int32_t v_ch_base = q_dim + k_dim + vh * householder_rank * v_head_dim;
  const int32_t beta_head_base = vh * householder_rank;

  const float neg_exp_a = -expf(__ldg(a_log + vh));
  const float dt_b =
      (dt_bias == nullptr)
          ? 0.0f
          : (dt_bias_fp32
                 ? __ldg(static_cast<const float*>(dt_bias) + vh)
                 : __half2float(
                       __ldg(static_cast<const __half*>(dt_bias) + vh)));
  const float inv_sqrt_dk = rsqrtf(static_cast<float>(k_head_dim));

  const int64_t state_slot_stride =
      static_cast<int64_t>(num_v_heads) * v_head_dim * k_head_dim;
  const int64_t state_row_offset =
      (static_cast<int64_t>(vh) * v_head_dim + v_row) * k_head_dim;

  const float* st_in =
      ssm_state + static_cast<int64_t>(slot) * state_slot_stride +
      state_row_offset;
  for (int32_t d = lane; d < k_head_dim; d += 32) {
    s_row[d] = st_in[d];
  }

  for (int32_t t = bos; t < eos; ++t) {
    const int64_t tok = static_cast<int64_t>(t);
    const __half* qkv_tok = qkv_conv + tok * conv_dim;

    const float d_raw =
        __half2float(__ldg(decay_raw + tok * decay_row_stride + vh));
    const float decay_mul = gdp_compute_decay_mul(
        d_raw, dt_b, neg_exp_a, decay_lower_bound, clamp_decay);
    for (int32_t d = lane; d < k_head_dim; d += 32) {
      s_row[d] *= decay_mul;
    }

    for (int32_t r = 0; r < householder_rank; ++r) {
      const __half* k_ptr = qkv_tok + k_ch_base + r * k_head_dim;
      const float v_r = __half2float(
          __ldg(qkv_tok + v_ch_base + r * v_head_dim + v_row));
      const float b_raw = __half2float(
          __ldg(beta_raw + tok * beta_row_stride + beta_head_base + r));
      const float beta_r = sigmoid_f32(b_raw);

      float k_sq = 0.0f;
      float dot_raw = 0.0f;
      for (int32_t d = lane; d < k_head_dim; d += 32) {
        const float kd = __half2float(__ldg(k_ptr + d));
        k_sq = fmaf(kd, kd, k_sq);
        dot_raw = fmaf(s_row[d], kd, dot_raw);
      }
      k_sq = warp_reduce_sum(k_sq);
      dot_raw = warp_reduce_sum(dot_raw);
      const float k_inv = rsqrtf(k_sq + qk_l2_eps);
      const float delta = beta_r * (v_r - dot_raw * k_inv);
      for (int32_t d = lane; d < k_head_dim; d += 32) {
        const float kn = __half2float(__ldg(k_ptr + d)) * k_inv;
        s_row[d] = fmaf(delta, kn, s_row[d]);
      }
    }

    const __half* q_ptr = qkv_tok + q_ch_base;
    float q_sq = 0.0f;
    float o_raw = 0.0f;
    for (int32_t d = lane; d < k_head_dim; d += 32) {
      const float qd = __half2float(__ldg(q_ptr + d));
      q_sq = fmaf(qd, qd, q_sq);
      o_raw = fmaf(s_row[d], qd, o_raw);
    }
    q_sq = warp_reduce_sum(q_sq);
    o_raw = warp_reduce_sum(o_raw);
    const float q_inv = rsqrtf(q_sq + qk_l2_eps) * inv_sqrt_dk;
    const float o_val = o_raw * q_inv;

    if (lane == 0) {
      if (o_f32_scratch != nullptr) {
        o_f32_scratch[tok * out_dim +
                      static_cast<int64_t>(vh) * v_head_dim + v_row] = o_val;
      } else {
        output[tok * out_row_stride + static_cast<int64_t>(vh) * v_head_dim +
               v_row] = __float2half_rn(o_val);
      }
    }

    if (out_state_slots != nullptr) {
      const int32_t oslot = __ldg(out_state_slots + tok);
      if (oslot >= 0) {
        float* st_out =
            ssm_state + static_cast<int64_t>(oslot) * state_slot_stride +
            state_row_offset;
        for (int32_t d = lane; d < k_head_dim; d += 32) {
          st_out[d] = s_row[d];
        }
      }
    }
  }

  if (out_state_slots == nullptr) {
    float* st_out =
        ssm_state + static_cast<int64_t>(slot) * state_slot_stride +
        state_row_offset;
    for (int32_t d = lane; d < k_head_dim; d += 32) {
      st_out[d] = s_row[d];
    }
  }
}

// ============================================================================
// Stage 3: Fused Gated RMSNorm (1 warp per (token, head), Zero SMEM, lmem=0B)
// Supports both norm_before_gate=false (RMSNorm(o * silu(z)) * w) and
// norm_before_gate=true (RMSNorm(o) * w * silu(z)), per-channel or shared
// norm weights, optional FP32 pre-norm staging, and NaN-safe padding zeroing.
// ============================================================================

template <int32_t kVDim>
__global__ __launch_bounds__(32, 8) void gdp_gated_rmsnorm_kernel(
    const float* __restrict__ o_f32_scratch, const __half* __restrict__ gate_z,
    const __half* __restrict__ o_norm_weight,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_seqs, int32_t num_v_heads, int32_t v_head_dim,
    int32_t z_row_stride, int32_t out_row_stride, float rms_eps,
    bool norm_before_gate, bool per_channel_norm_weight) {
  static_assert(kVDim == 0 || kVDim == 64 || kVDim == 128,
                "kVDim must be 0, 64, or 128");
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const int32_t dv = (kVDim > 0) ? kVDim : v_head_dim;
  const int64_t out_base = static_cast<int64_t>(tok) * out_row_stride +
                           static_cast<int64_t>(vh) * dv;

  // Padding / out-of-range tokens bypass gate_z entirely to prevent 0 * NaN.
  const int32_t seq = gdp_find_seq_for_token(query_start_loc, num_seqs, tok);
  if (seq < 0 || __ldg(state_slots + seq) < 0) {
    const __half zh = __float2half_rn(0.0f);
    if constexpr (kVDim == 64) {
      output[out_base + lane] = zh;
      output[out_base + lane + 32] = zh;
    } else if constexpr (kVDim == 128) {
      output[out_base + lane] = zh;
      output[out_base + lane + 32] = zh;
      output[out_base + lane + 64] = zh;
      output[out_base + lane + 96] = zh;
    } else {
      for (int32_t d = lane; d < dv; d += 32) {
        output[out_base + d] = zh;
      }
    }
    return;
  }

  const int32_t out_dim = num_v_heads * dv;
  const int64_t f32_base = static_cast<int64_t>(tok) * out_dim +
                           static_cast<int64_t>(vh) * dv;
  const int64_t z_base = static_cast<int64_t>(tok) * z_row_stride +
                         static_cast<int64_t>(vh) * dv;
  const __half* w_base =
      per_channel_norm_weight ? (o_norm_weight + static_cast<int64_t>(vh) * dv)
                              : o_norm_weight;

  auto load_o = [&](int32_t d) -> float {
    return (o_f32_scratch != nullptr)
               ? __ldg(o_f32_scratch + f32_base + d)
               : __half2float(output[out_base + d]);
  };

  if constexpr (kVDim == 64) {
    const int32_t d0 = lane;
    const int32_t d1 = lane + 32;
    const float o0 = load_o(d0);
    const float o1 = load_o(d1);
    const float g0 = silu_f32(__half2float(__ldg(gate_z + z_base + d0)));
    const float g1 = silu_f32(__half2float(__ldg(gate_z + z_base + d1)));
    const float w0 = __half2float(__ldg(w_base + d0));
    const float w1 = __half2float(__ldg(w_base + d1));
    if (!norm_before_gate) {
      const float x0 = o0 * g0;
      const float x1 = o1 * g1;
      const float sq = warp_reduce_sum(fmaf(x0, x0, x1 * x1));
      const float rstd = rsqrtf(fmaf(sq, 1.0f / 64.0f, rms_eps));
      output[out_base + d0] = __float2half_rn((x0 * rstd) * w0);
      output[out_base + d1] = __float2half_rn((x1 * rstd) * w1);
    } else {
      const float sq = warp_reduce_sum(fmaf(o0, o0, o1 * o1));
      const float rstd = rsqrtf(fmaf(sq, 1.0f / 64.0f, rms_eps));
      output[out_base + d0] = __float2half_rn((o0 * rstd) * w0 * g0);
      output[out_base + d1] = __float2half_rn((o1 * rstd) * w1 * g1);
    }
  } else if constexpr (kVDim == 128) {
    const int32_t d0 = lane;
    const int32_t d1 = lane + 32;
    const int32_t d2 = lane + 64;
    const int32_t d3 = lane + 96;
    const float o0 = load_o(d0);
    const float o1 = load_o(d1);
    const float o2 = load_o(d2);
    const float o3 = load_o(d3);
    const float g0 = silu_f32(__half2float(__ldg(gate_z + z_base + d0)));
    const float g1 = silu_f32(__half2float(__ldg(gate_z + z_base + d1)));
    const float g2 = silu_f32(__half2float(__ldg(gate_z + z_base + d2)));
    const float g3 = silu_f32(__half2float(__ldg(gate_z + z_base + d3)));
    const float w0 = __half2float(__ldg(w_base + d0));
    const float w1 = __half2float(__ldg(w_base + d1));
    const float w2 = __half2float(__ldg(w_base + d2));
    const float w3 = __half2float(__ldg(w_base + d3));
    if (!norm_before_gate) {
      const float x0 = o0 * g0;
      const float x1 = o1 * g1;
      const float x2 = o2 * g2;
      const float x3 = o3 * g3;
      const float sq = warp_reduce_sum(
          fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
      const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, rms_eps));
      output[out_base + d0] = __float2half_rn((x0 * rstd) * w0);
      output[out_base + d1] = __float2half_rn((x1 * rstd) * w1);
      output[out_base + d2] = __float2half_rn((x2 * rstd) * w2);
      output[out_base + d3] = __float2half_rn((x3 * rstd) * w3);
    } else {
      const float sq = warp_reduce_sum(
          fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3))));
      const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, rms_eps));
      output[out_base + d0] = __float2half_rn((o0 * rstd) * w0 * g0);
      output[out_base + d1] = __float2half_rn((o1 * rstd) * w1 * g1);
      output[out_base + d2] = __float2half_rn((o2 * rstd) * w2 * g2);
      output[out_base + d3] = __float2half_rn((o3 * rstd) * w3 * g3);
    }
  } else {
    float sq = 0.0f;
    for (int32_t d = lane; d < dv; d += 32) {
      const float od = load_o(d);
      if (!norm_before_gate) {
        const float gd = silu_f32(__half2float(__ldg(gate_z + z_base + d)));
        const float xd = od * gd;
        sq = fmaf(xd, xd, sq);
      } else {
        sq = fmaf(od, od, sq);
      }
    }
    sq = warp_reduce_sum(sq);
    const float rstd =
        rsqrtf(fmaf(sq, 1.0f / static_cast<float>(dv), rms_eps));
    for (int32_t d = lane; d < dv; d += 32) {
      const float od = load_o(d);
      const float gd = silu_f32(__half2float(__ldg(gate_z + z_base + d)));
      const float wd = __half2float(__ldg(w_base + d));
      const float y = (!norm_before_gate) ? ((od * gd) * rstd * wd)
                                          : ((od * rstd) * wd * gd);
      output[out_base + d] = __float2half_rn(y);
    }
  }
}

template <int32_t kKDim>
OnecatStatus launch_gdp_recurrence_vec(
    const __half* qkv_conv, const __half* decay_raw, const __half* beta_raw,
    const float* a_log, const void* dt_bias, float* ssm_state,
    const int32_t* state_slots, const int32_t* out_state_slots,
    const int32_t* query_start_loc, float* o_f32_scratch, __half* output,
    int32_t num_seqs, int32_t num_k_heads, int32_t num_v_heads,
    int32_t v_head_dim, int32_t householder_rank, int32_t conv_dim,
    int32_t decay_row_stride, int32_t beta_row_stride, int32_t out_row_stride,
    float qk_l2_eps, float decay_lower_bound, bool clamp_decay,
    bool dt_bias_fp32, cudaStream_t cu_stream) {
  const int32_t num_v_tiles = ceil_div(v_head_dim, 4);
  const int64_t total_ctas =
      static_cast<int64_t>(num_seqs) * num_v_heads * num_v_tiles;
  if (total_ctas > static_cast<int64_t>(INT_MAX)) {
    onecat::detail::set_last_error(
        "onecat_gdp_forward: recurrence grid exceeds INT_MAX");
    return ONECAT_ERR_INVALID_ARG;
  }
  const unsigned int grid_x = static_cast<unsigned int>(total_ctas);

#define ONECAT_LAUNCH_GDP_VEC(RANK_T)                                         \
  gdp_recurrence_vec_kernel<kKDim, (RANK_T)><<<grid_x, 128, 0, cu_stream>>>(  \
      qkv_conv, decay_raw, beta_raw, a_log, dt_bias, ssm_state, state_slots,  \
      out_state_slots, query_start_loc, o_f32_scratch, output, num_k_heads,   \
      num_v_heads, v_head_dim, householder_rank, conv_dim, decay_row_stride,  \
      beta_row_stride, out_row_stride, num_v_tiles, qk_l2_eps,                \
      decay_lower_bound, clamp_decay, dt_bias_fp32)

  switch (householder_rank) {
    case 1:
      ONECAT_LAUNCH_GDP_VEC(1);
      break;
    case 2:
      ONECAT_LAUNCH_GDP_VEC(2);
      break;
    case 3:
      ONECAT_LAUNCH_GDP_VEC(3);
      break;
    case 4:
      ONECAT_LAUNCH_GDP_VEC(4);
      break;
    default:
      ONECAT_LAUNCH_GDP_VEC(0);
      break;
  }
#undef ONECAT_LAUNCH_GDP_VEC
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gdp_forward(recurrence_vec)");
}

}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_gdp_forward(OnecatSession sess,
                                const OnecatGdpStepDesc* desc,
                                OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gdp_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->num_k_heads <= 0 ||
      desc->num_v_heads <= 0 || (desc->num_v_heads % desc->num_k_heads) != 0 ||
      desc->k_head_dim <= 0 || desc->v_head_dim <= 0 ||
      desc->householder_rank <= 0 || desc->conv_kernel <= 0) {
    onecat::detail::set_last_error("onecat_gdp_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qkv_raw == nullptr || desc->gate_z == nullptr ||
      desc->decay_raw == nullptr || desc->beta_raw == nullptr ||
      desc->conv_weight == nullptr || desc->a_log == nullptr ||
      desc->o_norm_weight == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->qkv_conv_scratch == nullptr || desc->output == nullptr ||
      (desc->conv_kernel > 1 && desc->conv_state == nullptr)) {
    onecat::detail::set_last_error("onecat_gdp_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!std::isfinite(desc->rms_eps) || !std::isfinite(desc->qk_l2_eps)) {
    onecat::detail::set_last_error("onecat_gdp_forward: non-finite epsilon");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int64_t q_dim64 =
      static_cast<int64_t>(desc->num_k_heads) * desc->k_head_dim;
  const int64_t k_dim64 = q_dim64 * desc->householder_rank;
  const int64_t out_dim64 =
      static_cast<int64_t>(desc->num_v_heads) * desc->v_head_dim;
  const int64_t v_dim64 = out_dim64 * desc->householder_rank;
  const int64_t conv_dim64 = q_dim64 + k_dim64 + v_dim64;
  const int64_t beta_dim64 =
      static_cast<int64_t>(desc->num_v_heads) * desc->householder_rank;
  if (conv_dim64 > static_cast<int64_t>(INT_MAX) ||
      out_dim64 > static_cast<int64_t>(INT_MAX) ||
      beta_dim64 > static_cast<int64_t>(INT_MAX)) {
    onecat::detail::set_last_error("onecat_gdp_forward: dimension overflow");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t conv_dim = static_cast<int32_t>(conv_dim64);
  const int32_t out_dim = static_cast<int32_t>(out_dim64);
  const int32_t beta_dim = static_cast<int32_t>(beta_dim64);

  if (desc->qkv_row_stride < 0 || desc->z_row_stride < 0 ||
      desc->decay_row_stride < 0 || desc->beta_row_stride < 0 ||
      desc->out_row_stride < 0) {
    onecat::detail::set_last_error("onecat_gdp_forward: negative row stride");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t qkv_stride =
      (desc->qkv_row_stride > 0) ? desc->qkv_row_stride : conv_dim;
  const int32_t z_stride =
      (desc->z_row_stride > 0) ? desc->z_row_stride : out_dim;
  const int32_t decay_stride =
      (desc->decay_row_stride > 0) ? desc->decay_row_stride : desc->num_v_heads;
  const int32_t beta_stride =
      (desc->beta_row_stride > 0) ? desc->beta_row_stride : beta_dim;
  const int32_t out_stride =
      (desc->out_row_stride > 0) ? desc->out_row_stride : out_dim;

  if (qkv_stride < conv_dim || z_stride < out_dim ||
      decay_stride < desc->num_v_heads || beta_stride < beta_dim ||
      out_stride < out_dim) {
    onecat::detail::set_last_error(
        "onecat_gdp_forward: row stride smaller than row width");
    return ONECAT_ERR_INVALID_ARG;
  }

  const bool alias_qkv = (desc->qkv_conv_scratch == desc->qkv_raw);
  if (alias_qkv && (desc->conv_kernel != 4 || qkv_stride != conv_dim)) {
    onecat::detail::set_last_error(
        "onecat_gdp_forward: qkv_conv_scratch cannot alias strided or non-k4 "
        "qkv_raw");
    return ONECAT_ERR_INVALID_ARG;
  }

  const float rms_eps = (desc->rms_eps > 0.0f) ? desc->rms_eps : 1e-5f;
  const float qk_l2_eps = (desc->qk_l2_eps > 0.0f) ? desc->qk_l2_eps : 1e-6f;
  const bool clamp_decay =
      std::isfinite(desc->decay_lower_bound) && (desc->decay_lower_bound < 0.0f);

  const int target_dev = resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* qkv_raw_ptr = static_cast<const __half*>(desc->qkv_raw);
  const auto* gate_z_ptr = static_cast<const __half*>(desc->gate_z);
  const auto* decay_ptr = static_cast<const __half*>(desc->decay_raw);
  const auto* beta_ptr = static_cast<const __half*>(desc->beta_raw);
  const auto* cw_ptr = static_cast<const __half*>(desc->conv_weight);
  const auto* cb_ptr = static_cast<const __half*>(desc->conv_bias);
  const auto* alog_ptr = static_cast<const float*>(desc->a_log);
  const auto* nw_ptr = static_cast<const __half*>(desc->o_norm_weight);
  auto* conv_st_ptr = static_cast<__half*>(desc->conv_state);
  auto* ssm_ptr = static_cast<float*>(desc->ssm_state);
  auto* qkv_scratch_ptr = static_cast<__half*>(desc->qkv_conv_scratch);
  auto* out_ptr = static_cast<__half*>(desc->output);

  // ---- Stage 1: Causal Conv1D + SiLU + Conv State Update ----
  const int32_t num_c_blocks = ceil_div(conv_dim, 256);
  const int64_t conv_seq_ctas =
      static_cast<int64_t>(num_c_blocks) * desc->num_seqs;
  if (conv_seq_ctas > static_cast<int64_t>(INT_MAX)) {
    onecat::detail::set_last_error(
        "onecat_gdp_forward: conv1d grid exceeds INT_MAX");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (desc->conv_kernel == 4) {
    const bool cw_aligned8 =
        (reinterpret_cast<uintptr_t>(cw_ptr) & 7u) == 0u;
    const bool use_parallel_prefill =
        (desc->out_state_slots == nullptr) && !alias_qkv &&
        (static_cast<int64_t>(desc->num_tokens) >
         static_cast<int64_t>(desc->num_seqs) * 32) &&
        (num_c_blocks <= 65535);
    if (use_parallel_prefill) {
      const dim3 pgrid(
          static_cast<unsigned int>(
              ceil_div(desc->num_tokens, kConvPrefillTileT)),
          static_cast<unsigned int>(num_c_blocks));
      gdp_conv1d_k4_prefill_kernel<<<pgrid, 256, 0, cu_stream>>>(
          qkv_raw_ptr, cw_ptr, cb_ptr, conv_st_ptr, desc->state_slots,
          desc->query_start_loc, qkv_scratch_ptr, desc->num_seqs,
          desc->num_tokens, conv_dim, qkv_stride, cw_aligned8);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_gdp_forward(conv1d_k4_prefill)");
      if (st != ONECAT_OK) {
        return st;
      }
      gdp_update_conv_state_kernel<<<static_cast<unsigned int>(conv_seq_ctas),
                                     256, 0, cu_stream>>>(
          qkv_raw_ptr, conv_st_ptr, desc->state_slots, nullptr,
          desc->query_start_loc, desc->num_seqs, conv_dim, qkv_stride, 3,
          num_c_blocks);
      st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_gdp_forward(update_conv_state_k4)");
      if (st != ONECAT_OK) {
        return st;
      }
    } else {
      gdp_conv1d_k4_seq_kernel<<<static_cast<unsigned int>(conv_seq_ctas), 256,
                                 0, cu_stream>>>(
          qkv_raw_ptr, cw_ptr, cb_ptr, conv_st_ptr, desc->state_slots,
          desc->out_state_slots, desc->query_start_loc, qkv_scratch_ptr,
          desc->num_seqs, conv_dim, qkv_stride, num_c_blocks, cw_aligned8);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_gdp_forward(conv1d_k4_seq)");
      if (st != ONECAT_OK) {
        return st;
      }
    }
  } else {
    gdp_conv1d_general_kernel<<<static_cast<unsigned int>(conv_seq_ctas), 256,
                                0, cu_stream>>>(
        qkv_raw_ptr, cw_ptr, cb_ptr, conv_st_ptr, desc->state_slots,
        desc->query_start_loc, qkv_scratch_ptr, desc->num_seqs, conv_dim,
        qkv_stride, desc->conv_kernel, num_c_blocks);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gdp_forward(conv1d_general)");
    if (st != ONECAT_OK) {
      return st;
    }
    if (desc->conv_kernel > 1) {
      gdp_update_conv_state_kernel<<<static_cast<unsigned int>(conv_seq_ctas),
                                     256, 0, cu_stream>>>(
          qkv_raw_ptr, conv_st_ptr, desc->state_slots, desc->out_state_slots,
          desc->query_start_loc, desc->num_seqs, conv_dim, qkv_stride,
          desc->conv_kernel - 1, num_c_blocks);
      st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_gdp_forward(update_conv_state_general)");
      if (st != ONECAT_OK) {
        return st;
      }
    }
  }

  // ---- Stage 2: Rank-R Householder GDP Recurrence ----
  const bool ssm_aligned16 =
      (reinterpret_cast<uintptr_t>(ssm_ptr) & 15u) == 0u;
  const bool ssm_aligned8 =
      (reinterpret_cast<uintptr_t>(ssm_ptr) & 7u) == 0u;
  const bool scratch_aligned8 =
      ((conv_dim & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(qkv_scratch_ptr) & 7u) == 0u);
  const bool scratch_aligned4 =
      ((conv_dim & 1) == 0) &&
      ((reinterpret_cast<uintptr_t>(qkv_scratch_ptr) & 3u) == 0u);

  if (desc->k_head_dim == 128 && ssm_aligned16 && scratch_aligned8) {
    OnecatStatus st = launch_gdp_recurrence_vec<128>(
        qkv_scratch_ptr, decay_ptr, beta_ptr, alog_ptr, desc->dt_bias, ssm_ptr,
        desc->state_slots, desc->out_state_slots, desc->query_start_loc,
        desc->o_f32_scratch, out_ptr, desc->num_seqs, desc->num_k_heads,
        desc->num_v_heads, desc->v_head_dim, desc->householder_rank, conv_dim,
        decay_stride, beta_stride, out_stride, qk_l2_eps,
        desc->decay_lower_bound, clamp_decay, desc->dt_bias_fp32, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  } else if (desc->k_head_dim == 64 && ssm_aligned8 && scratch_aligned4) {
    OnecatStatus st = launch_gdp_recurrence_vec<64>(
        qkv_scratch_ptr, decay_ptr, beta_ptr, alog_ptr, desc->dt_bias, ssm_ptr,
        desc->state_slots, desc->out_state_slots, desc->query_start_loc,
        desc->o_f32_scratch, out_ptr, desc->num_seqs, desc->num_k_heads,
        desc->num_v_heads, desc->v_head_dim, desc->householder_rank, conv_dim,
        decay_stride, beta_stride, out_stride, qk_l2_eps,
        desc->decay_lower_bound, clamp_decay, desc->dt_bias_fp32, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  } else {
    const size_t smem_bytes =
        static_cast<size_t>(desc->k_head_dim) * sizeof(float);
    if (smem_bytes > 49152u) {
      onecat::detail::set_last_error(
          "onecat_gdp_forward: k_head_dim=%d exceeds 48KiB SMEM fallback limit",
          desc->k_head_dim);
      return ONECAT_ERR_UNSUPPORTED;
    }
    const int64_t gen_ctas = static_cast<int64_t>(desc->num_seqs) *
                             desc->num_v_heads * desc->v_head_dim;
    if (gen_ctas > static_cast<int64_t>(INT_MAX)) {
      onecat::detail::set_last_error(
          "onecat_gdp_forward: general recurrence grid exceeds INT_MAX");
      return ONECAT_ERR_INVALID_ARG;
    }
    gdp_recurrence_general_kernel<<<static_cast<unsigned int>(gen_ctas), 32,
                                    smem_bytes, cu_stream>>>(
        qkv_scratch_ptr, decay_ptr, beta_ptr, alog_ptr, desc->dt_bias, ssm_ptr,
        desc->state_slots, desc->out_state_slots, desc->query_start_loc,
        desc->o_f32_scratch, out_ptr, desc->num_k_heads, desc->num_v_heads,
        desc->k_head_dim, desc->v_head_dim, desc->householder_rank, conv_dim,
        decay_stride, beta_stride, out_stride, qk_l2_eps,
        desc->decay_lower_bound, clamp_decay, desc->dt_bias_fp32);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gdp_forward(recurrence_general)");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  // ---- Stage 3: Fused Gated RMSNorm ----
  if (desc->num_v_heads > 65535) {
    onecat::detail::set_last_error(
        "onecat_gdp_forward: num_v_heads exceeds 65535 grid limit");
    return ONECAT_ERR_INVALID_ARG;
  }
  const dim3 norm_grid(static_cast<unsigned int>(desc->num_tokens),
                       static_cast<unsigned int>(desc->num_v_heads));
  if (desc->v_head_dim == 64) {
    gdp_gated_rmsnorm_kernel<64><<<norm_grid, 32, 0, cu_stream>>>(
        desc->o_f32_scratch, gate_z_ptr, nw_ptr, desc->state_slots,
        desc->query_start_loc, out_ptr, desc->num_seqs, desc->num_v_heads, 64,
        z_stride, out_stride, rms_eps, desc->norm_before_gate,
        desc->per_channel_norm_weight);
  } else if (desc->v_head_dim == 128) {
    gdp_gated_rmsnorm_kernel<128><<<norm_grid, 32, 0, cu_stream>>>(
        desc->o_f32_scratch, gate_z_ptr, nw_ptr, desc->state_slots,
        desc->query_start_loc, out_ptr, desc->num_seqs, desc->num_v_heads, 128,
        z_stride, out_stride, rms_eps, desc->norm_before_gate,
        desc->per_channel_norm_weight);
  } else {
    gdp_gated_rmsnorm_kernel<0><<<norm_grid, 32, 0, cu_stream>>>(
        desc->o_f32_scratch, gate_z_ptr, nw_ptr, desc->state_slots,
        desc->query_start_loc, out_ptr, desc->num_seqs, desc->num_v_heads,
        desc->v_head_dim, z_stride, out_stride, rms_eps, desc->norm_before_gate,
        desc->per_channel_norm_weight);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gdp_forward(gated_rmsnorm)");
}

}  // extern "C"
