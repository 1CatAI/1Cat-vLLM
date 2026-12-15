// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — SM70 Relative-Bias Paged Attention, Log-Scaling Tau,
// Per-Head L2-Clip (Q/R/K), Param-Free V-Norm, and Gate+Sink Epilogue.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory spills (lmem == 0), regs <= 128, CUDA-Graph safe.

#include "paged_attn_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_max;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

constexpr int kRelWarps = 4;
constexpr int kRelThreads = kRelWarps * 32;  // 128
constexpr int kMaxGeneralHeadDim = 256;
constexpr int kMaxDRel = 64;

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
__device__ __forceinline__ uint8_t rel_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) {
    return 0u;
  }
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// 1. Per-Token Global Log-Scaling Tau
//    tau[t] = 1.0 + alpha * ln(max((pos[t] + 1) / n_floor, 1.0))
// ============================================================================

__global__ __launch_bounds__(256, 2) void attn_log_scaling_tau_kernel(
    const int32_t* __restrict__ positions, float* __restrict__ out_tau,
    int32_t num_tokens, float inv_n_floor, float alpha) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= num_tokens) {
    return;
  }
  const float ratio =
      fmaxf(static_cast<float>(positions[idx] + 1) * inv_n_floor, 1.0f);
  out_tau[idx] = 1.0f + alpha * logf(ratio);
}

// ============================================================================
// 2. Per-Head Q & R L2-Clip + Scale + Optional Global Tau
// ============================================================================

__global__ __launch_bounds__(128, 2) void attn_qr_l2_clip_scale_kernel(
    half* __restrict__ q_inout, half* __restrict__ r_inout,
    const half* __restrict__ q_scale, const half* __restrict__ r_scale,
    const float* __restrict__ tau_fp32, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t d_rel, float qk_thr, float rel_thr, float eps,
    bool q_per_head_only, bool r_per_head_only) {
  const int32_t warp_global =
      static_cast<int32_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  const int32_t total = num_tokens * num_q_heads;
  if (warp_global >= total) {
    return;
  }
  const int32_t tok = warp_global / num_q_heads;
  const int32_t head = warp_global - tok * num_q_heads;
  const float tau = (tau_fp32 != nullptr) ? tau_fp32[tok] : 1.0f;
  const bool has_tau = (tau_fp32 != nullptr);

  // Q per-head scale + L2-clip + optional tau.
  {
    half* q_row = q_inout + static_cast<int64_t>(warp_global) * head_dim;
    const half* qs_row =
        (q_scale != nullptr)
            ? (q_per_head_only ? (q_scale + head)
                               : (q_scale +
                                  static_cast<int64_t>(head) * head_dim))
            : nullptr;
    float ss = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
      float x = __half2float(q_row[d]);
      if (qs_row != nullptr) {
        x *= __half2float(q_per_head_only ? qs_row[0] : qs_row[d]);
      }
      ss += x * x;
    }
    ss = warp_reduce_sum(ss);
    const float norm = (ss > 0.0f) ? sqrtf(ss) : 0.0f;
    const float cf =
        (qk_thr > 0.0f) ? fminf(qk_thr / (norm + eps), 1.0f) : 1.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
      float x = __half2float(q_row[d]);
      if (qs_row != nullptr) {
        x *= __half2float(q_per_head_only ? qs_row[0] : qs_row[d]);
      }
      float y = x * cf;
      if (has_tau) {
        y = __half2float(__float2half_rn(y)) * tau;
      }
      q_row[d] = __float2half_rn(y);
    }
  }

  // R per-head scale + L2-clip + optional tau.
  if (r_inout != nullptr && d_rel > 0) {
    half* r_row = r_inout + static_cast<int64_t>(warp_global) * d_rel;
    const half* rs_row =
        (r_scale != nullptr)
            ? (r_per_head_only ? (r_scale + head)
                               : (r_scale +
                                  static_cast<int64_t>(head) * d_rel))
            : nullptr;
    float ss = 0.0f;
    for (int32_t d = lane; d < d_rel; d += 32) {
      float x = __half2float(r_row[d]);
      if (rs_row != nullptr) {
        x *= __half2float(r_per_head_only ? rs_row[0] : rs_row[d]);
      }
      ss += x * x;
    }
    ss = warp_reduce_sum(ss);
    const float norm = (ss > 0.0f) ? sqrtf(ss) : 0.0f;
    const float cf =
        (rel_thr > 0.0f) ? fminf(rel_thr / (norm + eps), 1.0f) : 1.0f;
    for (int32_t d = lane; d < d_rel; d += 32) {
      float x = __half2float(r_row[d]);
      if (rs_row != nullptr) {
        x *= __half2float(r_per_head_only ? rs_row[0] : rs_row[d]);
      }
      float y = x * cf;
      if (has_tau) {
        y = __half2float(__float2half_rn(y)) * tau;
      }
      r_row[d] = __float2half_rn(y);
    }
  }
}

// ============================================================================
// 3. Per-Head K L2-Clip + Param-Free V RMSNorm + Paged KV Write (FP16/FP8/INT8)
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 2) void attn_kv_clip_norm_write_kernel(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t num_tokens, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, float qk_thr, float eps,
    bool norm_v) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = threadIdx.x;
  if (tok >= num_tokens || kvh >= num_kv_heads) {
    return;
  }
  const int32_t slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  __shared__ float s_buf[kMaxGeneralHeadDim];
  __shared__ float s_warp[4];

  const int64_t in_base =
      (static_cast<int64_t>(tok) * num_kv_heads + kvh) * head_dim;
  const int32_t block_idx = slot / block_size;
  const int32_t block_off = slot - block_idx * block_size;
  const int64_t slot_head_idx =
      (static_cast<int64_t>(block_idx) * block_size + block_off) *
          num_kv_heads +
      kvh;
  const int64_t kv_base = slot_head_idx * head_dim;

  // Step A: K L2-clip into s_buf (rounded to FP16 as v1.6.1).
  float k_ss = 0.0f;
  for (int32_t d = tid; d < head_dim; d += 128) {
    const float x = __half2float(k_in[in_base + d]);
    s_buf[d] = x;
    k_ss += x * x;
  }
  k_ss = block_reduce_sum<4>(k_ss, s_warp);
  const float k_norm = (k_ss > 0.0f) ? sqrtf(k_ss) : 0.0f;
  const float k_cf =
      (qk_thr > 0.0f) ? fminf(qk_thr / (k_norm + eps), 1.0f) : 1.0f;

  if constexpr (kCodec == ONECAT_KV_FP16) {
    auto* k_dst = static_cast<half*>(k_cache) + kv_base;
    for (int32_t d = tid; d < head_dim; d += 128) {
      k_dst[d] = __float2half_rn(s_buf[d] * k_cf);
    }
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    auto* k_dst = static_cast<int8_t*>(k_cache) + kv_base;
    float amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      const float v = __half2float(__float2half_rn(s_buf[d] * k_cf));
      s_buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max<4>(amax, s_warp);
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-6f);
    const float inv_sc = 1.0f / sc;
    for (int32_t d = tid; d < head_dim; d += 128) {
      float qv = rintf(s_buf[d] * inv_sc);
      qv = fminf(fmaxf(qv, -127.0f), 127.0f);
      k_dst[d] = static_cast<int8_t>(static_cast<int32_t>(qv));
    }
    if (tid == 0) {
      k_scales[slot_head_idx] = sc;
    }
  } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
    auto* k_dst = static_cast<uint8_t*>(k_cache) + kv_base;
    float amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      const float v = __half2float(__float2half_rn(s_buf[d] * k_cf));
      s_buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max<4>(amax, s_warp);
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-6f);
    const float inv_sc = 1.0f / sc;
    for (int32_t d = tid; d < head_dim; d += 128) {
      k_dst[d] = rel_fp32_to_fp8_e4m3fn(s_buf[d] * inv_sc);
    }
    if (tid == 0) {
      k_scales[slot_head_idx] = sc;
    }
  }
  __syncthreads();

  // Step B: V param-free RMSNorm + KV write.
  float v_ss = 0.0f;
  for (int32_t d = tid; d < head_dim; d += 128) {
    const float x = __half2float(v_in[in_base + d]);
    s_buf[d] = x;
    v_ss += x * x;
  }
  float v_scale_norm = 1.0f;
  if (norm_v) {
    v_ss = block_reduce_sum<4>(v_ss, s_warp);
    v_scale_norm = rsqrtf(v_ss / static_cast<float>(head_dim) + eps);
  }

  if constexpr (kCodec == ONECAT_KV_FP16) {
    auto* v_dst = static_cast<half*>(v_cache) + kv_base;
    for (int32_t d = tid; d < head_dim; d += 128) {
      v_dst[d] = __float2half_rn(s_buf[d] * v_scale_norm);
    }
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    auto* v_dst = static_cast<int8_t*>(v_cache) + kv_base;
    float amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      const float v = __half2float(__float2half_rn(s_buf[d] * v_scale_norm));
      s_buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max<4>(amax, s_warp);
    const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-6f);
    const float inv_sc = 1.0f / sc;
    for (int32_t d = tid; d < head_dim; d += 128) {
      float qv = rintf(s_buf[d] * inv_sc);
      qv = fminf(fmaxf(qv, -127.0f), 127.0f);
      v_dst[d] = static_cast<int8_t>(static_cast<int32_t>(qv));
    }
    if (tid == 0) {
      v_scales[slot_head_idx] = sc;
    }
  } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
    auto* v_dst = static_cast<uint8_t*>(v_cache) + kv_base;
    float amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      const float v = __half2float(__float2half_rn(s_buf[d] * v_scale_norm));
      s_buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max<4>(amax, s_warp);
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-6f);
    const float inv_sc = 1.0f / sc;
    for (int32_t d = tid; d < head_dim; d += 128) {
      v_dst[d] = rel_fp32_to_fp8_e4m3fn(s_buf[d] * inv_sc);
    }
    if (tid == 0) {
      v_scales[slot_head_idx] = sc;
    }
  }
}

// ============================================================================
// 4. Relative-Bias Paged GQA Attention (Split-K Decode/Verify + Prefill)
// ============================================================================

template <OnecatKvCodec kCodec>
__device__ __forceinline__ float load_kv_elem(const void* cache,
                                              const float* scales,
                                              int64_t slot_head_idx,
                                              int32_t head_dim, int32_t d) {
  const int64_t off = slot_head_idx * head_dim + d;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    return __half2float(static_cast<const half*>(cache)[off]);
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return static_cast<float>(static_cast<const int8_t*>(cache)[off]) *
           scales[slot_head_idx];
  } else {
    return fp8_e4m3fn_to_f32(static_cast<const uint8_t*>(cache)[off]) *
           scales[slot_head_idx];
  }
}

// Fast D=128 zero-spill kernel: 4 scalar regs per lane (q0..q3, o0..o3).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(kRelThreads, 2) void rel_paged_attn_d128_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output,
    float* __restrict__ o_part, float* __restrict__ lse_part, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t block_size_shift, int32_t sliding_window, float softmax_scale,
    int32_t num_splits) {
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t total_th = num_tokens * num_q_heads;
  if (th >= total_th || split >= num_splits) {
    return;
  }

  const int32_t tok = th / num_q_heads;
  const int32_t qh = th - tok * num_q_heads;
  const int32_t kv_group = num_q_heads / num_kv_heads;
  const int32_t kvh = qh / kv_group;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t seqlen = seq_lens[seq];
  const int32_t pos_q = seqlen - q_len + (tok - q_start);
  const int32_t kv_hi = min(pos_q + 1, seqlen);
  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;
  const int32_t kv_span = kv_hi - kv_lo;

  if (kv_span <= 0) {
    if (num_splits == 1) {
      output[static_cast<int64_t>(th) * 128LL + tid] = __float2half_rn(0.0f);
    } else if (tid == 0) {
      lse_part[static_cast<int64_t>(th) * num_splits + split] = -INFINITY;
    }
    return;
  }

  const int32_t chunk = (kv_span + num_splits - 1) / num_splits;
  const int32_t k_begin = kv_lo + split * chunk;
  const int32_t k_end = min(kv_hi, k_begin + chunk);
  if (k_begin >= k_end) {
    if (num_splits > 1 && tid == 0) {
      lse_part[static_cast<int64_t>(th) * num_splits + split] = -INFINITY;
    }
    return;
  }

  __shared__ float s_r[kMaxDRel];
  __shared__ float s_o[kRelWarps][128];
  __shared__ float s_m[kRelWarps];
  __shared__ float s_l[kRelWarps];

  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
  if (use_rel && tid < d_rel && tid < kMaxDRel) {
    s_r[tid] = __half2float(r_in[static_cast<int64_t>(th) * d_rel + tid]);
  }
  __syncthreads();

  const half* q_row = q_in + static_cast<int64_t>(th) * 128LL;
  const float q0 = __half2float(q_row[lane + 0]) * softmax_scale;
  const float q1 = __half2float(q_row[lane + 32]) * softmax_scale;
  const float q2 = __half2float(q_row[lane + 64]) * softmax_scale;
  const float q3 = __half2float(q_row[lane + 96]) * softmax_scale;

  float o0 = 0.0f;
  float o1 = 0.0f;
  float o2 = 0.0f;
  float o3 = 0.0f;
  float m_w = -INFINITY;
  float l_w = 0.0f;

  const int32_t* bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t pos_k = k_begin + warp; pos_k < k_end; pos_k += kRelWarps) {
    int32_t logical_blk = 0;
    int32_t blk_off = 0;
    kv_pos_to_block_off(pos_k, block_size, block_size_shift, logical_blk,
                        blk_off);
    const int32_t phys_blk = bt_row[logical_blk];
    const int64_t slot_head_idx =
        (static_cast<int64_t>(phys_blk) * block_size + blk_off) * num_kv_heads +
        kvh;

    float k0 = load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128,
                                    lane + 0);
    float k1 = load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128,
                                    lane + 32);
    float k2 = load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128,
                                    lane + 64);
    float k3 = load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128,
                                    lane + 96);
    float score = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);

    const int32_t dist = pos_q - pos_k;
    if (use_rel && dist >= 0 && dist < rel_extent) {
      float rb = 0.0f;
      for (int32_t j = lane; j < d_rel; j += 32) {
        rb += s_r[j] *
              __half2float(rel_proj[static_cast<int64_t>(j) * rel_extent + dist]);
      }
      rb = warp_reduce_sum(rb);
      score += __half2float(__float2half_rn(rb));
    }

    const float new_m = fmaxf(m_w, score);
    const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
    const float p = expf(score - new_m);
    l_w = l_w * alpha + p;
    m_w = new_m;

    float v0 = load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128,
                                    lane + 0);
    float v1 = load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128,
                                    lane + 32);
    float v2 = load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128,
                                    lane + 64);
    float v3 = load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128,
                                    lane + 96);
    o0 = fmaf(o0, alpha, p * v0);
    o1 = fmaf(o1, alpha, p * v1);
    o2 = fmaf(o2, alpha, p * v2);
    o3 = fmaf(o3, alpha, p * v3);
  }

  s_o[warp][lane + 0] = o0;
  s_o[warp][lane + 32] = o1;
  s_o[warp][lane + 64] = o2;
  s_o[warp][lane + 96] = o3;
  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  __syncthreads();

  // Merge the 4 warps: thread `tid` owns dimension `d = tid`.
  float m_all = -INFINITY;
#pragma unroll
  for (int w = 0; w < kRelWarps; ++w) {
    m_all = fmaxf(m_all, s_m[w]);
  }
  float l_all = 0.0f;
  float o_sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kRelWarps; ++w) {
    if (s_l[w] > 0.0f) {
      const float fac = expf(s_m[w] - m_all);
      l_all += s_l[w] * fac;
      o_sum += s_o[w][tid] * fac;
    }
  }

  const float o_norm = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
  const float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;

  if (num_splits == 1) {
    float val = o_norm;
    if (gate != nullptr) {
      val *= sigmoid_f32(__half2float(gate[static_cast<int64_t>(th) * 128LL + tid]));
    }
    if (sinks != nullptr) {
      val *= sigmoid_f32(lse - __half2float(sinks[th]));
    }
    output[static_cast<int64_t>(th) * 128LL + tid] = __float2half_rn(val);
  } else {
    const int64_t part_idx = static_cast<int64_t>(th) * num_splits + split;
    o_part[part_idx * 128LL + tid] = o_norm;
    if (tid == 0) {
      lse_part[part_idx] = lse;
    }
  }
}

// General head_dim <= 256 zero-spill kernel (for synthetic tests / non-128 dims).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(kRelThreads, 2) void rel_paged_attn_general_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, int32_t d_rel, int32_t rel_extent,
    int32_t block_size, int32_t block_size_shift, int32_t sliding_window,
    float softmax_scale) {
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t total_th = num_tokens * num_q_heads;
  if (th >= total_th) {
    return;
  }

  const int32_t tok = th / num_q_heads;
  const int32_t qh = th - tok * num_q_heads;
  const int32_t kv_group = num_q_heads / num_kv_heads;
  const int32_t kvh = qh / kv_group;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t seqlen = seq_lens[seq];
  const int32_t pos_q = seqlen - q_len + (tok - q_start);
  const int32_t kv_hi = min(pos_q + 1, seqlen);
  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;
  if (kv_hi <= kv_lo) {
    for (int32_t d = tid; d < head_dim; d += kRelThreads) {
      output[static_cast<int64_t>(th) * head_dim + d] = __float2half_rn(0.0f);
    }
    return;
  }

  __shared__ float s_q[kMaxGeneralHeadDim];
  __shared__ float s_r[kMaxDRel];
  __shared__ float s_o[kRelWarps][kMaxGeneralHeadDim];
  __shared__ float s_m[kRelWarps];
  __shared__ float s_l[kRelWarps];

  const half* q_row = q_in + static_cast<int64_t>(th) * head_dim;
  for (int32_t d = tid; d < head_dim; d += kRelThreads) {
    s_q[d] = __half2float(q_row[d]) * softmax_scale;
  }
  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
  if (use_rel && tid < d_rel && tid < kMaxDRel) {
    s_r[tid] = __half2float(r_in[static_cast<int64_t>(th) * d_rel + tid]);
  }
  for (int32_t d = lane; d < head_dim; d += 32) {
    s_o[warp][d] = 0.0f;
  }
  __syncthreads();

  float m_w = -INFINITY;
  float l_w = 0.0f;
  const int32_t* bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t pos_k = kv_lo + warp; pos_k < kv_hi; pos_k += kRelWarps) {
    int32_t logical_blk = 0;
    int32_t blk_off = 0;
    kv_pos_to_block_off(pos_k, block_size, block_size_shift, logical_blk,
                        blk_off);
    const int32_t phys_blk = bt_row[logical_blk];
    const int64_t slot_head_idx =
        (static_cast<int64_t>(phys_blk) * block_size + blk_off) * num_kv_heads +
        kvh;

    float qk = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
      qk += s_q[d] *
            load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, head_dim, d);
    }
    float score = warp_reduce_sum(qk);

    const int32_t dist = pos_q - pos_k;
    if (use_rel && dist >= 0 && dist < rel_extent) {
      float rb = 0.0f;
      for (int32_t j = lane; j < d_rel; j += 32) {
        rb += s_r[j] *
              __half2float(rel_proj[static_cast<int64_t>(j) * rel_extent + dist]);
      }
      rb = warp_reduce_sum(rb);
      score += __half2float(__float2half_rn(rb));
    }

    const float new_m = fmaxf(m_w, score);
    const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
    const float p = expf(score - new_m);
    l_w = l_w * alpha + p;
    m_w = new_m;

    for (int32_t d = lane; d < head_dim; d += 32) {
      const float vv =
          load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, head_dim, d);
      s_o[warp][d] = fmaf(s_o[warp][d], alpha, p * vv);
    }
  }
  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  __syncthreads();

  float m_all = -INFINITY;
#pragma unroll
  for (int w = 0; w < kRelWarps; ++w) {
    m_all = fmaxf(m_all, s_m[w]);
  }
  float l_all = 0.0f;
#pragma unroll
  for (int w = 0; w < kRelWarps; ++w) {
    if (s_l[w] > 0.0f) {
      l_all += s_l[w] * expf(s_m[w] - m_all);
    }
  }
  const float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
  const float sink_scale =
      (sinks != nullptr) ? sigmoid_f32(lse - __half2float(sinks[th])) : 1.0f;

  for (int32_t d = tid; d < head_dim; d += kRelThreads) {
    float o_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kRelWarps; ++w) {
      if (s_l[w] > 0.0f) {
        o_sum += s_o[w][d] * expf(s_m[w] - m_all);
      }
    }
    float val = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
    if (gate != nullptr) {
      val *= sigmoid_f32(
          __half2float(gate[static_cast<int64_t>(th) * head_dim + d]));
    }
    val *= sink_scale;
    output[static_cast<int64_t>(th) * head_dim + d] = __float2half_rn(val);
  }
}

__global__ __launch_bounds__(128, 2) void rel_paged_attn_combine_d128_kernel(
    const float* __restrict__ o_part, const float* __restrict__ lse_part,
    const half* __restrict__ gate, const half* __restrict__ sinks,
    half* __restrict__ output, int32_t total_th, int32_t num_splits) {
  const int32_t th = static_cast<int32_t>(blockIdx.x);
  const int32_t d = threadIdx.x;
  if (th >= total_th || d >= 128) {
    return;
  }

  const int64_t base_split = static_cast<int64_t>(th) * num_splits;
  float m_all = -INFINITY;
  for (int32_t s = 0; s < num_splits; ++s) {
    m_all = fmaxf(m_all, lse_part[base_split + s]);
  }
  if (m_all == -INFINITY) {
    output[static_cast<int64_t>(th) * 128LL + d] = __float2half_rn(0.0f);
    return;
  }

  float l_all = 0.0f;
  float o_sum = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ls = lse_part[base_split + s];
    if (ls > -1e30f) {
      const float w = expf(ls - m_all);
      l_all += w;
      o_sum += w * o_part[(base_split + s) * 128LL + d];
    }
  }
  float val = (l_all > 0.0f) ? (o_sum / l_all) : 0.0f;
  const float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
  if (gate != nullptr) {
    val *= sigmoid_f32(__half2float(gate[static_cast<int64_t>(th) * 128LL + d]));
  }
  if (sinks != nullptr) {
    val *= sigmoid_f32(lse - __half2float(sinks[th]));
  }
  output[static_cast<int64_t>(th) * 128LL + d] = __float2half_rn(val);
}

#include "rel_paged_attn_tq8.cuh"

// ============================================================================
// 5. Volta SM70 HMMA884 TensorCore Prefill Kernel for D=128 (max_q_len >= 16)
//    Tile: BM=32, BN=32, 4 warps (128 threads), static SMEM ~24 KiB,
//    single-accumulator unroll(1) QK/PV -> regs <= 128 AND lmem == 0B!
// ============================================================================

__device__ __forceinline__ float rel_bias_dot(
    const __half* __restrict__ s_r_row, const __half* __restrict__ rel_proj,
    int32_t d_rel, int32_t rel_extent, int32_t dist) {
  if (dist < 0 || dist >= rel_extent) {
    return 0.0f;
  }
  float rb = 0.0f;
#pragma unroll 1
  for (int32_t j = 0; j < d_rel; ++j) {
    rb = fmaf(
        __half2float(s_r_row[j]),
        __half2float(__ldg(rel_proj + static_cast<int64_t>(j) * rel_extent +
                           dist)),
        rb);
  }
  return __half2float(__float2half_rn(rb));
}

__device__ __forceinline__ void rel_qk_accumulate_d128(
    MmaTile8x32& s_acc, const __half* __restrict__ s_q,
    const __half* __restrict__ s_kv, int32_t q_row, int32_t k_row) {
  const __half* q_row_ptr = s_q + q_row * 128;
  const __half* k_row_ptr = s_kv + k_row * 128;
  const int32_t qm = swizzle_c4(q_row, 0);
  const int32_t km = swizzle_c4(k_row, 0);
#pragma unroll 1
  for (int32_t dc4 = 0; dc4 < 32; ++dc4) {
    const uint2 qa = *reinterpret_cast<const uint2*>(q_row_ptr + (dc4 ^ qm) * 4);
    const uint2 kb = *reinterpret_cast<const uint2*>(k_row_ptr + (dc4 ^ km) * 4);
    s_acc.mma_rc(qa.x, qa.y, kb.x, kb.y);
  }
}

__device__ __forceinline__ void rel_pv_accumulate_d128(
    FlashOAccum<128>& o_acc, const __half* __restrict__ s_p_row,
    const __half* __restrict__ s_kv, int32_t base_c4, int32_t v_k_sub) {
#pragma unroll 1
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 128;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_ptr + ((16 + base_c4) ^ vm) * 4);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_ptr + ((24 + base_c4) ^ vm) * 4);
    o_acc.t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    o_acc.t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    o_acc.t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    o_acc.t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  }
}

struct RelPrefillD128Params {
  const __half* q_in;
  const __half* r_in;
  const __half* rel_proj;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  const __half* gate;
  const __half* sinks;
  __half* output;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t d_rel;
  int32_t rel_extent;
  int32_t block_size;
  int32_t block_size_shift;
  int32_t sliding_window;
  float softmax_scale;
};

__device__ __forceinline__ float rel_score_elem(
    bool ok, float raw_dot, float ks, bool tile_has_rel,
    const __half* __restrict__ s_r_row, const __half* __restrict__ rel_proj,
    int32_t d_rel, int32_t rel_extent, int32_t dist) {
  if (!ok) return -FLT_MAX;
  constexpr float kLog2E = 1.44269504088896340736f;
  float sc = raw_dot * ks;
  if (tile_has_rel) {
    sc += rel_bias_dot(s_r_row, rel_proj, d_rel, rel_extent, dist) * kLog2E;
  }
  return sc;
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ float rel_softmax_row_step(
    int32_t row, int32_t c0, float v0, float v1, float v4, float v5,
    int32_t kv0, int32_t kv1, int32_t kv4, int32_t kv5, bool vld0, bool vld1,
    bool vld4, bool vld5, float ks0, float ks1, float ks4, float ks5,
    bool tile_has_rel, const int32_t* __restrict__ s_q_lo,
    const int32_t* __restrict__ s_q_hi, const int32_t* __restrict__ s_q_pos,
    const __half (&s_r)[32][kMaxDRel], const __half* __restrict__ rel_proj,
    int32_t d_rel, int32_t rel_extent, const float* __restrict__ s_vs,
    __half (&s_p)[32][40], float& m_row, float& l_row) {
  const int32_t lo = s_q_lo[row];
  const int32_t hi = s_q_hi[row];
  const int32_t pos = s_q_pos[row];
  const bool ok0 = vld0 && (kv0 >= lo) && (kv0 < hi);
  const bool ok1 = vld1 && (kv1 >= lo) && (kv1 < hi);
  const bool ok4 = vld4 && (kv4 >= lo) && (kv4 < hi);
  const bool ok5 = vld5 && (kv5 >= lo) && (kv5 < hi);
  const float s0 = rel_score_elem(ok0, v0, ks0, tile_has_rel, s_r[row],
                                  rel_proj, d_rel, rel_extent, pos - kv0);
  const float s1 = rel_score_elem(ok1, v1, ks1, tile_has_rel, s_r[row],
                                  rel_proj, d_rel, rel_extent, pos - kv1);
  const float s4 = rel_score_elem(ok4, v4, ks4, tile_has_rel, s_r[row],
                                  rel_proj, d_rel, rel_extent, pos - kv4);
  const float s5 = rel_score_elem(ok5, v5, ks5, tile_has_rel, s_r[row],
                                  rel_proj, d_rel, rel_extent, pos - kv5);
  const float tmax = row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
  const bool has_v = (tmax > -1e30f);
  const float m_new = has_v ? fmaxf(m_row, tmax) : m_row;
  const float alpha =
      has_v ? ((l_row > 0.0f) ? fast_exp2(m_row - m_new) : 0.0f) : 1.0f;
  const float p0 = (has_v && ok0) ? fast_exp2(s0 - m_new) : 0.0f;
  const float p1 = (has_v && ok1) ? fast_exp2(s1 - m_new) : 0.0f;
  const float p4 = (has_v && ok4) ? fast_exp2(s4 - m_new) : 0.0f;
  const float p5 = (has_v && ok5) ? fast_exp2(s5 - m_new) : 0.0f;
  const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
  if (has_v) {
    l_row = l_row * alpha + tile_l;
    m_row = m_new;
  }
  if constexpr (kCodec == ONECAT_KV_FP16) {
    *reinterpret_cast<half2*>(&s_p[row][c0 + 0]) = __floats2half2_rn(p0, p1);
    *reinterpret_cast<half2*>(&s_p[row][c0 + 4]) = __floats2half2_rn(p4, p5);
  } else {
    *reinterpret_cast<half2*>(&s_p[row][c0 + 0]) =
        __floats2half2_rn(p0 * s_vs[c0 + 0], p1 * s_vs[c0 + 1]);
    *reinterpret_cast<half2*>(&s_p[row][c0 + 4]) =
        __floats2half2_rn(p4 * s_vs[c0 + 4], p5 * s_vs[c0 + 5]);
  }
  return alpha;
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 2) void rel_paged_attn_prefill_d128_kernel(
    RelPrefillD128Params p) {
  constexpr int32_t kBM = 32;
  constexpr int32_t kBN = 32;
  constexpr int32_t kThreads = 128;
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kLn2 = 0.69314718055994530942f;

  __shared__ alignas(16) __half s_q[kBM][128];
  __shared__ alignas(16) __half s_kv[kBN][128];
  __shared__ alignas(16) __half s_p[kBM][40];
  __shared__ alignas(16) __half s_r[kBM][kMaxDRel];
  __shared__ int64_t s_slot_head[kBN];
  __shared__ float s_ks[kBN];
  __shared__ float s_vs[kBN];
  __shared__ uint8_t s_valid[kBN];
  __shared__ int32_t s_q_lo[kBM];
  __shared__ int32_t s_q_hi[kBM];
  __shared__ int32_t s_q_pos[kBM];
  __shared__ float s_sink[kBM];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile_base =
      ((static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y)) *
      kBM;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t q_start = __ldg(p.query_start_loc + seq);
  const int32_t q_len = __ldg(p.query_start_loc + seq + 1) - q_start;
  if (q_tile_base >= q_len) return;

  const int32_t kv_len = __ldg(p.seq_lens + seq);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_min = prefix_len + q_tile_base;
  const int32_t q_pos_max = prefix_len + (min(q_len, q_tile_base + kBM) - 1);
  const int32_t tile_kv_lo =
      (p.sliding_window > 0) ? max(0, q_pos_min - p.sliding_window + 1) : 0;
  const int32_t tile_kv_hi = min(kv_len, q_pos_max + 1);
  const int32_t kv_head = q_head / (p.num_q_heads / p.num_kv_heads);

#pragma unroll 1
  for (int32_t g = tid; g < kBM * 16; g += kThreads) {
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    uint2 u_lo = make_uint2(0u, 0u), u_hi = make_uint2(0u, 0u);
    if (q_tile_base + r < q_len) {
      const __half* qp =
          p.q_in +
          (static_cast<int64_t>(q_start + q_tile_base + r) * p.num_q_heads +
           q_head) *
              128LL +
          c8 * 8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
        u_lo = make_uint2(raw.x, raw.y);
        u_hi = make_uint2(raw.z, raw.w);
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                          *reinterpret_cast<const uint32_t*>(&h23));
        u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                          *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 1) * 4]) = u_hi;
  }

  const bool use_rel = (p.r_in != nullptr && p.rel_proj != nullptr &&
                        p.d_rel > 0 && p.rel_extent > 0);
  if (use_rel) {
#pragma unroll 1
    for (int32_t g = tid; g < kBM * p.d_rel; g += kThreads) {
      const int32_t r = g / p.d_rel;
      const int32_t j = g - r * p.d_rel;
      __half rv = __float2half_rn(0.0f);
      if (q_tile_base + r < q_len) {
        const int64_t th =
            static_cast<int64_t>(q_start + q_tile_base + r) * p.num_q_heads +
            q_head;
        rv = __ldg(p.r_in + th * p.d_rel + j);
      }
      s_r[r][j] = rv;
    }
  }
  if (tid < kBM) {
    const int32_t qi = q_tile_base + tid;
    if (qi < q_len) {
      const int32_t pos_q = prefix_len + qi;
      s_q_pos[tid] = pos_q;
      s_q_lo[tid] =
          (p.sliding_window > 0) ? max(0, pos_q - p.sliding_window + 1) : 0;
      s_q_hi[tid] = min(kv_len, pos_q + 1);
    } else {
      s_q_pos[tid] = -1;
      s_q_lo[tid] = 0;
      s_q_hi[tid] = 0;
    }
    s_sink[tid] = 1.0f;
  }
  __syncthreads();

  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row_smem = ((lane >> 2) & 3) * 8 + in_quad;
  const float scale_log2 = p.softmax_scale * kLog2E;

  FlashOAccum<128> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX, l_e = 0.0f, m_o = -FLT_MAX, l_o = 0.0f;
  const int32_t* seq_blocks =
      p.block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq;

#pragma unroll 1
  for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
    if (tid < kBN) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f, vs = 1.0f;
      if (kv_pos < tile_kv_hi) {
        int32_t logical_blk = 0, blk_off = 0;
        kv_pos_to_block_off(kv_pos, p.block_size, p.block_size_shift,
                            logical_blk, blk_off);
        const int32_t phys_blk =
            (logical_blk >= 0 && logical_blk < p.max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_blk)
                : -1;
        if (phys_blk >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_blk) * p.block_size + blk_off) *
                   p.num_kv_heads +
               kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(p.k_scales + sh) * 128.0f;
            vs = __ldg(p.v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(p.k_scales + sh) * 256.0f;
            vs = __ldg(p.v_scales + sh) * 256.0f;
          }
        }
      }
      s_valid[tid] = valid;
      s_slot_head[tid] = sh;
      s_ks[tid] = ks * scale_log2;
      s_vs[tid] = vs;
    }
    __syncthreads();

    MmaTile8x32 s_acc;
    s_acc.zero();
    load_kv_chunk_to_smem<128, 128, kCodec, kThreads, false>(
        &s_kv[0][0], p.k_cache, s_slot_head, s_valid, 0, tid);
    __syncthreads();
    rel_qk_accumulate_d128(s_acc, &s_q[0][0], &s_kv[0][0], q_row_smem,
                           k_row_smem);

    const bool tile_has_rel =
        use_rel && (q_pos_max >= kv_tile) &&
        (q_pos_min - (kv_tile + kBN - 1) < p.rel_extent);
    const int32_t kv0 = kv_tile + c0 + 0, kv1 = kv_tile + c0 + 1;
    const int32_t kv4 = kv_tile + c0 + 4, kv5 = kv_tile + c0 + 5;
    const bool vld0 = (s_valid[c0 + 0] != 0u), vld1 = (s_valid[c0 + 1] != 0u);
    const bool vld4 = (s_valid[c0 + 4] != 0u), vld5 = (s_valid[c0 + 5] != 0u);
    const float ks0 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 0];
    const float ks1 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 1];
    const float ks4 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 4];
    const float ks5 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 5];

    const float alpha_e = rel_softmax_row_step<kCodec>(
        r_e, c0, s_acc.v0, s_acc.v1, s_acc.v4, s_acc.v5, kv0, kv1, kv4, kv5,
        vld0, vld1, vld4, vld5, ks0, ks1, ks4, ks5, tile_has_rel, s_q_lo,
        s_q_hi, s_q_pos, s_r, p.rel_proj, p.d_rel, p.rel_extent, s_vs, s_p,
        m_e, l_e);
    const float alpha_o = rel_softmax_row_step<kCodec>(
        r_e + 2, c0, s_acc.v2, s_acc.v3, s_acc.v6, s_acc.v7, kv0, kv1, kv4, kv5,
        vld0, vld1, vld4, vld5, ks0, ks1, ks4, ks5, tile_has_rel, s_q_lo,
        s_q_hi, s_q_pos, s_r, p.rel_proj, p.d_rel, p.rel_extent, s_vs, s_p,
        m_o, l_o);

    o_acc.scale_rows(alpha_e, alpha_o);
    __syncthreads();

    const int32_t v_k_sub = lane & 3;
    const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
    load_kv_chunk_to_smem<128, 128, kCodec, kThreads, false>(
        &s_kv[0][0], p.v_cache, s_slot_head, s_valid, 0, tid);
    __syncthreads();
    rel_pv_accumulate_d128(o_acc, &s_p[q_row_smem][0], &s_kv[0][0], pv_base_c4,
                           v_k_sub);
    __syncthreads();
  }

  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  o_acc.store_half_smem(&s_q[0][0], r_e, r_e + 2, c0, inv_l_e, inv_l_o);
  if (p.sinks != nullptr && c0 == 0) {
    const int32_t q_s_ep = __ldg(p.query_start_loc + seq);
    const int32_t q_l_ep = __ldg(p.query_start_loc + seq + 1) - q_s_ep;
    if (q_tile_base + r_e < q_l_ep) {
      const int64_t th_e =
          static_cast<int64_t>(q_s_ep + q_tile_base + r_e) * p.num_q_heads +
          q_head;
      const float lse_e = (l_e > 0.0f) ? (m_e * kLn2 + logf(l_e)) : -INFINITY;
      s_sink[r_e] = sigmoid_f32(lse_e - __half2float(__ldg(p.sinks + th_e)));
    }
    const int32_t r_o = r_e + 2;
    if (q_tile_base + r_o < q_l_ep) {
      const int64_t th_o =
          static_cast<int64_t>(q_s_ep + q_tile_base + r_o) * p.num_q_heads +
          q_head;
      const float lse_o = (l_o > 0.0f) ? (m_o * kLn2 + logf(l_o)) : -INFINITY;
      s_sink[r_o] = sigmoid_f32(lse_o - __half2float(__ldg(p.sinks + th_o)));
    }
  }
  __syncthreads();

  const int32_t q_start_ep = __ldg(p.query_start_loc + seq);
  const int32_t q_len_ep = __ldg(p.query_start_loc + seq + 1) - q_start_ep;
#pragma unroll 1
  for (int32_t g = tid; g < kBM * 16; g += kThreads) {
    const int32_t r = g >> 4;
    const int32_t c8 = g & 15;
    if (q_tile_base + r < q_len_ep) {
      const int64_t th =
          static_cast<int64_t>(q_start_ep + q_tile_base + r) * p.num_q_heads +
          q_head;
      const int64_t base_off = th * 128LL + c8 * 8;
      __half* out_p = p.output + base_off;
      if (p.gate == nullptr && p.sinks == nullptr) {
        const uint4 val = *reinterpret_cast<const uint4*>(&s_q[r][c8 * 8]);
        if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(out_p) = val;
        } else {
          const __half* sh = reinterpret_cast<const __half*>(&val);
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) out_p[j] = sh[j];
        }
      } else {
        const float sk = s_sink[r];
        const __half* src_h = &s_q[r][c8 * 8];
        const __half* gate_p = p.gate ? (p.gate + base_off) : nullptr;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          float v = __half2float(src_h[j]) * sk;
          if (gate_p != nullptr) v *= sigmoid_f32(__half2float(__ldg(gate_p + j)));
          out_p[j] = __float2half_rn(v);
        }
      }
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_log_scaling_tau(const int32_t* positions,
                                         float* out_tau_fp32,
                                         int32_t num_tokens, int32_t n_floor,
                                         float alpha, OnecatStream stream) {
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (positions == nullptr || out_tau_fp32 == nullptr || num_tokens < 0 ||
      n_floor <= 0) {
    onecat::detail::set_last_error("onecat_attn_log_scaling_tau: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_log_scaling_tau");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const uint32_t blocks = static_cast<uint32_t>(ceil_div(num_tokens, 256));
  attn_log_scaling_tau_kernel<<<blocks, 256, 0, cu_stream>>>(
      positions, out_tau_fp32, num_tokens, 1.0f / static_cast<float>(n_floor),
      alpha);
  return check_kernel_launch("attn_log_scaling_tau_kernel");
}

OnecatStatus onecat_attn_qr_l2_clip_scale(const OnecatQrClipScaleDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_qr_l2_clip_scale: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->q_inout == nullptr || desc->num_tokens < 0 ||
      desc->num_q_heads <= 0 || desc->head_dim <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_qr_l2_clip_scale: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_qr_l2_clip_scale");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total = desc->num_tokens * desc->num_q_heads;
  const uint32_t blocks = static_cast<uint32_t>(ceil_div(total, 4));
  attn_qr_l2_clip_scale_kernel<<<blocks, 128, 0, cu_stream>>>(
      static_cast<half*>(desc->q_inout), static_cast<half*>(desc->r_inout),
      static_cast<const half*>(desc->q_scale),
      static_cast<const half*>(desc->r_scale), desc->tau_fp32, desc->num_tokens,
      desc->num_q_heads, desc->head_dim, desc->d_rel, desc->qk_clip_threshold,
      desc->rel_clip_threshold, desc->eps, desc->q_scale_per_head_only,
      desc->r_scale_per_head_only);
  return check_kernel_launch("attn_qr_l2_clip_scale_kernel");
}

OnecatStatus onecat_attn_kv_clip_norm_write(
    const OnecatKvClipNormWriteDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_kv_clip_norm_write: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->k == nullptr || desc->v == nullptr ||
      desc->slot_mapping == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->num_tokens < 0 ||
      desc->num_kv_heads <= 0 || desc->head_dim <= 0 ||
      desc->head_dim > kMaxGeneralHeadDim || desc->block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_kv_clip_norm_write: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_attn_kv_clip_norm_write: quantized codec requires scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_kv_clip_norm_write");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<uint32_t>(desc->num_tokens),
                  static_cast<uint32_t>(desc->num_kv_heads));
  const auto* k_h = static_cast<const half*>(desc->k);
  const auto* v_h = static_cast<const half*>(desc->v);

  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      attn_kv_clip_norm_write_kernel<ONECAT_KV_FP16>
          <<<grid, 128, 0, cu_stream>>>(
              k_h, v_h, desc->slot_mapping, desc->k_cache, desc->v_cache,
              desc->k_scales, desc->v_scales, desc->num_tokens,
              desc->num_kv_heads, desc->head_dim, desc->block_size,
              desc->qk_clip_threshold, desc->eps, desc->normalize_v_no_gamma);
      break;
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      attn_kv_clip_norm_write_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
          <<<grid, 128, 0, cu_stream>>>(
              k_h, v_h, desc->slot_mapping, desc->k_cache, desc->v_cache,
              desc->k_scales, desc->v_scales, desc->num_tokens,
              desc->num_kv_heads, desc->head_dim, desc->block_size,
              desc->qk_clip_threshold, desc->eps, desc->normalize_v_no_gamma);
      break;
    case ONECAT_KV_FP8_E4M3:
      attn_kv_clip_norm_write_kernel<ONECAT_KV_FP8_E4M3>
          <<<grid, 128, 0, cu_stream>>>(
              k_h, v_h, desc->slot_mapping, desc->k_cache, desc->v_cache,
              desc->k_scales, desc->v_scales, desc->num_tokens,
              desc->num_kv_heads, desc->head_dim, desc->block_size,
              desc->qk_clip_threshold, desc->eps, desc->normalize_v_no_gamma);
      break;
    default:
      onecat::detail::set_last_error(
          "onecat_attn_kv_clip_norm_write: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
  return check_kernel_launch("attn_kv_clip_norm_write_kernel");
}

OnecatStatus onecat_rel_paged_attention(OnecatSession sess,
                                        const OnecatRelPagedAttnDesc* desc,
                                        OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_rel_paged_attention: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->seq_lens == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr || desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->num_q_heads <= 0 || desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0 || desc->head_dim <= 0 ||
      desc->head_dim > kMaxGeneralHeadDim || desc->d_rel < 0 ||
      desc->d_rel > kMaxDRel || desc->block_size <= 0) {
    onecat::detail::set_last_error("onecat_rel_paged_attention: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_rel_paged_attention: quantized codec requires scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_rel_paged_attention");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t block_shift = compute_pow2_shift(desc->block_size);
  const int32_t total_th = desc->num_tokens * desc->num_q_heads;
  const auto* q_h = static_cast<const half*>(desc->q);
  const auto* r_h = static_cast<const half*>(desc->r);
  const auto* rp_h = static_cast<const half*>(desc->rel_logits_proj);
  const auto* g_h = static_cast<const half*>(desc->gate);
  const auto* sk_h = static_cast<const half*>(desc->sinks);
  auto* out_h = static_cast<half*>(desc->output);

  if (desc->head_dim == 128) {
    const int32_t q_tiles = ceil_div(desc->max_q_len, 32);
    if (desc->max_q_len >= 16 && desc->num_seqs <= 65535 && q_tiles > 0 &&
        q_tiles <= 65535) {
      RelPrefillD128Params pf{};
      pf.q_in = q_h;
      pf.r_in = r_h;
      pf.rel_proj = rp_h;
      pf.k_cache = desc->k_cache;
      pf.v_cache = desc->v_cache;
      pf.k_scales = desc->k_scales;
      pf.v_scales = desc->v_scales;
      pf.block_table = desc->block_table;
      pf.seq_lens = desc->seq_lens;
      pf.query_start_loc = desc->query_start_loc;
      pf.gate = g_h;
      pf.sinks = sk_h;
      pf.output = out_h;
      pf.max_blocks_per_seq = desc->max_blocks_per_seq;
      pf.num_q_heads = desc->num_q_heads;
      pf.num_kv_heads = desc->num_kv_heads;
      pf.d_rel = desc->d_rel;
      pf.rel_extent = desc->rel_extent;
      pf.block_size = desc->block_size;
      pf.block_size_shift = block_shift;
      pf.sliding_window = desc->sliding_window;
      pf.softmax_scale = desc->softmax_scale;
      const dim3 pf_grid(static_cast<uint32_t>(desc->num_q_heads),
                         static_cast<uint32_t>(q_tiles),
                         static_cast<uint32_t>(desc->num_seqs));
      switch (desc->kv_codec) {
        case ONECAT_KV_FP16:
          rel_paged_attn_prefill_d128_kernel<ONECAT_KV_FP16>
              <<<pf_grid, 128, 0, cu_stream>>>(pf);
          break;
        case ONECAT_KV_INT8_PER_TOKEN_HEAD:
          rel_paged_attn_prefill_d128_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
              <<<pf_grid, 128, 0, cu_stream>>>(pf);
          break;
        case ONECAT_KV_FP8_E4M3:
          rel_paged_attn_prefill_d128_kernel<ONECAT_KV_FP8_E4M3>
              <<<pf_grid, 128, 0, cu_stream>>>(pf);
          break;
        default:
          onecat::detail::set_last_error(
              "onecat_rel_paged_attention: unsupported kv_codec");
          return ONECAT_ERR_UNSUPPORTED;
      }
      return check_kernel_launch("rel_paged_attn_prefill_d128_kernel");
    }

    int32_t num_splits = 1;
    if (desc->max_q_len <= 8 && desc->workspace != nullptr &&
        desc->workspace_bytes > 0) {
      const int32_t eff_kv =
          (desc->sliding_window > 0)
              ? std::min<int32_t>(desc->max_kv_len, desc->sliding_window)
              : desc->max_kv_len;
      if (eff_kv > 256) {
        const int32_t want =
            std::min<int32_t>(32, std::max<int32_t>(1, (eff_kv + 127) / 128));
        const size_t per_split_bytes =
            static_cast<size_t>(total_th) * (128u + 1u) * sizeof(float);
        const int32_t max_fit =
            (per_split_bytes > 0)
                ? static_cast<int32_t>(
                      (desc->workspace_bytes > 512u
                           ? desc->workspace_bytes - 512u
                           : 0u) /
                      per_split_bytes)
                : 1;
        num_splits = std::max<int32_t>(1, std::min<int32_t>(want, max_fit));
      }
    }

    float* o_part = nullptr;
    float* lse_part = nullptr;
    if (num_splits > 1) {
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      const size_t o_bytes = onecat::sm70::align_up_size(
          static_cast<size_t>(total_th) * num_splits * 128u * sizeof(float),
          256u);
      o_part = reinterpret_cast<float*>(ws);
      lse_part = reinterpret_cast<float*>(ws + o_bytes);
    }

    const int32_t kv_group = desc->num_q_heads / desc->num_kv_heads;
    const bool use_gqa_tq8 = desc->max_q_len >= 2 && desc->max_q_len <= 8 &&
                             kv_group >= 1 && kv_group <= 4 &&
                             (desc->max_q_len * kv_group) <= 32;
    if (use_gqa_tq8) {
      OnecatStatus st = launch_rel_gqa_tq8(desc, o_part, lse_part, block_shift,
                                           num_splits, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
      if (num_splits > 1) {
        rel_paged_attn_combine_d128_kernel<<<static_cast<uint32_t>(total_th),
                                             128, 0, cu_stream>>>(
            o_part, lse_part, g_h, sk_h, out_h, total_th, num_splits);
        return check_kernel_launch("rel_paged_attn_combine_d128_kernel");
      }
      return ONECAT_OK;
    }

    const dim3 grid(static_cast<uint32_t>(total_th),
                    static_cast<uint32_t>(num_splits));
    switch (desc->kv_codec) {
      case ONECAT_KV_FP16:
        rel_paged_attn_d128_kernel<ONECAT_KV_FP16>
            <<<grid, kRelThreads, 0, cu_stream>>>(
                q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
                desc->v_scales, desc->block_table, desc->seq_lens,
                desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
                desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
                desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
                desc->rel_extent, desc->block_size, block_shift,
                desc->sliding_window, desc->softmax_scale, num_splits);
        break;
      case ONECAT_KV_INT8_PER_TOKEN_HEAD:
        rel_paged_attn_d128_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
            <<<grid, kRelThreads, 0, cu_stream>>>(
                q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
                desc->v_scales, desc->block_table, desc->seq_lens,
                desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
                desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
                desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
                desc->rel_extent, desc->block_size, block_shift,
                desc->sliding_window, desc->softmax_scale, num_splits);
        break;
      case ONECAT_KV_FP8_E4M3:
        rel_paged_attn_d128_kernel<ONECAT_KV_FP8_E4M3>
            <<<grid, kRelThreads, 0, cu_stream>>>(
                q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
                desc->v_scales, desc->block_table, desc->seq_lens,
                desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
                desc->num_seqs, desc->num_tokens, desc->max_blocks_per_seq,
                desc->num_q_heads, desc->num_kv_heads, desc->d_rel,
                desc->rel_extent, desc->block_size, block_shift,
                desc->sliding_window, desc->softmax_scale, num_splits);
        break;
      default:
        onecat::detail::set_last_error(
            "onecat_rel_paged_attention: unsupported kv_codec");
        return ONECAT_ERR_UNSUPPORTED;
    }
    OnecatStatus st = check_kernel_launch("rel_paged_attn_d128_kernel");
    if (st != ONECAT_OK) {
      return st;
    }
    if (num_splits > 1) {
      rel_paged_attn_combine_d128_kernel<<<static_cast<uint32_t>(total_th), 128,
                                           0, cu_stream>>>(
          o_part, lse_part, g_h, sk_h, out_h, total_th, num_splits);
      return check_kernel_launch("rel_paged_attn_combine_d128_kernel");
    }
    return ONECAT_OK;
  }

  // General head_dim <= 256 path.
  const dim3 grid(static_cast<uint32_t>(total_th));
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      rel_paged_attn_general_kernel<ONECAT_KV_FP16>
          <<<grid, kRelThreads, 0, cu_stream>>>(
              q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
              desc->v_scales, desc->block_table, desc->seq_lens,
              desc->query_start_loc, g_h, sk_h, out_h, desc->num_seqs,
              desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
              desc->num_kv_heads, desc->head_dim, desc->d_rel, desc->rel_extent,
              desc->block_size, block_shift, desc->sliding_window,
              desc->softmax_scale);
      break;
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      rel_paged_attn_general_kernel<ONECAT_KV_INT8_PER_TOKEN_HEAD>
          <<<grid, kRelThreads, 0, cu_stream>>>(
              q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
              desc->v_scales, desc->block_table, desc->seq_lens,
              desc->query_start_loc, g_h, sk_h, out_h, desc->num_seqs,
              desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
              desc->num_kv_heads, desc->head_dim, desc->d_rel, desc->rel_extent,
              desc->block_size, block_shift, desc->sliding_window,
              desc->softmax_scale);
      break;
    case ONECAT_KV_FP8_E4M3:
      rel_paged_attn_general_kernel<ONECAT_KV_FP8_E4M3>
          <<<grid, kRelThreads, 0, cu_stream>>>(
              q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
              desc->v_scales, desc->block_table, desc->seq_lens,
              desc->query_start_loc, g_h, sk_h, out_h, desc->num_seqs,
              desc->num_tokens, desc->max_blocks_per_seq, desc->num_q_heads,
              desc->num_kv_heads, desc->head_dim, desc->d_rel, desc->rel_extent,
              desc->block_size, block_shift, desc->sliding_window,
              desc->softmax_scale);
      break;
    default:
      onecat::detail::set_last_error(
          "onecat_rel_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
  return check_kernel_launch("rel_paged_attn_general_kernel");
}

}  // extern "C"
