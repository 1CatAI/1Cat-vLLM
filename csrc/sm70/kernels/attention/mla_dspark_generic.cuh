// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Runtime-Dimension Generic Fallback Kernels
// for Speculative Draft Prep, Draft Attention & Markov Argmax. Zero getenv,
// lmem == 0.
#pragma once

#include "mla_common.cuh"

namespace onecat::mla_detail {

// Generic runtime-head_dim context KV ring prep: RMSNorm(D) + tail-64 RoPE +
// group-128 FP8 E4M3FN QDQ + ring write (lmem == 0).
__global__ __launch_bounds__(128, 4) void spec_ctx_prep_ring_generic_kernel(
    const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, __half* __restrict__ ring_fp16,
    int32_t count, int32_t head_dim, int32_t ring_len, int32_t max_position,
    float norm_eps) {
  extern __shared__ float s_kv[];
  __shared__ float s_red[4];

  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= count) return;
  const int32_t slot = __ldg(state_slots + i);
  const int32_t pos = __ldg(positions + i);
  if (slot < 0 || pos < 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const __half* src = kv_raw_fp16 + static_cast<int64_t>(i) * head_dim;
  float sq = 0.0f;
  for (int32_t d = tid; d < head_dim; d += 128) {
    const float v = __half2float(__ldg(src + d));
    s_kv[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms =
      rsqrtf(tot_sq / static_cast<float>(head_dim) + norm_eps);

  for (int32_t d = tid; d < head_dim; d += 128) {
    const float w = __half2float(__ldg(kv_norm_w_fp16 + d));
    s_kv[d] = __half2float(__float2half_rn(s_kv[d] * inv_rms * w));
  }
  __syncthreads();

  if (head_dim >= 64 && tid < 32) {
    int32_t rp = pos;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const int32_t base_r = head_dim - 64 + tid * 2;
    const float a = s_kv[base_r];
    const float b = s_kv[base_r + 1];
    s_kv[base_r] = __half2float(__float2half_rn(a * c - b * s));
    s_kv[base_r + 1] = __half2float(__float2half_rn(a * s + b * c));
  }
  __syncthreads();

  __half* dst =
      ring_fp16 +
      (static_cast<int64_t>(slot) * ring_len + (pos % ring_len)) * head_dim;
  for (int32_t g = 0; g < head_dim; g += 128) {
    const int32_t idx = g + tid;
    const float val = (idx < head_dim) ? s_kv[idx] : 0.0f;
    const float amax =
        onecat::sm70::block_reduce_max<4>(fabsf(val), s_red);
    const unsigned bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const unsigned exponent = (bits >> 23) + ((bits & 0x7FFFFFu) != 0u);
    const float qscale = __uint_as_float(exponent << 23);
    const float qrecip = __uint_as_float((254u - exponent) << 23);
    if (idx < head_dim) {
      dst[idx] = __float2half_rn(v41_attn_fp8_round(val * qrecip) * qscale);
    }
    __syncthreads();
  }
}

// Generic runtime-head_dim draft query prep: Q tail-64 RoPE + KV RMSNorm(D) +
// tail-64 RoPE + group-128 FP8 E4M3FN QDQ -> query_kv_out (lmem == 0).
__global__ __launch_bounds__(128, 4) void spec_draft_prep_generic_kernel(
    __half* __restrict__ q_inout, const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ query_kv_out, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t head_dim, int32_t max_position,
    float norm_eps) {
  extern __shared__ float s_kv[];
  __shared__ float s_red[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  int32_t rp = __ldg(positions + tok);
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  if (y_blk > 0) {
    if (head_dim < 64) return;
    const int32_t h = (y_blk - 1) * 4 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    __half* ptr = q_inout +
                  (static_cast<int64_t>(tok) * num_q_heads + h) * head_dim +
                  (head_dim - 64) + lane * 2;
    const float a = __half2float(ptr[0]);
    const float b = __half2float(ptr[1]);
    ptr[0] = __float2half_rn(a * c - b * s);
    ptr[1] = __float2half_rn(a * s + b * c);
    return;
  }

  const __half* src = kv_raw_fp16 + static_cast<int64_t>(tok) * head_dim;
  float sq = 0.0f;
  for (int32_t d = tid; d < head_dim; d += 128) {
    const float v = __half2float(__ldg(src + d));
    s_kv[d] = v;
    sq = fmaf(v, v, sq);
  }
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms =
      rsqrtf(tot_sq / static_cast<float>(head_dim) + norm_eps);

  for (int32_t d = tid; d < head_dim; d += 128) {
    const float w = __half2float(__ldg(kv_norm_w_fp16 + d));
    s_kv[d] = __half2float(__float2half_rn(s_kv[d] * inv_rms * w));
  }
  __syncthreads();

  if (head_dim >= 64 && tid < 32) {
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const int32_t base_r = head_dim - 64 + tid * 2;
    const float a = s_kv[base_r];
    const float b = s_kv[base_r + 1];
    s_kv[base_r] = __half2float(__float2half_rn(a * c - b * s));
    s_kv[base_r + 1] = __half2float(__float2half_rn(a * s + b * c));
  }
  __syncthreads();

  __half* dst = query_kv_out + static_cast<int64_t>(tok) * head_dim;
  for (int32_t g = 0; g < head_dim; g += 128) {
    const int32_t idx = g + tid;
    const float val = (idx < head_dim) ? s_kv[idx] : 0.0f;
    const float amax =
        onecat::sm70::block_reduce_max<4>(fabsf(val), s_red);
    const unsigned bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const unsigned exponent = (bits >> 23) + ((bits & 0x7FFFFFu) != 0u);
    const float qscale = __uint_as_float(exponent << 23);
    const float qrecip = __uint_as_float((254u - exponent) << 23);
    if (idx < head_dim) {
      dst[idx] = __float2half_rn(v41_attn_fp8_round(val * qrecip) * qscale);
    }
    __syncthreads();
  }
}

// Generic runtime (num_q_heads, head_dim) speculative draft attention with
// fused inverse tail-64 RoPE (lmem == 0).
__global__ __launch_bounds__(128, 4) void
spec_draft_attn_invrope_generic_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ ring_fp16,
    const __half* __restrict__ query_kv_fp16,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ anchor_positions,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache, __half* __restrict__ out_fp16,
    int32_t num_seqs, int32_t block_size, int32_t ring_len,
    int32_t num_q_heads, int32_t head_dim, int32_t max_position,
    float softmax_scale) {
  extern __shared__ float smem_dyn[];
  float* s_q = smem_dyn;
  float* s_o = smem_dyn + head_dim;
  __shared__ float s_red[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t total_toks = num_seqs * block_size;
  if (tok >= total_toks || h >= num_q_heads) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t seq = tok / block_size;
  const int32_t q_off = tok - seq * block_size;
  const int32_t slot = __ldg(state_slots + seq);
  const int32_t anchor_pos = __ldg(anchor_positions + seq);
  const int32_t q_pos = anchor_pos + q_off;

  const __half* q_row =
      q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_q[d] = __half2float(__ldg(q_row + d));
    s_o[d] = 0.0f;
  }
  __syncthreads();

  float m_val = __ldg(attn_sink_fp32 + h);
  float l_val = 1.0f;

  const int32_t width = 128 + block_size;
  const __half* slot_ring =
      (slot >= 0) ? (ring_fp16 + static_cast<int64_t>(slot) * ring_len * head_dim)
                  : nullptr;
  const __half* seq_qkv =
      query_kv_fp16 + static_cast<int64_t>(seq) * block_size * head_dim;

  for (int32_t key = 0; key < width; ++key) {
    const __half* k_ptr = nullptr;
    if (slot >= 0) {
      if (key < 128) {
        const int32_t at = anchor_pos - 128 + key;
        if (at >= 0) {
          k_ptr = slot_ring + static_cast<int64_t>(at % ring_len) * head_dim;
        }
      } else {
        k_ptr = seq_qkv + static_cast<int64_t>(key - 128) * head_dim;
      }
    }
    if (k_ptr == nullptr) continue;

    float partial = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      partial = fmaf(s_q[d], __half2float(__ldg(k_ptr + d)), partial);
    }
    const float dot = v41_block_reduce_sum<4>(partial, s_red);
    const float score = dot * softmax_scale;
    const float m_new = fmaxf(m_val, score);
    const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
    const float w = expf(score - m_new);
    l_val = fmaf(l_val, alpha, w);
    m_val = m_new;

    for (int32_t d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(s_o[d], alpha, w * __half2float(__ldg(k_ptr + d)));
    }
    __syncthreads();
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_o[d] *= inv_l;
  }
  __syncthreads();

  if (head_dim >= 64 && tid < 32) {
    int32_t rp = q_pos;
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int32_t base_r = head_dim - 64 + tid * 2;
    const float a = __half2float(__float2half_rn(s_o[base_r]));
    const float b = __half2float(__float2half_rn(s_o[base_r + 1]));
    const float c = __ldg(cs + tid);
    const float s = -__ldg(cs + 32 + tid);
    s_o[base_r] = a * c - b * s;
    s_o[base_r + 1] = a * s + b * c;
  }
  __syncthreads();

  const int64_t out_row =
      (num_q_heads == 16)
          ? ((static_cast<int64_t>(h >> 3) * total_toks + tok) * 8 + (h & 7))
          : (static_cast<int64_t>(tok) * num_q_heads + h);
  __half* dst = out_fp16 + out_row * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    dst[d] = __float2half_rn(s_o[d]);
  }
}

// Generic runtime-rank_dim Markov transition step local argmax Pass 1
// (supports arbitrary rank_dim != 256, zero dynamic SMEM, lmem == 0).
__global__ __launch_bounds__(256, 4) void
spec_markov_step_block_argmax_generic_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ prev_tokens, float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids, int32_t num_seqs, int32_t block_size,
    int32_t step, int32_t local_vocab, int32_t full_vocab,
    int32_t vocab_start, int32_t rank_dim) {
  __shared__ float s_wval[8];
  __shared__ int32_t s_wid[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t v_base = static_cast<int32_t>(blockIdx.x) * 32 + warp * 4;

  for (int32_t seq = static_cast<int32_t>(blockIdx.y); seq < num_seqs;
       seq += static_cast<int32_t>(gridDim.y)) {
    int32_t prev = __ldg(prev_tokens + seq);
    if (prev < 0 || prev >= full_vocab) prev = 0;
    const __half* emb_row =
        markov_embed_fp16 + static_cast<int64_t>(prev) * rank_dim;
    const __half* logit_row =
        base_logits_fp16 +
        static_cast<int64_t>(seq * block_size + step) * local_vocab;

    float best_v = -INFINITY;
    int32_t best_id = INT_MAX;
    for (int32_t r = 0; r < 4; ++r) {
      const int32_t v = v_base + r;
      if (v >= local_vocab) break;
      const uint16_t* w_row =
          markov_head_bf16 + static_cast<int64_t>(v) * rank_dim;
      float dot = 0.0f;
      for (int32_t d = lane; d < rank_dim; d += 32) {
        const float w =
            __uint_as_float(static_cast<uint32_t>(__ldg(w_row + d)) << 16);
        const float e = __half2float(__ldg(emb_row + d));
        dot = fmaf(w, e, dot);
      }
      const float tot = warp_reduce_sum(dot);
      if (lane == 0) {
        const float score = __half2float(__ldg(logit_row + v)) + tot;
        const int32_t gid = vocab_start + v;
        if (score > best_v || (score == best_v && gid < best_id)) {
          best_v = score;
          best_id = gid;
        }
      }
    }
    if (lane == 0) {
      s_wval[warp] = best_v;
      s_wid[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_wval[w] > mv || (s_wval[w] == mv && s_wid[w] < mid)) {
          mv = s_wval[w];
          mid = s_wid[w];
        }
      }
      const int64_t out_idx =
          static_cast<int64_t>(seq) * gridDim.x + blockIdx.x;
      block_vals[out_idx] = mv;
      block_ids[out_idx] = mid;
    }
    __syncthreads();
  }
}

}  // namespace onecat::mla_detail
