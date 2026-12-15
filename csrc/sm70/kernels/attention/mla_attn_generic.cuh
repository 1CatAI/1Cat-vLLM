// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Runtime-Dimension Generic Fallback Kernels
// for MLA Attention & Prep (head_dim != 512). Zero getenv, lmem == 0.
#pragma once

#include "mla_common.cuh"

namespace onecat::mla_detail {

// Generic runtime-head_dim MLA Sparse + Window + Attn-Sink Attention (lmem == 0).
__global__ __launch_bounds__(128, 4) void mla_attn_generic_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_cache_fp16,
    const __half* __restrict__ comp_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads, int32_t head_dim,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t window_size, int32_t topk, int32_t max_position,
    float softmax_scale) {
  extern __shared__ float smem_dyn[];
  float* s_q = smem_dyn;
  float* s_o = smem_dyn + head_dim;
  __shared__ float s_red[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || h >= num_q_heads) return;

  const __half* q_row =
      q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_q[d] = __half2float(__ldg(q_row + d));
    s_o[d] = 0.0f;
  }
  __syncthreads();

  float m_val = __ldg(attn_sink_fp32 + h);
  float l_val = 1.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
  const int32_t win_count = (seq >= 0 && pos >= 0) ? (pos - win_start + 1) : 0;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_count =
      (ratio > 0 && comp_cache_fp16 != nullptr && topk_indices != nullptr &&
       comp_limit > 0)
          ? min(topk, comp_limit)
          : 0;
  const int32_t total_keys = win_count + comp_count;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
  const int32_t* seq_bt =
      (seq >= 0)
          ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
          : nullptr;
  const int32_t* tok_topk =
      (comp_count > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk)
                       : nullptr;

  for (int32_t k_idx = 0; k_idx < total_keys; ++k_idx) {
    const __half* k_ptr = nullptr;
    if (seq_bt != nullptr) {
      if (k_idx < win_count) {
        const int32_t wp = win_start + k_idx;
        const int32_t lb = wp / block_size;
        const int32_t off = wp - lb * block_size;
        if (lb >= 0 && lb < max_blocks_per_seq) {
          const int32_t pb = __ldg(seq_bt + lb);
          if (pb >= 0) {
            k_ptr = win_cache_fp16 +
                    (static_cast<int64_t>(pb) * block_size + off) * head_dim;
          }
        }
      } else {
        const int32_t tk = __ldg(tok_topk + (k_idx - win_count));
        if (tk >= 0 && tk < comp_limit) {
          const int32_t lb = tk / comp_bs;
          const int32_t off = tk - lb * comp_bs;
          if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = __ldg(seq_bt + lb);
            if (pb >= 0) {
              k_ptr = comp_cache_fp16 +
                      (static_cast<int64_t>(pb) * comp_bs + off) * head_dim;
            }
          }
        }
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

  if (cos_sin_cache != nullptr && head_dim >= 64 && max_position > 0 &&
      tid < 32) {
    int32_t rp = pos;
    if (rp >= max_position) rp = max_position - 1;
    if (rp < 0) rp = 0;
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
      (cos_sin_cache != nullptr && num_q_heads == 16)
          ? ((static_cast<int64_t>(h >> 3) * num_tokens + tok) * 8 + (h & 7))
          : (static_cast<int64_t>(tok) * num_q_heads + h);
  __half* dst = out_fp16 + out_row * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    dst[d] = __float2half_rn(s_o[d]);
  }
}

// Generic runtime-head_dim MLA Prep: Q tail-64 RoPE + KV RMSNorm(D) + KV
// tail-64 RoPE + paged window KV write (lmem == 0).
__global__ __launch_bounds__(128, 4) void mla_prep_generic_kernel(
    __half* __restrict__ q_inout, const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ win_cache_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t head_dim, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t max_position, float norm_eps) {
  extern __shared__ float s_kv[];
  __shared__ float s_red[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t pos = __ldg(positions + tok);
  int32_t rp = pos;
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
    s_kv[base_r] = a * c - b * s;
    s_kv[base_r + 1] = a * s + b * c;
  }
  __syncthreads();

  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq >= 0 && pos >= 0) {
    const int32_t lb = pos / block_size;
    const int32_t off = pos - lb * block_size;
    if (lb >= 0 && lb < max_blocks_per_seq) {
      const int32_t pb =
          __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq +
                lb);
      if (pb >= 0) {
        __half* dst = win_cache_fp16 +
                      (static_cast<int64_t>(pb) * block_size + off) * head_dim;
        for (int32_t d = tid; d < head_dim; d += 128) {
          dst[d] = __float2half_rn(s_kv[d]);
        }
      }
    }
  }
}

}  // namespace onecat::mla_detail
