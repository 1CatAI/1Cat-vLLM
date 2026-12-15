// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 Cooperative & HMMA884 MLA
// Attention (Prefill, Split-K Decode, Inv-RoPE, Attn Prep). Zero getenv, lmem == 0.

#include "mla_attn_generic.cuh"
#include "mla_common.cuh"

namespace {

// ----------------------------------------------------------------------------
// 5. Multi-Head Cooperative MLA Sparse + Window-128 + Attn-Sink Attention
//    8 warps/CTA = 8 Q heads share 1 cooperative 4-key SMEM tile (zero bank
//    conflicts, K==V single read, explicit scalar accumulators -> lmem == 0!).
// ----------------------------------------------------------------------------

template <bool UseSplitK>
__global__ __launch_bounds__(256, 2) void v41_mla_attn_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_cache_fp16,
    const __half* __restrict__ comp_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32, __half* __restrict__ out_fp16,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    float* __restrict__ partial_o, int32_t num_tokens, int32_t num_q_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t window_size, int32_t topk, float softmax_scale,
    int32_t num_splits) {
  __shared__ alignas(16) __half s_k[4][512];
  __shared__ const __half* s_ptrs[4];
  __shared__ uint8_t s_valid[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = head_grp * 8 + warp;

  if (tok >= num_tokens) {
    return;
  }

  // Load 16 Q values (8 half2s, strided by 32 half2s = 64 halfs -> 0 bank conflicts!).
  uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
  uint32_t q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u;
  if (h < num_q_heads) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(
        q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    q0 = __ldg(q_u32 + lane + 0);
    q1 = __ldg(q_u32 + lane + 32);
    q2 = __ldg(q_u32 + lane + 64);
    q3 = __ldg(q_u32 + lane + 96);
    q4 = __ldg(q_u32 + lane + 128);
    q5 = __ldg(q_u32 + lane + 160);
    q6 = __ldg(q_u32 + lane + 192);
    q7 = __ldg(q_u32 + lane + 224);
  }

  const float sink_val = (h < num_q_heads) ? __ldg(attn_sink_fp32 + h) : -1e30f;
  float m_val = (split_id == 0) ? sink_val : -1e30f;
  float l_val = (split_id == 0) ? 1.0f : 0.0f;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
  const int32_t win_count = (seq >= 0 && pos >= 0) ? (pos - win_start + 1) : 0;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_count =
      (ratio > 0 && comp_cache_fp16 != nullptr && topk_indices != nullptr &&
       comp_limit > 0)
          ? topk
          : 0;
  const int32_t total_keys = win_count + comp_count;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);

  const int32_t k_begin =
      UseSplitK ? ((total_keys * split_id) / num_splits) : 0;
  const int32_t k_end =
      UseSplitK ? ((total_keys * (split_id + 1)) / num_splits) : total_keys;

  const int32_t* seq_bt =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
                 : nullptr;
  const int32_t* tok_topk =
      (comp_count > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk)
                       : nullptr;

  const int32_t load_ki = tid >> 6;     // 0..3
  const int32_t load_u4 = tid & 63;     // 0..63 (64 * 8 = 512 halfs)

  for (int32_t kb = k_begin; kb < k_end; kb += 4) {
    if (tid < 4) {
      const int32_t k_idx = kb + tid;
      const __half* ptr = nullptr;
      uint8_t valid = 0u;
      if (k_idx < k_end && seq_bt != nullptr) {
        if (k_idx < win_count) {
          const int32_t wp = win_start + k_idx;
          const int32_t lb = wp / block_size;
          const int32_t off = wp - lb * block_size;
          if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = __ldg(seq_bt + lb);
            if (pb >= 0) {
              ptr = win_cache_fp16 +
                    (static_cast<int64_t>(pb) * block_size + off) * 512;
              valid = 1u;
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
                ptr = comp_cache_fp16 +
                      (static_cast<int64_t>(pb) * comp_bs + off) * 512;
                valid = 1u;
              }
            }
          }
        }
      }
      s_ptrs[tid] = ptr;
      s_valid[tid] = valid;
    }
    __syncthreads();

    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (s_valid[load_ki]) {
      kv = __ldg(reinterpret_cast<const uint4*>(s_ptrs[load_ki]) + load_u4);
    }
    *reinterpret_cast<uint4*>(&s_k[load_ki][load_u4 * 8]) = kv;
    __syncthreads();

    if (h < num_q_heads) {
#pragma unroll
      for (int32_t ki = 0; ki < 4; ++ki) {
        if (!s_valid[ki]) {
          continue;
        }
        const auto* ku = reinterpret_cast<const uint32_t*>(&s_k[ki][0]);
        const uint32_t k0 = ku[lane + 0];
        const uint32_t k1 = ku[lane + 32];
        const uint32_t k2 = ku[lane + 64];
        const uint32_t k3 = ku[lane + 96];
        const uint32_t k4 = ku[lane + 128];
        const uint32_t k5 = ku[lane + 160];
        const uint32_t k6 = ku[lane + 192];
        const uint32_t k7 = ku[lane + 224];

        const float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&q0));
        const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&k0));
        const float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&q1));
        const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&k1));
        const float2 qf2 = __half22float2(*reinterpret_cast<const half2*>(&q2));
        const float2 kf2 = __half22float2(*reinterpret_cast<const half2*>(&k2));
        const float2 qf3 = __half22float2(*reinterpret_cast<const half2*>(&q3));
        const float2 kf3 = __half22float2(*reinterpret_cast<const half2*>(&k3));
        const float2 qf4 = __half22float2(*reinterpret_cast<const half2*>(&q4));
        const float2 kf4 = __half22float2(*reinterpret_cast<const half2*>(&k4));
        const float2 qf5 = __half22float2(*reinterpret_cast<const half2*>(&q5));
        const float2 kf5 = __half22float2(*reinterpret_cast<const half2*>(&k5));
        const float2 qf6 = __half22float2(*reinterpret_cast<const half2*>(&q6));
        const float2 kf6 = __half22float2(*reinterpret_cast<const half2*>(&k6));
        const float2 qf7 = __half22float2(*reinterpret_cast<const half2*>(&q7));
        const float2 kf7 = __half22float2(*reinterpret_cast<const half2*>(&k7));

        float dot = qf0.x * kf0.x + qf0.y * kf0.y;
        dot = fmaf(qf1.x, kf1.x, dot);
        dot = fmaf(qf1.y, kf1.y, dot);
        dot = fmaf(qf2.x, kf2.x, dot);
        dot = fmaf(qf2.y, kf2.y, dot);
        dot = fmaf(qf3.x, kf3.x, dot);
        dot = fmaf(qf3.y, kf3.y, dot);
        dot = fmaf(qf4.x, kf4.x, dot);
        dot = fmaf(qf4.y, kf4.y, dot);
        dot = fmaf(qf5.x, kf5.x, dot);
        dot = fmaf(qf5.y, kf5.y, dot);
        dot = fmaf(qf6.x, kf6.x, dot);
        dot = fmaf(qf6.y, kf6.y, dot);
        dot = fmaf(qf7.x, kf7.x, dot);
        dot = fmaf(qf7.y, kf7.y, dot);

        const float score = warp_reduce_sum(dot) * softmax_scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l_val = fmaf(l_val, alpha, w);
        m_val = m_new;

        a0 = fmaf(a0, alpha, w * kf0.x);
        a1 = fmaf(a1, alpha, w * kf0.y);
        a2 = fmaf(a2, alpha, w * kf1.x);
        a3 = fmaf(a3, alpha, w * kf1.y);
        a4 = fmaf(a4, alpha, w * kf2.x);
        a5 = fmaf(a5, alpha, w * kf2.y);
        a6 = fmaf(a6, alpha, w * kf3.x);
        a7 = fmaf(a7, alpha, w * kf3.y);
        a8 = fmaf(a8, alpha, w * kf4.x);
        a9 = fmaf(a9, alpha, w * kf4.y);
        a10 = fmaf(a10, alpha, w * kf5.x);
        a11 = fmaf(a11, alpha, w * kf5.y);
        a12 = fmaf(a12, alpha, w * kf6.x);
        a13 = fmaf(a13, alpha, w * kf6.y);
        a14 = fmaf(a14, alpha, w * kf7.x);
        a15 = fmaf(a15, alpha, w * kf7.y);
      }
    }
    __syncthreads();
  }

  if (h >= num_q_heads) {
    return;
  }

  if constexpr (UseSplitK) {
    const int64_t slot_idx =
        (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits + split_id;
    if (lane == 0) {
      partial_m[slot_idx] = m_val;
      partial_l[slot_idx] = l_val;
    }
    float* po = partial_o + slot_idx * 512;
    po[(lane + 0) * 2 + 0] = a0;
    po[(lane + 0) * 2 + 1] = a1;
    po[(lane + 32) * 2 + 0] = a2;
    po[(lane + 32) * 2 + 1] = a3;
    po[(lane + 64) * 2 + 0] = a4;
    po[(lane + 64) * 2 + 1] = a5;
    po[(lane + 96) * 2 + 0] = a6;
    po[(lane + 96) * 2 + 1] = a7;
    po[(lane + 128) * 2 + 0] = a8;
    po[(lane + 128) * 2 + 1] = a9;
    po[(lane + 160) * 2 + 0] = a10;
    po[(lane + 160) * 2 + 1] = a11;
    po[(lane + 192) * 2 + 0] = a12;
    po[(lane + 192) * 2 + 1] = a13;
    po[(lane + 224) * 2 + 0] = a14;
    po[(lane + 224) * 2 + 1] = a15;
  } else {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    auto* out_u32 = reinterpret_cast<uint32_t*>(
        out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    const half2 o0 = __floats2half2_rn(a0 * inv_l, a1 * inv_l);
    const half2 o1 = __floats2half2_rn(a2 * inv_l, a3 * inv_l);
    const half2 o2 = __floats2half2_rn(a4 * inv_l, a5 * inv_l);
    const half2 o3 = __floats2half2_rn(a6 * inv_l, a7 * inv_l);
    const half2 o4 = __floats2half2_rn(a8 * inv_l, a9 * inv_l);
    const half2 o5 = __floats2half2_rn(a10 * inv_l, a11 * inv_l);
    const half2 o6 = __floats2half2_rn(a12 * inv_l, a13 * inv_l);
    const half2 o7 = __floats2half2_rn(a14 * inv_l, a15 * inv_l);
    out_u32[lane + 0] = *reinterpret_cast<const uint32_t*>(&o0);
    out_u32[lane + 32] = *reinterpret_cast<const uint32_t*>(&o1);
    out_u32[lane + 64] = *reinterpret_cast<const uint32_t*>(&o2);
    out_u32[lane + 96] = *reinterpret_cast<const uint32_t*>(&o3);
    out_u32[lane + 128] = *reinterpret_cast<const uint32_t*>(&o4);
    out_u32[lane + 160] = *reinterpret_cast<const uint32_t*>(&o5);
    out_u32[lane + 192] = *reinterpret_cast<const uint32_t*>(&o6);
    out_u32[lane + 224] = *reinterpret_cast<const uint32_t*>(&o7);
  }
}

__global__ __launch_bounds__(256, 4) void v41_mla_attn_combine_kernel(
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    const float* __restrict__ partial_o, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_splits) {
  __shared__ float s_w[32];
  __shared__ float s_inv_l;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || h >= num_q_heads) {
    return;
  }

  const int64_t base_slot =
      (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = partial_l[base_slot + s];
      if (ls > 0.0f) {
        g_max = fmaxf(g_max, partial_m[base_slot + s]);
      }
    }
    float g_l = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = partial_l[base_slot + s];
      if (ls > 0.0f) {
        const float factor = expf(partial_m[base_slot + s] - g_max);
        s_w[s] = factor;
        g_l += ls * factor;
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  }
  __syncthreads();

  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float f = s_w[s];
    if (f > 0.0f) {
      const float* po = partial_o + (base_slot + s) * 512;
      acc0 = fmaf(f, po[d0], acc0);
      acc1 = fmaf(f, po[d1], acc1);
    }
  }
  const float inv_l = s_inv_l;
  __half* out_row =
      out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512;
  out_row[d0] = __float2half_rn(acc0 * inv_l);
  out_row[d1] = __float2half_rn(acc1 * inv_l);
}

// ----------------------------------------------------------------------------
// 5B. Volta SM70 TensorCore HMMA884 (WMMA 16x16x16) MLA Attention Suite
//     - Prefill: 1 CTA/token, KC=16 double-buffered, register oacc[4],
//       optional fused inverse tail-64 RoPE -> 2 CTAs/SM, lmem == 0!
//     - Decode (T <= 16): split-K KC=32 WMMA + combine w/ fused inv-RoPE!
//     - Fused Attn Prep: Q RoPE + KV RMSNorm + KV RoPE + paged win write!
//     - DSpark5: aux_capture, ctx_prep_ring, draft_prep, draft_attn_hmma,
//       Markov BF16 shard step argmax, C2 verify rollback, KV block copy!
// ----------------------------------------------------------------------------


__device__ __forceinline__ const __half* v41_mla_key_ptr(
    const __half* __restrict__ win_cache_fp16,
    const __half* __restrict__ comp_cache_fp16,
    const int32_t* __restrict__ seq_bt, const int32_t* __restrict__ tok_topk,
    int32_t k_idx, int32_t win_start, int32_t win_count, int32_t comp_limit,
    int32_t comp_count, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t comp_bs) {
  if (seq_bt == nullptr || k_idx < 0 || k_idx >= win_count + comp_count) {
    return nullptr;
  }
  if (k_idx < win_count) {
    const int32_t wp = win_start + k_idx;
    const int32_t lb = (block_size == 16) ? (wp >> 4) : (wp / block_size);
    const int32_t off = (block_size == 16) ? (wp & 15) : (wp - lb * block_size);
    if (lb >= 0 && lb < max_blocks_per_seq) {
      const int32_t pb = __ldg(seq_bt + lb);
      if (pb >= 0) {
        return win_cache_fp16 +
               (static_cast<int64_t>(pb) * block_size + off) * 512;
      }
    }
    return nullptr;
  }
  const int32_t tk = __ldg(tok_topk + (k_idx - win_count));
  if (tk >= 0 && tk < comp_limit) {
    const int32_t lb =
        (comp_bs == 8) ? (tk >> 3) : ((comp_bs == 16) ? (tk >> 4) : (tk / comp_bs));
    const int32_t off =
        (comp_bs == 8) ? (tk & 7) : ((comp_bs == 16) ? (tk & 15) : (tk - lb * comp_bs));
    if (lb >= 0 && lb < max_blocks_per_seq) {
      const int32_t pb = __ldg(seq_bt + lb);
      if (pb >= 0) {
        return comp_cache_fp16 +
               (static_cast<int64_t>(pb) * comp_bs + off) * 512;
      }
    }
  }
  return nullptr;
}

// Prefill Volta WMMA MLA Attention (H=16, D=512, KC=32, 256 threads, 2 CTA/SM
// with 96 KB SMEM carveout). Q is preloaded ONCE into per-warp register
// fragments `qa[4]`, freeing SMEM completely for KC=32 keys (2x fewer softmax
// passes, 0 Q SMEM traffic in the main loop, lmem == 0, regs <= 128).
__global__ __launch_bounds__(256, 2) void v41_mla_attn_hmma_prefill_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_cache_fp16,
    const __half* __restrict__ comp_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t ratio, int32_t window_size, int32_t topk, int32_t max_position,
    float softmax_scale) {
  using namespace nvcuda;
  constexpr int H = 16;
  constexpr int D = 512;
  constexpr int KLD = D + 8;
  constexpr int KC = 32;
  constexpr int SLD = 20;  // 16 keys + 4 pad (80B, 16B aligned, bank-conflict free)
  constexpr int PLD = KC + 8;
  constexpr int NT = 256;
  constexpr int TKW = 8;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* ks = reinterpret_cast<half*>(dsm);                 // 32 * 520 * 2 = 33,280 B
  float* sc8 = reinterpret_cast<float*>(ks + KC * KLD);    // 8 * 16 * 20 * 4 = 10,240 B
  float* sc_h0 = sc8 + 8 * H * SLD;                        // 16 * 16 * 4 = 1,024 B
  half* ps = reinterpret_cast<half*>(sc_h0 + H * 16);      // 16 * 40 * 2 = 1,280 B
  // Total dynamic SMEM = 45,824 B (2 CTAs/SM = 91,648 B <= 96 KB SM70 max!)

  __shared__ const half* srcs[2][KC];
  __shared__ unsigned live_mask[2];
  __shared__ float run_m[H];
  __shared__ float run_l[H];
  __shared__ float alpha_sh[H];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Stage Q[16, 512] temporarily in ks[0..15] and preload each warp's 4
  //    matrix_a fragments `qa[0..3]` ONCE into registers (zero Q SMEM traffic!).
  const half* qt = q_fp16 + static_cast<size_t>(tok) * H * D;
  for (int i = tid; i < H * (D / 8); i += NT) {
    const int h = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    *reinterpret_cast<uint4*>(ks + h * KLD + c) =
        __ldg(reinterpret_cast<const uint4*>(qt + h * D + c));
  }
  if (tid < H) {
    run_m[tid] = __ldg(attn_sink_fp32 + tid);
    run_l[tid] = 1.0f;
  }
  if (tid < 256) sc_h0[tid] = static_cast<float>(tid >> 4);
  __syncthreads();

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::load_matrix_sync(qa[j], ks + warp * 64 + j * 16, KLD);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, sc_h0, 16, wmma::mem_row_major);
  uint32_t frag_row_packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    frag_row_packed |=
        (static_cast<uint32_t>(static_cast<int>(rid_frag.x[i])) & 15u)
        << (i * 4);
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) wmma::fill_fragment(oacc[ti], 0.0f);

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
  const int32_t nchunk = (total_keys + KC - 1) / KC;

  auto plan = [&](int32_t ch, int slot) {
    const half* src = v41_mla_key_ptr(
        win_cache_fp16, comp_cache_fp16, seq_bt, tok_topk, ch * KC + lane,
        win_start, win_count, comp_limit, comp_count, max_blocks_per_seq,
        block_size, comp_bs);
    srcs[slot][lane] = src;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, src != nullptr);
    if (lane == 0) live_mask[slot] = m;
  };

  if (nchunk > 0 && warp == 0) plan(0, 0);
  __syncthreads();

  for (int32_t chunk = 0; chunk < nchunk; ++chunk) {
    const int slot = chunk & 1;
    const unsigned lm = live_mask[slot];
    if (lm == 0u) {
      if (chunk + 1 < nchunk && warp == 0) plan(chunk + 1, slot ^ 1);
      __syncthreads();
      continue;
    }

    // Load 32 key rows into ks[32][520] in 2 coalesced passes of 4 uint4s.
    for (int half_k = 0; half_k < 2; ++half_k) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = tid + u * NT;
        const int j = half_k * 16 + (i / (D / 8));
        const int c = (i % (D / 8)) * 8;
        v[u] = ((lm >> j) & 1u)
                   ? __ldg(reinterpret_cast<const uint4*>(srcs[slot][j] + c))
                   : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = tid + u * NT;
        const int j = half_k * 16 + (i / (D / 8));
        const int c = (i % (D / 8)) * 8;
        *reinterpret_cast<uint4*>(ks + j * KLD + c) = v[u];
      }
    }
    __syncthreads();

    // 2. Q * K^T: ALL 8 warps write sc8[8][16][20] simultaneously (ONLY 3 barriers!).
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      // Half 0: keys 0..15
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = warp * 64 + j * 16;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, ks + d, KLD);
        wmma::mma_sync(acc, qa[j], b, acc);
      }
      wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                              wmma::mem_row_major);
      __syncthreads();
      // Sum all 8 warps for keys 0..15 into sc_h0[16][16] (1 thread/elem = 256).
      {
        const int h = tid >> 4;
        const int k = tid & 15;
        const int o = h * SLD + k;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) s += sc8[p * H * SLD + o];
        sc_h0[tid] = s;
      }
      __syncthreads();

      // Half 1: keys 16..31 (all 8 warps write sc8 directly for softmax!)
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = warp * 64 + j * 16;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, ks + 16 * KLD + d, KLD);
        wmma::mma_sync(acc, qa[j], b, acc);
      }
      wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                              wmma::mem_row_major);
      if (tid == 0) any_rescale = 0u;
      __syncthreads();
    }

    // 3. Full 32-lane online softmax across all 32 keys (2 heads/warp).
    {
      const bool live = ((lm >> lane) & 1u) != 0u;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int h = warp + pass * 8;
        float raw;
        if (lane < 16) {
          raw = sc_h0[h * 16 + lane];
        } else {
          const int o = h * SLD + (lane - 16);
          raw = 0.0f;
#pragma unroll
          for (int p = 0; p < 8; ++p) raw += sc8[p * H * SLD + o];
        }
        const float sv = live ? (raw * softmax_scale) : -INFINITY;
        float m = sv;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
        }
        const float m_old = run_m[h];
        const float m_new = fmaxf(m_old, m);
        const float e = live ? __expf(sv - m_new) : 0.0f;
        float l = e;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          l += __shfl_xor_sync(0xFFFFFFFFu, l, x);
        }
        ps[h * PLD + lane] = __float2half(e);
        if (lane == 0) {
          const bool changed = (m_new > m_old);
          const float a = changed ? __expf(m_old - m_new) : 1.0f;
          if (changed) any_rescale = 1u;
          alpha_sh[h] = a;
          run_l[h] = run_l[h] * a + l;
          run_m[h] = m_new;
        }
      }
    }
    __syncthreads();

    // 4. Conditional rescale + P * V + overlapped plan(chunk + 1) on warp 0!
    if (any_rescale) {
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        al[i] = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
      }
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= al[i];
      }
    }
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, ps, PLD);
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int tile = warp + ti * TKW;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
        wmma::load_matrix_sync(b, ks + tile * 16, KLD);
        wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
      }
      wmma::load_matrix_sync(pa, ps + 16, PLD);
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int tile = warp + ti * TKW;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
        wmma::load_matrix_sync(b, ks + 16 * KLD + tile * 16, KLD);
        wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
      }
    }
    if (chunk + 1 < nchunk && warp == 0) plan(chunk + 1, slot ^ 1);
    __syncthreads();
  }

  float invl[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    invl[i] = 1.0f / run_l[(frag_row_packed >> (i * 4)) & 15u];
  }
  float* stg = reinterpret_cast<float*>(dsm) + warp * 256;
  half* o_tok = out_fp16 + static_cast<size_t>(tok) * H * D;
  const bool grp2 = (cos_sin_cache != nullptr);
  half* o_g0 = out_fp16 + static_cast<size_t>(tok) * 8 * D;
  half* o_g1 = out_fp16 + (static_cast<size_t>(num_tokens) + tok) * 8 * D;
  const float* cs_row = nullptr;
  if (cos_sin_cache != nullptr) {
    int32_t rp = pos;
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    cs_row = cos_sin_cache + static_cast<int64_t>(rp) * 64;
  }
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int tile = warp + ti * TKW;
#pragma unroll
    for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= invl[i];
    wmma::store_matrix_sync(stg, oacc[ti], 16, wmma::mem_row_major);
    __syncwarp();
    const bool rot_tile = (cs_row != nullptr) && (tile >= 28);
    const int pair_base = (tile - 28) * 8;
    for (int i = lane; i < 128; i += 32) {
      const int r = i >> 3;
      const int p_off = i & 7;
      const int c2 = p_off * 2;
      float v0 = stg[r * 16 + c2];
      float v1 = stg[r * 16 + c2 + 1];
      if (rot_tile) {
        const float a = __half2float(__float2half_rn(v0));
        const float b = __half2float(__float2half_rn(v1));
        const int pair = pair_base + p_off;
        const float cv = __ldg(cs_row + pair);
        const float sv = -__ldg(cs_row + 32 + pair);
        v0 = a * cv - b * sv;
        v1 = a * sv + b * cv;
      }
      half* dst_row = grp2 ? ((r < 8 ? o_g0 : o_g1) + (r & 7) * D) : (o_tok + r * D);
      *reinterpret_cast<half2*>(dst_row + tile * 16 + c2) =
          __floats2half2_rn(v0, v1);
    }
    __syncwarp();
  }
}

// Decode Volta WMMA Split-K MLA Attention (H=16, D=512, KC=32, 8 warps = 256).
__global__ __launch_bounds__(256) void v41_mla_attn_hmma_dec_split_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_cache_fp16,
    const __half* __restrict__ comp_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, __half* __restrict__ opart,
    float* __restrict__ mpart, float* __restrict__ lpart, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t window_size, int32_t topk, float softmax_scale) {
  using namespace nvcuda;
  constexpr int H = 16;
  constexpr int D = 512;
  constexpr int KC = 32;
  constexpr int DEC_WARPS = 8;
  constexpr int QLD = D + 8;
  constexpr int KLD = D + 8;
  constexpr int SLD = KC + 8;
  constexpr int PLD = KC + 8;
  constexpr size_t Q_OFF = 0;
  constexpr size_t K_OFF = Q_OFF + sizeof(half) * H * QLD;
  constexpr size_t S_OFF = K_OFF + sizeof(half) * KC * KLD;
  constexpr size_t P_OFF = S_OFF + sizeof(float) * 2 * H * SLD;
  constexpr size_t T_OFF = P_OFF + sizeof(half) * H * PLD;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* qs = reinterpret_cast<half*>(dsm + Q_OFF);
  half* ks = reinterpret_cast<half*>(dsm + K_OFF);
  float* sc = reinterpret_cast<float*>(dsm + S_OFF);
  half* ps = reinterpret_cast<half*>(dsm + P_OFF);
  float* stage = reinterpret_cast<float*>(dsm + T_OFF);
  __shared__ unsigned live_mask;
  __shared__ const half* srcs[KC];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t nchunk = static_cast<int32_t>(gridDim.y);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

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
  const int32_t k0 = chunk * KC;
  if (k0 >= total_keys) {
    if (tid < H) {
      mpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = -1e30f;
      lpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = 0.0f;
    }
    return;
  }

  if (warp == 0) {
    const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
    const int32_t* seq_bt =
        (seq >= 0)
            ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
            : nullptr;
    const int32_t* tok_topk =
        (comp_count > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk)
                         : nullptr;
    const half* src =
        v41_mla_key_ptr(win_cache_fp16, comp_cache_fp16, seq_bt, tok_topk,
                        k0 + lane, win_start, win_count, comp_limit, comp_count,
                        max_blocks_per_seq, block_size, comp_bs);
    srcs[lane] = src;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, src != nullptr);
    if (lane == 0) live_mask = m;
  }
  __syncthreads();
  const unsigned lm = live_mask;
  if (lm == 0u) {
    if (tid < H) {
      mpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = -1e30f;
      lpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = 0.0f;
    }
    return;
  }

  const half* qt = q_fp16 + static_cast<size_t>(tok) * H * D;
  for (int i = tid; i < H * (D / 8); i += 256) {
    const int h = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    *reinterpret_cast<uint4*>(qs + h * QLD + c) =
        __ldg(reinterpret_cast<const uint4*>(qt + h * D + c));
  }
  // Load 32 key rows in 2 passes of 4 uint4s/thread (low register pressure).
  for (int half_k = 0; half_k < 2; ++half_k) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256;
      const int j = half_k * 16 + (i / (D / 8));
      const int c = (i % (D / 8)) * 8;
      v[u] = ((lm >> j) & 1u)
                 ? __ldcg(reinterpret_cast<const uint4*>(srcs[j] + c))
                 : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256;
      const int j = half_k * 16 + (i / (D / 8));
      const int c = (i % (D / 8)) * 8;
      *reinterpret_cast<uint4*>(ks + j * KLD + c) = v[u];
    }
  }
  __syncthreads();

  if (warp < 4) {
    const int tile = warp & 1;
    const int half_d = warp >> 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll 1
    for (int d = half_d * (D / 2); d < (half_d + 1) * (D / 2); d += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
      wmma::load_matrix_sync(a, qs + d, QLD);
      wmma::load_matrix_sync(b, ks + tile * 16 * KLD + d, KLD);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(sc + half_d * H * SLD + tile * 16, acc, SLD,
                            wmma::mem_row_major);
  }
  __syncthreads();

  for (int h = warp; h < H; h += DEC_WARPS) {
    const bool live = ((lm >> lane) & 1u) != 0u;
    const float raw = sc[h * SLD + lane] + sc[H * SLD + h * SLD + lane];
    const float sv = live ? (raw * softmax_scale) : -INFINITY;
    float m = sv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    }
    const float e = live ? __expf(sv - m) : 0.0f;
    float l = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
    }
    ps[h * PLD + lane] = __float2half(e);
    if (lane == 0) {
      mpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + h] = m;
      lpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + h] = l;
    }
  }
  __syncthreads();

  half* o_tok = opart + (static_cast<size_t>(tok) * nchunk + chunk) * H * D;
  float* st = stage + warp * 256;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
  wmma::load_matrix_sync(pa0, ps, PLD);
  wmma::load_matrix_sync(pa1, ps + 16, PLD);
#pragma unroll 1
  for (int tile = warp; tile < D / 16; tile += DEC_WARPS) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b0, b1;
    wmma::load_matrix_sync(b0, ks + tile * 16, KLD);
    wmma::load_matrix_sync(b1, ks + 16 * KLD + tile * 16, KLD);
    wmma::mma_sync(acc, pa0, b0, acc);
    wmma::mma_sync(acc, pa1, b1, acc);
    wmma::store_matrix_sync(st, acc, 16, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int i = lane; i < 128; i += 32) {
      const int row = i >> 3;
      const int col = (i & 7) * 2;
      *reinterpret_cast<half2*>(o_tok + row * D + tile * 16 + col) =
          __floats2half2_rn(st[row * 16 + col], st[row * 16 + col + 1]);
    }
    __syncwarp();
  }
}

// Decode HMMA combine + optional fused inverse tail-64 RoPE.
__global__ __launch_bounds__(128) void v41_mla_attn_hmma_dec_combine_kernel(
    const __half* __restrict__ opart, const float* __restrict__ mpart,
    const float* __restrict__ lpart, const float* __restrict__ sink,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t nchunk, int32_t max_position) {
  constexpr int H = 16;
  constexpr int D = 512;
  __shared__ float wsh[64];
  __shared__ float inv_l;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || h >= H) return;

  const size_t base = static_cast<size_t>(tok) * nchunk * H + h;
  if (tid < 32) {
    float M = __ldg(sink + h);
    for (int c = tid; c < nchunk; c += 32) {
      if (lpart[base + static_cast<size_t>(c) * H] > 0.0f) {
        M = fmaxf(M, mpart[base + static_cast<size_t>(c) * H]);
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xFFFFFFFFu, M, o));
    }
    float L = 0.0f;
    for (int c = tid; c < nchunk; c += 32) {
      const float l = lpart[base + static_cast<size_t>(c) * H];
      const float w =
          (l > 0.0f) ? __expf(mpart[base + static_cast<size_t>(c) * H] - M)
                     : 0.0f;
      wsh[c] = w;
      L += w * l;
    }
    for (int o = 16; o > 0; o >>= 1) {
      L += __shfl_xor_sync(0xFFFFFFFFu, L, o);
    }
    if (tid == 0) inv_l = 1.0f / (L + __expf(__ldg(sink + h) - M));
  }
  __syncthreads();

  const float inv = inv_l;
  const int d = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int c = 0; c < nchunk; ++c) {
    const float w = wsh[c];
    if (w == 0.0f) continue;
    const uint2 v = *reinterpret_cast<const uint2*>(
        opart + ((static_cast<size_t>(tok) * nchunk + c) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
  }

  float v0 = a0 * inv;
  float v1 = a1 * inv;
  float v2 = a2 * inv;
  float v3 = a3 * inv;
  if (cos_sin_cache != nullptr && d >= D - 64) {
    v0 = __half2float(__float2half_rn(v0));
    v1 = __half2float(__float2half_rn(v1));
    v2 = __half2float(__float2half_rn(v2));
    v3 = __half2float(__float2half_rn(v3));
    int32_t rp = __ldg(positions + tok);
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int p0 = (d - (D - 64)) >> 1;
    const int p1 = p0 + 1;
    const float c0 = __ldg(cs + p0), s0 = -__ldg(cs + 32 + p0);
    const float c1 = __ldg(cs + p1), s1 = -__ldg(cs + 32 + p1);
    const float r0 = v0 * c0 - v1 * s0;
    const float r1 = v0 * s0 + v1 * c0;
    const float r2 = v2 * c1 - v3 * s1;
    const float r3 = v2 * s1 + v3 * c1;
    v0 = r0;
    v1 = r1;
    v2 = r2;
    v3 = r3;
  }
  const size_t out_off =
      (cos_sin_cache != nullptr)
          ? ((static_cast<size_t>(h >> 3) * num_tokens + tok) * 8 + (h & 7)) * D + d
          : (static_cast<size_t>(tok) * H + h) * D + d;
  auto* output = reinterpret_cast<half2*>(out_fp16 + out_off);
  output[0] = __floats2half2_rn(v0, v1);
  output[1] = __floats2half2_rn(v2, v3);
}

// Fused Attention Prep: Q tail-64 RoPE + KV RMSNorm(512) + KV RoPE + paged
// window KV cache write (replaces 4 launches with 1 launch!).
__global__ __launch_bounds__(128, 4) void v41_attn_prep_fp16_kernel(
    __half* __restrict__ q_inout, const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ win_cache_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t max_position, float norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t pos = __ldg(positions + tok);
  int32_t rp = pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  if (y_blk > 0) {
    // 4 Q heads per CTA (4 warps x 32 lanes).
    const int32_t h = (y_blk - 1) * 4 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    __half* ptr = q_inout +
                  (static_cast<int64_t>(tok) * num_q_heads + h) * 512 + 448 +
                  lane * 2;
    const float a = __half2float(ptr[0]);
    const float b = __half2float(ptr[1]);
    ptr[0] = __float2half_rn(a * c - b * s);
    ptr[1] = __float2half_rn(a * s + b * c);
    return;
  }

  // y_blk == 0: KV RMSNorm(512) + tail-64 RoPE + paged win_cache write.
  __shared__ alignas(16) __half s_kv[512];
  __shared__ float s_red[4];

  const __half* src = kv_raw_fp16 + static_cast<int64_t>(tok) * 512;
  const uint2 xu = __ldg(reinterpret_cast<const uint2*>(src) + tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq =
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)));
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_norm_w_fp16) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  const half2 h0 =
      __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
  const half2 h1 =
      __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
  reinterpret_cast<uint2*>(s_kv)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
  __syncthreads();

  if (tid < 32) {
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const float a = __half2float(s_kv[448 + tid * 2]);
    const float b = __half2float(s_kv[448 + tid * 2 + 1]);
    s_kv[448 + tid * 2] = __float2half_rn(a * c - b * s);
    s_kv[448 + tid * 2 + 1] = __float2half_rn(a * s + b * c);
  }
  __syncthreads();

  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq >= 0 && pos >= 0 && tid < 64) {
    const int32_t lb = pos / block_size;
    const int32_t off = pos - lb * block_size;
    if (lb >= 0 && lb < max_blocks_per_seq) {
      const int32_t pb =
          __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq +
                lb);
      if (pb >= 0) {
        __half* dst =
            win_cache_fp16 + (static_cast<int64_t>(pb) * block_size + off) * 512;
        reinterpret_cast<uint4*>(dst)[tid] =
            reinterpret_cast<const uint4*>(s_kv)[tid];
      }
    }
  }
}


static OnecatStatus v41_mla_attn_dispatch_impl(
    OnecatSession sess, const OnecatMlaAttnDesc* desc, bool use_invrope,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_q_heads = desc->num_q_heads;
  const int32_t head_dim = (desc->head_dim > 0) ? desc->head_dim : 512;
  const int32_t max_blocks_per_seq = desc->max_blocks_per_seq;
  const int32_t block_size = desc->block_size;
  const int32_t ratio = desc->ratio;
  const int32_t window_size = desc->window_size;
  const int32_t topk = desc->topk;
  const float softmax_scale = desc->softmax_scale;
  const float* cos_sin_cache = use_invrope ? desc->cos_sin_cache : nullptr;
  const int32_t max_position = use_invrope ? desc->max_position : 1;
  if (num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->q_fp16 || !desc->win_cache_fp16 || !desc->block_table ||
      !desc->token_to_seq || !desc->positions || !desc->attn_sink_fp32 ||
      !desc->out_fp16 || num_q_heads <= 0 || head_dim <= 0 ||
      max_blocks_per_seq <= 0 || block_size <= 0 || window_size <= 0 ||
      (ratio != 0 && ratio != 1 && ratio != 2) ||
      (use_invrope && desc->max_position <= 0)) {
    onecat::detail::set_last_error("onecat_attn_mla_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Generic runtime-head_dim fallback for non-512 latent dimensions.
  if (head_dim != 512) {
    const dim3 ggrid(static_cast<unsigned int>(num_tokens),
                     static_cast<unsigned int>(num_q_heads));
    const size_t smem = static_cast<size_t>(head_dim) * 2u * sizeof(float);
    onecat::mla_detail::mla_attn_generic_kernel<<<ggrid, 128, smem,
                                                  cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->win_cache_fp16),
        static_cast<const __half*>(desc->comp_cache_fp16), desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices,
        desc->attn_sink_fp32, cos_sin_cache,
        static_cast<__half*>(desc->out_fp16), num_tokens, num_q_heads, head_dim,
        max_blocks_per_seq, block_size, ratio, window_size, topk, max_position,
        softmax_scale);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_fp16(generic)");
  }

  // Fast Volta TensorCore WMMA path for standard TP4 geometry (H == 16, D == 512).
  if (num_q_heads == 16) {
    const int32_t max_width = window_size + ((ratio > 0) ? topk : 0);
    const int32_t nchunk = (max_width + 31) / 32;
    const size_t m_bytes =
        ((static_cast<size_t>(num_tokens) * nchunk * 16u * sizeof(float) +
          255u) &
         ~size_t(255u));
    const size_t o_bytes =
        static_cast<size_t>(num_tokens) * nchunk * 16u * 512u * sizeof(__half);
    const bool use_dec_split =
        (num_tokens <= 16) && (nchunk > 0) && (nchunk <= 64) &&
        (desc->workspace != nullptr) &&
        (2u * m_bytes + o_bytes <= desc->workspace_bytes);

    if (use_dec_split) {
      constexpr int kDecSmem =
          static_cast<int>(sizeof(half) * (16 * 520 + 32 * 520) +
                           sizeof(float) * (2 * 16 * 40) +
                           sizeof(half) * (16 * 40) +
                           sizeof(float) * (8 * 256));
      static std::atomic<uint32_t> dec_smem_mask{0u};
      const uint32_t dev_bit =
          (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
      if (dev_bit == 0u || (dec_smem_mask.load(std::memory_order_relaxed) &
                            dev_bit) == 0u) {
        cudaFuncSetAttribute(v41_mla_attn_hmma_dec_split_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kDecSmem);
        if (dev_bit != 0u) {
          dec_smem_mask.fetch_or(dev_bit, std::memory_order_relaxed);
        }
      }
      auto* ws = static_cast<uint8_t*>(desc->workspace);
      auto* pm = reinterpret_cast<float*>(ws);
      auto* pl = reinterpret_cast<float*>(ws + m_bytes);
      auto* po = reinterpret_cast<__half*>(ws + 2u * m_bytes);
      const dim3 grid(static_cast<unsigned int>(num_tokens),
                      static_cast<unsigned int>(nchunk));
      v41_mla_attn_hmma_dec_split_kernel<<<grid, 256, kDecSmem, cu_stream>>>(
          static_cast<const __half*>(desc->q_fp16),
          static_cast<const __half*>(desc->win_cache_fp16),
          static_cast<const __half*>(desc->comp_cache_fp16), desc->block_table,
          desc->token_to_seq, desc->positions, desc->topk_indices, po, pm, pl,
          num_tokens, max_blocks_per_seq, block_size, ratio, window_size, topk,
          softmax_scale);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "v41_mla_attn_hmma_dec_split_kernel");
      if (st != ONECAT_OK) return st;

      const dim3 cgrid(static_cast<unsigned int>(num_tokens), 16u);
      v41_mla_attn_hmma_dec_combine_kernel<<<cgrid, 128, 0, cu_stream>>>(
          po, pm, pl, desc->attn_sink_fp32, cos_sin_cache, desc->positions,
          static_cast<__half*>(desc->out_fp16), num_tokens, nchunk,
          max_position);
      return onecat::detail::check_cuda(cudaGetLastError(),
                                        "v41_mla_attn_hmma_dec_combine_kernel");
    }

    constexpr int kPfSmem =
        static_cast<int>(sizeof(half) * (32 * 520) +
                         sizeof(float) * (8 * 16 * 20 + 16 * 16) +
                         sizeof(half) * (16 * 40) + 256);
    static std::atomic<uint32_t> pf_smem_mask{0u};
    const uint32_t dev_bit =
        (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
    if (dev_bit == 0u ||
        (pf_smem_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
      cudaFuncSetAttribute(v41_mla_attn_hmma_prefill_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           kPfSmem);
      cudaFuncSetAttribute(v41_mla_attn_hmma_prefill_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      if (dev_bit != 0u) {
        pf_smem_mask.fetch_or(dev_bit, std::memory_order_relaxed);
      }
    }
    v41_mla_attn_hmma_prefill_kernel<<<static_cast<unsigned int>(num_tokens),
                                       256, kPfSmem, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->win_cache_fp16),
        static_cast<const __half*>(desc->comp_cache_fp16), desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices,
        desc->attn_sink_fp32, cos_sin_cache,
        static_cast<__half*>(desc->out_fp16), num_tokens, max_blocks_per_seq,
        block_size, ratio, window_size, topk, max_position, softmax_scale);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "v41_mla_attn_hmma_prefill_kernel");
  }

  // Fallback for non-16 head counts (D == 512).
  const int32_t head_groups = (num_q_heads + 7) / 8;
  int32_t num_splits = 1;
  if (num_tokens <= 8 && desc->workspace != nullptr) {
    const int32_t desired = (num_tokens <= 2) ? 16 : 8;
    const size_t total_slots =
        static_cast<size_t>(num_tokens) * num_q_heads * desired;
    const size_t m_bytes =
        ((total_slots * sizeof(float) + 255u) & ~size_t(255u));
    const size_t l_bytes = m_bytes;
    const size_t o_bytes = total_slots * 512u * sizeof(float);
    if (m_bytes + l_bytes + o_bytes <= desc->workspace_bytes) {
      num_splits = desired;
    }
  }

  OnecatStatus st = ONECAT_OK;
  if (num_splits > 1) {
    const size_t total_slots =
        static_cast<size_t>(num_tokens) * num_q_heads * num_splits;
    const size_t m_bytes =
        ((total_slots * sizeof(float) + 255u) & ~size_t(255u));
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* pm = reinterpret_cast<float*>(ws);
    auto* pl = reinterpret_cast<float*>(ws + m_bytes);
    auto* po = reinterpret_cast<float*>(ws + 2u * m_bytes);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>(head_groups),
                    static_cast<unsigned int>(num_splits));
    v41_mla_attn_kernel<true><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->win_cache_fp16),
        static_cast<const __half*>(desc->comp_cache_fp16), desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices,
        desc->attn_sink_fp32, static_cast<__half*>(desc->out_fp16), pm, pl, po,
        num_tokens, num_q_heads, max_blocks_per_seq, block_size, ratio,
        window_size, topk, softmax_scale, num_splits);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_fp16(splitk)");
    if (st != ONECAT_OK) return st;
    const dim3 cgrid(static_cast<unsigned int>(num_tokens),
                     static_cast<unsigned int>(num_q_heads));
    v41_mla_attn_combine_kernel<<<cgrid, 256, 0, cu_stream>>>(
        pm, pl, po, static_cast<__half*>(desc->out_fp16), num_tokens,
        num_q_heads, num_splits);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_fp16(combine)");
  } else {
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>(head_groups));
    v41_mla_attn_kernel<false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->win_cache_fp16),
        static_cast<const __half*>(desc->comp_cache_fp16), desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices,
        desc->attn_sink_fp32, static_cast<__half*>(desc->out_fp16), nullptr,
        nullptr, nullptr, num_tokens, num_q_heads, max_blocks_per_seq,
        block_size, ratio, window_size, topk, softmax_scale, 1);
    st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_fp16");
  }
  if (st != ONECAT_OK) return st;
  if (cos_sin_cache != nullptr) {
    OnecatRopeTailDesc rope_desc{};
    rope_desc.x_inout = desc->out_fp16;
    rope_desc.cos_sin_cache = cos_sin_cache;
    rope_desc.positions = desc->positions;
    rope_desc.num_tokens = num_tokens;
    rope_desc.num_heads = num_q_heads;
    rope_desc.head_dim = 512;
    rope_desc.max_position = max_position;
    rope_desc.pos_offset = 0;
    rope_desc.inverse = true;
    return onecat_rope_apply_tail64_fp16(&rope_desc, stream);
  }
  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// MLA Attention C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_mla_fp16(OnecatSession sess,
                                  const OnecatMlaAttnDesc* desc,
                                  OnecatStream stream) {
  return v41_mla_attn_dispatch_impl(sess, desc, false, stream);
}

OnecatStatus onecat_attn_mla_invrope_fp16(OnecatSession sess,
                                          const OnecatMlaAttnDesc* desc,
                                          OnecatStream stream) {
  return v41_mla_attn_dispatch_impl(sess, desc, true, stream);
}

OnecatStatus onecat_attn_mla_prep_fp16(const OnecatMlaPrepDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_prep_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t head_dim = (desc->head_dim > 0) ? desc->head_dim : 512;
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->q_inout || !desc->kv_raw_fp16 || !desc->kv_norm_w_fp16 ||
      !desc->win_cache_fp16 || !desc->cos_sin_cache || !desc->block_table ||
      !desc->token_to_seq || !desc->positions || desc->num_q_heads <= 0 ||
      head_dim <= 0 || desc->max_blocks_per_seq <= 0 || desc->block_size <= 0 ||
      desc->max_position <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_prep_fp16");
  }
  const int32_t q_y = (desc->num_q_heads + 3) / 4;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(1 + q_y));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (head_dim != 512) {
    const size_t smem = static_cast<size_t>(head_dim) * sizeof(float);
    onecat::mla_detail::mla_prep_generic_kernel<<<grid, 128, smem, cu_stream>>>(
        static_cast<__half*>(desc->q_inout),
        static_cast<const __half*>(desc->kv_raw_fp16),
        static_cast<const __half*>(desc->kv_norm_w_fp16),
        static_cast<__half*>(desc->win_cache_fp16), desc->cos_sin_cache,
        desc->block_table, desc->token_to_seq, desc->positions,
        desc->num_tokens, desc->num_q_heads, head_dim, desc->max_blocks_per_seq,
        desc->block_size, desc->max_position, desc->norm_eps);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_attn_mla_prep_fp16(generic)");
  }
  v41_attn_prep_fp16_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<__half*>(desc->q_inout),
      static_cast<const __half*>(desc->kv_raw_fp16),
      static_cast<const __half*>(desc->kv_norm_w_fp16),
      static_cast<__half*>(desc->win_cache_fp16), desc->cos_sin_cache,
      desc->block_table, desc->token_to_seq, desc->positions, desc->num_tokens,
      desc->num_q_heads, desc->max_blocks_per_seq, desc->block_size,
      desc->max_position, desc->norm_eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_prep_fp16");
}

}  // extern "C"
