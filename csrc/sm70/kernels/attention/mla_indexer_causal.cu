// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 Dual-Table RoPE, C2 Pool/Write,
// Causal MLA Indexer Partial Scorer (FP32/FP16) & Radix Top-K.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

namespace {

// ----------------------------------------------------------------------------
// 1. DeepSeek-V4.1 Dual-Table RoPE Cache Init & Interleaved Tail-64 Rotate
// ----------------------------------------------------------------------------

struct V41RopeFreqs {
  double f[32];
};

__global__ __launch_bounds__(256, 4) void v41_rope_init_cache_kernel(
    float* __restrict__ cos_sin_cache, int32_t max_position,
    V41RopeFreqs freqs) {
  const int32_t pos = static_cast<int32_t>(blockIdx.x) * 8 +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t i = static_cast<int32_t>(threadIdx.x) & 31;
  if (pos >= max_position) {
    return;
  }

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double raw_angle = static_cast<double>(pos) * freqs.f[i];
  const double turns = rint(raw_angle * kInvTwoPi);
  const float reduced = static_cast<float>(raw_angle - turns * kTwoPi);
  float s = 0.0f;
  float c = 1.0f;
  sincosf(reduced, &s, &c);
  float* row = cos_sin_cache + static_cast<int64_t>(pos) * 64;
  row[i] = c;
  row[32 + i] = s;
}

__global__ __launch_bounds__(128, 4) void v41_apply_rope_tail64_fp16_kernel(
    __half* __restrict__ x_inout, const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_heads, int32_t head_dim, int32_t max_position,
    int32_t pos_offset, bool inverse) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t th = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t total = num_tokens * num_heads;
  if (th >= total) {
    return;
  }
  const int32_t tok = th / num_heads;
  int32_t p = __ldg(positions + tok) + pos_offset;
  if (p < 0) {
    p = 0;
  } else if (p >= max_position) {
    p = max_position - 1;
  }
  const float* cs = cos_sin_cache + static_cast<int64_t>(p) * 64;
  const float c = __ldg(cs + lane);
  float s = __ldg(cs + 32 + lane);
  if (inverse) {
    s = -s;
  }
  __half* ptr = x_inout + static_cast<int64_t>(th) * head_dim +
                (head_dim - 64) + lane * 2;
  const float a = __half2float(ptr[0]);
  const float b = __half2float(ptr[1]);
  ptr[0] = __float2half_rn(a * c - b * s);
  ptr[1] = __float2half_rn(a * s + b * c);
}


// ----------------------------------------------------------------------------
// 3. Ratio-2 Softmax-2 Compressor + Paged Latent Write (Ratio 1 & 2)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void v41_c2_pool_norm_kernel(
    const float* __restrict__ kv_fp32, const float* __restrict__ score_fp32,
    const __half* __restrict__ norm_w_fp16,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const float* __restrict__ partial_state_fp32,
    __half* __restrict__ out_fp16, int32_t num_tokens, float eps) {
  __shared__ float s_red[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }

  const int32_t pos = __ldg(positions + tok);
  const bool done = (pos >= 0) && (((pos + 1) & 1) == 0);
  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;

  float v0 = 0.0f;
  float v1 = 0.0f;
  if (done) {
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t first = (seq >= 0) ? __ldg(query_start_loc + seq) : tok;
    const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;

    const float c_kv0 = __ldg(kv_fp32 + static_cast<int64_t>(tok) * 512 + d0);
    const float c_kv1 = __ldg(kv_fp32 + static_cast<int64_t>(tok) * 512 + d1);
    const float c_sc0 =
        __ldg(score_fp32 + static_cast<int64_t>(tok) * 512 + d0);
    const float c_sc1 =
        __ldg(score_fp32 + static_cast<int64_t>(tok) * 512 + d1);

    float p_kv0 = 0.0f, p_kv1 = 0.0f;
    float p_sc0 = 0.0f, p_sc1 = 0.0f;
    if (tok > first) {
      p_kv0 = __ldg(kv_fp32 + static_cast<int64_t>(tok - 1) * 512 + d0);
      p_kv1 = __ldg(kv_fp32 + static_cast<int64_t>(tok - 1) * 512 + d1);
      p_sc0 = __ldg(score_fp32 + static_cast<int64_t>(tok - 1) * 512 + d0);
      p_sc1 = __ldg(score_fp32 + static_cast<int64_t>(tok - 1) * 512 + d1);
    } else if (pos > 0 && slot >= 0) {
      const float* ps =
          partial_state_fp32 + static_cast<int64_t>(slot) * 2 * 512;
      p_kv0 = __ldg(ps + d0);
      p_kv1 = __ldg(ps + d1);
      p_sc0 = __ldg(ps + 512 + d0);
      p_sc1 = __ldg(ps + 512 + d1);
    }

    const float m0 = fmaxf(p_sc0, c_sc0);
    const float a0 = expf(p_sc0 - m0);
    const float b0 = expf(c_sc0 - m0);
    const float d_sum0 = a0 + b0;
    v0 = __half2float(
        __float2half_rn((a0 / d_sum0) * p_kv0 + (b0 / d_sum0) * c_kv0));

    const float m1 = fmaxf(p_sc1, c_sc1);
    const float a1 = expf(p_sc1 - m1);
    const float b1 = expf(c_sc1 - m1);
    const float d_sum1 = a1 + b1;
    v1 = __half2float(
        __float2half_rn((a1 / d_sum1) * p_kv1 + (b1 / d_sum1) * c_kv1));
  }

  const float tot_sq = v41_block_reduce_sum<8>(v0 * v0 + v1 * v1, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
  __half* out_row = out_fp16 + static_cast<int64_t>(tok) * 512;
  out_row[d0] =
      __float2half_rn(v0 * inv_rms * __half2float(__ldg(norm_w_fp16 + d0)));
  out_row[d1] =
      __float2half_rn(v1 * inv_rms * __half2float(__ldg(norm_w_fp16 + d1)));
}

__global__ __launch_bounds__(256, 4) void v41_c2_update_state_kernel(
    const float* __restrict__ kv_fp32, const float* __restrict__ score_fp32,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    float* __restrict__ partial_state_fp32, int32_t num_seqs) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (seq >= num_seqs) {
    return;
  }
  const int32_t first = __ldg(query_start_loc + seq);
  const int32_t end = __ldg(query_start_loc + seq + 1);
  const int32_t slot = __ldg(state_slots + seq);
  if (end <= first || slot < 0) {
    return;
  }
  const int32_t t_last = end - 1;
  const int32_t pos_last = __ldg(positions + t_last);
  const bool done_last = (pos_last >= 0) && (((pos_last + 1) & 1) == 0);
  const int32_t d0 = tid;
  const int32_t d1 = tid + 256;
  float* ps = partial_state_fp32 + static_cast<int64_t>(slot) * 2 * 512;
  if (done_last) {
    ps[d0] = 0.0f;
    ps[d1] = 0.0f;
    ps[512 + d0] = 0.0f;
    ps[512 + d1] = 0.0f;
  } else {
    ps[d0] = __ldg(kv_fp32 + static_cast<int64_t>(t_last) * 512 + d0);
    ps[d1] = __ldg(kv_fp32 + static_cast<int64_t>(t_last) * 512 + d1);
    ps[512 + d0] = __ldg(score_fp32 + static_cast<int64_t>(t_last) * 512 + d0);
    ps[512 + d1] = __ldg(score_fp32 + static_cast<int64_t>(t_last) * 512 + d1);
  }
}

__global__ __launch_bounds__(128, 4) void v41_paged_latent_write_fp16_kernel(
    const __half* __restrict__ src_fp16, __half* __restrict__ kv_cache_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t dim) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  const int32_t pos = __ldg(positions + tok);
  if (pos < 0 || ((pos + 1) % ratio != 0)) {
    return;
  }
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) {
    return;
  }
  const int32_t lb = pos / block_size;
  if (lb >= max_blocks_per_seq) {
    return;
  }
  const int32_t pb =
      __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  if (pb < 0) {
    return;
  }
  const int32_t comp_bs = block_size / ratio;
  const int32_t row_in_blk = (pos % block_size) / ratio;
  const auto* src_u4 =
      reinterpret_cast<const uint4*>(src_fp16 + static_cast<int64_t>(tok) * dim);
  auto* dst_u4 = reinterpret_cast<uint4*>(
      kv_cache_fp16 +
      (static_cast<int64_t>(pb) * comp_bs + row_in_blk) * dim);
  const int32_t u4_count = dim >> 3;
  for (int32_t i = tid; i < u4_count; i += 128) {
    dst_u4[i] = __ldg(src_u4 + i);
  }
}

// ----------------------------------------------------------------------------
// 4. Causal TP4-Friendly MLA Indexer Partial Scorer + Causal Top-K
// ----------------------------------------------------------------------------

template <int kFixedHeads>
__global__ __launch_bounds__(128, 3) void v41_mla_index_score_partial_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const float* __restrict__ q_weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, float* __restrict__ out_scores,
    int32_t page_size_comp, int32_t max_blocks_per_seq, int32_t ratio,
    int32_t max_comp_len) {
  static_assert(kFixedHeads == 4 || kFixedHeads == 8 || kFixedHeads == 32,
                "kFixedHeads must be 4, 8, or 32");
  constexpr int kKB = 64;
  constexpr int kDim = 128;
  constexpr int kStride = 132;
  constexpr int kWarps = 4;
  constexpr int kHeadsPerWarp = kFixedHeads / kWarps;

  __shared__ alignas(16) __half s_q[kFixedHeads][kStride];
  __shared__ float s_w[kFixedHeads];
  __shared__ alignas(16) __half s_k[kKB][kStride];
  __shared__ float s_partial[kWarps][kKB];
  __shared__ uint8_t s_valid[kKB];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t pos = __ldg(positions + row);
  const int32_t cap = max_blocks_per_seq * page_size_comp;
  const int32_t max_vis = (max_comp_len < cap) ? max_comp_len : cap;
  const int32_t raw_vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
  const int32_t visible =
      (raw_vis < 0) ? 0 : ((raw_vis > max_vis) ? max_vis : raw_vis);

  const int32_t* seq_blocks =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
                 : nullptr;
  float* out_row = out_scores + static_cast<int64_t>(row) * max_comp_len;

  const __half* q_row =
      q_idx + static_cast<int64_t>(row) * (kFixedHeads * kDim);
  const int32_t total_q_u4 = kFixedHeads * (kDim / 8);
  for (int32_t idx = tid; idx < total_q_u4; idx += 128) {
    const int32_t h = idx >> 4;
    const int32_t seg = idx & 15;
    const uint4 qv =
        __ldg(reinterpret_cast<const uint4*>(q_row + h * kDim) + seg);
    *reinterpret_cast<uint2*>(&s_q[h][seg * 8]) = make_uint2(qv.x, qv.y);
    *reinterpret_cast<uint2*>(&s_q[h][seg * 8 + 4]) = make_uint2(qv.z, qv.w);
  }
  if (tid < kFixedHeads) {
    s_w[tid] = __ldg(q_weights + static_cast<int64_t>(row) * kFixedHeads + tid);
  }
  __syncthreads();

  const int32_t sub_lane = tid & 15;
  const int32_t k_grp = tid >> 4;
  const int32_t k0 = lane;
  const int32_t k1 = lane + 32;
  const int32_t h_warp_base = warp * kHeadsPerWarp;

  for (int32_t col_base = static_cast<int32_t>(blockIdx.y) * kKB;
       col_base < max_comp_len;
       col_base += static_cast<int32_t>(gridDim.y) * kKB) {
    if (col_base >= visible || seq_blocks == nullptr) {
      if (tid < kKB) {
        const int32_t col = col_base + tid;
        if (col < max_comp_len) {
          out_row[col] = 0.0f;
        }
      }
      continue;
    }

#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t k_loc = iter * 8 + k_grp;
      const int32_t col = col_base + k_loc;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint8_t valid_flag = 0u;
      if (col < visible) {
        const int32_t logical_page = col / page_size_comp;
        const int32_t page_off = col - logical_page * page_size_comp;
        const int32_t phys_block = __ldg(seq_blocks + logical_page);
        if (phys_block >= 0) {
          const int64_t k_off =
              (static_cast<int64_t>(phys_block) * page_size_comp + page_off) *
                  kDim +
              sub_lane * 8;
          kv = __ldg(reinterpret_cast<const uint4*>(k_idx_cache + k_off));
          valid_flag = 1u;
        }
      }
      *reinterpret_cast<uint2*>(&s_k[k_loc][sub_lane * 8]) =
          make_uint2(kv.x, kv.y);
      *reinterpret_cast<uint2*>(&s_k[k_loc][sub_lane * 8 + 4]) =
          make_uint2(kv.z, kv.w);
      if (sub_lane == 0) {
        s_valid[k_loc] = valid_flag;
      }
    }
    __syncthreads();

    float warp_sum0 = 0.0f;
    float warp_sum1 = 0.0f;

    if constexpr (kHeadsPerWarp == 1) {
      const int32_t h0 = h_warp_base;
      float a00 = 0.0f, a01 = 0.0f;
#pragma unroll 8
      for (int32_t d = 0; d < kDim; d += 4) {
        const uint2 k0_u2 = *reinterpret_cast<const uint2*>(&s_k[k0][d]);
        const uint2 k1_u2 = *reinterpret_cast<const uint2*>(&s_k[k1][d]);
        const uint2 q0_u2 = *reinterpret_cast<const uint2*>(&s_q[h0][d]);
        const float2 ka0 =
            __half22float2(*reinterpret_cast<const half2*>(&k0_u2.x));
        const float2 kb0 =
            __half22float2(*reinterpret_cast<const half2*>(&k0_u2.y));
        const float2 ka1 =
            __half22float2(*reinterpret_cast<const half2*>(&k1_u2.x));
        const float2 kb1 =
            __half22float2(*reinterpret_cast<const half2*>(&k1_u2.y));
        const float2 qa =
            __half22float2(*reinterpret_cast<const half2*>(&q0_u2.x));
        const float2 qb =
            __half22float2(*reinterpret_cast<const half2*>(&q0_u2.y));
        a00 = fmaf(qa.x, ka0.x, a00);
        a00 = fmaf(qa.y, ka0.y, a00);
        a00 = fmaf(qb.x, kb0.x, a00);
        a00 = fmaf(qb.y, kb0.y, a00);
        a01 = fmaf(qa.x, ka1.x, a01);
        a01 = fmaf(qa.y, ka1.y, a01);
        a01 = fmaf(qb.x, kb1.x, a01);
        a01 = fmaf(qb.y, kb1.y, a01);
      }
      const float w0 = s_w[h0];
      warp_sum0 = fmaxf(a00, 0.0f) * w0;
      warp_sum1 = fmaxf(a01, 0.0f) * w0;
    } else if constexpr (kHeadsPerWarp == 2) {
      const int32_t h0 = h_warp_base;
      const int32_t h1 = h_warp_base + 1;
      float a00 = 0.0f, a01 = 0.0f;
      float a10 = 0.0f, a11 = 0.0f;
#pragma unroll 4
      for (int32_t d = 0; d < kDim; d += 4) {
        const uint2 k0_u2 = *reinterpret_cast<const uint2*>(&s_k[k0][d]);
        const uint2 k1_u2 = *reinterpret_cast<const uint2*>(&s_k[k1][d]);
        const float2 ka0 =
            __half22float2(*reinterpret_cast<const half2*>(&k0_u2.x));
        const float2 kb0 =
            __half22float2(*reinterpret_cast<const half2*>(&k0_u2.y));
        const float2 ka1 =
            __half22float2(*reinterpret_cast<const half2*>(&k1_u2.x));
        const float2 kb1 =
            __half22float2(*reinterpret_cast<const half2*>(&k1_u2.y));
        const uint2 q0_u2 = *reinterpret_cast<const uint2*>(&s_q[h0][d]);
        const float2 q0a =
            __half22float2(*reinterpret_cast<const half2*>(&q0_u2.x));
        const float2 q0b =
            __half22float2(*reinterpret_cast<const half2*>(&q0_u2.y));
        a00 = fmaf(q0a.x, ka0.x, a00);
        a00 = fmaf(q0a.y, ka0.y, a00);
        a00 = fmaf(q0b.x, kb0.x, a00);
        a00 = fmaf(q0b.y, kb0.y, a00);
        a01 = fmaf(q0a.x, ka1.x, a01);
        a01 = fmaf(q0a.y, ka1.y, a01);
        a01 = fmaf(q0b.x, kb1.x, a01);
        a01 = fmaf(q0b.y, kb1.y, a01);
        const uint2 q1_u2 = *reinterpret_cast<const uint2*>(&s_q[h1][d]);
        const float2 q1a =
            __half22float2(*reinterpret_cast<const half2*>(&q1_u2.x));
        const float2 q1b =
            __half22float2(*reinterpret_cast<const half2*>(&q1_u2.y));
        a10 = fmaf(q1a.x, ka0.x, a10);
        a10 = fmaf(q1a.y, ka0.y, a10);
        a10 = fmaf(q1b.x, kb0.x, a10);
        a10 = fmaf(q1b.y, kb0.y, a10);
        a11 = fmaf(q1a.x, ka1.x, a11);
        a11 = fmaf(q1a.y, ka1.y, a11);
        a11 = fmaf(q1b.x, kb1.x, a11);
        a11 = fmaf(q1b.y, kb1.y, a11);
      }
      const float w0 = s_w[h0];
      const float w1 = s_w[h1];
      warp_sum0 = fmaxf(a00, 0.0f) * w0 + fmaxf(a10, 0.0f) * w1;
      warp_sum1 = fmaxf(a01, 0.0f) * w0 + fmaxf(a11, 0.0f) * w1;
    } else {
      for (int32_t hg = 0; hg < kHeadsPerWarp; hg += 4) {
        const int32_t h0 = h_warp_base + hg + 0;
        const int32_t h1 = h_warp_base + hg + 1;
        const int32_t h2 = h_warp_base + hg + 2;
        const int32_t h3 = h_warp_base + hg + 3;
        float a00 = 0.0f, a01 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f;
#pragma unroll 2
        for (int32_t d = 0; d < kDim; d += 4) {
          const uint2 k0_u2 = *reinterpret_cast<const uint2*>(&s_k[k0][d]);
          const uint2 k1_u2 = *reinterpret_cast<const uint2*>(&s_k[k1][d]);
          const float2 ka0 =
              __half22float2(*reinterpret_cast<const half2*>(&k0_u2.x));
          const float2 kb0 =
              __half22float2(*reinterpret_cast<const half2*>(&k0_u2.y));
          const float2 ka1 =
              __half22float2(*reinterpret_cast<const half2*>(&k1_u2.x));
          const float2 kb1 =
              __half22float2(*reinterpret_cast<const half2*>(&k1_u2.y));
          {
            const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[h0][d]);
            const float2 qa =
                __half22float2(*reinterpret_cast<const half2*>(&qu.x));
            const float2 qb =
                __half22float2(*reinterpret_cast<const half2*>(&qu.y));
            a00 = fmaf(qa.x, ka0.x, a00);
            a00 = fmaf(qa.y, ka0.y, a00);
            a00 = fmaf(qb.x, kb0.x, a00);
            a00 = fmaf(qb.y, kb0.y, a00);
            a01 = fmaf(qa.x, ka1.x, a01);
            a01 = fmaf(qa.y, ka1.y, a01);
            a01 = fmaf(qb.x, kb1.x, a01);
            a01 = fmaf(qb.y, kb1.y, a01);
          }
          {
            const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[h1][d]);
            const float2 qa =
                __half22float2(*reinterpret_cast<const half2*>(&qu.x));
            const float2 qb =
                __half22float2(*reinterpret_cast<const half2*>(&qu.y));
            a10 = fmaf(qa.x, ka0.x, a10);
            a10 = fmaf(qa.y, ka0.y, a10);
            a10 = fmaf(qb.x, kb0.x, a10);
            a10 = fmaf(qb.y, kb0.y, a10);
            a11 = fmaf(qa.x, ka1.x, a11);
            a11 = fmaf(qa.y, ka1.y, a11);
            a11 = fmaf(qb.x, kb1.x, a11);
            a11 = fmaf(qb.y, kb1.y, a11);
          }
          {
            const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[h2][d]);
            const float2 qa =
                __half22float2(*reinterpret_cast<const half2*>(&qu.x));
            const float2 qb =
                __half22float2(*reinterpret_cast<const half2*>(&qu.y));
            a20 = fmaf(qa.x, ka0.x, a20);
            a20 = fmaf(qa.y, ka0.y, a20);
            a20 = fmaf(qb.x, kb0.x, a20);
            a20 = fmaf(qb.y, kb0.y, a20);
            a21 = fmaf(qa.x, ka1.x, a21);
            a21 = fmaf(qa.y, ka1.y, a21);
            a21 = fmaf(qb.x, kb1.x, a21);
            a21 = fmaf(qb.y, kb1.y, a21);
          }
          {
            const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[h3][d]);
            const float2 qa =
                __half22float2(*reinterpret_cast<const half2*>(&qu.x));
            const float2 qb =
                __half22float2(*reinterpret_cast<const half2*>(&qu.y));
            a30 = fmaf(qa.x, ka0.x, a30);
            a30 = fmaf(qa.y, ka0.y, a30);
            a30 = fmaf(qb.x, kb0.x, a30);
            a30 = fmaf(qb.y, kb0.y, a30);
            a31 = fmaf(qa.x, ka1.x, a31);
            a31 = fmaf(qa.y, ka1.y, a31);
            a31 = fmaf(qb.x, kb1.x, a31);
            a31 = fmaf(qb.y, kb1.y, a31);
          }
        }
        warp_sum0 += fmaxf(a00, 0.0f) * s_w[h0] + fmaxf(a10, 0.0f) * s_w[h1] +
                     fmaxf(a20, 0.0f) * s_w[h2] + fmaxf(a30, 0.0f) * s_w[h3];
        warp_sum1 += fmaxf(a01, 0.0f) * s_w[h0] + fmaxf(a11, 0.0f) * s_w[h1] +
                     fmaxf(a21, 0.0f) * s_w[h2] + fmaxf(a31, 0.0f) * s_w[h3];
      }
    }

    s_partial[warp][k0] = warp_sum0;
    s_partial[warp][k1] = warp_sum1;
    __syncthreads();

    if (tid < kKB) {
      const int32_t col = col_base + tid;
      if (col < max_comp_len) {
        out_row[col] = s_valid[tid]
                           ? (((s_partial[0][tid] + s_partial[1][tid]) +
                               s_partial[2][tid]) +
                              s_partial[3][tid])
                           : 0.0f;
      }
    }
    __syncthreads();
  }
}

#define V41_IDX_MMA_8N8K4(C, A0, A1, B0, B1)                        \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Volta mma.m8n8k4 TensorCore MLA Indexer Scorer (H=8 local heads, D=128,
// 64-key SMEM tile reused over 64-token tile, 256 threads, <=64 regs, lmem==0).
template <bool OutFp16>
__global__ __launch_bounds__(256, 3) void v41_mla_index_score_hmma8_kernel(
    const __half* __restrict__ q_idx_fp16,
    const __half* __restrict__ k_idx_cache_fp16,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, void* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t ratio, int32_t max_comp_len) {
  constexpr int kD = 128;
  constexpr int kH = 8;
  constexpr int kBT = 4;
  constexpr int kTTile = 64;
  constexpr int kKTile = 64;
  constexpr int kLD = kD + 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ alignas(16) __half qs[kBT * kH][kLD];
  __shared__ float ws[kBT * kH];

  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col0 >= max_comp_len) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = wid >> 1;   // 0..3 (token in BT)
  const int32_t wn = wid & 1;    // 0..1 (32-key half)
  const int32_t qp = (lane >> 2) & 3;
  const int32_t r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t b_row = wn * 32 + qp * 8 + r;
  const int32_t q_row = wm * kH + r;
  const int32_t row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int32_t col_a = (lane & 2);
  const int32_t j0 = wn * 32 + qp * 8 + col_a;

  int32_t loaded_seq = -2;
  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * kTTile;
  for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * kTTile;
       t_beg < num_rows; t_beg += t_stride) {
    const int32_t t_end = min(num_rows, t_beg + kTTile);
    int32_t t0 = t_beg;
    while (t0 < t_end) {
    const int32_t cur_seq = __ldg(token_to_seq + t0);
    int32_t count = 1;
    int32_t max_vis = 0;
    {
      const int32_t p0 = __ldg(positions + t0);
      max_vis = (cur_seq >= 0 && p0 >= 0) ? ((p0 + 1) / ratio) : 0;
    }
    while (count < kBT && (t0 + count) < t_end) {
      if (__ldg(token_to_seq + t0 + count) != cur_seq) break;
      const int32_t pi = __ldg(positions + t0 + count);
      const int32_t vi = (cur_seq >= 0 && pi >= 0) ? ((pi + 1) / ratio) : 0;
      if (vi > max_vis) max_vis = vi;
      ++count;
    }

    // Entire causal micro-batch sees no keys in [col0..col0+63]: zero output.
    if (cur_seq < 0 || max_vis <= col0) {
      const int32_t r_loc = tid >> 6;
      const int32_t j_loc = tid & 63;
      if (r_loc < count && (col0 + j_loc) < max_comp_len) {
        const int64_t idx =
            static_cast<int64_t>(t0 + r_loc) * max_comp_len + col0 + j_loc;
        if constexpr (OutFp16) {
          static_cast<__half*>(out_scores)[idx] = __float2half_rn(0.0f);
        } else {
          static_cast<float*>(out_scores)[idx] = 0.0f;
        }
      }
      t0 += count;
      continue;
    }

    // Load 64 compressed keys into SMEM once per sequence.
    if (cur_seq != loaded_seq) {
      const int32_t* seq_bt =
          block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
      for (int i = tid; i < kKTile * (kD / 8); i += 256) {
        const int32_t j = i >> 4;
        const int32_t c = (i & 15) * 8;
        const int32_t col = col0 + j;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (col < max_comp_len) {
          const int32_t lb = col / page_size_comp;
          const int32_t off = col - lb * page_size_comp;
          if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = __ldg(seq_bt + lb);
            if (pb >= 0) {
              const __half* src =
                  k_idx_cache_fp16 +
                  (static_cast<int64_t>(pb) * page_size_comp + off) * kD + c;
              v = __ldg(reinterpret_cast<const uint4*>(src));
            }
          }
        }
        *reinterpret_cast<uint4*>(&ks[j][c]) = v;
      }
      loaded_seq = cur_seq;
    }

    // Load Q[count * 8, 128] and weights[count * 8].
    const int32_t q_rows = count * kH;
    for (int i = tid; i < q_rows * (kD / 8); i += 256) {
      const int32_t qr = i >> 4;
      const int32_t c = (i & 15) * 8;
      *reinterpret_cast<uint4*>(&qs[qr][c]) = __ldg(
          reinterpret_cast<const uint4*>(
              q_idx_fp16 + (static_cast<int64_t>(t0) * kH + qr) * kD + c));
    }
    if (tid < kBT * kH) {
      ws[tid] = (tid < q_rows)
                    ? __ldg(q_weights_fp32 + static_cast<int64_t>(t0) * kH + tid)
                    : 0.0f;
    }
    __syncthreads();

    if (wm < count) {
      float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int k = 0; k < kD; k += 16) {
        const uint4 ba01 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 0]);
        const uint4 ba23 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 8]);
        const uint4 a01 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 0]);
        const uint4 a23 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 8]);
        V41_IDX_MMA_8N8K4(c0, a01.x, a01.y, ba01.x, ba01.y);
        V41_IDX_MMA_8N8K4(c0, a01.z, a01.w, ba01.z, ba01.w);
        V41_IDX_MMA_8N8K4(c0, a23.x, a23.y, ba23.x, ba23.y);
        V41_IDX_MMA_8N8K4(c0, a23.z, a23.w, ba23.z, ba23.w);
      }

      const float w0 = ws[wm * kH + row_a];
      const float w2 = ws[wm * kH + row_a + 2];
      float s0 = fmaxf(c0[0], 0.0f) * w0 + fmaxf(c0[2], 0.0f) * w2;
      float s1 = fmaxf(c0[1], 0.0f) * w0 + fmaxf(c0[3], 0.0f) * w2;
      float s4 = fmaxf(c0[4], 0.0f) * w0 + fmaxf(c0[6], 0.0f) * w2;
      float s5 = fmaxf(c0[5], 0.0f) * w0 + fmaxf(c0[7], 0.0f) * w2;

      s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
      s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
      s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
      s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
      s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
      s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
      s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
      s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);

      if ((lane & 17) == 0) {
        const int32_t tok = t0 + wm;
        const int32_t pos = __ldg(positions + tok);
        const int32_t vis = (pos >= 0) ? ((pos + 1) / ratio) : 0;
        const int64_t row_base = static_cast<int64_t>(tok) * max_comp_len;
        auto write_col = [&](int32_t jj, float val) {
          const int32_t col = col0 + jj;
          if (col < max_comp_len) {
            const float out_v = (col < vis) ? val : 0.0f;
            if constexpr (OutFp16) {
              static_cast<__half*>(out_scores)[row_base + col] =
                  __float2half_rn(out_v);
            } else {
              static_cast<float*>(out_scores)[row_base + col] = out_v;
            }
          }
        };
        write_col(j0 + 0, s0);
        write_col(j0 + 1, s1);
        write_col(j0 + 4, s4);
        write_col(j0 + 5, s5);
      }
    }
    __syncthreads();
    t0 += count;
    }
  }
}

#undef V41_IDX_MMA_8N8K4

__device__ __forceinline__ uint32_t half_to_ordered_u16(__half h) {
  const uint32_t bits = static_cast<uint32_t>(__half_as_ushort(h));
  if ((bits & 0x7FFFu) > 0x7C00u) return 0u;
  const uint32_t mask = (bits & 0x8000u) ? 0xFFFFu : 0x8000u;
  return (bits ^ mask) & 0xFFFFu;
}

template <bool ScoresFp16>
__global__ __launch_bounds__(256, 6) void v41_mla_index_topk_causal_kernel(
    const void* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk, int32_t ratio, int32_t max_comp_len,
    int32_t max_pages_cap, int32_t topk) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_shared_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t pos = __ldg(positions + row);
  const int32_t max_vis =
      (max_comp_len < max_pages_cap) ? max_comp_len : max_pages_cap;
  const int32_t raw_vis = (pos >= 0) ? ((pos + 1) / ratio) : 0;
  const int32_t visible =
      (raw_vis < 0) ? 0 : ((raw_vis > max_vis) ? max_vis : raw_vis);
  int32_t* out_row = out_topk + static_cast<int64_t>(row) * topk;

  // Fast exact path: when visible <= topk, every visible compressed key is selected!
  if (visible <= topk) {
    for (int32_t i = tid; i < topk; i += kThreads) {
      out_row[i] = (i < visible) ? i : -1;
    }
    return;
  }

  const int32_t k_eff = topk;
  const int64_t row_off = static_cast<int64_t>(row) * max_comp_len;
  auto load_key = [&](int32_t col) -> uint32_t {
    if constexpr (ScoresFp16) {
      return half_to_ordered_u16(
          __ldg(static_cast<const __half*>(scores) + row_off + col));
    } else {
      return float_to_ordered_u32(
          __ldg(static_cast<const float*>(scores) + row_off + col));
    }
  };

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(k_eff);
  const int32_t start_shift = ScoresFp16 ? 8 : 24;

  for (int32_t shift = start_shift; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t col = tid; col < visible; col += kThreads) {
      const uint32_t key = load_key(col);
      if ((key & prefix_mask) == prefix) {
        const uint32_t bucket = (key >> shift) & 0xFFu;
        atomicAdd(&s_hist[bucket], 1u);
      }
    }
    __syncthreads();

    // Parallel 256-thread descending prefix scan over s_hist[255..0].
    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    const uint32_t val = s_hist[b];
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_shared_state[0] = 0u;
      s_shared_state[1] = rem;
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
    }
    __syncthreads();

    const uint32_t tot_inc = inc + s_warp_counts[warp];
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < rem && tot_inc >= rem) {
      s_shared_state[0] = b;
      s_shared_state[1] = rem - tot_exc;
    }
    __syncthreads();

    const uint32_t chosen = s_shared_state[0];
    rem = s_shared_state[1];
    prefix |= (chosen << shift);
    prefix_mask |= (0xFFu << shift);
  }

  const uint32_t pivot = prefix;
  if (tid == 0) {
    s_shared_state[2] = 0u;
  }
  __syncthreads();

  // Collect strictly-greater keys in deterministic ascending index order
  // (optimal L2 locality for downstream paged MLA attention; zero sort cost!).
  for (int32_t base = 0; base < visible; base += kThreads) {
    const int32_t col = base + tid;
    bool take = false;
    if (col < visible) {
      take = (load_key(col) > pivot);
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) {
      s_warp_counts[warp] = __popc(ballot);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0u;
      for (int w = 0; w < kWarps; ++w) {
        const uint32_t cnt = s_warp_counts[w];
        s_warp_counts[w] = acc;
        acc += cnt;
      }
      const uint32_t wb = s_shared_state[2];
      s_shared_state[3] = wb;
      const uint32_t next = wb + acc;
      s_shared_state[2] = (next > static_cast<uint32_t>(k_eff))
                              ? static_cast<uint32_t>(k_eff)
                              : next;
    }
    __syncthreads();
    const uint32_t wbase = s_shared_state[3] + s_warp_counts[warp];
    __syncwarp();
    if (take) {
      const uint32_t dst_p = wbase + lane_off;
      if (dst_p < static_cast<uint32_t>(k_eff)) {
        out_row[dst_p] = col;
      }
    }
  }

  // Collect pivot-equal tie keys in deterministic ascending index order.
  for (int32_t base = 0;
       base < visible && s_shared_state[2] < static_cast<uint32_t>(k_eff);
       base += kThreads) {
    const int32_t col = base + tid;
    bool take = false;
    if (col < visible) {
      take = (load_key(col) == pivot);
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) {
      s_warp_counts[warp] = __popc(ballot);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0u;
      for (int w = 0; w < kWarps; ++w) {
        const uint32_t cnt = s_warp_counts[w];
        s_warp_counts[w] = acc;
        acc += cnt;
      }
      const uint32_t wb = s_shared_state[2];
      s_shared_state[3] = wb;
      const uint32_t next = wb + acc;
      s_shared_state[2] = (next > static_cast<uint32_t>(k_eff))
                              ? static_cast<uint32_t>(k_eff)
                              : next;
    }
    __syncthreads();
    const uint32_t wbase = s_shared_state[3] + s_warp_counts[warp];
    __syncwarp();
    if (take) {
      const uint32_t dst_p = wbase + lane_off;
      if (dst_p < static_cast<uint32_t>(k_eff)) {
        out_row[dst_p] = col;
      }
    }
  }
}


}  // namespace

// ============================================================================
// DeepSeek-V4.1 RoPE, C2 Pool/Write & Causal Indexer C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_rope_init_cache(float* cos_sin_cache_fp32,
                                    int32_t max_position, bool compressed,
                                    OnecatStream stream) {
  if (!cos_sin_cache_fp32 || max_position <= 0) {
    onecat::detail::set_last_error("onecat_rope_init_cache: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_rope_init_cache");
  }
  V41RopeFreqs freqs{};
  constexpr double kDim = 64.0;
  constexpr double kPi = 3.14159265358979323846;
  const double base = compressed ? 160000.0 : 10000.0;
  const double two_log_base = 2.0 * std::log(base);
  const double low =
      std::max(std::floor(kDim * std::log(65536.0 / (32.0 * 2.0 * kPi)) /
                          two_log_base),
               0.0);
  const double high =
      std::min(std::ceil(kDim * std::log(65536.0 / (1.0 * 2.0 * kPi)) /
                         two_log_base),
               kDim - 1.0);
  const double denom = std::max(high - low, 1e-3);
  for (int i = 0; i < 32; ++i) {
    double freq = 1.0 / std::pow(base, (2.0 * static_cast<double>(i)) / kDim);
    if (compressed) {
      const double ramp =
          std::min(std::max((static_cast<double>(i) - low) / denom, 0.0), 1.0);
      const double smooth = 1.0 - ramp;
      freq = (freq / 16.0) * (1.0 - smooth) + freq * smooth;
    }
    freqs.f[i] = freq;
  }
  const int32_t blocks = (max_position + 7) / 8;
  v41_rope_init_cache_kernel<<<static_cast<unsigned int>(blocks), 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      cos_sin_cache_fp32, max_position, freqs);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_rope_init_cache");
}

OnecatStatus onecat_rope_apply_tail64_fp16(const OnecatRopeTailDesc* desc,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_rope_apply_tail64_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->num_heads <= 0) {
    return ONECAT_OK;
  }
  if (!desc->x_inout || !desc->cos_sin_cache || !desc->positions ||
      desc->head_dim < 64 || desc->max_position <= 0) {
    onecat::detail::set_last_error(
        "onecat_rope_apply_tail64_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_rope_apply_tail64_fp16");
  }
  const int32_t total = desc->num_tokens * desc->num_heads;
  const int32_t blocks = (total + 3) / 4;
  v41_apply_rope_tail64_fp16_kernel<<<static_cast<unsigned int>(blocks), 128, 0,
                                      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->x_inout), desc->cos_sin_cache, desc->positions,
      desc->num_tokens, desc->num_heads, desc->head_dim, desc->max_position,
      desc->pos_offset, desc->inverse);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_rope_apply_tail64_fp16");
}

OnecatStatus onecat_attn_c2_pool_norm_fp16(const OnecatC2PoolNormDesc* desc,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_c2_pool_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->num_seqs <= 0) {
    return ONECAT_OK;
  }
  if (!desc->kv_fp32 || !desc->score_fp32 || !desc->norm_w_fp16 ||
      !desc->positions || !desc->token_to_seq || !desc->query_start_loc ||
      !desc->state_slots || !desc->partial_state_fp32 || !desc->out_fp16) {
    onecat::detail::set_last_error(
        "onecat_attn_c2_pool_norm_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_c2_pool_norm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  v41_c2_pool_norm_kernel<<<static_cast<unsigned int>(desc->num_tokens), 256, 0,
                            cu_stream>>>(
      desc->kv_fp32, desc->score_fp32,
      static_cast<const __half*>(desc->norm_w_fp16), desc->positions,
      desc->token_to_seq, desc->query_start_loc, desc->state_slots,
      desc->partial_state_fp32, static_cast<__half*>(desc->out_fp16),
      desc->num_tokens, desc->eps);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_c2_pool_norm_fp16(pool)");
  if (st != ONECAT_OK) {
    return st;
  }
  v41_c2_update_state_kernel<<<static_cast<unsigned int>(desc->num_seqs), 256,
                               0, cu_stream>>>(
      desc->kv_fp32, desc->score_fp32, desc->positions, desc->query_start_loc,
      desc->state_slots, desc->partial_state_fp32, desc->num_seqs);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_c2_pool_norm_fp16(update)");
}

OnecatStatus onecat_attn_paged_latent_write_fp16(
    const OnecatPagedLatentWriteDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_paged_latent_write_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->src_fp16 || !desc->kv_cache_fp16 || !desc->block_table ||
      !desc->token_to_seq || !desc->positions ||
      desc->max_blocks_per_seq <= 0 || desc->block_size <= 0 ||
      (desc->ratio != 1 && desc->ratio != 2) ||
      (desc->block_size % desc->ratio) != 0 || desc->dim <= 0 ||
      (desc->dim & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_attn_paged_latent_write_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_paged_latent_write_fp16");
  }
  v41_paged_latent_write_fp16_kernel<<<
      static_cast<unsigned int>(desc->num_tokens), 128, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->src_fp16),
      static_cast<__half*>(desc->kv_cache_fp16), desc->block_table,
      desc->token_to_seq, desc->positions, desc->num_tokens,
      desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->dim);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_paged_latent_write_fp16");
}

OnecatStatus onecat_attn_mla_index_score_partial(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_partial: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_rows = desc->num_rows;
  const int32_t idx_heads = desc->idx_heads;
  const int32_t page_size_comp = desc->page_size_comp;
  const int32_t max_blocks_per_seq = desc->max_blocks_per_seq;
  const int32_t ratio = desc->ratio;
  const int32_t max_comp_len = desc->max_comp_len;
  if (num_rows <= 0 || max_comp_len <= 0) {
    return ONECAT_OK;
  }
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_fp16 || !desc->q_weights_fp32 ||
      !desc->block_table || !desc->token_to_seq || !desc->positions ||
      !desc->out_scores ||
      (idx_heads != 4 && idx_heads != 8 && idx_heads != 32) ||
      page_size_comp <= 0 || max_blocks_per_seq <= 0 ||
      (ratio != 1 && ratio != 2)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_partial: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_score_partial");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (idx_heads == 8 && num_rows >= 8) {
    const dim3 grid(
        static_cast<unsigned int>((max_comp_len + 63) / 64),
        static_cast<unsigned int>(std::min<int32_t>((num_rows + 63) / 64, 65535)));
    v41_mla_index_score_hmma8_kernel<false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const __half*>(desc->k_idx_cache_fp16),
        desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
        desc->positions, desc->out_scores, num_rows, page_size_comp,
        max_blocks_per_seq, ratio, max_comp_len);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_partial(hmma8)");
  }
  auto* out_scores_fp32 = static_cast<float*>(desc->out_scores);
  const int32_t total_tiles = (max_comp_len + 63) / 64;
  const int32_t max_persist = std::max(1, 240 / std::max(1, num_rows));
  const int32_t gy = std::min(total_tiles, std::max(16, max_persist));
  const dim3 grid(static_cast<unsigned int>(num_rows),
                  static_cast<unsigned int>(gy));
  if (idx_heads == 8) {
    v41_mla_index_score_partial_kernel<8><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const __half*>(desc->k_idx_cache_fp16),
        desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
        desc->positions, out_scores_fp32, page_size_comp, max_blocks_per_seq,
        ratio, max_comp_len);
  } else if (idx_heads == 32) {
    v41_mla_index_score_partial_kernel<32><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const __half*>(desc->k_idx_cache_fp16),
        desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
        desc->positions, out_scores_fp32, page_size_comp, max_blocks_per_seq,
        ratio, max_comp_len);
  } else {
    v41_mla_index_score_partial_kernel<4><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const __half*>(desc->k_idx_cache_fp16),
        desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
        desc->positions, out_scores_fp32, page_size_comp, max_blocks_per_seq,
        ratio, max_comp_len);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_score_partial");
}

OnecatStatus onecat_attn_mla_index_topk_causal(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_causal: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) {
    return ONECAT_OK;
  }
  if (!desc->scores || !desc->positions || !desc->out_topk_i32 ||
      (desc->ratio != 1 && desc->ratio != 2) || desc->max_comp_len <= 0 ||
      desc->max_pages_cap <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_causal: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_causal");
  }
  v41_mla_index_topk_causal_kernel<false>
      <<<static_cast<unsigned int>(desc->num_rows), 256, 0,
         onecat::detail::unwrap_stream(stream)>>>(
          desc->scores, desc->positions, desc->out_topk_i32, desc->ratio,
          desc->max_comp_len, desc->max_pages_cap, desc->topk);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_causal");
}

OnecatStatus onecat_attn_mla_index_score_partial_fp16(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_partial_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->max_comp_len <= 0) return ONECAT_OK;
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_fp16 || !desc->q_weights_fp32 ||
      !desc->block_table || !desc->token_to_seq || !desc->positions ||
      !desc->out_scores || desc->idx_heads != 8 || desc->page_size_comp <= 0 ||
      desc->max_blocks_per_seq <= 0 ||
      (desc->ratio != 1 && desc->ratio != 2)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_partial_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_index_score_partial_fp16");
  }
  const dim3 grid(
      static_cast<unsigned int>((desc->max_comp_len + 63) / 64),
      static_cast<unsigned int>(
          std::min<int32_t>((desc->num_rows + 63) / 64, 65535)));
  v41_mla_index_score_hmma8_kernel<true>
      <<<grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const __half*>(desc->k_idx_cache_fp16),
          desc->q_weights_fp32, desc->block_table, desc->token_to_seq,
          desc->positions, desc->out_scores, desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq, desc->ratio,
          desc->max_comp_len);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_index_score_partial_fp16");
}

OnecatStatus onecat_attn_mla_index_topk_causal_fp16(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_causal_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (!desc->scores || !desc->positions || !desc->out_topk_i32 ||
      (desc->ratio != 1 && desc->ratio != 2) || desc->max_comp_len <= 0 ||
      desc->max_pages_cap <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_causal_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_causal_fp16");
  }
  v41_mla_index_topk_causal_kernel<true>
      <<<static_cast<unsigned int>(desc->num_rows), 256, 0,
         onecat::detail::unwrap_stream(stream)>>>(
          desc->scores, desc->positions, desc->out_topk_i32, desc->ratio,
          desc->max_comp_len, desc->max_pages_cap, desc->topk);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_causal_fp16");
}

}  // extern "C"
