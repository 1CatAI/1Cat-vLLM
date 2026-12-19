// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: SM70 Token-Sparse MQA/GQA D=256 DCP Paged
// Attention + Exact FP32 LSE Output (Volta SM70 AOT).
//   - Matches dcp_paged_attn.cu / onecat_attn_dcp_map_slots virtual->physical
//     block ownership: vb = block_table[seq, lb], owned iff (vb & mask) == rank.
//   - Cooperative 128-thread warp-ballot index compaction into SMEM s_slots[128].
//   - 4-warp async consumption across compacted local tokens (ZERO inner-loop
//     __syncthreads), back-to-back K+V coalesced loads + L2 prefetch of idx+4.
//   - Multi-head register blocking (4 Q heads/warp in half2 uint4 -> 16 regs,
//     FP32 online softmax + output accum -> regs <= 128, max_lmem == 0B!).
//   - Supports FP16, FP8_E4M3, and INT8_PER_TOKEN_HEAD paged KV caches, flat
//     and AllGathered DCP layouts, and adaptive Split-K for low-M saturation.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0B.

#include "dcp_hmma_common.cuh"

namespace {

using onecat::dcp_detail::dcp_pow2_shift;
using onecat::dcp_detail::kDcpLn2;
using onecat::dcp_detail::kDcpLog2E;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

// Explicit 8-float register vector (NO local arrays -> guaranteed lmem == 0B).
struct Float8Reg {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
  }

  __device__ __forceinline__ void fma_into(float a, const Float8Reg& v) {
    v0 = fmaf(a, v.v0, v0);
    v1 = fmaf(a, v.v1, v1);
    v2 = fmaf(a, v.v2, v2);
    v3 = fmaf(a, v.v3, v3);
    v4 = fmaf(a, v.v4, v4);
    v5 = fmaf(a, v.v5, v5);
    v6 = fmaf(a, v.v6, v6);
    v7 = fmaf(a, v.v7, v7);
  }
};

// Matches dcp_paged_attn.cu / onecat_attn_dcp_map_slots virtual->physical
// mapping, while safely ignoring virtual_dummy_block <= 0 (e.g. zero-init desc).
__device__ __forceinline__ int32_t dcp_token_sparse_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) {
    return -1;
  }
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) {
    return vb;
  }
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

__device__ __forceinline__ void unpack_h2x4_to_f8(uint4 raw, Float8Reg& out) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
  out.v0 = f0.x;
  out.v1 = f0.y;
  out.v2 = f1.x;
  out.v3 = f1.y;
  out.v4 = f2.x;
  out.v5 = f2.y;
  out.v6 = f3.x;
  out.v7 = f3.y;
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint4 unpack_q8_to_h2x4(uint2 raw) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const uint32_t h0 = int8x2_to_half2_exact(raw.x, 0x4140u);
    const uint32_t h1 = int8x2_to_half2_exact(raw.x, 0x4342u);
    const uint32_t h2 = int8x2_to_half2_exact(raw.y, 0x4140u);
    const uint32_t h3 = int8x2_to_half2_exact(raw.y, 0x4342u);
    return make_uint4(h0, h1, h2, h3);
  } else {
    // ONECAT_KV_FP8_E4M3: bit-exact /256.0 decode (incl. subnormals & NaN->0).
    // Caller multiplies k_scale and v_scale by 256.0f.
    const uint32_t h0 = e4m3x2_to_half2_div256(raw.x, 0x4140u);
    const uint32_t h1 = e4m3x2_to_half2_div256(raw.x, 0x4342u);
    const uint32_t h2 = e4m3x2_to_half2_div256(raw.y, 0x4140u);
    const uint32_t h3 = e4m3x2_to_half2_div256(raw.y, 0x4342u);
    return make_uint4(h0, h1, h2, h3);
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void unpack_q8_to_f8(uint2 raw, Float8Reg& out) {
  unpack_h2x4_to_f8(unpack_q8_to_h2x4<kCodec>(raw), out);
}

__device__ __forceinline__ float dot_qh2_f8(uint4 qh, const Float8Reg& k) {
  const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&qh.x));
  const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&qh.y));
  const float2 q2 = __half22float2(*reinterpret_cast<const half2*>(&qh.z));
  const float2 q3 = __half22float2(*reinterpret_cast<const half2*>(&qh.w));
  float s = q0.x * k.v0;
  s = fmaf(q0.y, k.v1, s);
  s = fmaf(q1.x, k.v2, s);
  s = fmaf(q1.y, k.v3, s);
  s = fmaf(q2.x, k.v4, s);
  s = fmaf(q2.y, k.v5, s);
  s = fmaf(q3.x, k.v6, s);
  s = fmaf(q3.y, k.v7, s);
  return s;
}

__device__ __forceinline__ void online_softmax_update_head(
    float score_log2, float v_eff_scale, const Float8Reg& v_vec, float& m_i,
    float& l_i, Float8Reg& acc) {
  const float m_new = fmaxf(m_i, score_log2);
  const bool had_prev = (l_i > 0.0f);
  const bool rescale = had_prev && (m_new > m_i);
  const float exp_prev =
      rescale ? fast_exp2(m_i - m_new) : (had_prev ? 1.0f : 0.0f);
  const float p = fast_exp2(score_log2 - m_new);
  if (rescale) {
    acc.scale(exp_prev);
  }
  l_i = fmaf(l_i, exp_prev, p);
  m_i = m_new;
  acc.fma_into(p * v_eff_scale, v_vec);
}

__device__ __forceinline__ void store_half8_aligned_safe(
    __half* dst, float r0, float r1, float r2, float r3, float r4, float r5,
    float r6, float r7, float inv_l) {
  const half2 h0 = __floats2half2_rn(r0 * inv_l, r1 * inv_l);
  const half2 h1 = __floats2half2_rn(r2 * inv_l, r3 * inv_l);
  const half2 h2 = __floats2half2_rn(r4 * inv_l, r5 * inv_l);
  const half2 h3 = __floats2half2_rn(r6 * inv_l, r7 * inv_l);
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
  } else {
    half2* h2_dst = reinterpret_cast<half2*>(dst);
    h2_dst[0] = h0;
    h2_dst[1] = h1;
    h2_dst[2] = h2;
    h2_dst[3] = h3;
  }
}

// ============================================================================
// 1. Main SM70 Token-Sparse MQA/GQA D=256 DCP Kernel
//    128 threads (4 warps), 4 Q-heads/warp register-blocked, zero inner-loop
//    barriers, 5.2 KiB static SMEM, lmem == 0B, regs <= 128.
//    Grid: (num_tokens, num_kv_heads * q_tiles, num_splits)
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void dcp_token_sparse_mqa_d256_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    float* __restrict__ split_o, float* __restrict__ split_lse,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_seqs,
    int32_t num_tokens, int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t num_q_groups, int32_t q_tiles, int32_t block_size,
    int32_t blk_shift, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t v_dummy, int32_t p_dummy, int32_t num_splits, float softmax_scale) {
  __shared__ int64_t s_slots[128];         // 1,024 B
  __shared__ float s_warp_o[4][8][32];     // 4,096 B (0 bank conflicts!)
  __shared__ float s_warp_m[4][4];         //    64 B
  __shared__ float s_warp_l[4][4];         //    64 B
  __shared__ int32_t s_warp_cnt[4];        //    16 B
  __shared__ int32_t s_n_owned;            //     4 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..3
  const int32_t lane = tid & 31;   // 0..31

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y) / q_tiles;
  const int32_t q_tile = static_cast<int32_t>(blockIdx.y) - kvh * q_tiles;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens) {
    return;
  }

  const int32_t q_per_kv_local = num_q_heads / num_kv_heads;
  const int32_t group_q = num_q_groups * q_per_kv_local;

  // Preload up to 4 Q heads into 16 half2 registers (100% coalesced uint4).
  auto load_q_head = [&](int32_t h_local) -> uint4 {
    const int32_t g_qh_in_kv = q_tile * 4 + h_local;
    if (g_qh_in_kv >= group_q) {
      return make_uint4(0u, 0u, 0u, 0u);
    }
    const int32_t sub_r = g_qh_in_kv / q_per_kv_local;
    const int32_t local_qh =
        kvh * q_per_kv_local + (g_qh_in_kv - sub_r * q_per_kv_local);
    const int64_t q_row =
        (static_cast<int64_t>(sub_r) * num_tokens + tok) * num_q_heads +
        local_qh;
    return __ldg(
        reinterpret_cast<const uint4*>(q + (q_row << 8) + (lane << 3)));
  };
  const uint4 q0 = load_q_head(0);
  const uint4 q1 = load_q_head(1);
  const uint4 q2 = load_q_head(2);
  const uint4 q3 = load_q_head(3);

  const int32_t seq_id =
      (token_to_seq != nullptr)
          ? __ldg(token_to_seq + tok)
          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const bool seq_valid = (seq_id >= 0) && (seq_id < num_seqs);

  int32_t kv_limit = seq_valid ? __ldg(seq_lens + seq_id) : 0;
  if (kv_limit < 0) {
    kv_limit = 0;
  }
  if (query_positions != nullptr) {
    const int32_t qpos = __ldg(query_positions + tok);
    kv_limit = (qpos >= 0) ? min(kv_limit, qpos + 1) : 0;
  }

  const bool dense_causal = (topk_tokens == nullptr);
  const int32_t eff_span = dense_causal ? min(top_k, kv_limit) : top_k;
  const int32_t j_beg =
      (num_splits > 1)
          ? static_cast<int32_t>((static_cast<int64_t>(eff_span) * split_id) /
                                 num_splits)
          : 0;
  int32_t j_end =
      (num_splits > 1)
          ? static_cast<int32_t>(
                (static_cast<int64_t>(eff_span) * (split_id + 1)) / num_splits)
          : eff_span;
  if (!seq_valid || kv_limit <= 0 || eff_span <= 0) {
    j_end = j_beg;
  }

  const int32_t blk_mask = block_size - 1;
  const float scale_log2 = softmax_scale * kDcpLog2E;

  Float8Reg acc0, acc1, acc2, acc3;
  acc0.zero();
  acc1.zero();
  acc2.zero();
  acc3.zero();
  float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

  // Chunked 128-entry cooperative DCP index filter + compaction -> 4-warp loop.
#pragma unroll 1
  for (int32_t j_base = j_beg; j_base < j_end; j_base += 128) {
    const int32_t j = j_base + tid;
    int64_t cand_slot_h = -1;
    if (j < j_end) {
      const int32_t pos =
          dense_causal
              ? j
              : __ldg(topk_tokens + static_cast<int64_t>(tok) * topk_stride + j);
      if (pos >= 0 && pos < kv_limit) {
        int32_t lb = 0;
        int32_t off = 0;
        if (blk_shift >= 0) {
          lb = pos >> blk_shift;
          off = pos & blk_mask;
        } else {
          lb = pos / block_size;
          off = pos - lb * block_size;
        }
        if (lb < max_blocks_per_seq) {
          const int32_t vb = __ldg(
              block_table + static_cast<int64_t>(seq_id) * max_blocks_per_seq +
              lb);
          const int32_t pb = dcp_token_sparse_filter_block(
              vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
          if (pb >= 0) {
            cand_slot_h =
                (static_cast<int64_t>(pb) * block_size + off) * num_kv_heads +
                kvh;
          }
        }
      }
    }

    const bool take = (cand_slot_h >= 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) {
      s_warp_cnt[warp] = __popc(ballot);
    }
    __syncthreads();

    if (tid == 0) {
      int32_t acc_c = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int32_t c = s_warp_cnt[w];
        s_warp_cnt[w] = acc_c;
        acc_c += c;
      }
      s_n_owned = acc_c;
    }
    __syncthreads();

    const int32_t n_owned = s_n_owned;
    if (n_owned == 0) {
      __syncthreads();
      continue;
    }

    if (take) {
      s_slots[s_warp_cnt[warp] + lane_off] = cand_slot_h;
    }
    __syncthreads();

    // Asynchronous 4-warp streaming over compacted local tokens (0 barriers!).
#pragma unroll 1
    for (int32_t idx = warp; idx < n_owned; idx += 4) {
      const int64_t slot_h = s_slots[idx];

      // Issue L2 prefetch for this warp's next owned token (zero reg cost).
      if (idx + 4 < n_owned) {
        const int64_t next_sh = s_slots[idx + 4];
        if constexpr (kCodec == ONECAT_KV_FP16) {
          if (lane < 4) {
            attn_prefetch_l2(static_cast<const __half*>(k_cache) +
                             (next_sh << 8) + (lane << 6));
          } else if (lane < 8) {
            attn_prefetch_l2(static_cast<const __half*>(v_cache) +
                             (next_sh << 8) + ((lane - 4) << 6));
          }
        } else {
          if (lane < 2) {
            attn_prefetch_l2(static_cast<const uint8_t*>(k_cache) +
                             (next_sh << 8) + (lane << 7));
          } else if (lane < 4) {
            attn_prefetch_l2(static_cast<const uint8_t*>(v_cache) +
                             (next_sh << 8) + ((lane - 2) << 7));
          }
        }
      }

      const int64_t kv_off = (slot_h << 8) + (lane << 3);
      Float8Reg kv_vec;

      if constexpr (kCodec == ONECAT_KV_FP16) {
        // Back-to-back K and V loads overlap HBM2 latency across both vectors.
        const uint4 raw_k = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __half*>(k_cache) + kv_off));
        const uint4 raw_v = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __half*>(v_cache) + kv_off));
        unpack_h2x4_to_f8(raw_k, kv_vec);
        const float s0 = warp_reduce_sum(dot_qh2_f8(q0, kv_vec)) * scale_log2;
        const float s1 = warp_reduce_sum(dot_qh2_f8(q1, kv_vec)) * scale_log2;
        const float s2 = warp_reduce_sum(dot_qh2_f8(q2, kv_vec)) * scale_log2;
        const float s3 = warp_reduce_sum(dot_qh2_f8(q3, kv_vec)) * scale_log2;
        unpack_h2x4_to_f8(raw_v, kv_vec);
        online_softmax_update_head(s0, 1.0f, kv_vec, m0, l0, acc0);
        online_softmax_update_head(s1, 1.0f, kv_vec, m1, l1, acc1);
        online_softmax_update_head(s2, 1.0f, kv_vec, m2, l2, acc2);
        online_softmax_update_head(s3, 1.0f, kv_vec, m3, l3, acc3);
      } else {
        constexpr float kCodecMul =
            (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
        const uint2 raw_k = __ldg(reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(k_cache) + kv_off));
        const uint2 raw_v = __ldg(reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(v_cache) + kv_off));
        const float k_eff_scale =
            ((k_scales != nullptr) ? __ldg(k_scales + slot_h) : 1.0f) *
            (kCodecMul * scale_log2);
        const float v_eff_scale =
            ((v_scales != nullptr) ? __ldg(v_scales + slot_h) : 1.0f) *
            kCodecMul;
        unpack_q8_to_f8<kCodec>(raw_k, kv_vec);
        const float s0 = warp_reduce_sum(dot_qh2_f8(q0, kv_vec)) * k_eff_scale;
        const float s1 = warp_reduce_sum(dot_qh2_f8(q1, kv_vec)) * k_eff_scale;
        const float s2 = warp_reduce_sum(dot_qh2_f8(q2, kv_vec)) * k_eff_scale;
        const float s3 = warp_reduce_sum(dot_qh2_f8(q3, kv_vec)) * k_eff_scale;
        unpack_q8_to_f8<kCodec>(raw_v, kv_vec);
        online_softmax_update_head(s0, v_eff_scale, kv_vec, m0, l0, acc0);
        online_softmax_update_head(s1, v_eff_scale, kv_vec, m1, l1, acc1);
        online_softmax_update_head(s2, v_eff_scale, kv_vec, m2, l2, acc2);
        online_softmax_update_head(s3, v_eff_scale, kv_vec, m3, l3, acc3);
      }
    }
    __syncthreads();
  }

  // Intra-CTA 4-warp exact online-softmax merge & emit.
  if (lane == 0) {
    s_warp_m[warp][0] = m0;
    s_warp_l[warp][0] = l0;
    s_warp_m[warp][1] = m1;
    s_warp_l[warp][1] = l1;
    s_warp_m[warp][2] = m2;
    s_warp_l[warp][2] = l2;
    s_warp_m[warp][3] = m3;
    s_warp_l[warp][3] = l3;
  }
  __syncthreads();

  auto emit_head = [&](int32_t h_local, const Float8Reg& acc_h) {
    const int32_t g_qh_in_kv = q_tile * 4 + h_local;
    if (g_qh_in_kv >= group_q) {
      return;
    }
    s_warp_o[warp][0][lane] = acc_h.v0;
    s_warp_o[warp][1][lane] = acc_h.v1;
    s_warp_o[warp][2][lane] = acc_h.v2;
    s_warp_o[warp][3][lane] = acc_h.v3;
    s_warp_o[warp][4][lane] = acc_h.v4;
    s_warp_o[warp][5][lane] = acc_h.v5;
    s_warp_o[warp][6][lane] = acc_h.v6;
    s_warp_o[warp][7][lane] = acc_h.v7;
    __syncthreads();

    if (warp == 0) {
      float m_max = -INFINITY;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_warp_l[w][h_local] > 0.0f) {
          m_max = fmaxf(m_max, s_warp_m[w][h_local]);
        }
      }
      float l_sum = 0.0f;
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
      if (isfinite(m_max)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float lw = s_warp_l[w][h_local];
          if (lw > 0.0f) {
            const float sw = fast_exp2(s_warp_m[w][h_local] - m_max);
            l_sum = fmaf(lw, sw, l_sum);
            r0 = fmaf(sw, s_warp_o[w][0][lane], r0);
            r1 = fmaf(sw, s_warp_o[w][1][lane], r1);
            r2 = fmaf(sw, s_warp_o[w][2][lane], r2);
            r3 = fmaf(sw, s_warp_o[w][3][lane], r3);
            r4 = fmaf(sw, s_warp_o[w][4][lane], r4);
            r5 = fmaf(sw, s_warp_o[w][5][lane], r5);
            r6 = fmaf(sw, s_warp_o[w][6][lane], r6);
            r7 = fmaf(sw, s_warp_o[w][7][lane], r7);
          }
        }
      }

      const bool has_keys = (l_sum > 0.0f) && isfinite(m_max);
      const float inv_l = has_keys ? (1.0f / l_sum) : 0.0f;
      const float lse_val =
          has_keys ? ((m_max + __log2f(l_sum)) * kDcpLn2) : -INFINITY;

      const int32_t sub_r = g_qh_in_kv / q_per_kv_local;
      const int32_t local_qh =
          kvh * q_per_kv_local + (g_qh_in_kv - sub_r * q_per_kv_local);

      if (num_splits == 1) {
        const int64_t row_in_sub =
            static_cast<int64_t>(tok) * num_q_heads + local_qh;
        __half* o_dst =
            reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
            (row_in_sub << 8) + (lane << 3);
        store_half8_aligned_safe(o_dst, r0, r1, r2, r3, r4, r5, r6, r7, inv_l);
        if (lane == 0 && lse_local != nullptr) {
          float* l_dst =
              reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes) +
              row_in_sub;
          l_dst[0] = lse_val;
        }
      } else {
        const int64_t total_heads =
            static_cast<int64_t>(num_q_groups) * num_q_heads;
        const int64_t g_qh =
            static_cast<int64_t>(sub_r) * num_q_heads + local_qh;
        const int64_t sp_idx =
            (static_cast<int64_t>(tok) * total_heads + g_qh) * num_splits +
            split_id;
        float* so = split_o + (sp_idx << 8) + (lane << 3);
        *reinterpret_cast<float4*>(so + 0) =
            make_float4(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
        *reinterpret_cast<float4*>(so + 4) =
            make_float4(r4 * inv_l, r5 * inv_l, r6 * inv_l, r7 * inv_l);
        if (lane == 0) {
          split_lse[sp_idx] = lse_val;
        }
      }
    }
    __syncthreads();
  };

  emit_head(0, acc0);
  emit_head(1, acc1);
  emit_head(2, acc2);
  emit_head(3, acc3);
}

// ============================================================================
// 1b. Specialized MQA-1 Q16 D=256 DCP Kernel (num_kv_heads == 1, 4 < group_q <= 16)
//     Volta SM70 HMMA884 Tensor Cores (mma.sync.aligned.m8n8k4) on BM=16, BN=32!
//     128 threads (4 warps), Split-D 2x128 (warps 0,1 own D[0..127], warps 2,3
//     own D[128..255]) with ping-pong softmax across all 4 warps (0 idle warps!).
//     L2-prefetched FP16/FP8/INT8 KV loader overlaps V HBM2 fetches with QK^T
//     HMMA and next-tile K fetches with PV HMMA (0 live prefetch regs across
//     HMMA!). 29.1 KiB static SMEM (3 CTAs/SM @ 96 KiB), regs <= 128, lmem == 0B.
//     Grid: (num_tokens, 1, num_splits)
// ============================================================================

struct __align__(16) Q16HmmaD256Smem {
  __half s_q[16][264];    //  8,448 B (0-conflict LDS.128; reused for FP16 out)
  __half s_kv[32][256];   // 16,384 B (swizzle_c4; reused for K then V)
  float s_qk[16][36];     //  2,304 B (Split-D ping-pong QK exchange)
  __half s_p[16][36];     //  1,152 B (0-conflict LDS.64 for PV)
  int64_t s_slots[128];   //  1,024 B (compacted owned KV slots)
  float s_ks[32];         //    128 B
  float s_vs[32];         //    128 B
  float s_alpha[16];      //     64 B
  float s_m[16];          //     64 B
  float s_l[16];          //     64 B
  int32_t s_warp_cnt[4];  //     16 B
  int32_t s_n_owned;      //      4 B
};  // Total = 29,776 B (29.08 KiB -> 3 CTAs/SM at 96 KiB SMEM carveout)

static_assert(sizeof(Q16HmmaD256Smem) <= 32768u,
              "Q16HmmaD256Smem must fit in 32 KiB for 3 CTAs/SM on SM70");

__device__ __forceinline__ void q16_prefetch_fp16_tile_l2(
    const void* __restrict__ cache, const int64_t* __restrict__ tile_slots,
    int32_t n_tile, int32_t tid) {
  const int32_t r = tid >> 2;  // 0..31 (4 threads/row x 64 halves = 512B/row)
  if (r < n_tile) {
    attn_prefetch_l2(static_cast<const __half*>(cache) + (tile_slots[r] << 8) +
                     ((tid & 3) << 6));
  }
}

__device__ __forceinline__ void q16_prefetch_q8_tile_l2(
    const void* __restrict__ cache, const int64_t* __restrict__ tile_slots,
    int32_t n_tile, int32_t tid) {
  if (tid < 64) {
    const int32_t r = tid >> 1;  // 0..31 (2 threads/row x 128B = 256B/row)
    if (r < n_tile) {
      attn_prefetch_l2(static_cast<const uint8_t*>(cache) +
                       (tile_slots[r] << 8) + ((tid & 1) << 7));
    }
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void q16_prefetch_kv_tile_l2(
    const void* __restrict__ cache, const int64_t* __restrict__ tile_slots,
    int32_t n_tile, int32_t tid) {
  if constexpr (kCodec == ONECAT_KV_FP16) {
    q16_prefetch_fp16_tile_l2(cache, tile_slots, n_tile, tid);
  } else {
    q16_prefetch_q8_tile_l2(cache, tile_slots, n_tile, tid);
  }
}

__device__ __forceinline__ void q16_load_fp16_tile_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ tile_slots, int32_t n_tile, int32_t warp,
    int32_t lane) {
  const __half* base = static_cast<const __half*>(cache);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t flip = (lane >> 3) & 1;
  const int32_t c4_a = (lane << 1) | flip;
  const int32_t c4_b = c4_a ^ 1;
#pragma unroll 1
  for (int32_t p = 0; p < 8; ++p) {
    const int32_t r = (p << 2) + warp;
    const uint4 raw =
        (r < n_tile)
            ? __ldg(reinterpret_cast<const uint4*>(base + (tile_slots[r] << 8) +
                                                   (lane << 3)))
            : z4;
    __half* dst = s_kv + (r << 8);
    const int32_t m = swizzle_c4(r, 0);
    *reinterpret_cast<uint2*>(dst + ((c4_a ^ m) << 2)) =
        flip ? make_uint2(raw.z, raw.w) : make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(dst + ((c4_b ^ m) << 2)) =
        flip ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void q16_load_q8_tile_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ tile_slots, int32_t n_tile, int32_t tid) {
  const uint8_t* base = static_cast<const uint8_t*>(cache);
  const int32_t r0 = tid >> 4;          // 0..7
  const int32_t c16 = tid & 15;         // 0..15 (16B/thread = 256B/16t)
  const int32_t col = c16 << 4;         // 0..240
  const int32_t c4_base = c16 << 2;
  const int32_t j0 = (c16 >> 2) & 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t r = r0 + (p << 3);
    const uint4 raw =
        (r < n_tile)
            ? __ldg(reinterpret_cast<const uint4*>(
                  base + (tile_slots[r] << 8) + col))
            : z4;
    __half* dst = s_kv + (r << 8);
    const int32_t m = swizzle_c4(r, 0);
#pragma unroll 1
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t kj = j0 ^ j;
      const uint32_t w = onecat::dcp_detail::dcp_pick_u4_word(raw, kj);
      uint2 h2;
      if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        h2 = make_uint2(int8x2_to_half2_div128(w, 0x4140u),
                        int8x2_to_half2_div128(w, 0x4342u));
      } else {
        h2 = make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                        e4m3x2_to_half2_div256(w, 0x4342u));
      }
      *reinterpret_cast<uint2*>(dst + (((c4_base | kj) ^ m) << 2)) = h2;
    }
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void q16_load_kv_tile_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ tile_slots, int32_t n_tile, int32_t tid) {
  if constexpr (kCodec == ONECAT_KV_FP16) {
    q16_load_fp16_tile_to_smem(s_kv, cache, tile_slots, n_tile, tid >> 5,
                               tid & 31);
  } else {
    q16_load_q8_tile_to_smem<kCodec>(s_kv, cache, tile_slots, n_tile, tid);
  }
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void dcp_token_sparse_mqa_d256_q16_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_tokens,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    float* __restrict__ split_o, float* __restrict__ split_lse,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_seqs,
    int32_t num_tokens, int32_t max_q_len, int32_t top_k, int32_t topk_stride,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_q_groups,
    int32_t block_size, int32_t blk_shift, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy, int32_t num_splits,
    float softmax_scale) {
  __shared__ Q16HmmaD256Smem sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;     // 0..3
  const int32_t lane = tid & 31;     // 0..31
  const int32_t q_half = warp & 1;   // 0 -> Q[0..7], 1 -> Q[8..15]
  const int32_t d_half = warp >> 1;  // 0 -> D[0..127], 1 -> D[128..255]

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens) {
    return;
  }

  const int32_t group_q = num_q_groups * num_q_heads;

  // Stage Q[0..group_q-1, 0..255] into 0-conflict sm.s_q[16][264] (uint4).
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int32_t g = tid; g < 16 * 32; g += 128) {
    const int32_t r = g >> 5;
    const int32_t c8 = g & 31;
    uint4 qv = z4;
    if (r < group_q) {
      const int32_t sub_r = r / num_q_heads;
      const int32_t local_qh = r - sub_r * num_q_heads;
      const int64_t q_row =
          (static_cast<int64_t>(sub_r) * num_tokens + tok) * num_q_heads +
          local_qh;
      const __half* qp = q + (q_row << 8) + (c8 << 3);
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        qv = __ldg(reinterpret_cast<const uint4*>(qp));
      } else {
        const half2 h0 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h1 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h2 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h3 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        qv = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2),
                        *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    *reinterpret_cast<uint4*>(&sm.s_q[r][c8 << 3]) = qv;
  }

  const int32_t seq_id =
      (token_to_seq != nullptr)
          ? __ldg(token_to_seq + tok)
          : ((max_q_len > 0) ? (tok / max_q_len) : tok);
  const bool seq_valid = (seq_id >= 0) && (seq_id < num_seqs);

  int32_t kv_limit = seq_valid ? __ldg(seq_lens + seq_id) : 0;
  if (kv_limit < 0) kv_limit = 0;
  if (query_positions != nullptr) {
    const int32_t qpos = __ldg(query_positions + tok);
    kv_limit = (qpos >= 0) ? min(kv_limit, qpos + 1) : 0;
  }

  const bool dense_causal = (topk_tokens == nullptr);
  const int32_t eff_span = dense_causal ? min(top_k, kv_limit) : top_k;
  const int32_t j_beg =
      (num_splits > 1)
          ? static_cast<int32_t>((static_cast<int64_t>(eff_span) * split_id) /
                                 num_splits)
          : 0;
  int32_t j_end =
      (num_splits > 1)
          ? static_cast<int32_t>(
                (static_cast<int64_t>(eff_span) * (split_id + 1)) / num_splits)
          : eff_span;
  if (!seq_valid || kv_limit <= 0 || eff_span <= 0) {
    j_end = j_beg;
  }

  const int32_t blk_mask = block_size - 1;
  const float scale_log2 = softmax_scale * kDcpLog2E;

  MmaTile8x32 o0, o1, o2, o3;
  o0.zero();
  o1.zero();
  o2.zero();
  o3.zero();
  float m_my = -FLT_MAX;
  float l_my = 0.0f;

  auto load_tile_scales = [&](const int64_t* tile_slots, int32_t n_tile) {
    if constexpr (kCodec != ONECAT_KV_FP16) {
      if (tid < 32) {
        constexpr float kKCodecMul =
            (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 128.0f;
        // Halve V pre-scale and apply *2.0f in FP32 epilogue so P*vs never
        // overflows FP16 even when V reaches max finite FP16 (65504).
        constexpr float kVCodecHalf =
            (kCodec == ONECAT_KV_FP8_E4M3) ? 128.0f : 64.0f;
        if (tid < n_tile) {
          const int64_t sh = tile_slots[tid];
          sm.s_ks[tid] =
              ((k_scales != nullptr) ? __ldg(k_scales + sh) : 1.0f) *
              (kKCodecMul * scale_log2);
          sm.s_vs[tid] =
              ((v_scales != nullptr) ? __ldg(v_scales + sh) : 1.0f) *
              kVCodecHalf;
        } else {
          sm.s_ks[tid] = 0.0f;
          sm.s_vs[tid] = 0.0f;
        }
      }
    }
  };

  // Chunked 128-entry cooperative DCP filter -> BN=32 HMMA884 Tensor Core tiles.
#pragma unroll 1
  for (int32_t j_base = j_beg; j_base < j_end; j_base += 128) {
    const int32_t j = j_base + tid;
    int64_t cand_slot_h = -1;
    if (j < j_end) {
      const int32_t pos =
          dense_causal
              ? j
              : __ldg(topk_tokens + static_cast<int64_t>(tok) * topk_stride + j);
      if (pos >= 0 && pos < kv_limit) {
        const int32_t lb = (blk_shift >= 0) ? (pos >> blk_shift)
                                            : (pos / block_size);
        const int32_t off = (blk_shift >= 0) ? (pos & blk_mask)
                                             : (pos - lb * block_size);
        if (lb < max_blocks_per_seq) {
          const int32_t vb = __ldg(
              block_table + static_cast<int64_t>(seq_id) * max_blocks_per_seq +
              lb);
          const int32_t pb = dcp_token_sparse_filter_block(
              vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
          if (pb >= 0) {
            cand_slot_h = static_cast<int64_t>(pb) * block_size + off;
          }
        }
      }
    }

    const bool take = (cand_slot_h >= 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) sm.s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();

    int32_t warp_off = 0;
    int32_t n_owned = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int32_t c = sm.s_warp_cnt[w];
      if (w < warp) warp_off += c;
      n_owned += c;
    }
    if (n_owned == 0) {
      __syncthreads();
      continue;
    }
    if (take) {
      sm.s_slots[warp_off + lane_off] = cand_slot_h;
    }
    __syncthreads();

    // Stage first 32-token K tile + scales before entering pipelined HMMA loop.
    const int32_t n_first = min(32, n_owned);
    load_tile_scales(&sm.s_slots[0], n_first);
    q16_load_kv_tile_to_smem<kCodec>(&sm.s_kv[0][0], k_cache, &sm.s_slots[0],
                                     n_first, tid);
    __syncthreads();

#pragma unroll 1
    for (int32_t idx = 0; idx < n_owned; idx += 32) {
      const int32_t n_tile = min(32, n_owned - idx);
      const int64_t* tile_slots = &sm.s_slots[idx];

      // Overlap V HBM2 L2 prefetch with QK^T HMMA + Online Softmax (0 live regs!).
      q16_prefetch_kv_tile_l2<kCodec>(v_cache, tile_slots, n_tile, tid);

      // 1. QK^T via dual-accumulator Volta HMMA884 (32 HMMAs/warp, Split-D 2x128).
      MmaTile8x32 s_lo;
      s_lo.zero();
      {
        const int32_t quad = (lane >> 2) & 3;
        const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
        const __half* q_ptr = &sm.s_q[(q_half << 3) + in_quad][d_half << 7];
        const int32_t k_row_smem = (quad << 3) + in_quad;
        const __half* k_ptr = &sm.s_kv[k_row_smem][0];
        const int32_t km = swizzle_c4(k_row_smem, 0);
        const int32_t d_c4_base = d_half << 5;
        MmaTile8x32 s_odd;
        s_odd.zero();
#pragma unroll 1
        for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
          const uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + (k_u4 << 3));
          const int32_t dc4 = d_c4_base + (k_u4 << 1);
          const uint2 kb0 =
              *reinterpret_cast<const uint2*>(k_ptr + ((dc4 ^ km) << 2));
          const uint2 kb1 =
              *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 1) ^ km) << 2));
          s_lo.mma_rc(qa.x, qa.y, kb0.x, kb0.y);
          s_odd.mma_rc(qa.z, qa.w, kb1.x, kb1.y);
        }
        s_lo.v0 += s_odd.v0; s_lo.v1 += s_odd.v1;
        s_lo.v2 += s_odd.v2; s_lo.v3 += s_odd.v3;
        s_lo.v4 += s_odd.v4; s_lo.v5 += s_odd.v5;
        s_lo.v6 += s_odd.v6; s_lo.v7 += s_odd.v7;
      }

      // 2. Ping-pong D-half reduction via sm.s_qk[16][36].
      const int32_t r_e = (q_half << 3) + ((lane & 16) >> 2) + (lane & 1);
      const int32_t r_o = r_e + 2;
      const int32_t my_row = (d_half == 0) ? r_e : r_o;
      const int32_t c0 = (((lane >> 2) & 3) << 3) + (lane & 2);
      float a0, a1, a4, a5;
      if (d_half == 0) {
        *reinterpret_cast<float2*>(&sm.s_qk[r_o][c0 + 0]) =
            make_float2(s_lo.v2, s_lo.v3);
        *reinterpret_cast<float2*>(&sm.s_qk[r_o][c0 + 4]) =
            make_float2(s_lo.v6, s_lo.v7);
        a0 = s_lo.v0; a1 = s_lo.v1; a4 = s_lo.v4; a5 = s_lo.v5;
      } else {
        *reinterpret_cast<float2*>(&sm.s_qk[r_e][c0 + 0]) =
            make_float2(s_lo.v0, s_lo.v1);
        *reinterpret_cast<float2*>(&sm.s_qk[r_e][c0 + 4]) =
            make_float2(s_lo.v4, s_lo.v5);
        a0 = s_lo.v2; a1 = s_lo.v3; a4 = s_lo.v6; a5 = s_lo.v7;
      }
      __syncthreads();  // K_cur is dead; sm.s_qk ready for softmax.

      // 3. Stage V into sm.s_kv (overlapped with softmax before single barrier).
      q16_load_kv_tile_to_smem<kCodec>(&sm.s_kv[0][0], v_cache, tile_slots,
                                       n_tile, tid);

      // 4. Parallel 4-warp Online Softmax (4 distinct Q-rows per warp).
      const float2 p_lo =
          *reinterpret_cast<const float2*>(&sm.s_qk[my_row][c0 + 0]);
      const float2 p_hi =
          *reinterpret_cast<const float2*>(&sm.s_qk[my_row][c0 + 4]);
      a0 += p_lo.x; a1 += p_lo.y; a4 += p_hi.x; a5 += p_hi.y;

      const bool ok0 = (c0 + 0 < n_tile);
      const bool ok1 = (c0 + 1 < n_tile);
      const bool ok4 = (c0 + 4 < n_tile);
      const bool ok5 = (c0 + 5 < n_tile);
      const float sc0 =
          ok0 ? (a0 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 0]))
              : -FLT_MAX;
      const float sc1 =
          ok1 ? (a1 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 1]))
              : -FLT_MAX;
      const float sc4 =
          ok4 ? (a4 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 4]))
              : -FLT_MAX;
      const float sc5 =
          ok5 ? (a5 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 5]))
              : -FLT_MAX;

      const float tile_max =
          row_reduce_max_8(fmaxf(fmaxf(sc0, sc1), fmaxf(sc4, sc5)));
      const bool has = (tile_max > -1e30f);
      const float m_new = has ? fmaxf(m_my, tile_max) : m_my;
      const float alpha =
          has ? ((l_my > 0.0f)
                     ? ((m_new > m_my) ? fast_exp2(m_my - m_new) : 1.0f)
                     : 0.0f)
              : 1.0f;
      const float p0 = (has && ok0) ? fast_exp2(sc0 - m_new) : 0.0f;
      const float p1 = (has && ok1) ? fast_exp2(sc1 - m_new) : 0.0f;
      const float p4 = (has && ok4) ? fast_exp2(sc4 - m_new) : 0.0f;
      const float p5 = (has && ok5) ? fast_exp2(sc5 - m_new) : 0.0f;
      const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
      if (has) {
        l_my = fmaf(l_my, alpha, tile_l);
        m_my = m_new;
      }
      if ((lane & 14) == 0) {
        sm.s_alpha[my_row] = alpha;
      }
      if constexpr (kCodec == ONECAT_KV_FP16) {
        *reinterpret_cast<half2*>(&sm.s_p[my_row][c0 + 0]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&sm.s_p[my_row][c0 + 4]) =
            __floats2half2_rn(p4, p5);
      } else {
        *reinterpret_cast<half2*>(&sm.s_p[my_row][c0 + 0]) =
            __floats2half2_rn(p0 * sm.s_vs[c0 + 0], p1 * sm.s_vs[c0 + 1]);
        *reinterpret_cast<half2*>(&sm.s_p[my_row][c0 + 4]) =
            __floats2half2_rn(p4 * sm.s_vs[c0 + 4], p5 * sm.s_vs[c0 + 5]);
      }
      __syncthreads();  // sm.s_kv (V), sm.s_p, and sm.s_alpha all ready!

      // Rescale accumulators before PV HMMA.
      const float alpha_e = sm.s_alpha[r_e];
      const float alpha_o = sm.s_alpha[r_o];
      o0.scale_rows(alpha_e, alpha_o);
      o1.scale_rows(alpha_e, alpha_o);
      o2.scale_rows(alpha_e, alpha_o);
      o3.scale_rows(alpha_e, alpha_o);

      // Overlap next tile's K L2 prefetch & scales with PV HMMA (0 live regs!).
      const int32_t next_idx = idx + 32;
      const int32_t n_next =
          (next_idx < n_owned) ? min(32, n_owned - next_idx) : 0;
      if (n_next > 0) {
        load_tile_scales(&sm.s_slots[next_idx], n_next);
        q16_prefetch_kv_tile_l2<kCodec>(k_cache, &sm.s_slots[next_idx], n_next,
                                        tid);
      }

      // 5. PV via Volta HMMA884 (only iterate active 4-token steps!).
      {
        const int32_t quad = (lane >> 2) & 3;
        const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
        const __half* p_row = &sm.s_p[(q_half << 3) + in_quad][0];
        const int32_t v_k_sub = lane & 3;
        const int32_t pv_base_c4 = (quad << 1) + ((lane & 16) >> 4);
        const int32_t d_c4_base = d_half << 5;
        const int32_t kt_end = (n_tile + 3) & ~3;
#pragma unroll 1
        for (int32_t kt = 0; kt < kt_end; kt += 4) {
          const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kt);
          const int32_t v_row = kt + v_k_sub;
          const __half* v_ptr = &sm.s_kv[v_row][0];
          const int32_t vm = swizzle_c4(v_row, 0);
          const uint2 vb0 = *reinterpret_cast<const uint2*>(
              v_ptr + (((d_c4_base + 0 + pv_base_c4) ^ vm) << 2));
          const uint2 vb1 = *reinterpret_cast<const uint2*>(
              v_ptr + (((d_c4_base + 8 + pv_base_c4) ^ vm) << 2));
          o0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
          o1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
          const uint2 vb2 = *reinterpret_cast<const uint2*>(
              v_ptr + (((d_c4_base + 16 + pv_base_c4) ^ vm) << 2));
          const uint2 vb3 = *reinterpret_cast<const uint2*>(
              v_ptr + (((d_c4_base + 24 + pv_base_c4) ^ vm) << 2));
          o2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
          o3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
        }
      }
      __syncthreads();

      if (n_next > 0) {
        q16_load_kv_tile_to_smem<kCodec>(&sm.s_kv[0][0], k_cache,
                                         &sm.s_slots[next_idx], n_next, tid);
        __syncthreads();
      }
    }
  }

  // 6. Epilogue: exchange row (m, l) across D-halves and emit final / Split-K.
  const int32_t r_e = (q_half << 3) + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t my_row = (d_half == 0) ? r_e : r_o;
  const int32_t c0 = (((lane >> 2) & 3) << 3) + (lane & 2);
  const int32_t d_base = d_half << 7;
  if ((lane & 14) == 0) {
    sm.s_m[my_row] = m_my;
    sm.s_l[my_row] = l_my;
  }
  __syncthreads();

  constexpr float kVPostScale = (kCodec == ONECAT_KV_FP16) ? 1.0f : 2.0f;
  const float l_e = sm.s_l[r_e];
  const float l_o = sm.s_l[r_o];
  const float inv_l_e =
      (l_e > 0.0f && isfinite(sm.s_m[r_e])) ? (kVPostScale / l_e) : 0.0f;
  const float inv_l_o =
      (l_o > 0.0f && isfinite(sm.s_m[r_o])) ? (kVPostScale / l_o) : 0.0f;

  if (num_splits == 1) {
    o0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_base + 0 + c0, inv_l_e,
                       inv_l_o);
    o1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_base + 32 + c0, inv_l_e,
                       inv_l_o);
    o2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_base + 64 + c0, inv_l_e,
                       inv_l_o);
    o3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_base + 96 + c0, inv_l_e,
                       inv_l_o);
    __syncthreads();

#pragma unroll 1
    for (int32_t g = tid; g < group_q * 32; g += 128) {
      const int32_t r = g >> 5;
      const int32_t c8 = g & 31;
      const int32_t sub_r = r / num_q_heads;
      const int32_t local_qh = r - sub_r * num_q_heads;
      const int64_t row_in_sub =
          static_cast<int64_t>(tok) * num_q_heads + local_qh;
      __half* o_dst =
          reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
          (row_in_sub << 8) + (c8 << 3);
      const uint4 out_u4 =
          *reinterpret_cast<const uint4*>(&sm.s_q[r][c8 << 3]);
      if ((reinterpret_cast<uintptr_t>(o_dst) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(o_dst) = out_u4;
      } else {
        uint32_t* u_dst = reinterpret_cast<uint32_t*>(o_dst);
        u_dst[0] = out_u4.x;
        u_dst[1] = out_u4.y;
        u_dst[2] = out_u4.z;
        u_dst[3] = out_u4.w;
      }
    }
    if (tid < group_q && lse_local != nullptr) {
      const int32_t sub_r = tid / num_q_heads;
      const int32_t local_qh = tid - sub_r * num_q_heads;
      const int64_t row_in_sub =
          static_cast<int64_t>(tok) * num_q_heads + local_qh;
      const float mr = sm.s_m[tid];
      const float lr = sm.s_l[tid];
      const bool ok = (lr > 0.0f) && isfinite(mr);
      reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes)[row_in_sub] =
          ok ? ((mr + __log2f(lr)) * kDcpLn2) : -INFINITY;
    }
  } else {
    const int64_t total_heads =
        static_cast<int64_t>(num_q_groups) * num_q_heads;
    const bool act_e = (r_e < group_q);
    const bool act_o = (r_o < group_q);
    const int64_t sp_e =
        (static_cast<int64_t>(tok) * total_heads + r_e) * num_splits + split_id;
    const int64_t sp_o =
        (static_cast<int64_t>(tok) * total_heads + r_o) * num_splits + split_id;
    float* dst_e = act_e ? (split_o + (sp_e << 8)) : nullptr;
    float* dst_o = act_o ? (split_o + (sp_o << 8)) : nullptr;
    o0.store_fp32_global(dst_e, dst_o, act_e, act_o, d_base + 0 + c0, inv_l_e,
                         inv_l_o);
    o1.store_fp32_global(dst_e, dst_o, act_e, act_o, d_base + 32 + c0, inv_l_e,
                         inv_l_o);
    o2.store_fp32_global(dst_e, dst_o, act_e, act_o, d_base + 64 + c0, inv_l_e,
                         inv_l_o);
    o3.store_fp32_global(dst_e, dst_o, act_e, act_o, d_base + 96 + c0, inv_l_e,
                         inv_l_o);
    if (tid < group_q) {
      const int64_t sp_r =
          (static_cast<int64_t>(tok) * total_heads + tid) * num_splits +
          split_id;
      const float mr = sm.s_m[tid];
      const float lr = sm.s_l[tid];
      const bool ok = (lr > 0.0f) && isfinite(mr);
      split_lse[sp_r] = ok ? ((mr + __log2f(lr)) * kDcpLn2) : -INFINITY;
    }
  }
}

// ============================================================================
// 2. Fast 128-Thread Split-K Reduction Kernel (D=256, 1 CTA/row, lmem == 0B)
//    1-warp LSE reduction (2 total barriers when num_splits <= 32), 2x float4
//    per lane accumulation, and coalesced uint4 (8x FP16) output stores.
// ============================================================================

__global__ __launch_bounds__(128, 4) void dcp_token_sparse_splitk_reduce_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_lse,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t num_q_groups, int32_t num_q_heads, int32_t num_splits) {
  __shared__ float s_w[128];
  __shared__ __align__(16) float s_red[4][260];
  __shared__ float s_warp_max[4];
  __shared__ float s_warp_sum[4];
  __shared__ float s_lse_out;
  __shared__ int32_t s_valid;

  const int32_t total_heads = num_q_groups * num_q_heads;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens * total_heads) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..3
  const int32_t lane = tid & 31;  // 0..31

  const int32_t tok = row / total_heads;
  const int32_t g_qh = row - tok * total_heads;
  const int32_t sub_r = g_qh / num_q_heads;
  const int32_t local_qh = g_qh - sub_r * num_q_heads;
  const int64_t base_sp = static_cast<int64_t>(row) * num_splits;

  if (num_splits <= 32) {
    if (warp == 0) {
      const float ls = (lane < num_splits) ? __ldg(split_lse + base_sp + lane)
                                           : -INFINITY;
      const float m = warp_reduce_max(isfinite(ls) ? ls : -INFINITY);
      const float my_w =
          (lane < num_splits && isfinite(m) && isfinite(ls)) ? expf(ls - m)
                                                             : 0.0f;
      const float denom = warp_reduce_sum(my_w);
      const bool valid = isfinite(m) && (denom > 0.0f);
      const float inv = valid ? (1.0f / denom) : 0.0f;
      if (lane < num_splits) {
        s_w[lane] = my_w * inv;
      }
      if (lane == 0) {
        s_valid = valid ? 1 : 0;
        s_lse_out = valid ? (m + logf(denom)) : -INFINITY;
      }
    }
    __syncthreads();
  } else {
    const float ls = (tid < num_splits) ? __ldg(split_lse + base_sp + tid)
                                        : -INFINITY;
    const float w_max = warp_reduce_max(isfinite(ls) ? ls : -INFINITY);
    if (lane == 0) s_warp_max[warp] = w_max;
    __syncthreads();
    const float m = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]),
                          fmaxf(s_warp_max[2], s_warp_max[3]));
    const float my_w =
        (tid < num_splits && isfinite(m) && isfinite(ls)) ? expf(ls - m) : 0.0f;
    const float w_sum = warp_reduce_sum(my_w);
    if (lane == 0) s_warp_sum[warp] = w_sum;
    __syncthreads();
    const float denom =
        (s_warp_sum[0] + s_warp_sum[1]) + (s_warp_sum[2] + s_warp_sum[3]);
    const bool valid = isfinite(m) && (denom > 0.0f);
    const float inv = valid ? (1.0f / denom) : 0.0f;
    if (tid < num_splits) s_w[tid] = my_w * inv;
    if (tid == 0) {
      s_valid = valid ? 1 : 0;
      s_lse_out = valid ? (m + logf(denom)) : -INFINITY;
    }
    __syncthreads();
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (s_valid != 0) {
    const int32_t col = lane << 3;
    for (int32_t sp = warp; sp < num_splits; sp += 4) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const float* p = split_o + ((base_sp + sp) << 8) + col;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(p + 0));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f0.z, a2); a3 = fmaf(w, f0.w, a3);
        a4 = fmaf(w, f1.x, a4); a5 = fmaf(w, f1.y, a5);
        a6 = fmaf(w, f1.z, a6); a7 = fmaf(w, f1.w, a7);
      }
    }
  }
  *reinterpret_cast<float4*>(&s_red[warp][(lane << 3) + 0]) =
      make_float4(a0, a1, a2, a3);
  *reinterpret_cast<float4*>(&s_red[warp][(lane << 3) + 4]) =
      make_float4(a4, a5, a6, a7);
  __syncthreads();

  if (warp == 0) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      const float4 f0 =
          *reinterpret_cast<const float4*>(&s_red[g][(lane << 3) + 0]);
      const float4 f1 =
          *reinterpret_cast<const float4*>(&s_red[g][(lane << 3) + 4]);
      s0 += f0.x; s1 += f0.y; s2 += f0.z; s3 += f0.w;
      s4 += f1.x; s5 += f1.y; s6 += f1.z; s7 += f1.w;
    }
    const int64_t row_in_sub =
        static_cast<int64_t>(tok) * num_q_heads + local_qh;
    __half* o_dst =
        reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
        (row_in_sub << 8) + (lane << 3);
    store_half8_aligned_safe(o_dst, s0, s1, s2, s3, s4, s5, s6, s7, 1.0f);
    if (lane == 0 && lse_local != nullptr) {
      reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes)[row_in_sub] =
          s_lse_out;
    }
  }
}

template <OnecatKvCodec kCodec>
void ensure_q16_smem_carveout(int dev) {
  static std::atomic<uint32_t> configured_mask{0u};
  if (dev < 0 || dev >= 32) return;
  const uint32_t bit = 1u << static_cast<uint32_t>(dev);
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0u) return;
  (void)cudaFuncSetAttribute(dcp_token_sparse_mqa_d256_q16_kernel<kCodec>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

template <OnecatKvCodec kCodec>
OnecatStatus dispatch_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* d, int dev, cudaStream_t cu_stream) {
  constexpr int32_t kHeadDim = 256;
  const int32_t dcp_mask = d->dcp_size - 1;
  const int32_t dcp_shift = dcp_pow2_shift(d->dcp_size);
  const int32_t blk_shift = compute_pow2_shift(d->block_size);
  const int32_t topk_stride =
      (d->topk_tokens == nullptr)
          ? -1
          : ((d->topk_stride > 0) ? d->topk_stride : d->top_k);
  const int32_t num_q_groups =
      (d->q_is_ag_layout != 0 && d->dcp_size > 1) ? d->dcp_size : 1;
  const int32_t q_per_kv_local = d->num_q_heads / d->num_kv_heads;
  const int32_t group_q = num_q_groups * q_per_kv_local;
  const bool use_q16 = (d->num_kv_heads == 1) && (group_q > 4) && (group_q <= 16);
  const int32_t q_tiles = use_q16 ? 1 : ceil_div(group_q, 4);

  const int64_t rows_per_sub =
      static_cast<int64_t>(d->num_tokens) * d->num_q_heads;
  const int64_t out_stride =
      (num_q_groups > 1 && d->peer_stride_bytes > 0)
          ? d->peer_stride_bytes
          : rows_per_sub * kHeadDim * static_cast<int64_t>(sizeof(__half));
  const int64_t lse_stride =
      (num_q_groups > 1 && d->peer_stride_bytes > 0)
          ? d->peer_stride_bytes
          : rows_per_sub * static_cast<int64_t>(sizeof(float));

  const int64_t total_out_rows =
      static_cast<int64_t>(d->num_tokens) * num_q_groups * d->num_q_heads;
  const int32_t base_ctas = d->num_tokens * d->num_kv_heads * q_tiles;
  const int32_t expected_owned =
      (d->top_k > 0) ? ceil_div(d->top_k, d->dcp_size) : 0;

  // Align workspace pointer to 16B for float4 Split-K scratch stores.
  float* split_o = nullptr;
  float* split_lse = nullptr;
  int32_t num_splits = 1;
  const bool split_eligible =
      d->workspace != nullptr && d->workspace_bytes > 0 && d->num_tokens <= 64 &&
      base_ctas < 80 && expected_owned >= 32 && (!use_q16 || d->top_k >= 256);
  if (split_eligible) {
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(d->workspace);
    const uintptr_t aligned_addr = (raw_addr + 15u) & ~static_cast<uintptr_t>(15u);
    const size_t pad = static_cast<size_t>(aligned_addr - raw_addr);
    const size_t avail_bytes =
        (d->workspace_bytes > pad) ? (d->workspace_bytes - pad) : 0u;
    const size_t bytes_per_split =
        static_cast<size_t>(total_out_rows) * (kHeadDim + 1) * sizeof(float);
    const int32_t by_ws =
        (bytes_per_split > 0)
            ? static_cast<int32_t>(
                  std::min<size_t>(avail_bytes / bytes_per_split, 64u))
            : 1;
    const int32_t target =
        use_q16
            ? ((d->num_tokens <= 16)
                   ? std::max(1, std::min(32, 80 / std::max(1, d->num_tokens)))
                   : ((d->num_tokens <= 20) ? 3 : 2))
            : std::min(64, ceil_div(80, std::max(1, base_ctas)));
    const int32_t by_tokens = std::max(1, expected_owned / 8);
    num_splits = std::max(
        1, std::min(std::min(target, by_tokens), std::min(by_ws, d->top_k)));
    if (num_splits > 1) {
      split_o = reinterpret_cast<float*>(aligned_addr);
      split_lse = split_o + total_out_rows * num_splits * kHeadDim;
    }
  }

  const __half* q_ptr = static_cast<const __half*>(d->q);
  uint8_t* out_u8 = static_cast<uint8_t*>(d->out_local);
  uint8_t* lse_u8 = reinterpret_cast<uint8_t*>(d->lse_local);

  if (use_q16) {
    ensure_q16_smem_carveout<kCodec>(dev);
    const dim3 grid(static_cast<uint32_t>(d->num_tokens), 1u,
                    static_cast<uint32_t>(num_splits));
    dcp_token_sparse_mqa_d256_q16_kernel<kCodec><<<grid, 128, 0, cu_stream>>>(
        q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
        d->topk_tokens, d->token_to_seq, d->seq_lens, d->query_positions,
        out_u8, lse_u8, split_o, split_lse, out_stride, lse_stride, d->num_seqs,
        d->num_tokens, d->max_q_len, d->top_k, topk_stride,
        d->max_blocks_per_seq, d->num_q_heads, num_q_groups, d->block_size,
        blk_shift, dcp_mask, dcp_shift, d->dcp_rank, d->virtual_dummy_block,
        d->phys_dummy_block, num_splits, d->softmax_scale);
  } else {
    const dim3 grid(static_cast<uint32_t>(d->num_tokens),
                    static_cast<uint32_t>(d->num_kv_heads * q_tiles),
                    static_cast<uint32_t>(num_splits));
    dcp_token_sparse_mqa_d256_kernel<kCodec><<<grid, 128, 0, cu_stream>>>(
        q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
        d->topk_tokens, d->token_to_seq, d->seq_lens, d->query_positions,
        out_u8, lse_u8, split_o, split_lse, out_stride, lse_stride, d->num_seqs,
        d->num_tokens, d->max_q_len, d->top_k, topk_stride,
        d->max_blocks_per_seq, d->num_q_heads, d->num_kv_heads, num_q_groups,
        q_tiles, d->block_size, blk_shift, dcp_mask, dcp_shift, d->dcp_rank,
        d->virtual_dummy_block, d->phys_dummy_block, num_splits,
        d->softmax_scale);
  }
  OnecatStatus st = check_kernel_launch("onecat_attn_dcp_token_sparse_mqa");
  if (st != ONECAT_OK || num_splits == 1) {
    return st;
  }

  const dim3 rgrid(static_cast<uint32_t>(total_out_rows));
  dcp_token_sparse_splitk_reduce_kernel<<<rgrid, 128, 0, cu_stream>>>(
      split_o, split_lse, out_u8, lse_u8, out_stride, lse_stride, d->num_tokens,
      num_q_groups, d->num_q_heads, num_splits);
  return check_kernel_launch("onecat_attn_dcp_token_sparse_mqa(splitk_reduce)");
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: null descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->seq_lens == nullptr || desc->out_local == nullptr ||
      (desc->top_k > 0 && desc->topk_tokens == nullptr &&
       desc->topk_stride != -1) ||
      (desc->dcp_size > 1 && desc->lse_local == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: null required tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0 || desc->top_k < 0 || desc->max_blocks_per_seq <= 0 ||
      desc->block_size <= 0 || desc->num_q_heads <= 0 ||
      desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0 || desc->dcp_size < 1 ||
      (desc->dcp_size & (desc->dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= desc->dcp_size) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: invalid geometry or dcp_size/dcp_rank");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != 256) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_token_sparse_mqa: only head_dim == 256 is supported");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_dcp_token_sparse_mqa");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_FP16>(desc, dev, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_FP8_E4M3>(desc, dev,
                                                               cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, dev, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_attn_dcp_token_sparse_mqa: unsupported kv_codec "
          "(supported: FP16, FP8_E4M3, INT8_PER_TOKEN_HEAD)");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // extern "C"
