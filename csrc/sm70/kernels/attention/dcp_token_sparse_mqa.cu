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
__device__ __forceinline__ void unpack_q8_to_f8(uint2 raw, Float8Reg& out) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    const uint32_t h0 = int8x2_to_half2_exact(raw.x, 0x4140u);
    const uint32_t h1 = int8x2_to_half2_exact(raw.x, 0x4342u);
    const uint32_t h2 = int8x2_to_half2_exact(raw.y, 0x4140u);
    const uint32_t h3 = int8x2_to_half2_exact(raw.y, 0x4342u);
    unpack_h2x4_to_f8(make_uint4(h0, h1, h2, h3), out);
  } else {
    // ONECAT_KV_FP8_E4M3: bit-exact /256.0 decode (incl. subnormals & NaN->0).
    // Caller multiplies k_scale and v_scale by 256.0f.
    const uint32_t h0 = e4m3x2_to_half2_div256(raw.x, 0x4140u);
    const uint32_t h1 = e4m3x2_to_half2_div256(raw.x, 0x4342u);
    const uint32_t h2 = e4m3x2_to_half2_div256(raw.y, 0x4140u);
    const uint32_t h3 = e4m3x2_to_half2_div256(raw.y, 0x4342u);
    unpack_h2x4_to_f8(make_uint4(h0, h1, h2, h3), out);
  }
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

  const int32_t j_beg =
      (num_splits > 1)
          ? static_cast<int32_t>((static_cast<int64_t>(top_k) * split_id) /
                                 num_splits)
          : 0;
  int32_t j_end =
      (num_splits > 1)
          ? static_cast<int32_t>(
                (static_cast<int64_t>(top_k) * (split_id + 1)) / num_splits)
          : top_k;
  if (!seq_valid || kv_limit <= 0 || top_k <= 0 || topk_tokens == nullptr) {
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
          __ldg(topk_tokens + static_cast<int64_t>(tok) * topk_stride + j);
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
// 2. Lightweight Split-K Reduction Kernel (D=256, 256t, 1 CTA/row, lmem == 0B)
// ============================================================================

__global__ __launch_bounds__(256, 4) void dcp_token_sparse_splitk_reduce_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_lse,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t num_q_groups, int32_t num_q_heads, int32_t num_splits) {
  constexpr int32_t kHeadDim = 256;
  constexpr int32_t kVec4 = kHeadDim / 4;   // 64
  constexpr int32_t kGroups = 256 / kVec4;  // 4

  __shared__ float s_w[256];
  __shared__ __align__(16) float s_red[kGroups][kHeadDim + 4];
  __shared__ float s_warp_max[8];
  __shared__ float s_warp_sum[8];

  const int32_t total_heads = num_q_groups * num_q_heads;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens * total_heads) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t tok = row / total_heads;
  const int32_t g_qh = row - tok * total_heads;
  const int32_t sub_r = g_qh / num_q_heads;
  const int32_t local_qh = g_qh - sub_r * num_q_heads;
  const int64_t base_sp = static_cast<int64_t>(row) * num_splits;

  const float ls = (tid < num_splits) ? __ldg(split_lse + base_sp + tid)
                                      : -INFINITY;
  float w_max = isfinite(ls) ? ls : -INFINITY;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    w_max = fmaxf(w_max, __shfl_xor_sync(0xFFFFFFFFu, w_max, off));
  }
  if (lane == 0) {
    s_warp_max[warp] = w_max;
  }
  __syncthreads();

  float m = -INFINITY;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    m = fmaxf(m, s_warp_max[w]);
  }

  const float my_w =
      (tid < num_splits && isfinite(m) && isfinite(ls)) ? expf(ls - m) : 0.0f;
  s_w[tid] = my_w;
  float w_sum = my_w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, off);
  }
  if (lane == 0) {
    s_warp_sum[warp] = w_sum;
  }
  __syncthreads();

  float denom = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    denom += s_warp_sum[w];
  }
  const bool valid = isfinite(m) && (denom > 0.0f);

  const int32_t grp = tid >> 6;  // 0..3
  const int32_t v4 = tid & 63;   // 0..63
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (valid) {
    for (int32_t sp = grp; sp < num_splits; sp += kGroups) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(
            split_o + ((base_sp + sp) << 8) + (v4 << 2)));
        a0 = fmaf(w, f.x, a0);
        a1 = fmaf(w, f.y, a1);
        a2 = fmaf(w, f.z, a2);
        a3 = fmaf(w, f.w, a3);
      }
    }
  }
  *reinterpret_cast<float4*>(&s_red[grp][v4 << 2]) =
      make_float4(a0, a1, a2, a3);
  __syncthreads();

  if (tid < kVec4) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int32_t g = 0; g < kGroups; ++g) {
      const float4 fg = *reinterpret_cast<const float4*>(&s_red[g][tid << 2]);
      s0 += fg.x;
      s1 += fg.y;
      s2 += fg.z;
      s3 += fg.w;
    }
    const float inv = valid ? (1.0f / denom) : 0.0f;
    const int64_t row_in_sub =
        static_cast<int64_t>(tok) * num_q_heads + local_qh;
    __half* o_dst =
        reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
        (row_in_sub << 8) + (tid << 2);
    const half2 h0 = __floats2half2_rn(s0 * inv, s1 * inv);
    const half2 h1 = __floats2half2_rn(s2 * inv, s3 * inv);
    if ((reinterpret_cast<uintptr_t>(o_dst) & 7u) == 0u) {
      uint2 out_u2;
      out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(o_dst) = out_u2;
    } else {
      half2* h2_dst = reinterpret_cast<half2*>(o_dst);
      h2_dst[0] = h0;
      h2_dst[1] = h1;
    }
    if (tid == 0 && lse_local != nullptr) {
      float* l_dst =
          reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes) +
          row_in_sub;
      l_dst[0] = valid ? (m + logf(denom)) : -INFINITY;
    }
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus dispatch_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* d, cudaStream_t cu_stream) {
  constexpr int32_t kHeadDim = 256;
  const int32_t dcp_mask = d->dcp_size - 1;
  const int32_t dcp_shift = dcp_pow2_shift(d->dcp_size);
  const int32_t blk_shift = compute_pow2_shift(d->block_size);
  const int32_t topk_stride =
      (d->topk_stride > 0) ? d->topk_stride : d->top_k;
  const int32_t num_q_groups =
      (d->q_is_ag_layout != 0 && d->dcp_size > 1) ? d->dcp_size : 1;
  const int32_t q_per_kv_local = d->num_q_heads / d->num_kv_heads;
  const int32_t group_q = num_q_groups * q_per_kv_local;
  const int32_t q_tiles = ceil_div(group_q, 4);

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
  if (d->workspace != nullptr && d->workspace_bytes > 0 && d->num_tokens < 32 &&
      base_ctas < 64 && expected_owned >= 32) {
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
    const int32_t target = std::min(64, ceil_div(80, std::max(1, base_ctas)));
    const int32_t by_tokens = std::max(1, expected_owned / 12);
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

  const dim3 grid(static_cast<uint32_t>(d->num_tokens),
                  static_cast<uint32_t>(d->num_kv_heads * q_tiles),
                  static_cast<uint32_t>(num_splits));
  dcp_token_sparse_mqa_d256_kernel<kCodec><<<grid, 128, 0, cu_stream>>>(
      q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
      d->topk_tokens, d->token_to_seq, d->seq_lens, d->query_positions, out_u8,
      lse_u8, split_o, split_lse, out_stride, lse_stride, d->num_seqs,
      d->num_tokens, d->max_q_len, d->top_k, topk_stride,
      d->max_blocks_per_seq, d->num_q_heads, d->num_kv_heads, num_q_groups,
      q_tiles, d->block_size, blk_shift, dcp_mask, dcp_shift, d->dcp_rank,
      d->virtual_dummy_block, d->phys_dummy_block, num_splits,
      d->softmax_scale);
  OnecatStatus st = check_kernel_launch("onecat_attn_dcp_token_sparse_mqa");
  if (st != ONECAT_OK || num_splits == 1) {
    return st;
  }

  const dim3 rgrid(static_cast<uint32_t>(total_out_rows));
  dcp_token_sparse_splitk_reduce_kernel<<<rgrid, 256, 0, cu_stream>>>(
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
      (desc->top_k > 0 && desc->topk_tokens == nullptr) ||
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

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_dcp_token_sparse_mqa");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_FP16>(desc, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_FP8_E4M3>(desc, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_dcp_token_sparse_mqa<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_attn_dcp_token_sparse_mqa: unsupported kv_codec "
          "(supported: FP16, FP8_E4M3, INT8_PER_TOKEN_HEAD)");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // extern "C"
