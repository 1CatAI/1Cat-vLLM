// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Volta SM70 Fused GQA-Grouped TQ<=8 Relative-Bias Paged Attention (D=128).
//
// Shares each dequantized KV token across all M = q_len * kv_group queries (up to 24 queries for
// Inkling-2-Mini DSpark-7 verify: TQ=8, G=3), eliminating 24x redundant KV DRAM reads while
// preserving exact per-query causal & sliding-window masks, relative bias, output gate, and sink.
// STRICT HYGIENE: Zero local-memory spills (lmem == 0), unconditional __syncthreads, graph-safe.

#pragma once

template <OnecatKvCodec kCodec, int kQPerWarp>
__global__ __launch_bounds__(kRelThreads, 2) void rel_paged_attn_d128_gqa_tq8_kernel(
    const half* __restrict__ q_in, const half* __restrict__ r_in,
    const half* __restrict__ rel_proj, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, const half* __restrict__ gate,
    const half* __restrict__ sinks, half* __restrict__ output,
    float* __restrict__ o_part, float* __restrict__ lse_part, int32_t num_seqs,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t d_rel, int32_t rel_extent, int32_t block_size,
    int32_t block_size_shift, int32_t sliding_window, float softmax_scale,
    int32_t num_splits) {
  constexpr int kMaxM = kQPerWarp * kRelWarps;
  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  if (sk >= num_seqs * num_kv_heads || split >= num_splits) {
    return;
  }

  const int32_t seq = sk / num_kv_heads;
  const int32_t kvh = sk - seq * num_kv_heads;
  const int32_t kv_group = num_q_heads / num_kv_heads;
  const int32_t qh_base = kvh * kv_group;

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t seqlen = seq_lens[seq];
  const int32_t M = q_len * kv_group;
  if (q_len <= 0 || M <= 0 || M > kMaxM) {
    return;
  }

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Union KV span across all q_len tokens of this sequence.
  const int32_t pos_q_min = seqlen - q_len;
  const int32_t u_lo =
      (sliding_window > 0) ? max(0, pos_q_min - sliding_window + 1) : 0;
  const int32_t u_hi = seqlen;
  const int32_t u_span = u_hi - u_lo;

  if (u_span <= 0) {
    for (int32_t qi = warp; qi < M; qi += kRelWarps) {
      const int32_t tq = qi / kv_group;
      const int32_t g = qi - tq * kv_group;
      const int32_t th = (q_start + tq) * num_q_heads + (qh_base + g);
      if (num_splits == 1) {
        output[static_cast<int64_t>(th) * 128LL + lane + 0] = __float2half_rn(0.0f);
        output[static_cast<int64_t>(th) * 128LL + lane + 32] = __float2half_rn(0.0f);
        output[static_cast<int64_t>(th) * 128LL + lane + 64] = __float2half_rn(0.0f);
        output[static_cast<int64_t>(th) * 128LL + lane + 96] = __float2half_rn(0.0f);
      } else if (lane == 0) {
        lse_part[static_cast<int64_t>(th) * num_splits + split] = -INFINITY;
      }
    }
    return;
  }

  const int32_t chunk = (u_span + num_splits - 1) / num_splits;
  const int32_t k_begin = u_lo + split * chunk;
  const int32_t k_end = min(u_hi, k_begin + chunk);
  if (k_begin >= k_end) {
    if (num_splits > 1 && lane == 0) {
      for (int32_t qi = warp; qi < M; qi += kRelWarps) {
        const int32_t tq = qi / kv_group;
        const int32_t g = qi - tq * kv_group;
        const int32_t th = (q_start + tq) * num_q_heads + (qh_base + g);
        lse_part[static_cast<int64_t>(th) * num_splits + split] = -INFINITY;
      }
    }
    return;
  }

  __shared__ half s_q[kMaxM][128];
  __shared__ float s_r[kMaxM][kMaxDRel];
  __shared__ float s_k[kRelWarps][128];
  __shared__ float s_v[kRelWarps][128];

  const bool use_rel =
      (r_in != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);

  // Cooperatively stage Q (pre-scaled) and R into shared memory.
  for (int32_t qi = warp; qi < M; qi += kRelWarps) {
    const int32_t tq = qi / kv_group;
    const int32_t g = qi - tq * kv_group;
    const int32_t th = (q_start + tq) * num_q_heads + (qh_base + g);
    const half* q_row = q_in + static_cast<int64_t>(th) * 128LL;
    float qv0 = __half2float(q_row[lane + 0]) * softmax_scale;
    float qv1 = __half2float(q_row[lane + 32]) * softmax_scale;
    float qv2 = __half2float(q_row[lane + 64]) * softmax_scale;
    float qv3 = __half2float(q_row[lane + 96]) * softmax_scale;
    if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      onecat::sm70::tq4_d128::fwht128_warp_ortho(qv0, qv1, qv2, qv3);
    }
    s_q[qi][lane + 0] = __float2half_rn(qv0);
    s_q[qi][lane + 32] = __float2half_rn(qv1);
    s_q[qi][lane + 64] = __float2half_rn(qv2);
    s_q[qi][lane + 96] = __float2half_rn(qv3);
    if (use_rel && lane < d_rel && lane < kMaxDRel) {
      s_r[qi][lane] = __half2float(r_in[static_cast<int64_t>(th) * d_rel + lane]);
    }
  }
  __syncthreads();

  float o0[kQPerWarp];
  float o1[kQPerWarp];
  float o2[kQPerWarp];
  float o3[kQPerWarp];
  float m_acc[kQPerWarp];
  float l_acc[kQPerWarp];
#pragma unroll
  for (int r = 0; r < kQPerWarp; ++r) {
    o0[r] = 0.0f;
    o1[r] = 0.0f;
    o2[r] = 0.0f;
    o3[r] = 0.0f;
    m_acc[r] = -INFINITY;
    l_acc[r] = 0.0f;
  }

  const int32_t* bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  // Iterate over KV union in tiles of 4 tokens (1 token dequantized per warp, shared by all M queries).
  for (int32_t k_base = k_begin; k_base < k_end; k_base += kRelWarps) {
    const int32_t pos_load = k_base + warp;
    if (pos_load < k_end) {
      int32_t logical_blk = 0;
      int32_t blk_off = 0;
      kv_pos_to_block_off(pos_load, block_size, block_size_shift, logical_blk,
                          blk_off);
      const int32_t phys_blk = bt_row[logical_blk];
      const int64_t slot_head_idx =
          (static_cast<int64_t>(phys_blk) * block_size + blk_off) *
              num_kv_heads +
          kvh;
      s_k[warp][lane + 0] =
          load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128, lane + 0);
      s_k[warp][lane + 32] =
          load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128, lane + 32);
      s_k[warp][lane + 64] =
          load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128, lane + 64);
      s_k[warp][lane + 96] =
          load_kv_elem<kCodec>(k_cache, k_scales, slot_head_idx, 128, lane + 96);
      s_v[warp][lane + 0] =
          load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128, lane + 0);
      s_v[warp][lane + 32] =
          load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128, lane + 32);
      s_v[warp][lane + 64] =
          load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128, lane + 64);
      s_v[warp][lane + 96] =
          load_kv_elem<kCodec>(v_cache, v_scales, slot_head_idx, 128, lane + 96);
    }
    __syncthreads();

    const int32_t n_valid = min(kRelWarps, k_end - k_base);
#pragma unroll
    for (int r = 0; r < kQPerWarp; ++r) {
      const int32_t qi = warp + r * kRelWarps;
      if (qi < M) {
        const int32_t tq = qi / kv_group;
        const int32_t pos_q = pos_q_min + tq;
        const int32_t kv_hi_q = min(pos_q + 1, seqlen);
        const int32_t kv_lo_q =
            (sliding_window > 0) ? max(0, pos_q - sliding_window + 1) : 0;

        const float q0 = __half2float(s_q[qi][lane + 0]);
        const float q1 = __half2float(s_q[qi][lane + 32]);
        const float q2 = __half2float(s_q[qi][lane + 64]);
        const float q3 = __half2float(s_q[qi][lane + 96]);

        for (int32_t j = 0; j < n_valid; ++j) {
          const int32_t pos_k = k_base + j;
          if (pos_k < kv_lo_q || pos_k >= kv_hi_q) {
            continue;
          }
          float score = warp_reduce_sum(
              q0 * s_k[j][lane + 0] + q1 * s_k[j][lane + 32] +
              q2 * s_k[j][lane + 64] + q3 * s_k[j][lane + 96]);
          const int32_t dist = pos_q - pos_k;
          if (use_rel && dist >= 0 && dist < rel_extent) {
            float rb = 0.0f;
            for (int32_t d = lane; d < d_rel; d += 32) {
              rb += s_r[qi][d] *
                    __half2float(
                        rel_proj[static_cast<int64_t>(d) * rel_extent + dist]);
            }
            rb = warp_reduce_sum(rb);
            score += __half2float(__float2half_rn(rb));
          }
          const float new_m = fmaxf(m_acc[r], score);
          const float alpha =
              (m_acc[r] == -INFINITY) ? 0.0f : expf(m_acc[r] - new_m);
          const float p = expf(score - new_m);
          l_acc[r] = l_acc[r] * alpha + p;
          m_acc[r] = new_m;
          o0[r] = fmaf(o0[r], alpha, p * s_v[j][lane + 0]);
          o1[r] = fmaf(o1[r], alpha, p * s_v[j][lane + 32]);
          o2[r] = fmaf(o2[r], alpha, p * s_v[j][lane + 64]);
          o3[r] = fmaf(o3[r], alpha, p * s_v[j][lane + 96]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: write final gated/sunk output (num_splits == 1) or partial split workspace.
#pragma unroll
  for (int r = 0; r < kQPerWarp; ++r) {
    const int32_t qi = warp + r * kRelWarps;
    if (qi < M) {
      const int32_t tq = qi / kv_group;
      const int32_t g = qi - tq * kv_group;
      const int32_t th = (q_start + tq) * num_q_heads + (qh_base + g);
      const float inv_l = (l_acc[r] > 0.0f) ? (1.0f / l_acc[r]) : 0.0f;
      const float lse =
          (l_acc[r] > 0.0f) ? (m_acc[r] + logf(l_acc[r])) : -INFINITY;
      float v0 = o0[r] * inv_l;
      float v1 = o1[r] * inv_l;
      float v2 = o2[r] * inv_l;
      float v3 = o3[r] * inv_l;
      if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
        onecat::sm70::tq4_d128::fwht128_warp_ortho(v0, v1, v2, v3);
      }
      if (num_splits == 1) {
        const float sink_fac =
            (sinks != nullptr) ? sigmoid_f32(lse - __half2float(sinks[th]))
                               : 1.0f;
        const int64_t row_off = static_cast<int64_t>(th) * 128LL;
        if (gate != nullptr) {
          v0 *= sigmoid_f32(__half2float(gate[row_off + lane + 0])) * sink_fac;
          v1 *= sigmoid_f32(__half2float(gate[row_off + lane + 32])) * sink_fac;
          v2 *= sigmoid_f32(__half2float(gate[row_off + lane + 64])) * sink_fac;
          v3 *= sigmoid_f32(__half2float(gate[row_off + lane + 96])) * sink_fac;
        } else {
          v0 *= sink_fac;
          v1 *= sink_fac;
          v2 *= sink_fac;
          v3 *= sink_fac;
        }
        output[row_off + lane + 0] = __float2half_rn(v0);
        output[row_off + lane + 32] = __float2half_rn(v1);
        output[row_off + lane + 64] = __float2half_rn(v2);
        output[row_off + lane + 96] = __float2half_rn(v3);
      } else {
        const int64_t part_idx = static_cast<int64_t>(th) * num_splits + split;
        o_part[part_idx * 128LL + lane + 0] = v0;
        o_part[part_idx * 128LL + lane + 32] = v1;
        o_part[part_idx * 128LL + lane + 64] = v2;
        o_part[part_idx * 128LL + lane + 96] = v3;
        if (lane == 0) {
          lse_part[part_idx] = lse;
        }
      }
    }
  }
}

template <OnecatKvCodec kCodec>
inline OnecatStatus launch_rel_gqa_tq8_typed(
    const OnecatRelPagedAttnDesc* desc, float* o_part, float* lse_part,
    int32_t block_shift, int32_t num_splits, cudaStream_t cu_stream) {
  const int32_t kv_group = desc->num_q_heads / desc->num_kv_heads;
  const int32_t max_m = desc->max_q_len * kv_group;
  const dim3 grid(static_cast<uint32_t>(desc->num_seqs * desc->num_kv_heads),
                  static_cast<uint32_t>(num_splits));
  const auto* q_h = static_cast<const half*>(desc->q);
  const auto* r_h = static_cast<const half*>(desc->r);
  const auto* rp_h = static_cast<const half*>(desc->rel_logits_proj);
  const auto* g_h = static_cast<const half*>(desc->gate);
  const auto* sk_h = static_cast<const half*>(desc->sinks);
  auto* out_h = static_cast<half*>(desc->output);
  if (max_m <= 24) {
    rel_paged_attn_d128_gqa_tq8_kernel<kCodec, 6>
        <<<grid, kRelThreads, 0, cu_stream>>>(
            q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
            desc->v_scales, desc->block_table, desc->seq_lens,
            desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
            desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
            desc->num_kv_heads, desc->d_rel, desc->rel_extent, desc->block_size,
            block_shift, desc->sliding_window, desc->softmax_scale, num_splits);
  } else {
    rel_paged_attn_d128_gqa_tq8_kernel<kCodec, 8>
        <<<grid, kRelThreads, 0, cu_stream>>>(
            q_h, r_h, rp_h, desc->k_cache, desc->v_cache, desc->k_scales,
            desc->v_scales, desc->block_table, desc->seq_lens,
            desc->query_start_loc, g_h, sk_h, out_h, o_part, lse_part,
            desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
            desc->num_kv_heads, desc->d_rel, desc->rel_extent, desc->block_size,
            block_shift, desc->sliding_window, desc->softmax_scale, num_splits);
  }
  return check_kernel_launch("rel_paged_attn_d128_gqa_tq8_kernel");
}

inline OnecatStatus launch_rel_gqa_tq8(
    const OnecatRelPagedAttnDesc* desc, float* o_part, float* lse_part,
    int32_t block_shift, int32_t num_splits, cudaStream_t cu_stream) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_rel_gqa_tq8_typed<ONECAT_KV_FP16>(
          desc, o_part, lse_part, block_shift, num_splits, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_rel_gqa_tq8_typed<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, o_part, lse_part, block_shift, num_splits, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_rel_gqa_tq8_typed<ONECAT_KV_FP8_E4M3>(
          desc, o_part, lse_part, block_shift, num_splits, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return launch_rel_gqa_tq8_typed<ONECAT_KV_TQ4_NC>(
          desc, o_part, lse_part, block_shift, num_splits, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_rel_paged_attention(gqa_tq8): unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}
