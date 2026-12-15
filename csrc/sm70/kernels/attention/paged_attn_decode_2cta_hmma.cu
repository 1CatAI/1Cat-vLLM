// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: High-Throughput Volta SM70 HMMA884
// RT=4 (BM=32, D=256) Unified 1-CTA/SM Q-in-Regs 2-Stage KV Decode/Verify
// Kernel (FP16 / INT8 / FP8). Zero Torch/Python/getenv. lmem==0, stack==0.

#include <type_traits>

#include "paged_attn_2cta_common.cuh"

namespace {

using namespace onecat::paged_attn_hm_detail;

// Unified RT=4 (BM=32, D=256) Q-in-Registers 2-Stage KV Kernel (1 CTA/SM, 80 sp)
// - 44.7 KiB static SMEM (<= 48 KiB default, 80+ KiB L1 cache).
// - FP16 / INT8 / FP8 all share the 2-barrier 2-stage FP16 SMEM pipeline:
//   ZERO Q SMEM, ZERO Q LDS.128, unpack-once for INT8/FP8, zero inner dequant.
// - Strictly STACK == 0, LOCAL == 0.
template <OnecatKvCodec kCodec, bool kBlk16Aligned>
__global__ __launch_bounds__(256, 1) void
flash_v100_paged_gqa_decode_2cta_rt4_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    const __half* __restrict__ gate, __half* __restrict__ partial_o,
    float* __restrict__ partial_lse, int32_t max_blocks_per_seq,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t block_size_shift, int32_t sliding_window, float softmax_scale,
    bool is_causal, int32_t num_splits) {
  constexpr bool kHasScales = (kCodec != ONECAT_KV_FP16);
  using KvBuf = std::conditional_t<kCodec == ONECAT_KV_FP16, HmFp16KvBuf,
                                   HmByteKvBuf<kCodec>>;
  __shared__ HmRt4QRegSmem smem;
  const int32_t seq_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = seq_kv / num_kv_heads;
  const int32_t kv_head = seq_kv - seq * num_kv_heads;
  const int32_t q_tile_base = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t kv_len = __ldg(seq_lens + seq);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) return;

  int32_t total_kv = 0, active_splits = 0, sp_kv_begin = 0, sp_kv_end = 0,
          q_hi_min = 0;
  hm_compute_split_range(kv_len, q_len, q_tile_base, 32, num_group_queries,
                         gqa_ratio, sliding_window, is_causal, num_splits,
                         split_idx, total_kv, active_splits, sp_kv_begin,
                         sp_kv_end, q_hi_min);
  if (split_idx >= active_splits) {
    if (num_splits == 1 && total_kv == 0) {
      if (tid < 32) {
        const int32_t gq = q_tile_base + tid;
        if (gq < num_group_queries) {
          const int32_t qi = gq / gqa_ratio;
          smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads +
                            kv_head * gqa_ratio + (gq - qi * gqa_ratio);
        } else {
          smem.q_row[tid] = -1;
        }
      }
      __syncthreads();
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t idx = tid; idx < 32 * 32; idx += 256) {
        const int64_t qr = smem.q_row[idx >> 5];
        if (qr >= 0) hm_store_u4_safe(output + qr * 256 + ((idx & 31) << 3), z4);
      }
    }
    return;
  }

  const int32_t prefix_len = kv_len - q_len;
  if (tid < 32) {
    const int32_t gq = q_tile_base + tid;
    smem.row_max[tid] = -FLT_MAX;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t q_pos = prefix_len + qi;
      smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads +
                        kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      smem.q_lo[tid] =
          (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
      smem.q_hi[tid] =
          is_causal ? min(kv_len, q_pos + 1)
                    : ((sliding_window > 0) ? min(kv_len, q_pos + sliding_window)
                                            : kv_len);
    } else {
      smem.q_row[tid] = -1;
      smem.q_lo[tid] = 0;
      smem.q_hi[tid] = 0;
    }
  }
  __syncthreads();

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;
  const int32_t qp = (lane >> 2) & 3;
  const int32_t a_row = ((lane & 16) ? 4 : 0) + (lane & 3);
  const int32_t c0 = qp * 8 + (lane & 2);
  const int32_t ld_tok = tid >> 3;
  const int32_t ld_sub = tid & 7;
  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  const int32_t rg = warp >> 2;
  const int32_t nh = (warp >> 1) & 1;
  const int32_t dw = warp & 1;
  const int32_t d_bit = qp >> 1;
  const int64_t qr0_idx = smem.q_row[rg * 16 + a_row];
  const int64_t qr1_idx = smem.q_row[rg * 16 + 8 + a_row];
  const int32_t c8_base = dw * 16 + d_bit;
  auto ldq = [&](int64_t qr_i, int32_t st) -> uint4 {
    return (qr_i >= 0)
               ? hm_load_u4_safe(q + qr_i * 256 + ((c8_base + (st << 1)) << 3))
               : make_uint4(0u, 0u, 0u, 0u);
  };
  const uint4 qr0_0 = ldq(qr0_idx, 0), qr0_1 = ldq(qr0_idx, 1);
  const uint4 qr0_2 = ldq(qr0_idx, 2), qr0_3 = ldq(qr0_idx, 3);
  const uint4 qr0_4 = ldq(qr0_idx, 4), qr0_5 = ldq(qr0_idx, 5);
  const uint4 qr0_6 = ldq(qr0_idx, 6), qr0_7 = ldq(qr0_idx, 7);
  const uint4 qr1_0 = ldq(qr1_idx, 0), qr1_1 = ldq(qr1_idx, 1);
  const uint4 qr1_2 = ldq(qr1_idx, 2), qr1_3 = ldq(qr1_idx, 3);
  const uint4 qr1_4 = ldq(qr1_idx, 4), qr1_5 = ldq(qr1_idx, 5);
  const uint4 qr1_6 = ldq(qr1_idx, 6), qr1_7 = ldq(qr1_idx, 7);

  float r_max = -FLT_MAX, r_sum = 0.0f;
  MmaTile8x32 o0, o1, o2, o3;
  o0.zero();
  o1.zero();
  o2.zero();
  o3.zero();

  auto reduce2_store = [&](MmaTile8x32& s, int32_t rt) {
    s.v0 += __shfl_xor_sync(0xFFFFFFFFu, s.v0, 8);
    s.v1 += __shfl_xor_sync(0xFFFFFFFFu, s.v1, 8);
    s.v2 += __shfl_xor_sync(0xFFFFFFFFu, s.v2, 8);
    s.v3 += __shfl_xor_sync(0xFFFFFFFFu, s.v3, 8);
    s.v4 += __shfl_xor_sync(0xFFFFFFFFu, s.v4, 8);
    s.v5 += __shfl_xor_sync(0xFFFFFFFFu, s.v5, 8);
    s.v6 += __shfl_xor_sync(0xFFFFFFFFu, s.v6, 8);
    s.v7 += __shfl_xor_sync(0xFFFFFFFFu, s.v7, 8);
    if ((lane & 8) == 0) {
      const int32_t n_grp = (nh << 1) | ((lane >> 2) & 1);
      const int32_t t8 = ((lane & 16) >> 2) | (lane & 3);
      const int32_t base =
          (((dw * 4 + rt) * 4 + n_grp) << 6) + ((t8 ^ hm_sc_sw_t8(n_grp)) << 2);
      *reinterpret_cast<float4*>(&smem.u.loop.scores[base]) =
          make_float4(s.v0, s.v1, s.v4, s.v5);
      *reinterpret_cast<float4*>(&smem.u.loop.scores[base + 32]) =
          make_float4(s.v2, s.v3, s.v6, s.v7);
    }
  };

  auto run_qkt = [&]() {
    const int32_t btok = (nh << 4) + ((qp & 1) << 3) + a_row;
    const uint2* k_row_u2 =
        reinterpret_cast<const uint2*>(smem.u.loop.kv) + (btok << 6);
    const int32_t k_sw_lo = hm_kv32_f16_sw_c4(btok);
    const int32_t k_sw_hi = k_sw_lo ^ 2;
    MmaTile8x32 s0, s1;
    s0.zero();
    s1.zero();
    auto step_reg = [&](int32_t st, int32_t k_sw, uint4 qa0, uint4 qa1) {
      const int32_t c8 = c8_base + (st << 1);
      const uint2 kb0 = k_row_u2[(c8 << 1) ^ k_sw];
      s0.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
      s1.mma_rc(qa1.x, qa1.y, kb0.x, kb0.y);
      const uint2 kb1 = k_row_u2[((c8 << 1) | 1) ^ k_sw];
      s0.mma_rc(qa0.z, qa0.w, kb1.x, kb1.y);
      s1.mma_rc(qa1.z, qa1.w, kb1.x, kb1.y);
    };
    step_reg(0, k_sw_lo, qr0_0, qr1_0);
    step_reg(1, k_sw_lo, qr0_1, qr1_1);
    step_reg(2, k_sw_lo, qr0_2, qr1_2);
    step_reg(3, k_sw_lo, qr0_3, qr1_3);
    step_reg(4, k_sw_hi, qr0_4, qr1_4);
    step_reg(5, k_sw_hi, qr0_5, qr1_5);
    step_reg(6, k_sw_hi, qr0_6, qr1_6);
    step_reg(7, k_sw_hi, qr0_7, qr1_7);
    reduce2_store(s0, rg * 2 + 0);
    reduce2_store(s1, rg * 2 + 1);
  };

  auto run_softmax = [&](int32_t kv_tile, int32_t cur) {
    const int32_t sm_row = (warp << 2) | (lane >> 3);
    const int32_t sm_sub = lane & 7;
    const int32_t sm_rt = warp >> 1;
    const int32_t sm_ngrp = sm_sub >> 1;
    const int32_t sm_cbit1 = (sm_sub & 1) << 1;
    const int32_t sm_c0 = (sm_ngrp << 3) | sm_cbit1;
    const int32_t sm_sr = (sm_row >> 1) & 1;
    const int32_t sm_t8 = (sm_row & 4) | sm_cbit1 | (sm_row & 1);
    const int32_t off = ((sm_rt * 4 + sm_ngrp) << 6) + (sm_sr << 5) +
                        ((sm_t8 ^ hm_sc_sw_t8(sm_ngrp)) << 2);
    float4 d4 = *reinterpret_cast<const float4*>(&smem.u.loop.scores[off]);
    const float4 d4b =
        *reinterpret_cast<const float4*>(&smem.u.loop.scores[1024 + off]);
    d4.x += d4b.x;
    d4.y += d4b.y;
    d4.z += d4b.z;
    d4.w += d4b.w;
    const float4 ks =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.k_scales[cur])[sm_sub]
            : make_float4(scale_log2, scale_log2, scale_log2, scale_log2);
    const float4 vs =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.v_scales[cur])[sm_sub]
            : ks;
    const bool tile_interior = (kBlk16Aligned || sliding_window <= 0) &&
                               (smem.tile_ok[cur] != 0u) &&
                               (kv_tile + 32 <= q_hi_min);
    const bool nz = hm_softmax_4rows<kBlk16Aligned, kHasScales>(
        d4, ks, vs, tile_interior, smem.q_row[sm_row] >= 0, kv_tile, sm_c0,
        smem.q_lo[sm_row], smem.q_hi[sm_row], smem.valid[cur], sm_sub, r_max,
        r_sum, smem.u.loop.p + sm_row * 32 + ((sm_sub ^ (sm_row & 6)) << 2),
        &smem.row_scale[sm_row]);
    if (lane == 0) smem.p_nz_w[warp] = nz ? 1u : 0u;
  };

  auto run_pv = [&]() {
    auto rescale = [&](MmaTile8x32& o, int32_t rt) {
      const int32_t r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
      const float s0 = smem.row_scale[r0], s1 = smem.row_scale[r0 + 2];
      if (s0 != 1.0f || s1 != 1.0f) o.scale_rows(s0, s1);
    };
    rescale(o0, 0);
    rescale(o1, 1);
    rescale(o2, 2);
    rescale(o3, 3);
    if (*reinterpret_cast<const uint64_t*>(smem.p_nz_w) == 0ULL) return;
    const int32_t v_bk = lane & 3;
    const __half* p_base = smem.u.loop.p + a_row * 32;
    const uint2* v_u2 =
        reinterpret_cast<const uint2*>(smem.u.loop.kv) + (1 << 11);
    const int32_t c4_sw = ((warp << 3) | (qp << 1) | ((lane >> 4) & 1)) ^
                          (((warp >> 1) & 1) << 1);
#pragma unroll 4
    for (int32_t g2 = 0; g2 < 4; ++g2) {
      const int32_t tok0 = (g2 << 3) | v_bk;
      const int32_t tok1 = tok0 + 4;
      const uint2 vh0 = v_u2[(tok0 << 6) | (c4_sw ^ hm_kv32_f16_sw_c4(tok0))];
      const uint2 vh1 = v_u2[(tok1 << 6) | (c4_sw ^ hm_kv32_f16_sw_c4(tok1))];
      const int32_t poff = (g2 ^ ((a_row >> 1) & 3)) << 3;
      const uint4 pa0 = *reinterpret_cast<const uint4*>(p_base + 0 * 256 + poff);
      const uint4 pa1 = *reinterpret_cast<const uint4*>(p_base + 1 * 256 + poff);
      o0.mma_rr(pa0.x, pa0.y, vh0.x, vh0.y);
      o1.mma_rr(pa1.x, pa1.y, vh0.x, vh0.y);
      o0.mma_rr(pa0.z, pa0.w, vh1.x, vh1.y);
      o1.mma_rr(pa1.z, pa1.w, vh1.x, vh1.y);
      const uint4 pa2 = *reinterpret_cast<const uint4*>(p_base + 2 * 256 + poff);
      const uint4 pa3 = *reinterpret_cast<const uint4*>(p_base + 3 * 256 + poff);
      o2.mma_rr(pa2.x, pa2.y, vh0.x, vh0.y);
      o3.mma_rr(pa3.x, pa3.y, vh0.x, vh0.y);
      o2.mma_rr(pa2.z, pa2.w, vh1.x, vh1.y);
      o3.mma_rr(pa3.z, pa3.w, vh1.x, vh1.y);
    }
  };

  if (sp_kv_begin < sp_kv_end) {
    KvBuf v_buf, nk_buf;
    {
      bool v0 = false;
      int64_t sh0 = 0;
      float ks0 = 0.0f, vs0 = 0.0f;
      bool def0 = false;
      hm_resolve_tile_issue<kCodec, kBlk16Aligned>(
          smem, seq_blocks, k_scales, v_scales, max_blocks_per_seq,
          num_kv_heads, kv_head, block_size, block_size_shift, softmax_scale,
          sp_kv_end, tid, lane, sp_kv_begin, 0, false, v0, sh0, ks0, vs0, def0);
      KvBuf k0_buf;
      k0_buf.load(k_cache, sh0 << 8, ld_sub, v0);
      v_buf.load(v_cache, sh0 << 8, ld_sub, v0);
      k0_buf.unpack_f16(smem.u.loop.kv, 0, ld_tok, ld_sub);
      hm_commit_scales<kCodec, kBlk16Aligned>(smem, softmax_scale, tid, 0, ks0,
                                              vs0, def0);
    }
    __syncthreads();
    float ks1 = 0.0f, vs1 = 0.0f;
    bool def1 = false;
    if (sp_kv_begin + 32 < sp_kv_end) {
      bool v1 = false;
      int64_t sh1 = 0;
      hm_resolve_tile_issue<kCodec, kBlk16Aligned>(
          smem, seq_blocks, k_scales, v_scales, max_blocks_per_seq,
          num_kv_heads, kv_head, block_size, block_size_shift, softmax_scale,
          sp_kv_end, tid, lane, sp_kv_begin + 32, 1, true, v1, sh1, ks1, vs1,
          def1);
      nk_buf.load(k_cache, sh1 << 8, ld_sub, v1);
    }
    run_qkt();
    if (sp_kv_begin + 32 < sp_kv_end) {
      hm_commit_scales<kCodec, kBlk16Aligned>(smem, softmax_scale, tid, 1, ks1,
                                              vs1, def1);
    }
    __syncthreads();

    int32_t cur = 0;
    for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += 32) {
      const int32_t next_tile = kv_tile + 32;
      const int32_t nxt = cur ^ 1;
      v_buf.unpack_f16(smem.u.loop.kv, 1, ld_tok, ld_sub);
      if (next_tile < sp_kv_end) {
        nk_buf.unpack_f16(smem.u.loop.kv, 0, ld_tok, ld_sub);
        v_buf.load(v_cache, smem.next_sh[ld_tok] << 8, ld_sub,
                   smem.valid[nxt][ld_tok] != 0u);
      }
      run_softmax(kv_tile, cur);
      __syncthreads();

      float ks2 = 0.0f, vs2 = 0.0f;
      bool def2 = false;
      if (next_tile + 32 < sp_kv_end) {
        bool v2 = false;
        int64_t sh2 = 0;
        hm_resolve_tile_issue<kCodec, kBlk16Aligned>(
            smem, seq_blocks, k_scales, v_scales, max_blocks_per_seq,
            num_kv_heads, kv_head, block_size, block_size_shift, softmax_scale,
            sp_kv_end, tid, lane, next_tile + 32, cur, true, v2, sh2, ks2, vs2,
            def2);
        nk_buf.load(k_cache, sh2 << 8, ld_sub, v2);
      }
      run_pv();
      if (next_tile < sp_kv_end) {
        run_qkt();
        if (next_tile + 32 < sp_kv_end) {
          hm_commit_scales<kCodec, kBlk16Aligned>(smem, softmax_scale, tid, cur,
                                                  ks2, vs2, def2);
        }
        __syncthreads();
        cur = nxt;
      }
    }
  }

  if ((lane & 7) == 0) {
    const int32_t sm_row = (warp << 2) | (lane >> 3);
    smem.row_max[sm_row] = r_max;
    smem.row_sum[sm_row] = r_sum;
  }
  __syncthreads();

  constexpr float kVDiv =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const int32_t d_col = warp * 32 + c0;
  auto store_rt = [&](const MmaTile8x32& o_rt, int32_t rt) {
    const int32_t r_e = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int32_t r_o = r_e + 2;
    const float l_e = smem.row_sum[r_e], l_o = smem.row_sum[r_o];
    const float inv_e = (l_e > 0.0f) ? (1.0f / (l_e * kVDiv)) : 0.0f;
    const float inv_o = (l_o > 0.0f) ? (1.0f / (l_o * kVDiv)) : 0.0f;
    o_rt.store_half_smem(smem.u.out_buf, 256, r_e, r_o, d_col, inv_e, inv_o);
  };
  store_rt(o0, 0);
  store_rt(o1, 1);
  store_rt(o2, 2);
  store_rt(o3, 3);
  if (num_splits > 1 && tid < 32) {
    const int64_t qr = smem.q_row[tid];
    if (qr >= 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      const float l = smem.row_sum[tid], m = smem.row_max[tid];
      partial_lse[qr * num_splits + split_idx] =
          (l > 0.0f) ? ((m + __log2f(l)) * kLn2) : -FLT_MAX;
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < 32 * 32; idx += 256) {
    const int32_t r = idx >> 5, c8 = idx & 31;
    const int64_t qr = smem.q_row[r];
    if (qr >= 0) {
      __half* dst =
          (num_splits == 1)
              ? (output + qr * 256 + (c8 << 3))
              : (partial_o + (qr * num_splits + split_idx) * 256 + (c8 << 3));
      uint4 val = *reinterpret_cast<const uint4*>(smem.u.out_buf + r * 256 +
                                                  (c8 << 3));
      if (num_splits == 1 && gate != nullptr) {
        val = hm_apply_gate_u4(val, gate + qr * 256 + (c8 << 3));
      }
      hm_store_u4_safe(dst, val);
    }
  }
}

}  // namespace

namespace onecat::paged_attn_detail {

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta_rt4(
    const OnecatPagedAttnDesc* desc, const __half* gate, __half* partial_o,
    float* partial_lse, dim3 grid, int32_t block_size_shift, int32_t num_splits,
    cudaStream_t cu_stream) {
  const bool blk16_aligned =
      (desc->block_size == 16 && desc->sliding_window <= 0);
  auto launch_rt4 = [&](auto blk16_tag) {
    constexpr bool kBlk16 = decltype(blk16_tag)::value;
    flash_v100_paged_gqa_decode_2cta_rt4_kernel<kCodec, kBlk16>
        <<<grid, 256, 0, cu_stream>>>(
            static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
            static_cast<const float*>(desc->k_scales),
            static_cast<const float*>(desc->v_scales), desc->block_table,
            desc->seq_lens, desc->query_start_loc,
            static_cast<__half*>(desc->output), gate, partial_o, partial_lse,
            desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
            desc->block_size, block_size_shift, desc->sliding_window,
            desc->softmax_scale, desc->is_causal, num_splits);
  };
  if (blk16_aligned) launch_rt4(std::true_type{});
  else launch_rt4(std::false_type{});
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(gqa_decode_2cta_rt4)");
}

template OnecatStatus launch_paged_gqa_decode_2cta_rt4<ONECAT_KV_FP16>(
    const OnecatPagedAttnDesc*, const __half*, __half*, float*, dim3, int32_t,
    int32_t, cudaStream_t);
template OnecatStatus
launch_paged_gqa_decode_2cta_rt4<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
    const OnecatPagedAttnDesc*, const __half*, __half*, float*, dim3, int32_t,
    int32_t, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode_2cta_rt4<ONECAT_KV_FP8_E4M3>(
    const OnecatPagedAttnDesc*, const __half*, __half*, float*, dim3, int32_t,
    int32_t, cudaStream_t);

}  // namespace onecat::paged_attn_detail
