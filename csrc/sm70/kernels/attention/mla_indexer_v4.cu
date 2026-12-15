// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: DCP-Sharded INT8 HMMA884 MLA Indexer,
// Two-Stage Candidate Block Pruning (2048x8), Local 2-Pass FP16 Radix Top-K,
// and Exact Global Top-K Merge (SM70 Volta AOT).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"
#include <atomic>

namespace {

__host__ __device__ __forceinline__ int32_t idx_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

__device__ __forceinline__ int32_t idx_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (vb == virtual_dummy_block) return phys_dummy_block;
  if (dcp_mask == 0) return vb;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

__device__ __forceinline__ uint4 idx_dequant_i8x8_to_h2x4(uint2 raw8,
                                                          float scale) {
  const int32_t w0 = static_cast<int32_t>(raw8.x), w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w0 & 0xFF)) * scale,
                                     static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFF)) * scale);
  const half2 h1 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)) * scale,
                                     static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)) * scale);
  const half2 h2 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w1 & 0xFF)) * scale,
                                     static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFF)) * scale);
  const half2 h3 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)) * scale,
                                     static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)) * scale);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ uint32_t idx_half_to_ordered_u16(__half h) {
  const uint32_t bits = static_cast<uint32_t>(__half_as_ushort(h));
  if ((bits & 0x7FFFu) > 0x7C00u) return 0u;
  const uint32_t mask = (bits & 0x8000u) ? 0xFFFFu : 0x8000u;
  return (bits ^ mask) & 0xFFFFu;
}

__device__ __forceinline__ __half idx_neg_inf_half() {
  return __ushort_as_half(0xFC00u);
}

#define MLA_IDX4_MMA_8N8K4(C, A0, A1, B0, B1)                       \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// ============================================================================
// 1. Per-Sequence DCP Logical Block Compaction (Deterministic Ascending Order)
// ============================================================================

__global__ __launch_bounds__(256, 4) void mla_dcp_compact_blocks_kernel(
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_owned_lb, int32_t* __restrict__ out_owned_counts,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t scan_blocks,
    int32_t max_owned_blocks, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_total;

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t* seq_bt =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  int32_t* dst_lb = out_owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;

  if (tid == 0) s_total = 0;
  __syncthreads();

  for (int32_t base = 0; base < scan_blocks; base += 256) {
    if (__ldg(seq_bt + base) < 0) break;
    const int32_t lb = base + tid;
    bool take = false;
    if (lb < scan_blocks) {
      const int32_t vb = __ldg(seq_bt + lb);
      take = (vb >= 0 && vb != virtual_dummy_block) &&
             (idx_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                   virtual_dummy_block, phys_dummy_block) >= 0);
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();

    int32_t base_out = s_total;
    if (tid == 0) {
      int32_t acc = 0;
      for (int w = 0; w < 8; ++w) {
        const int32_t c = s_warp_cnt[w];
        s_warp_cnt[w] = acc;
        acc += c;
      }
      s_total = base_out + acc;
    }
    __syncthreads();

    if (take) {
      const int32_t pos = base_out + s_warp_cnt[warp] + lane_off;
      if (pos < max_owned_blocks) {
        dst_lb[pos] = lb;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    out_owned_counts[seq] = min(s_total, max_owned_blocks);
  }
}

// ============================================================================
// 2. Mode A: Volta HMMA884 INT8 Full Local DCP Indexer Scorer (H=32 or H=8)
//    Optionally emits 8-token candidate block maxima for candidate pruning!
// ============================================================================

template <int kH, bool EmitBlkMax>
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_a_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, __half* __restrict__ out_scores,
    __half* __restrict__ out_blk_max, int32_t num_rows, int32_t page_size_comp,
    int32_t max_blocks_per_seq, int32_t max_owned_blocks, int32_t ratio,
    int32_t score_stride, int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout) {
  static_assert(kH == 32 || kH == 8, "kH must be 32 or 8");
  constexpr int kD = 128, kKTile = 128, kLD = kD + 8, kTTile = 64;
  constexpr int kHeadGroups = kH / 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ union {
    alignas(16) __half qs[2][kH][64];
    float wscores[2][kHeadGroups][kKTile];
  } s_u;
  __shared__ int32_t s_gcol[kKTile];

  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col0 >= score_stride) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int q_swz = (q_row & 7) << 3;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;

  const bool is_ag = (q_is_ag_layout != 0 && dcp_size > 1);
  const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
  const int64_t q_tok_stride = static_cast<int64_t>(is_ag ? local_h : kH) * kD;
  const int64_t w_tok_stride = static_cast<int64_t>(is_ag ? local_h : kH);
  // Coalesced 128B L2-line loader geometry for qs[2][kH][64]: 8 threads per head.
  const int q_ld_h = tid >> 3, q_ld_c = (tid & 7) << 3;
  const int q_ld_swz = q_ld_c ^ ((q_ld_h & 7) << 3);
  int64_t q_ld_base = 0;
  if (q_ld_h < kH) {
    if (is_ag) {
      const int rg = q_ld_h / local_h, lh = q_ld_h - rg * local_h;
      q_ld_base = (static_cast<int64_t>(rg) * num_rows * local_h + lh) * kD + q_ld_c;
    } else {
      q_ld_base = static_cast<int64_t>(q_ld_h) * kD + q_ld_c;
    }
  }
  int64_t w0_base = 0, w2_base = 0;
  if (wm < kHeadGroups) {
    if (is_ag) {
      const int h0 = wm * 8 + row_a, h2 = h0 + 2;
      const int rg0 = h0 / local_h, rg2 = h2 / local_h;
      w0_base = static_cast<int64_t>(rg0) * num_rows * local_h + (h0 - rg0 * local_h);
      w2_base = static_cast<int64_t>(rg2) * num_rows * local_h + (h2 - rg2 * local_h);
    } else {
      w0_base = wm * 8 + row_a;
      w2_base = w0_base + 2;
    }
  }
  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;
  const __half neg_inf = idx_neg_inf_half();

  int32_t loaded_seq = -2;
  int32_t loaded_valid_cols = 0;

  auto reduce_half = [&](int slot, int col_off, float w0, float w2,
                         const float c[8]) {
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
    if ((lane & 17) == 0) {
      s_u.wscores[slot][wm][col_off + j0 + 0] = s0;
      s_u.wscores[slot][wm][col_off + j0 + 1] = s1;
      s_u.wscores[slot][wm][col_off + j0 + 4] = s4;
      s_u.wscores[slot][wm][col_off + j0 + 5] = s5;
    }
  };
  auto reduce_and_store_pair = [&](int slot, int32_t tok_i,
                                   const float c_lo[8], const float c_hi[8]) {
    const float w0 = __ldg(q_weights_fp32 + w0_base + tok_i * w_tok_stride);
    const float w2 = __ldg(q_weights_fp32 + w2_base + tok_i * w_tok_stride);
    reduce_half(slot, 0, w0, w2, c_lo);
    reduce_half(slot, 64, w0, w2, c_hi);
  };

  auto emit_score_elem = [&](int slot, int32_t tok_i, int j, int32_t vis_i) {
    const int32_t gcol = s_gcol[j];
    const bool ok = (j < loaded_valid_cols) && (gcol >= 0) && (gcol < vis_i);
    float tot = -INFINITY;
    if (ok) {
      tot = s_u.wscores[slot][0][j];
      if constexpr (kHeadGroups == 4) {
        tot += s_u.wscores[slot][1][j] + s_u.wscores[slot][2][j] +
               s_u.wscores[slot][3][j];
      }
    }
    const __half hv = ok ? __float2half_rn(tot) : neg_inf;
    if ((col0 + j) < score_stride) {
      out_scores[static_cast<int64_t>(tok_i) * score_stride + col0 + j] = hv;
    }
    if constexpr (EmitBlkMax) {
      float bm = ok ? __half2float(hv) : -INFINITY;
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
      if ((j & 7) == 0) {
        const int32_t b_idx = (col0 >> 3) + (j >> 3);
        if (b_idx < (score_stride >> 3)) {
          out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + b_idx] =
              isfinite(bm) ? __float2half_rn(bm) : neg_inf;
        }
      }
    }
  };

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * kTTile;
  for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * kTTile;
       t_beg < num_rows; t_beg += t_stride) {
    const int32_t t_end = min(num_rows, t_beg + kTTile);
    for (int32_t tok = t_beg; tok < t_end;) {
      const int32_t cur_seq = __ldg(token_to_seq + tok);
      if (cur_seq != loaded_seq) {
        const int32_t ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
        const int32_t total_local = min(ocnt * page_size_comp, score_stride);
        const int32_t next_valid = max(0, min(kKTile, total_local - col0));
        if (next_valid <= 0) {
          loaded_seq = cur_seq;
          loaded_valid_cols = 0;
          do {
            ++tok;
          } while (tok < t_end && __ldg(token_to_seq + tok) == cur_seq);
          continue;
        }
        __syncthreads();
        loaded_valid_cols = next_valid;
        if (tid < kKTile) {
          int32_t gcol = -1;
          if (cur_seq >= 0 && tid < loaded_valid_cols) {
            const int32_t lc = col0 + tid;
            const int32_t loc_blk =
                (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
            const int32_t off =
                (p_shift >= 0) ? (lc & p_mask) : (lc - loc_blk * page_size_comp);
            const int32_t lb = __ldg(
                owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks +
                loc_blk);
            gcol = lb * page_size_comp + off;
          }
          s_gcol[tid] = gcol;
        }
        __syncthreads();
        if (loaded_valid_cols > 0 && cur_seq >= 0) {
          const int32_t* seq_bt =
              block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
          for (int i = tid; i < kKTile * (kD / 8); i += 256) {
            const int j = i >> 4, c = (i & 15) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < loaded_valid_cols) {
              const int32_t gcol = s_gcol[j];
              if (gcol >= 0) {
                const int32_t lb =
                    (p_shift >= 0) ? (gcol >> p_shift) : (gcol / page_size_comp);
                const int32_t off =
                    (p_shift >= 0) ? (gcol & p_mask) : (gcol - lb * page_size_comp);
                const int32_t pb = idx_dcp_filter_block(
                    __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
                    virtual_dummy_block, phys_dummy_block);
                if (pb >= 0) {
                  const int64_t row_idx =
                      static_cast<int64_t>(pb) * page_size_comp + off;
                  const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
                      k_idx_cache_i8 + row_idx * kD + c));
                  const float sc =
                      __ldg(k_idx_scales_fp32 + row_idx * 2 + (c >> 6));
                  v = idx_dequant_i8x8_to_h2x4(raw8, sc);
                }
              }
            }
            *reinterpret_cast<uint4*>(&ks[j][c]) = v;
          }
        }
        loaded_seq = cur_seq;
        __syncthreads();
      }

      if (loaded_valid_cols <= 0) {
        ++tok;
        continue;
      }

      const int32_t first_gcol = s_gcol[0];
      const int32_t pos0 = __ldg(positions + tok);
      const int32_t vis0 = (cur_seq >= 0 && pos0 >= 0) ? ((pos0 + 1) / ratio) : 0;
      if (first_gcol < 0 || first_gcol >= vis0) {
        if (tid < kKTile && (col0 + tid) < score_stride) {
          out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] =
              neg_inf;
        }
        if constexpr (EmitBlkMax) {
          if (tid < (kKTile >> 3) && ((col0 >> 3) + tid) < (score_stride >> 3)) {
            out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) +
                        (col0 >> 3) + tid] = neg_inf;
          }
        }
        ++tok;
        continue;
      }

      int32_t vis1 = 0;
      int nt = 1;
      if ((tok + 1) < t_end && __ldg(token_to_seq + tok + 1) == cur_seq) {
        const int32_t pn = __ldg(positions + tok + 1);
        const int32_t vn = (pn >= 0) ? ((pn + 1) / ratio) : 0;
        if (first_gcol < vn) {
          vis1 = vn;
          nt = 2;
        }
      }

      if (nt == 2) {
        const __half* ql0 = q_idx_fp16 + q_ld_base + tok * q_tok_stride;
        const __half* ql1 = ql0 + q_tok_stride;
        if (q_ld_h < kH) {
          *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) = __ldg(reinterpret_cast<const uint4*>(ql0));
          *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) = __ldg(reinterpret_cast<const uint4*>(ql1));
        }
        __syncthreads();
        uint4 qn0 = make_uint4(0u, 0u, 0u, 0u), qn1 = make_uint4(0u, 0u, 0u, 0u);
        if (q_ld_h < kH) {
          qn0 = __ldg(reinterpret_cast<const uint4*>(ql0 + 64));
          qn1 = __ldg(reinterpret_cast<const uint4*>(ql1 + 64));
        }
        float c00[8] = {}, c01[8] = {}, c10[8] = {}, c11[8] = {};
        if (wm < kHeadGroups) {
#pragma unroll
          for (int k = 0; k < 64; k += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_u.qs[0][q_row][k ^ q_swz]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&s_u.qs[1][q_row][k ^ q_swz]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&ks[b_row][k]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&ks[b_row + 64][k]);
            MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c10, a1.x, a1.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c11, a1.x, a1.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
            MLA_IDX4_MMA_8N8K4(c10, a1.z, a1.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c11, a1.z, a1.w, b1.z, b1.w);
          }
        }
        __syncthreads();
        if (q_ld_h < kH) {
          *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) = qn0;
          *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) = qn1;
        }
        __syncthreads();
        if (wm < kHeadGroups) {
#pragma unroll
          for (int k = 0; k < 64; k += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_u.qs[0][q_row][k ^ q_swz]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&s_u.qs[1][q_row][k ^ q_swz]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&ks[b_row][64 + k]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&ks[b_row + 64][64 + k]);
            MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c10, a1.x, a1.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c11, a1.x, a1.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
            MLA_IDX4_MMA_8N8K4(c10, a1.z, a1.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c11, a1.z, a1.w, b1.z, b1.w);
          }
        }
        __syncthreads();
        if (wm < kHeadGroups) {
          reduce_and_store_pair(0, tok + 0, c00, c01);
          reduce_and_store_pair(1, tok + 1, c10, c11);
        }
        __syncthreads();
        const int ti = tid >> 7, j = tid & 127;
        emit_score_elem(ti, tok + ti, j, (ti == 0) ? vis0 : vis1);
        __syncthreads();
        tok += 2;
      } else {
        const __half* ql0 = q_idx_fp16 + q_ld_base + tok * q_tok_stride;
        if (q_ld_h < kH) {
          *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) = __ldg(reinterpret_cast<const uint4*>(ql0));
          *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) = __ldg(reinterpret_cast<const uint4*>(ql0 + 64));
        }
        __syncthreads();
        float c00[8] = {}, c01[8] = {};
        if (wm < kHeadGroups) {
#pragma unroll
          for (int k = 0; k < 64; k += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_u.qs[0][q_row][k ^ q_swz]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&ks[b_row][k]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&ks[b_row + 64][k]);
            MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
          }
#pragma unroll
          for (int k = 0; k < 64; k += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_u.qs[1][q_row][k ^ q_swz]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&ks[b_row][64 + k]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&ks[b_row + 64][64 + k]);
            MLA_IDX4_MMA_8N8K4(c00, a0.x, a0.y, b0.x, b0.y); MLA_IDX4_MMA_8N8K4(c01, a0.x, a0.y, b1.x, b1.y);
            MLA_IDX4_MMA_8N8K4(c00, a0.z, a0.w, b0.z, b0.w); MLA_IDX4_MMA_8N8K4(c01, a0.z, a0.w, b1.z, b1.w);
          }
        }
        __syncthreads();
        if (wm < kHeadGroups) reduce_and_store_pair(0, tok, c00, c01);
        __syncthreads();
        if (tid < kKTile) emit_score_elem(0, tok, tid, vis0);
        __syncthreads();
        tok += 1;
      }
    }
  }
}

// ============================================================================
// 3. Mode B: Compacted Multi-Block Candidate HMMA884 INT8 Indexer Scorer
//    Compacts ONLY DCP-owned candidate blocks into 100% dense 64-key tiles:
//    ~32x fewer CTAs, ~32x less Q traffic, ~4x fewer HMMA & INT8 dequant ops!
// ============================================================================

template <int kH>
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_b_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks, __half* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t ratio, int32_t score_stride, int32_t num_cand_blocks,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_is_ag_layout) {
  static_assert(kH == 32 || kH == 8, "kH must be 32 or 8");
  constexpr int kD = 128, kKTile = 64, kLD = kD + 8, kHeadGroups = kH / 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ float s_wscores[kHeadGroups][kKTile];
  __shared__ int32_t s_own_bi[256];
  __shared__ int32_t s_own_cb[256];
  __shared__ int32_t s_own_pb[256];
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_n_owned;

  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_rows) return;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t cb_beg = (bx * num_cand_blocks) / gx;
  const int32_t cb_end = ((bx + 1) * num_cand_blocks) / gx;
  if (cb_beg >= cb_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const __half neg_inf = idx_neg_inf_half();
  const uint4 neg_inf_u4 =
      make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);

  // 1. Bulk neg_inf fill for this CTA's candidate-block slice (1 uint4/thread).
  __half* out_row = out_scores + static_cast<int64_t>(tok) * score_stride;
  const bool row_a16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
  for (int32_t bi = cb_beg + tid; bi < cb_end; bi += 256) {
    const int32_t c0 = bi * 8;
    if (row_a16 && c0 + 8 <= score_stride) {
      *reinterpret_cast<uint4*>(out_row + c0) = neg_inf_u4;
    } else {
      for (int k = 0; k < 8 && c0 + k < score_stride; ++k) {
        out_row[c0 + k] = neg_inf;
      }
    }
  }

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
  if (seq < 0 || vis <= 0) return;

  const int32_t* seq_bt =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t* row_cand =
      cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;
  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;

  const int wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;

  const bool is_ag = (q_is_ag_layout != 0 && dcp_size > 1);
  const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
  const __half* q_ptr = nullptr;
  float w0_val = 0.0f, w2_val = 0.0f;
  if (wm < kHeadGroups) {
    if (is_ag) {
      const int rg = q_row / local_h, lh = q_row - rg * local_h;
      q_ptr = q_idx_fp16 +
              ((static_cast<int64_t>(rg) * num_rows + tok) * local_h + lh) * kD;
      const int h0 = wm * 8 + row_a, h2 = h0 + 2;
      const int rg0 = h0 / local_h, rg2 = h2 / local_h;
      w0_val = __ldg(q_weights_fp32 +
                     (static_cast<int64_t>(rg0) * num_rows + tok) * local_h +
                     (h0 - rg0 * local_h));
      w2_val = __ldg(q_weights_fp32 +
                     (static_cast<int64_t>(rg2) * num_rows + tok) * local_h +
                     (h2 - rg2 * local_h));
    } else {
      q_ptr = q_idx_fp16 + (static_cast<int64_t>(tok) * kH + q_row) * kD;
      w0_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                     wm * 8 + row_a);
      w2_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                     wm * 8 + row_a + 2);
    }
  }

  // Preload this lane's entire Q row (128 halfs = 16 uint4s) ONCE into registers:
  // ZERO global/L1 Q loads inside the dense tile loop!
  uint4 q_reg[16];
  if (wm < kHeadGroups) {
#pragma unroll
    for (int qi = 0; qi < 16; ++qi) {
      q_reg[qi] = __ldg(reinterpret_cast<const uint4*>(q_ptr) + qi);
    }
  }

  for (int32_t c_base = cb_beg; c_base < cb_end; c_base += 256) {
    // 2. Compact DCP-owned candidate blocks in [c_base, min(cb_end, c_base+256)).
    const int32_t bi = c_base + tid;
    int32_t cb = -1, pb = -1;
    if (bi < cb_end) {
      cb = __ldg(row_cand + bi);
      if (cb >= 0 && cb * 8 < vis) {
        const int32_t lb =
            (p_shift >= 0) ? ((cb * 8) >> p_shift) : ((cb * 8) / page_size_comp);
        if (lb >= 0 && lb < max_blocks_per_seq) {
          pb = idx_dcp_filter_block(__ldg(seq_bt + lb), dcp_mask, dcp_shift,
                                    dcp_rank, virtual_dummy_block,
                                    phys_dummy_block);
        }
      }
    }
    const bool take = (pb >= 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) s_warp_cnt[wid] = __popc(ballot);
    __syncthreads();
    if (tid == 0) {
      int32_t acc = 0;
      for (int w = 0; w < 8; ++w) {
        const int32_t c = s_warp_cnt[w];
        s_warp_cnt[w] = acc;
        acc += c;
      }
      s_n_owned = acc;
    }
    __syncthreads();
    if (take) {
      const int32_t dst = s_warp_cnt[wid] + lane_off;
      s_own_bi[dst] = bi;
      s_own_cb[dst] = cb;
      s_own_pb[dst] = pb;
    }
    __syncthreads();

    const int32_t n_owned = s_n_owned;
    // 3. Score dense 8-block (64-key) owned tiles via HMMA884.
    for (int32_t o0 = 0; o0 < n_owned; o0 += 8) {
      const int32_t cnt_blk = min(8, n_owned - o0);
      const int32_t n_keys = cnt_blk * 8;
      // Issue all 4 INT8 K loads in flight concurrently before dequant + SMEM store.
      uint2 raw_buf[4];
      float sc_buf[4];
      bool ok_buf[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = tid + u * 256, j = i >> 4, c = (i & 15) * 8;
        ok_buf[u] = false;
        raw_buf[u] = make_uint2(0u, 0u);
        sc_buf[u] = 0.0f;
        if (j < n_keys) {
          const int bi_loc = o0 + (j >> 3), off8 = j & 7;
          const int32_t gcol = s_own_cb[bi_loc] * 8 + off8;
          if (gcol < vis) {
            const int32_t rib =
                (p_shift >= 0) ? (gcol & p_mask) : (gcol % page_size_comp);
            const int64_t row_idx =
                static_cast<int64_t>(s_own_pb[bi_loc]) * page_size_comp + rib;
            raw_buf[u] = __ldg(reinterpret_cast<const uint2*>(
                k_idx_cache_i8 + row_idx * kD + c));
            sc_buf[u] = __ldg(k_idx_scales_fp32 + row_idx * 2 + (c >> 6));
            ok_buf[u] = true;
          }
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = tid + u * 256, j = i >> 4, c = (i & 15) * 8;
        *reinterpret_cast<uint4*>(&ks[j][c]) =
            ok_buf[u] ? idx_dequant_i8x8_to_h2x4(raw_buf[u], sc_buf[u])
                      : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      if (wm < kHeadGroups) {
        float c0[8] = {};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
          const int k = ki * 16;
          const uint4 ba01 = *reinterpret_cast<const uint4*>(&ks[b_row][k]);
          const uint4 ba23 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 8]);
          const uint4 a01 = q_reg[ki * 2];
          const uint4 a23 = q_reg[ki * 2 + 1];
          MLA_IDX4_MMA_8N8K4(c0, a01.x, a01.y, ba01.x, ba01.y);
          MLA_IDX4_MMA_8N8K4(c0, a01.z, a01.w, ba01.z, ba01.w);
          MLA_IDX4_MMA_8N8K4(c0, a23.x, a23.y, ba23.x, ba23.y);
          MLA_IDX4_MMA_8N8K4(c0, a23.z, a23.w, ba23.z, ba23.w);
        }
        float s0 = fmaxf(c0[0], 0.0f) * w0_val + fmaxf(c0[2], 0.0f) * w2_val;
        float s1 = fmaxf(c0[1], 0.0f) * w0_val + fmaxf(c0[3], 0.0f) * w2_val;
        float s4 = fmaxf(c0[4], 0.0f) * w0_val + fmaxf(c0[6], 0.0f) * w2_val;
        float s5 = fmaxf(c0[5], 0.0f) * w0_val + fmaxf(c0[7], 0.0f) * w2_val;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
        s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
        if ((lane & 17) == 0) {
          s_wscores[wm][j0 + 0] = s0;
          s_wscores[wm][j0 + 1] = s1;
          s_wscores[wm][j0 + 4] = s4;
          s_wscores[wm][j0 + 5] = s5;
        }
      }
      __syncthreads();

      // Vectorized 16B (8-half) block write when full 8-tok block is visible.
      if (tid < cnt_blk) {
        const int bi_loc = o0 + tid;
        const int32_t out_c0 = s_own_bi[bi_loc] * 8;
        const int32_t gcol0 = s_own_cb[bi_loc] * 8;
        const int k0 = tid * 8;
        auto sum_k = [&](int off) -> float {
          float tot = s_wscores[0][k0 + off];
          if constexpr (kHeadGroups == 4) {
            tot += s_wscores[1][k0 + off] + s_wscores[2][k0 + off] +
                   s_wscores[3][k0 + off];
          }
          return tot;
        };
        if (row_a16 && gcol0 + 8 <= vis && out_c0 + 8 <= score_stride) {
          half2 h01 = __floats2half2_rn(sum_k(0), sum_k(1));
          half2 h23 = __floats2half2_rn(sum_k(2), sum_k(3));
          half2 h45 = __floats2half2_rn(sum_k(4), sum_k(5));
          half2 h67 = __floats2half2_rn(sum_k(6), sum_k(7));
          *reinterpret_cast<uint4*>(out_row + out_c0) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23),
              *reinterpret_cast<const uint32_t*>(&h45),
              *reinterpret_cast<const uint32_t*>(&h67));
        } else {
          for (int off = 0; off < 8; ++off) {
            if (gcol0 + off < vis && out_c0 + off < score_stride) {
              out_row[out_c0 + off] = __float2half_rn(sum_k(off));
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

#undef MLA_IDX4_MMA_8N8K4

// ============================================================================
// 4. Local Per-Rank 2-Pass FP16 Radix Top-K (Tokens or 8-Tok Candidate Blocks)
//    Translates local indices -> GLOBAL IDs and emits optional uint64 pairs!
// ============================================================================

__global__ __launch_bounds__(256, 4) void mla_index_topk_local_kernel(
    const __half* __restrict__ scores_fp16,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts,
    const int32_t* __restrict__ cand_blocks, int32_t* __restrict__ out_topk_i32,
    uint64_t* __restrict__ out_pairs_u64, int32_t score_stride,
    int32_t max_owned_blocks, int32_t page_size_comp, int32_t ratio,
    int32_t elem_group_size, int32_t num_cand_blocks, int32_t topk) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;

  __shared__ uint32_t s_whist[kWarps][256];
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t pos = __ldg(positions + row);
  const int32_t raw_vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
  const int32_t vis_limit = (elem_group_size == 8) ? ((raw_vis + 7) >> 3) : raw_vis;

  const bool mode_b = (cand_blocks != nullptr);
  const int32_t per_blk =
      (elem_group_size == 8) ? max(1, page_size_comp >> 3) : page_size_comp;
  const bool pb_pow2 = ((per_blk & (per_blk - 1)) == 0);
  const int32_t pb_shift = pb_pow2 ? idx_dcp_pow2_shift(per_blk) : -1;
  const int32_t pb_mask = per_blk - 1;
  int32_t n_local = 0;
  if (mode_b) {
    n_local = min(num_cand_blocks * 8, score_stride);
  } else if (seq >= 0) {
    n_local = min(__ldg(owned_counts + seq) * per_blk, score_stride);
  }

  const __half* s_row = scores_fp16 + static_cast<int64_t>(row) * score_stride;
  const int32_t* seq_olb =
      (!mode_b && seq >= 0)
          ? (owned_lb + static_cast<int64_t>(seq) * max_owned_blocks)
          : nullptr;
  const int32_t* row_cb =
      mode_b ? (cand_blocks + static_cast<int64_t>(row) * num_cand_blocks)
             : nullptr;
  int32_t* out_id =
      (out_topk_i32 != nullptr)
          ? (out_topk_i32 + static_cast<int64_t>(row) * topk)
          : nullptr;
  uint64_t* out_pair =
      (out_pairs_u64 != nullptr)
          ? (out_pairs_u64 + static_cast<int64_t>(row) * topk)
          : nullptr;

  // In Mode A, owned_lb is strictly ascending -> binary-search exact causal n_scan!
  if (tid == 0) {
    int32_t nv = 0;
    if (mode_b) {
      nv = n_local;
    } else if (seq >= 0 && vis_limit > 0 && n_local > 0) {
      const int32_t max_blk =
          (pb_shift >= 0) ? ((n_local + pb_mask) >> pb_shift)
                          : ((n_local + per_blk - 1) / per_blk);
      int32_t lo = 0, hi = max_blk;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (__ldg(seq_olb + mid) * per_blk < vis_limit) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo > 0) {
        const int32_t last = lo - 1;
        const int32_t lb_last = __ldg(seq_olb + last);
        nv = min(n_local,
                 last * per_blk + min(per_blk, vis_limit - lb_last * per_blk));
      }
    }
    s_state[3] = static_cast<uint32_t>(nv);
  }
  __syncthreads();
  const int32_t n_scan = static_cast<int32_t>(s_state[3]);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(s_row) & 15u) == 0u);

  auto decode_elem = [&](int32_t col, int32_t& gid_out,
                         uint32_t& key_out) -> bool {
    if (col >= n_scan) return false;
    const __half h = __ldg(s_row + col);
    if (__half_as_ushort(h) == 0xFC00u) return false;
    int32_t gid;
    if (mode_b) {
      const int32_t cb = __ldg(row_cb + (col >> 3));
      if (cb < 0) return false;
      gid = cb * 8 + (col & 7);
    } else {
      const int32_t loc_blk =
          (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
      const int32_t off =
          (pb_shift >= 0) ? (col & pb_mask) : (col - loc_blk * per_blk);
      gid = __ldg(seq_olb + loc_blk) * per_blk + off;
    }
    if (gid < 0 || gid >= vis_limit) return false;
    gid_out = gid;
    key_out = idx_half_to_ordered_u16(h);
    return (key_out != 0u);
  };

  auto emit_item = [&](uint32_t dst_p, int32_t gid, uint32_t key) {
    if (out_id != nullptr) out_id[dst_p] = gid;
    if (out_pair != nullptr) {
      out_pair[dst_p] = (gid >= 0)
                            ? ((static_cast<uint64_t>(key) << 32) |
                               static_cast<uint32_t>(gid))
                            : 0ull;
    }
  };

  // Pass 1 (shift=8) also counts total valid items -> if <= topk, emit all!
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all_valid = false;

  const int32_t n_vec = n_scan >> 3;
  const uint4* s_vec = reinterpret_cast<const uint4*>(s_row);

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s_whist[w][tid] = 0u;
    __syncthreads();

    auto warp_hist_u16 = [&](uint32_t raw) {
      if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return;
      const uint32_t key =
          (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
      if (key != 0u && (key & prefix_mask) == prefix) {
        atomicAdd(&s_whist[warp][(key >> shift) & 0xFFu], 1u);
      }
    };

    if (vec_ok) {
      if (!mode_b) {
        for (int32_t vi = tid; vi < n_vec; vi += kThreads) {
          const uint4 v = __ldg(s_vec + vi);
          if (v.x == 0xFC00FC00u && v.y == 0xFC00FC00u &&
              v.z == 0xFC00FC00u && v.w == 0xFC00FC00u) {
            continue;
          }
          warp_hist_u16(v.x & 0xFFFFu); warp_hist_u16(v.x >> 16);
          warp_hist_u16(v.y & 0xFFFFu); warp_hist_u16(v.y >> 16);
          warp_hist_u16(v.z & 0xFFFFu); warp_hist_u16(v.z >> 16);
          warp_hist_u16(v.w & 0xFFFFu); warp_hist_u16(v.w >> 16);
        }
        if ((n_scan & 7) != 0) {
          const int32_t col = (n_vec << 3) + tid;
          if (col < n_scan) {
            warp_hist_u16(static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col))));
          }
        }
      } else {
        for (int32_t vi = tid; vi < n_vec; vi += kThreads) {
          const int32_t cb = __ldg(row_cb + vi);
          if (cb < 0 || cb * 8 >= vis_limit) continue;
          const uint4 v = __ldg(s_vec + vi);
          if (v.x == 0xFC00FC00u && v.y == 0xFC00FC00u &&
              v.z == 0xFC00FC00u && v.w == 0xFC00FC00u) continue;
          const int32_t lim = min(8, vis_limit - cb * 8);
          if (lim > 0) warp_hist_u16(v.x & 0xFFFFu);
          if (lim > 1) warp_hist_u16(v.x >> 16);
          if (lim > 2) warp_hist_u16(v.y & 0xFFFFu);
          if (lim > 3) warp_hist_u16(v.y >> 16);
          if (lim > 4) warp_hist_u16(v.z & 0xFFFFu);
          if (lim > 5) warp_hist_u16(v.z >> 16);
          if (lim > 6) warp_hist_u16(v.w & 0xFFFFu);
          if (lim > 7) warp_hist_u16(v.w >> 16);
        }
        if ((n_scan & 7) != 0) {
          const int32_t col = (n_vec << 3) + tid;
          int32_t gid = -1; uint32_t key = 0u;
          if (decode_elem(col, gid, key))
            warp_hist_u16(static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col))));
        }
      }
    } else {
      for (int32_t col = tid; col < n_scan; col += kThreads) {
        int32_t gid = -1; uint32_t key = 0u;
        if (decode_elem(col, gid, key))
          warp_hist_u16(static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col))));
      }
    }
    __syncthreads();

    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) val += s_whist[w][b];
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_state[0] = 0u;
      s_state[1] = rem;
      s_state[2] = 0u;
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
      if (lane == kWarps - 1) s_state[2] = winc;
    }
    __syncthreads();

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all_valid = true;
      break;
    }

    const uint32_t tot_inc = inc + s_warp_counts[warp];
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < rem && tot_inc >= rem) {
      s_state[0] = b;
      s_state[1] = rem - tot_exc;
    }
    __syncthreads();

    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  const uint32_t gt_total = take_all_valid
                                ? static_cast<uint32_t>(topk)
                                : (static_cast<uint32_t>(topk) - rem);
  const uint32_t eq_need = take_all_valid ? 0u : rem;
  if (tid == 0) {
    s_state[2] = 0u;
    s_state[3] = 0u;
  }
  __syncthreads();

  auto emit_checked = [&](uint32_t raw, int32_t col, int32_t cb_hint) {
    if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return;
    const uint32_t key =
        (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
    if (key == 0u || (!take_all_valid && key < pivot)) return;
    int32_t gid;
    if (mode_b) {
      gid = cb_hint * 8 + (col & 7);
    } else {
      const int32_t loc_blk =
          (pb_shift >= 0) ? (col >> pb_shift) : (col / per_blk);
      const int32_t off =
          (pb_shift >= 0) ? (col & pb_mask) : (col - loc_blk * per_blk);
      gid = __ldg(seq_olb + loc_blk) * per_blk + off;
    }
    if (gid < 0 || gid >= vis_limit) return;
    if (take_all_valid || key > pivot) {
      const uint32_t p = atomicAdd(&s_state[2], 1u);
      if (p < gt_total) emit_item(p, gid, key);
    } else {
      const uint32_t ep = atomicAdd(&s_state[3], 1u);
      if (ep < eq_need) emit_item(gt_total + ep, gid, key);
    }
  };

  if (vec_ok) {
    for (int32_t vi = tid; vi < n_vec; vi += kThreads) {
      int32_t cb = 0;
      if (mode_b) {
        cb = __ldg(row_cb + vi);
        if (cb < 0 || cb * 8 >= vis_limit) continue;
      }
      const uint4 v = __ldg(s_vec + vi);
      if (v.x == 0xFC00FC00u && v.y == 0xFC00FC00u && v.z == 0xFC00FC00u &&
          v.w == 0xFC00FC00u) {
        continue;
      }
      const int32_t c0 = vi << 3;
      emit_checked(v.x & 0xFFFFu, c0 + 0, cb); emit_checked(v.x >> 16, c0 + 1, cb);
      emit_checked(v.y & 0xFFFFu, c0 + 2, cb); emit_checked(v.y >> 16, c0 + 3, cb);
      emit_checked(v.z & 0xFFFFu, c0 + 4, cb); emit_checked(v.z >> 16, c0 + 5, cb);
      emit_checked(v.w & 0xFFFFu, c0 + 6, cb); emit_checked(v.w >> 16, c0 + 7, cb);
    }
    for (int32_t col = (n_vec << 3) + tid; col < n_scan; col += kThreads) {
      const int32_t cb = mode_b ? __ldg(row_cb + (col >> 3)) : 0;
      if (!mode_b || (cb >= 0 && cb * 8 + (col & 7) < vis_limit))
        emit_checked(static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col))), col, cb);
    }
  } else {
    for (int32_t col = tid; col < n_scan; col += kThreads) {
      const int32_t cb = mode_b ? __ldg(row_cb + (col >> 3)) : 0;
      if (!mode_b || (cb >= 0 && cb * 8 + (col & 7) < vis_limit))
        emit_checked(static_cast<uint32_t>(__half_as_ushort(__ldg(s_row + col))), col, cb);
    }
  }
  __syncthreads();
  const uint32_t written = min(s_state[2], gt_total) + min(s_state[3], eq_need);
  for (uint32_t p = written + static_cast<uint32_t>(tid); p < static_cast<uint32_t>(topk); p += kThreads)
    emit_item(p, -1, 0u);
}

// ============================================================================
// 5. Global DCP Top-K Merge (2-Pass Radix Select + Optional Bitonic Asc Sort)
//    Input: gathered_pairs_u64[dcp_size, num_rows, topk] (from 1 AllGather!)
// ============================================================================

__global__ __launch_bounds__(256, 4) void mla_index_topk_merge_kernel(
    const uint64_t* __restrict__ gathered_pairs_u64,
    int32_t* __restrict__ out_topk_i32, int32_t num_rows, int32_t dcp_size,
    int32_t topk, int32_t sort_ascending) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kMaxSort = 2048;

  // Alias warp-private histogram (8 KB) & bitonic sort scratch (8 KB) -> 8 KB SMEM total!
  __shared__ union {
    uint32_t whist[kWarps][256];
    int32_t ids[kMaxSort];
  } s_mem;
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_state[4];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  const bool tk_pow2 = ((topk & (topk - 1)) == 0);
  const int32_t tk_shift = tk_pow2 ? idx_dcp_pow2_shift(topk) : -1;
  const int32_t tk_mask = topk - 1;
  auto load_pair = [&](int32_t idx) -> uint64_t {
    const int32_t r = (tk_shift >= 0) ? (idx >> tk_shift) : (idx / topk);
    const int32_t j = (tk_shift >= 0) ? (idx & tk_mask) : (idx - r * topk);
    return __ldg(gathered_pairs_u64 +
                 (static_cast<int64_t>(r) * num_rows + row) * topk + j);
  };

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s_mem.whist[w][tid] = 0u;
    __syncthreads();

    for (int32_t idx = tid; idx < total_in; idx += kThreads) {
      const uint64_t p = load_pair(idx);
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&s_mem.whist[warp][(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

    const uint32_t b = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) val += s_mem.whist[w][b];
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp_counts[warp] = inc;
    if (tid == 0) {
      s_state[0] = 0u;
      s_state[1] = rem;
      s_state[2] = 0u;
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
      if (lane == kWarps - 1) s_state[2] = winc;
    }
    __syncthreads();

    if (shift == 8 && s_state[2] <= static_cast<uint32_t>(topk)) {
      take_all = true;
      break;
    }

    const uint32_t tot_inc = inc + s_warp_counts[warp];
    const uint32_t tot_exc = tot_inc - val;
    if (tot_exc < rem && tot_inc >= rem) {
      s_state[0] = b;
      s_state[1] = rem - tot_exc;
    }
    __syncthreads();

    prefix |= (s_state[0] << shift);
    prefix_mask |= (0xFFu << shift);
    rem = s_state[1];
  }

  const uint32_t pivot = prefix;
  if (tid == 0) s_state[2] = 0u;
  __syncthreads();

  const bool use_smem_sort = (sort_ascending != 0) && (topk <= kMaxSort);
  int32_t* dst_buf = use_smem_sort ? s_mem.ids : out_row;

  auto collect_merge = [&](bool gt_only) {
    for (int32_t base = 0; base < total_in; base += kThreads) {
      const int32_t idx = base + tid;
      uint64_t p = 0ull;
      bool take = false;
      if (idx < total_in) {
        p = load_pair(idx);
        if (p != 0ull) {
          const uint32_t key = static_cast<uint32_t>(p >> 32);
          take = take_all ? true : (gt_only ? (key > pivot) : (key == pivot));
        }
      }
      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
      const uint32_t wcnt = __popc(ballot);
      if (wcnt > 0u) {
        uint32_t wbase = 0u;
        if (lane == 0) wbase = atomicAdd(&s_state[2], wcnt);
        wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
        if (take) {
          const uint32_t dst_p = wbase + __popc(ballot & ((1u << lane) - 1u));
          if (dst_p < static_cast<uint32_t>(topk)) {
            dst_buf[dst_p] = static_cast<int32_t>(p & 0xFFFFFFFFu);
          }
        }
      }
    }
  };

  if (take_all) {
    collect_merge(true);
  } else {
    collect_merge(true);
    __syncthreads();
    if (s_state[2] < static_cast<uint32_t>(topk)) collect_merge(false);
  }
  __syncthreads();

  const uint32_t written = min(s_state[2], static_cast<uint32_t>(topk));
  if (!use_smem_sort) {
    for (uint32_t p = written + static_cast<uint32_t>(tid);
         p < static_cast<uint32_t>(topk); p += kThreads) {
      out_row[p] = -1;
    }
    return;
  }

  // Round up to next power-of-2 for hybrid register-shuffle + SMEM bitonic sort.
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2;
       p += kThreads) {
    s_mem.ids[p] = INT_MAX;
  }
  __syncthreads();

  auto warp_bitonic_merge = [&](int32_t v, bool asc, int32_t j_start) {
    for (int32_t j = j_start; j > 0; j >>= 1) {
      const int32_t partner = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool take_max = (((lane & j) != 0) == asc);
      v = take_max ? max(v, partner) : min(v, partner);
    }
    return v;
  };

  // Stages k = 2..32: 100% in-register warp shuffle (eliminates 15 __syncthreads()!).
  for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
    int32_t v = s_mem.ids[base + lane];
#pragma unroll
    for (int32_t k = 2; k <= 32 && k <= n_pow2; k <<= 1) {
      const bool asc = (((base + lane) & k) == 0);
      v = warp_bitonic_merge(v, asc, k >> 1);
    }
    s_mem.ids[base + lane] = v;
  }
  __syncthreads();

  // Stages k = 64..n_pow2: SMEM for j >= 32, register warp-shuffle for j = 16..1!
  for (int32_t k = 64; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j >= 32; j >>= 1) {
      for (int32_t i = tid; i < n_pow2; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_mem.ids[i], b = s_mem.ids[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) { s_mem.ids[i] = b; s_mem.ids[ixj] = a; }
        }
      }
      __syncthreads();
    }
    const bool final_stage = (k == n_pow2);
    for (int32_t base = warp * 32; base < n_pow2; base += kThreads) {
      const int32_t v = warp_bitonic_merge(s_mem.ids[base + lane], (base & k) == 0, 16);
      if (final_stage) {
        if (base + lane < topk) out_row[base + lane] = (v == INT_MAX) ? -1 : v;
      } else {
        s_mem.ids[base + lane] = v;
      }
    }
    if (!final_stage) __syncthreads();
  }
  if (n_pow2 < 64) {
    for (int32_t p = tid; p < topk; p += kThreads)
      out_row[p] = (s_mem.ids[p] == INT_MAX) ? -1 : s_mem.ids[p];
  }
}

}  // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->score_stride <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool mode_b = (desc->cand_blocks != nullptr);
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_i8 || !desc->k_idx_scales_fp32 ||
      !desc->q_weights_fp32 || !desc->block_table || !desc->token_to_seq ||
      !desc->positions || !desc->out_scores_fp16 ||
      (desc->idx_heads != 8 && desc->idx_heads != 32) ||
      desc->page_size_comp <= 0 || desc->max_blocks_per_seq <= 0 ||
      (desc->ratio != 1 && desc->ratio != 2) ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!mode_b &&
      (!desc->out_owned_lb || !desc->out_owned_counts || desc->num_seqs <= 0 ||
       desc->max_owned_blocks <= 0 || desc->max_comp_len <= 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode A args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (mode_b && (desc->num_cand_blocks <= 0 || (desc->page_size_comp % 8) != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode B args");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_index_score_int8_dcp");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = idx_dcp_pow2_shift(dcp_size);

  if (mode_b) {
    const int32_t max_x = std::max<int32_t>(1, (desc->num_cand_blocks + 7) / 8);
    const int32_t target_x =
        (desc->num_rows >= 64) ? 4 : ((desc->num_rows >= 16) ? 8 : 32);
    const dim3 grid(static_cast<unsigned int>(std::min<int32_t>(max_x, target_x)),
                    static_cast<unsigned int>(desc->num_rows));
    if (desc->idx_heads == 32) {
      mla_index_score_int8_mode_b_kernel<32><<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->cand_blocks,
          static_cast<__half*>(desc->out_scores_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq, desc->ratio,
          desc->score_stride, desc->num_cand_blocks, dcp_size, dcp_mask,
          dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, desc->q_is_ag_layout);
    } else {
      mla_index_score_int8_mode_b_kernel<8><<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->cand_blocks,
          static_cast<__half*>(desc->out_scores_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq, desc->ratio,
          desc->score_stride, desc->num_cand_blocks, dcp_size, dcp_mask,
          dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, desc->q_is_ag_layout);
    }
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_b)");
  }

  // Mode A Step 0: Compact DCP-owned logical blocks per sequence.
  const int32_t scan_blocks = std::min<int32_t>(
      desc->max_blocks_per_seq,
      (desc->max_comp_len + desc->page_size_comp - 1) / desc->page_size_comp);
  mla_dcp_compact_blocks_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                  256, 0, cu_stream>>>(
      desc->block_table, desc->out_owned_lb, desc->out_owned_counts,
      desc->num_seqs, desc->max_blocks_per_seq, scan_blocks,
      desc->max_owned_blocks, dcp_mask, dcp_shift, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(compact)");
  if (st != ONECAT_OK) return st;

  static std::atomic<uint32_t> mode_a_carve_mask{0u};
  const uint32_t dbit = (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (dbit == 0u || (mode_a_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<32, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<32, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<8, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (dbit != 0u) mode_a_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
  }

  // Tile Y in 64-row blocks so all `gx` K-tile CTAs for a given `blockIdx.y` share the exact
  // same 512 KiB Q slice (100% L2-resident on V100's 6 MiB L2 vs HBM2 thrashing on 8+ MiB Q!).
  const int32_t gx = std::max<int32_t>(1, (desc->score_stride + 127) / 128);
  const int32_t gy = std::max<int32_t>(1, std::min<int32_t>((desc->num_rows + 63) / 64, 65535));
  const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
  const bool emit_bm = (desc->out_blk_max_fp16 != nullptr);
  auto launch_a = [&](auto fn, __half* bm_ptr) {
    fn<<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8),
        desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
        desc->token_to_seq, desc->positions, desc->out_owned_lb,
        desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
        bm_ptr, desc->num_rows, desc->page_size_comp, desc->max_blocks_per_seq,
        desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_size,
        dcp_mask, dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
        desc->phys_dummy_block, desc->q_is_ag_layout);
  };
  auto* bm_h = static_cast<__half*>(desc->out_blk_max_fp16);
  if (desc->idx_heads == 32) {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_kernel<32, true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_kernel<32, false>, nullptr);
  } else {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_kernel<8, true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_kernel<8, false>, nullptr);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_a)");
}

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_local: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  const bool mode_b = (desc->cand_blocks != nullptr);
  if (!desc->scores_fp16 || !desc->token_to_seq || !desc->positions ||
      (!desc->out_topk_i32 && !desc->out_pairs_u64) ||
      desc->score_stride <= 0 || (desc->ratio != 1 && desc->ratio != 2) ||
      (desc->elem_group_size != 1 && desc->elem_group_size != 8) ||
      (!mode_b && (!desc->owned_lb || !desc->owned_counts ||
                   desc->max_owned_blocks <= 0 || desc->page_size_comp <= 0)) ||
      (mode_b && desc->num_cand_blocks <= 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_local: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_local");
  }
  mla_index_topk_local_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->scores_fp16), desc->token_to_seq,
      desc->positions, desc->owned_lb, desc->owned_counts, desc->cand_blocks,
      desc->out_topk_i32, desc->out_pairs_u64, desc->score_stride,
      desc->max_owned_blocks, desc->page_size_comp, desc->ratio,
      desc->elem_group_size, desc->num_cand_blocks, desc->topk);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_local");
}

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->topk <= 0) return ONECAT_OK;
  if (!desc->gathered_pairs_u64 || !desc->out_topk_i32 || desc->dcp_size <= 0 ||
      desc->dcp_size > 8) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_topk_merge: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_index_topk_merge");
  }
  mla_index_topk_merge_kernel<<<static_cast<unsigned int>(desc->num_rows), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      desc->gathered_pairs_u64, desc->out_topk_i32, desc->num_rows,
      desc->dcp_size, desc->topk, desc->sort_ascending);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_topk_merge");
}

}  // extern "C"
