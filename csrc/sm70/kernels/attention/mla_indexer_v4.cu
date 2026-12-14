// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: DCP-Sharded INT8 HMMA884 MLA Indexer,
// Two-Stage Candidate Block Pruning (2048x8), Local 2-Pass FP16 Radix Top-K,
// and Exact Global Top-K Merge (SM70 Volta AOT).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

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
  const int32_t w0 = static_cast<int32_t>(raw8.x);
  const int32_t w1 = static_cast<int32_t>(raw8.y);
  const float f0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFF)) * scale;
  const float f1 =
      static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFF)) * scale;
  const float f2 =
      static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)) * scale;
  const float f3 =
      static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)) * scale;
  const float f4 = static_cast<float>(static_cast<int8_t>(w1 & 0xFF)) * scale;
  const float f5 =
      static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFF)) * scale;
  const float f6 =
      static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)) * scale;
  const float f7 =
      static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)) * scale;
  const half2 h0 = __floats2half2_rn(f0, f1);
  const half2 h1 = __floats2half2_rn(f2, f3);
  const half2 h2 = __floats2half2_rn(f4, f5);
  const half2 h3 = __floats2half2_rn(f6, f7);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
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
__global__ __launch_bounds__(256, 3) void mla_index_score_int8_mode_a_kernel(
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
  constexpr int kD = 128;
  constexpr int kKTile = 64;
  constexpr int kLD = kD + 8;
  constexpr int kTTile = 32;
  constexpr int kHeadGroups = kH / 8;  // 4 for H=32, 1 for H=8

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ alignas(16) __half qs[kH][kLD];
  __shared__ float ws[kH];
  __shared__ float s_wscores[kHeadGroups][kKTile];
  __shared__ int32_t s_gcol[kKTile];

  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col0 >= score_stride) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;   // 0..3 (8-head group for H=32; only wm==0 for H=8)
  const int wn = wid & 1;    // 0..1 (32-key half)
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;

  const int32_t local_h = (q_is_ag_layout != 0 && dcp_size > 1)
                              ? (kH / dcp_size)
                              : kH;
  const __half neg_inf = idx_neg_inf_half();

  int32_t loaded_seq = -2;
  int32_t loaded_valid_cols = 0;

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * kTTile;
  for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * kTTile;
       t_beg < num_rows; t_beg += t_stride) {
    const int32_t t_end = min(num_rows, t_beg + kTTile);
    for (int32_t tok = t_beg; tok < t_end; ++tok) {
      const int32_t cur_seq = __ldg(token_to_seq + tok);
      const int32_t pos = __ldg(positions + tok);
      const int32_t vis = (cur_seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;

      // Load 64 compacted owned INT8 keys ONCE per sequence across all tokens!
      if (cur_seq != loaded_seq) {
        const int32_t ocnt =
            (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
        const int32_t total_local = min(ocnt * page_size_comp, score_stride);
        loaded_valid_cols = max(0, min(kKTile, total_local - col0));

        if (tid < kKTile) {
          int32_t gcol = -1;
          if (cur_seq >= 0 && tid < loaded_valid_cols) {
            const int32_t lc = col0 + tid;
            const int32_t loc_blk = lc / page_size_comp;
            const int32_t off = lc - loc_blk * page_size_comp;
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
            const int j = i >> 4;
            const int c = (i & 15) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < loaded_valid_cols) {
              const int32_t gcol = s_gcol[j];
              if (gcol >= 0) {
                const int32_t lb = gcol / page_size_comp;
                const int32_t off = gcol - lb * page_size_comp;
                const int32_t vb = __ldg(seq_bt + lb);
                const int32_t pb = idx_dcp_filter_block(
                    vb, dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block,
                    phys_dummy_block);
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

      // Fast empty-tile exit: `topk_local` never reads beyond `owned_counts[seq] * per_blk`,
      // so skip HBM writes completely when `col0` is past this sequence's owned range!
      if (loaded_valid_cols <= 0) {
        continue;
      }
      // Fast causal exit when entire 64-key tile is beyond `vis`.
      const int32_t first_gcol = s_gcol[0];
      if (first_gcol < 0 || first_gcol >= vis) {
        if (tid < kKTile && (col0 + tid) < score_stride) {
          out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] =
              neg_inf;
        }
        if constexpr (EmitBlkMax) {
          if (tid < 8 && ((col0 >> 3) + tid) < (score_stride >> 3)) {
            out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) +
                        (col0 >> 3) + tid] = neg_inf;
          }
        }
        continue;
      }

      // Load Q[kH, 128] and weights[kH] for `tok` (supports direct AllGather layout!).
      for (int i = tid; i < kH * (kD / 8); i += 256) {
        const int h = i >> 4;
        const int c = (i & 15) * 8;
        int64_t q_off;
        if (q_is_ag_layout != 0 && dcp_size > 1) {
          const int rg = h / local_h;
          const int lh = h - rg * local_h;
          q_off = ((static_cast<int64_t>(rg) * num_rows + tok) * local_h + lh) *
                      kD +
                  c;
        } else {
          q_off = (static_cast<int64_t>(tok) * kH + h) * kD + c;
        }
        *reinterpret_cast<uint4*>(&qs[h][c]) =
            __ldg(reinterpret_cast<const uint4*>(q_idx_fp16 + q_off));
      }
      if (tid < kH) {
        int64_t w_off;
        if (q_is_ag_layout != 0 && dcp_size > 1) {
          const int rg = tid / local_h;
          const int lh = tid - rg * local_h;
          w_off = (static_cast<int64_t>(rg) * num_rows + tok) * local_h + lh;
        } else {
          w_off = static_cast<int64_t>(tok) * kH + tid;
        }
        ws[tid] = __ldg(q_weights_fp32 + w_off);
      }
      __syncthreads();

      if (wm < kHeadGroups) {
        float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kD; k += 16) {
          const uint4 ba01 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 0]);
          const uint4 ba23 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 8]);
          const uint4 a01 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 0]);
          const uint4 a23 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 8]);
          MLA_IDX4_MMA_8N8K4(c0, a01.x, a01.y, ba01.x, ba01.y);
          MLA_IDX4_MMA_8N8K4(c0, a01.z, a01.w, ba01.z, ba01.w);
          MLA_IDX4_MMA_8N8K4(c0, a23.x, a23.y, ba23.x, ba23.y);
          MLA_IDX4_MMA_8N8K4(c0, a23.z, a23.w, ba23.z, ba23.w);
        }

        const float w0 = ws[wm * 8 + row_a];
        const float w2 = ws[wm * 8 + row_a + 2];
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
          s_wscores[wm][j0 + 0] = s0;
          s_wscores[wm][j0 + 1] = s1;
          s_wscores[wm][j0 + 4] = s4;
          s_wscores[wm][j0 + 5] = s5;
        }
      }
      __syncthreads();

      if (tid < kKTile) {
        const int32_t gcol = s_gcol[tid];
        const bool ok = (tid < loaded_valid_cols) && (gcol >= 0) && (gcol < vis);
        float tot = -INFINITY;
        if (ok) {
          tot = s_wscores[0][tid];
          if constexpr (kHeadGroups == 4) {
            tot += s_wscores[1][tid] + s_wscores[2][tid] + s_wscores[3][tid];
          }
        }
        const __half hv = ok ? __float2half_rn(tot) : neg_inf;
        if ((col0 + tid) < score_stride) {
          out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] = hv;
        }
        if constexpr (EmitBlkMax) {
          float bm = ok ? __half2float(hv) : -INFINITY;
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
          bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
          if ((tid & 7) == 0) {
            const int32_t b_idx = (col0 >> 3) + (tid >> 3);
            if (b_idx < (score_stride >> 3)) {
              out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) +
                          b_idx] =
                  isfinite(bm) ? __float2half_rn(bm) : neg_inf;
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// 3. Mode B: Pruned Candidate-Block HMMA884 INT8 Indexer Scorer (2048 x 8)
//    Only loads & scores DCP-owned 8-token candidate blocks (16x-64x faster!).
// ============================================================================

template <int kH>
__global__ __launch_bounds__(256, 3) void mla_index_score_int8_mode_b_kernel(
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
  constexpr int kD = 128;
  constexpr int kKTile = 64;  // 8 candidate blocks * 8 tokens
  constexpr int kLD = kD + 8;
  constexpr int kHeadGroups = kH / 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ alignas(16) __half qs[kH][kLD];
  __shared__ float ws[kH];
  __shared__ float s_wscores[kHeadGroups][kKTile];
  __shared__ int32_t s_cb_pb[8];
  __shared__ int32_t s_cb_id[8];
  __shared__ unsigned s_any_owned;

  const int32_t cb0 = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_rows || cb0 >= num_cand_blocks) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const __half neg_inf = idx_neg_inf_half();

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;

  if (tid == 0) s_any_owned = 0u;
  __syncthreads();

  if (tid < 8) {
    int32_t cb = -1;
    int32_t pb = -1;
    if (seq >= 0 && (cb0 + tid) < num_cand_blocks) {
      cb = __ldg(cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks +
                 cb0 + tid);
      if (cb >= 0 && cb * 8 < vis) {
        const int32_t lb = (cb * 8) / page_size_comp;
        if (lb >= 0 && lb < max_blocks_per_seq) {
          const int32_t vb =
              __ldg(block_table +
                    static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
          pb = idx_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                    virtual_dummy_block, phys_dummy_block);
        }
      }
    }
    s_cb_id[tid] = cb;
    s_cb_pb[tid] = pb;
    if (pb >= 0) atomicOr(&s_any_owned, 1u);
  }
  __syncthreads();

  const int32_t col0 = cb0 * 8;
  // Early exit if none of these 8 candidate blocks belongs to this DCP rank!
  if (s_any_owned == 0u) {
    if (tid < kKTile && (col0 + tid) < score_stride) {
      out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] =
          neg_inf;
    }
    return;
  }

  // Load owned INT8 keys into ks[64][136].
  for (int i = tid; i < kKTile * (kD / 8); i += 256) {
    const int j = i >> 4;
    const int c = (i & 15) * 8;
    const int bi = j >> 3;
    const int off8 = j & 7;
    const int32_t pb = s_cb_pb[bi];
    const int32_t cb = s_cb_id[bi];
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (pb >= 0 && cb >= 0) {
      const int32_t gcol = cb * 8 + off8;
      if (gcol < vis) {
        const int32_t row_in_blk = gcol % page_size_comp;
        const int64_t row_idx =
            static_cast<int64_t>(pb) * page_size_comp + row_in_blk;
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
            k_idx_cache_i8 + row_idx * kD + c));
        const float sc = __ldg(k_idx_scales_fp32 + row_idx * 2 + (c >> 6));
        v = idx_dequant_i8x8_to_h2x4(raw8, sc);
      }
    }
    *reinterpret_cast<uint4*>(&ks[j][c]) = v;
  }

  // Load Q[kH, 128] and weights[kH].
  const int32_t local_h =
      (q_is_ag_layout != 0 && dcp_size > 1) ? (kH / dcp_size) : kH;
  for (int i = tid; i < kH * (kD / 8); i += 256) {
    const int h = i >> 4;
    const int c = (i & 15) * 8;
    int64_t q_off;
    if (q_is_ag_layout != 0 && dcp_size > 1) {
      const int rg = h / local_h;
      const int lh = h - rg * local_h;
      q_off =
          ((static_cast<int64_t>(rg) * num_rows + tok) * local_h + lh) * kD + c;
    } else {
      q_off = (static_cast<int64_t>(tok) * kH + h) * kD + c;
    }
    *reinterpret_cast<uint4*>(&qs[h][c]) =
        __ldg(reinterpret_cast<const uint4*>(q_idx_fp16 + q_off));
  }
  if (tid < kH) {
    int64_t w_off;
    if (q_is_ag_layout != 0 && dcp_size > 1) {
      const int rg = tid / local_h;
      const int lh = tid - rg * local_h;
      w_off = (static_cast<int64_t>(rg) * num_rows + tok) * local_h + lh;
    } else {
      w_off = static_cast<int64_t>(tok) * kH + tid;
    }
    ws[tid] = __ldg(q_weights_fp32 + w_off);
  }
  __syncthreads();

  const int wm = wid >> 1;
  const int wn = wid & 1;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;

  if (wm < kHeadGroups) {
    float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kD; k += 16) {
      const uint4 ba01 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 0]);
      const uint4 ba23 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 8]);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 0]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&qs[q_row][k + 8]);
      MLA_IDX4_MMA_8N8K4(c0, a01.x, a01.y, ba01.x, ba01.y);
      MLA_IDX4_MMA_8N8K4(c0, a01.z, a01.w, ba01.z, ba01.w);
      MLA_IDX4_MMA_8N8K4(c0, a23.x, a23.y, ba23.x, ba23.y);
      MLA_IDX4_MMA_8N8K4(c0, a23.z, a23.w, ba23.z, ba23.w);
    }

    const float w0 = ws[wm * 8 + row_a];
    const float w2 = ws[wm * 8 + row_a + 2];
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
      s_wscores[wm][j0 + 0] = s0;
      s_wscores[wm][j0 + 1] = s1;
      s_wscores[wm][j0 + 4] = s4;
      s_wscores[wm][j0 + 5] = s5;
    }
  }
  __syncthreads();

  if (tid < kKTile && (col0 + tid) < score_stride) {
    const int bi = tid >> 3;
    const int off8 = tid & 7;
    const int32_t pb = s_cb_pb[bi];
    const int32_t cb = s_cb_id[bi];
    const bool ok = (pb >= 0 && cb >= 0 && (cb * 8 + off8) < vis);
    __half hv = neg_inf;
    if (ok) {
      float tot = s_wscores[0][tid];
      if constexpr (kHeadGroups == 4) {
        tot += s_wscores[1][tid] + s_wscores[2][tid] + s_wscores[3][tid];
      }
      hv = __float2half_rn(tot);
    }
    out_scores[static_cast<int64_t>(tok) * score_stride + col0 + tid] = hv;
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

  __shared__ uint32_t s_hist[256];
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

  auto decode_elem = [&](int32_t col, int32_t& gid_out,
                         uint32_t& key_out) -> bool {
    if (col >= n_local) return false;
    const __half h = __ldg(s_row + col);
    if (__half_as_ushort(h) == 0xFC00u) return false;
    int32_t gid;
    if (mode_b) {
      const int32_t cb = __ldg(row_cb + (col >> 3));
      if (cb < 0) return false;
      gid = cb * 8 + (col & 7);
    } else {
      const int32_t loc_blk = col / per_blk;
      const int32_t off = col - loc_blk * per_blk;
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

  for (int shift = 8; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t col = tid; col < n_local; col += kThreads) {
      int32_t gid = -1;
      uint32_t key = 0u;
      if (decode_elem(col, gid, key) && (key & prefix_mask) == prefix) {
        const uint32_t bucket = (key >> shift) & 0xFFu;
        atomicAdd(&s_hist[bucket], 1u);
      }
    }
    __syncthreads();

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
  if (tid == 0) s_state[2] = 0u;
  __syncthreads();

  auto collect_pass = [&](bool gt_only) {
    for (int32_t base = 0;
         base < n_local && s_state[2] < static_cast<uint32_t>(topk);
         base += kThreads) {
      const int32_t col = base + tid;
      int32_t gid = -1;
      uint32_t key = 0u;
      bool take = false;
      if (decode_elem(col, gid, key)) {
        take = take_all_valid ? true : (gt_only ? (key > pivot) : (key == pivot));
      }
      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
      const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 31) s_warp_counts[warp] = __popc(ballot);
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < kWarps; ++w) {
          const uint32_t c = s_warp_counts[w];
          s_warp_counts[w] = acc;
          acc += c;
        }
        const uint32_t wb = s_state[2];
        s_state[3] = wb;
        const uint32_t nxt = wb + acc;
        s_state[2] = (nxt > static_cast<uint32_t>(topk))
                         ? static_cast<uint32_t>(topk)
                         : nxt;
      }
      __syncthreads();
      const uint32_t wbase = s_state[3] + s_warp_counts[warp];
      __syncwarp();
      if (take) {
        const uint32_t dst_p = wbase + lane_off;
        if (dst_p < static_cast<uint32_t>(topk)) {
          emit_item(dst_p, gid, key);
        }
      }
    }
  };

  if (take_all_valid) {
    collect_pass(true);
  } else {
    collect_pass(true);
    collect_pass(false);
  }
  __syncthreads();

  const uint32_t written = s_state[2];
  for (uint32_t p = written + static_cast<uint32_t>(tid);
       p < static_cast<uint32_t>(topk); p += kThreads) {
    emit_item(p, -1, 0u);
  }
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

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_state[4];
  __shared__ int32_t s_ids[kMaxSort];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t total_in = dcp_size * topk;
  int32_t* out_row = out_topk_i32 + static_cast<int64_t>(row) * topk;

  auto load_pair = [&](int32_t idx) -> uint64_t {
    const int32_t r = idx / topk;
    const int32_t j = idx - r * topk;
    return __ldg(gathered_pairs_u64 +
                 (static_cast<int64_t>(r) * num_rows + row) * topk + j);
  };

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  bool take_all = false;

  for (int shift = 8; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t idx = tid; idx < total_in; idx += kThreads) {
      const uint64_t p = load_pair(idx);
      if (p != 0ull) {
        const uint32_t key = static_cast<uint32_t>(p >> 32);
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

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
  int32_t* dst_buf = use_smem_sort ? s_ids : out_row;

  auto collect_merge = [&](bool gt_only) {
    for (int32_t base = 0;
         base < total_in && s_state[2] < static_cast<uint32_t>(topk);
         base += kThreads) {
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
      const uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 31) s_warp_counts[warp] = __popc(ballot);
      __syncthreads();
      if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < kWarps; ++w) {
          const uint32_t c = s_warp_counts[w];
          s_warp_counts[w] = acc;
          acc += c;
        }
        const uint32_t wb = s_state[2];
        s_state[3] = wb;
        const uint32_t nxt = wb + acc;
        s_state[2] = (nxt > static_cast<uint32_t>(topk))
                         ? static_cast<uint32_t>(topk)
                         : nxt;
      }
      __syncthreads();
      const uint32_t wbase = s_state[3] + s_warp_counts[warp];
      __syncwarp();
      if (take) {
        const uint32_t dst_p = wbase + lane_off;
        if (dst_p < static_cast<uint32_t>(topk)) {
          dst_buf[dst_p] = static_cast<int32_t>(p & 0xFFFFFFFFu);
        }
      }
    }
  };

  if (take_all) {
    collect_merge(true);
  } else {
    collect_merge(true);
    collect_merge(false);
  }
  __syncthreads();

  const uint32_t written = s_state[2];
  if (!use_smem_sort) {
    for (uint32_t p = written + static_cast<uint32_t>(tid);
         p < static_cast<uint32_t>(topk); p += kThreads) {
      out_row[p] = -1;
    }
    return;
  }

  // Round up to next power-of-2 for parallel bitonic sort in SMEM.
  int32_t n_pow2 = 1;
  while (n_pow2 < topk) n_pow2 <<= 1;
  for (int32_t p = static_cast<int32_t>(written) + tid; p < n_pow2;
       p += kThreads) {
    s_ids[p] = INT_MAX;
  }
  __syncthreads();

  for (int32_t k = 2; k <= n_pow2; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < n_pow2; i += kThreads) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = s_ids[i];
          const int32_t b = s_ids[ixj];
          const bool asc = ((i & k) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            s_ids[i] = b;
            s_ids[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int32_t p = tid; p < topk; p += kThreads) {
    const int32_t v = s_ids[p];
    out_row[p] = (v == INT_MAX) ? -1 : v;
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
    const dim3 grid(
        static_cast<unsigned int>((desc->num_cand_blocks + 7) / 8),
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

  const dim3 grid(
      static_cast<unsigned int>((desc->score_stride + 63) / 64),
      static_cast<unsigned int>(
          std::min<int32_t>((desc->num_rows + 31) / 32, 65535)));
  const bool emit_bm = (desc->out_blk_max_fp16 != nullptr);

  if (desc->idx_heads == 32) {
    if (emit_bm) {
      mla_index_score_int8_mode_a_kernel<32, true><<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->out_owned_lb,
          desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
          static_cast<__half*>(desc->out_blk_max_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq,
          desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_size,
          dcp_mask, dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, desc->q_is_ag_layout);
    } else {
      mla_index_score_int8_mode_a_kernel<32, false>
          <<<grid, 256, 0, cu_stream>>>(
              static_cast<const __half*>(desc->q_idx_fp16),
              static_cast<const int8_t*>(desc->k_idx_cache_i8),
              desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
              desc->token_to_seq, desc->positions, desc->out_owned_lb,
              desc->out_owned_counts,
              static_cast<__half*>(desc->out_scores_fp16), nullptr,
              desc->num_rows, desc->page_size_comp, desc->max_blocks_per_seq,
              desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_size,
              dcp_mask, dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
              desc->phys_dummy_block, desc->q_is_ag_layout);
    }
  } else {
    if (emit_bm) {
      mla_index_score_int8_mode_a_kernel<8, true><<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->out_owned_lb,
          desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
          static_cast<__half*>(desc->out_blk_max_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq,
          desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_size,
          dcp_mask, dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, desc->q_is_ag_layout);
    } else {
      mla_index_score_int8_mode_a_kernel<8, false><<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->out_owned_lb,
          desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
          nullptr, desc->num_rows, desc->page_size_comp,
          desc->max_blocks_per_seq, desc->max_owned_blocks, desc->ratio,
          desc->score_stride, dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
          desc->virtual_dummy_block, desc->phys_dummy_block,
          desc->q_is_ag_layout);
    }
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
