// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: DCP-Sharded INT8 HMMA884 MLA Indexer Scorer
// (Mode A Full DCP + Mode B Candidate Block Pruning 2048x8, SM70 Volta AOT).
// Local/Global Radix Top-K live in `mla_indexer_topk.cu`.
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
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

__device__ __forceinline__ uint4 idx_dequant_i8x8_to_h2x4(uint2 raw8,
                                                          float scale) {
  const int32_t w0 = static_cast<int32_t>(raw8.x);
  const int32_t w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>(w0 & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFF)) * scale);
  const half2 h1 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)) * scale);
  const half2 h2 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>(w1 & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFF)) * scale);
  const half2 h3 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)) * scale);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// Fast zero-I2F PRMT + FP16 HADD2/HMUL2 dequant of 8 signed int8s -> 4x half2.
// Exact for all int8 in [-128, 127]: (u8 ^ 0x80) placed into FP16 1024.0 mantissa,
// minus 1152.0 (0xE480), times FP16 scale. Extreme scales fall back to FP32 path.
__device__ __forceinline__ uint4 idx_dequant_i8x8_fast(uint2 raw8,
                                                       float scale) {
  const float asc = fabsf(scale);
  if (asc >= 1e-4f && asc <= 511.75f) {
    const uint32_t u0 = raw8.x ^ 0x80808080u;
    const uint32_t u1 = raw8.y ^ 0x80808080u;
    const uint32_t exp1024 = 0x64006400u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
    const half2 bias = __half2half2(__ushort_as_half(0xE480u));
    const half2 sc2 = __float2half2_rn(scale);
    const half2 h0 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
    const half2 h1 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
    const half2 h2 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
    const half2 h3 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
  }
  return idx_dequant_i8x8_to_h2x4(raw8, scale);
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

__global__ __launch_bounds__(1024, 1) void mla_dcp_compact_blocks_kernel(
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_owned_lb, int32_t* __restrict__ out_owned_counts,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t scan_blocks,
    int32_t max_owned_blocks, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  __shared__ int32_t s_warp_cnt[2][32];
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

  for (int32_t base = 0; base < scan_blocks; base += 1024) {
    if (__ldg(seq_bt + base) < 0) break;
    const int buf = (base >> 10) & 1;
    const int32_t lb = base + tid;
    bool take = false;
    if (lb < scan_blocks) {
      const int32_t vb = __ldg(seq_bt + lb);
      take = (vb >= 0 && !(virtual_dummy_block > 0 && vb == virtual_dummy_block)) &&
             (idx_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                   virtual_dummy_block, phys_dummy_block) >= 0);
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) s_warp_cnt[buf][warp] = __popc(ballot);
    __syncthreads();

    if (warp == 0) {
      const int32_t wc = s_warp_cnt[buf][lane];
      int32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      const int32_t base_out = s_total;
      s_warp_cnt[buf][lane] = base_out + (winc - wc);
      if (lane == 31) s_total = base_out + winc;
    }
    __syncthreads();

    if (take) {
      const int32_t pos = s_warp_cnt[buf][warp] + lane_off;
      if (pos < max_owned_blocks) dst_lb[pos] = lb;
    }
  }

  if (tid == 0) out_owned_counts[seq] = min(s_total, max_owned_blocks);
}

// ============================================================================
// 2. Mode A: Volta HMMA884 INT8 Full Local DCP Indexer Scorer (H=32, 8, or 4)
//    Pre-resolved `s_row_idx[128]` + 4x uint4 16B loads + PRMT dequant.
//    Supports q_is_ag_layout: 0=flat, 1=separate AG Q/W, 2=packed Q+W AG.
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
    int32_t q_layout, int32_t t_tile) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8, or 4");
  constexpr int kD = 128, kKTile = 128, kLD = kD + 8;
  constexpr int kHeadGroups = (kH + 7) / 8;
  constexpr int kQsRows = (kH < 8) ? 8 : kH;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ union {
    alignas(16) __half qs[2][kQsRows][64];
    float wscores[2][kHeadGroups][kKTile];
  } s_u;
  __shared__ int32_t s_gcol[kKTile];
  __shared__ int64_t s_row_idx[kKTile];

  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col_start >= score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKTile;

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

  const bool is_ag = (q_layout != 0 && dcp_size > 1);
  const bool is_packed_qw = (q_layout == 2 && dcp_size > 1);
  const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
  const int64_t q_tok_stride = static_cast<int64_t>(is_ag ? local_h : kH) * kD;
  const int64_t w_tok_stride = static_cast<int64_t>(is_ag ? local_h : kH);
  const int64_t q_rank_stride_h =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD + 2))
                   : (static_cast<int64_t>(num_rows) * local_h * kD);
  const int64_t w_rank_stride_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2 + 1))
                   : (static_cast<int64_t>(num_rows) * local_h);
  const int64_t w_in_rank_off_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2)) : 0;

  // Coalesced 128B L2-line loader geometry for qs[2][kH][64]: 8 threads per head.
  const int q_ld_h = tid >> 3, q_ld_c = (tid & 7) << 3;
  const int q_ld_swz = q_ld_c ^ ((q_ld_h & 7) << 3);
  int64_t q_ld_base = 0;
  if (q_ld_h < kH) {
    if (is_ag) {
      const int rg = q_ld_h / local_h, lh = q_ld_h - rg * local_h;
      q_ld_base = static_cast<int64_t>(rg) * q_rank_stride_h +
                  static_cast<int64_t>(lh) * kD + q_ld_c;
    } else {
      q_ld_base = static_cast<int64_t>(q_ld_h) * kD + q_ld_c;
    }
  }
  const bool lane_has_w = (wm < kHeadGroups) && ((wm * 8 + row_a) < kH);
  int64_t w0_base = 0, w2_base = 0;
  if (lane_has_w) {
    if (is_ag) {
      const int h0 = wm * 8 + row_a, h2 = h0 + 2;
      const int rg0 = h0 / local_h, rg2 = h2 / local_h;
      w0_base = static_cast<int64_t>(rg0) * w_rank_stride_f + w_in_rank_off_f +
                (h0 - rg0 * local_h);
      w2_base = static_cast<int64_t>(rg2) * w_rank_stride_f + w_in_rank_off_f +
                (h2 - rg2 * local_h);
    } else {
      w0_base = wm * 8 + row_a;
      w2_base = w0_base + 2;
    }
  }
  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;
  const __half neg_inf = idx_neg_inf_half();

  int32_t loaded_seq = -2, loaded_valid_cols = 0;

  auto reduce_half = [&](int slot, int col_off, float w0, float w2,
                         const float c[8]) {
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    if constexpr (kH >= 8) {
      s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
      s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
      s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
      s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
    }
    if ((lane & 17) == 0) {
      s_u.wscores[slot][wm][col_off + j0 + 0] = s0; s_u.wscores[slot][wm][col_off + j0 + 1] = s1;
      s_u.wscores[slot][wm][col_off + j0 + 4] = s4; s_u.wscores[slot][wm][col_off + j0 + 5] = s5;
    }
  };
  auto reduce_and_store_pair = [&](int slot, int32_t tok_i,
                                   const float c_lo[8], const float c_hi[8]) {
    const float w0 =
        lane_has_w ? __ldg(q_weights_fp32 + w0_base + tok_i * w_tok_stride)
                   : 0.0f;
    const float w2 =
        lane_has_w ? __ldg(q_weights_fp32 + w2_base + tok_i * w_tok_stride)
                   : 0.0f;
    reduce_half(slot, 0, w0, w2, c_lo);
    reduce_half(slot, 64, w0, w2, c_hi);
  };

  auto emit_score_elem = [&](int32_t col0, int slot, int32_t tok_i, int j, int32_t vis_i) {
    const int32_t gcol = s_gcol[j];
    const bool ok = (j < loaded_valid_cols) && (gcol >= 0) && (gcol < vis_i);
    float tot = -INFINITY;
    if (ok) {
      tot = s_u.wscores[slot][0][j];
      if constexpr (kHeadGroups == 4) {
        tot += s_u.wscores[slot][1][j] + s_u.wscores[slot][2][j] + s_u.wscores[slot][3][j];
      }
    }
    const __half hv = ok ? __float2half_rn(tot) : neg_inf;
    if ((col0 + j) < score_stride) {
      out_scores[static_cast<int64_t>(tok_i) * score_stride + col0 + j] = hv;
    }
    if constexpr (EmitBlkMax) {
      // Pin the newest (possibly partially filled) 8-token compressed block to +inf so
      // downstream candidate-pruned layers (24/28/32/36) never drop the query's newest
      // compressed context, matching official `select_candidate_blocks`.
      const bool is_last_blk =
          ok && (vis_i > 0) && ((gcol >> 3) == ((vis_i - 1) >> 3));
      float bm = is_last_blk ? INFINITY : (ok ? __half2float(hv) : -INFINITY);
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
      if ((j & 7) == 0) {
        const int32_t b_idx = (col0 >> 3) + (j >> 3);
        if (b_idx < (score_stride >> 3)) {
          out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + b_idx] =
              (isinf(bm) && (bm > 0.0f))
                  ? __ushort_as_half(0x7C00u)
                  : (isfinite(bm) ? __float2half_rn(bm) : neg_inf);
        }
      }
    }
  };

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * t_tile;
  for (int32_t col0 = col_start; col0 < score_stride; col0 += col_step) {
    loaded_seq = -2;
    loaded_valid_cols = 0;
    bool any_active = false;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * t_tile;
         t_beg < num_rows; t_beg += t_stride) {
      const int32_t t_end = min(num_rows, t_beg + t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = __ldg(token_to_seq + tok);
        if (cur_seq != loaded_seq) {
          const int32_t ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
          const int32_t total_local = min(ocnt * page_size_comp, score_stride);
          const int32_t next_valid = max(0, min(kKTile, total_local - col0));
          if (next_valid <= 0) {
            loaded_seq = cur_seq;
            loaded_valid_cols = 0;
            do { ++tok; } while (tok < t_end && __ldg(token_to_seq + tok) == cur_seq);
            continue;
          }
          any_active = true;
          __syncthreads();
          loaded_valid_cols = next_valid;
          if (tid < kKTile) {
            int32_t gcol = -1;
            int64_t ridx = -1;
            if (cur_seq >= 0 && tid < loaded_valid_cols) {
              const int32_t lc = col0 + tid;
              const int32_t loc_blk =
                  (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
              const int32_t off = (p_shift >= 0)
                                      ? (lc & p_mask)
                                      : (lc - loc_blk * page_size_comp);
              const int32_t lb = __ldg(
                  owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks +
                  loc_blk);
              gcol = lb * page_size_comp + off;
              const int32_t* seq_bt =
                  block_table +
                  static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
              const int32_t pb = idx_dcp_filter_block(
                  __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
                  virtual_dummy_block, phys_dummy_block);
              if (pb >= 0) {
                ridx = static_cast<int64_t>(pb) * page_size_comp + off;
              }
            }
            s_gcol[tid] = gcol;
            s_row_idx[tid] = ridx;
          }
          __syncthreads();
          if (loaded_valid_cols > 0 && cur_seq >= 0) {
            // 4x batched 16B (uint4) INT8 loads in flight + zero-I2F PRMT dequant!
            uint4 raw_buf[4];
            float sc_buf[4];
            bool ok_buf[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const int i = tid + u * 256;
              const int j = i >> 3;
              const int c = (i & 7) << 4;
              const int64_t ridx = (j < loaded_valid_cols) ? s_row_idx[j] : -1;
              if (ridx >= 0) {
                raw_buf[u] = __ldg(reinterpret_cast<const uint4*>(
                    k_idx_cache_i8 + ridx * kD + c));
                sc_buf[u] = __ldg(k_idx_scales_fp32 + ridx * 2 + (c >> 6));
                ok_buf[u] = true;
              } else {
                raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
                sc_buf[u] = 0.0f;
                ok_buf[u] = false;
              }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const int i = tid + u * 256;
              const int j = i >> 3;
              const int c = (i & 7) << 4;
              if (ok_buf[u]) {
                *reinterpret_cast<uint4*>(&ks[j][c]) = idx_dequant_i8x8_fast(
                    make_uint2(raw_buf[u].x, raw_buf[u].y), sc_buf[u]);
                *reinterpret_cast<uint4*>(&ks[j][c + 8]) = idx_dequant_i8x8_fast(
                    make_uint2(raw_buf[u].z, raw_buf[u].w), sc_buf[u]);
              } else {
                *reinterpret_cast<uint4*>(&ks[j][c]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&ks[j][c + 8]) = make_uint4(0u, 0u, 0u, 0u);
              }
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
            *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) =
                __ldg(reinterpret_cast<const uint4*>(ql0));
            *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) =
                __ldg(reinterpret_cast<const uint4*>(ql1));
          } else if constexpr (kH < 8) {
            if (q_ld_h < kQsRows) {
              *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) =
                  make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) =
                  make_uint4(0u, 0u, 0u, 0u);
            }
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
          if (q_ld_h < kQsRows) {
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
          emit_score_elem(col0, ti, tok + ti, j, (ti == 0) ? vis0 : vis1);
          __syncthreads();
          tok += 2;
        } else {
          const __half* ql0 = q_idx_fp16 + q_ld_base + tok * q_tok_stride;
          if (q_ld_h < kH) {
            *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) =
                __ldg(reinterpret_cast<const uint4*>(ql0));
            *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) =
                __ldg(reinterpret_cast<const uint4*>(ql0 + 64));
          } else if constexpr (kH < 8) {
            if (q_ld_h < kQsRows) {
              *reinterpret_cast<uint4*>(&s_u.qs[0][q_ld_h][q_ld_swz]) =
                  make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(&s_u.qs[1][q_ld_h][q_ld_swz]) =
                  make_uint4(0u, 0u, 0u, 0u);
            }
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
          if (tid < kKTile) emit_score_elem(col0, 0, tok, tid, vis0);
          __syncthreads();
          tok += 1;
        }
      }
    }
    if (!any_active) break;
  }
}

// ============================================================================
// 2b. Mode A H=4 Multi-Query-Parallel Volta HMMA884 Scorer (!is_ag fast path)
//     Packs 2 tokens (2x4 heads = 8 rows) into every m8n8k4 HMMA instruction!
//     - nt in {3, 4}: ALL 8 warps active (2 token-pairs x 4 key-chunks of 32
//       keys) in ONE SINGLE PASS over XOR-swizzled bank-free ks[128][128]!
//     - nt in {1, 2}: ALL 8 warps active (8 key-chunks of 16 keys, 2-way K
//       split reduced in-register via shfl_xor(8) before ReLU)!
//     Direct L1-cached owned_lb + block_table lookup (zero s_row_idx/s_gcol
//     SMEM), early exit for empty tail CTAs, and 1-barrier single-seq M<=4
//     fast path (s_q/vis/w preloaded once before col0 loop), regs <= 96, lmem=0.
// ============================================================================

template <bool EmitBlkMax>
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_a_h4_kernel(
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
    int32_t /*q_layout*/, int32_t t_tile) {
  (void)dcp_size;
  constexpr int kD = 128, kKTile = 128;

  __shared__ alignas(16) uint4 s_ks_u4[kKTile * 16];  // 32,768 B (swizzled)
  __shared__ alignas(16) __half s_q[16][kD + 8];      //  4,352 B (0-conflict)
  __shared__ int64_t s_row_idx[kKTile];               //  1,024 B (pre-resolved)

  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col_start >= score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int sub_t = lane >> 4;
  const int col_a = lane & 2;
  const int h0 = lane & 1;
  const int h2 = h0 + 2;

  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;
  const __half neg_inf = idx_neg_inf_half();

  const int32_t seq0 =
      (num_rows <= 4 && gridDim.y == 1) ? __ldg(token_to_seq) : -1;
  bool fast_single_seq = (seq0 >= 0);
  for (int32_t t = 1; fast_single_seq && t < num_rows; ++t) {
    if (__ldg(token_to_seq + t) != seq0) fast_single_seq = false;
  }

  auto load_q_tile = [&](int32_t tok_base, int nt_val) {
    const int q_r = tid >> 4, q_c = (tid & 15) << 3;
    const __half* q_base =
        q_idx_fp16 + static_cast<int64_t>(tok_base) * (4 * kD);
    *reinterpret_cast<uint4*>(&s_q[q_r][q_c]) =
        (tid < nt_val * 64)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q_base + (static_cast<int64_t>(q_r) << 7) + q_c))
            : make_uint4(0u, 0u, 0u, 0u);
  };

  int32_t f_total_local = 0;
  int32_t f_vis0 = 0, f_vis1 = 0, f_vis2 = 0, f_vis3 = 0, f_max_vis = 0;
  float f_w0 = 0.0f, f_w2 = 0.0f;
  if (fast_single_seq) {
    f_total_local =
        min(__ldg(owned_counts + seq0) * page_size_comp, score_stride);
    if (col_start >= f_total_local) return;
    auto load_vis = [&](int32_t t) -> int32_t {
      if (t >= num_rows) return 0;
      const int32_t p = __ldg(positions + t);
      return (p >= 0) ? ((p + 1) / ratio) : 0;
    };
    f_vis0 = load_vis(0); f_vis1 = load_vis(1);
    f_vis2 = load_vis(2); f_vis3 = load_vis(3);
    f_max_vis = max(max(f_vis0, f_vis1), max(f_vis2, f_vis3));
    load_q_tile(0, num_rows);
    const int32_t my_dt = (num_rows <= 2) ? sub_t : (((wid & 1) << 1) | sub_t);
    if (my_dt < num_rows) {
      f_w0 = __ldg(q_weights_fp32 + static_cast<int64_t>(my_dt) * 4 + h0);
      f_w2 = __ldg(q_weights_fp32 + static_cast<int64_t>(my_dt) * 4 + h2);
    }
  }

  auto get_gcol = [&](const int32_t* seq_olb, int32_t lc) -> int32_t {
    if (seq_olb == nullptr) return -1;
    const int32_t blk = (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
    const int32_t off = (p_shift >= 0) ? (lc & p_mask) : (lc - blk * page_size_comp);
    const int32_t lb = __ldg(seq_olb + blk);
    return (lb >= 0) ? (lb * page_size_comp + off) : -1;
  };
  auto fill_neg_inf_row = [&](int32_t tok_i, int32_t col0) {
    if (tid < kKTile && (col0 + tid) < score_stride) {
      out_scores[static_cast<int64_t>(tok_i) * score_stride + col0 + tid] = neg_inf;
    }
    if constexpr (EmitBlkMax) {
      if (tid < (kKTile >> 3) && ((col0 >> 3) + tid) < (score_stride >> 3)) {
        out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) +
                    (col0 >> 3) + tid] = neg_inf;
      }
    }
  };
  auto load_ks_tile = [&](int32_t cur_seq, int32_t col0, int32_t valid_cols) {
    const int32_t* seq_olb =
        owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
    if (tid < kKTile) {
      int64_t ridx = -1;
      if (tid < valid_cols) {
        const int32_t lc = col0 + tid;
        const int32_t blk =
            (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
        const int32_t lb = __ldg(seq_olb + blk);
        if (lb >= 0) {
          const int32_t pb = idx_dcp_filter_block(
              __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
              virtual_dummy_block, phys_dummy_block);
          if (pb >= 0) {
            const int32_t off =
                (p_shift >= 0) ? (lc & p_mask) : (lc % page_size_comp);
            ridx = static_cast<int64_t>(pb) * page_size_comp + off;
          }
        }
      }
      s_row_idx[tid] = ridx;
    }
    __syncthreads();
    uint4 raw_buf[4];
    float sc_buf[4];
    bool ok_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
      const int64_t ridx = (j < valid_cols) ? s_row_idx[j] : -1;
      if (ridx >= 0) {
        raw_buf[u] = __ldcs(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + ridx * kD + c));
        sc_buf[u] = __ldg(k_idx_scales_fp32 + ridx * 2 + (c >> 6));
        ok_buf[u] = true;
      } else {
        raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
        sc_buf[u] = 0.0f;
        ok_buf[u] = false;
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3;
      const int c_u4 = (i & 7) << 1, flip = (i >> 2) & 1;
      const int swz = (j & 3) | ((j & 8) >> 1);
      uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
      if (ok_buf[u]) {
        lo = idx_dequant_i8x8_fast(make_uint2(raw_buf[u].x, raw_buf[u].y),
                                   sc_buf[u]);
        hi = idx_dequant_i8x8_fast(make_uint2(raw_buf[u].z, raw_buf[u].w),
                                   sc_buf[u]);
      }
      s_ks_u4[(j << 4) | ((c_u4 | flip) ^ swz)] = flip ? hi : lo;
      s_ks_u4[(j << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
    }
  };

  auto reduce_emit_4keys = [&](int32_t col0, const int32_t* seq_olb,
                               int32_t valid_cols, int32_t tok_i, int32_t vis_i,
                               bool tok_active, bool write_lane,
                               int32_t key_base, int32_t blk_in_tile,
                               const float c[8]) {
    const float w0 =
        fast_single_seq
            ? f_w0
            : (tok_active
                   ? __ldg(q_weights_fp32 + static_cast<int64_t>(tok_i) * 4 + h0)
                   : 0.0f);
    const float w2 =
        fast_single_seq
            ? f_w2
            : (tok_active
                   ? __ldg(q_weights_fp32 + static_cast<int64_t>(tok_i) * 4 + h2)
                   : 0.0f);
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    const int32_t j0 = key_base + col_a;
    const bool fast_gcol = (p_shift >= 0 && page_size_comp >= 8);
    int32_t gcol_blk_base = -1;
    if (fast_gcol && seq_olb != nullptr && key_base < valid_cols) {
      const int32_t lc_b = col0 + key_base;
      const int32_t lb_b = __ldg(seq_olb + (lc_b >> p_shift));
      gcol_blk_base = (lb_b >= 0) ? ((lb_b << p_shift) + (lc_b & p_mask)) : -1;
    }
    auto eval_k = [&](int32_t jj, int32_t d8, float sv, __half& out_h) -> float {
      int32_t gcol = -1;
      if (jj < valid_cols && seq_olb != nullptr) {
        gcol = fast_gcol ? ((gcol_blk_base >= 0) ? (gcol_blk_base + d8) : -1)
                         : get_gcol(seq_olb, col0 + jj);
      }
      const bool ok = tok_active && (jj < valid_cols) && (gcol >= 0) && (gcol < vis_i);
      out_h = ok ? __float2half_rn(sv) : neg_inf;
      if constexpr (EmitBlkMax) {
        const bool is_last = ok && (vis_i > 0) && ((gcol >> 3) == ((vis_i - 1) >> 3));
        return is_last ? INFINITY : (ok ? __half2float(out_h) : -INFINITY);
      } else {
        return -INFINITY;
      }
    };
    __half hv0, hv1, hv4, hv5;
    const float b0 = eval_k(j0 + 0, col_a + 0, s0, hv0);
    const float b1 = eval_k(j0 + 1, col_a + 1, s1, hv1);
    const float b4 = eval_k(j0 + 4, col_a + 4, s4, hv4);
    const float b5 = eval_k(j0 + 5, col_a + 5, s5, hv5);
    if (tok_active && write_lane) {
      __half* dst = out_scores + static_cast<int64_t>(tok_i) * score_stride + col0;
      const bool a4 = ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
      if (a4 && (col0 + j0 + 1) < score_stride) {
        *reinterpret_cast<half2*>(dst + j0) = __halves2half2(hv0, hv1);
      } else {
        if ((col0 + j0 + 0) < score_stride) dst[j0 + 0] = hv0;
        if ((col0 + j0 + 1) < score_stride) dst[j0 + 1] = hv1;
      }
      if (a4 && (col0 + j0 + 5) < score_stride) {
        *reinterpret_cast<half2*>(dst + j0 + 4) = __halves2half2(hv4, hv5);
      } else {
        if ((col0 + j0 + 4) < score_stride) dst[j0 + 4] = hv4;
        if ((col0 + j0 + 5) < score_stride) dst[j0 + 5] = hv5;
      }
    }
    if constexpr (EmitBlkMax) {
      const float bm4 = fmaxf(fmaxf(b0, b1), fmaxf(b4, b5));
      const float bm8 = fmaxf(bm4, __shfl_xor_sync(0xFFFFFFFFu, bm4, 2));
      if (tok_active && write_lane && col_a == 0) {
        const int32_t b_idx = (col0 >> 3) + blk_in_tile;
        if (b_idx < (score_stride >> 3)) {
          out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + b_idx] =
              (isinf(bm8) && (bm8 > 0.0f))
                  ? __ushort_as_half(0x7C00u)
                  : (isfinite(bm8) ? __float2half_rn(bm8) : neg_inf);
        }
      }
    }
  };

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * t_tile;
  bool ks_dirty = false;
  for (int32_t col0 = col_start; col0 < score_stride; col0 += col_step) {
    if (fast_single_seq && col0 >= f_total_local) break;
    int32_t loaded_seq = -2, loaded_valid_cols = 0;
    bool any_active = false;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * t_tile;
         t_beg < num_rows; t_beg += t_stride) {
      const int32_t t_end = min(num_rows, t_beg + t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = fast_single_seq ? seq0 : __ldg(token_to_seq + tok);
        const int32_t* seq_olb =
            (cur_seq >= 0)
                ? (owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks)
                : nullptr;
        int32_t vis0 = 0, vis1 = 0, vis2 = 0, vis3 = 0;
        int nt = 1;

        if (fast_single_seq) {
          loaded_valid_cols = min(kKTile, f_total_local - col0);
          any_active = true;
          const int32_t first_gcol = get_gcol(seq_olb, col0);
          if (first_gcol < 0 || first_gcol >= f_max_vis) {
            for (int32_t t = 0; t < num_rows; ++t) fill_neg_inf_row(t, col0);
            tok = t_end;
            continue;
          }
          if (ks_dirty) { __syncthreads(); ks_dirty = false; }
          load_ks_tile(seq0, col0, loaded_valid_cols);
          __syncthreads();  // 1-barrier fast path: syncs both s_q and s_ks_u4!
          ks_dirty = true;
          vis0 = f_vis0; vis1 = f_vis1; vis2 = f_vis2; vis3 = f_vis3;
          nt = num_rows;
        } else {
          int32_t cur_valid = loaded_valid_cols;
          if (cur_seq != loaded_seq) {
            const int32_t ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
            const int32_t total_local = min(ocnt * page_size_comp, score_stride);
            cur_valid = max(0, min(kKTile, total_local - col0));
            if (cur_valid <= 0) {
              loaded_seq = cur_seq;
              loaded_valid_cols = 0;
              do { ++tok; } while (tok < t_end && __ldg(token_to_seq + tok) == cur_seq);
              continue;
            }
            any_active = true;
          } else if (cur_valid <= 0) {
            ++tok;
            continue;
          }

          const int32_t first_gcol = get_gcol(seq_olb, col0);
          const int32_t pos0 = __ldg(positions + tok);
          vis0 = (cur_seq >= 0 && pos0 >= 0) ? ((pos0 + 1) / ratio) : 0;
          if (first_gcol < 0 || first_gcol >= vis0) {
            fill_neg_inf_row(tok, col0);
            ++tok;
            continue;
          }
          if (cur_seq != loaded_seq) {
            if (ks_dirty) { __syncthreads(); ks_dirty = false; }
            loaded_valid_cols = cur_valid;
            load_ks_tile(cur_seq, col0, loaded_valid_cols);
            loaded_seq = cur_seq;
          }
          auto try_add_tok = [&](int dt, int32_t& vis_out) -> bool {
            if ((tok + dt) < t_end && __ldg(token_to_seq + tok + dt) == cur_seq) {
              const int32_t pn = __ldg(positions + tok + dt);
              const int32_t vn = (pn >= 0) ? ((pn + 1) / ratio) : 0;
              if (first_gcol < vn) { vis_out = vn; nt = dt + 1; return true; }
            }
            return false;
          };
          if (try_add_tok(1, vis1) && try_add_tok(2, vis2)) (void)try_add_tok(3, vis3);
          load_q_tile(tok, nt);
          __syncthreads();  // Syncs both s_q and (if just loaded) s_ks_u4!
          ks_dirty = true;
        }

        if (nt <= 2) {
          const int n_half = qp & 1, k_split = qp >> 1;
          const int b_row = wid * 16 + n_half * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int k_u4_beg = k_split << 3;
          float c[8] = {};
#pragma unroll 4
          for (int ku = 0; ku < 8; ++ku) {
            const int k_u4 = k_u4_beg + ku;
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[r][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            MLA_IDX4_MMA_8N8K4(c, a0.x, a0.y, b0.x, b0.y);
            MLA_IDX4_MMA_8N8K4(c, a0.z, a0.w, b0.z, b0.w);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            c[i] += __shfl_xor_sync(0xFFFFFFFFu, c[i], 8);
          }
          reduce_emit_4keys(col0, seq_olb, loaded_valid_cols, tok + sub_t,
                            (sub_t == 0) ? vis0 : vis1, (sub_t < nt),
                            (k_split == 0) && ((lane & 1) == 0),
                            wid * 16 + n_half * 8, wid * 2 + n_half, c);
        } else {
          const int pair_id = wid & 1, key_chunk = wid >> 1;
          const int b_row = key_chunk * 32 + qp * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int q_row = (pair_id << 3) + r;
          float c[8] = {};
#pragma unroll 4
          for (int k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[q_row][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            MLA_IDX4_MMA_8N8K4(c, a0.x, a0.y, b0.x, b0.y);
            MLA_IDX4_MMA_8N8K4(c, a0.z, a0.w, b0.z, b0.w);
          }
          const int dt = (pair_id << 1) | sub_t;
          const int32_t vis_i = (pair_id == 0) ? ((sub_t == 0) ? vis0 : vis1)
                                               : ((sub_t == 0) ? vis2 : vis3);
          reduce_emit_4keys(col0, seq_olb, loaded_valid_cols, tok + dt, vis_i,
                            (dt < nt), ((lane & 1) == 0),
                            key_chunk * 32 + qp * 8, key_chunk * 4 + qp, c);
        }
        tok += nt;
        if (!fast_single_seq &&
            (tok < t_end || (t_beg + t_stride) < num_rows)) {
          __syncthreads();
          ks_dirty = false;
        }
      }
    }
    if (!any_active) break;
  }
}

// ============================================================================
// 3. Mode B: Compacted Multi-Block Candidate HMMA884 INT8 Indexer Scorer
//    2x uint4 16B loads + zero-I2F PRMT dequant + packed Q+W AG support.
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
    int32_t virtual_dummy_block, int32_t phys_dummy_block, int32_t q_layout) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8, or 4");
  constexpr int kD = 128, kKTile = 64, kLD = kD + 8, kHeadGroups = (kH + 7) / 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ float s_wscores[kHeadGroups][kKTile];
  __shared__ int32_t s_own_bi[256];
  __shared__ int32_t s_own_cb[256];
  __shared__ int32_t s_own_pb[256];
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_n_owned;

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

  const bool is_ag = (q_layout != 0 && dcp_size > 1);
  const bool is_packed_qw = (q_layout == 2 && dcp_size > 1);
  const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
  const int64_t q_rank_stride_h =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD + 2))
                   : (static_cast<int64_t>(num_rows) * local_h * kD);
  const int64_t w_rank_stride_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2 + 1))
                   : (static_cast<int64_t>(num_rows) * local_h);
  const int64_t w_in_rank_off_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2)) : 0;

  const bool lane_has_q = (wm < kHeadGroups) && (q_row < kH);
  const bool lane_has_w = (wm < kHeadGroups) && ((wm * 8 + row_a) < kH);

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_rows;
       tok += static_cast<int32_t>(gridDim.y)) {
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
    if (seq < 0 || vis <= 0) continue;

    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* row_cand =
        cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;

    const __half* q_ptr = nullptr;
    float w0_val = 0.0f, w2_val = 0.0f;
    if (lane_has_q) {
      if (is_ag) {
        const int rg = q_row / local_h, lh = q_row - rg * local_h;
        q_ptr = q_idx_fp16 + static_cast<int64_t>(rg) * q_rank_stride_h +
                (static_cast<int64_t>(tok) * local_h + lh) * kD;
      } else {
        q_ptr = q_idx_fp16 + (static_cast<int64_t>(tok) * kH + q_row) * kD;
      }
    }
    if (lane_has_w) {
      if (is_ag) {
        const int h0 = wm * 8 + row_a, h2 = h0 + 2;
        const int rg0 = h0 / local_h, rg2 = h2 / local_h;
        w0_val = __ldg(q_weights_fp32 +
                       static_cast<int64_t>(rg0) * w_rank_stride_f +
                       w_in_rank_off_f + static_cast<int64_t>(tok) * local_h +
                       (h0 - rg0 * local_h));
        w2_val = __ldg(q_weights_fp32 +
                       static_cast<int64_t>(rg2) * w_rank_stride_f +
                       w_in_rank_off_f + static_cast<int64_t>(tok) * local_h +
                       (h2 - rg2 * local_h));
      } else {
        w0_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                       wm * 8 + row_a);
        w2_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                       wm * 8 + row_a + 2);
      }
    }

    // Preload this lane's entire Q row (128 halfs = 16 uint4s) ONCE into registers.
    uint4 q_reg[16];
    if (wm < kHeadGroups) {
#pragma unroll
      for (int qi = 0; qi < 16; ++qi) {
        q_reg[qi] = lane_has_q
                        ? __ldg(reinterpret_cast<const uint4*>(q_ptr) + qi)
                        : make_uint4(0u, 0u, 0u, 0u);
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
      // 3. Score dense 8-block (64-key) owned tiles via HMMA884 (2x uint4 16B loads + PRMT!).
      for (int32_t o0 = 0; o0 < n_owned; o0 += 8) {
        const int32_t cnt_blk = min(8, n_owned - o0);
        const int32_t n_keys = cnt_blk * 8;
        uint4 raw_buf[2];
        float sc_buf[2];
        bool ok_buf[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
          ok_buf[u] = false;
          raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
          sc_buf[u] = 0.0f;
          if (j < n_keys) {
            const int bi_loc = o0 + (j >> 3), off8 = j & 7;
            const int32_t gcol = s_own_cb[bi_loc] * 8 + off8;
            if (gcol < vis) {
              const int32_t rib =
                  (p_shift >= 0) ? (gcol & p_mask) : (gcol % page_size_comp);
              const int64_t row_idx =
                  static_cast<int64_t>(s_own_pb[bi_loc]) * page_size_comp + rib;
              raw_buf[u] = __ldg(reinterpret_cast<const uint4*>(
                  k_idx_cache_i8 + row_idx * kD + c));
              sc_buf[u] = __ldg(k_idx_scales_fp32 + row_idx * 2 + (c >> 6));
              ok_buf[u] = true;
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
          if (ok_buf[u]) {
            *reinterpret_cast<uint4*>(&ks[j][c]) = idx_dequant_i8x8_fast(
                make_uint2(raw_buf[u].x, raw_buf[u].y), sc_buf[u]);
            *reinterpret_cast<uint4*>(&ks[j][c + 8]) = idx_dequant_i8x8_fast(
                make_uint2(raw_buf[u].z, raw_buf[u].w), sc_buf[u]);
          } else {
            *reinterpret_cast<uint4*>(&ks[j][c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&ks[j][c + 8]) = make_uint4(0u, 0u, 0u, 0u);
          }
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
          s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
          s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
          s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
          if constexpr (kH >= 8) {
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
            s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
          }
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
}

#undef MLA_IDX4_MMA_8N8K4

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
  const bool reuse_owned = ((desc->q_is_ag_layout & 0x10) != 0);
  const int32_t q_layout = desc->q_is_ag_layout & 0xF;
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_i8 || !desc->k_idx_scales_fp32 ||
      !desc->q_weights_fp32 || !desc->block_table || !desc->token_to_seq ||
      !desc->positions || !desc->out_scores_fp16 ||
      (desc->idx_heads != 4 && desc->idx_heads != 8 && desc->idx_heads != 32) ||
      desc->page_size_comp <= 0 || desc->max_blocks_per_seq <= 0 ||
      (desc->ratio != 1 && desc->ratio != 2) ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size ||
      (q_layout != 0 && dcp_size > 1 && (desc->idx_heads % dcp_size) != 0)) {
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
  if (mode_b &&
      (desc->num_cand_blocks <= 0 || (desc->page_size_comp % 8) != 0)) {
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
        (desc->num_rows >= 64)
            ? 4
            : ((desc->num_rows >= 16) ? 8 : ((desc->num_rows <= 8) ? 16 : 32));
    const dim3 grid(
        static_cast<unsigned int>(std::min<int32_t>(max_x, target_x)),
        static_cast<unsigned int>(std::min<int32_t>(desc->num_rows, 65535)));
    auto launch_b = [&](auto fn) {
      fn<<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->cand_blocks,
          static_cast<__half*>(desc->out_scores_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq, desc->ratio,
          desc->score_stride, desc->num_cand_blocks, dcp_size, dcp_mask,
          dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, q_layout);
    };
    if (desc->idx_heads == 32) {
      launch_b(mla_index_score_int8_mode_b_kernel<32>);
    } else if (desc->idx_heads == 8) {
      launch_b(mla_index_score_int8_mode_b_kernel<8>);
    } else {
      launch_b(mla_index_score_int8_mode_b_kernel<4>);
    }
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_b)");
  }

  // Mode A Step 0: Compact DCP-owned logical blocks per sequence (skip when reused!).
  if (!reuse_owned) {
    const int32_t scan_blocks = std::min<int32_t>(
        desc->max_blocks_per_seq,
        (desc->max_comp_len + desc->page_size_comp - 1) / desc->page_size_comp);
    mla_dcp_compact_blocks_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                    1024, 0, cu_stream>>>(
        desc->block_table, desc->out_owned_lb, desc->out_owned_counts,
        desc->num_seqs, desc->max_blocks_per_seq, scan_blocks,
        desc->max_owned_blocks, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(compact)");
    if (st != ONECAT_OK) return st;
  }

  static std::atomic<uint32_t> mode_a_carve_mask{0u};
  const uint32_t dbit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (dbit == 0u ||
      (mode_a_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<32, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<32, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<8, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<8, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<4, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_kernel<4, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_h4_kernel<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_h4_kernel<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (dbit != 0u) {
      mode_a_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
    }
  }

  // Split Y per sequence for multi-seq decode (M<=64) so each CTA loads `ks` ONCE;
  // for H=4 fast path with M<=16, raise gx cap to 320 so 128K-135K owned keys
  // (<=264 tiles of 128) run 1 tile/CTA with zero 2nd-wave tail imbalance!
  const bool use_h4_fast =
      (desc->idx_heads == 4 && (q_layout == 0 || dcp_size <= 1));
  const int32_t t_tile =
      (desc->num_rows <= 64 && desc->num_seqs > 1)
          ? std::max<int32_t>(
                1, (desc->num_rows + desc->num_seqs - 1) / desc->num_seqs)
          : 64;
  const int32_t max_gx =
      std::max<int32_t>(1, (desc->score_stride + 127) / 128);
  const int32_t gx =
      std::min<int32_t>(max_gx, (desc->num_rows <= 64) ? 160 : 640);
  const int32_t gy = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + t_tile - 1) / t_tile, 65535));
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
        desc->phys_dummy_block, q_layout, t_tile);
  };
  auto* bm_h = static_cast<__half*>(desc->out_blk_max_fp16);
  if (desc->idx_heads == 32) {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_kernel<32, true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_kernel<32, false>, nullptr);
  } else if (desc->idx_heads == 8) {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_kernel<8, true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_kernel<8, false>, nullptr);
  } else if (use_h4_fast) {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_h4_kernel<true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_h4_kernel<false>, nullptr);
  } else {
    if (emit_bm) launch_a(mla_index_score_int8_mode_a_kernel<4, true>, bm_h);
    else launch_a(mla_index_score_int8_mode_a_kernel<4, false>, nullptr);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_a)");
}

}  // extern "C"
