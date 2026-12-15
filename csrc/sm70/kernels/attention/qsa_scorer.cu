// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: QSA Paged Indexer Scorer (#1789 4-Warp
// Zero-Spill). Implements 4-warp (128-thread) SM70 paged index scoring with
// exact left-to-right ordered head reduction of ReLU(q_h . k) and optional O(N)
// radix-select + bitonic lexicographic top-K selection. STRICT HYGIENE: Zero
// Torch / ATen / c10 / Python headers. Zero env-var lookups. Zero local-memory
// stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "../common/sm70_common.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::float_to_ordered_u32;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// Volta SM70 HMMA884 Multi-Query QSA Scorer: idx_heads == 4, idx_dim == 128
// Absorbed from v1.6.1 qsa_indexer_sm70.cu (mqa_multiquery).
// Reuses each 32-key tile across 8 query tokens (32 Q heads) via TensorCore
// mma.sync.m8n8k4 -> 8x less K HBM2 traffic, exact left-to-right ReLU head sum,
// optional runtime min_sparse_cblocks early-exit for CUDA Graph short contexts,
// LOCAL == 0, STACK == 0, regs <= 64.
// ============================================================================

#define QSA_SCORER_MMA(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <bool kGatedSkip, bool kSharded = false>
__global__ __launch_bounds__(128, 3) void qsa_score_4h_128d_hmma_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size, int32_t page_shift, int32_t page_mask,
    int32_t max_pages, int32_t min_sparse_cblocks, int32_t shard_rank = 0,
    int32_t shard_count = 1) {
  constexpr int kDim = 128;
  constexpr int kLd = 136;

  __shared__ __align__(16) __half s_q[32][kLd];
  __shared__ __align__(16) __half s_k[4][8][kLd];
  __shared__ int32_t s_meta[4];  // [0]=same_seq, [1]=seq, [2]=visible

  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t tm = min(8, num_rows - row_base);
  if (tm <= 0) return;

  const int32_t total_cols = max_pages * page_size;
  const int32_t global_col_tiles = (total_cols + 31) >> 5;
  const int32_t local_col_tiles =
      kSharded ? ((global_col_tiles + shard_count - 1) / shard_count)
               : global_col_tiles;
  const int32_t out_stride = kSharded ? (local_col_tiles * 32) : total_cols;
  const int32_t blk_step = static_cast<int32_t>(gridDim.y);
  const int32_t start_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  auto to_global_blk = [&](int32_t lb) -> int32_t {
    return kSharded ? (lb * shard_count + shard_rank) : lb;
  };
  auto to_local_vis_tiles = [&](int32_t vis) -> int32_t {
    const int32_t gv = (vis + 31) >> 5;
    if constexpr (!kSharded) {
      return gv;
    } else {
      return (gv > shard_rank)
                 ? ((gv - 1 - shard_rank) / shard_count + 1)
                 : 0;
    }
  };

  if (tid == 0) {
    const int32_t s0 = __ldg(token_to_seq + row_base);
    int32_t same = 1;
    int32_t max_vis = 0;
    for (int i = 0; i < tm; ++i) {
      const int32_t si = __ldg(token_to_seq + row_base + i);
      if (si != s0) same = 0;
      const int32_t raw_v = (si >= 0) ? __ldg(seq_lens + si) : 0;
      const int32_t v =
          (raw_v < 0) ? 0 : ((raw_v > total_cols) ? total_cols : raw_v);
      if (v > max_vis) max_vis = v;
    }
    s_meta[0] = same;
    s_meta[1] = s0;
    s_meta[2] = max_vis;
  }
  __syncthreads();

  const bool same_seq = (s_meta[0] != 0);
  const int32_t seq0 = s_meta[1];
  const int32_t max_vis = s_meta[2];

  // Runtime CUDA-Graph early exit when sequence fits inside dense QSA budget!
  if constexpr (kGatedSkip) {
    if (max_vis <= min_sparse_cblocks ||
        to_global_blk(start_blk) * 32 >= max_vis) {
      return;
    }
  }

  if (same_seq) {
    const int32_t visible = max_vis;
    const int32_t* seq_blocks =
        (seq0 >= 0) ? (block_table + static_cast<int64_t>(seq0) * max_pages)
                    : nullptr;
    const int key_sub = lane >> 2;  // 0..7
    const int vec_sub = lane & 3;   // 0..3

    auto load_tile_keys = [&](int32_t blk_x, uint4 (&kv_out)[4],
                              int& valid_out) {
      const int32_t col_k = to_global_blk(blk_x) * 32 + warp * 8 + key_sub;
      int ok = 0;
      if (col_k < visible && seq_blocks != nullptr) {
        const int32_t lp =
            (page_shift >= 0) ? (col_k >> page_shift) : (col_k / page_size);
        const int32_t po =
            (page_shift >= 0) ? (col_k & page_mask) : (col_k - lp * page_size);
        const int32_t phys = (lp < max_pages) ? __ldg(seq_blocks + lp) : -1;
        if (phys >= 0) {
          ok = 1;
          const __half* kp =
              k_idx_cache +
              (static_cast<int64_t>(phys) * page_size + po) * kDim;
#pragma unroll
          for (int p4 = 0; p4 < 4; ++p4) {
            const int d8 = (p4 * 4 + vec_sub) * 8;
            kv_out[p4] = __ldg(reinterpret_cast<const uint4*>(kp + d8));
          }
        }
      }
      valid_out = ok;
      if (!ok) {
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) {
          kv_out[p4] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    // Issue Tile-0 cold-HBM K loads before staging s_q (persistent across all
    // column tiles assigned to this CTA!).
    uint4 kv[4];
    int kv_valid = 0;
    const bool has_vis_tile0 = (to_global_blk(start_blk) * 32 < visible);
    if (has_vis_tile0) {
      load_tile_keys(start_blk, kv, kv_valid);
    }

    // Load up to 8x4 = 32 Q heads [32, 128] into s_q ONCE per CTA!
    if (has_vis_tile0) {
      const int total_q_u4 = tm * 4 * 16;  // <= 512
      for (int idx = tid; idx < total_q_u4; idx += 128) {
        const int qh_all = idx >> 4;
        const int d8 = (idx & 15) * 8;
        const __half* qp =
            q_idx + static_cast<int64_t>(row_base * 4 + qh_all) * kDim + d8;
        *reinterpret_cast<uint4*>(&s_q[qh_all][d8]) =
            __ldg(reinterpret_cast<const uint4*>(qp));
      }
      __syncthreads();
    }

    const int quad = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qhead = quad * 8 + r;
    const int qrow = qhead >> 2;
    const int32_t vis_tiles = to_local_vis_tiles(visible);
    const int32_t loop_tiles = kGatedSkip ? vis_tiles : local_col_tiles;

    // Persistent column-tile loop: each warp owns its own s_k[warp], so only
    // __syncwarp() is needed per tile (zero __syncthreads() in loop!).
    for (int32_t blk_x = start_blk; blk_x < loop_tiles; blk_x += blk_step) {
      const int32_t g_col_base = to_global_blk(blk_x) * 32;
      const int32_t l_col_base = blk_x * 32;
      if (g_col_base >= visible) {
        // Only reached when !kGatedSkip: fill out-of-range scores with -INF.
        for (int idx = tid; idx < tm * 32; idx += 128) {
          const int rloc = idx >> 5;
          const int32_t off = idx & 31;
          if (g_col_base + off < total_cols) {
            out_scores[static_cast<int64_t>(row_base + rloc) * out_stride +
                       l_col_base + off] = -INFINITY;
          }
        }
        continue;
      }

      const bool key_valid = (__shfl_sync(0xffffffffu, kv_valid, r * 4) != 0);
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        const int d8 = (p4 * 4 + vec_sub) * 8;
        *reinterpret_cast<uint4*>(&s_k[warp][key_sub][d8]) = kv[p4];
      }
      __syncwarp();

      uint4 kv_next[4];
      int kv_valid_next = 0;
      const int32_t next_blk_x = blk_x + blk_step;
      if (next_blk_x < vis_tiles) {
        load_tile_keys(next_blk_x, kv_next, kv_valid_next);
      }

      float acc[8] = {};
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const uint4 a = *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16]);
        const uint4 b =
            *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16 + 8]);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
        if (qrow < tm) {
          lo = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16]);
          hi = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16 + 8]);
        }
        QSA_SCORER_MMA(acc, a.x, a.y, lo.x, lo.y);
        QSA_SCORER_MMA(acc, a.z, a.w, lo.z, lo.w);
        QSA_SCORER_MMA(acc, b.x, b.y, hi.x, hi.y);
        QSA_SCORER_MMA(acc, b.z, b.w, hi.z, hi.w);
      }

#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int i = p * 4 + k * 2;
          const float h0 = fmaxf(acc[i], 0.0f);
          const float h1 = fmaxf(acc[i + 1], 0.0f);
          const float h2 = __shfl_xor_sync(0xffffffffu, h0, 2);
          const float h3 = __shfl_xor_sync(0xffffffffu, h1, 2);
          const float sum = __fadd_rn(__fadd_rn(__fadd_rn(h0, h1), h2), h3);
          const int local = quad * 2 + p;
          const int32_t col_in_tile =
              warp * 8 + k * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int32_t g_col = g_col_base + col_in_tile;
          const int32_t l_col = l_col_base + col_in_tile;
          const int key_lane = (lane & ~3) | (k * 2 + (lane & 1));
          const bool valid =
              __shfl_sync(0xffffffffu, static_cast<int>(key_valid), key_lane);
          if ((lane & 2) == 0 && local < tm && g_col < total_cols) {
            if constexpr (kGatedSkip) {
              if (g_col < visible) {
                out_scores[static_cast<int64_t>(row_base + local) * out_stride +
                           l_col] = valid ? sum : -INFINITY;
              }
            } else {
              out_scores[static_cast<int64_t>(row_base + local) * out_stride +
                         l_col] = (g_col < visible && valid) ? sum : -INFINITY;
            }
          }
        }
      }

      if (next_blk_x < vis_tiles) {
        __syncwarp();
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) kv[p4] = kv_next[p4];
        kv_valid = kv_valid_next;
      }
    }
    return;
  }

  // Fallback for heterogeneous row-groups (different sequences within 8 rows).
  for (int rloc = 0; rloc < tm; ++rloc) {
    const int32_t row = row_base + rloc;
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t raw_v = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
    const int32_t visible =
        (raw_v < 0) ? 0 : ((raw_v > total_cols) ? total_cols : raw_v);
    if constexpr (kGatedSkip) {
      if (visible <= min_sparse_cblocks ||
          to_global_blk(start_blk) * 32 >= visible) {
        continue;
      }
    }
    const __half* q_row = q_idx + static_cast<int64_t>(row) * (4 * kDim);
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row) + tid);
    *reinterpret_cast<uint2*>(&s_q[0][0] + tid * 4) = qv;
    __syncthreads();

    const int32_t* seq_blocks =
        (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_pages)
                   : nullptr;
    float* out_row = out_scores + static_cast<int64_t>(row) * out_stride;
    const uint2 q0_r = *reinterpret_cast<const uint2*>(&s_q[0][0] + lane * 4);
    const uint2 q1_r =
        *reinterpret_cast<const uint2*>(&s_q[0][0] + kDim + lane * 4);
    const uint2 q2_r =
        *reinterpret_cast<const uint2*>(&s_q[0][0] + 2 * kDim + lane * 4);
    const uint2 q3_r =
        *reinterpret_cast<const uint2*>(&s_q[0][0] + 3 * kDim + lane * 4);
    const half2 q0_01 = *reinterpret_cast<const half2*>(&q0_r.x);
    const half2 q0_23 = *reinterpret_cast<const half2*>(&q0_r.y);
    const half2 q1_01 = *reinterpret_cast<const half2*>(&q1_r.x);
    const half2 q1_23 = *reinterpret_cast<const half2*>(&q1_r.y);
    const half2 q2_01 = *reinterpret_cast<const half2*>(&q2_r.x);
    const half2 q2_23 = *reinterpret_cast<const half2*>(&q2_r.y);
    const half2 q3_01 = *reinterpret_cast<const half2*>(&q3_r.x);
    const half2 q3_23 = *reinterpret_cast<const half2*>(&q3_r.y);

    const int32_t vis_tiles = to_local_vis_tiles(visible);
    const int32_t loop_tiles = kGatedSkip ? vis_tiles : local_col_tiles;
    for (int32_t blk_x = start_blk; blk_x < loop_tiles; blk_x += blk_step) {
      const int32_t g_col_base = to_global_blk(blk_x) * 32;
      const int32_t l_col_base = blk_x * 32;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int32_t col_in_tile = step * 4 + warp;
        const int32_t g_col = g_col_base + col_in_tile;
        const int32_t l_col = l_col_base + col_in_tile;
        if (g_col >= total_cols) continue;
        if (g_col >= visible || seq_blocks == nullptr) {
          if constexpr (!kGatedSkip) {
            if (lane == 0) out_row[l_col] = -INFINITY;
          }
          continue;
        }
        const int32_t lp =
            (page_shift >= 0) ? (g_col >> page_shift) : (g_col / page_size);
        const int32_t po =
            (page_shift >= 0) ? (g_col & page_mask) : (g_col - lp * page_size);
        const int32_t phys = __ldg(seq_blocks + lp);
        if (phys < 0) {
          if (lane == 0) out_row[l_col] = -INFINITY;
          continue;
        }
        const int64_t k_off =
            (static_cast<int64_t>(phys) * page_size + po) * kDim + lane * 4;
        const uint2 kv =
            __ldg(reinterpret_cast<const uint2*>(k_idx_cache + k_off));
        const half2 k01 = *reinterpret_cast<const half2*>(&kv.x);
        const half2 k23 = *reinterpret_cast<const half2*>(&kv.y);
        const float k0 = __low2float(k01), k1 = __high2float(k01);
        const float k2 = __low2float(k23), k3 = __high2float(k23);
        float d0 = warp_reduce_sum(
            fmaf(__low2float(q0_01), k0,
                 fmaf(__high2float(q0_01), k1,
                      fmaf(__low2float(q0_23), k2, __high2float(q0_23) * k3))));
        float d1 = warp_reduce_sum(
            fmaf(__low2float(q1_01), k0,
                 fmaf(__high2float(q1_01), k1,
                      fmaf(__low2float(q1_23), k2, __high2float(q1_23) * k3))));
        float d2 = warp_reduce_sum(
            fmaf(__low2float(q2_01), k0,
                 fmaf(__high2float(q2_01), k1,
                      fmaf(__low2float(q2_23), k2, __high2float(q2_23) * k3))));
        float d3 = warp_reduce_sum(
            fmaf(__low2float(q3_01), k0,
                 fmaf(__high2float(q3_01), k1,
                      fmaf(__low2float(q3_23), k2, __high2float(q3_23) * k3))));
        if (lane == 0) {
          out_row[l_col] =
              ((fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f)) + fmaxf(d2, 0.0f)) +
              fmaxf(d3, 0.0f);
        }
      }
    }
    __syncthreads();
  }
}

#undef QSA_SCORER_MMA

// ============================================================================
// Specialized 4-Warp Zero-Spill QSA Scorer: idx_heads == 4, idx_dim == 128
// (#1789 — used for tiny num_rows < 4)
// ============================================================================

__global__ __launch_bounds__(128, 4) void qsa_score_4h_128d_4warp_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size, int32_t max_pages) {
  constexpr int kWarps = 4;
  constexpr int kColsPerCta = 32;  // 4 warps x 8 columns/warp
  constexpr int kDim = 128;

  __shared__ alignas(16) __half s_q[4][kDim];

  const int32_t tile_col_start = static_cast<int32_t>(blockIdx.x) * kColsPerCta;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t total_cols = max_pages * page_size;
  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
       row += static_cast<int32_t>(gridDim.y)) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t raw_visible = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
    const int32_t visible =
        (raw_visible < 0)
            ? 0
            : ((raw_visible > total_cols) ? total_cols : raw_visible);

    // Cooperatively stage q_idx[row, 0..3, 0..127] into 1 KiB shared memory.
    const __half* q_row = q_idx + static_cast<int64_t>(row) * (4 * kDim);
    {
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row) + tid);
      *reinterpret_cast<uint2*>(&s_q[0][0] + tid * 4) = qv;
    }
    __syncthreads();

    const int32_t* seq_blocks =
        (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_pages)
                   : nullptr;
    float* out_row = out_scores + static_cast<int64_t>(row) * total_cols;

    const uint2 q0_raw = *reinterpret_cast<const uint2*>(&s_q[0][lane * 4]);
    const uint2 q1_raw = *reinterpret_cast<const uint2*>(&s_q[1][lane * 4]);
    const uint2 q2_raw = *reinterpret_cast<const uint2*>(&s_q[2][lane * 4]);
    const uint2 q3_raw = *reinterpret_cast<const uint2*>(&s_q[3][lane * 4]);

    const half2 q0_01 = *reinterpret_cast<const half2*>(&q0_raw.x);
    const half2 q0_23 = *reinterpret_cast<const half2*>(&q0_raw.y);
    const half2 q1_01 = *reinterpret_cast<const half2*>(&q1_raw.x);
    const half2 q1_23 = *reinterpret_cast<const half2*>(&q1_raw.y);
    const half2 q2_01 = *reinterpret_cast<const half2*>(&q2_raw.x);
    const half2 q2_23 = *reinterpret_cast<const half2*>(&q2_raw.y);
    const half2 q3_01 = *reinterpret_cast<const half2*>(&q3_raw.x);
    const half2 q3_23 = *reinterpret_cast<const half2*>(&q3_raw.y);

#pragma unroll
    for (int step = 0; step < (kColsPerCta / kWarps); ++step) {
      const int32_t col = tile_col_start + step * kWarps + warp;
      if (col >= total_cols) {
        continue;
      }
      if (col >= visible || seq_blocks == nullptr) {
        if (lane == 0) {
          out_row[col] = -INFINITY;
        }
        continue;
      }

      const int32_t logical_page = col / page_size;
      const int32_t page_off = col - logical_page * page_size;
      const int32_t phys_block = __ldg(seq_blocks + logical_page);
      if (phys_block < 0) {
        if (lane == 0) {
          out_row[col] = -INFINITY;
        }
        continue;
      }

      const int64_t k_off =
          (static_cast<int64_t>(phys_block) * page_size + page_off) * kDim +
          lane * 4;
      const uint2 kv =
          __ldg(reinterpret_cast<const uint2*>(k_idx_cache + k_off));
      const half2 k01 = *reinterpret_cast<const half2*>(&kv.x);
      const half2 k23 = *reinterpret_cast<const half2*>(&kv.y);
      const float k0 = __low2float(k01);
      const float k1 = __high2float(k01);
      const float k2 = __low2float(k23);
      const float k3 = __high2float(k23);

      float d0 =
          fmaf(__low2float(q0_01), k0,
               fmaf(__high2float(q0_01), k1,
                    fmaf(__low2float(q0_23), k2, __high2float(q0_23) * k3)));
      float d1 =
          fmaf(__low2float(q1_01), k0,
               fmaf(__high2float(q1_01), k1,
                    fmaf(__low2float(q1_23), k2, __high2float(q1_23) * k3)));
      float d2 =
          fmaf(__low2float(q2_01), k0,
               fmaf(__high2float(q2_01), k1,
                    fmaf(__low2float(q2_23), k2, __high2float(q2_23) * k3)));
      float d3 =
          fmaf(__low2float(q3_01), k0,
               fmaf(__high2float(q3_01), k1,
                    fmaf(__low2float(q3_23), k2, __high2float(q3_23) * k3)));

      d0 = warp_reduce_sum(d0);
      d1 = warp_reduce_sum(d1);
      d2 = warp_reduce_sum(d2);
      d3 = warp_reduce_sum(d3);

      if (lane == 0) {
        // Exact left-to-right head reduction order (#1789).
        const float r0 = fmaxf(d0, 0.0f);
        const float r1 = fmaxf(d1, 0.0f);
        const float r2 = fmaxf(d2, 0.0f);
        const float r3 = fmaxf(d3, 0.0f);
        out_row[col] = ((r0 + r1) + r2) + r3;
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// General 4-Warp Zero-Spill QSA Scorer: Arbitrary idx_heads & idx_dim
// ============================================================================

__global__ __launch_bounds__(128, 4) void qsa_score_general_4warp_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t idx_dim, int32_t page_size,
    int32_t max_pages) {
  constexpr int kWarps = 4;
  constexpr int kColsPerCta = 32;

  const int32_t tile_col_start = static_cast<int32_t>(blockIdx.x) * kColsPerCta;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t total_cols = max_pages * page_size;
  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
       row += static_cast<int32_t>(gridDim.y)) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t raw_visible = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
    const int32_t visible =
        (raw_visible < 0)
            ? 0
            : ((raw_visible > total_cols) ? total_cols : raw_visible);

    const int32_t* seq_blocks =
        (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_pages)
                   : nullptr;
    const __half* q_row =
        q_idx + static_cast<int64_t>(row) * idx_heads * idx_dim;
    float* out_row = out_scores + static_cast<int64_t>(row) * total_cols;

    for (int step = 0; step < (kColsPerCta / kWarps); ++step) {
      const int32_t col = tile_col_start + step * kWarps + warp;
      if (col >= total_cols) {
        continue;
      }
      if (col >= visible || seq_blocks == nullptr) {
        if (lane == 0) {
          out_row[col] = -INFINITY;
        }
        continue;
      }

      const int32_t logical_page = col / page_size;
      const int32_t page_off = col - logical_page * page_size;
      const int32_t phys_block = __ldg(seq_blocks + logical_page);
      if (phys_block < 0) {
        if (lane == 0) {
          out_row[col] = -INFINITY;
        }
        continue;
      }

      const __half* k_ptr =
          k_idx_cache +
          (static_cast<int64_t>(phys_block) * page_size + page_off) * idx_dim;

      // Exact left-to-right ordered head sum.
      float acc = 0.0f;
      for (int32_t h = 0; h < idx_heads; ++h) {
        const __half* q_h = q_row + static_cast<int64_t>(h) * idx_dim;
        float dot = 0.0f;
        for (int32_t d = lane; d < idx_dim; d += 32) {
          dot = fmaf(__half2float(__ldg(q_h + d)),
                     __half2float(__ldg(k_ptr + d)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
          acc += fmaxf(dot, 0.0f);
        }
      }
      if (lane == 0) {
        out_row[col] = acc;
      }
    }
  }
}

// ============================================================================
// Exact Per-Row Top-K Selection (4-Pass Radix Select + Lexicographic Bitonic)
// Zero local memory (LOCAL == 0, STACK == 0), O(total_cols) regardless of topk.
// ============================================================================

__global__ __launch_bounds__(256, 2) void qsa_row_topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ out_topk,
    int32_t total_cols, int32_t topk) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kMaxSortPow2 = 2048;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_shared_state[4];  // [0]=bucket, [1]=rem, [2]=write_cnt
  __shared__ uint32_t s_sort_keys[kMaxSortPow2];
  __shared__ int32_t s_sort_idx[kMaxSortPow2];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t raw_visible = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
  const int32_t visible =
      (raw_visible < 0)
          ? 0
          : ((raw_visible > total_cols) ? total_cols : raw_visible);
  const int32_t k_eff = (topk < visible) ? topk : visible;

  int32_t* out_row = out_topk + static_cast<int64_t>(row) * topk;
  if (k_eff <= 0) {
    for (int32_t i = tid; i < topk; i += kThreads) {
      out_row[i] = -1;
    }
    return;
  }

  const float* row_scores = scores + static_cast<int64_t>(row) * total_cols;

  // 1. 4-pass 8-bit MSB radix select to locate exact k_eff-th largest key.
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(k_eff);

  for (int32_t shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    for (int32_t col = tid; col < visible; col += kThreads) {
      const uint32_t key = float_to_ordered_u32(__ldg(row_scores + col));
      if ((key & prefix_mask) == prefix) {
        const uint32_t bucket = (key >> shift) & 0xFFu;
        atomicAdd(&s_hist[bucket], 1u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t running = 0u;
      uint32_t chosen = 0u;
      for (int32_t b = 255; b >= 0; --b) {
        const uint32_t c = s_hist[b];
        if (running + c >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        running += c;
      }
      s_shared_state[0] = chosen;
      s_shared_state[1] = rem - running;
    }
    __syncthreads();

    const uint32_t chosen = s_shared_state[0];
    rem = s_shared_state[1];
    prefix |= (chosen << shift);
    prefix_mask |= (0xFFu << shift);
  }

  const uint32_t pivot = prefix;
  const bool do_sort = (k_eff <= kMaxSortPow2);

  if (tid == 0) {
    s_shared_state[2] = 0u;
  }
  __syncthreads();

  // Helper lambda-free deterministic ballot scan:
  // Pass A: collect all col in [0..visible) with key > pivot in ascending col
  // order.
  for (int32_t base = 0; base < visible; base += kThreads) {
    const int32_t col = base + tid;
    uint32_t key = 0u;
    bool take = false;
    if (col < visible) {
      key = float_to_ordered_u32(__ldg(row_scores + col));
      take = (key > pivot);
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
      s_shared_state[3] = acc;
    }
    __syncthreads();

    const uint32_t write_base = s_shared_state[2];
    if (take) {
      const uint32_t pos = write_base + s_warp_counts[warp] + lane_off;
      if (pos < static_cast<uint32_t>(k_eff)) {
        if (do_sort) {
          s_sort_keys[pos] = key;
          s_sort_idx[pos] = col;
        } else {
          out_row[pos] = col;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t next = write_base + s_shared_state[3];
      s_shared_state[2] = (next > static_cast<uint32_t>(k_eff))
                              ? static_cast<uint32_t>(k_eff)
                              : next;
    }
    __syncthreads();
  }

  // Pass B: collect remaining (k_eff - count_gt) items with key == pivot
  // in strict ascending col order (lexicographic tie-breaking).
  for (int32_t base = 0;
       base < visible && s_shared_state[2] < static_cast<uint32_t>(k_eff);
       base += kThreads) {
    const int32_t col = base + tid;
    uint32_t key = 0u;
    bool take = false;
    if (col < visible) {
      key = float_to_ordered_u32(__ldg(row_scores + col));
      take = (key == pivot);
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
      s_shared_state[3] = acc;
    }
    __syncthreads();

    const uint32_t write_base = s_shared_state[2];
    if (take) {
      const uint32_t pos = write_base + s_warp_counts[warp] + lane_off;
      if (pos < static_cast<uint32_t>(k_eff)) {
        if (do_sort) {
          s_sort_keys[pos] = key;
          s_sort_idx[pos] = col;
        } else {
          out_row[pos] = col;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t next = write_base + s_shared_state[3];
      s_shared_state[2] = (next > static_cast<uint32_t>(k_eff))
                              ? static_cast<uint32_t>(k_eff)
                              : next;
    }
    __syncthreads();
  }

  // Optional in-smem bitonic sort: descending score, ascending col index.
  if (do_sort) {
    int32_t n_pow2 = 1;
    while (n_pow2 < k_eff) {
      n_pow2 <<= 1;
    }
    for (int32_t i = k_eff + tid; i < n_pow2; i += kThreads) {
      s_sort_keys[i] = 0u;  // strictly smaller than float_to_ordered_u32(-inf)
      s_sort_idx[i] = INT_MAX;
    }
    __syncthreads();

    for (int32_t k_sz = 2; k_sz <= n_pow2; k_sz <<= 1) {
      for (int32_t j = k_sz >> 1; j > 0; j >>= 1) {
        for (int32_t i = tid; i < n_pow2; i += kThreads) {
          const int32_t ixj = i ^ j;
          if (ixj > i) {
            const uint32_t ka = s_sort_keys[i];
            const int32_t ia = s_sort_idx[i];
            const uint32_t kb = s_sort_keys[ixj];
            const int32_t ib = s_sort_idx[ixj];
            const bool a_better = (ka > kb) || (ka == kb && ia < ib);
            const bool want_a_better = ((i & k_sz) == 0);
            if (want_a_better != a_better) {
              s_sort_keys[i] = kb;
              s_sort_idx[i] = ib;
              s_sort_keys[ixj] = ka;
              s_sort_idx[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }

    for (int32_t i = tid; i < k_eff; i += kThreads) {
      out_row[i] = s_sort_idx[i];
    }
  }

  for (int32_t i = k_eff + tid; i < topk; i += kThreads) {
    out_row[i] = -1;
  }
}

// Aligns persistent column-tile split count (`gridDim.y`) to 80-SM wave
// multiples on Tesla V100 when doing so reduces tail wave imbalance without
// over-splitting small `col_tiles` (leaves C1..C16 exact 240-CTA waves intact).
inline int32_t select_qsa_hmma_grid_x(int32_t row_groups, int32_t col_tiles) {
  int32_t base_gx = (row_groups > 0) ? (240 / row_groups) : 1;
  if (base_gx < 1) base_gx = 1;
  if (base_gx > col_tiles) base_gx = col_tiles;
  if (row_groups <= 0 || col_tiles <= 1 ||
      (static_cast<int64_t>(row_groups) * base_gx) % 80 == 0) {
    return base_gx;
  }
  const int32_t max_gx = std::min<int32_t>(
      col_tiles,
      std::max<int32_t>(base_gx, std::min<int32_t>(col_tiles / 8, base_gx + 8)));
  int32_t best_gx = base_gx;
  int64_t best_cost = INT64_MAX;
  for (int32_t gx = base_gx; gx <= max_gx; ++gx) {
    const int64_t total_ctas =
        static_cast<int64_t>(row_groups) * static_cast<int64_t>(gx);
    const int64_t waves = (total_ctas + 79) / 80;
    const int64_t tiles_per_cta = (col_tiles + gx - 1) / gx;
    const int64_t cost = waves * (tiles_per_cta + 1);
    if (cost < best_cost) {
      best_cost = cost;
      best_gx = gx;
    }
  }
  return best_gx;
}

}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_index_score(OnecatSession sess,
                                    const OnecatQsaScorerDesc* desc,
                                    OnecatStream stream) {
  (void)sess;
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_qsa_index_score: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows < 0 || desc->idx_heads <= 0 || desc->idx_dim <= 0 ||
      desc->page_size <= 0 || desc->max_pages < 0 || desc->topk < 0) {
    onecat::detail::set_last_error(
        "onecat_qsa_index_score: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->max_pages == 0) {
    return ONECAT_OK;
  }
  if (desc->q_idx == nullptr || desc->k_idx_cache == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->out_scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_index_score: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->topk > 0 && desc->out_topk_indices == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_index_score: topk > 0 requires out_topk_indices");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t col_tiles = (total_cols + 31) / 32;
  int32_t page_shift = -1;
  if ((desc->page_size & (desc->page_size - 1)) == 0) {
    page_shift = 0;
    for (int32_t tmp = desc->page_size; tmp > 1; tmp >>= 1) ++page_shift;
  }
  const int32_t page_mask = desc->page_size - 1;
  const dim3 grid(
      static_cast<unsigned int>(col_tiles),
      static_cast<unsigned int>(std::min<int32_t>(desc->num_rows, 65535)));
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->idx_heads == 4 && desc->idx_dim == 128 && desc->num_rows >= 4) {
    const int32_t row_groups = (desc->num_rows + 7) / 8;
    const int32_t grid_x = select_qsa_hmma_grid_x(row_groups, col_tiles);
    const dim3 hmma_grid(static_cast<unsigned int>(row_groups),
                         static_cast<unsigned int>(grid_x));
    qsa_score_4h_128d_hmma_kernel<false><<<hmma_grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx),
        static_cast<const __half*>(desc->k_idx_cache), desc->block_table,
        desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
        desc->page_size, page_shift, page_mask, desc->max_pages, 0);
  } else if (desc->idx_heads == 4 && desc->idx_dim == 128) {
    qsa_score_4h_128d_4warp_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx),
        static_cast<const __half*>(desc->k_idx_cache), desc->block_table,
        desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
        desc->page_size, desc->max_pages);
  } else {
    qsa_score_general_4warp_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx),
        static_cast<const __half*>(desc->k_idx_cache), desc->block_table,
        desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
        desc->idx_heads, desc->idx_dim, desc->page_size, desc->max_pages);
  }

  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(),
                                               "onecat_qsa_index_score(score)");
  if (st != ONECAT_OK) {
    return st;
  }

  if (desc->topk > 0 && desc->out_topk_indices != nullptr) {
    qsa_row_topk_kernel<<<static_cast<unsigned int>(desc->num_rows), 256, 0,
                          cu_stream>>>(desc->out_scores, desc->token_to_seq,
                                       desc->seq_lens, desc->out_topk_indices,
                                       total_cols, desc->topk);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_qsa_index_score(topk)");
  }

  return ONECAT_OK;
}

OnecatStatus onecat_qsa_index_score_gated(OnecatSession sess,
                                          const OnecatQsaScorerDesc* desc,
                                          int32_t min_sparse_cblocks,
                                          OnecatStream stream) {
  if (desc == nullptr || desc->idx_heads != 4 || desc->idx_dim != 128 ||
      desc->num_rows < 0 || desc->page_size <= 0 || desc->max_pages < 0) {
    onecat::detail::set_last_error("onecat_qsa_index_score_gated: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->max_pages == 0) {
    return ONECAT_OK;
  }
  if (desc->q_idx == nullptr || desc->k_idx_cache == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->out_scores == nullptr) {
    onecat::detail::set_last_error("onecat_qsa_index_score_gated: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_index_score_gated");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t col_tiles = (total_cols + 31) / 32;
  int32_t page_shift = -1;
  if ((desc->page_size & (desc->page_size - 1)) == 0) {
    page_shift = 0;
    for (int32_t tmp = desc->page_size; tmp > 1; tmp >>= 1) ++page_shift;
  }
  const int32_t page_mask = desc->page_size - 1;
  const int32_t row_groups = (desc->num_rows + 7) / 8;
  const int32_t grid_x = select_qsa_hmma_grid_x(row_groups, col_tiles);
  const dim3 hmma_grid(static_cast<unsigned int>(row_groups),
                       static_cast<unsigned int>(grid_x));
  qsa_score_4h_128d_hmma_kernel<true><<<hmma_grid, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_idx),
      static_cast<const __half*>(desc->k_idx_cache), desc->block_table,
      desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
      desc->page_size, page_shift, page_mask, desc->max_pages,
      min_sparse_cblocks);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_index_score_gated");
}

OnecatStatus onecat_qsa_index_score_sharded(OnecatSession sess,
                                            const OnecatQsaScorerDesc* desc,
                                            int32_t min_sparse_cblocks,
                                            int32_t shard_rank,
                                            int32_t shard_count,
                                            OnecatStream stream) {
  if (desc == nullptr || desc->idx_heads != 4 || desc->idx_dim != 128 ||
      desc->num_rows < 0 || desc->page_size <= 0 || desc->max_pages < 0 ||
      shard_count <= 0 || shard_rank < 0 || shard_rank >= shard_count) {
    onecat::detail::set_last_error(
        "onecat_qsa_index_score_sharded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->max_pages == 0) {
    return ONECAT_OK;
  }
  if (desc->q_idx == nullptr || desc->k_idx_cache == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->out_scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_index_score_sharded: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_index_score_sharded");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t global_col_tiles = (total_cols + 31) / 32;
  const int32_t local_col_tiles =
      (global_col_tiles + shard_count - 1) / shard_count;
  if (local_col_tiles <= 0) {
    return ONECAT_OK;
  }
  int32_t page_shift = -1;
  if ((desc->page_size & (desc->page_size - 1)) == 0) {
    page_shift = 0;
    for (int32_t tmp = desc->page_size; tmp > 1; tmp >>= 1) ++page_shift;
  }
  const int32_t page_mask = desc->page_size - 1;
  const int32_t row_groups = (desc->num_rows + 7) / 8;
  const int32_t grid_x = select_qsa_hmma_grid_x(row_groups, local_col_tiles);
  const dim3 hmma_grid(static_cast<unsigned int>(row_groups),
                       static_cast<unsigned int>(grid_x));
  qsa_score_4h_128d_hmma_kernel<true, true><<<hmma_grid, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_idx),
      static_cast<const __half*>(desc->k_idx_cache), desc->block_table,
      desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
      desc->page_size, page_shift, page_mask, desc->max_pages,
      min_sparse_cblocks, shard_rank, shard_count);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_index_score_sharded");
}

}  // extern "C"
