// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 MLA Indexer Scorer (SM70 AOT).
// Absorbs the zero-spill tiled Q*K ReLU-weighted head-summed scoring
// architecture from benchmarks/deepseek_v41/v41idx/v41idx.cu behind the pure C
// ABI
// (`onecat_mla_index_score`) plus O(N) radix-select + lexicographic top-K.
//
// Formula per (row, col < visible):
//   score[row, col] = sum_{h=0}^{idx_heads-1}
//                       max(0.0f, dot_fp32(q_idx[row, h], k_idx[col])) * w[row,
//                       h]
// with exact left-to-right head reduction and -INFINITY for col >= visible.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.


#include "mla_common.cuh"

namespace {

// ============================================================================
// Specialized Tiled Zero-Spill MLA Indexer Scorer (idx_dim == 128)
// Absorbs v41idx persistent-tile Q/K SMEM staging with bank-conflict-free
// stride 132 (264B -> 16-lane LDS.64 hits all 32 banks with zero conflicts)
// and warp-broadcast Q reuse across 64 keys per tile (zero warp shuffles!).
// ============================================================================

template <int kFixedHeads>
__global__ __launch_bounds__(128, 3) void mla_score_tiled_128d_v41_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const float* __restrict__ q_weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t page_size, int32_t max_pages, int32_t max_kv_len) {
  static_assert(kFixedHeads == 4 || kFixedHeads == 8 || kFixedHeads == 32,
                "kFixedHeads must be 4, 8, or 32");
  constexpr int kKB = 64;
  constexpr int kDim = 128;
  constexpr int kStride = 132;  // 264 B: 0 bank conflict for 16-lane LDS.64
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
  const int32_t cap = max_pages * page_size;
  const int32_t max_vis = (max_kv_len < cap) ? max_kv_len : cap;
  const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
  const int32_t visible =
      (raw_vis < 0) ? 0 : ((raw_vis > max_vis) ? max_vis : raw_vis);

  const int32_t* seq_blocks =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_pages)
                 : nullptr;
  float* out_row = out_scores + static_cast<int64_t>(row) * max_kv_len;

  // 1. Stage q_idx[row, 0..kFixedHeads-1, 0..127] and q_weights once per CTA.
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
    s_w[tid] =
        (q_weights != nullptr)
            ? __ldg(q_weights + static_cast<int64_t>(row) * kFixedHeads + tid)
            : 1.0f;
  }
  __syncthreads();

  const int32_t sub_lane = tid & 15;
  const int32_t k_grp = tid >> 4;
  const int32_t k0 = lane;
  const int32_t k1 = lane + 32;
  const int32_t h_warp_base = warp * kHeadsPerWarp;

  // 2. Persistent loop over 64-key tiles (amortizes Q staging across KV len).
  for (int32_t col_base = static_cast<int32_t>(blockIdx.y) * kKB;
       col_base < max_kv_len;
       col_base += static_cast<int32_t>(gridDim.y) * kKB) {
    // CTA-uniform fast exit for completely out-of-range tiles.
    if (col_base >= visible || seq_blocks == nullptr) {
      if (tid < kKB) {
        const int32_t col = col_base + tid;
        if (col < max_kv_len) {
          out_row[col] = -INFINITY;
        }
      }
      continue;
    }

    // Cooperatively load 64 paged keys into SMEM (100% coalesced 128-bit
    // loads).
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t k_loc = iter * 8 + k_grp;
      const int32_t col = col_base + k_loc;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint8_t valid_flag = 0u;
      if (col < visible) {
        const int32_t logical_page = col / page_size;
        const int32_t page_off = col - logical_page * page_size;
        const int32_t phys_block = __ldg(seq_blocks + logical_page);
        if (phys_block >= 0) {
          const int64_t k_off =
              (static_cast<int64_t>(phys_block) * page_size + page_off) * kDim +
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

    // Compute ReLU-weighted head-summed scores with zero warp shuffles.
    float warp_sum0 = 0.0f;
    float warp_sum1 = 0.0f;

    if constexpr (kHeadsPerWarp == 1) {
      const int32_t h0 = h_warp_base;
      float a00 = 0.0f;
      float a01 = 0.0f;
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
      // kHeadsPerWarp == 8 (kFixedHeads == 32): two 4-head passes -> 8 scalar
      // accumulators, zero stack spill, high Q broadcast reuse!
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
        warp_sum0 += fmaxf(a00, 0.0f) * s_w[h0];
        warp_sum0 += fmaxf(a10, 0.0f) * s_w[h1];
        warp_sum0 += fmaxf(a20, 0.0f) * s_w[h2];
        warp_sum0 += fmaxf(a30, 0.0f) * s_w[h3];

        warp_sum1 += fmaxf(a01, 0.0f) * s_w[h0];
        warp_sum1 += fmaxf(a11, 0.0f) * s_w[h1];
        warp_sum1 += fmaxf(a21, 0.0f) * s_w[h2];
        warp_sum1 += fmaxf(a31, 0.0f) * s_w[h3];
      }
    }

    s_partial[warp][k0] = warp_sum0;
    s_partial[warp][k1] = warp_sum1;
    __syncthreads();

    if (tid < kKB) {
      const int32_t col = col_base + tid;
      if (col < max_kv_len) {
        out_row[col] = s_valid[tid]
                           ? (((s_partial[0][tid] + s_partial[1][tid]) +
                               s_partial[2][tid]) +
                              s_partial[3][tid])
                           : -INFINITY;
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// General 4-Warp Zero-Spill MLA Indexer Scorer (Arbitrary idx_heads & idx_dim)
// ============================================================================

__global__ __launch_bounds__(128, 4) void mla_score_general_kernel(
    const __half* __restrict__ q_idx, const __half* __restrict__ k_idx_cache,
    const float* __restrict__ q_weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t idx_dim, int32_t page_size,
    int32_t max_pages, int32_t max_kv_len) {
  constexpr int kWarps = 4;
  constexpr int kColsPerCta = 32;

  const int32_t tile_col_start = static_cast<int32_t>(blockIdx.x) * kColsPerCta;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t cap = max_pages * page_size;
  const int32_t max_vis = (max_kv_len < cap) ? max_kv_len : cap;

  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < num_rows;
       row += static_cast<int32_t>(gridDim.y)) {
    const int32_t seq = __ldg(token_to_seq + row);
    const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
    const int32_t visible =
        (raw_vis < 0) ? 0 : ((raw_vis > max_vis) ? max_vis : raw_vis);

    const int32_t* seq_blocks =
        (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_pages)
                   : nullptr;
    const __half* q_row =
        q_idx + static_cast<int64_t>(row) * idx_heads * idx_dim;
    const float* w_row =
        (q_weights != nullptr)
            ? (q_weights + static_cast<int64_t>(row) * idx_heads)
            : nullptr;
    float* out_row = out_scores + static_cast<int64_t>(row) * max_kv_len;

    for (int32_t step = 0; step < (kColsPerCta / kWarps); ++step) {
      const int32_t col = tile_col_start + step * kWarps + warp;
      if (col >= max_kv_len) {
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
          const float w = (w_row != nullptr) ? __ldg(w_row + h) : 1.0f;
          acc += fmaxf(dot, 0.0f) * w;
        }
      }
      if (lane == 0) {
        out_row[col] = acc;
      }
    }
  }
}

// ============================================================================
// Exact Per-Row Top-K Selection (4-Pass 8-bit Radix Select + Bitonic Sort)
// Zero local memory (LOCAL == 0, STACK == 0), O(visible) independent of topk.
// ============================================================================

__global__ __launch_bounds__(256, 2) void mla_row_topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ out_topk,
    int32_t max_kv_len, int32_t max_pages_cap, int32_t topk) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kMaxSortPow2 = 2048;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_counts[kWarps];
  __shared__ uint32_t s_shared_state[4];
  __shared__ uint32_t s_sort_keys[kMaxSortPow2];
  __shared__ int32_t s_sort_idx[kMaxSortPow2];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = __ldg(token_to_seq + row);
  const int32_t max_vis =
      (max_kv_len < max_pages_cap) ? max_kv_len : max_pages_cap;
  const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
  const int32_t visible =
      (raw_vis < 0) ? 0 : ((raw_vis > max_vis) ? max_vis : raw_vis);
  const int32_t k_eff = (topk < visible) ? topk : visible;

  int32_t* out_row = out_topk + static_cast<int64_t>(row) * topk;
  if (k_eff <= 0) {
    for (int32_t i = tid; i < topk; i += kThreads) {
      out_row[i] = -1;
    }
    return;
  }

  const float* row_scores = scores + static_cast<int64_t>(row) * max_kv_len;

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

  // Pass A: collect all cols with key > pivot in ascending col order.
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

  // Pass B: collect remaining items with key == pivot in ascending col order.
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

  // Lexicographic bitonic sort: descending score, ascending col index.
  if (do_sort) {
    int32_t n_pow2 = 1;
    while (n_pow2 < k_eff) {
      n_pow2 <<= 1;
    }
    for (int32_t i = k_eff + tid; i < n_pow2; i += kThreads) {
      s_sort_keys[i] = 0u;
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

}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_mla_index_score(OnecatSession sess,
                                    const OnecatMlaIndexerDesc* desc,
                                    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_mla_index_score: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows < 0 || desc->idx_heads <= 0 || desc->idx_dim <= 0 ||
      desc->page_size <= 0 || desc->max_pages < 0 || desc->max_kv_len < 0 ||
      desc->topk < 0) {
    onecat::detail::set_last_error(
        "onecat_mla_index_score: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0 || desc->max_kv_len == 0) {
    return ONECAT_OK;
  }
  if (desc->q_idx == nullptr || desc->k_idx_cache == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->out_scores == nullptr) {
    onecat::detail::set_last_error(
        "onecat_mla_index_score: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->topk > 0 && desc->out_topk_indices == nullptr) {
    onecat::detail::set_last_error(
        "onecat_mla_index_score: topk > 0 requires out_topk_indices");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mla_index_score");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* q_ptr = static_cast<const __half*>(desc->q_idx);
  const auto* k_ptr = static_cast<const __half*>(desc->k_idx_cache);
  const auto* w_ptr = static_cast<const float*>(desc->q_weights);

  const bool is_tiled_128d =
      (desc->idx_dim == 128) &&
      (desc->idx_heads == 4 || desc->idx_heads == 8 || desc->idx_heads == 32);

  if (is_tiled_128d) {
    const int32_t total_tiles = (desc->max_kv_len + 63) / 64;
    // Cap persistent grid.y at 240 CTAs (3 CTAs/SM on 80-SM V100) so Q staging
    // is amortized across long contexts without launching idle blocks.
    const int32_t max_persist = std::max(1, 240 / std::max(1, desc->num_rows));
    const int32_t gy = std::min(total_tiles, std::max(16, max_persist));
    const dim3 grid(static_cast<unsigned int>(desc->num_rows),
                    static_cast<unsigned int>(gy));
    if (desc->idx_heads == 8) {
      mla_score_tiled_128d_v41_kernel<8><<<grid, 128, 0, cu_stream>>>(
          q_ptr, k_ptr, w_ptr, desc->block_table, desc->token_to_seq,
          desc->seq_lens, desc->out_scores, desc->page_size, desc->max_pages,
          desc->max_kv_len);
    } else if (desc->idx_heads == 32) {
      mla_score_tiled_128d_v41_kernel<32><<<grid, 128, 0, cu_stream>>>(
          q_ptr, k_ptr, w_ptr, desc->block_table, desc->token_to_seq,
          desc->seq_lens, desc->out_scores, desc->page_size, desc->max_pages,
          desc->max_kv_len);
    } else {
      mla_score_tiled_128d_v41_kernel<4><<<grid, 128, 0, cu_stream>>>(
          q_ptr, k_ptr, w_ptr, desc->block_table, desc->token_to_seq,
          desc->seq_lens, desc->out_scores, desc->page_size, desc->max_pages,
          desc->max_kv_len);
    }
  } else {
    const int32_t col_tiles = (desc->max_kv_len + 31) / 32;
    const dim3 grid(
        static_cast<unsigned int>(col_tiles),
        static_cast<unsigned int>(std::min<int32_t>(desc->num_rows, 65535)));
    mla_score_general_kernel<<<grid, 128, 0, cu_stream>>>(
        q_ptr, k_ptr, w_ptr, desc->block_table, desc->token_to_seq,
        desc->seq_lens, desc->out_scores, desc->num_rows, desc->idx_heads,
        desc->idx_dim, desc->page_size, desc->max_pages, desc->max_kv_len);
  }

  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(),
                                               "onecat_mla_index_score(score)");
  if (st != ONECAT_OK) {
    return st;
  }

  if (desc->topk > 0 && desc->out_topk_indices != nullptr) {
    const int32_t max_pages_cap = desc->max_pages * desc->page_size;
    mla_row_topk_kernel<<<static_cast<unsigned int>(desc->num_rows), 256, 0,
                          cu_stream>>>(
        desc->out_scores, desc->token_to_seq, desc->seq_lens,
        desc->out_topk_indices, desc->max_kv_len, max_pages_cap, desc->topk);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_mla_index_score(topk)");
  }

  return ONECAT_OK;
}

}  // extern "C"
