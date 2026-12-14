// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Reuse each compressed key across a request's speculative queries. One CTA
// row per request; each request's rows are contiguous (sorted token_to_req).
// Provides an L2-resident histogram + single-launch multi-CTA exact
// lexicographic Top-512 path (with optional direct L2-bitmask block-union
// output up to 256K context) and a single-launch fused pre-indexer + main
// QSA prep kernel for SM70.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <torch/library.h>
#include <torch/types.h>
#include <pybind11/pybind11.h>

namespace {

constexpr int kTopK = 512;
constexpr int kHistBins = 512;
constexpr uint32_t kZeroOrderedKey = 0x80000000u;
constexpr uint32_t kZeroScoreBin = 32u;
constexpr int kSingleCTAMaxLen = 1024;
constexpr int kRegCacheMaxLen = 4096;
constexpr int kSmemTieCap = 1024;
constexpr int kMaxTieCap = 8192;
constexpr int kBitsetMaxLen = 65536;  // 65536 bits = 8 KB SMEM (256K ctx)
constexpr int kL2UmaskMaxLen =
    65536;  // 8 rows x 2048 u32 = 64 KB L2 per req (256K ctx)
constexpr int kL2UmaskWords = kL2UmaskMaxLen / 4;  // 16384 uint32_t per req
constexpr int kMaxUnionBlocks = 4224;              // >= 8 * (512 + 1)
constexpr int kMaxUnionReqs = 8;
constexpr int kTopKThreads = 256;

#define QSA_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ uint32_t ordered_float_bits(float value) {
  uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;  // NaN -> lowest
  if (bits == 0x80000000u) bits = 0u;                 // -0.0f -> +0.0f
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Strictly monotone mapping from all 2^32 ordered FP32 keys into [0, 491].
// Dedicated bin 32 for 0.0f and 400 fine bins (6.25% width) across
// [2^-10, 2^15), covering all active positive QSA scores.
__device__ __forceinline__ uint32_t coarse_bin_from_ordered(uint32_t key) {
  if (key < 0x80000000u) return key >> 26;
  if (key == 0x80000000u) return 32u;
  if (key < 0xba800000u) return 33u + ((key - 0x80000000u) >> 25);
  if (key < 0xc7000000u) return 63u + ((key - 0xba800000u) >> 19);
  return 463u + ((key - 0xc7000000u) >> 25);
}

__device__ __forceinline__ void coarse_bin_range(uint32_t bin,
                                                 uint32_t& bin_base,
                                                 int& key_bits) {
  if (bin < 32u) {
    bin_base = bin << 26;
    key_bits = 26;
  } else if (bin == 32u) {
    bin_base = 0x80000000u;
    key_bits = 0;
  } else if (bin <= 62u) {
    bin_base = 0x80000000u + ((bin - 33u) << 25);
    key_bits = 25;
  } else if (bin <= 462u) {
    bin_base = 0xba800000u + ((bin - 63u) << 19);
    key_bits = 19;
  } else {
    bin_base = 0xc7000000u + ((bin - 463u) << 25);
    key_bits = 25;
  }
}

__device__ __forceinline__ uint32_t ldcg_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint16_t ldcg_u16(const uint16_t* p) {
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t ldcg_u8(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ void stcg_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ int32_t ldcg_s32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int compute_packed_stride(int max_vis, int columns) {
  if (max_vis <= 0) return columns;
  const int padded = ((max_vis + 63) & ~63) + 16;  // 64B aligned, non-pow2
  return (padded <= columns) ? padded : columns;
}

template <typename Position, bool FusedHist = false, bool PackedScores = false>
__global__ void __launch_bounds__(128, 2)
    mqa_multiquery(const half* __restrict__ q, const half* __restrict__ cache,
                   const int* __restrict__ table,
                   const int* __restrict__ requests,
                   const Position* __restrict__ positions,
                   const int* __restrict__ lengths, float* __restrict__ scores,
                   int* __restrict__ visible, int m, int columns, int pages,
                   int page_size, int page_shift, int page_mask,
                   int table_width, int sq0, int sq1, int sq2, int sc0, int sc1,
                   int sc3, int st0, int st1, float divisor, int compress,
                   uint32_t* __restrict__ ws_hist = nullptr,
                   int hist_min_len = kSingleCTAMaxLen,
                   int* __restrict__ tail_blks = nullptr) {
  const int req = blockIdx.y, nreq = gridDim.y;
  const long long length = __ldg(&lengths[req]);
  const long long len_blks = (length > 0) ? (length / compress) : 0;

  // Instant early exit BEFORE meta loads / __syncthreads()!
  if (blockIdx.x > 0 && static_cast<long long>(blockIdx.x) * 32 >= len_blks) {
    return;
  }

  const int max_end =
      static_cast<int>(min(len_blks, static_cast<long long>(columns)));
  const int blk_step = static_cast<int>(gridDim.x);

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qhead = quad * 8 + r;
  const int key_sub = lane >> 2;  // 0..7
  const int vec_sub = lane & 3;   // 0..3

  table += static_cast<int64_t>(req) * st0;
  const bool fast_aligned =
      (sc3 == 1 && sq2 == 1 && sc0 % 8 == 0 && sc1 % 8 == 0 && sq0 % 8 == 0 &&
       sq1 % 8 == 0 &&
       (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(cache)) %
               16 ==
           0);

  // Immediately issue Tile-0 cold-HBM table + key loads BEFORE meta & Q init!
  uint4 kv[4];
  int kv_valid = 0;
  if (fast_aligned) {
    const int col_k = blockIdx.x * 32 + warp * 8 + key_sub;
    const int lp =
        page_shift >= 0 ? (col_k >> page_shift) : (col_k / page_size);
    const int po = page_shift >= 0 ? (col_k & page_mask) : (col_k % page_size);
    const int page_k =
        (col_k < max_end && lp < table_width) ? __ldg(&table[lp * st1]) : -1;
    const bool ok = (col_k < max_end && page_k >= 0 && page_k < pages);
    kv_valid = static_cast<int>(ok);
    if (ok) {
      const half* k_ptr = cache + static_cast<int64_t>(page_k) * sc0 + po * sc1;
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        kv[p4] = __ldg(
            reinterpret_cast<const uint4*>(k_ptr + (p4 * 4 + vec_sub) * 8));
      }
    } else {
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) kv[p4] = make_uint4(0, 0, 0, 0);
    }
  }

  // Separate SMEM Q (8.7 KiB) + packed u16 SMEM hist (8.0 KiB) + K (8.7 KiB)
  // = 25.3 KiB/CTA -> 2 CTAs/SM (160 active CTAs) WITH SMEM-Q enabled!
  __shared__ int s_first, s_count, s_end;
  __shared__ int s_row_vis[64];
  __shared__ uint32_t s_wsum[4];
  __shared__ __align__(16) half s_k[4][8][136];
  __shared__ __align__(16) half s_q[32][136];
  __shared__ __align__(16) uint32_t
      s_hist_packed[FusedHist ? 8 : 1][FusedHist ? (kHistBins / 2) : 1];

  // Speculatively init BOTH s_hist_packed AND s_q IN PARALLEL with warp 0 meta!
  const int max_tiles_est = ((max_end + 31) / 32 + blk_step - 1) / blk_step;
  const bool spec_hist = FusedHist && (ws_hist != nullptr) &&
                         (max_end > hist_min_len) &&
                         (max_tiles_est * 32 <= 65535);
  if constexpr (FusedHist) {
    if (spec_hist) {
      const int spec_rows = (nreq == 1 && m <= 8) ? m : 8;
      const int total_u4 = spec_rows * (kHistBins / 8);
      uint4* hv = reinterpret_cast<uint4*>(s_hist_packed);
      for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
        hv[idx] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  int spec_first = -1, spec_cnt = 0;
  if (fast_aligned) {
    if (nreq == 1 && m <= 8) {
      spec_first = 0;
      spec_cnt = m;
    } else if (nreq > 1 && (m % nreq) == 0 && (m / nreq) <= 8) {
      spec_cnt = m / nreq;
      spec_first = req * spec_cnt;
    }
  }
  if (spec_cnt > 0) {
    const int total_q_vec = spec_cnt * 4 * 16;
    for (int idx = threadIdx.x; idx < total_q_vec; idx += 128) {
      const int qh_all = idx >> 4;
      const int v8 = (idx & 15) * 8;
      const half* query =
          q + static_cast<int64_t>(spec_first + (qh_all >> 2)) * sq0 +
          (qh_all & 3) * sq1 + v8;
      *reinterpret_cast<uint4*>(&s_q[qh_all][v8]) =
          __ldg(reinterpret_cast<const uint4*>(query));
    }
  }

  if (warp == 0) {
    int my_first = m, my_count = 0, my_end = 0;
    for (int row = lane; row < m; row += 32) {
      const int owner = __ldg(&requests[row]);
      if (owner != req) {
        s_row_vis[row] = 0;
        if (req == 0 && blockIdx.x == 0 && (owner < 0 || owner >= nreq)) {
          visible[row] = 0;
          if (tail_blks != nullptr) tail_blks[row] = -1;
        }
      } else {
        my_first = min(my_first, row);
        my_count += 1;
        const long long pos_val =
            static_cast<long long>(__ldg(&positions[row]));
        const long long prefix = pos_val + 1;
        const long long causal = prefix < length ? prefix : length;
        const int n = causal > 0 ? static_cast<int>(causal / compress) : 0;
        const int clamped = max(0, min(n, columns));
        my_end = max(my_end, clamped);
        s_row_vis[row] = clamped;
        if (blockIdx.x == 0) {
          visible[row] = n;
          if (tail_blks != nullptr) {
            int tb = -1;
            if (pos_val >= 0 && length > 0) {
              const long long tstart = ((pos_val + 1) / compress) * compress;
              if ((pos_val + 1) > tstart && tstart < length) {
                tb = static_cast<int>(tstart / compress);
              }
            }
            tail_blks[row] = tb;
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      my_first = min(my_first, __shfl_down_sync(0xffffffffu, my_first, off));
      my_count += __shfl_down_sync(0xffffffffu, my_count, off);
      my_end = max(my_end, __shfl_down_sync(0xffffffffu, my_end, off));
    }
    if (lane == 0) {
      s_first = my_first;
      s_count = my_count;
      s_end = my_end;
    }
  }
  __syncthreads();  // Single prologue sync for meta + speculative Q & hist!

  const int first = s_first;
  const int count = s_count;
  const int end = s_end;
  if (!count || blockIdx.x * 32 >= end) return;

  const int max_tiles_per_cta = ((end + 31) / 32 + blk_step - 1) / blk_step;
  const bool use_smem_hist = FusedHist && (ws_hist != nullptr) &&
                             (count <= 8) && (end > hist_min_len) &&
                             (max_tiles_per_cta * 32 <= 65535);
  const bool use_smem_q = fast_aligned && (count <= 8);

  if constexpr (FusedHist) {
    if (use_smem_hist && !spec_hist) {
      const int total_u4 = count * (kHistBins / 8);
      uint4* hv = reinterpret_cast<uint4*>(s_hist_packed);
      for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
        hv[idx] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
    }
  }
  if (use_smem_q && !(first == spec_first && count <= spec_cnt)) {
    const int total_q_vec = count * 4 * 16;
    for (int idx = threadIdx.x; idx < total_q_vec; idx += 128) {
      const int qh_all = idx >> 4;
      const int v8 = (idx & 15) * 8;
      const half* query = q +
                          static_cast<int64_t>(first + (qh_all >> 2)) * sq0 +
                          (qh_all & 3) * sq1 + v8;
      *reinterpret_cast<uint4*>(&s_q[qh_all][v8]) =
          __ldg(reinterpret_cast<const uint4*>(query));
    }
    __syncthreads();
  }

  if (fast_aligned && end < max_end) {
    const int col_k = blockIdx.x * 32 + warp * 8 + key_sub;
    if (col_k >= end) {
      kv_valid = 0;
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) kv[p4] = make_uint4(0, 0, 0, 0);
    }
  }

  const int req_row_base = (PackedScores && nreq > 1) ? (req * (m / nreq)) : 0;
  float* const score_base =
      scores + static_cast<int64_t>(req_row_base) * columns;
  const int score_stride =
      PackedScores ? compute_packed_stride(end, columns) : columns;

  auto load_tile_keys = [&](int bx, uint4 kv_out[4], int& valid_out) {
    const int col_k = bx * 32 + warp * 8 + key_sub;
    const int lp =
        page_shift >= 0 ? (col_k >> page_shift) : (col_k / page_size);
    const int po = page_shift >= 0 ? (col_k & page_mask) : (col_k % page_size);
    const int page_k =
        (col_k < end && lp < table_width) ? __ldg(&table[lp * st1]) : -1;
    const bool ok = (col_k < end && page_k >= 0 && page_k < pages);
    valid_out = static_cast<int>(ok);
    if (ok) {
      const half* k_ptr = cache + static_cast<int64_t>(page_k) * sc0 + po * sc1;
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        kv_out[p4] = __ldg(
            reinterpret_cast<const uint4*>(k_ptr + (p4 * 4 + vec_sub) * 8));
      }
    } else {
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) kv_out[p4] = make_uint4(0, 0, 0, 0);
    }
  };

  for (int blk_x = blockIdx.x; blk_x * 32 < end; blk_x += blk_step) {
    const int column_base = blk_x * 32 + warp * 8;
    bool key_valid = false;
    int col_po = 0, page = -1;

    uint4 kv_next[4];
    int kv_valid_next = 0;
    const int next_blk_x = blk_x + blk_step;
    if (fast_aligned) {
      key_valid = (__shfl_sync(0xffffffffu, kv_valid, r * 4) != 0);
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) {
        *reinterpret_cast<uint4*>(&s_k[warp][key_sub][(p4 * 4 + vec_sub) * 8]) =
            kv[p4];
      }
      __syncwarp();
      if (next_blk_x * 32 < end) {
        load_tile_keys(next_blk_x, kv_next, kv_valid_next);
      }
    } else {
      const int col = column_base + r;
      const int col_lp =
          page_shift >= 0 ? (col >> page_shift) : (col / page_size);
      col_po = page_shift >= 0 ? (col & page_mask) : (col % page_size);
      page = (col < end && col_lp < table_width) ? __ldg(&table[col_lp * st1])
                                                 : -1;
      key_valid = col < end && page >= 0 && page < pages;
    }

    for (int t0 = 0; t0 < count; t0 += 8) {
      const int tm = min(8, count - t0), qrow = qhead >> 2;
      const half* const qt = q + static_cast<int64_t>(first + t0) * sq0;
      float acc[8] = {};
      if (fast_aligned && use_smem_q) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint4 a =
              *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16]);
          const uint4 b =
              *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16 + 8]);
          uint4 lo = {}, hi = {};
          if (qrow < tm) {
            lo = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16]);
            hi = *reinterpret_cast<const uint4*>(&s_q[qhead][g * 16 + 8]);
          }
          QSA_MMA(acc, a.x, a.y, lo.x, lo.y);
          QSA_MMA(acc, a.z, a.w, lo.z, lo.w);
          QSA_MMA(acc, b.x, b.y, hi.x, hi.y);
          QSA_MMA(acc, b.z, b.w, hi.z, hi.w);
        }
      } else if (fast_aligned) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint4 a =
              *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16]);
          const uint4 b =
              *reinterpret_cast<const uint4*>(&s_k[warp][r][g * 16 + 8]);
          uint4 lo = {}, hi = {};
          if (qrow < tm) {
            const half* query = qt + qrow * sq0 + (qhead & 3) * sq1 + g * 16;
            lo = __ldg(reinterpret_cast<const uint4*>(query));
            hi = __ldg(reinterpret_cast<const uint4*>(query + 8));
          }
          QSA_MMA(acc, a.x, a.y, lo.x, lo.y);
          QSA_MMA(acc, a.z, a.w, lo.z, lo.w);
          QSA_MMA(acc, b.x, b.y, hi.x, hi.y);
          QSA_MMA(acc, b.z, b.w, hi.z, hi.w);
        }
      } else {
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
          uint4 a = {}, b = {}, lo = {}, hi = {};
          half* av = reinterpret_cast<half*>(&a);
          half* bv = reinterpret_cast<half*>(&b);
          half* lv = reinterpret_cast<half*>(&lo);
          half* hv = reinterpret_cast<half*>(&hi);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (key_valid) {
              const half* k =
                  cache + static_cast<int64_t>(page) * sc0 + col_po * sc1;
              av[j] = k[(g * 16 + j) * sc3];
              bv[j] = k[(g * 16 + 8 + j) * sc3];
            }
            if (qrow < tm) {
              const half* query = qt + qrow * sq0 + (qhead & 3) * sq1;
              lv[j] = query[(g * 16 + j) * sq2];
              hv[j] = query[(g * 16 + 8 + j) * sq2];
            }
          }
          QSA_MMA(acc, a.x, a.y, lo.x, lo.y);
          QSA_MMA(acc, a.z, a.w, lo.z, lo.w);
          QSA_MMA(acc, b.x, b.y, hi.x, hi.y);
          QSA_MMA(acc, b.z, b.w, hi.z, hi.w);
        }
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int i = p * 4 + k * 2;
          const float h0 = fmaxf(acc[i], 0.f), h1 = fmaxf(acc[i + 1], 0.f);
          const float h2 = __shfl_xor_sync(0xffffffffu, h0, 2);
          const float h3 = __shfl_xor_sync(0xffffffffu, h1, 2);
          const float sum = __fadd_rn(__fadd_rn(__fadd_rn(h0, h1), h2), h3);
          const int local = quad * 2 + p, row = first + t0 + local;
          const int column =
              column_base + k * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int key_lane = (lane & ~3) | (k * 2 + (lane & 1));
          const bool valid =
              __shfl_sync(0xffffffffu, static_cast<int>(key_valid), key_lane);
          if ((lane & 2) == 0 && local < tm && column < s_row_vis[row]) {
            const float score_val = valid ? sum / divisor : -CUDART_INF_F;
            score_base[static_cast<int64_t>(row - req_row_base) * score_stride +
                       column] = score_val;
            if constexpr (FusedHist) {
              if (ws_hist != nullptr && s_row_vis[row] > hist_min_len) {
                const uint32_t key = ordered_float_bits(score_val);
                if (use_smem_hist) {
                  // ReLU zeroes map to kZeroOrderedKey (bin 32); skip the SMEM
                  // atomicAdd bank-conflict storm and reconstruct bin 32
                  // exactly in the CTA epilogue!
                  if (key != kZeroOrderedKey) {
                    const uint32_t bin = coarse_bin_from_ordered(key);
                    atomicAdd(&s_hist_packed[local][bin >> 1],
                              (bin & 1u) ? 0x00010000u : 1u);
                  }
                } else {
                  const uint32_t bin = coarse_bin_from_ordered(key);
                  atomicAdd(
                      ws_hist + static_cast<int64_t>(row) * kHistBins + bin,
                      1u);
                }
              }
            }
          }
        }
      }
    }  // row tile

    if (fast_aligned && next_blk_x * 32 < end) {
      __syncwarp();
#pragma unroll
      for (int p4 = 0; p4 < 4; ++p4) kv[p4] = kv_next[p4];
      kv_valid = kv_valid_next;
    }
  }  // persistent column tile

  if constexpr (FusedHist) {
    if (use_smem_hist) {
      __syncthreads();
      const uint16_t* const hist16 =
          reinterpret_cast<const uint16_t*>(s_hist_packed);
      const int bx = static_cast<int>(blockIdx.x);
      for (int k = 0; k < count; ++k) {
        const int r_loc = (k + bx) % count;
        const int row = first + r_loc;
        const int vis = s_row_vis[row];
        if (vis > hist_min_len) {
          uint32_t* const dst = ws_hist + static_cast<int64_t>(row) * kHistBins;
          uint32_t nz_sum = 0u;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int b = threadIdx.x + i * 128;
            const uint32_t c = hist16[r_loc * kHistBins + b];
            nz_sum += c;
            if (c) atomicAdd(dst + b, c);
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            nz_sum += __shfl_down_sync(0xffffffffu, nz_sum, off);
          }
          if (lane == 0) s_wsum[warp] = nz_sum;
          __syncthreads();
          if (threadIdx.x == 0) {
            const uint32_t total_nz =
                s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            const int full_tiles = vis >> 5;
            const int rem_cols = vis & 31;
            uint32_t cta_cols = 0u;
            if (bx < full_tiles) {
              cta_cols = static_cast<uint32_t>(
                  ((full_tiles - 1 - bx) / blk_step + 1) * 32);
            }
            if (rem_cols > 0 && full_tiles >= bx &&
                ((full_tiles - bx) % blk_step) == 0) {
              cta_cols += static_cast<uint32_t>(rem_cols);
            }
            const uint32_t zero_cnt = cta_cols - total_nz;
            if (zero_cnt) atomicAdd(dst + kZeroScoreBin, zero_cnt);
          }
          if (k + 1 < count) __syncthreads();
        }
      }
    }
  }
}

#undef QSA_MMA

struct FastTopKShared {
  using ScanU32 = cub::BlockScan<uint32_t, kTopKThreads>;
  using ScanU64 = cub::BlockScan<uint64_t, kTopKThreads>;

  union {
    typename ScanU32::TempStorage scan_u32;
    typename ScanU64::TempStorage scan_u64;
  } cub_tmp;

  uint32_t rad_hist[512];
  int32_t selected[kTopK];
  uint32_t row_bits[128];  // Dedicated 512 B per-row bitset for <= 4096 blocks

  union {
    struct {
      uint32_t keys[kSmemTieCap];
      int32_t idx[kSmemTieCap];
    } tie;
    uint32_t bits[kBitsetMaxLen / 32];
    uint32_t hist4[4][kHistBins];
  } buf;

  uint32_t small_k[32];
  int32_t small_i[32];
  uint32_t grp_off[4];
  uint32_t grp_len[4];
  uint32_t merge_lens[8];

  uint32_t thresh_bin;
  uint32_t greater_total;
  uint32_t thresh_count;
  uint32_t is_last;
  uint32_t pivot_bin;
  uint32_t gt_in_pass;
  uint32_t eq_in_pass;
  uint32_t sel_cursor;
  uint32_t small_cnt;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_greater_base;
  uint32_t chunk_equal_base;
};

__device__ __forceinline__ void warp_exact_rank_select(
    uint32_t tx, const uint32_t* __restrict__ keys,
    const int32_t* __restrict__ idxs, uint32_t count, uint32_t rem,
    int32_t* __restrict__ dst, uint32_t* __restrict__ bitset = nullptr) {
  if (tx < 32u) {
    const uint32_t my_k = (tx < count) ? keys[tx] : 0u;
    const int32_t my_i = (tx < count) ? idxs[tx] : INT32_MAX;
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < count; ++j) {
      const uint32_t ok = __shfl_sync(0xffffffffu, my_k, j);
      const int32_t oi = __shfl_sync(0xffffffffu, my_i, j);
      if (ok > my_k || (ok == my_k && oi < my_i)) ++rank;
    }
    if (tx < count && rank < rem) {
      if (bitset != nullptr) {
        const uint32_t ub = static_cast<uint32_t>(my_i);
        atomicOr(&bitset[ub >> 5], 1u << (ub & 31u));
      } else {
        dst[rank] = my_i;
      }
    }
  }
}

__device__ __forceinline__ void warp_exact_idx_rank_select(
    uint32_t tx, const int32_t* __restrict__ idxs, uint32_t count, uint32_t rem,
    int32_t* __restrict__ dst, uint32_t* __restrict__ bitset = nullptr) {
  if (tx < 32u) {
    const int32_t my_i = (tx < count) ? idxs[tx] : INT32_MAX;
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < count; ++j) {
      const int32_t oi = __shfl_sync(0xffffffffu, my_i, j);
      if (oi < my_i) ++rank;
    }
    if (tx < count && rank < rem) {
      if (bitset != nullptr) {
        const uint32_t ub = static_cast<uint32_t>(my_i);
        atomicOr(&bitset[ub >> 5], 1u << (ub & 31u));
      } else {
        dst[rank] = my_i;
      }
    }
  }
}

__device__ __forceinline__ void merge_path_cut(
    const int32_t* __restrict__ A, uint32_t lenA, const int32_t* __restrict__ B,
    uint32_t lenB, uint32_t diag, uint32_t& a_out, uint32_t& b_out) {
  uint32_t lo = (diag > lenB) ? (diag - lenB) : 0u;
  uint32_t hi = min(diag, lenA);
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    const uint32_t b = diag - mid;
    if (A[mid] <= B[b - 1u]) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  a_out = lo;
  b_out = diag - lo;
}

template <int NumPairs, typename DstMaskT>
__device__ __noinline__ void parallel_merge_dedup_level(
    FastTopKShared& s, uint32_t tx, const int32_t* __restrict__ src_k,
    const uint32_t* __restrict__ src_m, uint32_t src_stride,
    int32_t* __restrict__ dst_k, DstMaskT* __restrict__ dst_m,
    uint32_t dst_stride) {
  constexpr uint32_t P = kTopKThreads / NumPairs;
  const uint32_t gid = tx / P;
  const uint32_t ltid = tx % P;

  const uint32_t lenA = s.merge_lens[gid * 2u];
  const uint32_t lenB = s.merge_lens[gid * 2u + 1u];
  const int32_t* A = src_k + static_cast<size_t>(gid * 2u) * src_stride;
  const uint32_t* mA = src_m + static_cast<size_t>(gid * 2u) * src_stride;
  const int32_t* B = src_k + static_cast<size_t>(gid * 2u + 1u) * src_stride;
  const uint32_t* mB = src_m + static_cast<size_t>(gid * 2u + 1u) * src_stride;

  const uint32_t total = lenA + lenB;
  const uint32_t d_beg = (ltid * total) / P;
  const uint32_t d_end = ((ltid + 1u) * total) / P;

  uint32_t a_cur = 0u, b_cur = 0u, a_end = 0u, b_end = 0u;
  if (total > 0u) {
    merge_path_cut(A, lenA, B, lenB, d_beg, a_cur, b_cur);
    merge_path_cut(A, lenA, B, lenB, d_end, a_end, b_end);
  }

  int32_t local_k[18];
  uint32_t local_m[18];
  uint32_t cnt = 0u;

  while (a_cur < a_end || b_cur < b_end) {
    const bool take_a =
        (a_cur < a_end) && ((b_cur == b_end) || (A[a_cur] <= B[b_cur]));
    if (take_a) {
      const int32_t k = A[a_cur];
      uint32_t m = mA[a_cur];
      if (b_cur < lenB && B[b_cur] == k) {
        m |= mB[b_cur];
        if (b_cur < b_end) ++b_cur;
      }
      local_k[cnt] = k;
      local_m[cnt] = m;
      ++cnt;
      ++a_cur;
    } else {
      const int32_t k = B[b_cur];
      if (!(a_cur > 0u && A[a_cur - 1u] == k)) {
        local_k[cnt] = k;
        local_m[cnt] = mB[b_cur];
        ++cnt;
      }
      ++b_cur;
    }
  }

  uint32_t global_off = 0u;
  FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, global_off);
  if (ltid == 0u) s.grp_off[gid] = global_off;
  __syncthreads();
  const uint32_t base = s.grp_off[gid];
  const uint32_t local_off = global_off - base;
  if (ltid == P - 1u) s.grp_len[gid] = local_off + cnt;

  int32_t* out_k = dst_k + static_cast<size_t>(gid) * dst_stride;
  DstMaskT* out_m = dst_m + static_cast<size_t>(gid) * dst_stride;
  for (uint32_t j = 0u; j < cnt; ++j) {
    out_k[local_off + j] = local_k[j];
    out_m[local_off + j] = static_cast<DstMaskT>(local_m[j]);
  }
  __syncthreads();
  if (tx < static_cast<uint32_t>(NumPairs)) {
    s.merge_lens[tx] = s.grp_len[tx];
  }
  __syncthreads();
}

template <typename KeyFn, typename IdxFn>
__device__ __forceinline__ void fast_exact_tie_select(
    FastTopKShared& s, uint32_t tx, uint32_t thresh_bin, uint32_t thresh_count,
    uint32_t greater_total, uint32_t remaining, uint32_t length, KeyFn key_fn,
    IdxFn idx_fn, uint32_t* __restrict__ bitset = nullptr) {
  uint32_t bin_base = 0u;
  int key_bits = 0;
  coarse_bin_range(thresh_bin, bin_base, key_bits);

  if (bitset == nullptr) {
    if (tx == 0u) s.sel_cursor = greater_total;
    __syncthreads();
  }

  auto emit_win = [&](int32_t cidx) {
    if (bitset != nullptr) {
      const uint32_t ub = static_cast<uint32_t>(cidx);
      atomicOr(&bitset[ub >> 5], 1u << (ub & 31u));
    } else {
      const uint32_t dst = atomicAdd(&s.sel_cursor, 1u);
      s.selected[dst] = cidx;
    }
  };

  uint32_t rem = remaining;
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  bool done = false;

  int bits_left = key_bits;
  while (bits_left > 0) {
    const int width = min(8, bits_left);
    const int shift = bits_left - width;
    const uint32_t nbins = 1u << width;
    const uint32_t bmask = nbins - 1u;

    s.rad_hist[tx] = 0u;
    if (tx == 0u) s.small_cnt = 0u;
    __syncthreads();

    for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
      const uint32_t off = key_fn(i) - bin_base;
      if ((off & prefix_mask) == prefix) {
        atomicAdd(&s.rad_hist[(off >> shift) & bmask], 1u);
      }
    }
    __syncthreads();

    const uint32_t bin = (tx < nbins) ? ((nbins - 1u) - tx) : 0u;
    const uint32_t cnt = (tx < nbins) ? s.rad_hist[bin] : 0u;
    uint32_t pref = 0u;
    FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, pref);
    if (tx < nbins && pref < rem && pref + cnt >= rem) {
      s.pivot_bin = bin;
      s.gt_in_pass = pref;
      s.eq_in_pass = cnt;
    }
    __syncthreads();

    const uint32_t pbin = s.pivot_bin;
    const uint32_t gt_cnt = s.gt_in_pass;
    const uint32_t eq_cnt = s.eq_in_pass;
    const uint32_t rem_after = rem - gt_cnt;
    const bool take_all_eq = (eq_cnt == rem_after);
    const bool gather_small = (!take_all_eq) && (eq_cnt <= 32u);

    if (gt_cnt > 0u || take_all_eq || gather_small) {
      for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
        const uint32_t fk = key_fn(i);
        const uint32_t off = fk - bin_base;
        if ((off & prefix_mask) == prefix) {
          const uint32_t b = (off >> shift) & bmask;
          if (b > pbin || (take_all_eq && b == pbin)) {
            emit_win(idx_fn(i));
          } else if (gather_small && b == pbin) {
            const uint32_t pos = atomicAdd(&s.small_cnt, 1u);
            s.small_k[pos] = fk;
            s.small_i[pos] = idx_fn(i);
          }
        }
      }
      if (bitset == nullptr || gather_small || !take_all_eq) {
        __syncthreads();
      }
    }

    if (take_all_eq) {
      done = true;
      break;
    }
    if (gather_small) {
      warp_exact_rank_select(
          tx, s.small_k, s.small_i, eq_cnt, rem_after,
          bitset != nullptr ? nullptr : (s.selected + s.sel_cursor), bitset);
      if (bitset == nullptr) __syncthreads();
      done = true;
      break;
    }

    prefix |= (pbin << shift);
    prefix_mask |= (bmask << shift);
    rem = rem_after;
    bits_left -= width;
  }

  if (!done) {
    const uint32_t pivot_key = bin_base + prefix;
    int ibits_left = (length > 1u) ? (32 - __clz(length - 1u)) : 1;
    uint32_t iprefix = 0u;
    uint32_t iprefix_mask = 0u;

    while (ibits_left > 0) {
      const int width = min(8, ibits_left);
      const int shift = ibits_left - width;
      const uint32_t nbins = 1u << width;
      const uint32_t bmask = nbins - 1u;

      s.rad_hist[tx] = 0u;
      if (tx == 0u) s.small_cnt = 0u;
      __syncthreads();

      for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
        if (key_fn(i) == pivot_key) {
          const uint32_t uidx = static_cast<uint32_t>(idx_fn(i));
          if ((uidx & iprefix_mask) == iprefix) {
            atomicAdd(&s.rad_hist[(uidx >> shift) & bmask], 1u);
          }
        }
      }
      __syncthreads();

      const uint32_t cnt = (tx < nbins) ? s.rad_hist[tx] : 0u;
      uint32_t pref = 0u;
      FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, pref);
      if (tx < nbins && pref < rem && pref + cnt >= rem) {
        s.pivot_bin = tx;
        s.gt_in_pass = pref;
        s.eq_in_pass = cnt;
      }
      __syncthreads();

      const uint32_t pbin = s.pivot_bin;
      const uint32_t lt_cnt = s.gt_in_pass;
      const uint32_t eq_cnt = s.eq_in_pass;
      const uint32_t rem_after = rem - lt_cnt;
      const bool take_all_eq = (eq_cnt == rem_after);
      const bool gather_small = (!take_all_eq) && (eq_cnt <= 32u);

      if (lt_cnt > 0u || take_all_eq || gather_small) {
        for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
          if (key_fn(i) == pivot_key) {
            const int32_t cidx = idx_fn(i);
            const uint32_t uidx = static_cast<uint32_t>(cidx);
            if ((uidx & iprefix_mask) == iprefix) {
              const uint32_t b = (uidx >> shift) & bmask;
              if (b < pbin || (take_all_eq && b == pbin)) {
                emit_win(cidx);
              } else if (gather_small && b == pbin) {
                const uint32_t pos = atomicAdd(&s.small_cnt, 1u);
                s.small_i[pos] = cidx;
              }
            }
          }
        }
        if (bitset == nullptr || gather_small || !take_all_eq) {
          __syncthreads();
        }
      }

      if (take_all_eq) break;
      if (gather_small) {
        warp_exact_idx_rank_select(
            tx, s.small_i, eq_cnt, rem_after,
            bitset != nullptr ? nullptr : (s.selected + s.sel_cursor), bitset);
        if (bitset == nullptr) __syncthreads();
        break;
      }

      iprefix |= (pbin << shift);
      iprefix_mask |= (bmask << shift);
      rem = rem_after;
      ibits_left -= width;
    }
  }
}

template <bool PackedScores>
__global__ __launch_bounds__(kTopKThreads, 2) void qsa_multicta_topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ visible,
    int32_t* __restrict__ output, uint32_t* __restrict__ ws_hist,
    int32_t* __restrict__ ws_greater, uint32_t* __restrict__ ws_tie_keys,
    int32_t* __restrict__ ws_tie_idx, uint32_t* __restrict__ ws_meta,
    uint32_t* __restrict__ ws_umask, int columns, int hist_min_len, int m,
    int nreq, int u_stride, int32_t* __restrict__ u_blocks,
    uint8_t* __restrict__ u_mask, int32_t* __restrict__ u_count,
    uint32_t* __restrict__ ws_union_meta) {
  const int part = blockIdx.x;
  const int parts = gridDim.x;
  const int row = blockIdx.y;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;

  const int32_t raw_len = __ldg(&visible[row]);
  const uint32_t length = raw_len > 0 ? min(static_cast<uint32_t>(raw_len),
                                            static_cast<uint32_t>(columns))
                                      : 0u;

  const bool single_cta =
      (parts == 1) || (length <= static_cast<uint32_t>(kSingleCTAMaxLen));
  if ((length <= static_cast<uint32_t>(kTopK) || single_cta) && part != 0) {
    return;
  }

  // Per-request geometry (supports batched B=1..8 uniform M_req=1..8 union).
  const int m_req = (u_blocks != nullptr) ? (m / nreq) : m;
  const int req = (u_blocks != nullptr) ? (row / m_req) : 0;
  const int req_first = req * m_req;
  const int r_loc = row - req_first;

  uint32_t* const req_umask =
      (ws_umask != nullptr)
          ? (ws_umask + static_cast<size_t>(req) * kL2UmaskWords)
          : nullptr;
  int32_t* const req_u_blocks =
      (u_blocks != nullptr) ? (u_blocks + static_cast<size_t>(req) *
                                              static_cast<size_t>(u_stride))
                            : nullptr;
  uint8_t* const req_u_mask =
      (u_mask != nullptr)
          ? (u_mask + static_cast<size_t>(req) * static_cast<size_t>(u_stride))
          : nullptr;
  int32_t* const req_u_count = (u_count != nullptr) ? (u_count + req) : nullptr;
  uint32_t* const req_union_meta =
      (ws_union_meta != nullptr) ? (ws_union_meta + req) : nullptr;

  // Compute packed score stride and direct L2 per-row bitset union mode.
  int32_t max_vis = 0;
  int32_t max_blk_plus1 = 0;
  const bool want_union_multi =
      (req_u_blocks != nullptr && m_req > 1 && req_umask != nullptr);
  if constexpr (PackedScores) {
    if (m_req <= 8) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < m_req) {
          const int32_t vr =
              min(max(__ldg(&visible[req_first + r]), 0), columns);
          max_vis = max(max_vis, vr);
          if (want_union_multi) {
            const int32_t tbr = __ldg(&visible[m + req_first + r]);
            max_blk_plus1 = max(max_blk_plus1, max(vr, tbr + 1));
          }
        }
      }
    } else {
      for (int r = 0; r < m_req; ++r) {
        const int32_t vr = min(max(__ldg(&visible[req_first + r]), 0), columns);
        max_vis = max(max_vis, vr);
      }
    }
  } else if (want_union_multi) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < m_req) {
        const int32_t vr = min(max(__ldg(&visible[req_first + r]), 0), columns);
        const int32_t tbr = __ldg(&visible[m + req_first + r]);
        max_blk_plus1 = max(max_blk_plus1, max(vr, tbr + 1));
      }
    }
  }
  const int score_stride =
      PackedScores ? compute_packed_stride(max_vis, columns) : columns;
  const bool use_l2_umask =
      want_union_multi && (max_blk_plus1 <= kL2UmaskMaxLen);
  const uint32_t max_words =
      use_l2_umask ? ((static_cast<uint32_t>(max_blk_plus1) + 31u) >> 5) : 0u;
  uint32_t* my_row_bits =
      use_l2_umask ? (req_umask + static_cast<size_t>(r_loc) * max_words)
                   : nullptr;

  uint32_t* row_hist = ws_hist + static_cast<int64_t>(row) * kHistBins;
  uint32_t* row_meta = ws_meta + static_cast<int64_t>(row) * 8;
  int32_t* row_out = output + static_cast<int64_t>(row) * kTopK;

  __shared__ FastTopKShared s;

  if (length <= static_cast<uint32_t>(kTopK)) {
    if (req_u_blocks != nullptr && m_req == 1) {
      for (uint32_t i = tx; i < length; i += kTopKThreads) {
        req_u_blocks[i] = static_cast<int32_t>(i);
        req_u_mask[i] = static_cast<uint8_t>(1u);
      }
      if (tx == 0u) {
        int32_t tot = static_cast<int32_t>(length);
        const int32_t tb0 = visible[m + row];
        if (tb0 >= 0) {
          req_u_blocks[tot] = tb0;
          req_u_mask[tot] = static_cast<uint8_t>(1u);
          ++tot;
        }
        req_u_count[0] = tot;
      }
      return;
    }
    if (use_l2_umask) {
      const uint32_t full_w = length >> 5;
      const uint32_t rem_b = length & 31u;
      const int32_t tb = __ldg(&visible[m + row]);
      for (uint32_t w = tx; w < max_words; w += kTopKThreads) {
        uint32_t val =
            (w < full_w) ? 0xffffffffu
                         : ((w == full_w && rem_b) ? ((1u << rem_b) - 1u) : 0u);
        if (tb >= 0 && (static_cast<uint32_t>(tb) >> 5) == w) {
          val |= (1u << (tb & 31));
        }
        stcg_u32(&my_row_bits[w], val);
      }
    } else {
      for (uint32_t i = tx; i < static_cast<uint32_t>(kTopK);
           i += kTopKThreads) {
        row_out[i] = i < length ? static_cast<int32_t>(i) : -1;
      }
      if (req_u_blocks == nullptr) return;
    }
    // Fall through to Step 7 direct union handoff.
  } else {
    const float* row_scores =
        PackedScores ? (scores + static_cast<int64_t>(req_first) * columns +
                        static_cast<int64_t>(r_loc) * score_stride)
                     : (scores + static_cast<int64_t>(row) * columns);
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u);
    const bool reg_cache_1pass =
        single_cta && (length <= static_cast<uint32_t>(kRegCacheMaxLen)) &&
        (length <= static_cast<uint32_t>(hist_min_len));

    // Scalarized register cache for ALL length <= 4096 (16K context):
    // 4 iterations x 4 floats/thread = 16 floats/thread = 4096 floats/CTA,
    // ZERO local-memory stack frame!
    uint32_t rk0 = 0, rk1 = 0, rk2 = 0, rk3 = 0;
    uint32_t rk4 = 0, rk5 = 0, rk6 = 0, rk7 = 0;
    uint32_t rk8 = 0, rk9 = 0, rk10 = 0, rk11 = 0;
    uint32_t rk12 = 0, rk13 = 0, rk14 = 0, rk15 = 0;
    uint16_t rb0 = 0, rb1 = 0, rb2 = 0, rb3 = 0;
    uint16_t rb4 = 0, rb5 = 0, rb6 = 0, rb7 = 0;
    uint16_t rb8 = 0, rb9 = 0, rb10 = 0, rb11 = 0;
    uint16_t rb12 = 0, rb13 = 0, rb14 = 0, rb15 = 0;
    uint16_t r_valid = 0u;

    uint32_t c0, c1;
    const uint32_t b0 = (kHistBins - 1u) - tx * 2u;
    const uint32_t b1 = b0 - 1u;

    if (length <= static_cast<uint32_t>(hist_min_len)) {
      if (reg_cache_1pass) {
        // Prefetch all float4 score tiles BEFORE zeroing SMEM hist4!
        float4 fv0 = {}, fv1 = {}, fv2 = {}, fv3 = {};
        auto pref4 = [&](uint32_t base, float4& fv, int bit_off) {
          if (aligned4 && base + 4u <= length) {
            fv = *reinterpret_cast<const float4*>(row_scores + base);
            r_valid |= static_cast<uint16_t>(0xfu << bit_off);
          } else if (base < length) {
            if (base + 0u < length) {
              fv.x = row_scores[base + 0u];
              r_valid |= static_cast<uint16_t>(1u << (bit_off + 0));
            }
            if (base + 1u < length) {
              fv.y = row_scores[base + 1u];
              r_valid |= static_cast<uint16_t>(1u << (bit_off + 1));
            }
            if (base + 2u < length) {
              fv.z = row_scores[base + 2u];
              r_valid |= static_cast<uint16_t>(1u << (bit_off + 2));
            }
            if (base + 3u < length) {
              fv.w = row_scores[base + 3u];
              r_valid |= static_cast<uint16_t>(1u << (bit_off + 3));
            }
          }
        };
        pref4(tx * 4u, fv0, 0);
        if (1024u < length) pref4(1024u + tx * 4u, fv1, 4);
        if (2048u < length) pref4(2048u + tx * 4u, fv2, 8);
        if (3072u < length) pref4(3072u + tx * 4u, fv3, 12);

        uint4* hist4_v = reinterpret_cast<uint4*>(s.buf.hist4);
        hist4_v[tx] = make_uint4(0u, 0u, 0u, 0u);
        hist4_v[tx + kTopKThreads] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        uint32_t* my_hist = s.buf.hist4[(tx >> 5) & 3u];

        auto bin4 = [&](const float4& fv, uint32_t& k0, uint32_t& k1,
                        uint32_t& k2, uint32_t& k3, uint16_t& bn0,
                        uint16_t& bn1, uint16_t& bn2, uint16_t& bn3,
                        int bit_off) {
          const uint32_t m4 = (r_valid >> bit_off) & 0xfu;
          if (m4 == 0xfu) {
            k0 = ordered_float_bits(fv.x);
            uint32_t h0 = coarse_bin_from_ordered(k0);
            bn0 = static_cast<uint16_t>(h0);
            atomicAdd(&my_hist[h0], 1u);
            k1 = ordered_float_bits(fv.y);
            uint32_t h1 = coarse_bin_from_ordered(k1);
            bn1 = static_cast<uint16_t>(h1);
            atomicAdd(&my_hist[h1], 1u);
            k2 = ordered_float_bits(fv.z);
            uint32_t h2 = coarse_bin_from_ordered(k2);
            bn2 = static_cast<uint16_t>(h2);
            atomicAdd(&my_hist[h2], 1u);
            k3 = ordered_float_bits(fv.w);
            uint32_t h3 = coarse_bin_from_ordered(k3);
            bn3 = static_cast<uint16_t>(h3);
            atomicAdd(&my_hist[h3], 1u);
          } else if (m4) {
            if (m4 & 1u) {
              k0 = ordered_float_bits(fv.x);
              uint32_t h = coarse_bin_from_ordered(k0);
              bn0 = static_cast<uint16_t>(h);
              atomicAdd(&my_hist[h], 1u);
            }
            if (m4 & 2u) {
              k1 = ordered_float_bits(fv.y);
              uint32_t h = coarse_bin_from_ordered(k1);
              bn1 = static_cast<uint16_t>(h);
              atomicAdd(&my_hist[h], 1u);
            }
            if (m4 & 4u) {
              k2 = ordered_float_bits(fv.z);
              uint32_t h = coarse_bin_from_ordered(k2);
              bn2 = static_cast<uint16_t>(h);
              atomicAdd(&my_hist[h], 1u);
            }
            if (m4 & 8u) {
              k3 = ordered_float_bits(fv.w);
              uint32_t h = coarse_bin_from_ordered(k3);
              bn3 = static_cast<uint16_t>(h);
              atomicAdd(&my_hist[h], 1u);
            }
          }
        };
        bin4(fv0, rk0, rk1, rk2, rk3, rb0, rb1, rb2, rb3, 0);
        if (1024u < length)
          bin4(fv1, rk4, rk5, rk6, rk7, rb4, rb5, rb6, rb7, 4);
        if (2048u < length)
          bin4(fv2, rk8, rk9, rk10, rk11, rb8, rb9, rb10, rb11, 8);
        if (3072u < length)
          bin4(fv3, rk12, rk13, rk14, rk15, rb12, rb13, rb14, rb15, 12);
      } else {
        uint4* hist4_v = reinterpret_cast<uint4*>(s.buf.hist4);
        hist4_v[tx] = make_uint4(0u, 0u, 0u, 0u);
        hist4_v[tx + kTopKThreads] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        uint32_t* my_hist = s.buf.hist4[(tx >> 5) & 3u];
        if (aligned4) {
          const uint32_t vec_end = length & ~3u;
          for (uint32_t base = tx * 4u; base < vec_end;
               base += kTopKThreads * 4u) {
            const float4 v =
                *reinterpret_cast<const float4*>(row_scores + base);
            atomicAdd(
                &my_hist[coarse_bin_from_ordered(ordered_float_bits(v.x))], 1u);
            atomicAdd(
                &my_hist[coarse_bin_from_ordered(ordered_float_bits(v.y))], 1u);
            atomicAdd(
                &my_hist[coarse_bin_from_ordered(ordered_float_bits(v.z))], 1u);
            atomicAdd(
                &my_hist[coarse_bin_from_ordered(ordered_float_bits(v.w))], 1u);
          }
          if (vec_end + tx < length) {
            atomicAdd(&my_hist[coarse_bin_from_ordered(
                          ordered_float_bits(row_scores[vec_end + tx]))],
                      1u);
          }
        } else {
          for (uint32_t col = tx; col < length; col += kTopKThreads) {
            atomicAdd(&my_hist[coarse_bin_from_ordered(
                          ordered_float_bits(row_scores[col]))],
                      1u);
          }
        }
      }
      __syncthreads();
      c0 = s.buf.hist4[0][b0] + s.buf.hist4[1][b0] + s.buf.hist4[2][b0] +
           s.buf.hist4[3][b0];
      c1 = s.buf.hist4[0][b1] + s.buf.hist4[1][b1] + s.buf.hist4[2][b1] +
           s.buf.hist4[3][b1];
    } else {
      c0 = row_hist[b0];
      c1 = row_hist[b1];
    }

    const uint32_t pair_sum = c0 + c1;
    uint32_t pair_prefix = 0u;
    FastTopKShared::ScanU32(s.cub_tmp.scan_u32)
        .ExclusiveSum(pair_sum, pair_prefix);
    if (pair_prefix < static_cast<uint32_t>(kTopK) &&
        pair_prefix + pair_sum >= static_cast<uint32_t>(kTopK)) {
      if (pair_prefix + c0 >= static_cast<uint32_t>(kTopK)) {
        s.thresh_bin = b0;
        s.greater_total = pair_prefix;
        s.thresh_count = c0;
      } else {
        s.thresh_bin = b1;
        s.greater_total = pair_prefix + c0;
        s.thresh_count = c1;
      }
    }
    if (single_cta && tx == 0u) {
      s.greater_seen = 0u;
      s.equal_seen = 0u;
    }
    __syncthreads();

    const uint32_t thresh_bin = s.thresh_bin;
    const uint32_t greater_total = s.greater_total;
    const uint32_t thresh_count = s.thresh_count;
    const uint32_t remaining = static_cast<uint32_t>(kTopK) - greater_total;
    const bool collect_ties =
        (thresh_count <= static_cast<uint32_t>(kMaxTieCap));
    const bool use_smem_tie =
        single_cta && (thresh_count <= static_cast<uint32_t>(kSmemTieCap));

    int32_t* row_greater = ws_greater + static_cast<int64_t>(row) * kTopK;
    uint32_t* row_tie_keys =
        ws_tie_keys + static_cast<int64_t>(row) * kMaxTieCap;
    int32_t* row_tie_idx = ws_tie_idx + static_cast<int64_t>(row) * kMaxTieCap;

    auto emit_gt_non_umask = [&](bool is_gt, uint32_t col) {
      const uint32_t mask_g = __ballot_sync(0xffffffffu, is_gt);
      if (mask_g) {
        int base = 0;
        if (lane == 0u) {
          base = static_cast<int>(
              single_cta ? atomicAdd(&s.greater_seen,
                                     static_cast<uint32_t>(__popc(mask_g)))
                         : atomicAdd(&row_meta[0],
                                     static_cast<uint32_t>(__popc(mask_g))));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_gt) {
          const int pos = base + __popc(mask_g & ((1u << lane) - 1u));
          if (single_cta) {
            s.selected[pos] = static_cast<int32_t>(col);
          } else {
            row_greater[pos] = static_cast<int32_t>(col);
          }
        }
      }
    };

    auto emit_tie = [&](bool is_tie, uint32_t key, uint32_t col) {
      if (!collect_ties) return;
      const uint32_t mask_t = __ballot_sync(0xffffffffu, is_tie);
      if (mask_t) {
        int base = 0;
        if (lane == 0u) {
          base = static_cast<int>(
              single_cta ? atomicAdd(&s.equal_seen,
                                     static_cast<uint32_t>(__popc(mask_t)))
                         : atomicAdd(&row_meta[1],
                                     static_cast<uint32_t>(__popc(mask_t))));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (is_tie) {
          const int pos = base + __popc(mask_t & ((1u << lane) - 1u));
          if (use_smem_tie) {
            s.buf.tie.keys[pos] = key;
            s.buf.tie.idx[pos] = static_cast<int32_t>(col);
          } else {
            row_tie_keys[pos] = key;
            row_tie_idx[pos] = static_cast<int32_t>(col);
          }
        }
      }
    };

    // Step 2: Emit strictly-greater (ZERO-atomic 3-shuffle bitset packing when
    // use_l2_umask!) and threshold-bin candidates.
    if (reg_cache_1pass) {
      auto pack_emit4 = [&](uint32_t it, uint32_t k0, uint32_t k1, uint32_t k2,
                            uint32_t k3, uint16_t bn0, uint16_t bn1,
                            uint16_t bn2, uint16_t bn3, int bit_off) {
        const uint32_t base = (it * kTopKThreads + tx) * 4u;
        const uint32_t m4 = (r_valid >> bit_off) & 0xfu;
        const bool v0 = (m4 & 1u) != 0u;
        const bool v1 = (m4 & 2u) != 0u;
        const bool v2 = (m4 & 4u) != 0u;
        const bool v3 = (m4 & 8u) != 0u;
        const bool g0 = v0 && (static_cast<uint32_t>(bn0) > thresh_bin);
        const bool g1 = v1 && (static_cast<uint32_t>(bn1) > thresh_bin);
        const bool g2 = v2 && (static_cast<uint32_t>(bn2) > thresh_bin);
        const bool g3 = v3 && (static_cast<uint32_t>(bn3) > thresh_bin);
        if (use_l2_umask) {
          uint32_t bits4 = (static_cast<uint32_t>(g0) << 0) |
                           (static_cast<uint32_t>(g1) << 1) |
                           (static_cast<uint32_t>(g2) << 2) |
                           (static_cast<uint32_t>(g3) << 3);
          uint32_t w = bits4 << ((tx & 7u) * 4u);
          w |= __shfl_xor_sync(0xffffffffu, w, 1);
          w |= __shfl_xor_sync(0xffffffffu, w, 2);
          w |= __shfl_xor_sync(0xffffffffu, w, 4);
          if ((tx & 7u) == 0u) s.row_bits[(it * kTopKThreads + tx) >> 3] = w;
        } else {
          emit_gt_non_umask(g0, base + 0u);
          emit_gt_non_umask(g1, base + 1u);
          emit_gt_non_umask(g2, base + 2u);
          emit_gt_non_umask(g3, base + 3u);
        }
        emit_tie(v0 && (static_cast<uint32_t>(bn0) == thresh_bin), k0,
                 base + 0u);
        emit_tie(v1 && (static_cast<uint32_t>(bn1) == thresh_bin), k1,
                 base + 1u);
        emit_tie(v2 && (static_cast<uint32_t>(bn2) == thresh_bin), k2,
                 base + 2u);
        emit_tie(v3 && (static_cast<uint32_t>(bn3) == thresh_bin), k3,
                 base + 3u);
      };
      pack_emit4(0u, rk0, rk1, rk2, rk3, rb0, rb1, rb2, rb3, 0);
      if (1024u < length)
        pack_emit4(1u, rk4, rk5, rk6, rk7, rb4, rb5, rb6, rb7, 4);
      if (2048u < length)
        pack_emit4(2u, rk8, rk9, rk10, rk11, rb8, rb9, rb10, rb11, 8);
      if (3072u < length)
        pack_emit4(3u, rk12, rk13, rk14, rk15, rb12, rb13, rb14, rb15, 12);
      if (use_l2_umask) {
        const uint32_t written_w = ((length + 1023u) >> 10) << 5;
        for (uint32_t w = written_w + tx; w < min(128u, max_words);
             w += kTopKThreads) {
          s.row_bits[w] = 0u;
        }
      }
    } else {
      const uint32_t eff_parts = single_cta ? 1u : static_cast<uint32_t>(parts);
      // 32-aligned disjoint chunks -> ZERO global atomics for my_row_bits!
      const uint32_t chunk =
          (((length + eff_parts - 1u) / eff_parts) + 31u) & ~31u;
      const uint32_t start =
          single_cta ? 0u : min(static_cast<uint32_t>(part) * chunk, length);
      const uint32_t end = single_cta ? length : min(start + chunk, length);
      const uint32_t end_words = (end + 31u) >> 5;
      for (uint32_t tile = start; tile < end; tile += kTopKThreads * 4u) {
        const uint32_t base = tile + tx * 4u;
        uint32_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        uint32_t b_0 = 0, b_1 = 0, b_2 = 0, b_3 = 0;
        bool v0 = false, v1 = false, v2 = false, v3 = false;
        if (aligned4 && base + 4u <= end) {
          const float4 fv = *reinterpret_cast<const float4*>(row_scores + base);
          k0 = ordered_float_bits(fv.x);
          b_0 = coarse_bin_from_ordered(k0);
          v0 = true;
          k1 = ordered_float_bits(fv.y);
          b_1 = coarse_bin_from_ordered(k1);
          v1 = true;
          k2 = ordered_float_bits(fv.z);
          b_2 = coarse_bin_from_ordered(k2);
          v2 = true;
          k3 = ordered_float_bits(fv.w);
          b_3 = coarse_bin_from_ordered(k3);
          v3 = true;
        } else if (base < end) {
          if (base + 0u < end) {
            k0 = ordered_float_bits(row_scores[base + 0u]);
            b_0 = coarse_bin_from_ordered(k0);
            v0 = true;
          }
          if (base + 1u < end) {
            k1 = ordered_float_bits(row_scores[base + 1u]);
            b_1 = coarse_bin_from_ordered(k1);
            v1 = true;
          }
          if (base + 2u < end) {
            k2 = ordered_float_bits(row_scores[base + 2u]);
            b_2 = coarse_bin_from_ordered(k2);
            v2 = true;
          }
          if (base + 3u < end) {
            k3 = ordered_float_bits(row_scores[base + 3u]);
            b_3 = coarse_bin_from_ordered(k3);
            v3 = true;
          }
        }
        const bool g0 = v0 && (b_0 > thresh_bin);
        const bool g1 = v1 && (b_1 > thresh_bin);
        const bool g2 = v2 && (b_2 > thresh_bin);
        const bool g3 = v3 && (b_3 > thresh_bin);
        if (use_l2_umask) {
          uint32_t bits4 = (static_cast<uint32_t>(g0) << 0) |
                           (static_cast<uint32_t>(g1) << 1) |
                           (static_cast<uint32_t>(g2) << 2) |
                           (static_cast<uint32_t>(g3) << 3);
          uint32_t w = bits4 << ((tx & 7u) * 4u);
          w |= __shfl_xor_sync(0xffffffffu, w, 1);
          w |= __shfl_xor_sync(0xffffffffu, w, 2);
          w |= __shfl_xor_sync(0xffffffffu, w, 4);
          const uint32_t widx = base >> 5;
          if ((tx & 7u) == 0u && widx < end_words) {
            stcg_u32(&my_row_bits[widx], w);
          }
        } else {
          emit_gt_non_umask(g0, base + 0u);
          emit_gt_non_umask(g1, base + 1u);
          emit_gt_non_umask(g2, base + 2u);
          emit_gt_non_umask(g3, base + 3u);
        }
        emit_tie(v0 && (b_0 == thresh_bin), k0, base + 0u);
        emit_tie(v1 && (b_1 == thresh_bin), k1, base + 1u);
        emit_tie(v2 && (b_2 == thresh_bin), k2, base + 2u);
        emit_tie(v3 && (b_3 == thresh_bin), k3, base + 3u);
      }
    }

    // Step 3: Device-wide fence and last-CTA handoff (skipped in single_cta).
    __syncthreads();
    if (!single_cta) {
      if (tx == 0u) {
        __threadfence();
        const uint32_t prev = atomicAdd(&row_meta[2], 1u);
        s.is_last = (prev == static_cast<uint32_t>(parts - 1)) ? 1u : 0u;
      }
      __syncthreads();
      if (!s.is_last) return;

      if (use_l2_umask) {
        // Zero any words beyond length up to max_words & set tail_blk
        // race-free.
        const uint32_t len_words = (length + 31u) >> 5;
        const int32_t tb = __ldg(&visible[m + row]);
        for (uint32_t w = len_words + tx; w < max_words; w += kTopKThreads) {
          uint32_t val = 0u;
          if (tb >= 0 && (static_cast<uint32_t>(tb) >> 5) == w) {
            val = (1u << (tb & 31));
          }
          stcg_u32(&my_row_bits[w], val);
        }
        if (tx == 0u && tb >= 0 &&
            (static_cast<uint32_t>(tb) >> 5) < len_words) {
          atomicOr(&my_row_bits[static_cast<uint32_t>(tb) >> 5],
                   1u << (tb & 31));
        }
        __syncthreads();
      } else {
        for (uint32_t i = tx; i < greater_total; i += kTopKThreads) {
          s.selected[i] = ldcg_s32(&row_greater[i]);
        }
        __syncthreads();
      }
    }

    // Step 4b: Exact tie-bin selection -> emits into s.row_bits (SMEM!) if
    // (single_cta && reg_cache_1pass && use_l2_umask), my_row_bits if
    // (!single_cta && use_l2_umask), or s.selected if !use_l2_umask.
    const bool use_smem_row_bits = use_l2_umask && reg_cache_1pass;
    uint32_t* tie_dst_bits =
        use_l2_umask ? (use_smem_row_bits ? s.row_bits : my_row_bits) : nullptr;
    if (collect_ties) {
      if (thresh_count == remaining) {
        for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
          const int32_t cid =
              use_smem_tie
                  ? s.buf.tie.idx[i]
                  : (single_cta ? row_tie_idx[i] : ldcg_s32(&row_tie_idx[i]));
          if (use_l2_umask) {
            const uint32_t ub = static_cast<uint32_t>(cid);
            atomicOr(&tie_dst_bits[ub >> 5], 1u << (ub & 31u));
          } else {
            s.selected[greater_total + i] = cid;
          }
        }
        if (!use_l2_umask) __syncthreads();
      } else if (thresh_count <= static_cast<uint32_t>(kSmemTieCap)) {
        if (!use_smem_tie) {
          for (uint32_t i = tx; i < thresh_count; i += kTopKThreads) {
            s.buf.tie.keys[i] =
                single_cta ? row_tie_keys[i] : ldcg_u32(&row_tie_keys[i]);
            s.buf.tie.idx[i] =
                single_cta ? row_tie_idx[i] : ldcg_s32(&row_tie_idx[i]);
          }
          __syncthreads();
        }
        if (thresh_count <= 32u) {
          warp_exact_rank_select(tx, s.buf.tie.keys, s.buf.tie.idx,
                                 thresh_count, remaining,
                                 s.selected + greater_total, tie_dst_bits);
          if (!use_l2_umask) __syncthreads();
        } else {
          fast_exact_tie_select(
              s, tx, thresh_bin, thresh_count, greater_total, remaining, length,
              [&](uint32_t i) { return s.buf.tie.keys[i]; },
              [&](uint32_t i) { return s.buf.tie.idx[i]; }, tie_dst_bits);
        }
      } else {
        fast_exact_tie_select(
            s, tx, thresh_bin, thresh_count, greater_total, remaining, length,
            [&](uint32_t i) {
              return single_cta ? row_tie_keys[i] : ldcg_u32(&row_tie_keys[i]);
            },
            [&](uint32_t i) {
              return single_cta ? row_tie_idx[i] : ldcg_s32(&row_tie_idx[i]);
            },
            tie_dst_bits);
      }
    } else {
      // Extreme pathological fallback: > 8192 elements in the threshold bin.
      uint32_t bin_base = 0u;
      int key_bits = 0;
      coarse_bin_range(thresh_bin, bin_base, key_bits);
      uint32_t rem = remaining;
      uint32_t prefix = 0u;
      uint32_t prefix_mask = 0u;
      int bits_left = key_bits;
      while (bits_left > 0) {
        const int width = min(8, bits_left);
        const int shift = bits_left - width;
        const uint32_t nbins = 1u << width;
        const uint32_t bmask = nbins - 1u;
        s.rad_hist[tx] = 0u;
        __syncthreads();
        for (uint32_t col = tx; col < length; col += kTopKThreads) {
          const uint32_t key = ordered_float_bits(row_scores[col]);
          if (coarse_bin_from_ordered(key) == thresh_bin) {
            const uint32_t off = key - bin_base;
            if ((off & prefix_mask) == prefix) {
              atomicAdd(&s.rad_hist[(off >> shift) & bmask], 1u);
            }
          }
        }
        __syncthreads();
        const uint32_t bin = (tx < nbins) ? ((nbins - 1u) - tx) : 0u;
        const uint32_t cnt = (tx < nbins) ? s.rad_hist[bin] : 0u;
        uint32_t pref = 0u;
        FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, pref);
        if (tx < nbins && pref < rem && pref + cnt >= rem) {
          s.pivot_bin = bin;
          s.gt_in_pass = pref;
        }
        __syncthreads();
        prefix |= (s.pivot_bin << shift);
        prefix_mask |= (bmask << shift);
        rem -= s.gt_in_pass;
        bits_left -= width;
      }

      const uint32_t pivot_key = bin_base + prefix;
      const uint32_t rem_ties = rem;
      if (tx == 0u) {
        s.greater_seen = 0u;
        s.equal_seen = 0u;
      }
      __syncthreads();

      for (uint32_t base = 0u; base < length; base += kTopKThreads) {
        const uint32_t col = base + tx;
        uint32_t gt = 0u, eq = 0u;
        if (col < length) {
          const uint32_t key = ordered_float_bits(row_scores[col]);
          if (coarse_bin_from_ordered(key) == thresh_bin) {
            gt = key > pivot_key ? 1u : 0u;
            eq = key == pivot_key ? 1u : 0u;
          }
        }
        const uint64_t counts = (static_cast<uint64_t>(gt) << 32) | eq;
        uint64_t prefix_counts = 0ULL, aggregate_counts = 0ULL;
        FastTopKShared::ScanU64(s.cub_tmp.scan_u64)
            .ExclusiveSum(counts, prefix_counts, aggregate_counts);
        __syncthreads();
        if (tx == 0u) {
          s.chunk_greater_base = s.greater_seen;
          s.chunk_equal_base = s.equal_seen;
          s.greater_seen += static_cast<uint32_t>(aggregate_counts >> 32);
          s.equal_seen += static_cast<uint32_t>(aggregate_counts);
        }
        __syncthreads();
        const uint32_t gt_before =
            s.chunk_greater_base + static_cast<uint32_t>(prefix_counts >> 32);
        const uint32_t eq_before =
            s.chunk_equal_base + static_cast<uint32_t>(prefix_counts);
        if (gt || (eq && eq_before < rem_ties)) {
          if (use_l2_umask) {
            atomicOr(&tie_dst_bits[col >> 5], 1u << (col & 31u));
          } else {
            const uint32_t offset =
                greater_total + gt_before + min(eq_before, rem_ties);
            s.selected[offset] = static_cast<int32_t>(col);
          }
        }
        __syncthreads();
      }
    }

    // Step 5: Flush SMEM row_bits -> global my_row_bits (ZERO global atomics!)
    // or emit sorted per-row output when !use_l2_umask.
    if (use_l2_umask) {
      if (use_smem_row_bits) {
        __syncthreads();
        const int32_t tb = __ldg(&visible[m + row]);
        if (tx == 0u && tb >= 0 && static_cast<uint32_t>(tb) < 4096u) {
          s.row_bits[static_cast<uint32_t>(tb) >> 5] |= (1u << (tb & 31));
        }
        __syncthreads();
        for (uint32_t w = tx; w < max_words; w += kTopKThreads) {
          uint32_t val = (w < 128u) ? s.row_bits[w] : 0u;
          if (tb >= 4096 && (static_cast<uint32_t>(tb) >> 5) == w) {
            val |= (1u << (tb & 31));
          }
          stcg_u32(&my_row_bits[w], val);
        }
      } else if (single_cta) {
        // single_cta with parts == 1 and length > 4096 wrote directly to
        // my_row_bits; zero remaining words & set tail block race-free.
        __syncthreads();
        const uint32_t len_words = (length + 31u) >> 5;
        const int32_t tb = __ldg(&visible[m + row]);
        for (uint32_t w = len_words + tx; w < max_words; w += kTopKThreads) {
          uint32_t val = 0u;
          if (tb >= 0 && (static_cast<uint32_t>(tb) >> 5) == w) {
            val = (1u << (tb & 31));
          }
          stcg_u32(&my_row_bits[w], val);
        }
        if (tx == 0u && tb >= 0 &&
            (static_cast<uint32_t>(tb) >> 5) < len_words) {
          atomicOr(&my_row_bits[static_cast<uint32_t>(tb) >> 5],
                   1u << (tb & 31));
        }
      }
    } else {
      const bool direct_m1_union = (req_u_blocks != nullptr && m_req == 1);
      int32_t* dst_arr = direct_m1_union ? req_u_blocks : row_out;
      if (length <= static_cast<uint32_t>(kBitsetMaxLen)) {
        const int32_t i0 = s.selected[tx * 2u];
        const int32_t i1 = s.selected[tx * 2u + 1u];
        __syncthreads();
        const uint32_t n_words = (length + 31u) >> 5;
        for (uint32_t w = tx; w < n_words; w += kTopKThreads) {
          s.buf.bits[w] = 0u;
        }
        __syncthreads();
        atomicOr(&s.buf.bits[static_cast<uint32_t>(i0) >> 5], 1u << (i0 & 31));
        atomicOr(&s.buf.bits[static_cast<uint32_t>(i1) >> 5], 1u << (i1 & 31));
        __syncthreads();

        if (n_words <= kTopKThreads) {
          uint32_t w = (tx < n_words) ? s.buf.bits[tx] : 0u;
          const uint32_t cnt = __popc(w);
          uint32_t off = 0u;
          FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, off);
          while (w) {
            const int b = __ffs(w) - 1;
            dst_arr[off] = static_cast<int32_t>((tx << 5) | b);
            if (direct_m1_union) req_u_mask[off] = static_cast<uint8_t>(1u);
            ++off;
            w &= w - 1u;
          }
        } else {
          const uint32_t w_per_t = (n_words + kTopKThreads - 1u) >> 8;
          const uint32_t w_beg = tx * w_per_t;
          const uint32_t w_end = min(w_beg + w_per_t, n_words);
          uint32_t ws[8];
          uint32_t cnt = 0u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t w =
                (k < w_per_t && w_beg + k < w_end) ? s.buf.bits[w_beg + k] : 0u;
            ws[k] = w;
            cnt += __popc(w);
          }
          uint32_t off = 0u;
          FastTopKShared::ScanU32(s.cub_tmp.scan_u32).ExclusiveSum(cnt, off);
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            if (k >= w_per_t) break;
            uint32_t w = ws[k];
            const uint32_t base = (w_beg + k) << 5;
            while (w) {
              const int b = __ffs(w) - 1;
              dst_arr[off] = static_cast<int32_t>(base | b);
              if (direct_m1_union) req_u_mask[off] = static_cast<uint8_t>(1u);
              ++off;
              w &= w - 1u;
            }
          }
        }
      } else {
        for (uint32_t k = 2u; k <= static_cast<uint32_t>(kTopK); k <<= 1) {
          for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t low_mask = j - 1u;
            const uint32_t i = ((tx & ~low_mask) << 1) | (tx & low_mask);
            const uint32_t ixj = i | j;
            const bool asc = ((i & k) == 0u);
            const int32_t a = s.selected[i];
            const int32_t b = s.selected[ixj];
            if ((a > b) == asc) {
              s.selected[i] = b;
              s.selected[ixj] = a;
            }
            __syncthreads();
          }
        }
        dst_arr[tx * 2u] = s.selected[tx * 2u];
        dst_arr[tx * 2u + 1u] = s.selected[tx * 2u + 1u];
        if (direct_m1_union) {
          req_u_mask[tx * 2u] = static_cast<uint8_t>(1u);
          req_u_mask[tx * 2u + 1u] = static_cast<uint8_t>(1u);
        }
      }
      if (direct_m1_union && tx == 0u) {
        int32_t tot = kTopK;
        const int32_t tb0 = visible[m + row];
        if (tb0 >= 0) {
          req_u_blocks[tot] = tb0;
          req_u_mask[tot] = static_cast<uint8_t>(1u);
          ++tot;
        }
        req_u_count[0] = tot;
      }
    }

    // Step 6: Self-clean per-row histogram & multi-CTA counters.
    if (length > static_cast<uint32_t>(hist_min_len)) {
      row_hist[tx] = 0u;
      row_hist[tx + 256u] = 0u;
    }
    if (!single_cta && tx < 8u) {
      row_meta[tx] = 0u;
    }

    if (req_u_blocks == nullptr || m_req == 1) return;
  }

  // Step 7: Last arriving row of request `req` compacts `req_umask` per-row
  // bitsets (<= 256K ctx, dynamic 8/16/32-bit compaction, ZERO cleanup!) or
  // runs per-request 3-level parallel Merge-Path Dedup (> 256K ctx).
  __syncthreads();
  if (tx == 0u) {
    __threadfence();
    const uint32_t prev = atomicAdd(&req_union_meta[0], 1u);
    s.is_last = (prev == static_cast<uint32_t>(m_req - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s.is_last) return;

  if (use_l2_umask) {
    if (max_blk_plus1 <= 0) {
      if (tx == 0u) {
        req_u_count[0] = 0;
        req_union_meta[0] = 0u;
      }
      return;
    }
    uint32_t global_u = 0u;
    if (max_blk_plus1 <= 2048) {
      // 8-bit/thread: 256 threads cover <= 2048 blocks (8K ctx) in 1 iter!
      const uint32_t max_bytes =
          (static_cast<uint32_t>(max_blk_plus1) + 7u) >> 3;
      const size_t row_byte_stride = static_cast<size_t>(max_words) * 4u;
      const uint8_t* rb_bytes = reinterpret_cast<const uint8_t*>(req_umask);
      const uint32_t bi = tx;
      uint32_t rb[8], any = 0u;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t v =
            (r < m_req && bi < max_bytes)
                ? static_cast<uint32_t>(ldcg_u8(
                      &rb_bytes[static_cast<size_t>(r) * row_byte_stride + bi]))
                : 0u;
        rb[r] = v;
        any |= v;
      }
      uint32_t off = 0u, chunk_u = 0u;
      FastTopKShared::ScanU32(s.cub_tmp.scan_u32)
          .ExclusiveSum(__popc(any), off, chunk_u);
      uint32_t dst = off;
      const int32_t base_b = static_cast<int32_t>(bi << 3);
      while (any) {
        const int bit = __ffs(any) - 1;
        any &= any - 1u;
        uint32_t msk = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) msk |= (((rb[r] >> bit) & 1u) << r);
        req_u_blocks[dst] = base_b | bit;
        req_u_mask[dst] = static_cast<uint8_t>(msk);
        ++dst;
      }
      global_u = chunk_u;
    } else if (max_blk_plus1 <= 4096) {
      // 16-bit/thread: 256 threads cover <= 4096 blocks (16K ctx) in 1 iter!
      const uint32_t max_h = (static_cast<uint32_t>(max_blk_plus1) + 15u) >> 4;
      const size_t row_h_stride = static_cast<size_t>(max_words) * 2u;
      const uint16_t* rb_h = reinterpret_cast<const uint16_t*>(req_umask);
      const uint32_t hi = tx;
      uint32_t rb[8], any = 0u;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t v =
            (r < m_req && hi < max_h)
                ? static_cast<uint32_t>(ldcg_u16(
                      &rb_h[static_cast<size_t>(r) * row_h_stride + hi]))
                : 0u;
        rb[r] = v;
        any |= v;
      }
      uint32_t off = 0u, chunk_u = 0u;
      FastTopKShared::ScanU32(s.cub_tmp.scan_u32)
          .ExclusiveSum(__popc(any), off, chunk_u);
      uint32_t dst = off;
      const int32_t base_b = static_cast<int32_t>(hi << 4);
      while (any) {
        const int bit = __ffs(any) - 1;
        any &= any - 1u;
        uint32_t msk = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) msk |= (((rb[r] >> bit) & 1u) << r);
        req_u_blocks[dst] = base_b | bit;
        req_u_mask[dst] = static_cast<uint8_t>(msk);
        ++dst;
      }
      global_u = chunk_u;
    } else {
      // 32-bit/thread: 256 threads cover 8192 blocks (32K ctx) per iteration!
      for (uint32_t w_base = 0u; w_base < max_words; w_base += kTopKThreads) {
        const uint32_t w = w_base + tx;
        uint32_t rb[8], any = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const uint32_t v =
              (r < m_req && w < max_words)
                  ? ldcg_u32(&req_umask[static_cast<size_t>(r) * max_words + w])
                  : 0u;
          rb[r] = v;
          any |= v;
        }
        uint32_t off = 0u, chunk_u = 0u;
        FastTopKShared::ScanU32(s.cub_tmp.scan_u32)
            .ExclusiveSum(__popc(any), off, chunk_u);
        if (w_base + kTopKThreads < max_words) __syncthreads();
        uint32_t dst = global_u + off;
        const int32_t base_b = static_cast<int32_t>(w << 5);
        while (any) {
          const int bit = __ffs(any) - 1;
          any &= any - 1u;
          uint32_t msk = 0u;
#pragma unroll
          for (int r = 0; r < 8; ++r) msk |= (((rb[r] >> bit) & 1u) << r);
          req_u_blocks[dst] = base_b | bit;
          req_u_mask[dst] = static_cast<uint8_t>(msk);
          ++dst;
        }
        global_u += chunk_u;
      }
    }
    if (tx == 0u) {
      req_u_count[0] = static_cast<int32_t>(global_u);
      req_union_meta[0] = 0u;
    }
  } else {
    // > 256K context fallback: per-request 3-level parallel Merge-Path Dedup.
    // Request `req` has m_req >= 2 finished rows -> >= 16384 disjoint tie
    // slots.
    constexpr uint32_t kSlotStride = 513u;
    const size_t req_tie_off =
        static_cast<size_t>(req_first) * static_cast<size_t>(kMaxTieCap);
    int32_t* bufA_k = ws_tie_idx + req_tie_off;
    uint32_t* bufA_m = ws_tie_keys + req_tie_off;
    int32_t* bufB_k = bufA_k + 8192;
    uint32_t* bufB_m = bufA_m + 8192;

    if (tx < 8u) {
      if (static_cast<int>(tx) < m_req) {
        const int r_abs = req_first + static_cast<int>(tx);
        const int32_t vis_r = min(max(ldcg_s32(&visible[r_abs]), 0), columns);
        const int32_t k_r = min(vis_r, kTopK);
        const int32_t tb_r = ldcg_s32(&visible[m + r_abs]);
        s.merge_lens[tx] = static_cast<uint32_t>(k_r + (tb_r >= 0 ? 1 : 0));
      } else {
        s.merge_lens[tx] = 0u;
      }
    }
    __syncthreads();

    for (int r = 0; r < m_req; ++r) {
      const int r_abs = req_first + r;
      const int32_t vis_r = min(max(ldcg_s32(&visible[r_abs]), 0), columns);
      const uint32_t k_r = static_cast<uint32_t>(min(vis_r, kTopK));
      const int32_t tb_r = ldcg_s32(&visible[m + r_abs]);
      int32_t* dst_k = bufA_k + static_cast<size_t>(r) * kSlotStride;
      uint32_t* dst_m = bufA_m + static_cast<size_t>(r) * kSlotStride;
      const uint32_t rb = 1u << r;
      for (uint32_t i = tx; i < k_r; i += kTopKThreads) {
        dst_k[i] = ldcg_s32(&output[static_cast<size_t>(r_abs) * kTopK + i]);
        dst_m[i] = rb;
      }
      if (tb_r >= 0 && tx == 0u) {
        dst_k[k_r] = tb_r;
        dst_m[k_r] = rb;
      }
    }
    __syncthreads();

    parallel_merge_dedup_level<4, uint32_t>(s, tx, bufA_k, bufA_m, kSlotStride,
                                            bufB_k, bufB_m, kSlotStride * 2u);
    parallel_merge_dedup_level<2, uint32_t>(s, tx, bufB_k, bufB_m,
                                            kSlotStride * 2u, bufA_k, bufA_m,
                                            kSlotStride * 4u);
    parallel_merge_dedup_level<1, uint8_t>(s, tx, bufA_k, bufA_m,
                                           kSlotStride * 4u, req_u_blocks,
                                           req_u_mask, kMaxUnionBlocks);
    if (tx == 0u) {
      req_u_count[0] = static_cast<int32_t>(s.merge_lens[0]);
      req_union_meta[0] = 0u;
    }
  }
}

inline void compute_page_shift(int page_size, int& page_shift, int& page_mask) {
  if (page_size > 0 && (page_size & (page_size - 1)) == 0) {
    page_shift = __builtin_ctz(page_size);
    page_mask = page_size - 1;
  } else {
    page_shift = -1;
    page_mask = 0;
  }
}

constexpr int kMqaFusedCtaBudget = 160;  // 2 CTAs/SM x 80 SMs
constexpr int kTopkCtaBudget = 160;      // 2 CTAs/SM x 80 SMs (>=2 parts @ B=8)

template <typename KernelFunc>
inline void configure_50pct_smem_once(KernelFunc fn) {
  static uint32_t configured_mask = 0u;
  const int dev = at::cuda::current_device();
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_mask & bit) == 0u) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                         50);
    configured_mask |= bit;
  }
}

void validate_mqa_inputs(const torch::Tensor& scores,
                         const torch::Tensor& visible, const torch::Tensor& q,
                         const torch::Tensor& cache, const torch::Tensor& table,
                         const torch::Tensor& requests,
                         const torch::Tensor& positions,
                         const torch::Tensor& lengths, double divisor,
                         int64_t compress) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
                  q.size(0) > 0 && q.size(0) <= 64 && q.size(1) == 4 &&
                  q.size(2) == 128 && table.dim() == 2 && table.size(0) >= 1 &&
                  table.size(0) <= 65535,
              "Shared-key MQA requires FP16 M1..64/H4/D128");
  const int m = q.size(0);
  TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 128 &&
                  cache.scalar_type() == at::kHalf &&
                  scores.scalar_type() == at::kFloat &&
                  scores.is_contiguous() && scores.size(0) == m &&
                  divisor > 0 && compress > 0,
              "Invalid MQA cache, scores, or scale");
  for (const auto& t : {table, requests, lengths, visible})
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == at::kInt,
                "MQA metadata must use same-device int32");
  TORCH_CHECK(scores.device() == q.device() && cache.device() == q.device() &&
                  requests.numel() >= m && positions.numel() >= m &&
                  visible.numel() >= m && lengths.numel() >= table.size(0),
              "MQA tensor extent mismatch");
  TORCH_CHECK(positions.device() == q.device() && positions.is_contiguous() &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "Positions must use contiguous same-device int32/int64");
  TORCH_CHECK(requests.is_contiguous() && lengths.is_contiguous() &&
                  visible.is_contiguous(),
              "MQA row metadata must be contiguous");
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
}

void mqa_out(torch::Tensor scores, torch::Tensor visible, torch::Tensor q,
             torch::Tensor cache, torch::Tensor table, torch::Tensor requests,
             torch::Tensor positions, torch::Tensor lengths, double divisor,
             int64_t compress) {
  const c10::cuda::CUDAGuard guard(q.device());
  validate_mqa_inputs(scores, visible, q, cache, table, requests, positions,
                      lengths, divisor, compress);
  const int m = q.size(0), columns = scores.size(1);
  if (!columns) return;
  int page_shift = -1, page_mask = 0;
  compute_page_shift(cache.size(1), page_shift, page_mask);
  const int nreq = static_cast<int>(table.size(0));
  const int total_col_tiles = (columns + 31) / 32;
  const int max_col_ctas = std::max(16, kMqaFusedCtaBudget / nreq);
  const dim3 grid(std::min(total_col_tiles, max_col_ctas), nreq);
  if (positions.scalar_type() == at::kLong) {
    configure_50pct_smem_once(mqa_multiquery<int64_t, false, false>);
    mqa_multiquery<int64_t, false, false>
        <<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            reinterpret_cast<const half*>(cache.data_ptr()),
            table.data_ptr<int>(), requests.data_ptr<int>(),
            positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
            scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
            cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
            q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
            cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
            divisor, compress);
  } else {
    configure_50pct_smem_once(mqa_multiquery<int32_t, false, false>);
    mqa_multiquery<int32_t, false, false>
        <<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            reinterpret_cast<const half*>(cache.data_ptr()),
            table.data_ptr<int>(), requests.data_ptr<int>(),
            positions.data_ptr<int>(), lengths.data_ptr<int>(),
            scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
            cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
            q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
            cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
            divisor, compress);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mqa_topk_impl(torch::Tensor output, torch::Tensor scores,
                   torch::Tensor visible, torch::Tensor ws_hist,
                   torch::Tensor ws_greater, torch::Tensor ws_tie_keys,
                   torch::Tensor ws_tie_idx, torch::Tensor ws_meta,
                   uint32_t* ws_umask_ptr, torch::Tensor q, torch::Tensor cache,
                   torch::Tensor table, torch::Tensor requests,
                   torch::Tensor positions, torch::Tensor lengths,
                   double divisor, int64_t compress, int u_stride,
                   int32_t* u_blocks_ptr, uint8_t* u_mask_ptr,
                   int32_t* u_count_ptr, uint32_t* ws_union_meta_ptr,
                   int32_t* tail_blks_ptr) {
  const c10::cuda::CUDAGuard guard(q.device());
  validate_mqa_inputs(scores, visible, q, cache, table, requests, positions,
                      lengths, divisor, compress);
  const int m = q.size(0), columns = scores.size(1);
  const int nreq = static_cast<int>(table.size(0));
  TORCH_CHECK(output.device() == q.device() && output.is_contiguous() &&
                  output.scalar_type() == at::kInt && output.dim() == 2 &&
                  output.size(0) == m && output.size(1) == kTopK,
              "QSA fused topk output must be contiguous int32 [M, 512]");
  TORCH_CHECK(
      ws_hist.device() == q.device() && ws_hist.is_contiguous() &&
          ws_hist.scalar_type() == at::kInt &&
          ws_hist.numel() >= m * kHistBins &&
          ws_greater.device() == q.device() && ws_greater.is_contiguous() &&
          ws_greater.scalar_type() == at::kInt &&
          ws_greater.numel() >= m * kTopK &&
          ws_tie_keys.device() == q.device() && ws_tie_keys.is_contiguous() &&
          ws_tie_keys.scalar_type() == at::kInt &&
          ws_tie_keys.numel() >= m * kMaxTieCap &&
          ws_tie_idx.device() == q.device() && ws_tie_idx.is_contiguous() &&
          ws_tie_idx.scalar_type() == at::kInt &&
          ws_tie_idx.numel() >= m * kMaxTieCap &&
          ws_meta.device() == q.device() && ws_meta.is_contiguous() &&
          ws_meta.scalar_type() == at::kInt && ws_meta.numel() >= m * 8,
      "QSA fused topk workspace mismatch");
  if (!columns) {
    output.fill_(-1);
    visible.zero_();
    if (u_count_ptr != nullptr) {
      cudaMemsetAsync(u_count_ptr, 0,
                      static_cast<size_t>(nreq) * sizeof(int32_t),
                      at::cuda::getCurrentCUDAStream());
    }
    return;
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  int page_shift = -1, page_mask = 0;
  compute_page_shift(cache.size(1), page_shift, page_mask);
  const int total_col_tiles = (columns + 31) / 32;
  const int max_col_ctas = std::max(16, kMqaFusedCtaBudget / nreq);
  const dim3 score_grid(std::min(total_col_tiles, max_col_ctas), nreq);
  const int hist_min_len = kSingleCTAMaxLen;
  const bool packed_scores = (nreq == 1) || (u_blocks_ptr != nullptr);

  uint32_t* hist_ptr = reinterpret_cast<uint32_t*>(ws_hist.data_ptr<int32_t>());
  int32_t* greater_ptr = ws_greater.data_ptr<int32_t>();
  uint32_t* tie_keys_ptr =
      reinterpret_cast<uint32_t*>(ws_tie_keys.data_ptr<int32_t>());
  int32_t* tie_idx_ptr = ws_tie_idx.data_ptr<int32_t>();
  uint32_t* meta_ptr = reinterpret_cast<uint32_t*>(ws_meta.data_ptr<int32_t>());

  const int max_parts_by_cols = std::max(1, (columns + 255) / 256);
  const int target_parts = std::max(1, kTopkCtaBudget / m);
  const int parts = std::min(max_parts_by_cols, std::min(target_parts, 32));
  const dim3 topk_grid(parts, m);

  if (packed_scores) {
    if (positions.scalar_type() == at::kLong) {
      configure_50pct_smem_once(mqa_multiquery<int64_t, true, true>);
      mqa_multiquery<int64_t, true, true><<<score_grid, 128, 0, stream>>>(
          reinterpret_cast<const half*>(q.data_ptr()),
          reinterpret_cast<const half*>(cache.data_ptr()),
          table.data_ptr<int>(), requests.data_ptr<int>(),
          positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
          scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
          cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
          q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
          cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
          divisor, compress, hist_ptr, hist_min_len, tail_blks_ptr);
    } else {
      configure_50pct_smem_once(mqa_multiquery<int32_t, true, true>);
      mqa_multiquery<int32_t, true, true><<<score_grid, 128, 0, stream>>>(
          reinterpret_cast<const half*>(q.data_ptr()),
          reinterpret_cast<const half*>(cache.data_ptr()),
          table.data_ptr<int>(), requests.data_ptr<int>(),
          positions.data_ptr<int>(), lengths.data_ptr<int>(),
          scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
          cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
          q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
          cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
          divisor, compress, hist_ptr, hist_min_len, tail_blks_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    configure_50pct_smem_once(qsa_multicta_topk_kernel<true>);
    qsa_multicta_topk_kernel<true><<<topk_grid, kTopKThreads, 0, stream>>>(
        scores.data_ptr<float>(), visible.data_ptr<int32_t>(),
        output.data_ptr<int32_t>(), hist_ptr, greater_ptr, tie_keys_ptr,
        tie_idx_ptr, meta_ptr, ws_umask_ptr, columns, hist_min_len, m, nreq,
        u_stride, u_blocks_ptr, u_mask_ptr, u_count_ptr, ws_union_meta_ptr);
  } else {
    if (positions.scalar_type() == at::kLong) {
      configure_50pct_smem_once(mqa_multiquery<int64_t, true, false>);
      mqa_multiquery<int64_t, true, false><<<score_grid, 128, 0, stream>>>(
          reinterpret_cast<const half*>(q.data_ptr()),
          reinterpret_cast<const half*>(cache.data_ptr()),
          table.data_ptr<int>(), requests.data_ptr<int>(),
          positions.data_ptr<int64_t>(), lengths.data_ptr<int>(),
          scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
          cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
          q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
          cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
          divisor, compress, hist_ptr, hist_min_len, tail_blks_ptr);
    } else {
      configure_50pct_smem_once(mqa_multiquery<int32_t, true, false>);
      mqa_multiquery<int32_t, true, false><<<score_grid, 128, 0, stream>>>(
          reinterpret_cast<const half*>(q.data_ptr()),
          reinterpret_cast<const half*>(cache.data_ptr()),
          table.data_ptr<int>(), requests.data_ptr<int>(),
          positions.data_ptr<int>(), lengths.data_ptr<int>(),
          scores.data_ptr<float>(), visible.data_ptr<int>(), m, columns,
          cache.size(0), cache.size(1), page_shift, page_mask, table.size(1),
          q.stride(0), q.stride(1), q.stride(2), cache.stride(0),
          cache.stride(1), cache.stride(3), table.stride(0), table.stride(1),
          divisor, compress, hist_ptr, hist_min_len, tail_blks_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    configure_50pct_smem_once(qsa_multicta_topk_kernel<false>);
    qsa_multicta_topk_kernel<false><<<topk_grid, kTopKThreads, 0, stream>>>(
        scores.data_ptr<float>(), visible.data_ptr<int32_t>(),
        output.data_ptr<int32_t>(), hist_ptr, greater_ptr, tie_keys_ptr,
        tie_idx_ptr, meta_ptr, ws_umask_ptr, columns, hist_min_len, m, nreq,
        u_stride, u_blocks_ptr, u_mask_ptr, u_count_ptr, ws_union_meta_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mqa_topk_out(torch::Tensor output, torch::Tensor scores,
                  torch::Tensor visible, torch::Tensor ws_hist,
                  torch::Tensor ws_greater, torch::Tensor ws_tie_keys,
                  torch::Tensor ws_tie_idx, torch::Tensor ws_meta,
                  torch::Tensor q, torch::Tensor cache, torch::Tensor table,
                  torch::Tensor requests, torch::Tensor positions,
                  torch::Tensor lengths, double divisor, int64_t compress) {
  mqa_topk_impl(output, scores, visible, ws_hist, ws_greater, ws_tie_keys,
                ws_tie_idx, ws_meta, nullptr, q, cache, table, requests,
                positions, lengths, divisor, compress, 0, nullptr, nullptr,
                nullptr, nullptr, nullptr);
}

void mqa_topk_union_out(
    torch::Tensor output, torch::Tensor scores, torch::Tensor visible,
    torch::Tensor ws_hist, torch::Tensor ws_greater, torch::Tensor ws_tie_keys,
    torch::Tensor ws_tie_idx, torch::Tensor ws_meta, torch::Tensor ws_umask,
    torch::Tensor u_blocks, torch::Tensor u_mask, torch::Tensor u_count,
    torch::Tensor ws_union_meta, torch::Tensor q, torch::Tensor cache,
    torch::Tensor table, torch::Tensor requests, torch::Tensor positions,
    torch::Tensor lengths, double divisor, int64_t compress) {
  const int m = static_cast<int>(q.size(0));
  const int nreq = static_cast<int>(table.size(0));
  TORCH_CHECK(nreq >= 1 && nreq <= kMaxUnionReqs && m >= nreq &&
                  (m % nreq) == 0 && (m / nreq) <= 8,
              "run_topk_union requires B=1..8 uniform M_req=1..8");
  const int m_req = m / nreq;
  const int u_stride = (u_blocks.dim() == 2)
                           ? static_cast<int>(u_blocks.size(1))
                           : kMaxUnionBlocks;
  TORCH_CHECK(visible.numel() >= 2 * m,
              "run_topk_union requires visible buffer of length >= 2*M");
  TORCH_CHECK(
      u_stride >= kMaxUnionBlocks && ws_umask.device() == q.device() &&
          ws_umask.is_contiguous() && ws_umask.scalar_type() == at::kInt &&
          ws_umask.numel() >= static_cast<int64_t>(nreq) * kL2UmaskWords &&
          u_blocks.device() == q.device() && u_blocks.is_contiguous() &&
          u_blocks.scalar_type() == at::kInt &&
          u_blocks.numel() >= static_cast<int64_t>(nreq) * u_stride &&
          u_mask.device() == q.device() && u_mask.is_contiguous() &&
          u_mask.scalar_type() == at::kByte &&
          u_mask.numel() >= static_cast<int64_t>(nreq) * u_stride &&
          u_count.device() == q.device() && u_count.is_contiguous() &&
          u_count.scalar_type() == at::kInt && u_count.numel() >= nreq &&
          ws_union_meta.device() == q.device() &&
          ws_union_meta.is_contiguous() &&
          ws_union_meta.scalar_type() == at::kInt &&
          ws_union_meta.numel() >= nreq,
      "run_topk_union output/workspace buffer mismatch");
  TORCH_CHECK(m_req == 1 || (ws_tie_keys.numel() >= m * kMaxTieCap &&
                             ws_tie_idx.numel() >= m * kMaxTieCap),
              "run_topk_union requires >= M*8192 tie workspace elements");
  mqa_topk_impl(output, scores, visible, ws_hist, ws_greater, ws_tie_keys,
                ws_tie_idx, ws_meta,
                reinterpret_cast<uint32_t*>(ws_umask.data_ptr<int32_t>()), q,
                cache, table, requests, positions, lengths, divisor, compress,
                u_stride, u_blocks.data_ptr<int32_t>(),
                u_mask.data_ptr<uint8_t>(), u_count.data_ptr<int32_t>(),
                reinterpret_cast<uint32_t*>(ws_union_meta.data_ptr<int32_t>()),
                visible.data_ptr<int32_t>() + m);
}

// ---------------------------------------------------------------------------
// Fused Main QSA Prep (D=256) + Indexer Pre-Indexer (D=128 Q & K) in 1 launch
// ---------------------------------------------------------------------------
namespace qpi_fused {

__device__ __forceinline__ int64_t load_idx(const void* ptr, bool is_i64,
                                            int64_t off) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[off]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[off]);
}

__device__ __forceinline__ int64_t fast_div_nonneg(int64_t x, int d,
                                                   int shift) {
  return (shift >= 0 && x >= 0) ? (x >> shift) : (x / d);
}

__device__ __forceinline__ int64_t fast_mod_nonneg(int64_t x, int d, int shift,
                                                   int mask) {
  return (shift >= 0 && x >= 0) ? (x & mask) : (x % d);
}

inline int host_pow2_shift(int x) {
  return (x > 0 && (x & (x - 1)) == 0) ? __builtin_ctz(x) : -1;
}

template <bool CosIsHalf>
__device__ __forceinline__ void norm_rope_d128(
    float x0, float x1, float x2, float x3, int64_t pos_t, int64_t pos_h,
    int64_t pos_w, const void* __restrict__ cos_sin_ptr, int64_t cos_sin_stride,
    const half* __restrict__ norm_w, float eps, bool is_mrope, int mrope_h,
    int mrope_w, half& o0, half& o1, half& o2, half& o3) {
  const int lane = threadIdx.x & 31;
  // Issue norm_w and cos_sin loads before warp reduction + rsqrtf to overlap
  // memory latency with arithmetic.
  const float w0 = __half2float(__ldg(norm_w + lane)) + 1.0f;
  const float w1 = __half2float(__ldg(norm_w + lane + 32)) + 1.0f;
  const float w2 = __half2float(__ldg(norm_w + lane + 64)) + 1.0f;
  const float w3 = __half2float(__ldg(norm_w + lane + 96)) + 1.0f;

  int64_t pos = pos_t;
  if (is_mrope) {
    const int rem = lane % 3;
    if (rem == 1 && lane <= 3 * mrope_h) {
      pos = pos_h;
    } else if (rem == 2 && lane <= 3 * mrope_w) {
      pos = pos_w;
    }
  }
  const int64_t cs_off = pos * cos_sin_stride + lane;
  half ch{}, sh{};
  float cf = 0.f, sf = 0.f;
  if constexpr (CosIsHalf) {
    const half* cs = static_cast<const half*>(cos_sin_ptr);
    ch = __ldg(cs + cs_off);
    sh = __ldg(cs + cs_off + 32);
  } else {
    const float* cs = static_cast<const float*>(cos_sin_ptr);
    cf = __ldg(cs + cs_off);
    sf = __ldg(cs + cs_off + 32);
  }

  float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  if constexpr (CosIsHalf) {
    const half r0 = __float2half_rn(x0 * rrms * w0);
    const half r1 = __float2half_rn(x1 * rrms * w1);
    o0 = __hsub(__hmul(r0, ch), __hmul(r1, sh));
    o1 = __hadd(__hmul(r1, ch), __hmul(r0, sh));
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  } else {
    const float r0 = x0 * rrms * w0;
    const float r1 = x1 * rrms * w1;
    o0 = __float2half_rn(r0 * cf - r1 * sf);
    o1 = __float2half_rn(r1 * cf + r0 * sf);
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  }
}

struct FusedPrepIdxArgs {
  const half* qkv;
  int ld_qkv;
  const void* prep_cos_sin;
  int prep_rot;
  const half* prep_qw;
  const half* prep_kw;
  float prep_eps;
  half* prep_query;
  half* kc;
  half* vc;
  const void* main_slots;
  bool main_slots_i64;
  int64_t main_slots_st0;
  int main_bs;
  int main_bs_shift;
  int main_bs_mask;
  int64_t sk_block, sk_tok, sv_block, sv_tok;
  int main_hq;

  const half* idx_q;
  int64_t idx_q_st0;
  const half* idx_qnw;
  half* idx_q_out;
  int64_t idx_q_out_st0, idx_q_out_st1;
  int idx_hq;

  const half* idx_k;
  int64_t idx_k_st0;
  const void* pos;
  bool pos_i64;
  int64_t pos_st_axis, pos_st_tok;
  const void* idx_cos_sin;
  int64_t idx_cos_sin_rows;
  const half* idx_k_nw;
  float idx_eps;
  half* state_cache;
  int64_t sc_st0, sc_st1;
  const void* state_slots;
  bool state_slots_i64;
  const void* state_table;
  bool state_table_i64;
  int64_t state_table_st0;
  const void* query_start_loc;
  bool qsl_i64;
  const void* logical_pos;
  bool lpos_i64;
  const void* comp_slots;
  bool cslots_i64;
  const void* k_work_meta;
  bool kwm_i64;
  half* comp_cache;
  int64_t cc_st0, cc_st1;
  int num_tokens, num_state_blocks, num_comp_blocks;
  int num_k_work, compress_ratio, state_size, comp_page_size;
  int cr_shift, state_size_shift, state_size_mask;
  int comp_page_shift, comp_page_mask;
  int mrope_h, mrope_w;
  bool is_2d_pos, is_k_mrope, cache_has_rope_pos;
};

template <bool PrepCosHalf, bool IdxCosHalf>
__global__ void __launch_bounds__(256, 2)
    qsa_pre_indexer_and_prep_d128_kernel(FusedPrepIdxArgs a) {
  const int bid = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (bid < a.num_tokens) {
    constexpr int D = 256;
    const int t = bid;
    const bool parallel_v = (a.main_hq <= 6);
    if (parallel_v && warp == a.main_hq + 1) {
      const int64_t sl =
          load_idx(a.main_slots, a.main_slots_i64, t * a.main_slots_st0);
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(
          a.qkv + static_cast<int64_t>(t) * a.ld_qkv + a.main_hq * 2 * D + D +
          lane * 8));
      if (sl >= 0) {
        const int64_t blk = fast_div_nonneg(sl, a.main_bs, a.main_bs_shift);
        const int64_t off =
            fast_mod_nonneg(sl, a.main_bs, a.main_bs_shift, a.main_bs_mask);
        *reinterpret_cast<uint4*>(a.vc + blk * a.sv_block + off * a.sv_tok +
                                  lane * 8) = v;
      }
      return;
    }
    if (warp > a.main_hq) return;
    const bool is_k = (warp == a.main_hq);
    const int d0 = lane << 3;
    const half* src = a.qkv + static_cast<int64_t>(t) * a.ld_qkv +
                      (is_k ? a.main_hq * 2 * D : warp * 2 * D) + lane * 8;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
    const half* xh = reinterpret_cast<const half*>(&raw);
    const half* w = (is_k ? a.prep_kw : a.prep_qw) + lane * 8;
    const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(w));
    const half* wh = reinterpret_cast<const half*>(&wraw);
    const int64_t p =
        (d0 < a.prep_rot)
            ? load_idx(a.pos, a.pos_i64, static_cast<int64_t>(t) * a.pos_st_tok)
            : int64_t(0);
    const int64_t sl =
        is_k ? load_idx(a.main_slots, a.main_slots_i64, t * a.main_slots_st0)
             : int64_t(-1);
    float x[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(xh[j]);
      ss += x[j] * x[j];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / D + a.prep_eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(
          __float2half_rn(x[j] * inv * (1.f + __half2float(wh[j]))));
    }
    const int half_rot = a.prep_rot >> 1;
    const int sh_off = half_rot >> 3;
    float px[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float up = __shfl_down_sync(0xffffffffu, x[j], sh_off);
      const float dn = __shfl_up_sync(0xffffffffu, x[j], sh_off);
      px[j] = (d0 < half_rot) ? up : dn;
    }
    if (d0 < a.prep_rot) {
      const bool first = d0 < half_rot;
      const int i0 = first ? d0 : (d0 - half_rot);
      if constexpr (PrepCosHalf) {
        const half* cs =
            static_cast<const half*>(a.prep_cos_sin) + p * a.prep_rot;
        if ((reinterpret_cast<uintptr_t>(cs + i0) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(cs + half_rot + i0) & 15u) == 0) {
          const uint4 cv = __ldg(reinterpret_cast<const uint4*>(cs + i0));
          const uint4 sv =
              __ldg(reinterpret_cast<const uint4*>(cs + half_rot + i0));
          const half* ch = reinterpret_cast<const half*>(&cv);
          const half* sh = reinterpret_cast<const half*>(&sv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __half2float(ch[j]);
            const float s = __half2float(sh[j]);
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __half2float(__ldg(cs + i0 + j));
            const float s = __half2float(__ldg(cs + half_rot + i0 + j));
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        }
      } else {
        const float* cs =
            static_cast<const float*>(a.prep_cos_sin) + p * a.prep_rot;
        if ((reinterpret_cast<uintptr_t>(cs + i0) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(cs + half_rot + i0) & 15u) == 0) {
          const float4 c0 = __ldg(reinterpret_cast<const float4*>(cs + i0));
          const float4 c1 = __ldg(reinterpret_cast<const float4*>(cs + i0 + 4));
          const float4 s0 =
              __ldg(reinterpret_cast<const float4*>(cs + half_rot + i0));
          const float4 s1 =
              __ldg(reinterpret_cast<const float4*>(cs + half_rot + i0 + 4));
          const float cf[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
          const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            x[j] = first ? x[j] * cf[j] - px[j] * sf[j]
                         : x[j] * cf[j] + px[j] * sf[j];
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __ldg(cs + i0 + j);
            const float s = __ldg(cs + half_rot + i0 + j);
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        }
      }
    }
    uint4 outv;
    half* oh = reinterpret_cast<half*>(&outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(x[j]);
    if (!is_k) {
      *reinterpret_cast<uint4*>(
          a.prep_query + (static_cast<int64_t>(t) * a.main_hq + warp) * D +
          lane * 8) = outv;
    } else if (sl >= 0) {
      const int64_t blk = fast_div_nonneg(sl, a.main_bs, a.main_bs_shift);
      const int64_t off =
          fast_mod_nonneg(sl, a.main_bs, a.main_bs_shift, a.main_bs_mask);
      *reinterpret_cast<uint4*>(a.kc + blk * a.sk_block + off * a.sk_tok +
                                lane * 8) = outv;
      if (!parallel_v) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
            a.qkv + static_cast<int64_t>(t) * a.ld_qkv + a.main_hq * 2 * D + D +
            lane * 8));
        *reinterpret_cast<uint4*>(a.vc + blk * a.sv_block + off * a.sv_tok +
                                  lane * 8) = v;
      }
    }
    return;
  }

  const int k_end = a.num_tokens + a.num_k_work;
  if (bid >= k_end) {
    const int tok = bid - k_end;
    if (tok >= a.num_tokens || warp >= a.idx_hq) return;
    const half* qp =
        a.idx_q + static_cast<int64_t>(tok) * a.idx_q_st0 + warp * 128;
    const float x0 = __half2float(__ldg(qp + lane));
    const float x1 = __half2float(__ldg(qp + lane + 32));
    const float x2 = __half2float(__ldg(qp + lane + 64));
    const float x3 = __half2float(__ldg(qp + lane + 96));
    const int64_t pt =
        load_idx(a.pos, a.pos_i64, static_cast<int64_t>(tok) * a.pos_st_tok);
    int64_t ph = pt, pw = pt;
    if (a.is_2d_pos) {
      ph = load_idx(a.pos, a.pos_i64,
                    a.pos_st_axis + static_cast<int64_t>(tok) * a.pos_st_tok);
      pw = load_idx(
          a.pos, a.pos_i64,
          2 * a.pos_st_axis + static_cast<int64_t>(tok) * a.pos_st_tok);
    }
    half o0, o1, o2, o3;
    norm_rope_d128<IdxCosHalf>(
        x0, x1, x2, x3, pt, ph, pw, a.idx_cos_sin, 64, a.idx_qnw, a.idx_eps,
        a.is_k_mrope && a.is_2d_pos, a.mrope_h, a.mrope_w, o0, o1, o2, o3);
    half* qop = a.idx_q_out + static_cast<int64_t>(tok) * a.idx_q_out_st0 +
                static_cast<int64_t>(warp) * a.idx_q_out_st1;
    qop[lane] = o0;
    qop[lane + 32] = o1;
    qop[lane + 64] = o2;
    qop[lane + 96] = o3;
    return;
  }

  const int pid = bid - a.num_tokens;
  const int64_t request = load_idx(a.k_work_meta, a.kwm_i64, pid * 2);
  const int64_t work_in_req = load_idx(a.k_work_meta, a.kwm_i64, pid * 2 + 1);
  if (request < 0) return;

  const int64_t q_start = load_idx(a.query_start_loc, a.qsl_i64, request);
  const int64_t q_end = load_idx(a.query_start_loc, a.qsl_i64, request + 1);
  const int64_t sblk =
      load_idx(a.state_table, a.state_table_i64, request * a.state_table_st0);
  const bool sblk_ok = (sblk >= 0) && (sblk < a.num_state_blocks);
  const int64_t safe_sblk = sblk > 0 ? sblk : 0;

  const int64_t q_len = q_end - q_start;
  const int64_t chunk_end = load_idx(a.logical_pos, a.lpos_i64, q_end - 1);
  const int64_t chunk_start = chunk_end - q_len + 1;
  const int64_t num_groups =
      fast_div_nonneg(chunk_end + 1, a.compress_ratio, a.cr_shift) -
      fast_div_nonneg(chunk_start, a.compress_ratio, a.cr_shift);

  __shared__ float s_pool[8][128];
  const bool do_comp = (work_in_req < num_groups);
  const int active_w = min(8, a.compress_ratio);
  const int64_t num_state_rows =
      q_len < a.state_size ? q_len : static_cast<int64_t>(a.state_size);
  const bool fast_state =
      (work_in_req == 0) && (active_w <= 4) && (num_state_rows <= 4);

  // Overlapped state_cache prefetch in warps 4..7 while warps 0..3 execute
  // do_comp reads (no state_cache writes happen before __syncthreads()).
  bool st_write = false;
  half* st_srow = nullptr;
  uint2 st_kvec{};
  half st_kh0{}, st_kh1{}, st_kh2{}, st_kh3{};
  bool st_aligned = false;
  int64_t st_pt = 0, st_ph = 0, st_pw = 0;

  if (fast_state && warp >= 4) {
    const int64_t so = warp - 4;
    if (so < num_state_rows) {
      const int64_t tok = q_end - num_state_rows + so;
      if (tok >= q_start && tok < q_end && tok < a.num_tokens) {
        const int64_t slot = load_idx(a.state_slots, a.state_slots_i64, tok);
        if (slot >= 0 &&
            slot < static_cast<int64_t>(a.num_state_blocks) * a.state_size) {
          st_write = true;
          const int64_t sb =
              fast_div_nonneg(slot, a.state_size, a.state_size_shift);
          const int64_t sr = fast_mod_nonneg(
              slot, a.state_size, a.state_size_shift, a.state_size_mask);
          st_srow = a.state_cache + sb * a.sc_st0 + sr * a.sc_st1;
          const half* kp = a.idx_k + tok * a.idx_k_st0;
          st_aligned = (((reinterpret_cast<uintptr_t>(st_srow) |
                          reinterpret_cast<uintptr_t>(kp)) &
                         7u) == 0);
          if (st_aligned) {
            st_kvec = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
          } else {
            st_kh0 = __ldg(kp + lane);
            st_kh1 = __ldg(kp + lane + 32);
            st_kh2 = __ldg(kp + lane + 64);
            st_kh3 = __ldg(kp + lane + 96);
          }
          if (a.cache_has_rope_pos && lane == 0) {
            st_pt = load_idx(a.pos, a.pos_i64, tok * a.pos_st_tok);
            st_ph = st_pt;
            st_pw = st_pt;
            if (a.is_2d_pos) {
              st_ph = load_idx(a.pos, a.pos_i64,
                               a.pos_st_axis + tok * a.pos_st_tok);
              st_pw = load_idx(a.pos, a.pos_i64,
                               2 * a.pos_st_axis + tok * a.pos_st_tok);
            }
          }
        }
      }
    }
  }

  if (do_comp) {
    const int64_t first_boundary =
        fast_div_nonneg(chunk_start + a.compress_ratio, a.compress_ratio,
                        a.cr_shift) *
            a.compress_ratio -
        1;
    const int64_t end_pos = first_boundary + work_in_req * a.compress_ratio;
    const int64_t first_pos = end_pos - (a.compress_ratio - 1);
    const int64_t b_tok = q_start + end_pos - chunk_start;
    const bool valid_tok =
        (b_tok >= q_start) && (b_tok < q_end) && (b_tok < a.num_tokens);
    const int64_t cslot =
        valid_tok ? load_idx(a.comp_slots, a.cslots_i64, b_tok) : -1;
    if (valid_tok && warp < active_w) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int g = warp; g < a.compress_ratio; g += 8) {
        const int64_t sp = first_pos + g;
        if (sp >= chunk_start) {
          const int64_t st = q_start + sp - chunk_start;
          if (st >= q_start && st < q_end && st < a.num_tokens) {
            const half* kp = a.idx_k + st * a.idx_k_st0;
            s0 += __half2float(__ldg(kp + lane));
            s1 += __half2float(__ldg(kp + lane + 32));
            s2 += __half2float(__ldg(kp + lane + 64));
            s3 += __half2float(__ldg(kp + lane + 96));
          }
        } else if (sblk_ok) {
          const int64_t srow_idx = fast_mod_nonneg(
              sp, a.state_size, a.state_size_shift, a.state_size_mask);
          const half* cp =
              a.state_cache + safe_sblk * a.sc_st0 + srow_idx * a.sc_st1;
          s0 += __half2float(cp[lane]);
          s1 += __half2float(cp[lane + 32]);
          s2 += __half2float(cp[lane + 64]);
          s3 += __half2float(cp[lane + 96]);
        }
      }
      s_pool[warp][lane] = s0;
      s_pool[warp][lane + 32] = s1;
      s_pool[warp][lane + 64] = s2;
      s_pool[warp][lane + 96] = s3;
    }

    // Read tail[0..2] / pos in warp 0 BEFORE __syncthreads() so all
    // state_cache reads finish before warps 1..7 / 4..7 write state_cache.
    int64_t pt = first_pos, ph = first_pos, pw = first_pos;
    if (warp == 0 && valid_tok && a.cache_has_rope_pos) {
      if (first_pos >= chunk_start) {
        const int64_t ft = q_start + first_pos - chunk_start;
        if (ft >= q_start && ft < q_end && ft < a.num_tokens) {
          pt = load_idx(a.pos, a.pos_i64, ft * a.pos_st_tok);
          if (a.is_2d_pos) {
            ph = load_idx(a.pos, a.pos_i64, a.pos_st_axis + ft * a.pos_st_tok);
            pw = load_idx(a.pos, a.pos_i64,
                          2 * a.pos_st_axis + ft * a.pos_st_tok);
          } else {
            ph = pt;
            pw = pt;
          }
        } else {
          pt = ph = pw = 0;
        }
      } else if (sblk_ok) {
        const int64_t frow_idx = fast_mod_nonneg(
            first_pos, a.state_size, a.state_size_shift, a.state_size_mask);
        const int64_t* tail = reinterpret_cast<const int64_t*>(
            a.state_cache + safe_sblk * a.sc_st0 + frow_idx * a.sc_st1 + 128);
        const int64_t max_r = a.idx_cos_sin_rows - 1;
        pt = min(max(tail[0], int64_t(0)), max_r);
        ph = min(max(tail[1], int64_t(0)), max_r);
        pw = min(max(tail[2], int64_t(0)), max_r);
      } else {
        pt = ph = pw = 0;
      }
    }
    __syncthreads();

    const bool valid =
        valid_tok && (cslot >= 0) &&
        (cslot < static_cast<int64_t>(a.num_comp_blocks) * a.comp_page_size);
    if (warp == 0 && valid) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int w = 0; w < active_w; ++w) {
        s0 += s_pool[w][lane];
        s1 += s_pool[w][lane + 32];
        s2 += s_pool[w][lane + 64];
        s3 += s_pool[w][lane + 96];
      }
      const float inv_cr = 1.0f / static_cast<float>(a.compress_ratio);
      const float p0 = __half2float(__float2half_rn(s0 * inv_cr));
      const float p1 = __half2float(__float2half_rn(s1 * inv_cr));
      const float p2 = __half2float(__float2half_rn(s2 * inv_cr));
      const float p3 = __half2float(__float2half_rn(s3 * inv_cr));

      half o0, o1, o2, o3;
      norm_rope_d128<IdxCosHalf>(p0, p1, p2, p3, pt, ph, pw, a.idx_cos_sin, 64,
                                 a.idx_k_nw, a.idx_eps, a.is_k_mrope, a.mrope_h,
                                 a.mrope_w, o0, o1, o2, o3);
      const int64_t cblk =
          fast_div_nonneg(cslot, a.comp_page_size, a.comp_page_shift);
      const int64_t crow = fast_mod_nonneg(cslot, a.comp_page_size,
                                           a.comp_page_shift, a.comp_page_mask);
      half* dst = a.comp_cache + cblk * a.cc_st0 + crow * a.cc_st1;
      dst[lane] = o0;
      dst[lane + 32] = o1;
      dst[lane + 64] = o2;
      dst[lane + 96] = o3;
    }
  }

  if (work_in_req == 0) {
    if (fast_state) {
      if (st_write) {
        if (st_aligned) {
          reinterpret_cast<uint2*>(st_srow)[lane] = st_kvec;
        } else {
          st_srow[lane] = st_kh0;
          st_srow[lane + 32] = st_kh1;
          st_srow[lane + 64] = st_kh2;
          st_srow[lane + 96] = st_kh3;
        }
        if (a.cache_has_rope_pos && lane == 0) {
          int64_t* tail = reinterpret_cast<int64_t*>(st_srow + 128);
          tail[0] = st_pt;
          tail[1] = st_ph;
          tail[2] = st_pw;
        }
      }
    } else if (warp >= 1) {
      for (int64_t so = warp - 1; so < num_state_rows; so += 7) {
        const int64_t tok = q_end - num_state_rows + so;
        if (tok < q_start || tok >= q_end || tok >= a.num_tokens) continue;
        const int64_t slot = load_idx(a.state_slots, a.state_slots_i64, tok);
        if (slot < 0 ||
            slot >= static_cast<int64_t>(a.num_state_blocks) * a.state_size) {
          continue;
        }
        const int64_t sb =
            fast_div_nonneg(slot, a.state_size, a.state_size_shift);
        const int64_t sr = fast_mod_nonneg(
            slot, a.state_size, a.state_size_shift, a.state_size_mask);
        half* srow = a.state_cache + sb * a.sc_st0 + sr * a.sc_st1;
        const half* kp = a.idx_k + tok * a.idx_k_st0;
        if (((reinterpret_cast<uintptr_t>(srow) |
              reinterpret_cast<uintptr_t>(kp)) &
             7u) == 0) {
          reinterpret_cast<uint2*>(srow)[lane] =
              __ldg(reinterpret_cast<const uint2*>(kp) + lane);
        } else {
          srow[lane] = __ldg(kp + lane);
          srow[lane + 32] = __ldg(kp + lane + 32);
          srow[lane + 64] = __ldg(kp + lane + 64);
          srow[lane + 96] = __ldg(kp + lane + 96);
        }
        if (a.cache_has_rope_pos && lane == 0) {
          const int64_t pt = load_idx(a.pos, a.pos_i64, tok * a.pos_st_tok);
          int64_t ph = pt, pw = pt;
          if (a.is_2d_pos) {
            ph = load_idx(a.pos, a.pos_i64, a.pos_st_axis + tok * a.pos_st_tok);
            pw = load_idx(a.pos, a.pos_i64,
                          2 * a.pos_st_axis + tok * a.pos_st_tok);
          }
          int64_t* tail = reinterpret_cast<int64_t*>(srow + 128);
          tail[0] = pt;
          tail[1] = ph;
          tail[2] = pw;
        }
      }
    }
  }
}

void pre_indexer_and_prep_out(
    torch::Tensor qkv, torch::Tensor prep_cos_sin_cache,
    torch::Tensor prep_q_norm_weight, torch::Tensor prep_k_norm_weight,
    double prep_eps, torch::Tensor prep_query_out, torch::Tensor main_key_cache,
    torch::Tensor main_value_cache, torch::Tensor main_slot_mapping,
    torch::Tensor idx_q, torch::Tensor idx_k, torch::Tensor positions,
    torch::Tensor idx_cos_sin_cache, torch::Tensor idx_q_norm_weight,
    torch::Tensor idx_k_norm_weight, double idx_eps, torch::Tensor idx_q_out,
    torch::Tensor state_cache, torch::Tensor state_slots,
    torch::Tensor state_block_table, torch::Tensor query_start_loc,
    torch::Tensor logical_positions, torch::Tensor compressed_cache,
    torch::Tensor compressed_slots, torch::Tensor k_work_metadata,
    int64_t compress_ratio, int64_t mrope_h, int64_t mrope_w, bool is_k_mrope,
    bool cache_has_rope_pos, bool skip_idx_q) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int num_tokens = static_cast<int>(qkv.size(0));
  if (num_tokens == 0) return;
  const int main_hq = static_cast<int>(prep_query_out.size(1));
  const int prep_rot = static_cast<int>(prep_cos_sin_cache.size(1));
  const int idx_hq = static_cast<int>(idx_q_out.size(1));
  TORCH_CHECK(prep_query_out.size(0) == num_tokens &&
                  prep_query_out.size(2) == 256 &&
                  prep_query_out.is_contiguous() && main_hq >= 1 &&
                  main_hq <= 7 && qkv.stride(1) == 1 && prep_rot % 16 == 0 &&
                  prep_rot <= 256 && main_key_cache.size(2) == 1,
              "pre_indexer_and_prep invalid prep shape");
  TORCH_CHECK(qkv.stride(0) % 8 == 0 && main_key_cache.stride(0) % 8 == 0 &&
                  main_key_cache.stride(1) % 8 == 0 &&
                  main_value_cache.stride(0) % 8 == 0 &&
                  main_value_cache.stride(1) % 8 == 0 &&
                  prep_cos_sin_cache.is_contiguous(),
              "pre_indexer_and_prep requires 16B alignment");
  TORCH_CHECK(idx_k.size(0) == num_tokens && idx_k.size(1) == 128 &&
                  idx_k.stride(1) == 1 && qkv.scalar_type() == at::kHalf &&
                  idx_k.scalar_type() == at::kHalf &&
                  prep_query_out.scalar_type() == at::kHalf &&
                  main_key_cache.scalar_type() == at::kHalf &&
                  main_value_cache.scalar_type() == at::kHalf &&
                  state_cache.scalar_type() == at::kHalf &&
                  compressed_cache.scalar_type() == at::kHalf,
              "pre_indexer_and_prep requires FP16 tensors");
  if (!skip_idx_q) {
    TORCH_CHECK(idx_q.size(0) == num_tokens && idx_q.size(1) == idx_hq * 128 &&
                    idx_q.stride(1) == 1 && idx_q.scalar_type() == at::kHalf &&
                    idx_q_out.size(0) == num_tokens &&
                    idx_q_out.size(2) == 128 && idx_hq >= 1 && idx_hq <= 8 &&
                    idx_q_out.scalar_type() == at::kHalf &&
                    idx_q_out.stride(2) == 1 &&
                    idx_q_norm_weight.scalar_type() == at::kHalf &&
                    idx_q_norm_weight.is_contiguous(),
                "pre_indexer_and_prep invalid idx_q shape");
  }
  TORCH_CHECK((main_slot_mapping.scalar_type() == at::kLong ||
               main_slot_mapping.scalar_type() == at::kInt) &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "pre_indexer_and_prep requires int32/int64 positions and slots");
  const bool prep_cs_half = (prep_cos_sin_cache.scalar_type() == at::kHalf);
  const bool idx_cs_half = (idx_cos_sin_cache.scalar_type() == at::kHalf);
  TORCH_CHECK(
      (prep_cs_half || prep_cos_sin_cache.scalar_type() == at::kFloat) &&
          (idx_cs_half || idx_cos_sin_cache.scalar_type() == at::kFloat),
      "pre_indexer_and_prep requires fp16/fp32 cos_sin_cache");

  FusedPrepIdxArgs a{};
  a.qkv = reinterpret_cast<const half*>(qkv.data_ptr());
  a.ld_qkv = static_cast<int>(qkv.stride(0));
  a.prep_cos_sin = prep_cos_sin_cache.data_ptr();
  a.prep_rot = prep_rot;
  a.prep_qw = reinterpret_cast<const half*>(prep_q_norm_weight.data_ptr());
  a.prep_kw = reinterpret_cast<const half*>(prep_k_norm_weight.data_ptr());
  a.prep_eps = static_cast<float>(prep_eps);
  a.prep_query = reinterpret_cast<half*>(prep_query_out.data_ptr());
  a.kc = reinterpret_cast<half*>(main_key_cache.data_ptr());
  a.vc = reinterpret_cast<half*>(main_value_cache.data_ptr());
  a.main_slots = main_slot_mapping.data_ptr();
  a.main_slots_i64 = (main_slot_mapping.scalar_type() == at::kLong);
  a.main_slots_st0 = main_slot_mapping.stride(0);
  a.main_bs = static_cast<int>(main_key_cache.size(1));
  a.main_bs_shift = host_pow2_shift(a.main_bs);
  a.main_bs_mask = a.main_bs - 1;
  a.sk_block = main_key_cache.stride(0);
  a.sk_tok = main_key_cache.stride(1);
  a.sv_block = main_value_cache.stride(0);
  a.sv_tok = main_value_cache.stride(1);
  a.main_hq = main_hq;

  a.idx_q = reinterpret_cast<const half*>(idx_q.data_ptr());
  a.idx_q_st0 = idx_q.stride(0);
  a.idx_qnw = reinterpret_cast<const half*>(idx_q_norm_weight.data_ptr());
  a.idx_q_out = reinterpret_cast<half*>(idx_q_out.data_ptr());
  a.idx_q_out_st0 = idx_q_out.stride(0);
  a.idx_q_out_st1 = idx_q_out.stride(1);
  a.idx_hq = idx_hq;

  a.idx_k = reinterpret_cast<const half*>(idx_k.data_ptr());
  a.idx_k_st0 = idx_k.stride(0);
  a.is_2d_pos = (positions.dim() == 2);
  a.pos = positions.data_ptr();
  a.pos_i64 = (positions.scalar_type() == at::kLong);
  a.pos_st_axis = a.is_2d_pos ? positions.stride(0) : 0;
  a.pos_st_tok = a.is_2d_pos ? positions.stride(1) : positions.stride(0);
  a.idx_cos_sin = idx_cos_sin_cache.data_ptr();
  a.idx_cos_sin_rows = idx_cos_sin_cache.size(0);
  a.idx_k_nw = reinterpret_cast<const half*>(idx_k_norm_weight.data_ptr());
  a.idx_eps = static_cast<float>(idx_eps);
  a.state_cache = reinterpret_cast<half*>(state_cache.data_ptr());
  a.sc_st0 = state_cache.stride(0);
  a.sc_st1 = state_cache.stride(1);
  a.state_slots = state_slots.data_ptr();
  a.state_slots_i64 = (state_slots.scalar_type() == at::kLong);
  a.state_table = state_block_table.data_ptr();
  a.state_table_i64 = (state_block_table.scalar_type() == at::kLong);
  a.state_table_st0 = state_block_table.stride(0);
  a.query_start_loc = query_start_loc.data_ptr();
  a.qsl_i64 = (query_start_loc.scalar_type() == at::kLong);
  a.logical_pos = logical_positions.data_ptr();
  a.lpos_i64 = (logical_positions.scalar_type() == at::kLong);
  a.comp_slots = compressed_slots.data_ptr();
  a.cslots_i64 = (compressed_slots.scalar_type() == at::kLong);
  a.k_work_meta = k_work_metadata.data_ptr();
  a.kwm_i64 = (k_work_metadata.scalar_type() == at::kLong);
  a.comp_cache = reinterpret_cast<half*>(compressed_cache.data_ptr());
  a.cc_st0 = compressed_cache.stride(0);
  a.cc_st1 = compressed_cache.stride(1);
  a.num_tokens = num_tokens;
  a.num_state_blocks = static_cast<int>(state_cache.size(0));
  a.num_comp_blocks = static_cast<int>(compressed_cache.size(0));
  a.num_k_work = static_cast<int>(k_work_metadata.size(0));
  a.compress_ratio = static_cast<int>(compress_ratio);
  a.state_size = static_cast<int>(state_cache.size(1));
  a.comp_page_size = static_cast<int>(compressed_cache.size(1));
  a.cr_shift = host_pow2_shift(a.compress_ratio);
  a.state_size_shift = host_pow2_shift(a.state_size);
  a.state_size_mask = a.state_size - 1;
  a.comp_page_shift = host_pow2_shift(a.comp_page_size);
  a.comp_page_mask = a.comp_page_size - 1;
  a.mrope_h = static_cast<int>(mrope_h);
  a.mrope_w = static_cast<int>(mrope_w);
  a.is_k_mrope = is_k_mrope;
  a.cache_has_rope_pos = cache_has_rope_pos;

  const int grid = num_tokens + a.num_k_work + (skip_idx_q ? 0 : num_tokens);
  auto st = at::cuda::getCurrentCUDAStream();
  if (prep_cs_half && idx_cs_half) {
    qsa_pre_indexer_and_prep_d128_kernel<true, true><<<grid, 256, 0, st>>>(a);
  } else if (prep_cs_half) {
    qsa_pre_indexer_and_prep_d128_kernel<true, false><<<grid, 256, 0, st>>>(a);
  } else if (idx_cs_half) {
    qsa_pre_indexer_and_prep_d128_kernel<false, true><<<grid, 256, 0, st>>>(a);
  } else {
    qsa_pre_indexer_and_prep_d128_kernel<false, false><<<grid, 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Pure-integer SM70 E4M3 / E2M1 codecs & Vectorized FP8 Indexer Gather
// (Eliminates 25-op __nv_fp8_e4m3 software library routine & SM100-only PTX)
// ============================================================================

__device__ __forceinline__ uint8_t fp32_to_e4m3_rne_sm70(float v) {
  uint32_t bits = __float_as_uint(v);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
  if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
  // Half of min E4M3 subnormal (2^-9) is 2^-10 (0x3a800000); RNE tie to 0
  // (even) -> <= 2^-10 is 0
  if (abs_bits <= 0x3a800000u) return static_cast<uint8_t>(sign);
  if (abs_bits < 0x3c800000u) {
    // Subnormal E4M3: value / 2^-9 with exact RNE
    const int shift = 126 - static_cast<int>(abs_bits >> 23);  // 6..9
    const uint32_t mant24 = (abs_bits & 0x7fffffu) | 0x800000u;
    const uint32_t lsb = (mant24 >> (15 + shift)) & 1u;
    const uint32_t round_bias = (1u << (14 + shift)) - 1u + lsb;
    const uint32_t sub = (mant24 + round_bias) >> (15 + shift);
    return static_cast<uint8_t>(sign | (sub & 0xffu));
  }
  const int exp_e4 = static_cast<int>(abs_bits >> 23) - 120;  // bias 127 -> 7
  const uint32_t mant = abs_bits & 0x7fffffu;
  const uint32_t lsb = (mant >> 20) & 1u;
  const uint32_t rounded = mant + 0x7ffffu + lsb;
  uint32_t e_out = static_cast<uint32_t>(exp_e4) + (rounded >> 23);
  uint32_t m_out = (rounded >> 20) & 0x7u;
  if (e_out > 15u || (e_out == 15u && m_out == 7u)) {
    return static_cast<uint8_t>(sign | 0x7eu);
  }
  return static_cast<uint8_t>(sign | (e_out << 3) | m_out);
}

__device__ __forceinline__ float e4m3_to_fp32_sm70(uint8_t code) {
  const uint32_t mag = code & 0x7fu;
  if (mag == 0x7fu) return 0.0f;
  // Bitwise E4M3 (bias 7) -> FP16 (bias 15) shifts exponent by -8 (2^-8):
  // multiplying by 256.0f (2^+8) restores exact normal & subnormal E4M3 values!
  const uint16_t hbits =
      static_cast<uint16_t>(((code & 0x80u) << 8) | (mag << 7));
  return __half2float(__ushort_as_half(hbits)) * 256.0f;
}

__device__ __forceinline__ uint32_t
pack_fp32x8_to_e2m1_rne_sm70(const float (&vals)[8], float inv_scale) {
  uint32_t packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = vals[i] * inv_scale;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 0x8u;
    const float ax = fabsf(x);
    uint32_t mag;
    if (ax <= 1.75f) {
      if (ax < 0.75f) {
        mag = (ax > 0.25f) ? 1u : 0u;
      } else {
        mag = (ax > 1.25f) ? 3u : 2u;
      }
    } else {
      if (ax <= 2.50f) {
        mag = 4u;
      } else if (ax < 3.50f) {
        mag = 5u;
      } else {
        mag = (ax > 5.00f) ? 7u : 6u;
      }
    }
    const uint32_t nib = (mag == 0u) ? 0u : (sign | mag);
    const int shift = ((i >> 1) * 4) + ((i & 1) * 16);
    packed |= (nib << shift);
  }
  return packed;
}

__global__ __launch_bounds__(128, 4) void gather_fp8_indexer_keys_sm70_kernel(
    const uint8_t* __restrict__ k_cache,     // [num_pages, page_size, 1, 128]
    const int32_t* __restrict__ page_table,  // [page_table_width]
    half* __restrict__ keys_out,             // [columns, 128]
    uint8_t* __restrict__ valid_out,         // [columns]
    int64_t sb_page, int64_t sb_tok, int num_pages, int page_size,
    int page_table_width, int columns, float k_scale_x256) {
  const int col = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int sub16 = threadIdx.x & 15;
  if (col >= columns) return;

  const int lpage = col / page_size;
  const int poff = col % page_size;
  int ppage = -1;
  if (lpage < page_table_width) {
    ppage = __ldg(page_table + lpage);
  }
  const bool ok = (ppage >= 0 && ppage < num_pages);
  if (sub16 == 0) {
    valid_out[col] = ok ? uint8_t{1} : uint8_t{0};
  }
  uint4 out_u4 = make_uint4(0, 0, 0, 0);
  if (ok) {
    const uint64_t raw8 = __ldg(reinterpret_cast<const uint64_t*>(
        k_cache + static_cast<int64_t>(ppage) * sb_page +
        static_cast<int64_t>(poff) * sb_tok + sub16 * 8));
    half* h = reinterpret_cast<half*>(&out_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t c = (raw8 >> (j * 8)) & 0xffu;
      const uint32_t mag = c & 0x7fu;
      const uint16_t hbits =
          (mag == 0x7fu)
              ? uint16_t{0}
              : static_cast<uint16_t>(((c & 0x80u) << 8) | (mag << 7));
      h[j] =
          __float2half_rn(__half2float(__ushort_as_half(hbits)) * k_scale_x256);
    }
  }
  *reinterpret_cast<uint4*>(keys_out + static_cast<int64_t>(col) * 128 +
                            sub16 * 8) = out_u4;
}

void gather_fp8_indexer_keys_sm70_out(torch::Tensor k_cache,
                                      torch::Tensor page_table_row,
                                      torch::Tensor keys_fp16_out,
                                      torch::Tensor valid_out, double k_scale) {
  const c10::cuda::CUDAGuard guard(k_cache.device());
  const int columns = static_cast<int>(keys_fp16_out.size(0));
  if (columns <= 0) return;
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dim() == 4 &&
              k_cache.size(3) == 128);
  TORCH_CHECK(keys_fp16_out.dtype() == torch::kHalf &&
              keys_fp16_out.is_contiguous() && keys_fp16_out.size(1) == 128);
  TORCH_CHECK(valid_out.dtype() == torch::kUInt8 && valid_out.is_contiguous());
  const float k_scale_x256 = static_cast<float>(k_scale * 256.0);
  const int grid = (columns + 7) / 8;
  gather_fp8_indexer_keys_sm70_kernel<<<grid, 128, 0,
                                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
      page_table_row.data_ptr<int32_t>(),
      reinterpret_cast<half*>(keys_fp16_out.data_ptr<at::Half>()),
      valid_out.data_ptr<uint8_t>(), k_cache.stride(0), k_cache.stride(1),
      static_cast<int>(k_cache.size(0)), static_cast<int>(k_cache.size(1)),
      static_cast<int>(page_table_row.size(0)), columns, k_scale_x256);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(128, 4) void store_fp8_indexer_rows_sm70_kernel(
    uint8_t* __restrict__ dst_u8, const int64_t* __restrict__ slots_i64,
    const int32_t* __restrict__ slots_i32, const half* __restrict__ src_fp16,
    int64_t sb_blk, int64_t sb_tok, int64_t src_st0, int block_size,
    int num_rows, float inv_scale) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int sub16 = threadIdx.x & 15;
  if (row >= num_rows) return;
  const int64_t slot =
      slots_i64 ? slots_i64[row] : static_cast<int64_t>(slots_i32[row]);
  if (slot < 0) return;
  const int64_t blk = slot / block_size;
  const int64_t off = slot % block_size;
  const uint4 in_u4 = __ldg(reinterpret_cast<const uint4*>(
      src_fp16 + static_cast<int64_t>(row) * src_st0 + sub16 * 8));
  const half* h = reinterpret_cast<const half*>(&in_u4);
  uint64_t packed8 = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint8_t c = fp32_to_e4m3_rne_sm70(__half2float(h[j]) * inv_scale);
    packed8 |= (static_cast<uint64_t>(c) << (j * 8));
  }
  *reinterpret_cast<uint64_t*>(dst_u8 + blk * sb_blk + off * sb_tok +
                               sub16 * 8) = packed8;
}

void store_fp8_indexer_rows_sm70_out(torch::Tensor dst_u8,
                                     torch::Tensor slot_mapping,
                                     torch::Tensor src_fp16, double inv_scale) {
  const c10::cuda::CUDAGuard guard(src_fp16.device());
  const int num_rows = static_cast<int>(slot_mapping.size(0));
  if (num_rows <= 0) return;
  const auto src2d = src_fp16.reshape({src_fp16.size(0), 128});
  const bool is_i64 = slot_mapping.dtype() == torch::kInt64;
  store_fp8_indexer_rows_sm70_kernel<<<(num_rows + 7) / 8, 128, 0,
                                       at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint8_t*>(dst_u8.data_ptr()),
      is_i64 ? slot_mapping.data_ptr<int64_t>() : nullptr,
      is_i64 ? nullptr : slot_mapping.data_ptr<int32_t>(),
      reinterpret_cast<const half*>(src2d.data_ptr<at::Half>()),
      dst_u8.stride(0), dst_u8.stride(1), src2d.stride(0),
      static_cast<int>(dst_u8.size(1)), num_rows,
      static_cast<float>(inv_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SAW-INT4 block-diagonal Hadamard (8-pt unnormalized WHT, self-inverse up to 1/8).
// Rotate the 8-value sub-block before amax/pack so a single outlier cannot dominate
// the 16-element group scale. Inverse applied on the decode side (1/8 folded into gs).
__device__ __forceinline__ void hadamard8_float(float* x) {
#pragma unroll
  for (int len = 1; len < 8; len <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; i += len << 1) {
#pragma unroll
      for (int j = i; j < i + len; ++j) {
        const float u = x[j], v = x[j + len];
        x[j] = u + v;
        x[j + len] = u - v;
      }
    }
  }
}

__global__
__launch_bounds__(128, 4) void quantize_cache_planar_nvfp4_sm70_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ key_data, uint8_t* __restrict__ val_data,
    uint8_t* __restrict__ k_scale_cache, uint8_t* __restrict__ v_scale_cache,
    const int64_t* __restrict__ slots_i64,
    const int32_t* __restrict__ slots_i32, int64_t k_st0, int64_t k_st1,
    int64_t v_st0, int64_t v_st1, int64_t data_sb, int64_t data_st,
    int64_t data_sh, int64_t scale_sb, int64_t scale_st, int64_t scale_sh,
    int num_tokens, int num_kv_heads, int block_size, float inv_k_gs,
    float inv_v_gs, float k_gs, float v_gs) {
  const int vec_id = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_vecs = num_tokens * num_kv_heads;
  if (vec_id >= total_vecs) return;

  const int tok = vec_id / num_kv_heads;
  const int h = vec_id % num_kv_heads;
  const int64_t slot =
      slots_i64 ? slots_i64[tok] : static_cast<int64_t>(slots_i32[tok]);
  if (slot < 0) return;

  const int64_t blk = slot / block_size;
  const int64_t off = slot % block_size;
  const int grp16 = lane >> 1;

#pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const half* src = (kv == 0) ? (key + tok * k_st0 + h * k_st1 + lane * 8)
                                : (value + tok * v_st0 + h * v_st1 + lane * 8);
    const float inv_gs = (kv == 0) ? inv_k_gs : inv_v_gs;
    const float gs = (kv == 0) ? k_gs : v_gs;
    uint8_t* d_dst = ((kv == 0) ? key_data : val_data) + blk * data_sb +
                     off * data_st + h * data_sh;
    uint8_t* s_dst = ((kv == 0) ? k_scale_cache : v_scale_cache) +
                     blk * scale_sb + off * scale_st + h * scale_sh;

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
    const half* xh = reinterpret_cast<const half*>(&raw);
    float xf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xf[j] = __half2float(xh[j]);
    }
    hadamard8_float(xf);  // SAW-INT4: rotate before amax so an outlier cannot dominate the group scale
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      amax = fmaxf(amax, fabsf(xf[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint8_t sf_e4m3 =
        fp32_to_e4m3_rne_sm70(amax * (1.0f / 6.0f) * inv_gs);
    const float deq_sf = e4m3_to_fp32_sm70(sf_e4m3) * gs;
    const float inv_deq = (deq_sf > 0.0f) ? __fdividef(1.0f, deq_sf) : 0.0f;

    const uint32_t packed8 = pack_fp32x8_to_e2m1_rne_sm70(xf, inv_deq);
    reinterpret_cast<uint32_t*>(d_dst)[lane] = packed8;
    if ((lane & 1) == 0) {
      s_dst[grp16] = sf_e4m3;
    }
  }
}

void quantize_cache_planar_nvfp4_sm70_out(
    torch::Tensor key, torch::Tensor value, torch::Tensor key_data,
    torch::Tensor val_data, torch::Tensor k_scale_cache,
    torch::Tensor v_scale_cache, torch::Tensor slot_mapping,
    double k_global_scale, double v_global_scale) {
  const c10::cuda::CUDAGuard guard(key.device());
  const int num_tokens = static_cast<int>(slot_mapping.size(0));
  if (num_tokens <= 0) return;
  TORCH_CHECK(key.dtype() == torch::kHalf && value.dtype() == torch::kHalf &&
              key.size(2) == 256 && value.size(2) == 256);
  const int num_kv_heads = static_cast<int>(key.size(1));
  const int total_vecs = num_tokens * num_kv_heads;
  const bool is_i64 = slot_mapping.dtype() == torch::kInt64;
  const float k_gs = static_cast<float>(k_global_scale);
  const float v_gs = static_cast<float>(v_global_scale);
  quantize_cache_planar_nvfp4_sm70_kernel<<<(total_vecs + 3) / 4, 128, 0,
                                            at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(key.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(value.data_ptr<at::Half>()),
      key_data.data_ptr<uint8_t>(), val_data.data_ptr<uint8_t>(),
      k_scale_cache.data_ptr<uint8_t>(), v_scale_cache.data_ptr<uint8_t>(),
      is_i64 ? slot_mapping.data_ptr<int64_t>() : nullptr,
      is_i64 ? nullptr : slot_mapping.data_ptr<int32_t>(), key.stride(0),
      key.stride(1), value.stride(0), value.stride(1), key_data.stride(0),
      key_data.stride(1), key_data.stride(2), k_scale_cache.stride(0),
      k_scale_cache.stride(1), k_scale_cache.stride(2), num_tokens,
      num_kv_heads, static_cast<int>(key_data.size(1)), 1.0f / k_gs,
      1.0f / v_gs, k_gs, v_gs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qpi_fused

}  // namespace

TORCH_LIBRARY(vllm_sm70_qsa_indexer, m) {
  m.def(
      "run(Tensor(a!) scores, Tensor(b!) visible, Tensor q, Tensor cache, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "float divisor, int compress) -> ()");
  m.impl("run", torch::kCUDA, &mqa_out);
  m.def(
      "run_topk(Tensor(a!) output, Tensor(b!) scores, Tensor(c!) visible, "
      "Tensor(d!) ws_hist, Tensor(e!) ws_greater, Tensor(f!) ws_tie_keys, "
      "Tensor(g!) ws_tie_idx, Tensor(h!) ws_meta, Tensor q, Tensor cache, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "float divisor, int compress) -> ()");
  m.impl("run_topk", torch::kCUDA, &mqa_topk_out);
  m.def(
      "run_topk_union(Tensor(a!) output, Tensor(b!) scores, Tensor(c!) "
      "visible, "
      "Tensor(d!) ws_hist, Tensor(e!) ws_greater, Tensor(f!) ws_tie_keys, "
      "Tensor(g!) ws_tie_idx, Tensor(h!) ws_meta, Tensor(i!) ws_umask, "
      "Tensor(j!) u_blocks, Tensor(k!) u_mask, Tensor(l!) u_count, "
      "Tensor(m!) ws_union_meta, Tensor q, Tensor cache, Tensor table, "
      "Tensor requests, Tensor positions, Tensor lengths, float divisor, "
      "int compress) -> ()");
  m.impl("run_topk_union", torch::kCUDA, &mqa_topk_union_out);
  m.def(
      "pre_indexer_and_prep(Tensor qkv, Tensor prep_cos_sin_cache, "
      "Tensor prep_q_norm_weight, Tensor prep_k_norm_weight, float prep_eps, "
      "Tensor(a!) prep_query_out, Tensor(b!) main_key_cache, "
      "Tensor(c!) main_value_cache, Tensor main_slot_mapping, "
      "Tensor idx_q, Tensor idx_k, Tensor positions, "
      "Tensor idx_cos_sin_cache, Tensor idx_q_norm_weight, "
      "Tensor idx_k_norm_weight, float idx_eps, Tensor(d!) idx_q_out, "
      "Tensor(e!) state_cache, Tensor state_slots, Tensor state_block_table, "
      "Tensor query_start_loc, Tensor logical_positions, "
      "Tensor(f!) compressed_cache, Tensor compressed_slots, "
      "Tensor k_work_metadata, int compress_ratio, int mrope_h, int mrope_w, "
      "bool is_k_mrope, bool cache_has_rope_pos, bool skip_idx_q) -> ()");
  m.impl("pre_indexer_and_prep", torch::kCUDA,
         &qpi_fused::pre_indexer_and_prep_out);
  m.def(
      "gather_fp8_indexer_keys_sm70(Tensor k_cache, Tensor page_table_row, "
      "Tensor(a!) keys_fp16_out, Tensor(b!) valid_out, float k_scale) -> ()");
  m.impl("gather_fp8_indexer_keys_sm70", torch::kCUDA,
         &qpi_fused::gather_fp8_indexer_keys_sm70_out);
  m.def(
      "quantize_cache_planar_nvfp4_sm70(Tensor key, Tensor value, "
      "Tensor(a!) key_data, Tensor(b!) val_data, Tensor(c!) k_scale_cache, "
      "Tensor(d!) v_scale_cache, Tensor slot_mapping, float k_global_scale, "
      "float v_global_scale) -> ()");
  m.impl("quantize_cache_planar_nvfp4_sm70", torch::kCUDA,
         &qpi_fused::quantize_cache_planar_nvfp4_sm70_out);
  m.def(
      "store_fp8_indexer_rows_sm70(Tensor(a!) dst_u8, Tensor slot_mapping, "
      "Tensor src_fp16, float inv_scale) -> ()");
  m.impl("store_fp8_indexer_rows_sm70", torch::kCUDA,
         &qpi_fused::store_fp8_indexer_rows_sm70_out);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
