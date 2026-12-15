// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: High-Occupancy 2-CTA / 3-CTA Pipelined D=256
// GQA Decode/Verify Kernel (FP16 / INT8 / FP8 KV). Zero getenv, lmem == 0.

#include "paged_attn_common.cuh"

namespace onecat::paged_attn_detail {

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta_rt4(
    const OnecatPagedAttnDesc* desc, const __half* gate, __half* partial_o,
    float* partial_lse, dim3 grid, int32_t block_size_shift, int32_t num_splits,
    cudaStream_t cu_stream);

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta_rt6(
    const OnecatPagedAttnDesc* desc, const __half* gate, __half* partial_o,
    float* partial_lse, dim3 grid, int32_t block_size_shift, int32_t num_splits,
    cudaStream_t cu_stream);

}  // namespace onecat::paged_attn_detail

namespace {

// ============================================================================
// High-Occupancy 2-CTA / 3-CTA Pipelined D=256 GQA Decode/Verify Kernel
// Holds full D=256 K/V tile in bank-conflict-free SMEM (17.4 KiB), uses
// coalesced 128-bit LDG.128 software-pipelined loads overlapping next K with
// QK^T and next V with Softmax+PV, 3-instruction exact INT8->FP16 unpack,
// bit-exact p_nz_mask PV skip, and dynamic active_splits. Zero lmem!
// ============================================================================

__device__ __forceinline__ __half* kv_2cta_row_ptr(__half* smem_kv,
                                                   int32_t tok) {
  return smem_kv + (tok >> 2) * 1092 + (tok & 2) * 272 + (tok & 1) * 260;
}

// 0-way bank-conflict GF(2) swizzles for SMEM KV staging (3 CTAs/SM):
// - Raw INT8/FP8 kBN=32: uint4[1 or 2][32][16] (8 KiB 1-stage for kRowTiles=4,
//   16 KiB 2-stage for kRowTiles=1/2): 2 STS.128/thread, 0-way on STS.128,
//   QK^T LDS.64 (with even/odd d_bit), and PV LDS.32!
// - FP16 kBN=16 (kRowTiles=2/4): uint2[16][64] = 8,192 B (0-way on STS.64,
//   QK^T LDS.64, and PV LDS.64!).
__device__ __forceinline__ int32_t kv32_i8_sw_u4(int32_t tok) {
  return ((tok & 3) << 1) | ((tok & 8) >> 3);
}
__device__ __forceinline__ int32_t kv32_i8_sw_u2(int32_t tok) {
  return ((tok & 3) << 2) | ((tok & 8) >> 2);
}
__device__ __forceinline__ int32_t kv16_f16_sw_c4(int32_t tok) {
  return ((tok & 2) << 2) | ((tok & 8) >> 1) | (tok & 1);
}

// 2-instruction exact biased-u8 -> FP16x2 unpack (x_biased = int8(x) ^ 0x80):
// __byte_perm constructs FP16 0x6400 | (x + 128) = 1024 + x + 128 (ULP=1.0),
// __hsub2 subtracts 0x6480 (1152.0) -> bit-exact int8 value in [-128, 127].
__device__ __forceinline__ uint32_t
kv_i8_biased_u8x2_to_half2(uint32_t w_biased, uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint2 kv_byte4_to_half4(uint32_t w) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return make_uint2(kv_i8_biased_u8x2_to_half2(w, 0x4140u),
                      kv_i8_biased_u8x2_to_half2(w, 0x4342u));
  } else {
    return make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                      e4m3x2_to_half2_div256(w, 0x4342u));
  }
}

template <OnecatKvCodec kCodec, int32_t kBN = 32>
struct Kv2CtaBuf;

// Unified 8-reg 1-byte/elem buffer for kBN=32 (INT8 biased-u8 & FP8 E4M3).
// Uses 2 bank-conflict-free STS.128 stores/thread into 1-stage (8 KiB) or
// 2-stage (16 KiB) raw-byte SMEM.
template <OnecatKvCodec kCodec>
struct Kv2CtaBuf<kCodec, 32> {
  static_assert(kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                kCodec == ONECAT_KV_FP8_E4M3);
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* base, int64_t row_elem_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const uint8_t* p = static_cast<const uint8_t*>(base) + row_elem_off;
    const int32_t off = ld_sub << 4;
    r0 = __ldcs(reinterpret_cast<const uint4*>(p + off));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 128 + off));
  }

  __device__ __forceinline__ void store_stage(__half* smem_kv, int32_t stage,
                                              int32_t tok,
                                              int32_t ld_sub) const {
    uint4* dst = reinterpret_cast<uint4*>(smem_kv) + (stage << 9) + (tok << 4);
    const int32_t sw = kv32_i8_sw_u4(tok);
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      constexpr uint32_t kBias = 0x80808080u;
      dst[ld_sub ^ sw] =
          make_uint4(r0.x ^ kBias, r0.y ^ kBias, r0.z ^ kBias, r0.w ^ kBias);
      dst[(8 + ld_sub) ^ sw] =
          make_uint4(r1.x ^ kBias, r1.y ^ kBias, r1.z ^ kBias, r1.w ^ kBias);
    } else {
      dst[ld_sub ^ sw] = r0;
      dst[(8 + ld_sub) ^ sw] = r1;
    }
  }

  __device__ __forceinline__ void unpack(__half* smem_kv, int32_t tok,
                                         int32_t ld_sub) const {
    store_stage(smem_kv, 0, tok, ld_sub);
  }
};

template <>
struct Kv2CtaBuf<ONECAT_KV_FP16, 32> {
  uint4 r0, r1, r2, r3;

  __device__ __forceinline__ void load(const void* base, int64_t row_elem_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      r2 = make_uint4(0u, 0u, 0u, 0u);
      r3 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const __half* p = static_cast<const __half*>(base) + row_elem_off;
    const int32_t off = ld_sub << 3;
    r0 = __ldcs(reinterpret_cast<const uint4*>(p + off));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 64 + off));
    r2 = __ldcs(reinterpret_cast<const uint4*>(p + 128 + off));
    r3 = __ldcs(reinterpret_cast<const uint4*>(p + 192 + off));
  }

  __device__ __forceinline__ void store_stage(__half*, int32_t, int32_t,
                                              int32_t) const {}

  __device__ __forceinline__ void unpack(__half* smem_kv, int32_t tok,
                                         int32_t ld_sub) const {
    uint2* dst = reinterpret_cast<uint2*>(kv_2cta_row_ptr(smem_kv, tok)) +
                 (ld_sub << 1);
    dst[0] = make_uint2(r0.x, r0.y);
    dst[1] = make_uint2(r0.z, r0.w);
    dst[16] = make_uint2(r1.x, r1.y);
    dst[17] = make_uint2(r1.z, r1.w);
    dst[32] = make_uint2(r2.x, r2.y);
    dst[33] = make_uint2(r2.z, r2.w);
    dst[48] = make_uint2(r3.x, r3.y);
    dst[49] = make_uint2(r3.z, r3.w);
  }
};

template <>
struct Kv2CtaBuf<ONECAT_KV_FP16, 16> {
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* base, int64_t row_elem_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const __half* p =
        static_cast<const __half*>(base) + row_elem_off + (ld_sub << 3);
    r0 = __ldcs(reinterpret_cast<const uint4*>(p));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 128));
  }

  __device__ __forceinline__ void store_stage(__half*, int32_t, int32_t,
                                              int32_t) const {}

  __device__ __forceinline__ void unpack(__half* smem_kv, int32_t tok,
                                         int32_t ld_sub) const {
    uint2* row_u2 = reinterpret_cast<uint2*>(smem_kv) + (tok << 6);
    const int32_t sw = kv16_f16_sw_c4(tok);
    const int32_t j0 = (ld_sub >> 3) & 1;
    const int32_t j1 = j0 ^ 1;
    const int32_t c_lo = ld_sub << 1;
    row_u2[(c_lo + j0) ^ sw] =
        (j0 == 0) ? make_uint2(r0.x, r0.y) : make_uint2(r0.z, r0.w);
    row_u2[(c_lo + j1) ^ sw] =
        (j0 == 0) ? make_uint2(r0.z, r0.w) : make_uint2(r0.x, r0.y);
    row_u2[(32 + c_lo + j0) ^ sw] =
        (j0 == 0) ? make_uint2(r1.x, r1.y) : make_uint2(r1.z, r1.w);
    row_u2[(32 + c_lo + j1) ^ sw] =
        (j0 == 0) ? make_uint2(r1.z, r1.w) : make_uint2(r1.x, r1.y);
  }
};

template <int kRowTiles, OnecatKvCodec kCodec>
struct Flash2CtaDecodeSmem {
  static constexpr bool kRawByteSmem = (kCodec != ONECAT_KV_FP16);
  static constexpr int32_t kBM = kRowTiles * 8;
  static constexpr int32_t kBN = (kRowTiles == 1 || kRawByteSmem) ? 32 : 16;
  static constexpr bool kDoubleBufKv = kRawByteSmem;
  static constexpr bool kUseCompactScores =
      !(kRowTiles == 1 && !kRawByteSmem);
  static constexpr int32_t kQStride = kUseCompactScores ? 256 : 264;
  static constexpr int32_t kPStride =
      kRawByteSmem ? 32 : ((kBN == 32) ? 36 : 20);
  static constexpr int32_t kKvHalfs =
      kRawByteSmem ? 8192 : ((kBN == 32) ? 8704 : 4096);
  static constexpr int32_t kScoreFloats =
      kUseCompactScores ? (8 * 128) : (8 * 256);

  alignas(16) __half q[kBM * kQStride];
  alignas(16) __half kv[kKvHalfs];
  alignas(16) float scores[kScoreFloats];
  alignas(16) __half p[kBM * kPStride];
  alignas(16) float row_max[kBM];
  alignas(16) float row_sum[kBM];
  alignas(16) float row_scale[kBM];
  alignas(16) int64_t q_row[kBM];
  alignas(16) int32_t q_lo[kBM];
  alignas(16) int32_t q_hi[kBM];
  alignas(16) int64_t next_sh[kBN];
  alignas(16) float k_scales[2][kBN];
  alignas(16) float v_scales[2][kBN];
  alignas(16) uint8_t valid[2][kBN];
  alignas(16) uint8_t p_nz_w[2][8];
};

static_assert(sizeof(Flash2CtaDecodeSmem<1, ONECAT_KV_INT8_PER_TOKEN_HEAD>::kv) ==
                  2u * 32u * 16u * sizeof(uint4),
              "smem.kv (RT=1 INT8) must fit 2 raw kBN=32 stages");
static_assert(sizeof(Flash2CtaDecodeSmem<2, ONECAT_KV_INT8_PER_TOKEN_HEAD>::kv) ==
                  2u * 32u * 16u * sizeof(uint4),
              "smem.kv (RT=2 INT8) must fit 2 raw kBN=32 stages");
static_assert(sizeof(Flash2CtaDecodeSmem<1, ONECAT_KV_FP16>) * 3u <= 98304u &&
                  sizeof(Flash2CtaDecodeSmem<2, ONECAT_KV_FP16>) * 3u <= 98304u,
              "FP16 SMEM must keep 3 CTAs/SM occupancy");
static_assert(
    sizeof(Flash2CtaDecodeSmem<1, ONECAT_KV_INT8_PER_TOKEN_HEAD>) <= 32768u &&
        sizeof(Flash2CtaDecodeSmem<2, ONECAT_KV_INT8_PER_TOKEN_HEAD>) <= 32768u,
    "INT8 SMEM must keep 3 CTAs/SM (RT=1,2)");
static_assert(sizeof(Flash2CtaDecodeSmem<1, ONECAT_KV_FP8_E4M3>) <= 32768u &&
                  sizeof(Flash2CtaDecodeSmem<2, ONECAT_KV_FP8_E4M3>) <= 32768u,
              "FP8 SMEM must keep 3 CTAs/SM (RT=1,2)");

__device__ __forceinline__ void pv_2cta_rescale_only(MmaTile8x32& o, int32_t rt,
                                                     const float* row_scale,
                                                     int32_t lane) {
  const int32_t r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
  const float s0 = row_scale[r0];
  const float s1 = row_scale[r0 + 2];
  if (s0 != 1.0f || s1 != 1.0f) {
    o.scale_rows(s0, s1);
  }
}

template <int32_t kPStride, bool kPSwizzle>
__device__ __forceinline__ void pv_2cta_mma_step(MmaTile8x32& o,
                                                 uint32_t p_nz_mask, int32_t rt,
                                                 const __half* s_p,
                                                 int32_t a_row, int32_t g,
                                                 uint2 vh) {
  if ((p_nz_mask & (1u << rt)) != 0u) {
    const int32_t pg = kPSwizzle ? (g ^ a_row) : g;
    const uint2 pa =
        *reinterpret_cast<const uint2*>(s_p + (rt * 8 + a_row) * kPStride +
                                        (pg << 2));
    o.mma_rr(pa.x, pa.y, vh.x, vh.y);
  }
}

template <int kRowTiles, OnecatKvCodec kCodec, bool kFastBlk16 = false>
__global__ __launch_bounds__(256, 3) void
flash_v100_paged_gqa_decode_2cta_kernel(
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
  using Smem = Flash2CtaDecodeSmem<kRowTiles, kCodec>;
  constexpr bool kRawByteSmem = Smem::kRawByteSmem;
  constexpr bool kDoubleBufKv = Smem::kDoubleBufKv;
  constexpr bool kUseCompactScores = Smem::kUseCompactScores;
  constexpr int32_t kBM = Smem::kBM;
  constexpr int32_t kBN = Smem::kBN;
  constexpr int32_t kBNShift = (kBN == 32) ? 5 : 4;
  constexpr int32_t kQStride = Smem::kQStride;
  constexpr int32_t kPStride = Smem::kPStride;

  __shared__ Smem smem;

  const int32_t seq_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = seq_kv / num_kv_heads;
  const int32_t kv_head = seq_kv - seq * num_kv_heads;
  const int32_t q_tile_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) {
    return;
  }

  const int32_t kv_len = seq_lens[seq];
  const int32_t prefix_len = kv_len - q_len;
  const int32_t gq_tile_end = min(num_group_queries, q_tile_base + kBM);
  const int32_t qi_min = q_tile_base / gqa_ratio;
  const int32_t qi_max = (gq_tile_end - 1) / gqa_ratio;
  const int32_t q_pos_min = prefix_len + qi_min;
  const int32_t q_pos_max = prefix_len + qi_max;

  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t total_kv = max(0, tile_kv_hi - tile_kv_lo);
  const int32_t active_splits =
      flash_v100_2cta_active_splits(total_kv, num_splits);

  if (split_idx >= active_splits) {
    if (num_splits == 1 && total_kv == 0) {
      if (tid < kBM) {
        const int32_t gq = q_tile_base + tid;
        if (gq < num_group_queries) {
          const int32_t qi = gq / gqa_ratio;
          const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
          smem.q_row[tid] =
              static_cast<int64_t>(q_start + qi) * num_q_heads + qh;
        } else {
          smem.q_row[tid] = -1;
        }
      }
      __syncthreads();
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t idx = tid; idx < kBM * 32; idx += 256) {
        const int32_t r = idx >> 5;
        const int32_t c8 = idx & 31;
        const int64_t qr = smem.q_row[r];
        if (qr >= 0) {
          __half* out_p = output + qr * 256 + (c8 << 3);
          if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(out_p) = zero4;
          } else {
            for (int32_t j = 0; j < 8; ++j) {
              out_p[j] = __float2half_rn(0.0f);
            }
          }
        }
      }
    }
    return;
  }

  const int32_t total_tiles = (total_kv + kBN - 1) >> kBNShift;
  const int32_t base_tiles = total_tiles / active_splits;
  const int32_t rem_tiles = total_tiles - base_tiles * active_splits;
  const int32_t sp_tile_begin =
      split_idx * base_tiles + min(split_idx, rem_tiles);
  const int32_t sp_tile_end =
      sp_tile_begin + base_tiles + (split_idx < rem_tiles ? 1 : 0);
  const int32_t sp_kv_begin = tile_kv_lo + (sp_tile_begin << kBNShift);
  const int32_t sp_kv_end =
      min(tile_kv_hi, tile_kv_lo + (sp_tile_end << kBNShift));

  if (tid < kBM) {
    const int32_t gq = q_tile_base + tid;
    smem.row_max[tid] = -FLT_MAX;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      const int32_t q_pos = prefix_len + qi;
      smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads + qh;
      smem.q_lo[tid] =
          (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
      if (is_causal) {
        smem.q_hi[tid] = min(kv_len, q_pos + 1);
      } else if (sliding_window > 0) {
        smem.q_hi[tid] = min(kv_len, q_pos + sliding_window);
      } else {
        smem.q_hi[tid] = kv_len;
      }
    } else {
      smem.q_row[tid] = -1;
      smem.q_lo[tid] = 0;
      smem.q_hi[tid] = 0;
    }
  }
  __syncthreads();

  // Stage Q[0..kBM-1, 0..255] with coalesced 16B loads into smem.q.
  for (int32_t idx = tid; idx < kBM * 32; idx += 256) {
    const int32_t r = idx >> 5;
    const int32_t c8 = idx & 31;
    const int64_t qr = smem.q_row[r];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (qr >= 0) {
      const __half* qp = q + qr * 256 + (c8 << 3);
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        val = __ldg(reinterpret_cast<const uint4*>(qp));
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        val = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23),
                         *reinterpret_cast<const uint32_t*>(&h45),
                         *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    if constexpr (kUseCompactScores) {
      *reinterpret_cast<uint4*>(smem.q + r * 256 + ((c8 ^ (r & 7)) << 3)) = val;
    } else {
      *reinterpret_cast<uint4*>(smem.q + r * kQStride + (c8 << 3)) = val;
    }
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  const int32_t qp = (lane >> 2) & 3;
  const int32_t a_row = ((lane & 16) ? 4 : 0) + (lane & 3);
  const int32_t c0 = qp * 8 + (lane & 2);
  const int32_t ld_tok = (kBN == 32) ? (tid >> 3) : (tid >> 4);
  const int32_t ld_sub = (kBN == 32) ? (tid & 7) : (tid & 15);

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  // Explicit scalar O accumulators (ZERO arrays -> lmem == 0!).
  MmaTile8x32 o0, o1;
  o0.zero();
  if constexpr (kRowTiles >= 2) {
    o1.zero();
  }

  auto resolve_kv_pos = [&](int32_t kv_pos, bool& out_valid, int64_t& out_sh) {
    out_valid = false;
    out_sh = 0;
    if (kv_pos < sp_kv_end) {
      int32_t lblk = 0;
      int32_t boff = 0;
      kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
      const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                               ? __ldg(seq_blocks + lblk)
                               : -1;
      if (pblk >= 0) {
        out_valid = true;
        out_sh = (static_cast<int64_t>(pblk) * block_size + boff) *
                     num_kv_heads +
                 kv_head;
      }
    }
  };

  auto resolve_kv_pos_bcast = [&](int32_t tile_base, bool& out_valid,
                                  int64_t& out_sh) {
    bool v = false;
    int64_t s = 0;
    if (ld_sub == 0) {
      resolve_kv_pos(tile_base + ld_tok, v, s);
    }
    const int32_t src_l = (kBN == 32) ? (lane & 24) : (lane & 16);
    out_valid = (__shfl_sync(0xFFFFFFFFu, v ? 1 : 0, src_l) != 0);
    const uint32_t lo =
        __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(s), src_l);
    const uint32_t hi = __shfl_sync(
        0xFFFFFFFFu, static_cast<uint32_t>(static_cast<uint64_t>(s) >> 32),
        src_l);
    out_sh = static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
  };

  auto write_meta_slot = [&](int32_t meta_slot, int32_t tok_idx, bool valid_t,
                             int64_t sh_t, bool store_next_sh,
                             bool load_scales = true) {
    smem.valid[meta_slot][tok_idx] = valid_t ? 1u : 0u;
    if (store_next_sh) smem.next_sh[tok_idx] = sh_t;
    if (!load_scales) return;
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      smem.k_scales[meta_slot][tok_idx] =
          valid_t ? (__ldg(k_scales + sh_t) * scale_log2) : 0.0f;
      smem.v_scales[meta_slot][tok_idx] =
          valid_t ? (__ldg(v_scales + sh_t) * 128.0f) : 0.0f;
    } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
      smem.k_scales[meta_slot][tok_idx] =
          valid_t ? (__ldg(k_scales + sh_t) * (256.0f * scale_log2)) : 0.0f;
      smem.v_scales[meta_slot][tok_idx] =
          valid_t ? (__ldg(v_scales + sh_t) * 256.0f) : 0.0f;
    }
  };
  auto write_scales_deferred = [&](int32_t meta_slot) {
    if ((kFastBlk16 || block_size_shift >= 4) && tid < kBN) {
      const bool valid_t = (smem.valid[meta_slot][tid] != 0u);
      const int64_t sh_t = smem.next_sh[tid];
      if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        smem.k_scales[meta_slot][tid] =
            valid_t ? (__ldg(k_scales + sh_t) * scale_log2) : 0.0f;
        smem.v_scales[meta_slot][tid] =
            valid_t ? (__ldg(v_scales + sh_t) * 128.0f) : 0.0f;
      } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
        smem.k_scales[meta_slot][tid] =
            valid_t ? (__ldg(k_scales + sh_t) * (256.0f * scale_log2)) : 0.0f;
        smem.v_scales[meta_slot][tid] =
            valid_t ? (__ldg(v_scales + sh_t) * 256.0f) : 0.0f;
      }
    }
  };

  auto resolve_tile_and_meta = [&](int32_t tile_base, int32_t meta_slot,
                                   bool store_next_sh, bool& out_valid,
                                   int64_t& out_sh, bool load_scales = true) {
    if constexpr (kFastBlk16) {
      const int32_t lblk0 = tile_base >> 4;
      const int32_t pblk0 =
          (lblk0 < max_blocks_per_seq) ? __ldg(seq_blocks + lblk0) : -1;
      const int32_t pblk1 =
          (lblk0 + 1 < max_blocks_per_seq) ? __ldg(seq_blocks + lblk0 + 1) : -1;
      const int32_t pblk_ld = (ld_tok < 16) ? pblk0 : pblk1;
      out_valid = (pblk_ld >= 0) && (tile_base + ld_tok < sp_kv_end);
      out_sh = out_valid ? (static_cast<int64_t>(pblk_ld) * 16 + (ld_tok & 15))
                         : 0;
      if (tid < 32) {
        const int32_t pblk_t = (tid < 16) ? pblk0 : pblk1;
        const bool v_t = (pblk_t >= 0) && (tile_base + tid < sp_kv_end);
        const int64_t sh_t =
            v_t ? (static_cast<int64_t>(pblk_t) * 16 + (tid & 15)) : 0;
        write_meta_slot(meta_slot, tid, v_t, sh_t, store_next_sh, load_scales);
      }
      return;
    }
    if constexpr (kBN == 16) {
      if (block_size_shift >= 4 &&
          (tile_base & (block_size - 1)) <= (block_size - 16)) {
        const int32_t lblk = tile_base >> block_size_shift;
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                                 ? __ldg(seq_blocks + lblk)
                                 : -1;
        const int32_t boff0 = tile_base & (block_size - 1);
        const int64_t base_sh =
            (pblk >= 0) ? ((static_cast<int64_t>(pblk) * block_size + boff0) *
                               num_kv_heads +
                           kv_head)
                        : 0;
        out_valid = (pblk >= 0) && (tile_base + ld_tok < sp_kv_end);
        out_sh =
            out_valid ? (base_sh + static_cast<int64_t>(ld_tok) * num_kv_heads)
                      : 0;
        if (tid < 16) {
          const bool v_t = (pblk >= 0) && (tile_base + tid < sp_kv_end);
          const int64_t sh_t =
              v_t ? (base_sh + static_cast<int64_t>(tid) * num_kv_heads) : 0;
          write_meta_slot(meta_slot, tid, v_t, sh_t, store_next_sh,
                          load_scales);
        }
        return;
      }
    } else {
      if (block_size_shift == 4 && (tile_base & 15) == 0) {
        const int32_t lblk0 = tile_base >> 4;
        const int32_t pblk0 = (lblk0 >= 0 && lblk0 < max_blocks_per_seq)
                                  ? __ldg(seq_blocks + lblk0)
                                  : -1;
        const int32_t pblk1 =
            (lblk0 + 1 >= 0 && lblk0 + 1 < max_blocks_per_seq)
                ? __ldg(seq_blocks + lblk0 + 1)
                : -1;
        const int32_t pblk_ld = (ld_tok < 16) ? pblk0 : pblk1;
        out_valid = (pblk_ld >= 0) && (tile_base + ld_tok < sp_kv_end);
        out_sh = out_valid
                     ? ((static_cast<int64_t>(pblk_ld) * 16 + (ld_tok & 15)) *
                            num_kv_heads +
                        kv_head)
                     : 0;
        if (tid < 32) {
          const int32_t pblk_t = (tid < 16) ? pblk0 : pblk1;
          const bool v_t = (pblk_t >= 0) && (tile_base + tid < sp_kv_end);
          const int64_t sh_t =
              v_t ? ((static_cast<int64_t>(pblk_t) * 16 + (tid & 15)) *
                         num_kv_heads +
                     kv_head)
                  : 0;
          write_meta_slot(meta_slot, tid, v_t, sh_t, store_next_sh,
                          load_scales);
        }
        return;
      }
      if (block_size_shift >= 5 &&
          (tile_base & (block_size - 1)) <= (block_size - 32)) {
        const int32_t lblk = tile_base >> block_size_shift;
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                                 ? __ldg(seq_blocks + lblk)
                                 : -1;
        const int32_t boff0 = tile_base & (block_size - 1);
        const int64_t base_sh =
            (pblk >= 0) ? ((static_cast<int64_t>(pblk) * block_size + boff0) *
                               num_kv_heads +
                           kv_head)
                        : 0;
        out_valid = (pblk >= 0) && (tile_base + ld_tok < sp_kv_end);
        out_sh =
            out_valid ? (base_sh + static_cast<int64_t>(ld_tok) * num_kv_heads)
                      : 0;
        if (tid < 32) {
          const bool v_t = (pblk >= 0) && (tile_base + tid < sp_kv_end);
          const int64_t sh_t =
              v_t ? (base_sh + static_cast<int64_t>(tid) * num_kv_heads) : 0;
          write_meta_slot(meta_slot, tid, v_t, sh_t, store_next_sh,
                          load_scales);
        }
        return;
      }
    }
    resolve_kv_pos_bcast(tile_base, out_valid, out_sh);
    if (ld_sub == 0) {
      write_meta_slot(meta_slot, ld_tok, out_valid, out_sh, store_next_sh,
                      true);
    }
  };

  auto run_qkt = [&]() {
    if constexpr (kUseCompactScores) {
      constexpr int32_t kNHalves = (kBN == 32) ? 2 : 1;
      constexpr int32_t kDWarps = 8 / (kRowTiles * kNHalves);
      constexpr int32_t kKStepsU2 = 32 / (kDWarps * 2);
      const int32_t qk_rt = warp / (kNHalves * kDWarps);
      const int32_t qk_rem = warp - qk_rt * (kNHalves * kDWarps);
      const int32_t qk_nh = (kNHalves == 2) ? (qk_rem / kDWarps) : 0;
      const int32_t qk_dw = (kDWarps > 1) ? (qk_rem % kDWarps) : 0;
      const int32_t d_bit = qp >> 1;
      const int32_t qk_btok = (qk_nh << 4) + ((qp & 1) << 3) + a_row;
      const int32_t c8_base = qk_dw * (32 / kDWarps);
      const __half* q_row = smem.q + (qk_rt * 8 + a_row) * 256;

      MmaTile8x32 s_acc;
      s_acc.zero();
      if constexpr (kRawByteSmem) {
        const uint2* k_row_u2 =
            reinterpret_cast<const uint2*>(smem.kv) + (qk_btok << 5);
        const int32_t k_sw = kv32_i8_sw_u2(qk_btok);
        constexpr int32_t kQkUnroll = (kRowTiles == 1) ? 4 : 2;
#pragma unroll kQkUnroll
        for (int32_t s2 = 0; s2 < kKStepsU2; ++s2) {
          const int32_t c8 = c8_base + (s2 << 1) + d_bit;
          const uint4 qa01 =
              *reinterpret_cast<const uint4*>(q_row + ((c8 ^ a_row) << 3));
          const uint2 ku = k_row_u2[c8 ^ k_sw];
          const uint2 kb0 = kv_byte4_to_half4<kCodec>(ku.x);
          s_acc.mma_rc(qa01.x, qa01.y, kb0.x, kb0.y);
          const uint2 kb1 = kv_byte4_to_half4<kCodec>(ku.y);
          s_acc.mma_rc(qa01.z, qa01.w, kb1.x, kb1.y);
        }
      } else {
        const uint2* k_row_u2 =
            reinterpret_cast<const uint2*>(smem.kv) + (qk_btok << 6);
        const int32_t k_sw = kv16_f16_sw_c4(qk_btok);
#pragma unroll 2
        for (int32_t s2 = 0; s2 < kKStepsU2; ++s2) {
          const int32_t c8 = c8_base + (s2 << 1) + d_bit;
          const uint4 qa01 =
              *reinterpret_cast<const uint4*>(q_row + ((c8 ^ a_row) << 3));
          const uint2 kb0 = k_row_u2[(c8 << 1) ^ k_sw];
          s_acc.mma_rc(qa01.x, qa01.y, kb0.x, kb0.y);
          const uint2 kb1 = k_row_u2[((c8 << 1) | 1) ^ k_sw];
          s_acc.mma_rc(qa01.z, qa01.w, kb1.x, kb1.y);
        }
      }
      // In-warp 2-way D reduction between qp={0,1} (d_bit=0) and qp={2,3}
      // (d_bit=1) shrinks smem.scores to 4 KiB with 0-way bank conflicts!
      s_acc.v0 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v0, 8);
      s_acc.v1 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v1, 8);
      s_acc.v2 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v2, 8);
      s_acc.v3 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v3, 8);
      s_acc.v4 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v4, 8);
      s_acc.v5 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v5, 8);
      s_acc.v6 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v6, 8);
      s_acc.v7 += __shfl_xor_sync(0xFFFFFFFFu, s_acc.v7, 8);
      if ((lane & 8) == 0) {
        const int32_t t16 = (((lane & 16) >> 1) | (lane & 7)) ^ qk_nh;
        const int32_t base_s = warp * 128 + (t16 << 2);
        *reinterpret_cast<float4*>(&smem.scores[base_s]) =
            make_float4(s_acc.v0, s_acc.v1, s_acc.v4, s_acc.v5);
        *reinterpret_cast<float4*>(&smem.scores[base_s + 64]) =
            make_float4(s_acc.v2, s_acc.v3, s_acc.v6, s_acc.v7);
      }
    } else {
      // FP16 kRowTiles=1 (kBN=32): dual-accumulator 8-K-warp HMMA loop.
      constexpr int32_t kKWarps = 8 / kRowTiles;
      constexpr int32_t kKSlice = 256 / kKWarps;
      const int32_t b_tok = qp * 8 + a_row;
      const int32_t qk_rt = warp / kKWarps;
      const int32_t qk_kw = warp % kKWarps;
      MmaTile8x32 s_acc, s_odd;
      s_acc.zero();
      s_odd.zero();
      const __half* q_row_ptr =
          smem.q + (qk_rt * 8 + a_row) * kQStride + qk_kw * kKSlice;
      const __half* k_row_ptr =
          kv_2cta_row_ptr(smem.kv, b_tok) + qk_kw * kKSlice;
#pragma unroll
      for (int32_t s = 0; s < (kKSlice / 4); s += 2) {
        const uint4 qa01 = *reinterpret_cast<const uint4*>(q_row_ptr + s * 4);
        const uint2 kb0 = *reinterpret_cast<const uint2*>(k_row_ptr + s * 4);
        const uint2 kb1 =
            *reinterpret_cast<const uint2*>(k_row_ptr + (s + 1) * 4);
        s_acc.mma_rc(qa01.x, qa01.y, kb0.x, kb0.y);
        s_odd.mma_rc(qa01.z, qa01.w, kb1.x, kb1.y);
      }
      s_acc.v0 += s_odd.v0; s_acc.v1 += s_odd.v1;
      s_acc.v2 += s_odd.v2; s_acc.v3 += s_odd.v3;
      s_acc.v4 += s_odd.v4; s_acc.v5 += s_odd.v5;
      s_acc.v6 += s_odd.v6; s_acc.v7 += s_odd.v7;
      float* s_dst0 =
          &smem.scores[((qk_rt * 2 + 0) * kKWarps + qk_kw) * 128 + lane * 4];
      float* s_dst1 =
          &smem.scores[((qk_rt * 2 + 1) * kKWarps + qk_kw) * 128 + lane * 4];
      *reinterpret_cast<float4*>(s_dst0) =
          make_float4(s_acc.v0, s_acc.v1, s_acc.v4, s_acc.v5);
      *reinterpret_cast<float4*>(s_dst1) =
          make_float4(s_acc.v2, s_acc.v3, s_acc.v6, s_acc.v7);
    }
  };

  auto run_softmax = [&](int32_t kv_tile, int32_t cur) {
    if constexpr (!kUseCompactScores) {
      // FP16 kRowTiles=1 (kBN=32): 1 warp per row (0..7), 1 lane per col.
      const int32_t row = warp;
      const int32_t col = lane;
      const int32_t sr = (row >> 1) & 1;
      const int32_t src_lane =
          ((row & 4) << 2) | ((col & 24) >> 1) | (col & 2) | (row & 1);
      const int32_t elem = ((col & 4) >> 1) | (col & 1);
      const int32_t s_off = (src_lane << 2) | elem;
      float dot = 0.0f;
#pragma unroll
      for (int32_t kw = 0; kw < 8; ++kw) {
        dot += smem.scores[(sr * 8 + kw) * 128 + s_off];
      }
      const bool q_active = (smem.q_row[row] >= 0);
      const int32_t kv_pos = kv_tile + col;
      const bool ok = q_active && (smem.valid[cur][col] != 0u) &&
                      (kv_pos >= smem.q_lo[row]) && (kv_pos < smem.q_hi[row]);
      const float sc = ok ? (dot * scale_log2) : -FLT_MAX;
      const float tile_max = warp_reduce_max(sc);
      const bool has_valid = (tile_max > -1e30f);
      const float old_max = smem.row_max[row];
      const float old_sum = smem.row_sum[row];
      const float new_max = has_valid ? fmaxf(old_max, tile_max) : old_max;
      const float alpha =
          has_valid
              ? ((old_sum > 0.0f)
                     ? ((new_max > old_max) ? fast_exp2(old_max - new_max) : 1.0f)
                     : 0.0f)
              : 1.0f;
      const float pv = (has_valid && ok) ? fast_exp2(sc - new_max) : 0.0f;
      const float tile_l = warp_reduce_sum(pv);
      const __half ph = __float2half_rn(pv);
      smem.p[row * kPStride + col] = ph;
      const bool nz =
          ((*reinterpret_cast<const uint16_t*>(&ph) & 0x7FFFu) != 0u);
      const uint8_t warp_nz = __any_sync(0xFFFFFFFFu, nz) ? 1u : 0u;
      if (lane == 0) {
        if (has_valid) {
          smem.row_sum[row] = fmaf(old_sum, alpha, tile_l);
          smem.row_max[row] = new_max;
        }
        smem.row_scale[row] = alpha;
        smem.p_nz_w[cur][warp] = warp_nz;
      }
    } else if constexpr (kBN == 32) {
      // Raw-byte INT8/FP8 kBN=32 (kRowTiles=1, 2, 4): 1 full 32-lane warp per
      // row, 0-way bank conflicts on both smem.scores (t16^nh) and swizzled p!
      constexpr int32_t kDWarps = 8 / (kRowTiles * 2);
      constexpr int32_t kWarpsPerRt = 8 / kRowTiles;
      const int32_t sm_rt = warp / kWarpsPerRt;
      const int32_t row_w0 = sm_rt * 8 + (warp % kWarpsPerRt) * kRowTiles;
      const int32_t col = lane;
      const int32_t nh = col >> 4;
      const int32_t c16 = col & 15;
      const int32_t elem = ((c16 & 4) >> 1) | (c16 & 1);
      const int32_t kv_pos = kv_tile + col;
      const bool kv_ok = (smem.valid[cur][col] != 0u);
      const float ks = smem.k_scales[cur][col];
      const float vs = smem.v_scales[cur][col];
      bool any_nz = false;
#pragma unroll
      for (int32_t it = 0; it < kRowTiles; ++it) {
        const int32_t row = row_w0 + it;
        const int32_t sr = (row >> 1) & 1;
        const int32_t t16 =
            (((row & 4) << 1) | ((c16 & 8) >> 1) | (c16 & 2) | (row & 1)) ^ nh;
        const int32_t s_off = (t16 << 2) | elem;
        float dot = 0.0f;
#pragma unroll
        for (int32_t dw = 0; dw < kDWarps; ++dw) {
          dot += smem.scores[(((sm_rt * 2 + nh) * kDWarps + dw) * 2 + sr) * 64 +
                             s_off];
        }
        const bool ok =
            kFastBlk16 ? (kv_ok && (smem.q_row[row] >= 0) && (kv_pos < kv_len))
                       : (kv_ok && (smem.q_row[row] >= 0) &&
                          (kv_pos >= smem.q_lo[row]) &&
                          (kv_pos < smem.q_hi[row]));
        const float sc = ok ? (dot * ks) : -FLT_MAX;
        const float tile_max = warp_reduce_max(sc);
        const bool has_valid = (tile_max > -1e30f);
        const float old_max = smem.row_max[row];
        const float old_sum = smem.row_sum[row];
        const float new_max = has_valid ? fmaxf(old_max, tile_max) : old_max;
        const float alpha =
            has_valid
                ? ((old_sum > 0.0f)
                       ? ((new_max > old_max) ? fast_exp2(old_max - new_max)
                                              : 1.0f)
                       : 0.0f)
                : 1.0f;
        const float pv = (has_valid && ok) ? fast_exp2(sc - new_max) : 0.0f;
        const float tile_l = warp_reduce_sum(pv);
        const __half ph = __float2half_rn(pv * vs);
        smem.p[row * 32 + (col ^ ((row & 7) << 2))] = ph;
        if ((*reinterpret_cast<const uint16_t*>(&ph) & 0x7FFFu) != 0u) {
          any_nz = true;
        }
        if (lane == 0) {
          if (has_valid) {
            smem.row_sum[row] = fmaf(old_sum, alpha, tile_l);
            smem.row_max[row] = new_max;
          }
          smem.row_scale[row] = alpha;
        }
      }
      const uint8_t warp_nz = __any_sync(0xFFFFFFFFu, any_nz) ? 1u : 0u;
      if (lane == 0) {
        smem.p_nz_w[cur][warp] = warp_nz;
      }
    } else {
      // FP16 kBN=16 (kRowTiles=2 or 4): 16-half-warp softmax, 0-way conflicts.
      constexpr int32_t kQWarpsPerRt = 8 / kRowTiles;
      constexpr int32_t kSoftmaxIters = kRowTiles / 2;
      const int32_t col = lane & 15;
      const int32_t hw = lane >> 4;
      const int32_t row_w0 = (kRowTiles == 2)
                                 ? (warp * 2)
                                 : ((warp >> 1) * 8 + (warp & 1) * 4);
      bool any_nz = false;
#pragma unroll
      for (int32_t it = 0; it < kSoftmaxIters; ++it) {
        const int32_t row = row_w0 + it * 2 + hw;
        const int32_t rt = row >> 3;
        const int32_t sr = (row >> 1) & 1;
        const int32_t t16 =
            ((row & 4) << 1) | ((col & 8) >> 1) | (col & 2) | (row & 1);
        const int32_t elem = ((col & 4) >> 1) | (col & 1);
        const int32_t s_off = (t16 << 2) | elem;
        float dot = 0.0f;
#pragma unroll
        for (int32_t dw = 0; dw < kQWarpsPerRt; ++dw) {
          dot += smem.scores[((rt * kQWarpsPerRt + dw) * 2 + sr) * 64 + s_off];
        }
        const bool q_active = (smem.q_row[row] >= 0);
        const int32_t kv_pos = kv_tile + col;
        const bool ok = q_active && (smem.valid[cur][col] != 0u) &&
                        (kv_pos >= smem.q_lo[row]) && (kv_pos < smem.q_hi[row]);
        const float sc = ok ? (dot * scale_log2) : -FLT_MAX;
        float tile_max = sc;
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 8));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 4));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 2));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 1));
        const bool has_valid = (tile_max > -1e30f);
        const float old_max = smem.row_max[row];
        const float old_sum = smem.row_sum[row];
        const float new_max = has_valid ? fmaxf(old_max, tile_max) : old_max;
        const float alpha =
            has_valid
                ? ((old_sum > 0.0f)
                       ? ((new_max > old_max) ? fast_exp2(old_max - new_max)
                                              : 1.0f)
                       : 0.0f)
                : 1.0f;
        const float pv = (has_valid && ok) ? fast_exp2(sc - new_max) : 0.0f;
        float tile_l = pv;
        tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 8);
        tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 4);
        tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 2);
        tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 1);
        const __half ph = __float2half_rn(pv);
        smem.p[row * kPStride + col] = ph;
        if ((*reinterpret_cast<const uint16_t*>(&ph) & 0x7FFFu) != 0u) {
          any_nz = true;
        }
        if (col == 0) {
          if (has_valid) {
            smem.row_sum[row] = fmaf(old_sum, alpha, tile_l);
            smem.row_max[row] = new_max;
          }
          smem.row_scale[row] = alpha;
        }
      }
      const uint8_t warp_nz = __any_sync(0xFFFFFFFFu, any_nz) ? 1u : 0u;
      if (lane == 0) {
        smem.p_nz_w[cur][warp] = warp_nz;
      }
    }
  };

  auto run_pv = [&](int32_t cur) {
    pv_2cta_rescale_only(o0, 0, smem.row_scale, lane);
    if constexpr (kRowTiles >= 2) {
      pv_2cta_rescale_only(o1, 1, smem.row_scale, lane);
    }
    const uint32_t* nzp = reinterpret_cast<const uint32_t*>(smem.p_nz_w[cur]);
    const uint32_t p_nz_mask =
        (kRowTiles == 1)
            ? (((nzp[0] | nzp[1]) != 0u) ? 1u : 0u)
            : (((nzp[0] != 0u) ? 1u : 0u) | ((nzp[1] != 0u) ? 2u : 0u));
    if (p_nz_mask == 0u) return;
    const int32_t v_bk = lane & 3;
    auto apply_one = [&](int32_t g, uint2 vh) {
      pv_2cta_mma_step<kPStride, kRawByteSmem>(o0, p_nz_mask, 0, smem.p, a_row,
                                               g, vh);
      if constexpr (kRowTiles >= 2) {
        pv_2cta_mma_step<kPStride, kRawByteSmem>(o1, p_nz_mask, 1, smem.p,
                                                 a_row, g, vh);
      }
    };
    if constexpr (kBN == 16) {
      const uint2* v_u2 = reinterpret_cast<const uint2*>(smem.kv);
      const int32_t c4 = (warp << 3) | (qp << 1) | ((lane >> 4) & 1);
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        const int32_t tok = (g << 2) | v_bk;
        apply_one(g, v_u2[(tok << 6) | (c4 ^ kv16_f16_sw_c4(tok))]);
      }
    } else if constexpr (kRawByteSmem) {
      const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(smem.kv) +
                              (kDoubleBufKv ? (1 << 11) : 0);
      const int32_t c2 = (warp << 2) | qp;
      const int32_t sub_u32 = (lane >> 4) & 1;
      constexpr int32_t kPvUnroll = (kRowTiles == 1) ? 8 : 2;
#pragma unroll kPvUnroll
      for (int32_t g = 0; g < 8; ++g) {
        const int32_t tok = (g << 2) | v_bk;
        const uint32_t w =
            v_u32[(tok << 6) | ((c2 ^ kv32_i8_sw_u2(tok)) << 1) | sub_u32];
        apply_one(g, kv_byte4_to_half4<kCodec>(w));
      }
    } else {
      const int32_t v_bc = warp * 32 + qp * 8 + ((lane & 16) ? 4 : 0);
      const __half* v_base =
          smem.kv + (v_bk & 2) * 272 + (v_bk & 1) * 260 + v_bc;
#pragma unroll
      for (int32_t g = 0; g < 8; g += 2) {
        apply_one(g, *reinterpret_cast<const uint2*>(v_base + g * 1092));
        apply_one(g + 1,
                  *reinterpret_cast<const uint2*>(v_base + (g + 1) * 1092));
      }
    }
  };

  if constexpr (kDoubleBufKv) {
    // 2-barrier double-buffered raw INT8/FP8 kBN=32 pipeline (kRowTiles=1, 2):
    // Stage 0 holds K, Stage 1 holds V; K_{t+2} overlaps PV_t+QK^T_{t+1} and
    // V_{t+1} overlaps Softmax_t+PV_t+QK^T_{t+1} with ONLY 2 barriers/32 tok!
    if (sp_kv_begin < sp_kv_end) {
      constexpr bool kDeferScales = (kRowTiles == 1);
      Kv2CtaBuf<kCodec, 32> v_buf;
      Kv2CtaBuf<kCodec, 32> nk_buf;
      {
        bool valid0 = false;
        int64_t sh0 = 0;
        resolve_tile_and_meta(sp_kv_begin, 0, kDeferScales, valid0, sh0,
                              !kDeferScales);
        Kv2CtaBuf<kCodec, 32> k0_buf;
        k0_buf.load(k_cache, sh0 << 8, ld_sub, valid0);
        v_buf.load(v_cache, sh0 << 8, ld_sub, valid0);
        if constexpr (kDeferScales) {
          write_scales_deferred(0);
        }
        k0_buf.store_stage(smem.kv, 0, ld_tok, ld_sub);
      }
      __syncthreads();  // Prologue Barrier A

      if (sp_kv_begin + 32 < sp_kv_end) {
        bool valid1 = false;
        int64_t sh1 = 0;
        resolve_tile_and_meta(sp_kv_begin + 32, 1, true, valid1, sh1,
                              !kDeferScales);
        nk_buf.load(k_cache, sh1 << 8, ld_sub, valid1);
        if constexpr (kDeferScales) {
          write_scales_deferred(1);
        }
      }
      run_qkt();
      __syncthreads();  // Prologue Barrier B

      int32_t cur = 0;
      for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += 32) {
        const int32_t next_tile = kv_tile + 32;
        const int32_t nxt = cur ^ 1;

        // Region A: stage V_t -> Stage 1, K_{t+1} -> Stage 0, prefetch V_{t+1},
        //           run Softmax_t (reads scores + meta[cur]).
        v_buf.store_stage(smem.kv, 1, ld_tok, ld_sub);
        if (next_tile < sp_kv_end) {
          nk_buf.store_stage(smem.kv, 0, ld_tok, ld_sub);
          const bool v1_ok = (smem.valid[nxt][ld_tok] != 0u);
          const int64_t v1_sh = smem.next_sh[ld_tok];
          v_buf.load(v_cache, v1_sh << 8, ld_sub, v1_ok);
        }
        run_softmax(kv_tile, cur);
        __syncthreads();  // Barrier #1

        // Region B: prefetch K_{t+2} first, run PV_t (Stage 1), defer scale
        //           loads into dead meta[cur] (RT=1), then run QK^T_{t+1}.
        if (next_tile + 32 < sp_kv_end) {
          bool valid2 = false;
          int64_t sh2 = 0;
          resolve_tile_and_meta(next_tile + 32, cur, true, valid2, sh2,
                                !kDeferScales);
          nk_buf.load(k_cache, sh2 << 8, ld_sub, valid2);
        }
        run_pv(cur);
        if constexpr (kDeferScales) {
          if (next_tile + 32 < sp_kv_end) {
            write_scales_deferred(cur);
          }
        }
        if (next_tile < sp_kv_end) {
          run_qkt();
          __syncthreads();  // Barrier #2
          cur = nxt;
        }
      }
    }
  } else if constexpr (kUseCompactScores) {
    // Unified single-buffer 8-reg 3-CTA/SM pipeline for FP16 kRowTiles=2
    // (kBN=16 swizzled SMEM: 4 barriers/16 tok, regs <= 80, lmem == 0B).
    if (sp_kv_begin < sp_kv_end) {
      Kv2CtaBuf<kCodec, kBN> kv_buf;
      {
        bool valid0 = false;
        int64_t sh0 = 0;
        resolve_tile_and_meta(sp_kv_begin, 0, false, valid0, sh0);
        kv_buf.load(k_cache, sh0 << 8, ld_sub, valid0);
        kv_buf.unpack(smem.kv, ld_tok, ld_sub);
        kv_buf.load(v_cache, sh0 << 8, ld_sub, valid0);
      }
      __syncthreads();

      int32_t cur = 0;
      for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += kBN) {
        const int32_t next_tile = kv_tile + kBN;
        const int32_t nxt = cur ^ 1;
        run_qkt();
        __syncthreads();  // Barrier #1: K_t done, scores ready

        kv_buf.unpack(smem.kv, ld_tok, ld_sub);  // Stage V_t into smem.kv
        if (next_tile < sp_kv_end) {
          bool n_valid = false;
          int64_t n_sh = 0;
          resolve_tile_and_meta(next_tile, nxt, true, n_valid, n_sh);
          kv_buf.load(k_cache, n_sh << 8, ld_sub, n_valid);
        }
        run_softmax(kv_tile, cur);  // Overlaps LDG K_{t+1}
        __syncthreads();  // Barrier #2: V_t, p, meta[nxt], next_sh ready

        run_pv(cur);  // Continues overlapping LDG K_{t+1}
        if (next_tile < sp_kv_end) {
          __syncthreads();  // Barrier #3: V_t read done
          kv_buf.unpack(smem.kv, ld_tok, ld_sub);  // Stage K_{t+1} into smem.kv
          const bool v1_ok = (smem.valid[nxt][ld_tok] != 0u);
          const int64_t v1_sh = smem.next_sh[ld_tok];
          kv_buf.load(v_cache, v1_sh << 8, ld_sub, v1_ok);
          __syncthreads();  // Barrier #4: K_{t+1} ready
          cur = nxt;
        }
      }
    }
  } else {
    // 2-buffer FP16 kRowTiles=1 (kBN=32) pipelined loop (3-stage HBM overlap).
    if (sp_kv_begin < sp_kv_end) {
      Kv2CtaBuf<kCodec, 32> v_buf;
      {
        bool valid_kv = false;
        int64_t sh = 0;
        resolve_tile_and_meta(sp_kv_begin, 0, false, valid_kv, sh);
        Kv2CtaBuf<kCodec, 32> k_buf;
        k_buf.load(k_cache, sh << 8, ld_sub, valid_kv);
        v_buf.load(v_cache, sh << 8, ld_sub, valid_kv);
        k_buf.unpack(smem.kv, ld_tok, ld_sub);
      }
      __syncthreads();

      int32_t cur = 0;
      for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += 32) {
        const int32_t next_tile = kv_tile + 32;
        const int32_t nxt = cur ^ 1;
        Kv2CtaBuf<kCodec, 32> nk_buf;
        if (next_tile < sp_kv_end) {
          bool n_valid = false;
          int64_t n_sh = 0;
          resolve_tile_and_meta(next_tile, nxt, true, n_valid, n_sh);
          nk_buf.load(k_cache, n_sh << 8, ld_sub, n_valid);
        }
        run_qkt();
        __syncthreads();

        v_buf.unpack(smem.kv, ld_tok, ld_sub);
        if (next_tile < sp_kv_end) {
          const bool v1_ok = (smem.valid[nxt][ld_tok] != 0u);
          const int64_t v1_sh = smem.next_sh[ld_tok];
          v_buf.load(v_cache, v1_sh << 8, ld_sub, v1_ok);
        }
        run_softmax(kv_tile, cur);
        __syncthreads();

        run_pv(cur);
        if (next_tile < sp_kv_end) {
          __syncthreads();
          nk_buf.unpack(smem.kv, ld_tok, ld_sub);
          __syncthreads();
          cur = nxt;
        }
      }
    }
  }

  // 7. Epilogue: stage normalized FP16 outputs into dead smem.q, then emit
  //    100% coalesced uint4 stores + natural-log LSE.
  constexpr float kVDiv =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const int32_t d_col = warp * 32 + c0;
  auto store_rt = [&](const MmaTile8x32& o_rt, int32_t rt) {
    const int32_t r_e = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int32_t r_o = r_e + 2;
    const float l_e = smem.row_sum[r_e];
    const float l_o = smem.row_sum[r_o];
    const float inv_e = (l_e > 0.0f) ? (1.0f / (l_e * kVDiv)) : 0.0f;
    const float inv_o = (l_o > 0.0f) ? (1.0f / (l_o * kVDiv)) : 0.0f;
    o_rt.store_half_smem(smem.q, kQStride, r_e, r_o, d_col, inv_e, inv_o);
  };
  store_rt(o0, 0);
  if constexpr (kRowTiles >= 2) {
    store_rt(o1, 1);
  }
  if (num_splits > 1 && tid < kBM) {
    const int64_t qr = smem.q_row[tid];
    if (qr >= 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      const float l = smem.row_sum[tid];
      const float m = smem.row_max[tid];
      partial_lse[qr * num_splits + split_idx] =
          (l > 0.0f) ? ((m + __log2f(l)) * kLn2) : -FLT_MAX;
    }
  }
  __syncthreads();

  for (int32_t idx = tid; idx < kBM * 32; idx += 256) {
    const int32_t r = idx >> 5;
    const int32_t c8 = idx & 31;
    const int64_t qr = smem.q_row[r];
    if (qr >= 0) {
      __half* dst_p =
          (num_splits == 1)
              ? (output + qr * 256 + (c8 << 3))
              : (partial_o + (qr * num_splits + split_idx) * 256 + (c8 << 3));
      uint4 val =
          *reinterpret_cast<const uint4*>(smem.q + r * kQStride + (c8 << 3));
      if (num_splits == 1 && gate != nullptr) {
        const __half* gp = gate + qr * 256 + (c8 << 3);
        uint4 g4;
        if ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) {
          g4 = __ldg(reinterpret_cast<const uint4*>(gp));
        } else {
          const uint16_t* gp16 = reinterpret_cast<const uint16_t*>(gp);
          g4 = make_uint4(
              static_cast<uint32_t>(__ldg(gp16 + 0)) |
                  (static_cast<uint32_t>(__ldg(gp16 + 1)) << 16),
              static_cast<uint32_t>(__ldg(gp16 + 2)) |
                  (static_cast<uint32_t>(__ldg(gp16 + 3)) << 16),
              static_cast<uint32_t>(__ldg(gp16 + 4)) |
                  (static_cast<uint32_t>(__ldg(gp16 + 5)) << 16),
              static_cast<uint32_t>(__ldg(gp16 + 6)) |
                  (static_cast<uint32_t>(__ldg(gp16 + 7)) << 16));
        }
        val = make_uint4(paged_attn_gate_pair_u32(val.x, g4.x),
                         paged_attn_gate_pair_u32(val.y, g4.y),
                         paged_attn_gate_pair_u32(val.z, g4.z),
                         paged_attn_gate_pair_u32(val.w, g4.w));
      }
      if ((reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst_p) = val;
      } else {
        const __half* src_h = reinterpret_cast<const __half*>(&val);
        for (int32_t j = 0; j < 8; ++j) {
          dst_p[j] = src_h[j];
        }
      }
    }
  }
}


// Generic runtime-head_dim fallback for non-256 GQA decode/verify calls
// routed through launch_paged_gqa_decode_2cta (zero lmem, arbitrary head_dim).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void
flash_v100_paged_gqa_decode_generic_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    const __half* __restrict__ gate, int32_t num_seqs,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  extern __shared__ float smem_dyn[];
  float* s_q = smem_dyn;
  float* s_o = smem_dyn + head_dim;
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x), q_head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t seq_len = __ldg(seq_lens + seq), q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t q_pos = (seq_len - q_len) + (tok - q_start);
  const int32_t kv_lo = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
  int32_t kv_hi = is_causal ? min(seq_len, q_pos + 1)
                            : ((sliding_window > 0) ? min(seq_len, q_pos + sliding_window) : seq_len);
  const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);
  const int64_t q_base = (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_q[d] = __half2float(__ldg(q + q_base + d));
    s_o[d] = 0.0f;
  }
  __syncthreads();

  auto load_elem = [](const void* cache, int64_t off, float sc) -> float {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      return __half2float(__ldg(static_cast<const __half*>(cache) + off));
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return static_cast<float>(__ldg(static_cast<const int8_t*>(cache) + off)) * sc;
    } else {
      return fp8_e4m3fn_to_f32(__ldg(static_cast<const uint8_t*>(cache) + off)) * sc;
    }
  };
  const int32_t* seq_bt = block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  float m_val = -FLT_MAX, l_val = 0.0f;
  for (int32_t kv_idx = kv_lo; kv_idx < kv_hi; ++kv_idx) {
    const int32_t logical_blk = kv_idx / block_size, blk_off = kv_idx - logical_blk * block_size;
    const int32_t phys_blk = (logical_blk >= 0 && logical_blk < max_blocks_per_seq)
                                 ? __ldg(seq_bt + logical_blk) : -1;
    if (phys_blk < 0) continue;
    const int64_t slot_h = (static_cast<int64_t>(phys_blk) * block_size + blk_off) * num_kv_heads + kv_head;
    const int64_t base_off = slot_h * head_dim;
    const float k_sc = (kCodec == ONECAT_KV_FP16) ? 1.0f : __ldg(k_scales + slot_h);
    const float v_sc = (kCodec == ONECAT_KV_FP16) ? 1.0f : __ldg(v_scales + slot_h);
    float partial = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      partial = fmaf(s_q[d], load_elem(k_cache, base_off + d, k_sc), partial);
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) s_warp[warp] = partial;
    __syncthreads();
    const float score = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * softmax_scale;
    const float m_new = fmaxf(m_val, score);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;
    for (int32_t d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(p, load_elem(v_cache, base_off + d, v_sc), s_o[d] * alpha);
    }
    __syncthreads();
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __half* out_ptr = output + q_base;
  const __half* gate_ptr = (gate != nullptr) ? (gate + q_base) : nullptr;
  for (int32_t d = tid; d < head_dim; d += 128) {
    float v = s_o[d] * inv_l;
    if (gate_ptr != nullptr) {
      const float g = __half2float(__ldg(gate_ptr + d));
      v *= 1.0f / (1.0f + __expf(-g));
    }
    out_ptr[d] = __float2half_rn(v);
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta_impl(const OnecatPagedAttnDesc* desc,
                                               const __half* gate,
                                               bool& gate_applied,
                                               cudaStream_t cu_stream) {
  if (desc->head_dim != 256) {
    const dim3 ggrid(static_cast<unsigned int>(desc->num_tokens),
                     static_cast<unsigned int>(desc->num_q_heads));
    const size_t smem_bytes =
        static_cast<size_t>(desc->head_dim) * 2u * sizeof(float);
    flash_v100_paged_gqa_decode_generic_kernel<kCodec>
        <<<ggrid, 128, smem_bytes, cu_stream>>>(
            static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
            static_cast<const float*>(desc->k_scales),
            static_cast<const float*>(desc->v_scales), desc->block_table,
            desc->seq_lens, desc->query_start_loc,
            static_cast<__half*>(desc->output), gate, desc->num_seqs,
            desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
            desc->head_dim, desc->block_size, desc->sliding_window,
            desc->softmax_scale, desc->is_causal);
    gate_applied = true;
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_paged_attention(gqa_decode_generic)");
  }

  constexpr int kHeadDim = 256;
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t max_group_queries = desc->max_q_len * gqa_ratio;

  // High-Occupancy 2-CTA / 3-CTA Pipelined D=256 GQA Decode/Verify Path.
  static std::atomic<uint32_t> carveout_2cta_mask{0u};
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((carveout_2cta_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
    cudaFuncSetAttribute(flash_v100_paged_gqa_decode_2cta_kernel<1, kCodec>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(flash_v100_paged_gqa_decode_2cta_kernel<2, kCodec>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      cudaFuncSetAttribute(
          flash_v100_paged_gqa_decode_2cta_kernel<1, kCodec, true>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    carveout_2cta_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }

  const int32_t gqa_bm =
      (max_group_queries <= 8)
          ? 8
          : ((max_group_queries <= 16)
                 ? 16
                 : ((max_group_queries <= 32)
                        ? 32
                        : ((max_group_queries <= 48) ? 48 : 32)));
  const int32_t num_q_tiles = (max_group_queries + gqa_bm - 1) / gqa_bm;
  const int64_t base_ctas = static_cast<int64_t>(desc->num_seqs) *
                            desc->num_kv_heads * num_q_tiles;
  const int64_t base_rows =
      static_cast<int64_t>(desc->num_tokens) * desc->num_q_heads;

  int32_t num_splits = 1;
  __half* partial_o = nullptr;
  float* partial_lse = nullptr;

  if (desc->workspace != nullptr && desc->max_kv_len >= 64) {
    // 1.0 exact GPU wave:
    //   - RT=4 (BM=32) & RT=6 (BM=48) all codecs: 80 CTAs (1 CTA/SM, Q-in-regs).
    //   - RT=1/2 (BM=8/16) INT8/FP8: 160 CTAs (2 CTAs/SM); FP16: 240 CTAs (3 CTAs/SM).
    const int32_t target_ctas =
        (gqa_bm >= 32) ? 80 : ((kCodec == ONECAT_KV_FP16) ? 240 : 160);
    int32_t desired = static_cast<int32_t>(
        (base_ctas > 0 && target_ctas >= base_ctas) ? (target_ctas / base_ctas)
                                                    : 1);
    const int32_t max_by_len = (desc->max_kv_len + 31) / 32;
    if (desired > max_by_len) desired = max_by_len;
    constexpr int32_t max_splits_cap = 240;
    if (desired > max_splits_cap) desired = max_splits_cap;
    if (desired < 1) desired = 1;

    while (desired > 1) {
      const size_t po_bytes =
          (static_cast<size_t>(base_rows) * desired * kHeadDim * sizeof(__half) +
           255u) &
          ~static_cast<size_t>(255u);
      const size_t lse_bytes =
          static_cast<size_t>(base_rows) * desired * sizeof(float);
      if (po_bytes + lse_bytes <= desc->workspace_bytes) {
        num_splits = desired;
        partial_o = static_cast<__half*>(desc->workspace);
        partial_lse = reinterpret_cast<float*>(
            static_cast<uint8_t*>(desc->workspace) + po_bytes);
        break;
      }
      desired /= 2;
    }
  }

  const int32_t block_size_shift = compute_pow2_shift(desc->block_size);
  const dim3 grid(
      static_cast<unsigned int>(desc->num_seqs * desc->num_kv_heads),
      static_cast<unsigned int>(num_q_tiles),
      static_cast<unsigned int>(num_splits));
  OnecatStatus st = ONECAT_OK;
  if (gqa_bm == 48) {
    st = onecat::paged_attn_detail::launch_paged_gqa_decode_2cta_rt6<kCodec>(
        desc, gate, partial_o, partial_lse, grid, block_size_shift, num_splits,
        cu_stream);
  } else if (gqa_bm == 32) {
    st = onecat::paged_attn_detail::launch_paged_gqa_decode_2cta_rt4<kCodec>(
        desc, gate, partial_o, partial_lse, grid, block_size_shift, num_splits,
        cu_stream);
  } else {
    auto launch_rt = [&]<int kRT, bool kFB16 = false>() {
      flash_v100_paged_gqa_decode_2cta_kernel<kRT, kCodec, kFB16>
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
    if (gqa_bm == 8) {
      if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        if (block_size_shift == 4 && desc->sliding_window == 0 &&
            desc->is_causal && desc->num_kv_heads == 1 && desc->max_q_len == 1) {
          launch_rt.template operator()<1, true>();
        } else {
          launch_rt.template operator()<1, false>();
        }
      } else {
        launch_rt.template operator()<1, false>();
      }
    } else {
      launch_rt.template operator()<2, false>();
    }
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_paged_attention(gqa_decode_2cta)");
  }
  if (st != ONECAT_OK) return st;

  gate_applied = true;
  if (num_splits > 1) {
    const unsigned int combine_gz = (base_rows <= 32) ? 8u : 4u;
    return onecat::paged_attn_detail::launch_splitk_combine_fp16(
        partial_o, partial_lse, static_cast<__half*>(desc->output), gate,
        desc->num_tokens, desc->num_q_heads, kHeadDim, num_splits,
        desc->seq_lens, desc->query_start_loc, desc->num_seqs,
        desc->num_kv_heads, desc->sliding_window, desc->is_causal, gqa_bm,
        combine_gz, cu_stream);
  }
  return ONECAT_OK;
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus launch_paged_gqa_decode_2cta(const OnecatPagedAttnDesc* desc,
                                          const __half* gate,
                                          bool& gate_applied,
                                          cudaStream_t cu_stream) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_paged_gqa_decode_2cta_impl<ONECAT_KV_FP16>(
          desc, gate, gate_applied, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_paged_gqa_decode_2cta_impl<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, gate, gate_applied, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_paged_gqa_decode_2cta_impl<ONECAT_KV_FP8_E4M3>(
          desc, gate, gate_applied, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::paged_attn_detail
