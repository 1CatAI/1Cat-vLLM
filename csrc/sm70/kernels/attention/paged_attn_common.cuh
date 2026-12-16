// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Common Flash-V100 Paged Attention Helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "../common/sm70_common.cuh"
#include "tq4_nc_d128.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
  return onecat::sm70::fp8_e4m3fn_to_f32_zero_nan(b);
}

// Binary search seq index s such that query_start_loc[s] <= tok <
// query_start_loc[s+1].
static __device__ __forceinline__ int32_t
find_seq_for_token(int32_t tok, const int32_t* __restrict__ query_start_loc,
                   int32_t num_seqs) {
  if (tok < num_seqs && query_start_loc[tok] == tok &&
      query_start_loc[tok + 1] == tok + 1) {
    return tok;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (query_start_loc[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}


static __device__ __forceinline__ int32_t
flash_v100_2cta_active_splits(int32_t total_kv, int32_t max_splits) {
  if (total_kv <= 0) {
    return 0;
  }
  if (total_kv <= 256) {
    return 1;
  }
  // Empirically optimal V100 SM70 Split-K schedule:
  //   - <= 2.5K (e.g. 1K): 32 tok/split -> 32 splits (1 tile/CTA, 32 SMs).
  //   - 4K..20K (e.g. 4K, 8K, 16K): cap at 64 splits (1 CTA/SM -> zero 2-CTA
  //     SMEM/L1 contention + 2x faster splitk_combine, -81..-108 us/rd!).
  //   - > 20K (64K, 128K): up to max_splits (160 splits = 2 CTAs/SM keeps
  //     INT8 KV dequant+HMMA compute-saturated at 84.7 us/layer @ 64K!).
  int32_t want;
  if (total_kv <= 2560) {
    want = (total_kv + 31) / 32;
  } else if (total_kv <= 20480) {
    want = (total_kv + 63) / 64;
    if (want > 64) {
      want = 64;
    }
  } else {
    want = (total_kv + 63) / 64;
  }
  return (want < max_splits) ? want : max_splits;
}

static __device__ __forceinline__ float paged_attn_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ __half paged_attn_apply_gate_f32(float val,
                                                            __half g_h) {
  const float xf = __half2float(__float2half_rn(val));
  const float gf = __half2float(g_h);
  return __float2half_rn(xf * paged_attn_sigmoid_f32(gf));
}

static __device__ __forceinline__ uint32_t paged_attn_gate_pair_u32(uint32_t xb,
                                                             uint32_t gb) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  const half2 o = __floats2half2_rn(xf.x * paged_attn_sigmoid_f32(gf.x),
                                    xf.y * paged_attn_sigmoid_f32(gf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}


// ============================================================================
// Fast Prefill Path (max_q_len > 8): Volta SM70 HMMA884 Flash-V100 Prefill
// Uses native Volta Tensor Cores (mma.sync.aligned.m8n8k4) for BOTH S = Q @ K^T
// and O += P @ V across D = 64, 128, 256 and FP16 / INT8 (#1740) / FP8 KV.
// Tile: BM = 64, BN = 32, 8 warps (256 threads), D_chunk = min(D, 128).
// Static SMEM <= 45.6 KiB (<= 48 KiB), explicit scalar regs -> lmem == 0!
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void mma_m8n8k4_rc(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m8n8k4_rr(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void mma_m8n8k4_rc(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
static __device__ __forceinline__ void mma_m8n8k4_rr(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
#endif

static __device__ __forceinline__ float fast_exp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

// Proven SOTA SM70 branchless INT8x2 -> FP16x2 * 2^-7 (bit-exact in [-1, 1],
// absorbed from flashnext_prefill_sm70.cu). Caller folds * 128.0f into scale.
static __device__ __forceinline__ uint32_t int8x2_to_half2_div128(uint32_t word,
                                                           uint32_t sel) {
  const uint32_t biased = __byte_perm(word, 0x64646464u, sel) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;
  const uint32_t scale_bits = 0x20002000u;  // exact FP16 2^-7 = 1/128
  const half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&biased),
                                   *reinterpret_cast<const half2*>(&bias_bits)),
                           *reinterpret_cast<const half2*>(&scale_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Exact 3-instruction SM70 branchless INT8x2 -> FP16x2 in [-128, 127].
// Eliminates the /128 HMUL2 from inner KV unpack loops; K applies k_scale
// directly in FP32 and V scales P by v_scale*128 with /128 in the epilogue.
static __device__ __forceinline__ uint32_t int8x2_to_half2_exact(uint32_t word,
                                                          uint32_t sel) {
  const uint32_t biased = __byte_perm(word, 0x64646464u, sel) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ void kv_pos_to_block_off(
    int32_t kv_pos, int32_t block_size, int32_t block_size_shift,
    int32_t& logical_block, int32_t& block_off) {
  if (block_size_shift >= 0) {
    logical_block = kv_pos >> block_size_shift;
    block_off = kv_pos & (block_size - 1);
  } else {
    logical_block = kv_pos / block_size;
    block_off = kv_pos - logical_block * block_size;
  }
}

static __host__ __forceinline__ int32_t compute_pow2_shift(int32_t val) {
  if (val <= 0 || (val & (val - 1)) != 0) {
    return -1;
  }
  int32_t s = 0;
  while ((val >> s) > 1) {
    ++s;
  }
  return s;
}

// Proven SOTA SM70 branchless E4M3FNx2 -> FP16x2 / 256.0 (NaN-safe, absorbed
// from flashnext_prefill_sm70.cu). Caller folds * 256.0f into scale.
static __device__ __forceinline__ uint32_t e4m3x2_to_half2_div256(uint32_t word,
                                                           uint32_t sel) {
  uint32_t x = __byte_perm(word, 0u, sel);
  if ((x & 0x0000007Fu) == 0x0000007Fu) x &= 0xFFFF0000u;
  if ((x & 0x007F0000u) == 0x007F0000u) x &= 0x0000FFFFu;
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}

// 4-half (8-byte) XOR swizzle: zero bank conflicts for uint2/uint4 writes,
// QK row.col K reads, and PV row.row V reads across D_chunk in {64, 128, 256}.
static __device__ __forceinline__ int32_t swizzle_c4(int32_t row, int32_t c4) {
  const int32_t m =
      (row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) | ((row & 16) >> 2);
  return c4 ^ m;
}

static __device__ __forceinline__ float row_reduce_max_8(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
  return val;
}

static __device__ __forceinline__ float row_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
  return val;
}

struct MmaTile8x32 {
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

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void scale_rows(float a_even, float a_odd) {
    v0 *= a_even;
    v1 *= a_even;
    v4 *= a_even;
    v5 *= a_even;
    v2 *= a_odd;
    v3 *= a_odd;
    v6 *= a_odd;
    v7 *= a_odd;
  }

  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t stride,
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t col_base,
                                                  float inv_l_e,
                                                  float inv_l_o) const {
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 0) =
        __floats2half2_rn(v0 * inv_l_e, v1 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 4) =
        __floats2half2_rn(v4 * inv_l_e, v5 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 0) =
        __floats2half2_rn(v2 * inv_l_o, v3 * inv_l_o);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 4) =
        __floats2half2_rn(v6 * inv_l_o, v7 * inv_l_o);
  }

  __device__ __forceinline__ void store_fp32_global(
      float* dst_e, float* dst_o, bool active_e, bool active_o,
      int32_t col_base, float inv_l_e, float inv_l_o) const {
    if (active_e) {
      *reinterpret_cast<float2*>(dst_e + col_base + 0) =
          make_float2(v0 * inv_l_e, v1 * inv_l_e);
      *reinterpret_cast<float2*>(dst_e + col_base + 4) =
          make_float2(v4 * inv_l_e, v5 * inv_l_e);
    }
    if (active_o) {
      *reinterpret_cast<float2*>(dst_o + col_base + 0) =
          make_float2(v2 * inv_l_o, v3 * inv_l_o);
      *reinterpret_cast<float2*>(dst_o + col_base + 4) =
          make_float2(v6 * inv_l_o, v7 * inv_l_o);
    }
  }
};

template <int kHeadDim>
struct FlashOAccum;

template <>
struct FlashOAccum<64> {
  MmaTile8x32 t0, t1;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 64, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 64, r_e, r_o, 32 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
  }
};

template <>
struct FlashOAccum<128> {
  MmaTile8x32 t0, t1, t2, t3;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 128, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 128, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 128, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 128, r_e, r_o, 96 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
    t2.store_fp32_global(dst_e, dst_o, active_e, active_o, 64 + c0, inv_e,
                         inv_o);
    t3.store_fp32_global(dst_e, dst_o, active_e, active_o, 96 + c0, inv_e,
                         inv_o);
  }
};

template <>
struct FlashOAccum<256> {
  MmaTile8x32 t0, t1, t2, t3, t4, t5, t6, t7;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
    t4.zero();
    t5.zero();
    t6.zero();
    t7.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
    t4.scale_rows(a_e, a_o);
    t5.scale_rows(a_e, a_o);
    t6.scale_rows(a_e, a_o);
    t7.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 256, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 256, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 256, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 256, r_e, r_o, 96 + c0, inv_e, inv_o);
    t4.store_half_smem(dst, 256, r_e, r_o, 128 + c0, inv_e, inv_o);
    t5.store_half_smem(dst, 256, r_e, r_o, 160 + c0, inv_e, inv_o);
    t6.store_half_smem(dst, 256, r_e, r_o, 192 + c0, inv_e, inv_o);
    t7.store_half_smem(dst, 256, r_e, r_o, 224 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
    t2.store_fp32_global(dst_e, dst_o, active_e, active_o, 64 + c0, inv_e,
                         inv_o);
    t3.store_fp32_global(dst_e, dst_o, active_e, active_o, 96 + c0, inv_e,
                         inv_o);
    t4.store_fp32_global(dst_e, dst_o, active_e, active_o, 128 + c0, inv_e,
                         inv_o);
    t5.store_fp32_global(dst_e, dst_o, active_e, active_o, 160 + c0, inv_e,
                         inv_o);
    t6.store_fp32_global(dst_e, dst_o, active_e, active_o, 192 + c0, inv_e,
                         inv_o);
    t7.store_fp32_global(dst_e, dst_o, active_e, active_o, 224 + c0, inv_e,
                         inv_o);
  }
};

template <int kHeadDim, int kDChunk, OnecatKvCodec kCodec, int kThreads = 256,
          bool kBurst4 = true>
static __device__ __forceinline__ void load_kv_chunk_to_smem(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t d_base, int32_t tid) {
  constexpr int32_t kCols8 = kDChunk / 8;
  constexpr int32_t kTotal8 = 32 * kCols8;  // 256 (D=64) or 512 (D>=128)

  // Fast 4-way burst MLP path (kThreads=128, kDChunk=128):
  // Uses __ldg for decode (pairs with zero-reg L2 prefetch!) and 2x2 burst
  // __ldcs for D=256 BM=32 prefill (keeps prefill <=168 regs, stack=0B).
  if constexpr (kThreads == 128 && kDChunk == 128) {
    const int32_t r0 = tid >> 4;  // 0..7
    const int32_t r1 = r0 + 8;    // 8..15
    const int32_t r2 = r0 + 16;   // 16..23
    const int32_t r3 = r0 + 24;   // 24..31
    const int32_t c8 = tid & 15;  // 0..15 (same column across all 4 rows)
    const int32_t col_off = d_base + c8 * 8;

    if constexpr (kCodec == ONECAT_KV_FP16) {
      const __half* base_h = static_cast<const __half*>(cache);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kBurst4) {
        const bool v0 = (s_valid[r0] != 0u);
        const bool v1 = (s_valid[r1] != 0u);
        const bool v2 = (s_valid[r2] != 0u);
        const bool v3 = (s_valid[r3] != 0u);
        const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
        const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
        const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
        const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
        const uint4 raw0 =
            v0 ? __ldg(reinterpret_cast<const uint4*>(base_h + o0)) : z4;
        const uint4 raw1 =
            v1 ? __ldg(reinterpret_cast<const uint4*>(base_h + o1)) : z4;
        const uint4 raw2 =
            v2 ? __ldg(reinterpret_cast<const uint4*>(base_h + o2)) : z4;
        const uint4 raw3 =
            v3 ? __ldg(reinterpret_cast<const uint4*>(base_h + o3)) : z4;
        __half* d0 = s_kv + r0 * 128;
        __half* d1 = s_kv + r1 * 128;
        __half* d2 = s_kv + r2 * 128;
        __half* d3 = s_kv + r3 * 128;
        *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
            make_uint2(raw0.x, raw0.y);
        *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
            make_uint2(raw0.z, raw0.w);
        *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
            make_uint2(raw1.x, raw1.y);
        *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
            make_uint2(raw1.z, raw1.w);
        *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
            make_uint2(raw2.x, raw2.y);
        *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
            make_uint2(raw2.z, raw2.w);
        *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
            make_uint2(raw3.x, raw3.y);
        *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
            make_uint2(raw3.z, raw3.w);
      } else {
        {
          const bool v0 = (s_valid[r0] != 0u);
          const bool v1 = (s_valid[r1] != 0u);
          const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
          const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
          const uint4 raw0 =
              v0 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o0)) : z4;
          const uint4 raw1 =
              v1 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o1)) : z4;
          __half* d0 = s_kv + r0 * 128;
          __half* d1 = s_kv + r1 * 128;
          *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
              make_uint2(raw0.x, raw0.y);
          *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
              make_uint2(raw0.z, raw0.w);
          *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
              make_uint2(raw1.x, raw1.y);
          *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
              make_uint2(raw1.z, raw1.w);
        }
        {
          const bool v2 = (s_valid[r2] != 0u);
          const bool v3 = (s_valid[r3] != 0u);
          const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
          const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
          const uint4 raw2 =
              v2 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o2)) : z4;
          const uint4 raw3 =
              v3 ? __ldcs(reinterpret_cast<const uint4*>(base_h + o3)) : z4;
          __half* d2 = s_kv + r2 * 128;
          __half* d3 = s_kv + r3 * 128;
          *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
              make_uint2(raw2.x, raw2.y);
          *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
              make_uint2(raw2.z, raw2.w);
          *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
              make_uint2(raw3.x, raw3.y);
          *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
              make_uint2(raw3.z, raw3.w);
        }
      }
      return;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
      const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
      const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
      const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
      const int8_t* base_i8 = static_cast<const int8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const uint2 raw0 =
          v0 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_i8 + o0))
                        : __ldcs(reinterpret_cast<const uint2*>(base_i8 + o0)))
             : z2;
      const uint2 raw1 =
          v1 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_i8 + o1))
                        : __ldcs(reinterpret_cast<const uint2*>(base_i8 + o1)))
             : z2;
      const uint2 raw2 =
          v2 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_i8 + o2))
                        : __ldcs(reinterpret_cast<const uint2*>(base_i8 + o2)))
             : z2;
      const uint2 raw3 =
          v3 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_i8 + o3))
                        : __ldcs(reinterpret_cast<const uint2*>(base_i8 + o3)))
             : z2;

      __half* d0 = s_kv + r0 * 128;
      __half* d1 = s_kv + r1 * 128;
      __half* d2 = s_kv + r2 * 128;
      __half* d3 = s_kv + r3 * 128;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
          v0 ? make_uint2(int8x2_to_half2_div128(raw0.x, 0x4140u),
                          int8x2_to_half2_div128(raw0.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
          v0 ? make_uint2(int8x2_to_half2_div128(raw0.y, 0x4140u),
                          int8x2_to_half2_div128(raw0.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
          v1 ? make_uint2(int8x2_to_half2_div128(raw1.x, 0x4140u),
                          int8x2_to_half2_div128(raw1.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
          v1 ? make_uint2(int8x2_to_half2_div128(raw1.y, 0x4140u),
                          int8x2_to_half2_div128(raw1.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
          v2 ? make_uint2(int8x2_to_half2_div128(raw2.x, 0x4140u),
                          int8x2_to_half2_div128(raw2.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
          v2 ? make_uint2(int8x2_to_half2_div128(raw2.y, 0x4140u),
                          int8x2_to_half2_div128(raw2.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
          v3 ? make_uint2(int8x2_to_half2_div128(raw3.x, 0x4140u),
                          int8x2_to_half2_div128(raw3.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
          v3 ? make_uint2(int8x2_to_half2_div128(raw3.y, 0x4140u),
                          int8x2_to_half2_div128(raw3.y, 0x4342u))
             : z2;
      return;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      auto unpack_tq4_4bytes = [&](uint32_t raw, uint2& out_lo, uint2& out_hi) {
        const half2 h01 = __floats2half2_rn(
            onecat::sm70::tq4_d128::kLloydMax4[raw & 0xFu],
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 4) & 0xFu]);
        const half2 h23 = __floats2half2_rn(
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 8) & 0xFu],
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 12) & 0xFu]);
        const half2 h45 = __floats2half2_rn(
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 16) & 0xFu],
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 20) & 0xFu]);
        const half2 h67 = __floats2half2_rn(
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 24) & 0xFu],
            onecat::sm70::tq4_d128::kLloydMax4[(raw >> 28) & 0xFu]);
        out_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
        out_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                            *reinterpret_cast<const uint32_t*>(&h67));
      };
      const int32_t rows[4] = {r0, r1, r2, r3};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t rr = rows[i];
        __half* dst = s_kv + rr * 128;
        if (s_valid[rr] != 0u) {
          const int64_t boff = s_slot_head[rr] * (kHeadDim >> 1) + (col_off >> 1);
          const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(base_u8 + boff));
          uint2 u_lo, u_hi;
          unpack_tq4_4bytes(raw, u_lo, u_hi);
          *reinterpret_cast<uint2*>(dst + swizzle_c4(rr, c8 * 2 + 0) * 4) = u_lo;
          *reinterpret_cast<uint2*>(dst + swizzle_c4(rr, c8 * 2 + 1) * 4) = u_hi;
        } else {
          *reinterpret_cast<uint2*>(dst + swizzle_c4(rr, c8 * 2 + 0) * 4) = z2;
          *reinterpret_cast<uint2*>(dst + swizzle_c4(rr, c8 * 2 + 1) * 4) = z2;
        }
      }
      return;
    } else {
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const int64_t o0 = s_slot_head[r0] * kHeadDim + col_off;
      const int64_t o1 = s_slot_head[r1] * kHeadDim + col_off;
      const int64_t o2 = s_slot_head[r2] * kHeadDim + col_off;
      const int64_t o3 = s_slot_head[r3] * kHeadDim + col_off;
      const uint8_t* base_fp8 = static_cast<const uint8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const uint2 raw0 =
          v0 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_fp8 + o0))
                        : __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o0)))
             : z2;
      const uint2 raw1 =
          v1 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_fp8 + o1))
                        : __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o1)))
             : z2;
      const uint2 raw2 =
          v2 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_fp8 + o2))
                        : __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o2)))
             : z2;
      const uint2 raw3 =
          v3 ? (kBurst4 ? __ldg(reinterpret_cast<const uint2*>(base_fp8 + o3))
                        : __ldcs(reinterpret_cast<const uint2*>(base_fp8 + o3)))
             : z2;

      __half* d0 = s_kv + r0 * 128;
      __half* d1 = s_kv + r1 * 128;
      __half* d2 = s_kv + r2 * 128;
      __half* d3 = s_kv + r3 * 128;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 0) * 4) =
          v0 ? make_uint2(e4m3x2_to_half2_div256(raw0.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw0.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d0 + swizzle_c4(r0, c8 * 2 + 1) * 4) =
          v0 ? make_uint2(e4m3x2_to_half2_div256(raw0.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw0.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 0) * 4) =
          v1 ? make_uint2(e4m3x2_to_half2_div256(raw1.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw1.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d1 + swizzle_c4(r1, c8 * 2 + 1) * 4) =
          v1 ? make_uint2(e4m3x2_to_half2_div256(raw1.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw1.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 0) * 4) =
          v2 ? make_uint2(e4m3x2_to_half2_div256(raw2.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw2.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d2 + swizzle_c4(r2, c8 * 2 + 1) * 4) =
          v2 ? make_uint2(e4m3x2_to_half2_div256(raw2.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw2.y, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 0) * 4) =
          v3 ? make_uint2(e4m3x2_to_half2_div256(raw3.x, 0x4140u),
                          e4m3x2_to_half2_div256(raw3.x, 0x4342u))
             : z2;
      *reinterpret_cast<uint2*>(d3 + swizzle_c4(r3, c8 * 2 + 1) * 4) =
          v3 ? make_uint2(e4m3x2_to_half2_div256(raw3.y, 0x4140u),
                          e4m3x2_to_half2_div256(raw3.y, 0x4342u))
             : z2;
    }
  } else {
#pragma unroll
    for (int32_t g = tid; g < kTotal8; g += kThreads) {
      const int32_t row = g / kCols8;
      const int32_t c8 = g - row * kCols8;
      uint2 u_lo = make_uint2(0u, 0u);
      uint2 u_hi = make_uint2(0u, 0u);
      if (s_valid[row] != 0u) {
        const int64_t elem_off = s_slot_head[row] * kHeadDim + d_base + c8 * 8;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          const __half* ptr = static_cast<const __half*>(cache) + elem_off;
          if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
            u_lo = make_uint2(raw.x, raw.y);
            u_hi = make_uint2(raw.z, raw.w);
          } else {
            const half2 h01 = __halves2half2(__ldg(ptr + 0), __ldg(ptr + 1));
            const half2 h23 = __halves2half2(__ldg(ptr + 2), __ldg(ptr + 3));
            const half2 h45 = __halves2half2(__ldg(ptr + 4), __ldg(ptr + 5));
            const half2 h67 = __halves2half2(__ldg(ptr + 6), __ldg(ptr + 7));
            u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
            u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                              *reinterpret_cast<const uint32_t*>(&h67));
          }
        } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
          const int8_t* ptr = static_cast<const int8_t*>(cache) + elem_off;
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
          u_lo = make_uint2(int8x2_to_half2_div128(raw.x, 0x4140u),
                            int8x2_to_half2_div128(raw.x, 0x4342u));
          u_hi = make_uint2(int8x2_to_half2_div128(raw.y, 0x4140u),
                            int8x2_to_half2_div128(raw.y, 0x4342u));
        } else {
          const uint8_t* ptr = static_cast<const uint8_t*>(cache) + elem_off;
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
          u_lo = make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                            e4m3x2_to_half2_div256(raw.x, 0x4342u));
          u_hi = make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                            e4m3x2_to_half2_div256(raw.y, 0x4342u));
        }
      }
      __half* row_dst = s_kv + row * kDChunk;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 0) * 4) =
          u_lo;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 1) * 4) =
          u_hi;
    }
  }
}

static __device__ __forceinline__ void attn_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__)
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
  (void)ptr;
#endif
}

template <int kHeadDim, int kDChunk>
static __device__ __forceinline__ void qk_accumulate_chunk(
    MmaTile8x32& s_acc, const __half* __restrict__ s_q,
    const __half* __restrict__ s_kv, int32_t q_row, int32_t k_row,
    int32_t d_chunk_c4_base) {
  constexpr int32_t kC4Steps = kDChunk / 4;
  const __half* q_row_ptr = s_q + q_row * kHeadDim;
  const __half* k_row_ptr = s_kv + k_row * kDChunk;
  const int32_t qm = swizzle_c4(q_row, 0);
  const int32_t km = swizzle_c4(k_row, 0);
#pragma unroll 4
  for (int32_t dc4 = 0; dc4 < kC4Steps; ++dc4) {
    const uint2 qa = *reinterpret_cast<const uint2*>(
        q_row_ptr + ((d_chunk_c4_base + dc4) ^ qm) * 4);
    const uint2 kb =
        *reinterpret_cast<const uint2*>(k_row_ptr + (dc4 ^ km) * 4);
    s_acc.mma_rc(qa.x, qa.y, kb.x, kb.y);
  }
}

// Dual-accumulator QK^T HMMA884 inner loop: interleaves even & odd K-slices
// across two independent accumulators to break Volta's 8-cycle HMMA RAW stall.
template <int kHeadDim, int kDChunk>
static __device__ __forceinline__ void qk_accumulate_chunk_dual(
    MmaTile8x32& s_acc, const __half* __restrict__ s_q,
    const __half* __restrict__ s_kv, int32_t q_row, int32_t k_row,
    int32_t d_chunk_c4_base) {
  constexpr int32_t kC4Steps = kDChunk / 4;
  const __half* q_row_ptr = s_q + q_row * kHeadDim;
  const __half* k_row_ptr = s_kv + k_row * kDChunk;
  MmaTile8x32 s_odd;
  s_odd.zero();
#pragma unroll
  for (int32_t dc4 = 0; dc4 < kC4Steps; dc4 += 2) {
    const uint2 qa0 = *reinterpret_cast<const uint2*>(
        q_row_ptr + swizzle_c4(q_row, d_chunk_c4_base + dc4) * 4);
    const uint2 kb0 =
        *reinterpret_cast<const uint2*>(k_row_ptr + swizzle_c4(k_row, dc4) * 4);
    const uint2 qa1 = *reinterpret_cast<const uint2*>(
        q_row_ptr + swizzle_c4(q_row, d_chunk_c4_base + dc4 + 1) * 4);
    const uint2 kb1 = *reinterpret_cast<const uint2*>(
        k_row_ptr + swizzle_c4(k_row, dc4 + 1) * 4);
    s_acc.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
    s_odd.mma_rc(qa1.x, qa1.y, kb1.x, kb1.y);
  }
  s_acc.v0 += s_odd.v0;
  s_acc.v1 += s_odd.v1;
  s_acc.v2 += s_odd.v2;
  s_acc.v3 += s_odd.v3;
  s_acc.v4 += s_odd.v4;
  s_acc.v5 += s_odd.v5;
  s_acc.v6 += s_odd.v6;
  s_acc.v7 += s_odd.v7;
}

static __device__ __forceinline__ void pv_accumulate_2tiles(
    MmaTile8x32& t0, MmaTile8x32& t1, const __half* __restrict__ s_p_row,
    const __half* __restrict__ s_kv, int32_t base_c4, int32_t v_k_sub) {
#pragma unroll
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 64;
    const uint2 vb0 = *reinterpret_cast<const uint2*>(
        v_ptr + swizzle_c4(v_row, 0 + base_c4) * 4);
    const uint2 vb1 = *reinterpret_cast<const uint2*>(
        v_ptr + swizzle_c4(v_row, 8 + base_c4) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
  }
}

static __device__ __forceinline__ void pv_accumulate_4tiles(
    MmaTile8x32& t0, MmaTile8x32& t1, MmaTile8x32& t2, MmaTile8x32& t3,
    const __half* __restrict__ s_p_row, const __half* __restrict__ s_kv,
    int32_t base_c4, int32_t v_k_sub) {
#pragma unroll 2
  for (int32_t kt = 0; kt < 32; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(s_p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 128;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_ptr + ((16 + base_c4) ^ vm) * 4);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_ptr + ((24 + base_c4) ^ vm) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  }
}


namespace onecat::paged_attn_detail {

OnecatStatus launch_splitk_combine_fp16(
    const __half* partial_o, const float* partial_lse, __half* output,
    const __half* gate, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t num_splits, const int32_t* seq_lens,
    const int32_t* query_start_loc, int32_t num_seqs, int32_t num_kv_heads,
    int32_t sliding_window, bool is_causal, int32_t gqa_bm, unsigned int grid_z,
    cudaStream_t cu_stream);

OnecatStatus launch_paged_gqa_decode_2cta(const OnecatPagedAttnDesc* desc,
                                          const __half* gate,
                                          bool& gate_applied,
                                          cudaStream_t cu_stream);

OnecatStatus launch_paged_gqa_decode(const OnecatPagedAttnDesc* desc,
                                     const __half* gate, bool& gate_applied,
                                     cudaStream_t cu_stream);

OnecatStatus try_launch_paged_prefill_d256(OnecatSession sess,
                                           const OnecatPagedAttnDesc* desc,
                                           int cur_dev, cudaStream_t cu_stream,
                                           bool& handled);

OnecatStatus launch_paged_prefill(const OnecatPagedAttnDesc* desc, int cur_dev,
                                  cudaStream_t cu_stream);

}  // namespace onecat::paged_attn_detail
