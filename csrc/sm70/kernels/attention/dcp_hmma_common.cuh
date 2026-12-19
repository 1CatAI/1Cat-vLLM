// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared Volta SM70 DCP Helpers, HMMA884 D=256 SMEM/Loader
// & Split-K Reduction Kernel (Dense + Sparse Union-Page).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0B.
#pragma once

#include "paged_attn_common.cuh"
#include "tq4_nc_common.cuh"

#include <atomic>
#include <type_traits>

namespace onecat::dcp_detail {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

constexpr float kDcpLog2E = 1.44269504088896340736f;
constexpr float kDcpLn2 = 0.69314718055994530942f;

__host__ __device__ __forceinline__ int32_t dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

__device__ __forceinline__ int32_t dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (vb == virtual_dummy_block) return phys_dummy_block;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

// Explicit scalar register vectors so NVCC never allocates dynamic-indexed local memory (lmem == 0).
template <int kElems>
struct DcpRegVec;

template <>
struct DcpRegVec<2> {
  float v0, v1;
  __device__ __forceinline__ void zero() { v0 = 0.0f; v1 = 0.0f; }
  __device__ __forceinline__ void scale(float s) { v0 *= s; v1 *= s; }
  __device__ __forceinline__ void load_half(const __half* p) {
    const half2 h = *reinterpret_cast<const half2*>(p);
    v0 = __low2float(h); v1 = __high2float(h);
  }
  __device__ __forceinline__ float dot(const DcpRegVec<2>& o) const {
    return fmaf(v0, o.v0, v1 * o.v1);
  }
  __device__ __forceinline__ void fma_into(float a, const DcpRegVec<2>& v) {
    v0 = fmaf(a, v.v0, v0); v1 = fmaf(a, v.v1, v1);
  }
  __device__ __forceinline__ void store_half(__half* p, float inv) const {
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(v0 * inv, v1 * inv);
  }
  __device__ __forceinline__ void store_fp32(float* p, float inv) const {
    p[0] = v0 * inv; p[1] = v1 * inv;
  }
};

template <>
struct DcpRegVec<4> {
  float v0, v1, v2, v3;
  __device__ __forceinline__ void zero() { v0 = v1 = v2 = v3 = 0.0f; }
  __device__ __forceinline__ void scale(float s) { v0 *= s; v1 *= s; v2 *= s; v3 *= s; }
  __device__ __forceinline__ void load_half(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
    v0 = __low2float(h0); v1 = __high2float(h0);
    v2 = __low2float(h1); v3 = __high2float(h1);
  }
  __device__ __forceinline__ float dot(const DcpRegVec<4>& o) const {
    return fmaf(v0, o.v0, fmaf(v1, o.v1, fmaf(v2, o.v2, v3 * o.v3)));
  }
  __device__ __forceinline__ void fma_into(float a, const DcpRegVec<4>& v) {
    v0 = fmaf(a, v.v0, v0); v1 = fmaf(a, v.v1, v1);
    v2 = fmaf(a, v.v2, v2); v3 = fmaf(a, v.v3, v3);
  }
  __device__ __forceinline__ void store_half(__half* p, float inv) const {
    const half2 h0 = __floats2half2_rn(v0 * inv, v1 * inv);
    const half2 h1 = __floats2half2_rn(v2 * inv, v3 * inv);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = u;
  }
  __device__ __forceinline__ void store_fp32(float* p, float inv) const {
    *reinterpret_cast<float4*>(p) = make_float4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
  }
};

template <>
struct DcpRegVec<8> {
  DcpRegVec<4> lo, hi;
  __device__ __forceinline__ void zero() { lo.zero(); hi.zero(); }
  __device__ __forceinline__ void scale(float s) { lo.scale(s); hi.scale(s); }
  __device__ __forceinline__ void load_half(const __half* p) {
    lo.load_half(p); hi.load_half(p + 4);
  }
  __device__ __forceinline__ float dot(const DcpRegVec<8>& o) const {
    return lo.dot(o.lo) + hi.dot(o.hi);
  }
  __device__ __forceinline__ void fma_into(float a, const DcpRegVec<8>& v) {
    lo.fma_into(a, v.lo); hi.fma_into(a, v.hi);
  }
  __device__ __forceinline__ void store_half(__half* p, float inv) const {
    lo.store_half(p, inv); hi.store_half(p + 4, inv);
  }
  __device__ __forceinline__ void store_fp32(float* p, float inv) const {
    lo.store_fp32(p, inv); hi.store_fp32(p + 4, inv);
  }
};

struct __align__(16) DcpHmmaD256Smem {
  __half s_q[64][256];      // 32,768 B (swizzle_c4)
  __half s_kv[32][256];     // 16,384 B (swizzle_c4, reused for K then V)
  __half s_p[64][36];       //  4,608 B (stride 36 = 0 bank conflicts for LDS.64)
  int64_t s_slot_head[32];  //    256 B
  int32_t s_kv_pos[32];     //    128 B (virtual kv_pos per compacted slot)
  float s_ks[32];           //    128 B
  float s_vs[32];           //    128 B
  int32_t s_q_lo[64];       //    256 B
  int32_t s_q_hi[64];       //    256 B
  uint8_t s_row_tok_bit[64];//     64 B (1u << qi_local for sparse union mask)
  uint8_t s_valid[32];      //     32 B
  uint8_t s_blk_msk[2];     //      2 B (union token mask for the 2 KV blocks)
  int32_t s_blk_lp[2];      //      8 B
  int32_t s_blk_pb[2];      //      8 B
  int32_t s_lp_cursor;      //      4 B
};  // Total <= 55.1 KiB (fits 64 KiB opt-in dynamic SMEM on SM70)

static_assert(sizeof(DcpHmmaD256Smem) <= 65536,
              "DcpHmmaD256Smem must fit in 64 KiB SM70 dynamic SMEM");

// 512-thread (16 warps/SM) BM=128 BN=32 SMEM for sparse union prefill (<= 96 KiB).
template <int32_t kBM>
struct __align__(16) DcpSparsePrefillSmem {
  using MaskT = typename std::conditional<(kBM == 128), uint16_t, uint8_t>::type;
  __half s_q[kBM][256];       // 65,536 B (BM=128) or 32,768 B (BM=64)
  __half s_kv[32][256];       // 16,384 B (swizzle_c4, reused for K then V)
  __half s_p[kBM][36];        //  9,216 B (BM=128) or  4,608 B (BM=64)
  int64_t s_slot_head[2][32]; //    512 B (double-buffered for L2 prefetch)
  int32_t s_kv_pos[2][32];    //    256 B
  float s_ks[2][32];          //    256 B
  float s_vs[2][32];          //    256 B
  int32_t s_q_hi[kBM];        //    512 B or 256 B
  MaskT s_row_tok_bit[kBM];   //    256 B or  64 B
  MaskT s_blk_msk[2][2];      //      8 B or   4 B
  uint8_t s_valid[2][32];     //     64 B
};

using DcpHmmaD256Bm128Smem = DcpSparsePrefillSmem<128>;
using DcpHmmaD256Bm64Smem = DcpSparsePrefillSmem<64>;

static_assert(sizeof(DcpHmmaD256Bm128Smem) <= 98304u,
              "DcpHmmaD256Bm128Smem must fit in 96 KiB SM70 dynamic SMEM");
static_assert(sizeof(DcpHmmaD256Bm64Smem) <= 65536u,
              "DcpHmmaD256Bm64Smem must fit in 64 KiB SM70 dynamic SMEM");

// Shared HMMA884 Q/K/V/O staging and inner-loop primitives (lmem == 0B).
template <int32_t kBM, int32_t kThreads>
__device__ __forceinline__ void dcp_stage_q_swizzled(
    __half (* __restrict__ s_q)[256], const __half* __restrict__ q,
    const int64_t* __restrict__ s_q_row_tmp, int32_t tid) {
#pragma unroll 1
  for (int32_t g = tid; g < kBM * 32; g += kThreads) {
    const int32_t r = g >> 5;
    const int32_t c8 = g & 31;
    const int64_t qr = s_q_row_tmp[r];
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (qr >= 0) {
      const uint4 raw =
          __ldg(reinterpret_cast<const uint4*>(q + (qr << 8) + (c8 << 3)));
      u_lo = make_uint2(raw.x, raw.y);
      u_hi = make_uint2(raw.z, raw.w);
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, (c8 << 1) + 0) << 2]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, (c8 << 1) + 1) << 2]) = u_hi;
  }
}

template <int32_t kBM, int32_t kThreads>
__device__ __forceinline__ void dcp_store_out_smem_to_global(
    uint8_t* __restrict__ out_local, int64_t out_stride_bytes,
    const __half (* __restrict__ s_q)[256], const int32_t* __restrict__ s_sub_r,
    const int64_t* __restrict__ s_row_in_sub, int32_t tid) {
#pragma unroll 1
  for (int32_t g = tid; g < kBM * 32; g += kThreads) {
    const int32_t r = g >> 5;
    const int32_t c8 = g & 31;
    const int32_t sr = s_sub_r[r];
    if (sr >= 0) {
      __half* dst = reinterpret_cast<__half*>(out_local + sr * out_stride_bytes) +
                    (s_row_in_sub[r] << 8) + (c8 << 3);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&s_q[r][c8 << 3]);
    }
  }
}

__device__ __forceinline__ void dcp_qk_accumulate_d256(
    MmaTile8x32& s_lo, const __half* __restrict__ q_ptr,
    const __half* __restrict__ k0_ptr, int32_t qm, int32_t km0) {
  MmaTile8x32 s_odd;
  s_odd.zero();
#pragma unroll 1
  for (int32_t dc4 = 0; dc4 < 64; dc4 += 2) {
    const uint2 qa0 = *reinterpret_cast<const uint2*>(q_ptr + ((dc4 ^ qm) << 2));
    const uint2 kb0 = *reinterpret_cast<const uint2*>(k0_ptr + ((dc4 ^ km0) << 2));
    s_lo.mma_rc(qa0.x, qa0.y, kb0.x, kb0.y);
    const uint2 qa1 = *reinterpret_cast<const uint2*>(q_ptr + (((dc4 + 1) ^ qm) << 2));
    const uint2 kb1 = *reinterpret_cast<const uint2*>(k0_ptr + (((dc4 + 1) ^ km0) << 2));
    s_odd.mma_rc(qa1.x, qa1.y, kb1.x, kb1.y);
  }
  s_lo.v0 += s_odd.v0;
  s_lo.v1 += s_odd.v1;
  s_lo.v2 += s_odd.v2;
  s_lo.v3 += s_odd.v3;
  s_lo.v4 += s_odd.v4;
  s_lo.v5 += s_odd.v5;
  s_lo.v6 += s_odd.v6;
  s_lo.v7 += s_odd.v7;
}

template <int32_t kBN>
__device__ __forceinline__ void dcp_pv_accumulate_d256(
    FlashOAccum<256>& o_acc, const __half* __restrict__ p_row,
    const __half (* __restrict__ s_kv)[256], int32_t v_k_sub,
    int32_t pv_base_c4) {
#pragma unroll 1
  for (int32_t kt = 0; kt < kBN; kt += 4) {
    const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kt);
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = &s_kv[v_row][0];
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 = *reinterpret_cast<const uint2*>(v_ptr + (((0 + pv_base_c4) ^ vm) << 2));
    const uint2 vb1 = *reinterpret_cast<const uint2*>(v_ptr + (((8 + pv_base_c4) ^ vm) << 2));
    o_acc.t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    o_acc.t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    const uint2 vb2 = *reinterpret_cast<const uint2*>(v_ptr + (((16 + pv_base_c4) ^ vm) << 2));
    const uint2 vb3 = *reinterpret_cast<const uint2*>(v_ptr + (((24 + pv_base_c4) ^ vm) << 2));
    o_acc.t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    o_acc.t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
    const uint2 vb4 = *reinterpret_cast<const uint2*>(v_ptr + (((32 + pv_base_c4) ^ vm) << 2));
    const uint2 vb5 = *reinterpret_cast<const uint2*>(v_ptr + (((40 + pv_base_c4) ^ vm) << 2));
    o_acc.t4.mma_rr(pa.x, pa.y, vb4.x, vb4.y);
    o_acc.t5.mma_rr(pa.x, pa.y, vb5.x, vb5.y);
    const uint2 vb6 = *reinterpret_cast<const uint2*>(v_ptr + (((48 + pv_base_c4) ^ vm) << 2));
    const uint2 vb7 = *reinterpret_cast<const uint2*>(v_ptr + (((56 + pv_base_c4) ^ vm) << 2));
    o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
    o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);
  }
}

// 256-thread 2-CTA/SM (16 warps/SM) BM=64 BN=16 SMEM for sparse Split-K decode (<= 48 KiB).
struct __align__(16) DcpHmmaD256Bn16Smem {
  __half s_q[64][256];         // 32,768 B (swizzle_c4)
  __half s_kv[16][256];        //  8,192 B (swizzle_c4, 1 page = 16 KV tokens)
  __half s_p[64][20];          //  2,560 B (stride 20 = 0 bank conflicts for LDS.64)
  int64_t s_slot_head[2][16];  //    256 B (double-buffered for L2 prefetch)
  int32_t s_kv_pos[2][16];     //    128 B
  float s_ks[2][16];           //    128 B
  float s_vs[2][16];           //    128 B
  int32_t s_q_hi[64];          //    256 B
  uint8_t s_row_tok_bit[64];   //     64 B
  uint8_t s_valid[2][16];      //     32 B
  uint8_t s_blk_msk[2];        //      2 B
};  // Total <= 44.6 KiB (<= 48 KiB -> 2 CTAs/SM at 96 KiB SMEM carveout on SM70)

static_assert(sizeof(DcpHmmaD256Bn16Smem) <= 49152u,
              "DcpHmmaD256Bn16Smem must fit in 48 KiB for 2 CTAs/SM on SM70");

// 512-thread (16 warps/SM) Split-D 2x128 BM=64 BN=64 (4 pages/tile) SMEM for
// sparse union prefill (<= 96 KiB dynamic SMEM on SM70).
struct __align__(16) DcpSparsePrefillD256Bm64Bn64Smem {
  __half s_q[64][264];         // 33,792 B (16B aligned, 0-conflict LDS.128)
  __half s_kv[64][256];        // 32,768 B (swizzle_c4, 4 pages = 64 KV tokens)
  float s_lo[64][68];          // 17,408 B (16B aligned, ping-pong QK exchange)
  __half s_p[64][72];          //  9,216 B (16B aligned, 0-conflict LDS.128)
  int64_t s_slot_head[2][64];  //  1,024 B (double-buffered meta)
  int32_t s_kv_pos[2][64];     //    512 B
  float s_ks[2][64];           //    512 B
  float s_vs[2][64];           //    512 B
  int32_t s_q_hi[64];          //    256 B
  float s_alpha[64];           //    256 B
  uint8_t s_row_tok_bit[64];   //     64 B
  uint8_t s_valid[2][64];      //    128 B
  uint8_t s_blk_msk[2][4];     //      8 B
};  // Total = 96,456 B <= 98,304 B (96 KiB opt-in SM70 SMEM)

static_assert(sizeof(DcpSparsePrefillD256Bm64Bn64Smem) <= 98304u,
              "DcpSparsePrefillD256Bm64Bn64Smem must fit in 96 KiB SM70 SMEM");

__device__ __forceinline__ uint32_t dcp_biased_u8x2_to_half2(uint32_t w_biased,
                                                             uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t dcp_pick_u4_word(uint4 raw, int32_t idx) {
  const uint32_t lo = (idx & 1) ? raw.y : raw.x;
  const uint32_t hi = (idx & 1) ? raw.w : raw.z;
  return (idx & 2) ? hi : lo;
}

// Register-pipelined 64x256 KV tile loader for 512t Split-D sparse prefill.
// Overlaps global loads with QK^T and PV HMMA, zero bank conflicts on STS.64.
template <OnecatKvCodec kCodec>
struct DcpKvPrefillBuf {
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const uint8_t* base = static_cast<const uint8_t*>(cache);
    const int32_t row0 = (wid << 1) | (lane >> 4), row1 = row0 + 32;
    const int32_t col = (lane & 15) << 4;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    r0 = s_valid[row0]
             ? __ldg(reinterpret_cast<const uint4*>(
                   base + (s_slot_head[row0] << 8) + col))
             : z4;
    r1 = s_valid[row1]
             ? __ldg(reinterpret_cast<const uint4*>(
                   base + (s_slot_head[row1] << 8) + col))
             : z4;
  }

  static __device__ __forceinline__ uint2 unpack_word(uint32_t w) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return make_uint2(dcp_biased_u8x2_to_half2(w, 0x4140u),
                        dcp_biased_u8x2_to_half2(w, 0x4342u));
    } else {
      return make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                        e4m3x2_to_half2_div256(w, 0x4342u));
    }
  }

  static __device__ __forceinline__ void unpack_store_row(
      __half* __restrict__ s_kv, int32_t row, uint4 raw, int32_t c4_base,
      int32_t j0) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      raw.x ^= 0x80808080u;
      raw.y ^= 0x80808080u;
      raw.z ^= 0x80808080u;
      raw.w ^= 0x80808080u;
    }
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t kj = j0 ^ j;
      *reinterpret_cast<uint2*>(dst + (((c4_base | kj) ^ m) << 2)) =
          unpack_word(dcp_pick_u4_word(raw, kj));
    }
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid,
                                                 int32_t lane) const {
    const int32_t row0 = (wid << 1) | (lane >> 4), c16 = lane & 15;
    const int32_t c4_base = c16 << 2, j0 = (c16 >> 2) & 3;
    unpack_store_row(s_kv, row0, r0, c4_base, j0);
    unpack_store_row(s_kv, row0 + 32, r1, c4_base, j0);
  }
};

template <>
struct DcpKvPrefillBuf<ONECAT_KV_FP16> {
  uint4 r0, r1, r2, r3;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const __half* base = static_cast<const __half*>(cache);
    const int32_t col = lane << 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto ld = [&](int32_t r) -> uint4 {
      return s_valid[r] ? __ldg(reinterpret_cast<const uint4*>(
                              base + (s_slot_head[r] << 8) + col))
                        : z4;
    };
    r0 = ld(wid + 0);
    r1 = ld(wid + 16);
    r2 = ld(wid + 32);
    r3 = ld(wid + 48);
  }

  static __device__ __forceinline__ void store_row(__half* __restrict__ s_kv,
                                                   int32_t row, uint4 raw,
                                                   int32_t flip, int32_t c4_a,
                                                   int32_t c4_b) {
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
    *reinterpret_cast<uint2*>(dst + ((c4_a ^ m) << 2)) =
        flip ? make_uint2(raw.z, raw.w) : make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(dst + ((c4_b ^ m) << 2)) =
        flip ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid,
                                                 int32_t lane) const {
    const int32_t flip = (lane >> 3) & 1, c4_a = (lane << 1) | flip,
                  c4_b = c4_a ^ 1;
    store_row(s_kv, wid + 0, r0, flip, c4_a, c4_b);
    store_row(s_kv, wid + 16, r1, flip, c4_a, c4_b);
    store_row(s_kv, wid + 32, r2, flip, c4_a, c4_b);
    store_row(s_kv, wid + 48, r3, flip, c4_a, c4_b);
  }
};

template <>
struct DcpKvPrefillBuf<ONECAT_KV_TQ4_NC> {
  uint2 r0, r1;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const uint8_t* base = static_cast<const uint8_t*>(cache);
    const int32_t row0 = (wid << 1) | (lane >> 4), row1 = row0 + 32;
    const int32_t col = (lane & 15) << 3;
    const uint2 z2 = make_uint2(0u, 0u);
    r0 = s_valid[row0]
             ? __ldg(reinterpret_cast<const uint2*>(
                   base + (s_slot_head[row0] << 7) + col))
             : z2;
    r1 = s_valid[row1]
             ? __ldg(reinterpret_cast<const uint2*>(
                   base + (s_slot_head[row1] << 7) + col))
             : z2;
  }

  static __device__ __forceinline__ void unpack_store_row(
      __half* __restrict__ s_kv, int32_t row, uint2 raw, int32_t c4_base) {
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
    uint2 lo0, hi0, lo1, hi1;
    onecat::tq4::decode8_h8_unit_half2(raw.x, lo0, hi0);
    onecat::tq4::decode8_h8_unit_half2(raw.y, lo1, hi1);
    *reinterpret_cast<uint2*>(dst + (((c4_base | 0) ^ m) << 2)) = lo0;
    *reinterpret_cast<uint2*>(dst + (((c4_base | 1) ^ m) << 2)) = hi0;
    *reinterpret_cast<uint2*>(dst + (((c4_base | 2) ^ m) << 2)) = lo1;
    *reinterpret_cast<uint2*>(dst + (((c4_base | 3) ^ m) << 2)) = hi1;
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid,
                                                 int32_t lane) const {
    const int32_t row0 = (wid << 1) | (lane >> 4), c4_base = (lane & 15) << 2;
    unpack_store_row(s_kv, row0, r0, c4_base);
    unpack_store_row(s_kv, row0 + 32, r1, c4_base);
  }
};

template <OnecatKvCodec kCodec, int32_t kBN>
__device__ __forceinline__ void dcp_prefetch_kv_tile_l2(
    const void* __restrict__ cache, const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t tid) {
  if constexpr (kCodec == ONECAT_KV_FP16) {
    if (tid < kBN * 4) {
      const int32_t r = tid >> 2;
      const int32_t l = tid & 3;
      if (s_valid[r] != 0u) {
        attn_prefetch_l2(static_cast<const __half*>(cache) +
                         (s_slot_head[r] << 8) + (l << 6));
      }
    }
  } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    if (tid < kBN) {
      if (s_valid[tid] != 0u) {
        attn_prefetch_l2(static_cast<const uint8_t*>(cache) +
                         (s_slot_head[tid] << 7));
      }
    }
  } else {
    if (tid < kBN * 2) {
      const int32_t r = tid >> 1;
      const int32_t l = tid & 1;
      if (s_valid[r] != 0u) {
        attn_prefetch_l2(static_cast<const uint8_t*>(cache) +
                         (s_slot_head[r] << 8) + (l << 7));
      }
    }
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void dcp_load_kv_tile_32x256_256t(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t tid) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kCodec == ONECAT_KV_FP16) {
    const __half* base_h = static_cast<const __half*>(cache);
#pragma unroll 1
    for (int32_t g = tid; g < 1024; g += 256) {
      const int32_t r = g >> 5;   // 0..31
      const int32_t c8 = g & 31;  // 0..31 (8 halves = 16B)
      const uint4 raw = (s_valid[r] != 0u)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                  base_h + (s_slot_head[r] << 8) + (c8 << 3)))
                            : z4;
      __half* dst = s_kv + (r << 8);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 0) << 2)) =
          make_uint2(raw.x, raw.y);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 1) << 2)) =
          make_uint2(raw.z, raw.w);
    }
  } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
    const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll 1
    for (int32_t g = tid; g < 512; g += 256) {
      const int32_t r = g >> 4;
      const int32_t c16 = g & 15;
      const uint2 raw = (s_valid[r] != 0u)
                            ? __ldg(reinterpret_cast<const uint2*>(
                                  base_u8 + (s_slot_head[r] << 7) + (c16 << 3)))
                            : z2;
      __half* dst = s_kv + (r << 8);
      const int32_t c4_base = c16 << 2;
      uint2 lo0, hi0, lo1, hi1;
      onecat::tq4::decode8_h8_unit_half2(raw.x, lo0, hi0);
      onecat::tq4::decode8_h8_unit_half2(raw.y, lo1, hi1);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) = lo0;
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) = hi0;
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) = lo1;
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) = hi1;
    }
  } else {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
#pragma unroll 1
    for (int32_t g = tid; g < 512; g += 256) {
      const int32_t r = g >> 4;    // 0..31
      const int32_t c16 = g & 15;  // 0..15 (16 elems)
      const uint4 raw = (s_valid[r] != 0u)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                  base_u8 + (s_slot_head[r] << 8) + (c16 << 4)))
                            : z4;
      __half* dst = s_kv + (r << 8);
      const int32_t c4_base = c16 << 2;
      if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        const uint32_t bx = raw.x ^ 0x80808080u;
        const uint32_t by = raw.y ^ 0x80808080u;
        const uint32_t bz = raw.z ^ 0x80808080u;
        const uint32_t bw = raw.w ^ 0x80808080u;
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
            make_uint2(dcp_biased_u8x2_to_half2(bx, 0x4140u),
                       dcp_biased_u8x2_to_half2(bx, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
            make_uint2(dcp_biased_u8x2_to_half2(by, 0x4140u),
                       dcp_biased_u8x2_to_half2(by, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
            make_uint2(dcp_biased_u8x2_to_half2(bz, 0x4140u),
                       dcp_biased_u8x2_to_half2(bz, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
            make_uint2(dcp_biased_u8x2_to_half2(bw, 0x4140u),
                       dcp_biased_u8x2_to_half2(bw, 0x4342u));
      } else {
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
            make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                       e4m3x2_to_half2_div256(raw.x, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
            make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                       e4m3x2_to_half2_div256(raw.y, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
            make_uint2(e4m3x2_to_half2_div256(raw.z, 0x4140u),
                       e4m3x2_to_half2_div256(raw.z, 0x4342u));
        *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
            make_uint2(e4m3x2_to_half2_div256(raw.w, 0x4140u),
                       e4m3x2_to_half2_div256(raw.w, 0x4342u));
      }
    }
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void dcp_load_kv_tile_32x256_512t(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t tid) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kCodec == ONECAT_KV_FP16) {
    const __half* base_h = static_cast<const __half*>(cache);
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t g = tid + pass * 512;
      const int32_t r = g >> 5;   // 0..31
      const int32_t c8 = g & 31;  // 0..31 (8 halves = 16B)
      const uint4 raw = (s_valid[r] != 0u)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                  base_h + (s_slot_head[r] << 8) + (c8 << 3)))
                            : z4;
      __half* dst = s_kv + (r << 8);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 0) << 2)) =
          make_uint2(raw.x, raw.y);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 1) << 2)) =
          make_uint2(raw.z, raw.w);
    }
  } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
    const int32_t r = tid >> 4;
    const int32_t c16 = tid & 15;
    const uint2 raw = (s_valid[r] != 0u)
                          ? __ldg(reinterpret_cast<const uint2*>(
                                base_u8 + (s_slot_head[r] << 7) + (c16 << 3)))
                          : make_uint2(0u, 0u);
    __half* dst = s_kv + (r << 8);
    const int32_t c4_base = c16 << 2;
    uint2 lo0, hi0, lo1, hi1;
    onecat::tq4::decode8_h8_unit_half2(raw.x, lo0, hi0);
    onecat::tq4::decode8_h8_unit_half2(raw.y, lo1, hi1);
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) = lo0;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) = hi0;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) = lo1;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) = hi1;
  } else {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
    const int32_t r = tid >> 4;    // 0..31
    const int32_t c16 = tid & 15;  // 0..15 (16 elems)
    const uint4 raw = (s_valid[r] != 0u)
                          ? __ldg(reinterpret_cast<const uint4*>(
                                base_u8 + (s_slot_head[r] << 8) + (c16 << 4)))
                          : z4;
    __half* dst = s_kv + (r << 8);
    const int32_t c4_base = c16 << 2;
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const uint32_t bx = raw.x ^ 0x80808080u;
      const uint32_t by = raw.y ^ 0x80808080u;
      const uint32_t bz = raw.z ^ 0x80808080u;
      const uint32_t bw = raw.w ^ 0x80808080u;
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bx, 0x4140u),
                     dcp_biased_u8x2_to_half2(bx, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(by, 0x4140u),
                     dcp_biased_u8x2_to_half2(by, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bz, 0x4140u),
                     dcp_biased_u8x2_to_half2(bz, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bw, 0x4140u),
                     dcp_biased_u8x2_to_half2(bw, 0x4342u));
    } else {
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                     e4m3x2_to_half2_div256(raw.x, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                     e4m3x2_to_half2_div256(raw.y, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.z, 0x4140u),
                     e4m3x2_to_half2_div256(raw.z, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.w, 0x4140u),
                     e4m3x2_to_half2_div256(raw.w, 0x4342u));
    }
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void dcp_load_kv_tile_16x256_256t(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t tid) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kCodec == ONECAT_KV_FP16) {
    const __half* base_h = static_cast<const __half*>(cache);
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t g = tid + pass * 256;
      const int32_t r = g >> 5;   // 0..15
      const int32_t c8 = g & 31;  // 0..31 (8 halves = 16B)
      const uint4 raw = (s_valid[r] != 0u)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                  base_h + (s_slot_head[r] << 8) + (c8 << 3)))
                            : z4;
      __half* dst = s_kv + (r << 8);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 0) << 2)) =
          make_uint2(raw.x, raw.y);
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, (c8 << 1) + 1) << 2)) =
          make_uint2(raw.z, raw.w);
    }
  } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
    const int32_t r = tid >> 4;
    const int32_t c16 = tid & 15;
    const uint2 raw = (s_valid[r] != 0u)
                          ? __ldg(reinterpret_cast<const uint2*>(
                                base_u8 + (s_slot_head[r] << 7) + (c16 << 3)))
                          : make_uint2(0u, 0u);
    __half* dst = s_kv + (r << 8);
    const int32_t c4_base = c16 << 2;
    uint2 lo0, hi0, lo1, hi1;
    onecat::tq4::decode8_h8_unit_half2(raw.x, lo0, hi0);
    onecat::tq4::decode8_h8_unit_half2(raw.y, lo1, hi1);
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) = lo0;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) = hi0;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) = lo1;
    *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) = hi1;
  } else {
    const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
    const int32_t r = tid >> 4;    // 0..15
    const int32_t c16 = tid & 15;  // 0..15 (16 elems)
    const uint4 raw = (s_valid[r] != 0u)
                          ? __ldg(reinterpret_cast<const uint4*>(
                                base_u8 + (s_slot_head[r] << 8) + (c16 << 4)))
                          : z4;
    __half* dst = s_kv + (r << 8);
    const int32_t c4_base = c16 << 2;
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const uint32_t bx = raw.x ^ 0x80808080u;
      const uint32_t by = raw.y ^ 0x80808080u;
      const uint32_t bz = raw.z ^ 0x80808080u;
      const uint32_t bw = raw.w ^ 0x80808080u;
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bx, 0x4140u),
                     dcp_biased_u8x2_to_half2(bx, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(by, 0x4140u),
                     dcp_biased_u8x2_to_half2(by, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bz, 0x4140u),
                     dcp_biased_u8x2_to_half2(bz, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
          make_uint2(dcp_biased_u8x2_to_half2(bw, 0x4140u),
                     dcp_biased_u8x2_to_half2(bw, 0x4342u));
    } else {
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 0) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                     e4m3x2_to_half2_div256(raw.x, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 1) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                     e4m3x2_to_half2_div256(raw.y, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 2) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.z, 0x4140u),
                     e4m3x2_to_half2_div256(raw.z, 0x4342u));
      *reinterpret_cast<uint2*>(dst + (swizzle_c4(r, c4_base + 3) << 2)) =
          make_uint2(e4m3x2_to_half2_div256(raw.w, 0x4140u),
                     e4m3x2_to_half2_div256(raw.w, 0x4342u));
    }
  }
}

// 1-CTA-per-row 256-thread Split-K reduction: parallel LSE/sentinel/expf across
// all <=256 splits + (256/(kHeadDim/4))-way split-parallel vectorized float4
// accumulation across all 80 V100 SMs (4x higher SM saturation vs 4-row/CTA).
template <int kHeadDim>
__global__ __launch_bounds__(256, 4) void dcp_splitk_reduce_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_lse,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t dcp_size, int32_t local_q_heads, int32_t num_splits) {
  constexpr int32_t kVec4 = kHeadDim / 4;   // 16 (D=64), 32 (D=128), 64 (D=256)
  constexpr int32_t kGroups = 256 / kVec4;  // 16 (D=64),  8 (D=128),  4 (D=256)

  __shared__ float s_w[256];
  __shared__ __align__(16) float s_red[kGroups][kHeadDim + 4];
  __shared__ int32_t s_warp_sent[8];
  __shared__ float s_warp_max[8];
  __shared__ float s_warp_sum[8];

  const int32_t total_heads = dcp_size * local_q_heads;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens * total_heads) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t tok = row / total_heads;
  const int32_t g_qh = row - tok * total_heads;
  const int32_t sub_r = g_qh / local_q_heads;
  const int32_t local_qh = g_qh - sub_r * local_q_heads;
  const int64_t base_sp = static_cast<int64_t>(row) * num_splits;
  const int32_t capped_splits = (num_splits <= 256) ? num_splits : 256;

  float ls = -INFINITY;
  int32_t my_sent = capped_splits;
  if (tid < capped_splits) {
    ls = __ldg(split_lse + base_sp + tid);
    if (ls > 0.0f && !isfinite(ls)) {
      my_sent = tid;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    my_sent = min(my_sent, __shfl_xor_sync(0xffffffffu, my_sent, off));
  }
  if (lane == 0) s_warp_sent[warp] = my_sent;
  __syncthreads();

  int32_t eff_splits = capped_splits;
#pragma unroll
  for (int w = 0; w < 8; ++w) eff_splits = min(eff_splits, s_warp_sent[w]);
  if (eff_splits == 0) return;

  const float ls_eff = (tid < eff_splits) ? ls : -INFINITY;
  float w_max = ls_eff;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
  }
  if (lane == 0) s_warp_max[warp] = w_max;
  __syncthreads();

  float m = -INFINITY;
#pragma unroll
  for (int w = 0; w < 8; ++w) m = fmaxf(m, s_warp_max[w]);

  const float my_w =
      (tid < eff_splits && isfinite(m) && isfinite(ls_eff))
          ? expf(ls_eff - m)
          : 0.0f;
  s_w[tid] = my_w;
  float w_sum = my_w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
  }
  if (lane == 0) s_warp_sum[warp] = w_sum;
  __syncthreads();

  float denom = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) denom += s_warp_sum[w];
  const bool valid = isfinite(m) && denom > 0.0f;

  const int32_t grp = tid / kVec4;
  const int32_t v4 = tid - grp * kVec4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (valid) {
    for (int32_t sp = grp; sp < eff_splits; sp += kGroups) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(
            split_o + (base_sp + sp) * kHeadDim + v4 * 4));
        a0 = fmaf(w, f.x, a0);
        a1 = fmaf(w, f.y, a1);
        a2 = fmaf(w, f.z, a2);
        a3 = fmaf(w, f.w, a3);
      }
    }
  }
  *reinterpret_cast<float4*>(&s_red[grp][v4 * 4]) =
      make_float4(a0, a1, a2, a3);
  __syncthreads();

  if (tid < kVec4) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int32_t g = 0; g < kGroups; ++g) {
      const float4 fg = *reinterpret_cast<const float4*>(&s_red[g][tid * 4]);
      s0 += fg.x;
      s1 += fg.y;
      s2 += fg.z;
      s3 += fg.w;
    }
    const float inv = valid ? (1.0f / denom) : 0.0f;
    const int64_t row_in_sub =
        static_cast<int64_t>(tok) * local_q_heads + local_qh;
    __half* o_dst =
        reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
        row_in_sub * kHeadDim + tid * 4;
    const half2 h0 = __floats2half2_rn(s0 * inv, s1 * inv);
    const half2 h1 = __floats2half2_rn(s2 * inv, s3 * inv);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(o_dst) = out_u2;
    if (tid == 0) {
      float* l_dst =
          reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes) +
          row_in_sub;
      l_dst[0] = valid ? (m + logf(denom)) : -INFINITY;
    }
  }
}

OnecatStatus launch_dcp_sparse_hmma_d256(
    const OnecatDcpPagedLseDesc* d, int dev_id, cudaStream_t cu_stream);

}  // namespace onecat::dcp_detail
