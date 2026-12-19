// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified SMEM-Staged Volta HMMA884 Dense Engine (v2).
//
// Accelerates ALL dense linear quantizations (NVFP4 QPN2, FP8 QPN8, INT8 QPN8,
// W4A16/W8A16 QPN, FP16, BF16) for medium/large batches (M = 17..512) with:
//   - BM in {64, 80}, BN = 128 (4x32 cols), BK = 64 (2x32 halves)
//   - 2x2 warp tiles (16x64 per warp = 4 MmaAcc8 = 32 acc regs, 64 HMMA/K64)
//   - Zero-bank-conflict BK=32 XOR swizzle on both STS.128 and LDS.128
//   - Compact 24-26 KiB static SMEM -> 2 CTAs/SM (16-20 warps/SM) with 0 spill
//   - Adaptive L2-cached SplitK (SK in {1, 2, 4}) with fused epilogue reduction
//     (Standard, Fused Gate+Up SiLU-Mul, Multi-Output Split, DirectPush TP2/4)
//   - SK=1 Fused Gate+Up SiLU-Mul runs 100% in-register (0 SMEM, 0 extra sync!)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include "../common/sm70_weight_loaders.cuh"
#include "nvfp4_common.cuh"

namespace onecat::sm70::dense_detail {

using onecat::sm70::ceil_div;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::MmaAcc8;
using onecat::sm70::qpn8_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::pack_h2_u32;

// Additional W8A16-QPN tag complementing sm70_weight_loaders.cuh tags.
struct W8a16QpnTag {};

// Epilogue modes for the unified SMEM-staged dense HMMA884 kernel.
inline constexpr int kEpiStandard = 0;
inline constexpr int kEpiSiluMul = 1;
inline constexpr int kEpiMultiOut = 2;
inline constexpr int kEpiDirectPush = 3;
inline constexpr int kEpiWritePartials = 4;
inline constexpr int kEpiWritePartialsSilu = 5;

// Up to 4 concatenated weights (each N multiple of 32).
struct MultiWeightPod {
  const void* codes[4];
  const void* scales[4];
  const void* zeros[4];
  float global_scales[4];
  int32_t w_n[4];
  int32_t w_end[4];
  int32_t num_weights;
  int32_t total_n;
  int32_t block_n;
  int32_t block_k;
  int32_t zp_mode;  // 0 = symmetric, 1 = packed int, 2 = FP16
};

// Up to 5 split output tensors (each N multiple of 32).
struct MultiOutPod {
  half* outs[5];
  int32_t out_n[5];
  int32_t out_end[5];
  int32_t num_outs;
};

// Zero-bank-conflict XOR swizzle for 32-half (4 uint4) SMEM rows on Volta.
// Every 8-lane quarter covers all 32 distinct SMEM banks on both STS.128 and
// LDS.128 (0.000 bank conflicts). Also: swiz32(r + 32) == swiz32(r) and
// swiz32(r + 8) == swiz32(r) ^ 2!
__device__ __forceinline__ int swiz32(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

__device__ __forceinline__ uint32_t dp_escape_u32(uint32_t pair) {
  const uint16_t lo = dp_escape_u16(static_cast<uint16_t>(pair & 0xFFFFu));
  const uint16_t hi = dp_escape_u16(static_cast<uint16_t>(pair >> 16));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint4 dp_escape_u4(uint4 v) {
  return make_uint4(dp_escape_u32(v.x), dp_escape_u32(v.y), dp_escape_u32(v.z),
                    dp_escape_u32(v.w));
}

// Resolve which weight slot owns global column `global_col` (multiple of 32).
struct ResolvedWeightTile {
  const void* codes;
  const void* scales;
  const void* zeros;
  float global_scale;
  int32_t local_row0;
  int32_t local_n;
  bool valid;
};

__device__ __forceinline__ ResolvedWeightTile
resolve_weight_tile(const MultiWeightPod& mw, int32_t global_col) {
  ResolvedWeightTile r{};
  r.valid = false;
  r.global_scale = 1.0f;
  if (global_col < 0 || global_col >= mw.total_n) return r;
  int32_t idx = -1;
  if (global_col < mw.w_end[0]) idx = 0;
  else if (mw.num_weights > 1 && global_col < mw.w_end[1]) idx = 1;
  else if (mw.num_weights > 2 && global_col < mw.w_end[2]) idx = 2;
  else if (mw.num_weights > 3 && global_col < mw.w_end[3]) idx = 3;
  else return r;
  r.codes = mw.codes[idx];
  r.scales = mw.scales[idx];
  r.zeros = mw.zeros[idx];
  r.global_scale = mw.global_scales[idx];
  r.local_row0 = (idx == 0) ? global_col : (global_col - mw.w_end[idx - 1]);
  r.local_n = mw.w_n[idx];
  r.valid = (r.codes != nullptr);
  return r;
}

// Resolve which output buffer owns global column `global_col` (multiple of 32).
__device__ __forceinline__ void resolve_out_tile(const MultiOutPod& mo,
                                                 int32_t global_col, half*& dst,
                                                 int32_t& dst_stride,
                                                 int32_t& dst_col0) {
  if (global_col < mo.out_end[0]) {
    dst = mo.outs[0]; dst_stride = mo.out_n[0]; dst_col0 = global_col;
  } else if (mo.num_outs > 1 && global_col < mo.out_end[1]) {
    dst = mo.outs[1]; dst_stride = mo.out_n[1]; dst_col0 = global_col - mo.out_end[0];
  } else if (mo.num_outs > 2 && global_col < mo.out_end[2]) {
    dst = mo.outs[2]; dst_stride = mo.out_n[2]; dst_col0 = global_col - mo.out_end[1];
  } else if (mo.num_outs > 3 && global_col < mo.out_end[3]) {
    dst = mo.outs[3]; dst_stride = mo.out_n[3]; dst_col0 = global_col - mo.out_end[2];
  } else if (mo.num_outs > 4 && global_col < mo.out_end[4]) {
    dst = mo.outs[4]; dst_stride = mo.out_n[4]; dst_col0 = global_col - mo.out_end[3];
  } else {
    dst = nullptr; dst_stride = 0; dst_col0 = 0;
  }
}

// Decode 8 unsigned linear INT8 bytes in uint2 (AWQ_QPN W8A16) -> 4 half2s.
__device__ __forceinline__ void dequant_u8_linear_x8(uint2 q, half2 sc2,
                                                     half2 neg_zsc2, half2& h0,
                                                     half2& h1, half2& h2,
                                                     half2& h3) {
  constexpr uint32_t kMask = 0x00FF00FFu;
  constexpr uint32_t kBias = 0x64006400u;
  const half2 kNeg1024 = __float2half2_rn(-1024.0f);
  const uint32_t u0 = (__byte_perm(q.x, 0u, 0x4140u) & kMask) | kBias;
  const uint32_t u1 = (__byte_perm(q.x, 0u, 0x4342u) & kMask) | kBias;
  const uint32_t u2 = (__byte_perm(q.y, 0u, 0x4140u) & kMask) | kBias;
  const uint32_t u3 = (__byte_perm(q.y, 0u, 0x4342u) & kMask) | kBias;
  h0 = __hfma2(__hadd2(wload::u32_as_h2(u0), kNeg1024), sc2, neg_zsc2);
  h1 = __hfma2(__hadd2(wload::u32_as_h2(u1), kNeg1024), sc2, neg_zsc2);
  h2 = __hfma2(__hadd2(wload::u32_as_h2(u2), kNeg1024), sc2, neg_zsc2);
  h3 = __hfma2(__hadd2(wload::u32_as_h2(u3), kNeg1024), sc2, neg_zsc2);
}

// ============================================================================
// Per-QuantTag Tile-B Loaders for BN = 128, BK = 64 (sB[2][128][32], STS.128)
// ============================================================================
// Warps 0..7 (tid < 256) cooperate to load sB[2][128][32]:
//   - wt = warp >> 1 (0..3, four 32-col tiles = 128 cols)
//   - kh = warp & 1  (0..1, two 32-K halves = 64 K elements)
//   - Each lane loads 2 consecutive K16 groups (32 elements -> 4 STS.128) with
//     zero bank conflicts!

template <typename QuantTag>
struct TileBLoader;

template <>
struct TileBLoader<wload::Nvfp4Qpn2Tag> {
  const uint2* c_base;
  const uint8_t* s_base;
  uint2 pf_q0, pf_q1;
  uint8_t pf_s0, pf_s1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const size_t off =
          (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 + kh_arg * 2) *
              32u +
          lane;
      c_base = reinterpret_cast<const uint2*>(wt_info.codes) + off;
      s_base = reinterpret_cast<const uint8_t*>(wt_info.scales) + off;
    } else {
      c_base = nullptr;
      s_base = nullptr;
    }
    pf_q0 = make_uint2(0u, 0u);
    pf_q1 = make_uint2(0u, 0u);
    pf_s0 = 0u;
    pf_s1 = 0u;
  }

  static constexpr bool kS1PerWarp = true;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_base;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t /*stride_hint*/) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint2*>(p0) + lane)
                             : nullptr;
    s_base = (p1 != nullptr) ? (reinterpret_cast<const uint8_t*>(p1) + lane)
                             : nullptr;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*block_k*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
      pf_s0 = __ldg(s_base + step_off);
      pf_s1 = __ldg(s_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/, int32_t tid,
                                             int32_t /*block_k*/) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      const half2 sc0 = fp8_e4m3_to_half2_pow7_dup(pf_s0);
      wload::dequant_nvfp4_qpn2_x8(pf_q0.x, sc0, h0, h1, h2, h3);
      wload::dequant_nvfp4_qpn2_x8(pf_q0.y, sc0, h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      const half2 sc1 = fp8_e4m3_to_half2_pow7_dup(pf_s1);
      wload::dequant_nvfp4_qpn2_x8(pf_q1.x, sc1, h0, h1, h2, h3);
      wload::dequant_nvfp4_qpn2_x8(pf_q1.y, sc1, h4, h5, h6, h7);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale * 128.0f;
  }
};

template <>
struct TileBLoader<wload::Fp8Qpn8Tag> {
  const uint4* c_base;
  const float* s_row;
  uint4 pf_q0, pf_q1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t block_n,
                                       int32_t block_k_arg,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t col = qpn8_col_from_lane(lane);
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const int32_t row = wt_info.local_row0 + col;
      const int32_t bn = (block_n > 0) ? block_n : 128;
      const int32_t bk = (block_k_arg > 0) ? block_k_arg : 128;
      const int32_t nb = (bn == 128) ? (row >> 7) : (row / bn);
      const int32_t num_kb = ceil_div(k, bk);
      c_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 +
                kh_arg * 2) *
                   32u +
               lane;
      s_row = reinterpret_cast<const float*>(wt_info.scales) +
              static_cast<size_t>(nb) * num_kb;
    } else {
      c_base = nullptr;
      s_row = nullptr;
    }
    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
  }

  static constexpr bool kS1PerWarp = false;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_row;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t /*stride_hint*/) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint4*>(p0) + lane)
                             : nullptr;
    s_row = reinterpret_cast<const float*>(p1);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/,
                                           int32_t /*block_k_arg*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t tid,
                                             int32_t block_k_arg) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      const int32_t bk = (block_k_arg > 0) ? block_k_arg : 128;
      const int32_t bk_sh = 31 - __clz(bk);
      const float sc_f =
          __ldg(s_row + ((k64_abs * 64 + kh * 32) >> bk_sh)) * 256.0f;
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      const half2 sc0 = __float2half2_rn(sc_f);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.x, pf_q0.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q0.z, pf_q0.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc0);
      h1 = __hmul2(h1, sc0);
      h2 = __hmul2(h2, sc0);
      h3 = __hmul2(h3, sc0);
      h4 = __hmul2(h4, sc0);
      h5 = __hmul2(h5, sc0);
      h6 = __hmul2(h6, sc0);
      h7 = __hmul2(h7, sc0);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      half2 sc1 = sc0;
      if (bk < 32) {
        sc1 = __float2half2_rn(
            __ldg(s_row + ((k64_abs * 64 + kh * 32 + 16) >> bk_sh)) * 256.0f);
      }
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.x, pf_q1.y), h0, h1, h2, h3);
      wload::dequant_fp8_qpn8_x8(make_uint2(pf_q1.z, pf_q1.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc1);
      h1 = __hmul2(h1, sc1);
      h2 = __hmul2(h2, sc1);
      h3 = __hmul2(h3, sc1);
      h4 = __hmul2(h4, sc1);
      h5 = __hmul2(h5, sc1);
      h6 = __hmul2(h6, sc1);
      h7 = __hmul2(h7, sc1);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::Int8Qpn8Tag> {
  const uint4* c_base;
  const half* s_col;
  int32_t s_stride;
  uint4 pf_q0, pf_q1;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t /*wt*/, int32_t kh_arg,
                                       int32_t lane, int32_t k,
                                       int32_t k64_begin, int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    if (wt_info.valid) {
      const int32_t col = qpn8_col_from_lane(lane);
      const int32_t groups_k16 = k >> 4;
      const int32_t tile = wt_info.local_row0 >> 5;
      const int32_t row = wt_info.local_row0 + col;
      c_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               (static_cast<size_t>(tile) * groups_k16 + k64_begin * 4 +
                kh_arg * 2) *
                   32u +
               lane;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row;
      s_stride = wt_info.local_n;
    } else {
      c_base = nullptr;
      s_col = nullptr;
      s_stride = 0;
    }
    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
  }

  static constexpr bool kS1PerWarp = false;
  __device__ __forceinline__ void save_ptrs(const void*& p0,
                                            const void*& p1) const {
    p0 = c_base;
    p1 = s_col;
  }
  __device__ __forceinline__ void restore_ptrs(const void* p0, const void* p1,
                                               int32_t lane,
                                               int32_t stride_hint) {
    c_base = (p0 != nullptr) ? (reinterpret_cast<const uint4*>(p0) + lane)
                             : nullptr;
    s_col = reinterpret_cast<const half*>(p1);
    s_stride = stride_hint;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*block_k*/) {
    if (c_base != nullptr) {
      const size_t step_off = static_cast<size_t>(ks) * 128u;
      pf_q0 = __ldg(c_base + step_off);
      pf_q1 = __ldg(c_base + step_off + 32u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t tid,
                                             int32_t /*block_k*/) const {
    const int32_t w = tid >> 5;
    const int32_t kh = w & 1;
    const int32_t row_smem = (w >> 1) * 32 + qpn8_col_from_lane(tid & 31);
    const int32_t sw = swiz32(row_smem);
    half* dst = &sB[kh][row_smem][0];
    if (c_base != nullptr) {
      half2 h0, h1, h2, h3, h4, h5, h6, h7;
      const half2 sc2 =
          __half2half2(__ldg(s_col + static_cast<size_t>(k64_abs >> 1) * s_stride));
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q0.x, pf_q0.y), h0, h1, h2, h3);
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q0.z, pf_q0.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc2);
      h1 = __hmul2(h1, sc2);
      h2 = __hmul2(h2, sc2);
      h3 = __hmul2(h3, sc2);
      h4 = __hmul2(h4, sc2);
      h5 = __hmul2(h5, sc2);
      h6 = __hmul2(h6, sc2);
      h7 = __hmul2(h7, sc2);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q1.x, pf_q1.y), h0, h1, h2, h3);
      wload::dequant_int8_qpn8_x8(make_uint2(pf_q1.z, pf_q1.w), h4, h5, h6, h7);
      h0 = __hmul2(h0, sc2);
      h1 = __hmul2(h1, sc2);
      h2 = __hmul2(h2, sc2);
      h3 = __hmul2(h3, sc2);
      h4 = __hmul2(h4, sc2);
      h5 = __hmul2(h5, sc2);
      h6 = __hmul2(h6, sc2);
      h7 = __hmul2(h7, sc2);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h4), pack_h2_u32(h5), pack_h2_u32(h6), pack_h2_u32(h7));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::W4a16Tag> {
  const uint32_t* qw_base;
  const half* s_col;
  const void* z_base;
  int32_t s_stride;
  int32_t row_local;
  int32_t kh;
  int32_t row_smem;
  int32_t group_size;
  int32_t zp_mode;
  int32_t sw;
  bool active;
  uint32_t pf_q0, pf_q1, pf_q2, pf_q3;
  half2 pf_sc2_0, pf_nz2_0;
  half2 pf_sc2_1, pf_nz2_1;

  __device__ __forceinline__ void load_grp_sc(int32_t grp, half2& sc2,
                                              half2& nz2) const {
    const half sc_h = __ldg(s_col + static_cast<size_t>(grp) * s_stride);
    const float sc_f = __half2float(sc_h);
    float zf = 8.0f;
    if (zp_mode == 2 && z_base != nullptr) {
      zf = __half2float(
          __ldg(reinterpret_cast<const half*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    } else if (zp_mode == 1 && z_base != nullptr) {
      const uint8_t zb =
          __ldg(reinterpret_cast<const uint8_t*>(z_base) +
                static_cast<size_t>(grp >> 1) * s_stride + row_local);
      zf = static_cast<float>((grp & 1) ? (zb >> 4) : (zb & 0xFu));
    }
    sc2 = __half2half2(sc_h);
    nz2 = __float2half2_rn(-zf * sc_f);
  }

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/, int32_t group_sz,
                                       int32_t zp_m) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t col = qpn8_col_from_lane(lane);
    row_smem = wt * 32 + col;
    group_size = (group_sz > 0) ? group_sz : k;
    zp_mode = zp_m;
    sw = swiz32(row_smem);
    if (active) {
      const int32_t k_chunks = k >> 3;
      const int32_t tile = wt_info.local_row0 >> 5;
      row_local = wt_info.local_row0 + col;
      qw_base = reinterpret_cast<const uint32_t*>(wt_info.codes) +
                (static_cast<size_t>(tile) * k_chunks + k64_begin * 8 +
                 kh * 4) *
                    32u +
                col;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row_local;
      z_base = wt_info.zeros;
      s_stride = wt_info.local_n;
    } else {
      qw_base = nullptr;
      s_col = nullptr;
      z_base = nullptr;
      s_stride = 0;
      row_local = 0;
    }
    pf_q0 = pf_q1 = pf_q2 = pf_q3 = 0u;
    pf_sc2_0 = pf_nz2_0 = pf_sc2_1 = pf_nz2_1 = __float2half2_rn(0.0f);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t k64_abs,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const size_t off = static_cast<size_t>(ks) * 256u;
      pf_q0 = __ldg(qw_base + off + 0u);
      pf_q1 = __ldg(qw_base + off + 32u);
      pf_q2 = __ldg(qw_base + off + 64u);
      pf_q3 = __ldg(qw_base + off + 96u);
      const int32_t grp0 = (k64_abs * 64 + kh * 32) / group_size;
      const int32_t grp1 = (k64_abs * 64 + kh * 32 + 16) / group_size;
      load_grp_sc(grp0, pf_sc2_0, pf_nz2_0);
      if (grp1 == grp0) {
        pf_sc2_1 = pf_sc2_0;
        pf_nz2_1 = pf_nz2_0;
      } else {
        load_grp_sc(grp1, pf_sc2_1, pf_nz2_1);
      }
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/,
                                             int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    half* dst = &sB[kh][row_smem][0];
    if (active) {
      half2 h0, h1, h2, h3;
      wload::dequant_u4_qpn2_x8(pf_q0, pf_sc2_0, pf_nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q1, pf_sc2_0, pf_nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q2, pf_sc2_1, pf_nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      wload::dequant_u4_qpn2_x8(pf_q3, pf_sc2_1, pf_nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<W8a16QpnTag> {
  const uint2* qw_base;
  const half* s_col;
  const void* z_base;
  int32_t s_stride;
  int32_t row_local;
  int32_t kh;
  int32_t row_smem;
  int32_t group_size;
  int32_t zp_mode;
  int32_t sw;
  bool active;
  uint2 pf_q0, pf_q1, pf_q2, pf_q3;

  __device__ __forceinline__ void load_grp_sc(int32_t grp, half2& sc2,
                                              half2& nz2) const {
    const half sc_h = __ldg(s_col + static_cast<size_t>(grp) * s_stride);
    const float sc_f = __half2float(sc_h);
    float zf = 128.0f;
    if (zp_mode == 2 && z_base != nullptr) {
      zf = __half2float(
          __ldg(reinterpret_cast<const half*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    } else if (zp_mode == 1 && z_base != nullptr) {
      zf = static_cast<float>(
          __ldg(reinterpret_cast<const uint8_t*>(z_base) +
                static_cast<size_t>(grp) * s_stride + row_local));
    }
    sc2 = __half2half2(sc_h);
    nz2 = __float2half2_rn(-zf * sc_f);
  }

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/, int32_t group_sz,
                                       int32_t zp_m) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t col = qpn8_col_from_lane(lane);
    row_smem = wt * 32 + col;
    group_size = (group_sz > 0) ? group_sz : k;
    zp_mode = zp_m;
    sw = swiz32(row_smem);
    if (active) {
      const int32_t k_chunks = k >> 3;
      const int32_t tile = wt_info.local_row0 >> 5;
      row_local = wt_info.local_row0 + col;
      qw_base = reinterpret_cast<const uint2*>(wt_info.codes) +
                (static_cast<size_t>(tile) * k_chunks + k64_begin * 8 +
                 kh * 4) *
                    32u +
                col;
      s_col = reinterpret_cast<const half*>(wt_info.scales) + row_local;
      z_base = wt_info.zeros;
      s_stride = wt_info.local_n;
    } else {
      qw_base = nullptr;
      s_col = nullptr;
      z_base = nullptr;
      s_stride = 0;
      row_local = 0;
    }
    pf_q0 = pf_q1 = pf_q2 = pf_q3 = make_uint2(0u, 0u);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const size_t off = static_cast<size_t>(ks) * 256u;
      pf_q0 = __ldg(qw_base + off + 0u);
      pf_q1 = __ldg(qw_base + off + 32u);
      pf_q2 = __ldg(qw_base + off + 64u);
      pf_q3 = __ldg(qw_base + off + 96u);
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t k64_abs, int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    half* dst = &sB[kh][row_smem][0];
    if (active) {
      const int32_t grp0 = (k64_abs * 64 + kh * 32) / group_size;
      const int32_t grp1 = (k64_abs * 64 + kh * 32 + 16) / group_size;
      half2 sc2_0, nz2_0, sc2_1, nz2_1;
      load_grp_sc(grp0, sc2_0, nz2_0);
      if (grp1 == grp0) {
        sc2_1 = sc2_0;
        nz2_1 = nz2_0;
      } else {
        load_grp_sc(grp1, sc2_1, nz2_1);
      }
      half2 h0, h1, h2, h3;
      dequant_u8_linear_x8(pf_q0, sc2_0, nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q1, sc2_0, nz2_0, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q2, sc2_1, nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
      dequant_u8_linear_x8(pf_q3, sc2_1, nz2_1, h0, h1, h2, h3);
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = make_uint4(
          pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst + (0 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (1 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (2 ^ sw) * 8) = z;
      *reinterpret_cast<uint4*>(dst + (3 ^ sw) * 8) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

// Row-major 16-bit loader (FP16 or BF16): warps 0..7 load 128 rows x 64 halves
// via 4 passes x 8 rows/warp (4 lanes/row = 32 halves = 4 uint4s).
template <bool IsBf16>
struct TileBRowMajor16Loader {
  const uint4* w_base;
  int32_t k_u4;
  int32_t kh;
  int32_t row0_smem;
  int32_t off_even;
  int32_t off_odd;
  bool active;
  uint4 pf0, pf1, pf2, pf3;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t r_in_8 = lane >> 2;  // 0..7
    const int32_t c8 = lane & 3;       // 0..3
    row0_smem = wt * 32 + r_in_8;
    const int32_t sw0 = swiz32(row0_smem);
    off_even = (c8 ^ sw0) * 8;
    off_odd = (c8 ^ (sw0 ^ 2)) * 8;
    k_u4 = k >> 3;
    if (active) {
      const int32_t row0 = wt_info.local_row0 + r_in_8;
      w_base = reinterpret_cast<const uint4*>(wt_info.codes) +
               static_cast<size_t>(row0) * k_u4 + k64_begin * 8 + kh * 4 + c8;
    } else {
      w_base = nullptr;
    }
    pf0 = pf1 = pf2 = pf3 = make_uint4(0u, 0u, 0u, 0u);
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const uint4* p = w_base + static_cast<size_t>(ks) * 8u;
      pf0 = __ldg(p);
      pf1 = __ldg(p + static_cast<size_t>(k_u4) * 8u);
      pf2 = __ldg(p + static_cast<size_t>(k_u4) * 16u);
      pf3 = __ldg(p + static_cast<size_t>(k_u4) * 24u);
    }
  }

  __device__ __forceinline__ uint4 cvt16(uint4 v) const {
    if constexpr (IsBf16) {
      half2 h0, h1, h2, h3;
      wload::dequant_bf16_x8(v, h0, h1, h2, h3);
      return make_uint4(pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2),
                        pack_h2_u32(h3));
    } else {
      return v;
    }
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/,
                                             int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    if (active) {
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = cvt16(pf0);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = cvt16(pf1);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = cvt16(pf2);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = cvt16(pf3);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

template <>
struct TileBLoader<wload::Fp16Tag> : TileBRowMajor16Loader<false> {};

template <>
struct TileBLoader<wload::Bf16Tag> : TileBRowMajor16Loader<true> {};

// ============================================================================
// Unified SMEM-Staged Volta HMMA884 Kernel (v2: BN = 128, BK = 64, 2x2 warps)
//   - BM in {64, 80}: 256/320 threads, 24/26 KiB SMEM -> 2 CTAs/SM!
//   - 2x2 warp tiles (16x64 = 4 MmaAcc8 = 32 regs, 64 HMMA/K64), LDS.128!
//   - Zero bank conflicts, lmem == 0, stack == 0, regs <= 128
// ============================================================================
// Per-QuantTag CTA occupancy hint for BM=80 (320 threads):
//   - Tight QPN tags (NVFP4/FP8/INT8) fit in <=96 regs -> 2 CTAs/SM (20 warps/SM)
//   - Heavy W4A16/W8A16/RowMajor16 loaders use 104..116 regs -> min_blocks=1
//     (avoids any register spill while keeping 100% stack == 0B!).
template <typename QuantTag>
struct TiledBm80Support {
  static constexpr bool value = true;
};
template <>
struct TiledBm80Support<wload::W4a16Tag> {
  static constexpr bool value = false;
};
template <>
struct TiledBm80Support<W8a16QpnTag> {
  static constexpr bool value = false;
};

template <typename QuantTag>
struct TiledBm80MinBlocks {
  static constexpr int value = 1;
};
template <>
struct TiledBm80MinBlocks<wload::Nvfp4Qpn2Tag> {
  static constexpr int value = 2;
};
template <>
struct TiledBm80MinBlocks<wload::Fp8Qpn8Tag> {
  static constexpr int value = 2;
};
template <>
struct TiledBm80MinBlocks<wload::Int8Qpn8Tag> {
  static constexpr int value = 2;
};

template <typename QuantTag, int BM, int EpiMode, int PushWorld = 4>
__global__ __launch_bounds__((BM / 16) * 64,
                             (BM == 64) ? 2 : TiledBm80MinBlocks<QuantTag>::value)
    void dense_tiled_hmma_sm70_kernel(
        const half* __restrict__ a_fp16, MultiWeightPod mw, MultiOutPod mo,
        float* __restrict__ partials, half* __restrict__ out_k16,
        DirectPushMailbox mb, int32_t m, int32_t n_out, int32_t k,
        int32_t split_k) {
  static_assert(BM == 64 || BM == 80);
  constexpr int kRowWarps = BM / 16;  // 4 or 5
  constexpr int kThreads = kRowWarps * 64;
  constexpr bool kIsSilu =
      (EpiMode == kEpiSiluMul || EpiMode == kEpiWritePartialsSilu);

  constexpr bool kStashPtrs =
      (BM == 80 && TiledBm80MinBlocks<QuantTag>::value == 2);

  union SmemBuf {
    struct {
      alignas(16) half sA[2][BM][32];
      alignas(16) half sB[2][128][32];
    } tile;
    alignas(16) half sOut[BM][128];
    alignas(16) float sPart[BM][64];
  };
  __shared__ SmemBuf smem;
  __shared__ uint32_t s_dp_slot;
  __shared__ int32_t s_k64_begin;
  __shared__ int32_t s_num_k64;
  __shared__ float s_epi_sc[4];
  __shared__ uint8_t s_epi_valid[4];
  __shared__ half* s_out_ptr[4];
  __shared__ int32_t s_out_stride[4];
  __shared__ int32_t s_out_col0[4];
  // Compact pointer stash (1,408 B -> total static SMEM = 27.5 KiB <= 32 KiB
  // per CTA, guaranteeing 2 CTAs/SM inside Volta SM70's 64 KiB SMEM carveout!).
  __shared__ const void* s_bp0[kStashPtrs ? 8 : 1];
  __shared__ const void* s_bp1[kStashPtrs ? 128 : 1];
  __shared__ const uint4* s_ap0[kStashPtrs ? (kThreads / 8) : 1];

  if (threadIdx.x == 0u) {
    if constexpr (EpiMode == kEpiDirectPush) {
      s_dp_slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    }
    const int32_t total_k64 = k >> 6;
    if (split_k > 1) {
      const int32_t kz_v = static_cast<int32_t>(blockIdx.z);
      const int32_t kb = (kz_v * total_k64) / split_k;
      s_k64_begin = kb;
      s_num_k64 = (((kz_v + 1) * total_k64) / split_k) - kb;
    } else {
      s_k64_begin = 0;
      s_num_k64 = total_k64;
    }
  }
  __syncthreads();

  auto tile_global_col = [&](int32_t bx_v, int32_t wt) -> int32_t {
    if constexpr (kIsSilu) {
      const int32_t half_col = bx_v * 64 + (wt >> 1) * 32;
      if (half_col >= n_out) return -1;
      return (wt & 1) ? (n_out + half_col) : half_col;
    } else {
      return bx_v * 128 + wt * 32;
    }
  };

  // Tile-A/B init + prologue K-tile 0 load/store into SMEM (before acc init).
  constexpr int kAStep = kThreads / 8;  // 32 (BM=64) or 40 (BM=80)
  TileBLoader<QuantTag> b_loader;
  const uint4* ap0 = nullptr;
  {
    const int32_t k64_b0 = s_k64_begin;
    const int32_t num_k64_0 = s_num_k64;
    const int32_t tid0 = static_cast<int32_t>(threadIdx.x);
    const int32_t bx0 = static_cast<int32_t>(blockIdx.x);
    if (tid0 < 4) {
      const int32_t gcol_t = tile_global_col(bx0, tid0);
      const ResolvedWeightTile wt_e = resolve_weight_tile(mw, gcol_t);
      s_epi_sc[tid0] = TileBLoader<QuantTag>::epilogue_scale(wt_e.global_scale);
      s_epi_valid[tid0] = wt_e.valid ? 1u : 0u;
      if constexpr (EpiMode == kEpiMultiOut) {
        half* dp = nullptr;
        int32_t ds = 0, dc = 0;
        resolve_out_tile(mo, gcol_t, dp, ds, dc);
        s_out_ptr[tid0] = dp;
        s_out_stride[tid0] = ds;
        s_out_col0[tid0] = dc;
      }
    }
    if (tid0 < 256) {
      const int32_t w0 = tid0 >> 5;
      const int32_t wt = w0 >> 1;
      const int32_t kh = w0 & 1;
      const ResolvedWeightTile wt_b =
          resolve_weight_tile(mw, tile_global_col(bx0, wt));
      b_loader.init(wt_b, wt, kh, tid0 & 31, k, k64_b0, mw.block_n,
                    mw.block_k, mw.zp_mode);
      if constexpr (kStashPtrs) {
        const void* p0_v = nullptr;
        const void* p1_v = nullptr;
        b_loader.save_ptrs(p0_v, p1_v);
        if ((tid0 & 31) == 0) {
          s_bp0[w0] = p0_v;
          if constexpr (TileBLoader<QuantTag>::kS1PerWarp) {
            s_bp1[w0] = p1_v;
          }
        }
        if constexpr (!TileBLoader<QuantTag>::kS1PerWarp) {
          if (kh == 0) {
            s_bp1[wt * 32 + qpn8_col_from_lane(tid0 & 31)] = p1_v;
          }
        }
      }
    }
    const int32_t k_u4 = k >> 3;
    const int32_t mb0 = static_cast<int32_t>(blockIdx.y) * BM;
    const int32_t ar0 = tid0 >> 3;
    const uint4* ap_row = reinterpret_cast<const uint4*>(a_fp16) +
                          static_cast<size_t>(mb0 + ar0) * k_u4 + k64_b0 * 8;
    const uint4* ap_init = ap_row + (tid0 & 7);
    if constexpr (kStashPtrs) {
      if ((tid0 & 7) == 0) {
        s_ap0[ar0] = ap_row;
      }
    } else {
      ap0 = ap_init;
    }
    if (num_k64_0 > 0) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      const uint4 a0 = ((mb0 + ar0) < m) ? __ldg(ap_init) : z4;
      const uint4 a1 =
          ((mb0 + ar0 + kAStep) < m) ? __ldg(ap_init + kAStep * k_u4) : z4;
      const int32_t xc = tid0 & 7;
      const int32_t kh_a = xc >> 2;
      const int32_t k8_a = xc & 3;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][ar0][(k8_a ^ swiz32(ar0)) * 8]) = a0;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][ar0 + kAStep]
                       [(k8_a ^ swiz32(ar0 + kAStep)) * 8]) = a1;
      if (tid0 < 256) {
        b_loader.prefetch(0, k64_b0, (tid0 >> 5) & 1, mw.block_k);
        b_loader.store_smem(smem.tile.sB, k64_b0, tid0, mw.block_k);
      }
    }
  }
  __syncthreads();

  MmaAcc8 c00, c01, c10, c11;
  c00.zero();
  c01.zero();
  c10.zero();
  c11.zero();

  int32_t a_r0, br0, sw_a0, sw_b;
  {
    const int32_t t = static_cast<int32_t>(threadIdx.x);
    const int32_t w = t >> 5;
    const int32_t l = t & 31;
    const int32_t wn_i = (w >= kRowWarps) ? 1 : 0;
    const int32_t wm_i = w - wn_i * kRowWarps;
    const int32_t in_q = (l & 3) | ((l & 16) >> 2);
    a_r0 = wm_i * 16 + in_q;
    br0 = wn_i * 64 + ((l >> 2) & 3) * 8 + in_q;
    sw_a0 = swiz32(a_r0);
    sw_b = swiz32(br0);
  }

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 a_pf0 = z4, a_pf1 = z4;
  auto restore_b = [&](int32_t t) {
    if constexpr (kStashPtrs) {
      const int32_t w_t = t >> 5, l_t = t & 31;
      const void* p1_v = TileBLoader<QuantTag>::kS1PerWarp
                             ? s_bp1[w_t]
                             : s_bp1[(w_t >> 1) * 32 + qpn8_col_from_lane(l_t)];
      b_loader.restore_ptrs(s_bp0[w_t], p1_v, l_t, mw.w_n[0]);
    }
  };

#pragma unroll 1
  for (int32_t ks = 0; ks < s_num_k64; ++ks) {
    const int32_t nks = ks + 1;
    const bool has_next = (nks < s_num_k64);
    if (has_next) {
      const int32_t t = static_cast<int32_t>(threadIdx.x);
      const int32_t mb_l = static_cast<int32_t>(blockIdx.y) * BM + (t >> 3);
      const uint4* ap = kStashPtrs ? (s_ap0[t >> 3] + (t & 7)) : ap0;
      const size_t a_off = static_cast<size_t>(nks) * 8u;
      a_pf0 = (mb_l < m) ? __ldg(ap + a_off) : z4;
      a_pf1 = ((mb_l + kAStep) < m) ? __ldg(ap + kAStep * (k >> 3) + a_off) : z4;
      if (t < 256) {
        restore_b(t);
        b_loader.prefetch(nks, s_k64_begin + nks, (t >> 5) & 1, mw.block_k);
      }
    }

#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
#pragma unroll
      for (int32_t k8 = 0; k8 < 4; ++k8) {
        const uint4 bv0 = *reinterpret_cast<const uint4*>(
            &smem.tile.sB[h][br0][(k8 ^ sw_b) * 8]);
        const uint4 bv1 = *reinterpret_cast<const uint4*>(
            &smem.tile.sB[h][br0 + 32][(k8 ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(
            &smem.tile.sA[h][a_r0][(k8 ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(
            &smem.tile.sA[h][a_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
        c00.mma(av0.x, av0.y, bv0.x, bv0.y);
        c01.mma(av0.x, av0.y, bv1.x, bv1.y);
        c10.mma(av1.x, av1.y, bv0.x, bv0.y);
        c11.mma(av1.x, av1.y, bv1.x, bv1.y);
        c00.mma(av0.z, av0.w, bv0.z, bv0.w);
        c01.mma(av0.z, av0.w, bv1.z, bv1.w);
        c10.mma(av1.z, av1.w, bv0.z, bv0.w);
        c11.mma(av1.z, av1.w, bv1.z, bv1.w);
      }
    }

    if (has_next) {
      __syncthreads();
      const int32_t t = static_cast<int32_t>(threadIdx.x);
      const int32_t xc = t & 7, kh_a = xc >> 2, k8_a = xc & 3;
      const int32_t r0 = t >> 3, r1 = r0 + kAStep;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][r0][(k8_a ^ swiz32(r0)) * 8]) = a_pf0;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][r1][(k8_a ^ swiz32(r1)) * 8]) = a_pf1;
      if (t < 256) {
        restore_b(t);
        b_loader.store_smem(smem.tile.sB, s_k64_begin + nks, t, mw.block_k);
      }
      __syncthreads();
    }
  }

  // ==========================================================================
  // Epilogue: Recompute coords from special regs (frees ~10 regs across K-loop)
  // ==========================================================================
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = (warp >= kRowWarps) ? 1 : 0;
  const int32_t wm = warp - wn * kRowWarps;
  const int32_t quad = (lane >> 2) & 3;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t kz = static_cast<int32_t>(blockIdx.z);
  const int32_t r_e_off = ((lane & 16) >> 2) + (lane & 1);
  const int32_t col_in_32 = quad * 8 + (lane & 2);
  const float epi_sc0 = s_epi_sc[wn * 2 + 0];
  const float epi_sc1 = s_epi_sc[wn * 2 + 1];
  const bool valid0 = (s_epi_valid[wn * 2 + 0] != 0u);
  const bool valid1 = (s_epi_valid[wn * 2 + 1] != 0u);

  if constexpr (EpiMode == kEpiSiluMul) {
    // Stage BM x 64 fused SiLU-Mul FP16 in smem.sOut -> 128B coalesced uint4!
    __syncthreads();
    if (valid0 && valid1) {
      const int32_t sm_c = wn * 32 + col_in_32;
      auto stage_silu = [&](const MmaAcc8& g, const MmaAcc8& u, int32_t f_idx) {
        const int32_t re = wm * 16 + f_idx * 8 + r_e_off, ro = re + 2;
        *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 0]) = __floats2half2_rn(
            silu_f32(g.v0 * epi_sc0) * (u.v0 * epi_sc1),
            silu_f32(g.v1 * epi_sc0) * (u.v1 * epi_sc1));
        *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 4]) = __floats2half2_rn(
            silu_f32(g.v4 * epi_sc0) * (u.v4 * epi_sc1),
            silu_f32(g.v5 * epi_sc0) * (u.v5 * epi_sc1));
        *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 0]) = __floats2half2_rn(
            silu_f32(g.v2 * epi_sc0) * (u.v2 * epi_sc1),
            silu_f32(g.v3 * epi_sc0) * (u.v3 * epi_sc1));
        *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 4]) = __floats2half2_rn(
            silu_f32(g.v6 * epi_sc0) * (u.v6 * epi_sc1),
            silu_f32(g.v7 * epi_sc0) * (u.v7 * epi_sc1));
      };
      stage_silu(c00, c01, 0);
      stage_silu(c10, c11, 1);
    }
    __syncthreads();
    uint4* const out_u4 = reinterpret_cast<uint4*>(mo.outs[0]);
    const int32_t n_u4 = n_out >> 3;
    const int32_t base_u4 = bx * 8;
    const int32_t valid_u4 =
        ((bx * 64 + 64) <= n_out) ? 8 : ((n_out - bx * 64) >> 3);
    for (int32_t idx = tid; idx < BM * 8; idx += kThreads) {
      const int32_t r = idx >> 3, c8 = idx & 7, gr = m_base + r;
      if (gr < m && c8 < valid_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(&smem.sOut[r][0])[c8];
        out_u4[static_cast<size_t>(gr) * n_u4 + base_u4 + c8] = v;
        if (out_k16 != nullptr) {
          const int32_t col = (base_u4 + c8) * 8;
          *reinterpret_cast<uint4*>(out_k16 + k16_half_index(gr, col, m)) = v;
        }
      }
    }
  } else if constexpr (EpiMode == kEpiWritePartials ||
                       EpiMode == kEpiWritePartialsSilu) {
    // 2-pass BM x 64 FP32 SMEM staging -> 100% 128B-coalesced STG.E.128!
    const int32_t n_part =
        (EpiMode == kEpiWritePartialsSilu) ? (n_out * 2) : n_out;
    float* pbase =
        partials + static_cast<size_t>(kz) * static_cast<size_t>(m) * n_part;
    auto stage_part = [&](const MmaAcc8& acc, float sc, int32_t f_idx,
                          int32_t sm_c) {
      const int32_t re = wm * 16 + f_idx * 8 + r_e_off, ro = re + 2;
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 0]) =
          make_float2(acc.v0 * sc, acc.v1 * sc);
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 4]) =
          make_float2(acc.v4 * sc, acc.v5 * sc);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 0]) =
          make_float2(acc.v2 * sc, acc.v3 * sc);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 4]) =
          make_float2(acc.v6 * sc, acc.v7 * sc);
    };
    auto flush_part = [&](int32_t col0, int32_t col_limit) {
      const int32_t valid_c4 =
          ((col0 + 64) <= col_limit) ? 16 : ((col_limit - col0) >> 2);
      for (int32_t idx = tid; idx < BM * 16; idx += kThreads) {
        const int32_t r = idx >> 4, c4 = idx & 15, gr = m_base + r;
        if (gr < m && c4 < valid_c4) {
          *reinterpret_cast<float4*>(
              pbase + static_cast<size_t>(gr) * n_part + col0 + c4 * 4) =
              reinterpret_cast<const float4*>(&smem.sPart[r][0])[c4];
        }
      }
    };
    if constexpr (EpiMode == kEpiWritePartialsSilu) {
      __syncthreads();
      if (valid0) {
        const int32_t sm_c = wn * 32 + col_in_32;
        stage_part(c00, epi_sc0, 0, sm_c);
        stage_part(c10, epi_sc0, 1, sm_c);
      }
      __syncthreads();
      flush_part(bx * 64, n_out);
      __syncthreads();
      if (valid1) {
        const int32_t sm_c = wn * 32 + col_in_32;
        stage_part(c01, epi_sc1, 0, sm_c);
        stage_part(c11, epi_sc1, 1, sm_c);
      }
      __syncthreads();
      flush_part(n_out + bx * 64, n_part);
    } else {
#pragma unroll
      for (int32_t pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wn == pass) {
          if (valid0) {
            stage_part(c00, epi_sc0, 0, col_in_32);
            stage_part(c10, epi_sc0, 1, col_in_32);
          }
          if (valid1) {
            stage_part(c01, epi_sc1, 0, 32 + col_in_32);
            stage_part(c11, epi_sc1, 1, 32 + col_in_32);
          }
        }
        __syncthreads();
        flush_part(bx * 128 + pass * 64, n_part);
      }
    }
  } else if constexpr (EpiMode == kEpiDirectPush || EpiMode == kEpiStandard) {
    // Stage BM x 128 FP16 output in smem.sOut for 128B coalesced uint4 stores
    // (+ optional NVLink DirectPush volatile stores).
    __syncthreads();
    auto stage_half2 = [&](const MmaAcc8& acc, float sc, int32_t f_idx,
                           int32_t sm_c) {
      const int32_t re = wm * 16 + f_idx * 8 + r_e_off, ro = re + 2;
      *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 0]) =
          __floats2half2_rn(acc.v0 * sc, acc.v1 * sc);
      *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 4]) =
          __floats2half2_rn(acc.v4 * sc, acc.v5 * sc);
      *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 0]) =
          __floats2half2_rn(acc.v2 * sc, acc.v3 * sc);
      *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 4]) =
          __floats2half2_rn(acc.v6 * sc, acc.v7 * sc);
    };
    const int32_t sm_c0 = wn * 64 + col_in_32;
    stage_half2(c00, epi_sc0, 0, sm_c0);
    stage_half2(c01, epi_sc1, 0, sm_c0 + 32);
    stage_half2(c10, epi_sc0, 1, sm_c0);
    stage_half2(c11, epi_sc1, 1, sm_c0 + 32);
    __syncthreads();

    uint4* const out_u4 = reinterpret_cast<uint4*>(mo.outs[0]);
    const int32_t n_u4 = n_out >> 3;
    const int32_t base_col_u4 = bx * 16;
    const int32_t valid_u4 =
        ((bx * 128 + 128) <= n_out) ? 16 : ((n_out - bx * 128) >> 3);

    uint4* tx0 = nullptr;
    uint4* tx1 = nullptr;
    uint4* tx2 = nullptr;
    if constexpr (EpiMode == kEpiDirectPush) {
      const uint32_t slot = s_dp_slot;
      tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
      if constexpr (PushWorld == 4) {
        tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
        tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
      }
    }
    for (int32_t idx = tid; idx < BM * 16; idx += kThreads) {
      const int32_t r = idx >> 4, c8 = idx & 15, gr = m_base + r;
      if (gr < m && c8 < valid_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(&smem.sOut[r][0])[c8];
        const size_t pack =
            static_cast<size_t>(gr) * n_u4 + base_col_u4 + c8;
        out_u4[pack] = v;
        if constexpr (EpiMode == kEpiDirectPush) {
          const uint4 esc = dp_escape_u4(v);
          dp_st_vol_v4(tx0 + pack, esc);
          if constexpr (PushWorld == 4) {
            dp_st_vol_v4(tx1 + pack, esc);
            dp_st_vol_v4(tx2 + pack, esc);
          }
        }
      }
    }
  } else {
    // kEpiMultiOut: coalesced direct half2 global stores into 1..4 outputs.
    auto emit_tile = [&](const MmaAcc8& acc0, const MmaAcc8& acc1, float sc,
                         bool ok, int32_t wt_idx) {
      if (!ok) return;
      half* dst = s_out_ptr[wt_idx];
      if (dst == nullptr) return;
      const int32_t dst_stride = s_out_stride[wt_idx];
      const int32_t c_off = s_out_col0[wt_idx] + col_in_32;
      auto emit_f = [&](const MmaAcc8& acc, int32_t f_idx) {
        const int32_t gre = m_base + wm * 16 + f_idx * 8 + r_e_off;
        const int32_t gro = gre + 2;
        if (gre < m) {
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(gre) * dst_stride + c_off) =
              __floats2half2_rn(acc.v0 * sc, acc.v1 * sc);
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(gre) * dst_stride + c_off + 4) =
              __floats2half2_rn(acc.v4 * sc, acc.v5 * sc);
        }
        if (gro < m) {
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(gro) * dst_stride + c_off) =
              __floats2half2_rn(acc.v2 * sc, acc.v3 * sc);
          *reinterpret_cast<half2*>(
              dst + static_cast<size_t>(gro) * dst_stride + c_off + 4) =
              __floats2half2_rn(acc.v6 * sc, acc.v7 * sc);
        }
      };
      emit_f(acc0, 0);
      emit_f(acc1, 1);
    };
    emit_tile(c00, c10, epi_sc0, valid0, wn * 2 + 0);
    emit_tile(c01, c11, epi_sc1, valid1, wn * 2 + 1);
  }
}

// Optimal BM selection for zero-padding on key decode/spec batches:
//   M <= 64             -> BM = 64 (gy=1, 0% pad at C=8 DFlash2-7 M=64!)
//   65..80 or 129..160  -> BM = 80 (gy=1/2, 0% pad at C=16/32 MTP-4 M=80,160!)
//   81..128 or >= 161   -> BM = 64 (gy=2/3/4, 0% pad at M=128,192,256,512!)
inline int select_tiled_bm(int32_t m) {
  if ((m > 64 && m <= 80) || (m > 128 && m <= 160)) return 80;
  return 64;
}

// Adaptive SplitK selection targeting 112-160 CTAs (2 CTAs/SM on 80-SM V100):
//   - DirectPush with base_ctas >= 80 (e.g. M >= 128) keeps SK=1 (fused NVLink
//     push, zero 38 us partials round-trip, already fills all 80 SMs!).
//   - DirectPush with base_ctas <= 40 (e.g. M = 41..80): SK=4 for deep K
//     (num_k64 >= 32 -> 160 CTAs = 2 CTAs/SM!), SK=2 for short K (num_k64 >= 16
//     -> 80 CTAs, 100% L2-resident 3.27 MiB partials!).
inline int select_tiled_splitk(int32_t gx, int32_t gy, int32_t m,
                               int32_t n_partials, int32_t k, bool direct_push,
                               void* workspace, size_t workspace_bytes) {
  if (workspace == nullptr ||
      ((reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u)) {
    return 1;
  }
  const int32_t base_ctas = gx * gy;
  const int32_t num_k64 = k >> 6;
  if (direct_push && base_ctas >= 80) {
    return 1;
  }
  int sk = 1;
  if (direct_push) {
    if (base_ctas <= 40 && num_k64 >= 32) {
      sk = 4;
    } else if (base_ctas <= 56 && num_k64 >= 24) {
      sk = 3;
    } else if (base_ctas <= 80 && num_k64 >= 16) {
      sk = 2;
    }
  } else {
    if (base_ctas <= 20 && num_k64 >= 32) {
      sk = 8;
    } else if (base_ctas <= 40 && num_k64 >= 16) {
      sk = 4;
    } else if (base_ctas <= 56 && num_k64 >= 24) {
      sk = 3;
    } else if (base_ctas <= 80 && num_k64 >= 16) {
      sk = 2;
    } else if (base_ctas <= 40 && num_k64 >= 8) {
      sk = 2;
    }
  }
  while (sk > 1) {
    const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(m) *
                        static_cast<size_t>(n_partials) * sizeof(float);
    if (need <= workspace_bytes) break;
    sk = (sk == 3) ? 2 : (sk >> 1);
  }
  return sk;
}

// Non-templated SplitK reduce launcher (defined once in dense_linear_unified.cu
// so all quantization TUs share the exact same reduce kernels!).
OnecatStatus launch_dense_splitk_reduce(
    const float* partials, const MultiOutPod& mo, half* out_k16,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t sk,
    int32_t m, int32_t n_out, cudaStream_t cu_stream);

template <typename QuantTag>
OnecatStatus launch_dense_tiled_hmma_typed(
    const half* a_fp16, const MultiWeightPod& mw, const MultiOutPod& mo,
    half* out_k16, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, cudaStream_t cu_stream) {
  const int bm =
      TiledBm80Support<QuantTag>::value ? select_tiled_bm(m) : 64;
  const int gx = fuse_silu_mul ? ceil_div(n_out, 64) : ceil_div(n_out, 128);
  const int gy = ceil_div(m, bm);
  const int32_t n_part = fuse_silu_mul ? (n_out * 2) : n_out;
  const bool is_dp = (!fuse_silu_mul && (push_world == 2 || push_world == 4));
  const int sk = select_tiled_splitk(gx, gy, m, n_part, k, is_dp, workspace,
                                     workspace_bytes);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                  static_cast<unsigned>(sk));
  const unsigned threads = (bm == 80) ? 320u : 256u;
  auto* part_f32 = static_cast<float*>(workspace);

#define LAUNCH_TILED_DISPATCH(EPI_VAL, PW_VAL)                                \
  do {                                                                        \
    if constexpr (TiledBm80Support<QuantTag>::value) {                        \
      if (bm == 80) {                                                         \
        dense_tiled_hmma_sm70_kernel<QuantTag, 80, EPI_VAL, PW_VAL>           \
            <<<grid, threads, 0, cu_stream>>>(                                \
                a_fp16, mw, mo, part_f32, out_k16, mb, m, n_out, k, sk);      \
      } else {                                                                \
        dense_tiled_hmma_sm70_kernel<QuantTag, 64, EPI_VAL, PW_VAL>           \
            <<<grid, threads, 0, cu_stream>>>(                                \
                a_fp16, mw, mo, part_f32, out_k16, mb, m, n_out, k, sk);      \
      }                                                                       \
    } else {                                                                  \
      dense_tiled_hmma_sm70_kernel<QuantTag, 64, EPI_VAL, PW_VAL>             \
          <<<grid, threads, 0, cu_stream>>>(                                  \
              a_fp16, mw, mo, part_f32, out_k16, mb, m, n_out, k, sk);        \
    }                                                                         \
  } while (0)

  if (sk > 1) {
    if (fuse_silu_mul) {
      LAUNCH_TILED_DISPATCH(kEpiWritePartialsSilu, 4);
    } else {
      LAUNCH_TILED_DISPATCH(kEpiWritePartials, 4);
    }
    OnecatStatus st =
        onecat::sm70::check_kernel_launch("dense_tiled_hmma_sm70_kernel");
    if (st != ONECAT_OK) return st;
    return launch_dense_splitk_reduce(part_f32, mo, out_k16, mb, push_world,
                                      fuse_silu_mul, sk, m, n_out, cu_stream);
  }

  if (fuse_silu_mul) {
    LAUNCH_TILED_DISPATCH(kEpiSiluMul, 4);
  } else if (push_world == 4) {
    LAUNCH_TILED_DISPATCH(kEpiDirectPush, 4);
  } else if (push_world == 2) {
    LAUNCH_TILED_DISPATCH(kEpiDirectPush, 2);
  } else if (mo.num_outs > 1) {
    LAUNCH_TILED_DISPATCH(kEpiMultiOut, 4);
  } else {
    LAUNCH_TILED_DISPATCH(kEpiStandard, 4);
  }
#undef LAUNCH_TILED_DISPATCH
  return onecat::sm70::check_kernel_launch("dense_tiled_hmma_sm70_kernel");
}

// Internal cross-TU launchers exported by dense_fp8_qpn8_sota.cu &
// dense_linear_unified.cu (zero cross-TU __global__ launches!).
OnecatStatus launch_nvfp4_tiled_hmma(
    const half* a_fp16, const MultiWeightPod& mw, const MultiOutPod& mo,
    half* out_k16, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, cudaStream_t cu_stream);

OnecatStatus launch_int8_qpn8_tiled_hmma(
    const half* a_fp16, const void* codes, const void* scales_f16,
    const MultiOutPod& mo, int32_t m, int32_t total_n, int32_t k, float alpha,
    cudaStream_t cu_stream);

OnecatStatus launch_fp8_qpn8_small_m(
    const half* a_fp16, const half* a_k16, const MultiWeightPod& mw,
    const MultiOutPod& mo, half* out_k16, const half* ba_fp16_weight,
    half* out_ba, int32_t n_ba, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, bool* ba_handled, cudaStream_t cu_stream);

OnecatStatus launch_fp8_qpn8_dense(
    const half* a_fp16, const half* a_k16, const MultiWeightPod& mw,
    const MultiOutPod& mo, half* out_k16, const half* ba_fp16_weight,
    half* out_ba, int32_t n_ba, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, bool* ba_handled, cudaStream_t cu_stream);

OnecatStatus launch_wna16_bf16_tiled_hmma(
    OnecatDtype weight_dtype, int32_t wna_bits, const half* a_fp16,
    const MultiWeightPod& mw, const MultiOutPod& mo, half* out_k16,
    void* workspace, size_t workspace_bytes, DirectPushMailbox mb,
    int32_t push_world, bool fuse_silu_mul, int32_t m, int32_t n_out, int32_t k,
    cudaStream_t cu_stream);

}  // namespace onecat::sm70::dense_detail
