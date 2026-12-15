// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified Zero-Spill SM70 Quantization Weight Loaders.
//
// Single canonical device-side dequantization & HMMA884 k=16 tile-MMA library
// shared by BOTH L2 MoE (`kernels/moe/`) and L2 Dense GEMM (`kernels/gemm/`).
//
// Supported canonical tags:
//   - Fp8Qpn8Tag   : FP8 E4M3FN QPN8 + FP16*256 scales (1.016 B/p)
//   - Int8Qpn8Tag  : Signed INT8 QPN8 + FP16*128 scales (W8A16 / GPTQ-Int8 / QPN8)
//   - Nvfp4Qpn2Tag : NVFP4 E2M1 QPN2 + FP8*2^7 overflow-free scales (0.5625 B/p)
//   - Nvfp4Vec4Tag : NVFP4 E2M1 VEC4-interleaved W13/W2 + FP8*2^7 scales (0.5625 B/p)
//   - W4a16Tag     : 4-bit AWQ / GPTQ-Int4 per-group FP16 scale (+ optional zero)
//   - Fp16Bf16Tag  : Native FP16 / BF16 coalesced 16-byte loads (2.0 B/p)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include "sm70_common.cuh"

namespace onecat {
namespace sm70 {
namespace wload {

// ============================================================================
// 0. Unified HMMA884 m8n8k4 Accumulator Primitive (Zero-Spill)
// ============================================================================

__device__ __forceinline__ void mma_m8n8k4_f32(float c[8], uint32_t a0,
                                               uint32_t a1, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2_bits(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ half2 u32_as_h2(uint32_t u) {
  return *reinterpret_cast<const half2*>(&u);
}

// ============================================================================
// 1. Canonical Format Tags
// ============================================================================

struct Fp8Qpn8Tag {};
struct Int8Qpn8Tag {};
struct Nvfp4Qpn2Tag {};
struct Nvfp4Vec4Tag {};
struct W4a16Tag {};
struct Fp16Tag {};
struct Bf16Tag {};

// ============================================================================
// 2. Register-Only Dequant Primitives (8 Weights -> 4 half2s = 1 k=8 slice)
// ============================================================================

// FP8 E4M3FN x8 (QPN8 lane order) -> 4 half2s scaled by 2^-8.
// Exact for all finite normals & subnormals; cancelled by pre-scaled FP16*256.
__device__ __forceinline__ void dequant_fp8_qpn8_x8(uint2 q, half2& b0,
                                                    half2& b1, half2& b2,
                                                    half2& b3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x3F803F80u;
  const uint32_t p0 = __byte_perm(q.x, q.y, 0x0400u);
  const uint32_t p1 = __byte_perm(q.x, q.y, 0x0501u);
  const uint32_t p2 = __byte_perm(q.x, q.y, 0x0602u);
  const uint32_t p3 = __byte_perm(q.x, q.y, 0x0703u);
  b0 = u32_as_h2(((p0 << 8) & kSign) | ((p0 << 7) & kExpMant));
  b1 = u32_as_h2(((p1 << 8) & kSign) | ((p1 << 7) & kExpMant));
  b2 = u32_as_h2(((p2 << 8) & kSign) | ((p2 << 7) & kExpMant));
  b3 = u32_as_h2(((p3 << 8) & kSign) | ((p3 << 7) & kExpMant));
}

// Signed INT8 (+128 bias) QPN8 x8 -> 4 half2s scaled by 2^-7 (value / 128).
// Cancelled by pre-scaled FP16 group scale = scale * 128.0.
__device__ __forceinline__ void dequant_int8_qpn8_x8(uint2 q, half2& b0,
                                                     half2& b1, half2& b2,
                                                     half2& b3) {
  constexpr uint32_t kMask = 0x00FF00FFu;
  constexpr uint32_t kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const uint32_t p0 = (__byte_perm(q.x, q.y, 0x0400u) & kMask) | kExp8;
  const uint32_t p1 = (__byte_perm(q.x, q.y, 0x0501u) & kMask) | kExp8;
  const uint32_t p2 = (__byte_perm(q.x, q.y, 0x0602u) & kMask) | kExp8;
  const uint32_t p3 = (__byte_perm(q.x, q.y, 0x0703u) & kMask) | kExp8;
  b0 = __hsub2(u32_as_h2(p0), kNine);
  b1 = __hsub2(u32_as_h2(p1), kNine);
  b2 = __hsub2(u32_as_h2(p2), kNine);
  b3 = __hsub2(u32_as_h2(p3), kNine);
}

// NVFP4 E2M1 QPN2 x8 -> 4 half2s scaled by overflow-free `sc7` (fp8 * 2^7).
// Final epilogue multiplies accumulator by `global_scale * 128.0f`.
__device__ __forceinline__ void dequant_nvfp4_qpn2_x8(uint32_t q, half2 sc7,
                                                      half2& b0, half2& b1,
                                                      half2& b2, half2& b3) {
  dequant_e2m1x8_qpn2<true>(q, sc7, b0, b1, b2, b3);
}

// Decode 2 FP8 E4M3FN bytes packed in `s4` (pair_idx 0 -> bytes 0,1; 1 -> 2,3)
// into duplicated `fp8 * 2^7` half2s (unconditionally <= 57344, overflow-free).
__device__ __forceinline__ void decode_fp8_scale_pair_pow7(uint32_t s4,
                                                           int pair_idx,
                                                           half2& out0,
                                                           half2& out1) {
  const uint32_t p = (pair_idx == 0) ? __byte_perm(s4, 0u, 0x4140u)
                                     : __byte_perm(s4, 0u, 0x4342u);
  const uint32_t v = ((p << 8) & 0x80008000u) | ((p << 7) & 0x3F803F80u);
  constexpr uint32_t kPow15 = 0x78007800u;
  const half2 sc = __hmul2(u32_as_h2(v), u32_as_h2(kPow15));
  const uint32_t su = h2_bits(sc);
  out0 = u32_as_h2(__byte_perm(su, 0u, 0x1010u));
  out1 = u32_as_h2(__byte_perm(su, 0u, 0x3232u));
}

// W4A16 (AWQ / GPTQ-Int4) 8 unsigned 4-bit nibbles packed in QPN2 order
// [k0,k2,k4,k6,k1,k3,k5,k7] -> 4 half2s: (q - zero) * scale.
// Uses exact IEEE FP16 magic-bias conversion (0x6400 = 1024.0) with zero LUT.
__device__ __forceinline__ void dequant_u4_qpn2_x8(uint32_t packed,
                                                   half2 scale_h2,
                                                   half2 neg_zero_scaled_h2,
                                                   half2& b0, half2& b1,
                                                   half2& b2, half2& b3) {
  constexpr uint32_t kLoNib = 0x000F000Fu;
  constexpr uint32_t kBias = 0x64006400u;  // FP16 1024.0 (LSB = 1.0)
  const half2 kNegBias = __float2half2_rn(-1024.0f);
  // Extract 4 pairs of adjacent k: (k0,k1), (k2,k3), (k4,k5), (k6,k7)
  const uint32_t u0 = ((packed & 0x0000000Fu) | ((packed & 0x000F0000u))) | kBias;
  const uint32_t u1 =
      (((packed >> 4) & 0x0000000Fu) | (((packed >> 4) & 0x000F0000u))) | kBias;
  const uint32_t u2 =
      (((packed >> 8) & 0x0000000Fu) | (((packed >> 8) & 0x000F0000u))) | kBias;
  const uint32_t u3 =
      (((packed >> 12) & kLoNib)) | kBias;
  const half2 f0 = __hadd2(u32_as_h2(u0), kNegBias);
  const half2 f1 = __hadd2(u32_as_h2(u1), kNegBias);
  const half2 f2 = __hadd2(u32_as_h2(u2), kNegBias);
  const half2 f3 = __hadd2(u32_as_h2(u3), kNegBias);
  b0 = __hfma2(f0, scale_h2, neg_zero_scaled_h2);
  b1 = __hfma2(f1, scale_h2, neg_zero_scaled_h2);
  b2 = __hfma2(f2, scale_h2, neg_zero_scaled_h2);
  b3 = __hfma2(f3, scale_h2, neg_zero_scaled_h2);
}

// BF16 x8 (packed as 4 uint32_t pairs) -> 4 FP16 half2s in registers (no lmem).
__device__ __forceinline__ void dequant_bf16_x8(uint4 raw_bf16, half2& b0,
                                                half2& b1, half2& b2,
                                                half2& b3) {
  auto cvt2 = [](uint32_t pair) -> half2 {
    const uint32_t f0_u = (pair & 0x0000FFFFu) << 16;
    const uint32_t f1_u = pair & 0xFFFF0000u;
    return __floats2half2_rn(__uint_as_float(f0_u), __uint_as_float(f1_u));
  };
  b0 = cvt2(raw_bf16.x);
  b1 = cvt2(raw_bf16.y);
  b2 = cvt2(raw_bf16.z);
  b3 = cvt2(raw_bf16.w);
}

// ============================================================================
// 3. Unified k=16 HMMA884 Step Helpers (2x k=8 -> 4 m8n8k4 instructions)
// ============================================================================

__device__ __forceinline__ void mma_k16_fp8_qpn8(float c[8], uint4 q16,
                                                 uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_fp8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_fp8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_fp8_qpn8_scaled(float c[8], uint4 q16,
                                                        half2 sc2, uint4 a01,
                                                        uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_fp8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  b0 = __hmul2(b0, sc2);
  b1 = __hmul2(b1, sc2);
  b2 = __hmul2(b2, sc2);
  b3 = __hmul2(b3, sc2);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_fp8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  b0 = __hmul2(b0, sc2);
  b1 = __hmul2(b1, sc2);
  b2 = __hmul2(b2, sc2);
  b3 = __hmul2(b3, sc2);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_int8_qpn8(float c[8], uint4 q16,
                                                  uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_int8_qpn8_x8(make_uint2(q16.x, q16.y), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_int8_qpn8_x8(make_uint2(q16.z, q16.w), b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_nvfp4_qpn2(float c[8], uint32_t qx,
                                                   uint32_t qy, half2 sc7,
                                                   uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_nvfp4_qpn2_x8(qx, sc7, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_nvfp4_qpn2_x8(qy, sc7, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_u4_qpn2(float c[8], uint32_t qx,
                                                uint32_t qy, half2 sc2,
                                                half2 neg_zsc2, uint4 a01,
                                                uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_u4_qpn2_x8(qx, sc2, neg_zsc2, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_u4_qpn2_x8(qy, sc2, neg_zsc2, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void mma_k16_fp16(float c[8], uint4 w01, uint4 w23,
                                             uint4 a01, uint4 a23) {
  mma_m8n8k4_f32(c, a01.x, a01.y, w01.x, w01.y);
  mma_m8n8k4_f32(c, a01.z, a01.w, w01.z, w01.w);
  mma_m8n8k4_f32(c, a23.x, a23.y, w23.x, w23.y);
  mma_m8n8k4_f32(c, a23.z, a23.w, w23.z, w23.w);
}

__device__ __forceinline__ void mma_k16_bf16(float c[8], uint4 w01, uint4 w23,
                                             uint4 a01, uint4 a23) {
  half2 b0, b1, b2, b3;
  dequant_bf16_x8(w01, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a01.x, a01.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a01.z, a01.w, h2_bits(b2), h2_bits(b3));
  dequant_bf16_x8(w23, b0, b1, b2, b3);
  mma_m8n8k4_f32(c, a23.x, a23.y, h2_bits(b0), h2_bits(b1));
  mma_m8n8k4_f32(c, a23.z, a23.w, h2_bits(b2), h2_bits(b3));
}

}  // namespace wload
}  // namespace sm70
}  // namespace onecat
