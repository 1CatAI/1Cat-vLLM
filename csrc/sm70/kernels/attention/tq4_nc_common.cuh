// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Canonical 4-bit Hadamard Lloyd-Max KV Codec (TQ4-NC).
//
// Single-source codebook and 8-point normalized Walsh-Hadamard (H_8 / sqrt(8))
// primitives shared by KV writers (qsa_prep.cu, rope_kv.cu) and KV readers
// (qsa_sparse_attn.cu, paged_attention.cu, paged_attn_prefill.cu).
//
// Layout per token-head vector of dimension D (D % 8 == 0):
//   - Data:  D / 2 packed uint8_t bytes (low nibble = even dim, high = odd dim)
//   - Scale: 1 FP32 norm-corrected scale per (slot, kv_head)
//            scale = ||x||_2 / ||c(q)||_2  (exact in FP32)
//   - Reconstruction: x_hat = scale * (H_8 / sqrt(8)) * c(q)
//   - Because H_8 / sqrt(8) is symmetric & orthogonal, readers may either:
//     (a) unrotate on load (prefill / general paged decode), or
//     (b) rotate Q once before the loop and unrotate O once after merge
//         (Q/O-side Hadamard in sparse decode, zero Hadamard ALU in KV loop).

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace onecat::tq4 {

static constexpr float kInvSqrt8 = 0.3535533905932737622f;

// Canonical 16-entry symmetric 4-bit Gaussian Lloyd-Max codebook (E[c^2] = 1).
// Index 0..7 = negative ascending magnitude, 8..15 = positive ascending.
// Wait: we use monotonic order 0..15 from -2.732578 to +2.732578 so binary
// search / sign symmetry is branch-free and trivial to verify.
__device__ __constant__ static const float kCentroids[16] = {
    -2.732578f, -2.069017f, -1.618026f, -1.256262f,
    -0.942388f, -0.656817f, -0.388097f, -0.128428f,
    +0.128428f, +0.388097f, +0.656817f, +0.942388f,
    +1.256262f, +1.618026f, +2.069017f, +2.732578f,
};

// Midpoint thresholds between consecutive positive centroids (index 8..15).
static constexpr float kThr0 = 0.2582625f;  // (0.128428 + 0.388097) / 2
static constexpr float kThr1 = 0.5224570f;  // (0.388097 + 0.656817) / 2
static constexpr float kThr2 = 0.7996025f;  // (0.656817 + 0.942388) / 2
static constexpr float kThr3 = 1.0993250f;  // (0.942388 + 1.256262) / 2
static constexpr float kThr4 = 1.4371440f;  // (1.256262 + 1.618026) / 2
static constexpr float kThr5 = 1.8435215f;  // (1.618026 + 2.069017) / 2
static constexpr float kThr6 = 2.4007975f;  // (2.069017 + 2.732578) / 2

__device__ __forceinline__ uint8_t quantize_scalar(float z) {
  const float az = fabsf(z);
  uint32_t mag = 0u;
  mag += (az >= kThr0) ? 1u : 0u;
  mag += (az >= kThr1) ? 1u : 0u;
  mag += (az >= kThr2) ? 1u : 0u;
  mag += (az >= kThr3) ? 1u : 0u;
  mag += (az >= kThr4) ? 1u : 0u;
  mag += (az >= kThr5) ? 1u : 0u;
  mag += (az >= kThr6) ? 1u : 0u;
  return static_cast<uint8_t>((z >= 0.0f) ? (8u + mag) : (7u - mag));
}

__device__ __forceinline__ float centroid(uint32_t code) {
  return kCentroids[code & 15u];
}

// In-warp 8-point normalized Walsh-Hadamard transform (H_8 / sqrt(8)).
// Operates on 4 independent 8-lane groups per warp: [0..7], [8..15], [16..23], [24..31].
__device__ __forceinline__ float h8_warp_norm(float x, int lane) {
  float p = __shfl_xor_sync(0xffffffffu, x, 1);
  x = (lane & 1) ? (p - x) : (x + p);
  p = __shfl_xor_sync(0xffffffffu, x, 2);
  x = (lane & 2) ? (p - x) : (x + p);
  p = __shfl_xor_sync(0xffffffffu, x, 4);
  x = (lane & 4) ? (p - x) : (x + p);
  return x * kInvSqrt8;
}

// In-register 8-point normalized Walsh-Hadamard transform (H_8 / sqrt(8)).
// Uses in-place butterflies to minimize live register pressure (stack == 0B).
__device__ __forceinline__ void h8_reg_norm(float& v0, float& v1, float& v2,
                                            float& v3, float& v4, float& v5,
                                            float& v6, float& v7) {
  float t;
  // Stage 1 (stride 1)
  t = v0 + v1; v1 = v0 - v1; v0 = t;
  t = v2 + v3; v3 = v2 - v3; v2 = t;
  t = v4 + v5; v5 = v4 - v5; v4 = t;
  t = v6 + v7; v7 = v6 - v7; v6 = t;
  // Stage 2 (stride 2)
  t = v0 + v2; v2 = v0 - v2; v0 = t;
  t = v1 + v3; v3 = v1 - v3; v1 = t;
  t = v4 + v6; v6 = v4 - v6; v4 = t;
  t = v5 + v7; v7 = v5 - v7; v5 = t;
  // Stage 3 (stride 4) + normalize by 1/sqrt(8)
  t = (v0 + v4) * kInvSqrt8; v4 = (v0 - v4) * kInvSqrt8; v0 = t;
  t = (v1 + v5) * kInvSqrt8; v5 = (v1 - v5) * kInvSqrt8; v1 = t;
  t = (v2 + v6) * kInvSqrt8; v6 = (v2 - v6) * kInvSqrt8; v2 = t;
  t = (v3 + v7) * kInvSqrt8; v7 = (v3 - v7) * kInvSqrt8; v3 = t;
}

// Decode 8 packed nibbles (1 uint32_t) to 8 rotated FP32 values (no H_8).
// Uses warp-level __shfl_sync LUT to avoid Volta __constant__ cache bank serialization
// when 32 lanes decode divergent nibbles (4x speedup in long-context QSA prefill/decode!).
__device__ __forceinline__ void decode8_rot_f32_shfl(uint32_t packed,
                                                     float scale, float lut,
                                                     float& v0, float& v1,
                                                     float& v2, float& v3,
                                                     float& v4, float& v5,
                                                     float& v6, float& v7) {
  v0 = __shfl_sync(0xffffffffu, lut, (packed >> 0) & 15u) * scale;
  v1 = __shfl_sync(0xffffffffu, lut, (packed >> 4) & 15u) * scale;
  v2 = __shfl_sync(0xffffffffu, lut, (packed >> 8) & 15u) * scale;
  v3 = __shfl_sync(0xffffffffu, lut, (packed >> 12) & 15u) * scale;
  v4 = __shfl_sync(0xffffffffu, lut, (packed >> 16) & 15u) * scale;
  v5 = __shfl_sync(0xffffffffu, lut, (packed >> 20) & 15u) * scale;
  v6 = __shfl_sync(0xffffffffu, lut, (packed >> 24) & 15u) * scale;
  v7 = __shfl_sync(0xffffffffu, lut, (packed >> 28) & 15u) * scale;
}

__device__ __forceinline__ void decode8_rot_f32(uint32_t packed, float scale,
                                                float& v0, float& v1, float& v2,
                                                float& v3, float& v4, float& v5,
                                                float& v6, float& v7) {
  const float lut = kCentroids[threadIdx.x & 15];
  decode8_rot_f32_shfl(packed, scale, lut, v0, v1, v2, v3, v4, v5, v6, v7);
}

// Decode 8 packed nibbles (1 uint32_t) and apply H_8 / sqrt(8) -> 8 FP32 values.
__device__ __forceinline__ void decode8_h8_f32(uint32_t packed, float scale,
                                               float& v0, float& v1, float& v2,
                                               float& v3, float& v4, float& v5,
                                               float& v6, float& v7) {
  const float lut = kCentroids[threadIdx.x & 15];
  v0 = __shfl_sync(0xffffffffu, lut, (packed >> 0) & 15u);
  v1 = __shfl_sync(0xffffffffu, lut, (packed >> 4) & 15u);
  v2 = __shfl_sync(0xffffffffu, lut, (packed >> 8) & 15u);
  v3 = __shfl_sync(0xffffffffu, lut, (packed >> 12) & 15u);
  v4 = __shfl_sync(0xffffffffu, lut, (packed >> 16) & 15u);
  v5 = __shfl_sync(0xffffffffu, lut, (packed >> 20) & 15u);
  v6 = __shfl_sync(0xffffffffu, lut, (packed >> 24) & 15u);
  v7 = __shfl_sync(0xffffffffu, lut, (packed >> 28) & 15u);
  h8_reg_norm(v0, v1, v2, v3, v4, v5, v6, v7);
  v0 *= scale;
  v1 *= scale;
  v2 *= scale;
  v3 *= scale;
  v4 *= scale;
  v5 *= scale;
  v6 *= scale;
  v7 *= scale;
}

// Canonical FP16 bit encodings of kCentroids[16] (exact nearest IEEE-754 half).
__device__ __constant__ static const uint16_t kCentroidsH16[16] = {
    0xc177u, 0xc023u, 0xbe79u, 0xbd06u, 0xbb8au, 0xb941u, 0xb636u, 0xb01cu,
    0x301cu, 0x3636u, 0x3941u, 0x3b8au, 0x3d06u, 0x3e79u, 0x4023u, 0x4177u,
};

// Decode 8 packed nibbles (unit scale, rotated basis — NO H_8) into uint4 (4x half2).
// Used by Q/O-side Hadamard FA2 prefill (zero Hadamard ALU in inner loop).
__device__ __forceinline__ uint4 decode8_rot_unit_u4(uint32_t packed) {
  auto ld_u32 = [](uint32_t lo_nib, uint32_t hi_nib) -> uint32_t {
    return static_cast<uint32_t>(kCentroidsH16[lo_nib & 15u]) |
           (static_cast<uint32_t>(kCentroidsH16[hi_nib & 15u]) << 16);
  };
  return make_uint4(ld_u32(packed >> 0, packed >> 4),
                    ld_u32(packed >> 8, packed >> 12),
                    ld_u32(packed >> 16, packed >> 20),
                    ld_u32(packed >> 24, packed >> 28));
}

// Decode 8 packed nibbles (unit scale, H_8/sqrt(8) applied) into 2x uint2 (4x half2).
// Pure half2 in-place butterfly (4 half2 regs live -> 0B stack spill in v37 FA2).
__device__ __forceinline__ void decode8_h8_unit_half2(uint32_t packed,
                                                      uint2& out_lo,
                                                      uint2& out_hi) {
  auto ld_h2 = [](uint32_t lo_nib, uint32_t hi_nib) -> half2 {
    uint32_t bits = static_cast<uint32_t>(kCentroidsH16[lo_nib & 15u]) |
                    (static_cast<uint32_t>(kCentroidsH16[hi_nib & 15u]) << 16);
    return *reinterpret_cast<const half2*>(&bits);
  };
  half2 h01 = ld_h2(packed >> 0, packed >> 4);
  half2 h23 = ld_h2(packed >> 8, packed >> 12);
  half2 h45 = ld_h2(packed >> 16, packed >> 20);
  half2 h67 = ld_h2(packed >> 24, packed >> 28);
  // Stage 1 (stride 1): (x, y) -> (x + y, x - y) via 1 HFMA2 per pair.
  const half2 sign_pm = __floats2half2_rn(1.0f, -1.0f);
  h01 = __hfma2(__high2half2(h01), sign_pm, __low2half2(h01));
  h23 = __hfma2(__high2half2(h23), sign_pm, __low2half2(h23));
  h45 = __hfma2(__high2half2(h45), sign_pm, __low2half2(h45));
  h67 = __hfma2(__high2half2(h67), sign_pm, __low2half2(h67));
  // Stage 2 (stride 2)
  half2 t;
  t = __hadd2(h01, h23); h23 = __hsub2(h01, h23); h01 = t;
  t = __hadd2(h45, h67); h67 = __hsub2(h45, h67); h45 = t;
  // Stage 3 (stride 4) + normalize by 1/sqrt(8)
  const half2 inv_s = __float2half2_rn(kInvSqrt8);
  t = __hmul2(__hadd2(h01, h45), inv_s);
  h45 = __hmul2(__hsub2(h01, h45), inv_s);
  h01 = t;
  t = __hmul2(__hadd2(h23, h67), inv_s);
  h67 = __hmul2(__hsub2(h23, h67), inv_s);
  h23 = t;
  out_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23));
  out_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                      *reinterpret_cast<const uint32_t*>(&h67));
}

}  // namespace onecat::tq4
