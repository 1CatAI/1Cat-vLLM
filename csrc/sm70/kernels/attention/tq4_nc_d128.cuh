// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Canonical D=128 TurboQuant TQ4-NC (128-pt Hadamard + 4-bit Lloyd-Max + Norm Correction).
//
// Single-source-of-truth 16-entry N(0,1) Lloyd-Max codebook, exact 32-lane warp FWHT-128
// (2 local butterflies + 5 __shfl_xor_sync butterflies, zero SMEM, zero spills), and Q/O-side
// Hadamard helpers for zero-Hadamard-ALU inner attention loops.

#pragma once

#include <cmath>
#include <cstdint>

namespace onecat {
namespace sm70 {
namespace tq4_d128 {

// Canonical 16-entry Lloyd-Max N(0,1) centroids in monotonic ascending order (nibbles 0..15).
__device__ __constant__ float kLloydMax4[16] = {
    -2.732593f, -2.069017f, -1.618040f, -1.256213f,
    -0.942347f, -0.656789f, -0.388090f, -0.128428f,
     0.128428f,  0.388090f,  0.656789f,  0.942347f,
     1.256213f,  1.618040f,  2.069017f,  2.732593f,
};

// Exact 1/sqrt(128) and sqrt(128) constants.
static constexpr float kInvSqrt128 = 0.08838834764831844f;
static constexpr float kSqrt128 = 11.313708498984761f;

// Exact 128-point orthonormal Walsh-Hadamard transform across one warp (32 lanes x 4 dims:
// lane+0, lane+32, lane+64, lane+96). Orthonormal & self-inverse: W(W(x)) == x.
__device__ __forceinline__ void fwht128_warp_ortho(float& v0, float& v1,
                                                   float& v2, float& v3) {
  // Stage 1-2: local H_4 across strides 32 and 64.
  float a0 = v0 + v1;
  float a1 = v0 - v1;
  float a2 = v2 + v3;
  float a3 = v2 - v3;
  v0 = a0 + a2;
  v2 = a0 - a2;
  v1 = a1 + a3;
  v3 = a1 - a3;

  // Stages 3-7: warp H_32 across lanes (masks 1, 2, 4, 8, 16).
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
    const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
    v0 = (lane & mask) ? (p0 - v0) : (v0 + p0);
    v1 = (lane & mask) ? (p1 - v1) : (v1 + p1);
    v2 = (lane & mask) ? (p2 - v2) : (v2 + p2);
    v3 = (lane & mask) ? (p3 - v3) : (v3 + p3);
    (void)sgn;
  }

  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

// Nearest-centroid 4-bit Lloyd-Max quantizer (exact binary search on midpoints of kLloydMax4).
__device__ __forceinline__ uint8_t quantize_lloyd_max4(float x) {
  int lo = 0;
  int hi = 15;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int mid = (lo + hi) >> 1;
    const float thr = 0.5f * (kLloydMax4[mid] + kLloydMax4[mid + 1]);
    if (x > thr) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint8_t>(lo);
}

// Decodes one 4-bit nibble from packed [num_slots, 64] storage + per-vector FP32 scale.
// Packing layout: byte b = (d >> 1) holds low nibble = d even, high nibble = d odd.
__device__ __forceinline__ float load_tq4_d128_elem(
    const void* __restrict__ cache, const float* __restrict__ scales,
    int64_t slot_head_idx, int32_t d) {
  const auto* bytes = static_cast<const uint8_t*>(cache);
  const uint8_t packed = bytes[slot_head_idx * 64LL + (d >> 1)];
  const uint8_t nib = (d & 1) ? (packed >> 4) : (packed & 0x0Fu);
  return kLloydMax4[nib] * scales[slot_head_idx];
}

// Warp-level encoder for one D=128 vector held as (v0, v1, v2, v3) at (lane+0, 32, 64, 96).
// Writes 64 packed bytes into `dst_bytes` and exact norm-corrected FP32 scale into `*dst_scale`.
__device__ __forceinline__ void encode_tq4_d128_warp(
    float v0, float v1, float v2, float v3, uint8_t* __restrict__ dst_bytes,
    float* __restrict__ dst_scale) {
  const int lane = threadIdx.x & 31;
  // 1. Orthonormal 128-pt Hadamard rotation.
  fwht128_warp_ortho(v0, v1, v2, v3);

  // 2. Compute ||y||_2 (equals ||x||_2 by orthogonality).
  float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, off);
  }
  const float norm = sqrtf(ss);
  const float inv_sigma = (norm > 1e-12f) ? (kSqrt128 / norm) : 0.0f;

  // 3. Quantize unit-variance coordinates z_d = sqrt(128) * y_d / ||y||_2.
  const uint8_t q0 = quantize_lloyd_max4(v0 * inv_sigma);
  const uint8_t q1 = quantize_lloyd_max4(v1 * inv_sigma);
  const uint8_t q2 = quantize_lloyd_max4(v2 * inv_sigma);
  const uint8_t q3 = quantize_lloyd_max4(v3 * inv_sigma);

  // 4. Compute exact norm-corrected scale: s = ||y||_2 / ||c(q)||_2.
  const float c0 = kLloydMax4[q0];
  const float c1 = kLloydMax4[q1];
  const float c2 = kLloydMax4[q2];
  const float c3 = kLloydMax4[q3];
  float css = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    css += __shfl_xor_sync(0xffffffffu, css, off);
  }
  const float scale = (norm > 1e-12f && css > 1e-12f) ? (norm / sqrtf(css)) : 0.0f;
  if (lane == 0) {
    *dst_scale = scale;
  }

  // 5. Pack adjacent pairs (even lane, odd lane) -> 64 bytes:
  //    d = lane + 0/32/64/96: even lane pairs with lane+1 via __shfl_xor_sync(1).
  const uint8_t p0_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, q0, 1));
  const uint8_t p1_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, q1, 1));
  const uint8_t p2_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, q2, 1));
  const uint8_t p3_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, q3, 1));
  if ((lane & 1) == 0) {
    const int pair = lane >> 1;  // 0..15
    dst_bytes[pair + 0] = static_cast<uint8_t>(q0 | (p0_hi << 4));
    dst_bytes[pair + 16] = static_cast<uint8_t>(q1 | (p1_hi << 4));
    dst_bytes[pair + 32] = static_cast<uint8_t>(q2 | (p2_hi << 4));
    dst_bytes[pair + 48] = static_cast<uint8_t>(q3 | (p3_hi << 4));
  }
}

}  // namespace tq4_d128
}  // namespace sm70
}  // namespace onecat
