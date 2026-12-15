// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Common SM70 Device/Host Utilities.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory stack spills (lmem == 0) across all helpers.
#pragma once

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "../../runtime/internal.hpp"

namespace onecat {
namespace sm70 {

// ============================================================================
// Integer Math & Error Helpers
// ============================================================================

template <typename T>
__host__ __device__ __forceinline__ T ceil_div(T a, T b) {
  return (a + b - static_cast<T>(1)) / b;
}

inline size_t align_up_size(size_t val, size_t align) {
  return (val + align - 1u) & ~(align - 1u);
}

inline OnecatStatus check_cublas(cublasStatus_t status, const char* what) {
  return onecat::detail::check_cublas(status, what, 0);
}

inline OnecatStatus check_kernel_launch(const char* what) {
  return onecat::detail::check_cuda(cudaGetLastError(), what, 0);
}

inline int resolve_device(OnecatSession sess, OnecatStream stream) {
  const int dev = onecat::detail::unwrap_device(sess);
  return (dev >= 0) ? dev : onecat::detail::unwrap_stream_device(stream);
}

// ============================================================================
// Exact FP4 E2M1 Conversion (Zero LUT, Zero Local Memory)
//
// IEEE/OCP FP4 E2M1 bit layout (4-bit nibble c in [0..15]):
//   bit 3   : sign (0 = +, 1 = -)
//   bits 2:0: magnitude -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}
//
// Raw compressed-tensors NVFP4 byte packing:
//   low  nibble (byte & 0x0F) -> even k
//   high nibble (byte >> 4)   -> odd  k
// ============================================================================

inline constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Branchless bit-exact E2M1 nibble -> FP32.
// On SM70 device: places sign at FP16 bit 15 and 3-bit mag at FP16 bits 11:9,
// producing exact E2M1 * 2^-14 (including subnormal 0x0200 = 0.5 * 2^-14),
// then multiplies by 2^14 (FP16 0x7400 = 16384.0) with zero rounding error.
__host__ __device__ __forceinline__ float e2m1_to_f32(uint8_t nibble) {
#ifdef __CUDA_ARCH__
  const uint32_t c = static_cast<uint32_t>(nibble) & 0x0Fu;
  const uint16_t raw =
      static_cast<uint16_t>(((c & 8u) << 12) | ((c & 7u) << 9));
  const half val = __hmul(__ushort_as_half(raw), __ushort_as_half(0x7400u));
  return __half2float(val);
#else
  return kE2M1Lut[nibble & 0x0Fu];
#endif
}

// Decode 2 E2M1 nibbles packed in one RAW byte (lo=even k, hi=odd k) to half2,
// scaled by `scale_h2` (which holds FP8 group scale in FP16 normal range).
__device__ __forceinline__ half2 dequant_e2m1_raw_byte_h2(uint8_t byte,
                                                          half2 scale_h2) {
  const uint32_t lo = static_cast<uint32_t>(byte) & 0x0Fu;
  const uint32_t hi = (static_cast<uint32_t>(byte) >> 4) & 0x0Fu;
  const uint32_t h0 = ((lo & 8u) << 12) | ((lo & 7u) << 9);
  const uint32_t h1 = ((hi & 8u) << 12) | ((hi & 7u) << 9);
  const uint32_t packed = h0 | (h1 << 16);
  const half2 raw = *reinterpret_cast<const half2*>(&packed);
  const uint32_t k16384_bits = 0x74007400u;
  const half2 code =
      __hmul2(raw, *reinterpret_cast<const half2*>(&k16384_bits));
  return __hmul2(code, scale_h2);
}

// Decode 8 QPN2-ordered E2M1 nibbles [k0,k2,k4,k6,k1,k3,k5,k7] in a uint32_t
// into 4 adjacent-k half2 pairs [(k0,k1), (k2,k3), (k4,k5), (k6,k7)] scaled by
// `scale_h2`. Uses explicit scalar outputs to guarantee zero lmem spill.
//
// When RebiasedScale == false (default):
//   `scale_h2` holds the un-rebiased group scale; each raw E2M1*2^-14 pair is
//   multiplied by 16384.0 (2^14) and then by `scale_h2`.
// When RebiasedScale == true:
//   `scale_h2` ALREADY carries the power-of-two rebias (either
//   `fp8_e4m3_to_half2_pow7_dup(b)` == fp8 * 2^7, leaving an exact 2^-7 factor
//   compensated by * 128.0f in the FP32 epilogue, OR `eff_scale * 2^14` when
//   |eff_scale| <= 65504.0f / 16384.0f). Cuts __hmul2 count in half (4 vs 8).
template <bool RebiasedScale = false>
__device__ __forceinline__ void dequant_e2m1x8_qpn2(uint32_t packed,
                                                    half2 scale_h2, half2& out0,
                                                    half2& out1, half2& out2,
                                                    half2& out3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x0E000E00u;

  const uint32_t v0 = ((packed << 12) & kSign) | ((packed << 9) & kExpMant);
  const uint32_t v1 = ((packed << 8) & kSign) | ((packed << 5) & kExpMant);
  const uint32_t v2 = ((packed << 4) & kSign) | ((packed << 1) & kExpMant);
  const uint32_t v3 = (packed & kSign) | ((packed >> 3) & kExpMant);

  if constexpr (RebiasedScale) {
    out0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale_h2);
    out1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale_h2);
    out2 = __hmul2(*reinterpret_cast<const half2*>(&v2), scale_h2);
    out3 = __hmul2(*reinterpret_cast<const half2*>(&v3), scale_h2);
  } else {
    const uint32_t k16384_bits = 0x74007400u;
    const half2 k16384 = *reinterpret_cast<const half2*>(&k16384_bits);
    out0 = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&v0), k16384),
                   scale_h2);
    out1 = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&v1), k16384),
                   scale_h2);
    out2 = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&v2), k16384),
                   scale_h2);
    out3 = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&v3), k16384),
                   scale_h2);
  }
}

// ============================================================================
// Exact OCP FP8 E4M3FN Conversion (Zero LUT, Zero Local Memory)
//
// Format: 1 sign, 4 exponent (bias 7), 3 mantissa. Finite + NaN (no Inf).
//   exp == 0           : (-1)^s * mant * 2^-9 (subnormals & +/-0.0)
//   exp == 1..14       : (-1)^s * (1 + mant/8) * 2^(exp - 7)
//   exp == 15, m <= 6  : (-1)^s * (1 + mant/8) * 2^8 (max finite = +/-448.0)
//   exp == 15, m == 7  : NaN (0x7F / 0xFF)
//
// Shifting ((b & 0x80) << 8) | ((b & 0x7F) << 7) yields exact value / 256.0
// in IEEE FP16 for all 254 finite E4M3FN encodings (including subnormals!).
// ============================================================================

__host__ __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#ifdef __CUDA_ARCH__
  if ((b & 0x7Fu) == 0x7Fu) {
    return __int_as_float(0x7FC00000);
  }
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  // 0x5C00 is IEEE FP16 256.0 (exp = 15 + 8 = 23 = 0b10111, mant = 0).
  return __half2float(__hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u)));
#else
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  if (e == 0x0Fu && m == 0x07u) {
    const uint32_t qnan = 0x7FC00000u;
    float out;
    std::memcpy(&out, &qnan, sizeof(out));
    return out;
  }
  uint32_t bits = 0u;
  if (e == 0u) {
    if (m == 0u) {
      bits = s << 31;
    } else {
      // Subnormal: m * 2^-9
      uint32_t mm = m;
      int shift = 0;
      while ((mm & 0x08u) == 0u) {
        mm <<= 1;
        ++shift;
      }
      const uint32_t exp32 = static_cast<uint32_t>(127 - 6 - shift);
      bits = (s << 31) | (exp32 << 23) | ((mm & 0x07u) << 20);
    }
  } else {
    const uint32_t exp32 = e + (127u - 7u);
    bits = (s << 31) | (exp32 << 23) | (m << 20);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ half fp8_e4m3_to_half(uint8_t b) {
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u));
}

__device__ __forceinline__ half2 fp8_e4m3_to_half2_dup(uint8_t b) {
  const half h = fp8_e4m3_to_half(b);
  return __halves2half2(h, h);
}

// Exact FP8 E4M3FN -> FP16 scaled by 2^7 (= 128.0) with ZERO overflow across
// all 256 possible uint8_t bytes (448 * 128 = 57344 <= 65504; even reserved
// 0x7F -> 480 * 128 = 61440 <= 65504).
// Paired with `dequant_e2m1x8_qpn2<true>(packed, sc7, ...)` yields exact
// `e2m1 * fp8 * 2^-7` in a single __hmul2 per pair (zero rounding loss across
// all 4,064 finite (E2M1, E4M3FN) pairs and valid for ANY global_scale);
// caller multiplies the FP32 epilogue accumulator by `global_scale * 128.0f`.
__device__ __forceinline__ half fp8_e4m3_to_half_pow7(uint8_t b) {
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  // 0x7800 is IEEE FP16 32768.0 (2^15). Since hb == fp8 * 2^-8,
  // hb * 2^15 == fp8 * 2^7.
  return __hmul(__ushort_as_half(hb), __ushort_as_half(0x7800u));
}

__device__ __forceinline__ half2 fp8_e4m3_to_half2_pow7_dup(uint8_t b) {
  const half h = fp8_e4m3_to_half_pow7(b);
  return __halves2half2(h, h);
}

// Convert 4 contiguous linear FP8 E4M3FN bytes [b0, b1, b2, b3] into two
// half2 pairs (b0/256, b1/256) and (b2/256, b3/256) with zero FP mul.
// Callers fold * 256.0f into the FP32 block scale.
__device__ __forceinline__ void fp8x4_linear_to_half2x2_unscaled(
    uint32_t packed4, half2& h01, half2& h23) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x3F803F80u;
  const uint32_t p01 = __byte_perm(packed4, 0u, 0x4140u);
  const uint32_t p23 = __byte_perm(packed4, 0u, 0x4342u);
  const uint32_t v01 = ((p01 << 8) & kSign) | ((p01 << 7) & kExpMant);
  const uint32_t v23 = ((p23 << 8) & kSign) | ((p23 << 7) & kExpMant);
  h01 = *reinterpret_cast<const half2*>(&v01);
  h23 = *reinterpret_cast<const half2*>(&v23);
}

// Convert 8 QPN8-interleaved FP8 E4M3FN bytes in uint2 (q.x = even k, q.y = odd
// k) into 4 half2 pairs [(k0,k1), (k2,k3), (k4,k5), (k6,k7)] divided by 256.0.
__device__ __forceinline__ void fp8x8_qpn8_to_half2x4_unscaled(
    uint2 q, half2& h0, half2& h1, half2& h2, half2& h3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x3F803F80u;
  const uint32_t p0 = __byte_perm(q.x, q.y, 0x0400u);
  const uint32_t p1 = __byte_perm(q.x, q.y, 0x0501u);
  const uint32_t p2 = __byte_perm(q.x, q.y, 0x0602u);
  const uint32_t p3 = __byte_perm(q.x, q.y, 0x0703u);
  const uint32_t v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExpMant);
  const uint32_t v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExpMant);
  const uint32_t v2 = ((p2 << 8) & kSign) | ((p2 << 7) & kExpMant);
  const uint32_t v3 = ((p3 << 8) & kSign) | ((p3 << 7) & kExpMant);
  h0 = *reinterpret_cast<const half2*>(&v0);
  h1 = *reinterpret_cast<const half2*>(&v1);
  h2 = *reinterpret_cast<const half2*>(&v2);
  h3 = *reinterpret_cast<const half2*>(&v3);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32_zero_nan(uint8_t b) {
  if ((b & 0x7Fu) == 0x7Fu) {
    return 0.0f;
  }
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __half2float(__hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u)));
}

// ============================================================================
// Exact BF16 <-> FP32 Conversion Helpers (SM70 Software Emulation, lmem == 0)
// ============================================================================

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float out;
  std::memcpy(&out, &u, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ void bf16x2_to_f32x2(uint32_t packed, float& lo,
                                                float& hi) {
  lo = __uint_as_float((packed & 0xFFFFu) << 16);
  hi = __uint_as_float(packed & 0xFFFF0000u);
}

// IEEE Round-to-Nearest-Even FP32 -> BF16 (kept in FP32 carrier with lower 16b zero).
__device__ __forceinline__ float round_f32_to_bf16_rne(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(rounded);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_rne(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(rounded >> 16);
}

// Order-preserving IEEE FP32 -> uint32 mapping for radix top-K / bitonic sort.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (isnan(f)) {
    f = -INFINITY;
  } else if (f == 0.0f) {
    f = 0.0f;
  }
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

// ============================================================================
// Exact OCP MXFP4 UE8M0 Block Scale -> FP32 (Zero LUT, Zero Lmem)
//
// UE8M0 represents 2^(b - 127) for b in [0..254], and NaN for b == 255.
// ============================================================================

__host__ __device__ __forceinline__ float e8m0_to_f32(uint8_t b) {
  const uint32_t bits =
      (b == 255u)
          ? 0x7FC00000u
          : ((b == 0u) ? 0x00400000u : (static_cast<uint32_t>(b) << 23));
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

// ============================================================================
// Warp & Block Reduction Primitives (SM70-safe, Zero Local Memory)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, mask));
  }
  return val;
}

__device__ __forceinline__ bool argmax_is_better(float val, int32_t idx,
                                                 float best_val,
                                                 int32_t best_idx) {
  if (isnan(val)) {
    return false;
  }
  if (best_idx < 0) {
    return true;
  }
  return (val > best_val) || (val == best_val && idx < best_idx);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float o_val = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    const int32_t o_idx = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (argmax_is_better(o_val, o_idx, val, idx)) {
      val = o_val;
      idx = o_idx;
    }
  }
}

// Broadcasts block sum to all threads in block. Requires `smem[kWarps]`.
template <int kWarps>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < kWarps) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      smem[0] = total;
    }
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

// Broadcasts block max to all threads in block. Requires `smem[kWarps]`.
template <int kWarps>
__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = warp_reduce_max(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  float best = -INFINITY;
  if (warp == 0) {
    best = (lane < kWarps) ? smem[lane] : -INFINITY;
    best = warp_reduce_max(best);
    if (lane == 0) {
      smem[0] = best;
    }
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

// ============================================================================
// Exact FP32 Activations & SwiGLU Clamping (Matches DSv4.1 / fused_moe)
// ============================================================================

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  if (x > 20.0f) {
    return x;
  }
  if (x < -20.0f) {
    return expf(x);
  }
  return logf(1.0f + expf(x));
}

// Exact tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//                       = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kNegTwoSqrt2OverPi = -1.5957691216057308f;
  constexpr float kCoeff = 0.044715f;
  const float neg2z = kNegTwoSqrt2OverPi * fmaf(kCoeff * x * x, x, x);
  return x / (1.0f + expf(neg2z));
}

// Exact semantics of swiglu_limit_func (fused_moe/utils.py):
// When limit > 0: gate <= limit (upper clamp only), -limit <= up <= limit.
// Uses comparisons (not fminf/fmaxf) to preserve NaN identically to
// torch.clamp.
__device__ __forceinline__ void apply_swiglu_limit(float& gate, float& up,
                                                   float limit) {
  if (limit > 0.0f) {
    gate = (gate > limit) ? limit : gate;
    up = (up > limit) ? limit : ((up < -limit) ? -limit : up);
  }
}

__device__ __forceinline__ float moe_gated_act_f32(float gate, float up,
                                                   int32_t activation) {
  return (activation == ONECAT_MOE_ACT_GEGLU) ? (gelu_tanh_f32(gate) * up)
                                              : (silu_f32(gate) * up);
}

// ============================================================================
// SM70 QPN2 / QPN8 Layout Mapping & Volta HMMA884 Primitive
// ============================================================================

__host__ __device__ __forceinline__ int qpn2_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__host__ __device__ __forceinline__ int qpn2_lane_from_col(int col) {
  return ((col & 24) >> 1) | (col & 3) | ((col & 4) << 2);
}

// Physical nibble index [0..15] -> logical k [0..15] within K=16 group.
// Nibbles per K=8 word are ordered [0, 2, 4, 6, 1, 3, 5, 7].
__host__ __device__ __forceinline__ int qpn2_logical_k(int physical_k) {
  const int local = physical_k & 7;
  return (physical_k & 8) + ((local & 3) << 1) + (local >> 2);
}

__host__ __device__ __forceinline__ int qpn2_physical_k(int logical_k) {
  const int local = logical_k & 7;
  return (logical_k & 8) + ((local & 1) << 2) + (local >> 1);
}

__host__ __device__ __forceinline__ int qpn8_col_from_lane(int lane) {
  return qpn2_col_from_lane(lane);
}

__host__ __device__ __forceinline__ int qpn8_lane_from_col(int col) {
  return qpn2_lane_from_col(col);
}

__host__ __device__ __forceinline__ int qpn8_physical_k(int logical_k) {
  return qpn2_physical_k(logical_k);
}

// Standalone QPN2 / TurboMind B/Pack1 code reader (zero external deps).
// QPN2 stores [N/32, K/16, lane(32), uint2(8B)].
// TurboMind SM70 HMMA884 B/Pack1 stores [N/32, K/8, column(32), uint32(4B)].
template <bool TurboMindLayout, bool CacheCodes = false,
          bool BundledScales = false>
struct Nvfp4Qpn2CodeReader {
  static_assert(!(TurboMindLayout && BundledScales),
                "Bundled scales require native QPN2 codes");
  const uint8_t* base;

  __device__ __forceinline__ Nvfp4Qpn2CodeReader(const uint8_t* codes, int tile,
                                                 int groups_k16, int lane) {
    if constexpr (BundledScales) {
      base = codes + static_cast<size_t>(tile) * groups_k16 * 288 + lane * 8;
    } else if constexpr (TurboMindLayout) {
      const int col = qpn2_col_from_lane(lane);
      base = codes + (static_cast<size_t>(tile) * groups_k16 * 64 + col) * 4;
    } else {
      base = codes + (static_cast<size_t>(tile) * groups_k16 * 32 + lane) * 8;
    }
  }

  __device__ __forceinline__ uint2 load(int group) const {
    if constexpr (BundledScales) {
      return __ldcs(reinterpret_cast<const uint2*>(
          base + static_cast<size_t>(group) * 288));
    } else if constexpr (TurboMindLayout) {
      const auto* ptr = reinterpret_cast<const uint32_t*>(base) +
                        static_cast<size_t>(group) * 64;
      if constexpr (CacheCodes) {
        return make_uint2(__ldg(ptr), __ldg(ptr + 32));
      }
      return make_uint2(__ldcs(ptr), __ldcs(ptr + 32));
    } else {
      const auto* ptr = reinterpret_cast<const uint2*>(base) +
                        static_cast<size_t>(group) * 32;
      if constexpr (CacheCodes) {
        return __ldg(ptr);
      }
      return __ldcs(ptr);
    }
  }
};

// Volta SM70 native m8n8k4 FP16->FP32 TensorCore MMA instruction.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  #define ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, \
                                     b0, b1)                                 \
    asm volatile(                                                            \
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                   \
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                    \
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                       \
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5),        \
          "+f"(c6), "+f"(c7)                                                 \
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1))
#else
  #define ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0, a1, \
                                     b0, b1)                                 \
    do {                                                                     \
      (void)(c0);                                                            \
      (void)(c1);                                                            \
      (void)(c2);                                                            \
      (void)(c3);                                                            \
      (void)(c4);                                                            \
      (void)(c5);                                                            \
      (void)(c6);                                                            \
      (void)(c7);                                                            \
      (void)(a0);                                                            \
      (void)(a1);                                                            \
      (void)(b0);                                                            \
      (void)(b1);                                                            \
    } while (0)
#endif

// Explicit 8-register accumulator struct to ensure zero local-memory spill
// when invoking ONECAT_SM70_MMA_M8N8K4_F32.
struct MmaAcc8 {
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

  __device__ __forceinline__ void mma(uint32_t a0, uint32_t a1, uint32_t b0,
                                      uint32_t b1) {
    ONECAT_SM70_MMA_M8N8K4_F32(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void add(const MmaAcc8& other) {
    v0 += other.v0;
    v1 += other.v1;
    v2 += other.v2;
    v3 += other.v3;
    v4 += other.v4;
    v5 += other.v5;
    v6 += other.v6;
    v7 += other.v7;
  }

  // Scatter this quadpair's 8x8 C fragment into shared memory buffer
  // `dst[row * stride + quadpair * 8 + col]`.
  __device__ __forceinline__ void store_smem(float* dst, int row_off,
                                             int stride, int lane) const {
    const int qp_col = ((lane >> 2) & 3) * 8;
    const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[(r_base + 0) * stride + c_base + 0] = v0;
    dst[(r_base + 0) * stride + c_base + 1] = v1;
    dst[(r_base + 2) * stride + c_base + 0] = v2;
    dst[(r_base + 2) * stride + c_base + 1] = v3;
    dst[(r_base + 0) * stride + c_base + 4] = v4;
    dst[(r_base + 0) * stride + c_base + 5] = v5;
    dst[(r_base + 2) * stride + c_base + 4] = v6;
    dst[(r_base + 2) * stride + c_base + 5] = v7;
  }

  // Scatter this quadpair's 8x8 C fragment into `dst[row * TileCols + col]`,
  // supporting both 32-column (4 quadpairs/tile) and 16-column (2
  // quadpairs/tile).
  template <int TileCols>
  __device__ __forceinline__ void store_smem_tile(float* dst, int row_off,
                                                  int lane) const {
    static_assert(TileCols == 16 || TileCols == 32,
                  "TileCols must be 16 or 32");
    constexpr int kQuadsMask = (TileCols / 8) - 1;
    const int qp_col = (((lane >> 2) & 3) & kQuadsMask) * 8;
    const int r_base = row_off + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[(r_base + 0) * TileCols + c_base + 0] = v0;
    dst[(r_base + 0) * TileCols + c_base + 1] = v1;
    dst[(r_base + 2) * TileCols + c_base + 0] = v2;
    dst[(r_base + 2) * TileCols + c_base + 1] = v3;
    dst[(r_base + 0) * TileCols + c_base + 4] = v4;
    dst[(r_base + 0) * TileCols + c_base + 5] = v5;
    dst[(r_base + 2) * TileCols + c_base + 4] = v6;
    dst[(r_base + 2) * TileCols + c_base + 5] = v7;
  }
};

}  // namespace sm70
}  // namespace onecat
