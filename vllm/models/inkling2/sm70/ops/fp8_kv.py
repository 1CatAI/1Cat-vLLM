# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 software FP8 E4M3FN helpers for Inkling2 FullAttention KV cache.

Volta (SM70) has no native FP8 conversion instructions. FullAttention KV
storage in E4M3FN halves HBM2 footprint and read bandwidth (enabling 1M
context on 2x V100-32GB) while keeping SWA/conv caches and DSpark draft KV
in FP16 (Variant B mixed KV).

Decompression uses pure branchless register ALU (zero __constant__ LUT,
avoiding 32-way constant-cache serialization on divergent FP8 bytes).
"""

from __future__ import annotations

from vllm.triton_utils import tl, triton

CUDA_E4M3_HELPERS = r"""
// Exact 3-instruction FP8 E4M3FN pair -> IEEE FP16 pair (__half2 bits) on SM70.
// Placing sign at bit 15 and (e, m) at bits [13:7] yields exact 2^-8 * val in FP16
// for ALL 254 finite E4M3FN values (normals, subnormals, and +-0); one __hmul2
// by half2(256.0, 256.0) restores the exact IEEE FP16 value with zero LUT/branches.
__device__ __forceinline__ uint32_t fp8x2_to_half2_bits(uint32_t pair) {
  const uint32_t hi = __byte_perm(pair, 0u, 0x1404u);
  union {
    uint32_t u;
    __half2 h2;
  } scaled, scale, out;
  scaled.u = (hi & 0x80008000u) | ((hi & 0x7f007f00u) >> 1);
  scale.u = 0x5c005c00u;  // half2(256.0f, 256.0f)
  out.h2 = __hmul2(scaled.h2, scale.h2);
  // Preserve E4M3FN NaN encodings: only 0x7f/0xff yield |out| == 0x5f80 (480.0);
  // OR-ing 0x7e00 turns 0x5f80/0xdf80 into exact PyTorch qNaN 0x7f80/0xff80
  // with zero branches.
  const uint32_t nan_lo = ((pair & 0x7fu) == 0x7fu) ? 0x00007e00u : 0u;
  const uint32_t nan_hi = ((pair & 0x7f00u) == 0x7f00u) ? 0x7e000000u : 0u;
  out.u |= (nan_lo | nan_hi);
  return out.u;
}

__device__ __forceinline__ uint2 unpack_fp8x4_to_uint2(uint32_t raw) {
  return make_uint2(fp8x2_to_half2_bits(raw & 0xffffu),
                    fp8x2_to_half2_bits(raw >> 16));
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_uint4(uint64_t raw) {
  const uint32_t lo = static_cast<uint32_t>(raw);
  const uint32_t hi = static_cast<uint32_t>(raw >> 32);
  return make_uint4(fp8x2_to_half2_bits(lo & 0xffffu),
                    fp8x2_to_half2_bits(lo >> 16),
                    fp8x2_to_half2_bits(hi & 0xffffu),
                    fp8x2_to_half2_bits(hi >> 16));
}

__device__ __forceinline__ int4 unpack_fp8x8_to_int4(uint64_t raw) {
  uint4 u = unpack_fp8x8_to_uint4(raw);
  return make_int4((int)u.x, (int)u.y, (int)u.z, (int)u.w);
}
"""


@triton.jit
def f32_to_e4m3fn_u8(x):
    """IEEE round-to-nearest-even float32 -> uint8 (FP8 E4M3FN) on SM70."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abits = bits & 0x7FFFFFFF
    is_nan = abits > 0x7F800000
    ax = abits.to(tl.float32, bitcast=True)
    is_sat = ax >= 448.0
    is_sub = ax < 0.015625

    # Subnormal: round-to-nearest-even on ax * 512.0
    sub_scaled = ax * 512.0
    sub_floor = tl.floor(sub_scaled)
    sub_frac = sub_scaled - sub_floor
    sub_int = sub_floor.to(tl.int32)
    sub_up = (sub_frac > 0.5) | ((sub_frac == 0.5) & ((sub_int & 1) != 0))
    sub_code = (sub_int + sub_up.to(tl.int32)).to(tl.uint32)

    # Normal: round 23-bit mantissa to 3 bits (round-to-nearest-even)
    exp = ((abits >> 23) & 0xFF).to(tl.int32) - 120
    mant = abits & 0x7FFFFF
    low = mant & 0xFFFFF
    m3 = mant >> 20
    round_up = (low > 0x80000) | ((low == 0x80000) & ((m3 & 1) != 0))
    m3 = m3 + round_up.to(tl.uint32)
    carry = m3 == 8
    m3 = tl.where(carry, 0, m3)
    exp = tl.where(carry, exp + 1, exp)
    overflow = (exp >= 15) & (m3 >= 7)
    exp = tl.where(overflow, 15, exp)
    m3 = tl.where(overflow, 6, m3)
    norm_code = ((exp.to(tl.uint32) << 3) | m3) & 0x7F

    mag = tl.where(is_sub, sub_code, norm_code)
    mag = tl.where(is_sat, 0x7E, mag)
    mag = tl.where(is_nan, 0x7F, mag)
    return (sign | mag).to(tl.uint8)
