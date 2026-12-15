// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers for Skinny MoE (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace onecat::sm70::skinny_moe_detail {

enum SkinnyScaleMode {
  SCALE_NVFP4_FP8_16 = 0,
  SCALE_MXFP4_E8M0_32 = 1,
  SCALE_FP8_BLOCK_128 = 2,
};

static __device__ __forceinline__ int ld_nc_s32_nocse(const int* ptr) {
  int val;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
  return val;
}

static __device__ __forceinline__ void apply_swiglu_limit(float& gf, float& uf,
                                                   float limit) {
  if (limit > 0.0f) {
    gf = fminf(gf, limit);
    uf = fminf(fmaxf(uf, -limit), limit);
  }
}

[[maybe_unused]] static __device__ __forceinline__ half2
fp8e4m3_to_half2(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs =
      __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));  // *256
  return __halves2half2(hs, hs);
}

[[maybe_unused]] static __device__ __forceinline__ half2
fp8e4m3_to_half2_raw(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

[[maybe_unused]] static __device__ __forceinline__ half2
e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)(((int)b - 112) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

template <int MODE>
static __device__ __forceinline__ half2 decode_scale(uint8_t b) {
  if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
    return e8m0_to_half2(b);
  } else {
    return fp8e4m3_to_half2(b);
  }
}

[[maybe_unused]] static __device__ __forceinline__ void dequant8_tm(unsigned q,
                                                             half2 sc2p,
                                                             half2 out[4]) {
  const unsigned xe1 = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0E0E0E0Eu);
  const unsigned xo = (q & 0x80808080u) | ((q >> 3) & 0x0E0E0E0Eu);
  unsigned v0 = __byte_perm(xe1, 0u, 0x2404u);
  unsigned v1 = __byte_perm(xo, 0u, 0x2404u);
  unsigned v2 = xe1 & 0xFF00FF00u;
  unsigned v3 = xo & 0xFF00FF00u;
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// Fast 12-op FP8-E4M3FN x8 -> FP16x8 (scaled by 2^-8; exact for normals and
// subnormals; cancelled by pre-scaled FP16 block scale = scale_inv * 256.0).
static __device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned p0 = __byte_perm(q.x, q.y, 0x0400);
  unsigned p1 = __byte_perm(q.x, q.y, 0x0501);
  unsigned p2 = __byte_perm(q.x, q.y, 0x0602);
  unsigned p3 = __byte_perm(q.x, q.y, 0x0703);
  unsigned v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExponentMantissa);
  unsigned v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExponentMantissa);
  unsigned v2 = ((p2 << 8) & kSign) | ((p2 << 7) & kExponentMantissa);
  unsigned v3 = ((p3 << 8) & kSign) | ((p3 << 7) & kExponentMantissa);
  out[0] = *reinterpret_cast<const half2*>(&v0);
  out[1] = *reinterpret_cast<const half2*>(&v1);
  out[2] = *reinterpret_cast<const half2*>(&v2);
  out[3] = *reinterpret_cast<const half2*>(&v3);
}

static __device__ __forceinline__ void fp8x8_to_half2x4_scaled(uint2 q, half2 sc2,
                                                        half2 out[4]) {
  fp8x8_to_half2x4(q, out);
  out[0] = __hmul2(out[0], sc2);
  out[1] = __hmul2(out[1], sc2);
  out[2] = __hmul2(out[2], sc2);
  out[3] = __hmul2(out[3], sc2);
}

static __device__ __forceinline__ uint4 w2_ld_cg_u4_novol(const void* p) {
  uint4 v;
  asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

static __device__ __forceinline__ void w2_st_cg_u32(void* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void w2_fma8_u4(float acc[8], uint4 y4, float tw) {
  const half* yh = reinterpret_cast<const half*>(&y4);
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = fmaf(__half2float(yh[j]), tw, acc[j]);
}

inline size_t align256(size_t v) {
  return (v + 255u) & ~static_cast<size_t>(255u);
}

}  // namespace onecat::sm70::skinny_moe_detail
