// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Common QSA Sparse/Dense & DFlash2 Helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::float_to_ordered_u32;
using onecat::sm70::warp_reduce_sum;

static __device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
  return onecat::sm70::fp8_e4m3fn_to_f32_zero_nan(b);
}

static __device__ __forceinline__ int32_t
find_seq_for_token(int32_t tok, const int32_t* __restrict__ query_start_loc,
                   int32_t num_seqs) {
  if (tok < num_seqs && __ldg(query_start_loc + tok) == tok &&
      __ldg(query_start_loc + tok + 1) == tok + 1) {
    return tok;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (__ldg(query_start_loc + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}


static __device__ __forceinline__ void qsa_mma_m8n8k4_rc(float (&c)[8], uint32_t a0,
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

static __device__ __forceinline__ void qsa_mma_m8n8k4_rr(float (&c)[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ float qsa_fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __device__ __forceinline__ int qsa_kv_swz_u4(int row, int col_u4) {
  return col_u4 ^ (((row & 1) << 2) | ((row >> 1) & 3));
}

inline constexpr int kQsaUnionHashCap = 4096;
inline constexpr int kQsaUnionHashMask = kQsaUnionHashCap - 1;


inline constexpr int kQsaDenseD = 256;
inline constexpr int kQsaDenseRT = 32;
inline constexpr int kQsaDenseKT = 32;
inline constexpr int kQsaDenseQLD = kQsaDenseD + 8;
inline constexpr int kQsaDenseSLD = kQsaDenseKT + 4;
inline constexpr int kQsaDenseOLD = kQsaDenseD + 4;
inline constexpr int kQsaDenseMaxGroups = 1024;
inline constexpr int kQsaDenseMaxSplits = 64;

static __device__ __forceinline__ void qd_stcg_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ uint4 qd_ldcg_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ void qd_stcg_f2(float2* p, float2 v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};"
               :
               : "l"(p), "f"(v.x), "f"(v.y)
               : "memory");
}

static __device__ __forceinline__ float2 qd_ldcg_f2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ uint2 qd_ldcg_u2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}

namespace onecat::qsa_detail {

OnecatStatus launch_qsa_sparse_prefill_union_d256(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream);

OnecatStatus launch_qsa_sparse_decode_gated_page16_fallback(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream);

}  // namespace onecat::qsa_detail
