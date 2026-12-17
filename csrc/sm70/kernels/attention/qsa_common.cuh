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

static __device__ __forceinline__ uint64_t qsa_shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), mask);
  const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

static __device__ __forceinline__ uint64_t qsa_warp_bitonic_merge_compact(
    uint64_t v, bool desc, int32_t lane, int start_j) {
#pragma unroll
  for (int j = start_j; j >= 1; j >>= 1) {
    const uint64_t o = qsa_shfl_xor_u64(v, j);
    const bool take_max = ((lane & j) == 0) ? desc : !desc;
    v = take_max ? ((v >= o) ? v : o) : ((v <= o) ? v : o);
  }
  return v;
}

static __device__ __forceinline__ uint64_t qsa_bitonic_top256_of_544(
    uint64_t* __restrict__ s_a, uint64_t* __restrict__ s_ex, uint64_t v,
    uint64_t vex, uint32_t total, int32_t topk_num_pages, int32_t tid,
    int32_t warp, int32_t lane) {
  const bool d0 = ((warp & 1) == 0);
#pragma unroll
  for (int sz = 2; sz <= 32; sz <<= 1) {
    v = qsa_warp_bitonic_merge_compact(v, ((lane & sz) == 0) ? d0 : !d0, lane, sz >> 1);
  }
  s_a[tid] = v;
  if (warp == 8 && total > 512u) {
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
      vex = qsa_warp_bitonic_merge_compact(vex, ((lane & sz) == 0), lane, sz >> 1);
    }
    s_ex[lane] = vex;
  }
  __syncthreads();
  auto step_smem = [&](int j, bool want_desc) {
    const uint64_t a = s_a[tid], b = s_a[tid ^ j];
    const bool take_max = (((tid & j) == 0) == want_desc);
    const uint64_t r = take_max ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
    __syncthreads();
    s_a[tid] = r;
    __syncthreads();
  };
  auto step32_and_warp = [&](bool want_desc) {
    const uint64_t a = s_a[tid], b = s_a[tid ^ 32];
    const bool take_max = (((tid & 32) == 0) == want_desc);
    const uint64_t r = take_max ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
    const uint64_t mv = qsa_warp_bitonic_merge_compact(r, want_desc, lane, 16);
    __syncthreads();
    s_a[tid] = mv;
    __syncthreads();
  };
  // kbit = 64 (1 fused step)
  step32_and_warp((tid & 64) == 0);
  // kbit = 128 (j=64 + fused j=32+warp)
  step_smem(64, (tid & 128) == 0);
  step32_and_warp((tid & 128) == 0);
  // kbit = 256 (j=128, j=64, fused j=32+warp)
  step_smem(128, (tid & 256) == 0);
  step_smem(64, (tid & 256) == 0);
  step32_and_warp((tid & 256) == 0);

  if (tid < 256) {
    const uint64_t h0 = s_a[tid], h1 = s_a[256 + tid];
    s_a[tid] = (h0 >= h1) ? h0 : h1;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    auto step256 = [&](int j) {
      const uint64_t a = s_a[tid], b = s_a[tid ^ j];
      const uint64_t r = ((tid & j) == 0) ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
      asm volatile("bar.sync 1, 256;" ::: "memory");
      s_a[tid] = r;
      asm volatile("bar.sync 1, 256;" ::: "memory");
    };
    step256(128);
    step256(64);
    const uint64_t a32 = s_a[tid], b32 = s_a[tid ^ 32];
    const uint64_t r32 = ((tid & 32) == 0) ? ((a32 >= b32) ? a32 : b32)
                                           : ((a32 <= b32) ? a32 : b32);
    uint64_t win = qsa_warp_bitonic_merge_compact(r32, true, lane, 16);
    if (total > 512u && tid < topk_num_pages) {
      const uint32_t r = static_cast<uint32_t>(topk_num_pages - 1 - tid);
      if (r < (total - 512u)) {
        const uint64_t ev = s_ex[r];
        if (ev > win) win = ev;
      }
    }
    return win;
  }
  return 0ULL;
}

namespace onecat::qsa_detail {

OnecatStatus launch_qsa_sparse_prefill_union_d256(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream);

OnecatStatus launch_qsa_sparse_decode_gated_page16_fallback(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream);

}  // namespace onecat::qsa_detail
