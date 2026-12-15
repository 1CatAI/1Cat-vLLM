// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for FP8 / QPN8 / M8 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>

#define FP16_MMA_8N8K4(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace onecat::sm70::fp8_detail {

struct PackConcatPod {
  const half* s0;
  const half* s1;
  const half* s2;
  const half* s3;
  const half* s4;
  int32_t e0, e1, e2, e3, e4;
  int32_t num_srcs;
};

struct SplitOutPod {
  half* o0;
  half* o1;
  half* o2;
  half* o3;
  half* o4;
  int32_t e0, e1, e2, e3, e4;
  int32_t n0, n1, n2, n3, n4;
};

static __device__ __forceinline__ void int8x8_to_u32x4_fast(uint2 q, unsigned& b0,
                                                     unsigned& b1, unsigned& b2,
                                                     unsigned& b3) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const unsigned p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const unsigned p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const unsigned p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const unsigned p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
  b0 = *reinterpret_cast<const unsigned*>(&h0);
  b1 = *reinterpret_cast<const unsigned*>(&h1);
  b2 = *reinterpret_cast<const unsigned*>(&h2);
  b3 = *reinterpret_cast<const unsigned*>(&h3);
}

template <bool kSplitOut>
static __device__ __forceinline__ void qpn8_store_elem(half* __restrict__ output,
                                                const SplitOutPod& pod,
                                                int out_row, int col, int n,
                                                float val, float alpha) {
  const half hval = __float2half_rn(val * alpha);
  if constexpr (kSplitOut) {
    half* dst = nullptr;
    int ld = 0;
    int lcol = 0;
    if (col < pod.e0) {
      dst = pod.o0;
      ld = pod.n0;
      lcol = col;
    } else if (col < pod.e1) {
      dst = pod.o1;
      ld = pod.n1;
      lcol = col - pod.e0;
    } else if (col < pod.e2) {
      dst = pod.o2;
      ld = pod.n2;
      lcol = col - pod.e1;
    } else if (col < pod.e3) {
      dst = pod.o3;
      ld = pod.n3;
      lcol = col - pod.e2;
    } else if (col < pod.e4) {
      dst = pod.o4;
      ld = pod.n4;
      lcol = col - pod.e3;
    }
    if (dst != nullptr) {
      dst[static_cast<size_t>(out_row) * ld + lcol] = hval;
    }
  } else {
    output[static_cast<size_t>(out_row) * n + col] = hval;
  }
}

// Internal cross-TU host launchers (no cross-TU __global__ launches).
OnecatStatus launch_fp8_direct_kernel(const OnecatGemmFp8Desc* desc,
                                      int block_n, int block_k, int num_kb,
                                      cudaStream_t stream);

OnecatStatus launch_int8_qpn8_non2048(const half* ah, const uint8_t* cw,
                                      const half* sc, half* out0,
                                      const SplitOutPod& pod, int32_t total_n,
                                      int32_t m, int32_t k, float alpha,
                                      bool split_out, cudaStream_t cu_stream);

OnecatStatus launch_int8_qpn8_k2560(
    const half* ah, const uint8_t* cw, const half* sc, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t num_outs, int32_t m, float alpha, bool split_out,
    bool fused_ba, cudaStream_t cu_stream);

}  // namespace onecat::sm70::fp8_detail
