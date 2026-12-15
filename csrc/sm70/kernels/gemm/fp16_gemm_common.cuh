// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for FP16 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

namespace onecat::sm70::fp16_detail {

inline constexpr float kNegInfF32 = -3.402823466e+38f;

static __device__ __forceinline__ float dot8_u4_f32(uint4 av, float w0, float w1,
                                             float w2, float w3, float w4,
                                             float w5, float w6, float w7) {
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, w0, a01.y * w1);
  s = fmaf(a23.x, w2, s);
  s = fmaf(a23.y, w3, s);
  s = fmaf(a45.x, w4, s);
  s = fmaf(a45.y, w5, s);
  s = fmaf(a67.x, w6, s);
  s = fmaf(a67.y, w7, s);
  return s;
}

template <bool OutFp32>
static __device__ __forceinline__ void write_gemv_elem(void* c_ptr, size_t idx,
                                                float acc, float alpha,
                                                float beta, float bias_val) {
  float val = alpha * acc;
  if (beta != 0.0f) {
    if constexpr (OutFp32) {
      val = fmaf(beta, static_cast<const float*>(c_ptr)[idx], val);
    } else {
      val = fmaf(beta, __half2float(static_cast<const half*>(c_ptr)[idx]), val);
    }
  }
  val += bias_val;
  if constexpr (OutFp32) {
    static_cast<float*>(c_ptr)[idx] = val;
  } else {
    static_cast<half*>(c_ptr)[idx] = __float2half_rn(val);
  }
}


static __device__ __forceinline__ void bounded_warp_argmax(float& val, int32_t& idx) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float o_val = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    const int32_t o_idx = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (o_val > val || (o_val == val && o_idx < idx)) {
      val = o_val;
      idx = o_idx;
    }
  }
}

// Internal cross-TU host launcher for skinny/tiny-N FP16 decode paths.
// Sets *handled = true if a decode kernel was launched.
OnecatStatus try_launch_fp16_decode(OnecatSession sess,
                                    const OnecatGemmFp16Desc* desc,
                                    cudaStream_t cu_stream, bool* handled);

// Internal cross-TU host launcher for extended BoundedW8A8 LM Head (M=41..256).
OnecatStatus launch_bounded_lm_head_w8a16_ext(
    const half* x_fp16, const float* x_l2, const int8_t* w_i8,
    const half* s_g128, const float2* ew_row_l2, float* cta_best_u,
    int32_t* cta_best_id, float* cta_sec_u, int32_t m, int32_t n_local,
    int32_t k, int32_t num_ctas, cudaStream_t cu_stream);

}  // namespace onecat::sm70::fp16_detail
