// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — L2 SSM/GDN: constants, SMEM layouts and device helpers shared by the
// 3-in-1 fused verify kernels. Split out of gdn_verify.cu (1500-LOC kernel cap); included
// only by gdn_verify.cu, inside the same anonymous namespace contract.
#pragma once

#include "gdn_common.cuh"

namespace {

constexpr int32_t kGdnVerifyTMax = 16;  // Stage 2 wide verification; mirrors GDN_VERIFY_TMAX = SPEC_VERIFY_K_CEIL + 1
constexpr int32_t kGdnVerifyMaxHeads = 4096;

__device__ unsigned g_gdn_verify_norm_done[kGdnVerifyMaxHeads];
__device__ unsigned g_gdn_verify_conv_done[kGdnVerifyMaxHeads];

__device__ __forceinline__ void gdn_prefetch_l2(const void* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("prefetch.global.L2 [%0];" ::"l"(addr));
#else
  (void)addr;
#endif
}

__device__ __forceinline__ void gdn_stcg_half2(__half* ptr, half2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&val);
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(ptr), "r"(bits) : "memory");
#else
  *reinterpret_cast<half2*>(ptr) = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_half(__half* ptr, __half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const uint16_t bits = __half_as_ushort(val);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(ptr), "h"(bits) : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(ptr), "f"(val) : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_f2(float2* ptr, float2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcs_f4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
               "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcs_f2(float2* ptr, float2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ unsigned gdn_atomic_add_acq_rel_gpu(unsigned* addr,
                                                               unsigned val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
#else
  return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ int64_t gdn_verify_rbuf_seq_floats(int32_t H,
                                                              int32_t HV) {
  return static_cast<int64_t>(kGdnVerifyTMax) * (H * 128 + HV * 128 + HV * 2);
}

struct GdnVerify2StepSmem {
  alignas(16) float q[kGdnVerifyTMax][128];
  alignas(16) float k[kGdnVerifyTMax][128];
  alignas(16) float rk[kGdnVerifyTMax][128];
  alignas(16) float v[kGdnVerifyTMax][16];
  alignas(16) float rv[kGdnVerifyTMax][16];
  alignas(16) __half vseq[3 + kGdnVerifyTMax][16];
  alignas(16) __half vw[4][16];
  float vb[16];
  float2 gb[kGdnVerifyTMax];
  float2 rgb[kGdnVerifyTMax];
  float kq[kGdnVerifyTMax];
  float* cur_rb;
  const float* prv_rb;
  __half* cur_ch;
  const __half* prv_ch;
  __half* cs_base;
};

struct GdnVerify512Smem {
  alignas(16) float q[kGdnVerifyTMax][128];
  alignas(16) float k[kGdnVerifyTMax][128];
  alignas(16) float rk[kGdnVerifyTMax][128];
  alignas(16) float v[kGdnVerifyTMax][32];
  alignas(16) float rv[kGdnVerifyTMax][32];
  alignas(16) float o[kGdnVerifyTMax][32];
  float2 gb[kGdnVerifyTMax];
  float2 rgb[kGdnVerifyTMax];
  float kq[kGdnVerifyTMax];
  float rc10[kGdnVerifyTMax / 2];
  float* cur_rb;
};

__device__ __forceinline__ float gdn_dot8(float4 a0, float4 a1, float4 b0,
                                          float4 b1) {
  return fmaf(a0.x, b0.x,
              fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, a0.w * b0.w))) +
         fmaf(a1.x, b1.x,
              fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)));
}

__device__ __forceinline__ void gdn_upd_f4_2step(float4& s, float g01, float w0,
                                                 float4 k0, float u1,
                                                 float4 k1) {
  s.x = fmaf(u1, k1.x, fmaf(w0, k0.x, g01 * s.x));
  s.y = fmaf(u1, k1.y, fmaf(w0, k0.y, g01 * s.y));
  s.z = fmaf(u1, k1.z, fmaf(w0, k0.z, g01 * s.z));
  s.w = fmaf(u1, k1.w, fmaf(w0, k0.w, g01 * s.w));
}

__device__ __forceinline__ void gdn_upd_f4_1step(float4& s, float g, float u,
                                                 float4 k) {
  s.x = fmaf(u, k.x, g * s.x);
  s.y = fmaf(u, k.y, g * s.y);
  s.z = fmaf(u, k.z, g * s.z);
  s.w = fmaf(u, k.w, g * s.w);
}

__device__ __forceinline__ void gdn_verify_fused_norm_epilogue(
    __half* __restrict__ output, __half* __restrict__ out_k16,
    const float* __restrict__ o_f32_scratch,
    const __half* __restrict__ z_ptr, const __half* __restrict__ norm_weight,
    int32_t bos, int32_t Tc, int32_t hv, int32_t num_v_heads,
    int32_t total_tokens, int32_t z_row_stride, float rms_eps, bool gemma_norm,
    int32_t warp, int32_t lane, int32_t num_warps) {
  if (warp >= Tc) {
    return;
  }
  const uint2 wv =
      __ldg(reinterpret_cast<const uint2*>(norm_weight + lane * 4));
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
  const float bias = gemma_norm ? 1.0f : 0.0f;
  const float nw0 = w01.x + bias;
  const float nw1 = w01.y + bias;
  const float nw2 = w23.x + bias;
  const float nw3 = w23.y + bias;

  // Stage 2 (wide verification): Tc may exceed the CTA's warp count (16 > 8/12/13/16).
  for (int32_t tw = warp; tw < Tc; tw += num_warps) {
    const int32_t tok = bos + tw;
    const int64_t o_off =
        (static_cast<int64_t>(tok) * num_v_heads + hv) * 128 + lane * 4;
    const int64_t z_off = static_cast<int64_t>(tok) * z_row_stride +
                          static_cast<int64_t>(hv) * 128 + lane * 4;
    float2 x01, x23;
    if (o_f32_scratch != nullptr) {
      const float4 xf =
          __ldcg(reinterpret_cast<const float4*>(o_f32_scratch + o_off));
      x01 = make_float2(xf.x, xf.y);
      x23 = make_float2(xf.z, xf.w);
    } else {
      const uint2 xv = __ldcg(reinterpret_cast<const uint2*>(output + o_off));
      x01 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
      x23 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    }
    const uint2 zv = __ldg(reinterpret_cast<const uint2*>(z_ptr + z_off));
    const float2 z01 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
    const float2 z23 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));

    float sq = fmaf(x01.x, x01.x,
                    fmaf(x01.y, x01.y, fmaf(x23.x, x23.x, x23.y * x23.y)));
    sq = warp_reduce_sum(sq);
    const bool is_sigmoid = (rms_eps < 0.0f);
    const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
    const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps_abs));

    const float g0 =
        is_sigmoid ? (1.0f / (1.0f + __expf(-z01.x))) : silu_f32(z01.x);
    const float g1 =
        is_sigmoid ? (1.0f / (1.0f + __expf(-z01.y))) : silu_f32(z01.y);
    const float g2 =
        is_sigmoid ? (1.0f / (1.0f + __expf(-z23.x))) : silu_f32(z23.x);
    const float g3 =
        is_sigmoid ? (1.0f / (1.0f + __expf(-z23.y))) : silu_f32(z23.y);
    const float y0 = (x01.x * rstd) * nw0 * g0;
    const float y1 = (x01.y * rstd) * nw1 * g1;
    const float y2 = (x23.x * rstd) * nw2 * g2;
    const float y3 = (x23.y * rstd) * nw3 * g3;

    const half2 o01 = __floats2half2_rn(y0, y1);
    const half2 o23 = __floats2half2_rn(y2, y3);
    const uint2 ov = make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                                *reinterpret_cast<const uint32_t*>(&o23));
    *reinterpret_cast<uint2*>(output + o_off) = ov;

    if (out_k16 != nullptr) {
      // [K/16, total_tokens, 16]: col = hv*128 + lane*4 -> grp = hv*8 + (lane>>2)
      const int64_t grp = static_cast<int64_t>(hv) * 8 + (lane >> 2);
      const int64_t k16_off =
          (grp * static_cast<int64_t>(total_tokens) + tok) * 16 +
          ((lane & 3) * 4);
      *reinterpret_cast<uint2*>(out_k16 + k16_off) = ov;
    }
  }
}

}  // namespace
