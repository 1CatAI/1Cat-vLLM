// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM/GDN: 3-in-1 Fused Verify + Deferred Replay + RMSNorm.
// 100% Pure AOT SM70 CUDA — ZERO Triton JIT, ZERO getenv, LOCAL == 0.

#include "gdn_common.cuh"

namespace {

// ============================================================================
// Kernel 4: 3-in-1 Fused GDN Verify + Deferred Replay + Gated RMSNorm
// (Absorbed from v1.6.1 gdn_verify_sm70.cu USE_2STEP_16LANE: [V=128, K=128]
//  ssm_state layout, 8 CTAs/v_head, 16-lane half-warp per V-row with 4-stage
//  warp shuffle and ZERO __syncthreads() across the entire replay+verify
//  recurrence, strided QKVZ/BA direct read, deferred rbuf+conv_hist writes,
//  and inline out_k16 twin for out_proj. Zero Torch, zero getenv, lmem == 0.)
// ============================================================================

constexpr int32_t kGdnVerifyTMax = 8;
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
  float rc10[4];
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
    int32_t warp, int32_t lane) {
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

  const int32_t tok = bos + warp;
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

// 3-in-1 Fused GDN Verify Kernel (Volta SM70 [V=128, K=128], 2-Step 16-Lane):
//   Absorbs v1.6.1 gdn_verify_sm70.cu USE_2STEP_16LANE + V-strip batching:
//   - Template <VStrips> (1, 2, 4 -> gridX = 8, 4, 2):
//       * C=1 (total_heads <= 16): VStrips=1, grid=(8, 12) = 96 CTAs
//       * C=2..4 (<= 48): VStrips=2, grid=(4, 24..48) = 96..192 CTAs
//       * C=5..16 (> 48): VStrips=4, grid=(2, 96) = 192 CTAs @ C=8 (1 SINGLE
//         WAVE @ 3 CTAs/SM, 4x less redundant Q/K conv1d + L2-norm + atomics!).
//   - Reuses the SAME `float4 st0, st1` & 14 KB SMEM across strips (~70 regs,
//     3 CTAs/SM, lmem == 0!), ZERO __syncthreads() inside replay+verify loop!
template <int32_t VStrips>
__global__ __launch_bounds__(256, 3) void gdn_verify_fused_3in1_kernel(
    const __half* __restrict__ qkv_ptr, const __half* __restrict__ z_ptr,
    const __half* __restrict__ b_ptr, const __half* __restrict__ a_ptr,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    __half* __restrict__ conv_state, float* __restrict__ ssm_state,
    float* __restrict__ rbuf, __half* __restrict__ conv_hist,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ replay_lens, const int32_t* __restrict__ rmap,
    __half* __restrict__ output, __half* __restrict__ out_k16,
    float* __restrict__ o_f32_scratch,
    int32_t num_tokens, int32_t num_k_heads, int32_t num_v_heads,
    int32_t num_slots, int32_t rbuf_nmax, int32_t qkv_row_stride,
    int32_t z_row_stride, int32_t ba_row_stride, float rms_eps,
    bool dt_bias_fp32, bool gemma_norm) {
  static_assert(VStrips == 1 || VStrips == 2 || VStrips == 4);
  constexpr int32_t kGridX = 8 / VStrips;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t hw = lane >> 4;
  const int32_t l16 = lane & 15;
  const int32_t v_base0 = static_cast<int32_t>(blockIdx.x) * (VStrips * 16);
  const int32_t my_v_local = warp * 2 + hw;

  const int32_t n = static_cast<int32_t>(blockIdx.y) / num_v_heads;
  const int32_t hv = static_cast<int32_t>(blockIdx.y) - n * num_v_heads;

  const int32_t bos =
      (query_start_loc != nullptr) ? __ldg(query_start_loc + n) : 0;
  const int32_t eos =
      (query_start_loc != nullptr) ? __ldg(query_start_loc + n + 1) : 0;
  const int32_t Tc = min(max(0, eos - bos), kGdnVerifyTMax);
  const int32_t R0 = (replay_lens != nullptr)
                         ? min(max(0, __ldg(replay_lens + n)), kGdnVerifyTMax)
                         : 0;
  if (Tc == 0 && R0 == 0) {
    return;
  }

  const int32_t slot0 = __ldg(state_slots + n);
  const int32_t rmap_n = __ldg(rmap + n);
  const int32_t rs = rmap_n >> 1;
  if (slot0 < 0 || slot0 >= num_slots || rmap_n < 0 || rs >= rbuf_nmax) {
    if (Tc > 0 && output != nullptr && warp < Tc && lane < 16) {
      const int32_t tok = bos + warp;
      const __half zh = __float2half_rn(0.0f);
#pragma unroll
      for (int32_t s = 0; s < VStrips; ++s) {
        const int32_t vb = v_base0 + s * 16;
        output[(static_cast<int64_t>(tok) * num_v_heads + hv) * 128 + vb +
               lane] = zh;
        if (out_k16 != nullptr) {
          const int64_t grp =
              static_cast<int64_t>(hv) * 8 +
              static_cast<int64_t>(blockIdx.x) * VStrips + s;
          out_k16[(grp * static_cast<int64_t>(num_tokens) + tok) * 16 + lane] =
              zh;
        }
      }
    }
    return;
  }

  // 1. Issue cold-L2 streaming HBM loads for strip 0 immediately so HBM
  //    latency overlaps with Q/K Conv1D + L2-Norm + gating!
  float* st_row =
      ssm_state +
      (static_cast<int64_t>(slot0) * num_v_heads + hv) * (128LL * 128LL) +
      static_cast<int64_t>(v_base0 + my_v_local) * 128LL;
  float4 st0 = __ldcs(reinterpret_cast<const float4*>(st_row) + l16);
  float4 st1 = __ldcs(reinterpret_cast<const float4*>(st_row) + 16 + l16);

  if (blockIdx.x == 0 && Tc > 0 && z_ptr != nullptr) {
    if (warp < Tc && (lane & 3) == 0) {
      gdn_prefetch_l2(z_ptr + static_cast<int64_t>(bos + warp) * z_row_stride +
                      static_cast<int64_t>(hv) * 128 + lane * 4);
    }
    if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
      gdn_prefetch_l2(norm_weight + lane * 4);
    }
  }

  __shared__ GdnVerify2StepSmem smem;
  __shared__ bool s_is_last_conv;

  auto load_committed_conv3 = [&](const __half* cs_base, const __half* pch,
                                  int32_t qkv_d, int32_t ch, __half& nc0,
                                  __half& nc1, __half& nc2) {
    const __half* cs = cs_base + static_cast<int64_t>(ch) * 3;
    if (R0 == 0) {
      nc0 = __ldg(cs + 0);
      nc1 = __ldg(cs + 1);
      nc2 = __ldg(cs + 2);
    } else if (R0 == 1) {
      nc0 = __ldg(cs + 1);
      nc1 = __ldg(cs + 2);
      nc2 = __ldg(pch + ch);
    } else if (R0 == 2) {
      nc0 = __ldg(cs + 2);
      nc1 = __ldg(pch + ch);
      nc2 = __ldg(pch + qkv_d + ch);
    } else {
      nc0 = __ldg(pch + static_cast<int64_t>(R0 - 3) * qkv_d + ch);
      nc1 = __ldg(pch + static_cast<int64_t>(R0 - 2) * qkv_d + ch);
      nc2 = __ldg(pch + static_cast<int64_t>(R0 - 1) * qkv_d + ch);
    }
  };

  auto stage_v_strip_inputs = [&](int32_t vb, const float* prv_rb_p,
                                  __half* cs_base_p, const __half* prv_ch_p) {
    const int32_t q_d = num_k_heads * 128;
    const int32_t qkv_d = (2 * num_k_heads + num_v_heads) * 128;
    const int32_t v_ch_b = 2 * q_d + hv * 128;
    if (warp < R0 && lane < 16) {
      smem.rv[warp][lane] = __ldg(prv_rb_p + kGdnVerifyTMax * q_d +
                                  (warp * num_v_heads + hv) * 128 + vb + lane);
    }
    if (tid < 16) {
      const int32_t v_ch = v_ch_b + vb + tid;
      __half vc0, vc1, vc2;
      load_committed_conv3(cs_base_p, prv_ch_p, qkv_d, v_ch, vc0, vc1, vc2);
      if (R0 > 0) {
        __half* vcs = cs_base_p + static_cast<int64_t>(v_ch) * 3;
        vcs[0] = vc0;
        vcs[1] = vc1;
        vcs[2] = vc2;
      }
      if (Tc > 0) {
        smem.vseq[0][tid] = vc0;
        smem.vseq[1][tid] = vc1;
        smem.vseq[2][tid] = vc2;
        const uint2 vw4 = __ldg(reinterpret_cast<const uint2*>(
            conv_weight + static_cast<int64_t>(v_ch) * 4));
        const half2 w01 = *reinterpret_cast<const half2*>(&vw4.x);
        const half2 w23 = *reinterpret_cast<const half2*>(&vw4.y);
        smem.vw[0][tid] = __low2half(w01);
        smem.vw[1][tid] = __high2half(w01);
        smem.vw[2][tid] = __low2half(w23);
        smem.vw[3][tid] = __high2half(w23);
        smem.vb[tid] = (conv_bias != nullptr)
                           ? __half2float(__ldg(conv_bias + v_ch))
                           : 0.0f;
      }
    }
    if (Tc > 0 && warp < Tc && lane < 16) {
      const int32_t v_ch = v_ch_b + vb + lane;
      smem.vseq[3 + warp][lane] = __ldg(
          qkv_ptr + static_cast<int64_t>(bos + warp) * qkv_row_stride + v_ch);
    }
  };

  auto compute_v_strip_conv = [&]() {
    if (Tc > 0 && warp < Tc && lane < 16) {
      const float v0 = __half2float(smem.vseq[warp + 0][lane]);
      const float v1 = __half2float(smem.vseq[warp + 1][lane]);
      const float v2 = __half2float(smem.vseq[warp + 2][lane]);
      const float v3 = __half2float(smem.vseq[warp + 3][lane]);
      const float w0 = __half2float(smem.vw[0][lane]);
      const float w1 = __half2float(smem.vw[1][lane]);
      const float w2 = __half2float(smem.vw[2][lane]);
      const float w3 = __half2float(smem.vw[3][lane]);
      const float cv =
          fmaf(v0, w0, fmaf(v1, w1, fmaf(v2, w2, fmaf(v3, w3, smem.vb[lane]))));
      smem.v[warp][lane] = silu_f32(cv);
    }
  };

  // 2 & 3. Phase 1 scoped block (uniform CTA pointers cached into SMEM before
  //    the Phase 1 barrier so strip loop + epilogue hold ZERO pointer regs!).
  {
    const uint32_t side = static_cast<uint32_t>(rmap_n & 1);
    const uint32_t prev_side = side ^ 1u;
    const int32_t gqa_ratio = num_v_heads / num_k_heads;
    const int32_t kh = hv / gqa_ratio;
    const bool is_h_owner = (hv == kh * gqa_ratio);
    const int32_t q_d = num_k_heads * 128;
    const int32_t v_d = num_v_heads * 128;
    const int32_t qkv_d = 2 * q_d + v_d;
    const int64_t seq_fl = gdn_verify_rbuf_seq_floats(num_k_heads, num_v_heads);
    const int64_t chist_seq = static_cast<int64_t>(kGdnVerifyTMax) * qkv_d;
    float* cur_rb =
        rbuf + (static_cast<int64_t>(side) * rbuf_nmax + rs) * seq_fl;
    const float* prv_rb =
        rbuf + (static_cast<int64_t>(prev_side) * rbuf_nmax + rs) * seq_fl;
    __half* cur_ch =
        conv_hist + (static_cast<int64_t>(side) * rbuf_nmax + rs) * chist_seq;
    const __half* prv_ch =
        conv_hist +
        (static_cast<int64_t>(prev_side) * rbuf_nmax + rs) * chist_seq;
    __half* cs_base = conv_state + static_cast<int64_t>(slot0) * qkv_d * 3;
    if (tid == 0) {
      smem.cur_rb = cur_rb;
      smem.prv_rb = prv_rb;
      smem.cur_ch = cur_ch;
      smem.prv_ch = prv_ch;
      smem.cs_base = cs_base;
    }

    if (warp < R0) {
      *reinterpret_cast<float4*>(&smem.rk[warp][lane * 4]) = __ldg(
          reinterpret_cast<const float4*>(prv_rb +
                                          (warp * num_k_heads + kh) * 128) +
          lane);
      if (lane == 0) {
        smem.rgb[warp] =
            __ldg(reinterpret_cast<const float2*>(prv_rb +
                                                  kGdnVerifyTMax * (q_d + v_d)) +
                  warp * num_v_heads + hv);
      }
    }
    stage_v_strip_inputs(v_base0, prv_rb, cs_base, prv_ch);

    const bool is_k = (tid >= 128);
    const int32_t c_local = tid & 127;
    const int32_t qk_ch = (is_k ? q_d : 0) + kh * 128 + c_local;
    __half qk_nc0, qk_nc1, qk_nc2;
    load_committed_conv3(cs_base, prv_ch, qkv_d, qk_ch, qk_nc0, qk_nc1, qk_nc2);

    if (Tc > 0) {
      const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(
          conv_weight + static_cast<int64_t>(qk_ch) * 4));
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float cb =
          (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + qk_ch)) : 0.0f;
      float c0 = __half2float(qk_nc0);
      float c1 = __half2float(qk_nc1);
      float c2 = __half2float(qk_nc2);
      float* dst_col = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
      const bool write_qk_hist = (blockIdx.x == 0 && is_h_owner);
      for (int32_t t = 0; t < Tc; ++t) {
        const __half xt_h = __ldg(
            qkv_ptr + static_cast<int64_t>(bos + t) * qkv_row_stride + qk_ch);
        if (write_qk_hist) {
          cur_ch[static_cast<int64_t>(t) * qkv_d + qk_ch] = xt_h;
        }
        const float xt = __half2float(xt_h);
        const float conv_val = fmaf(
            c0, w01.x, fmaf(c1, w01.y, fmaf(c2, w23.x, fmaf(xt, w23.y, cb))));
        c0 = c1;
        c1 = c2;
        c2 = xt;
        dst_col[t * 128] = silu_f32(conv_val);
      }

      if (warp == 7 && lane < Tc) {
        const float neg_exp_a = -expf(__ldg(a_log + hv));
        const float dt_b =
            dt_bias_fp32
                ? __ldg(static_cast<const float*>(dt_bias) + hv)
                : __half2float(__ldg(static_cast<const __half*>(dt_bias) + hv));
        const int64_t ba_row = static_cast<int64_t>(bos + lane) * ba_row_stride;
        const float b_val = __half2float(__ldg(b_ptr + ba_row + hv));
        const float a_val = __half2float(__ldg(a_ptr + ba_row + hv));
        const float decay = expf(neg_exp_a * softplus_f32(a_val + dt_b));
        const float beta = sigmoid_f32(b_val);
        smem.gb[lane] = make_float2(decay, beta);
      }
    }

    __syncthreads();

    if (R0 >= 3) {
      if (blockIdx.x == 0 && is_h_owner) {
        __half* qk_cs = cs_base + static_cast<int64_t>(qk_ch) * 3;
        qk_cs[0] = qk_nc0;
        qk_cs[1] = qk_nc1;
        qk_cs[2] = qk_nc2;
      }
    } else if (R0 > 0) {
      if (tid == 0) {
        const unsigned total_h_ctas =
            static_cast<unsigned>(kGridX) * static_cast<unsigned>(gqa_ratio);
        const unsigned key_idx = static_cast<unsigned>(n * num_k_heads + kh);
        const unsigned prev =
            gdn_atomic_add_acq_rel_gpu(&g_gdn_verify_conv_done[key_idx], 1u);
        s_is_last_conv = (prev == total_h_ctas - 1u);
        if (s_is_last_conv) {
          g_gdn_verify_conv_done[key_idx] = 0u;
        }
      }
    }

    compute_v_strip_conv();
    if (Tc > 0 && warp < Tc) {
      const float4 q4 =
          *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
      const float4 k4 =
          *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
      float sq =
          fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
      float sk =
          fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
      float skq =
          fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
      sq = warp_reduce_sum(sq);
      sk = warp_reduce_sum(sk);
      skq = warp_reduce_sum(skq);
      constexpr float kInvSqrt128 = 0.08838834764831844f;
      const float rq = rsqrtf(sq + 1e-6f) * kInvSqrt128;
      const float rk = rsqrtf(sk + 1e-6f);
      if (lane == 0) {
        smem.kq[warp] = skq * rq * rk;
      }
      *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
          make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
      *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
          make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
    }
    __syncthreads();

    if (R0 > 0 && R0 < 3 && s_is_last_conv) {
      __half* qk_cs = cs_base + static_cast<int64_t>(qk_ch) * 3;
      qk_cs[0] = qk_nc0;
      qk_cs[1] = qk_nc1;
      qk_cs[2] = qk_nc2;
    }
  }

  // 4 & 5. Loop over VStrips (1, 2, or 4) reusing SMEM Q/K/RK and st0/st1!
#pragma unroll 1
  for (int32_t strip = 0; strip < VStrips; ++strip) {
    const int32_t v_base = v_base0 + strip * 16;
    const int32_t row0 = v_base + warp * 2;
    if constexpr (VStrips > 1) {
      if (strip > 0) {
        __syncthreads();
        st_row += 16 * 128;
        st0 = __ldcs(reinterpret_cast<const float4*>(st_row) + l16);
        st1 = __ldcs(reinterpret_cast<const float4*>(st_row) + 16 + l16);
        stage_v_strip_inputs(v_base, smem.prv_rb, smem.cs_base, smem.prv_ch);
        __syncthreads();
        compute_v_strip_conv();
        __syncthreads();
      }
    }

    // 4. 2-Step Chunked 16-Lane Replay Recurrence (ZERO __syncthreads()!)
    if (R0 > 0) {
      int32_t t = 0;
#pragma unroll 1
      for (; t + 1 < R0; t += 2) {
        const float4 k0a =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 k0b =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        const float4 k1a =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][l16 * 4]);
        const float4 k1b =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][64 + l16 * 4]);
        float d0 = gdn_dot8(st0, st1, k0a, k0b);
        float d1 = gdn_dot8(st0, st1, k1a, k1b);
        float c10 = gdn_dot8(k1a, k1b, k0a, k0b);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, s);
          d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, s);
          c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, s);
        }
        const float2 rgb0 = smem.rgb[t];
        const float2 rgb1 = smem.rgb[t + 1];
        const float g0 = rgb0.x, b0 = rgb0.y, g1 = rgb1.x, b1 = rgb1.y;
        const float g01 = g0 * g1;
        const float u0 = (smem.rv[t][my_v_local] - g0 * d0) * b0;
        const float u1 =
            (smem.rv[t + 1][my_v_local] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
        const float w0 = g1 * u0;
        gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
        gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
      }
      if (t < R0) {
        const float2 rgb = smem.rgb[t];
        const float4 ka = *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = gdn_dot8(st0, st1, ka, kb);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, s);
        }
        const float u = (smem.rv[t][my_v_local] - rgb.x * d) * rgb.y;
        gdn_upd_f4_1step(st0, rgb.x, u, ka);
        gdn_upd_f4_1step(st1, rgb.x, u, kb);
      }
      gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + l16, st0);
      gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + 16 + l16, st1);
    }

    // 5. 2-Step Chunked 16-Lane Verify Recurrence (ZERO __syncthreads()!)
    if (Tc > 0) {
      auto emit_o_pair = [&](int32_t t_idx, float v0, float v1) {
        const int64_t o_off =
            (static_cast<int64_t>(bos + t_idx) * num_v_heads + hv) * 128 + row0;
        if (o_f32_scratch != nullptr) {
          gdn_stcg_f2(reinterpret_cast<float2*>(o_f32_scratch + o_off),
                      make_float2(v0, v1));
        } else {
          gdn_stcg_half2(output + o_off, __floats2half2_rn(v0, v1));
        }
      };

      int32_t tv = 0;
#pragma unroll 1
      for (; tv + 1 < Tc; tv += 2) {
        const float4 k0a =
            *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
        const float4 k0b =
            *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
        float d0 = gdn_dot8(st0, st1, k0a, k0b);
        float oq0, oq1, m10;
        {
          const float4 q0a =
              *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
          const float4 q0b =
              *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
          oq0 = gdn_dot8(st0, st1, q0a, q0b);
        }
        {
          const float4 q1a =
              *reinterpret_cast<const float4*>(&smem.q[tv + 1][l16 * 4]);
          const float4 q1b =
              *reinterpret_cast<const float4*>(&smem.q[tv + 1][64 + l16 * 4]);
          oq1 = gdn_dot8(st0, st1, q1a, q1b);
          m10 = gdn_dot8(q1a, q1b, k0a, k0b);
        }
        const float4 k1a =
            *reinterpret_cast<const float4*>(&smem.k[tv + 1][l16 * 4]);
        const float4 k1b =
            *reinterpret_cast<const float4*>(&smem.k[tv + 1][64 + l16 * 4]);
        float d1 = gdn_dot8(st0, st1, k1a, k1b);
        float c10 = gdn_dot8(k1a, k1b, k0a, k0b);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, s);
          d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, s);
          oq0 += __shfl_xor_sync(0xFFFFFFFFu, oq0, s);
          oq1 += __shfl_xor_sync(0xFFFFFFFFu, oq1, s);
          c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, s);
          m10 += __shfl_xor_sync(0xFFFFFFFFu, m10, s);
        }
        const float2 gb0 = smem.gb[tv];
        const float2 gb1 = smem.gb[tv + 1];
        const float g0 = gb0.x, b0 = gb0.y, g1 = gb1.x, b1 = gb1.y;
        const float g01 = g0 * g1;
        const float u0 = (smem.v[tv][my_v_local] - g0 * d0) * b0;
        const float o0 = fmaf(u0, smem.kq[tv], g0 * oq0);
        const float u1 =
            (smem.v[tv + 1][my_v_local] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
        const float o1 =
            fmaf(u1, smem.kq[tv + 1], fmaf(g1 * m10, u0, g01 * oq1));
        const float o0_hi = __shfl_xor_sync(0xFFFFFFFFu, o0, 16);
        const float o1_hi = __shfl_xor_sync(0xFFFFFFFFu, o1, 16);
        if (lane == 0) {
          emit_o_pair(tv, o0, o0_hi);
          emit_o_pair(tv + 1, o1, o1_hi);
        }
        if (tv + 2 < Tc) {
          const float w0 = g1 * u0;
          gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
          gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
        }
      }
      if (tv < Tc) {
        const float2 gb = smem.gb[tv];
        const float kq = smem.kq[tv];
        const float4 qa =
            *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
        const float4 qb =
            *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
        float d = gdn_dot8(st0, st1, ka, kb);
        float oq = gdn_dot8(st0, st1, qa, qb);
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, s);
          oq += __shfl_xor_sync(0xFFFFFFFFu, oq, s);
        }
        const float u = (smem.v[tv][my_v_local] - gb.x * d) * gb.y;
        const float ov = fmaf(u, kq, gb.x * oq);
        const float ov_hi = __shfl_xor_sync(0xFFFFFFFFu, ov, 16);
        if (lane == 0) {
          emit_o_pair(tv, ov, ov_hi);
        }
      }

      if constexpr (VStrips > 1) {
        const int32_t q_d = num_k_heads * 128;
        const int32_t qkv_d = (2 * num_k_heads + num_v_heads) * 128;
        const int32_t v_ch_b = 2 * q_d + hv * 128;
        if (tid < Tc * 4) {
          const int32_t vt = tid >> 2;
          const int32_t vc4 = (tid & 3) * 4;
          gdn_stcs_f4(
              reinterpret_cast<float4*>(smem.cur_rb + kGdnVerifyTMax * q_d +
                                        (vt * num_v_heads + hv) * 128 + v_base +
                                        vc4),
              *reinterpret_cast<const float4*>(&smem.v[vt][vc4]));
        }
        if (warp < Tc && lane < 16) {
          smem.cur_ch[static_cast<int64_t>(warp) * qkv_d + v_ch_b + v_base +
                      lane] = smem.vseq[3 + warp][lane];
        }
      }
    }
  }

  // 6. Atomic last-CTA Fused Gated RMSNorm (+ optional out_k16 twin).
  if (Tc > 0) {
    __threadfence();
    __syncthreads();
    __shared__ bool s_is_last_norm;
    if (tid == 0) {
      const unsigned prev = gdn_atomic_add_acq_rel_gpu(
          &g_gdn_verify_norm_done[blockIdx.y], 1u);
      s_is_last_norm = (prev == static_cast<unsigned>(kGridX - 1));
      if (s_is_last_norm) {
        g_gdn_verify_norm_done[blockIdx.y] = 0u;
      }
    }
    __syncthreads();

    if (s_is_last_norm) {
      __threadfence();
      gdn_verify_fused_norm_epilogue(
          output, out_k16, o_f32_scratch, z_ptr, norm_weight, bos, Tc, hv,
          num_v_heads, num_tokens, z_row_stride, rms_eps, gemma_norm, warp,
          lane);
    }

    // 7. Deferred non-critical streaming stores into rbuf + V conv_hist.
    const int32_t q_d = num_k_heads * 128;
    const int32_t v_d = num_v_heads * 128;
    float* cur_rb = smem.cur_rb;
    if constexpr (VStrips == 1) {
      const int32_t qkv_d = 2 * q_d + v_d;
      const int32_t v_ch_b = 2 * q_d + hv * 128;
      if (tid < Tc * 4) {
        const int32_t vt = tid >> 2;
        const int32_t vc4 = (tid & 3) * 4;
        gdn_stcs_f4(
            reinterpret_cast<float4*>(cur_rb + kGdnVerifyTMax * q_d +
                                      (vt * num_v_heads + hv) * 128 + v_base0 +
                                      vc4),
            *reinterpret_cast<const float4*>(&smem.v[vt][vc4]));
      }
      if (warp < Tc && lane < 16) {
        smem.cur_ch[static_cast<int64_t>(warp) * qkv_d + v_ch_b + v_base0 +
                    lane] = smem.vseq[3 + warp][lane];
      }
    }
    if (blockIdx.x == 0 && warp < Tc) {
      const int32_t gqa_ratio = num_v_heads / num_k_heads;
      const int32_t kh = hv / gqa_ratio;
      if (hv == kh * gqa_ratio) {
        gdn_stcs_f4(reinterpret_cast<float4*>(cur_rb +
                                              (warp * num_k_heads + kh) * 128) +
                        lane,
                    *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
      }
      if (lane == 0) {
        gdn_stcs_f2(reinterpret_cast<float2*>(cur_rb +
                                              kGdnVerifyTMax * (q_d + v_d)) +
                        warp * num_v_heads + hv,
                    smem.gb[warp]);
      }
    }
  }
}


// Wave-Exact Single-Wave 3-in-1 Fused GDN Verify Kernel (total_heads <= 20):
//   - Fills up to 80 SMs in strictly 1.0 wave (1 CTA/SM, zero 2nd-wave tail!):
//       * total_heads <= 8  (e.g. Qwen4 HV=8):  kGridX=10, 416t, 32-lane -> 80 CTAs
//       * total_heads <= 13 (e.g. 27B HV=12):   kGridX=6,  384t, 16-lane -> 72 CTAs
//       * total_heads <= 20 (e.g. TP2 HV=16):   kGridX=4,  512t, 16-lane -> 64..80 CTAs
//   - Hoists all Tc qkv_ptr loads into one parallel HBM2 wave before SiLU,
//     uses __stcs for conv_hist/conv_state, precomputes replay rc10 in parallel
//     with Phase 1b Q/K L2-norm, and runs non-divergent bit-exact FP32 2-step
//     recurrence (regs <= 80, STACK == 0, LOCAL == 0, CUDA Graph safe).
template <int32_t kGridX, bool kUse32Lane, int32_t kThreads>
__global__ __launch_bounds__(kThreads, 1) void gdn_verify_fused_3in1_1wave_kernel(
    const __half* __restrict__ qkv_ptr, const __half* __restrict__ z_ptr,
    const __half* __restrict__ b_ptr, const __half* __restrict__ a_ptr,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    __half* __restrict__ conv_state, float* __restrict__ ssm_state,
    float* __restrict__ rbuf, __half* __restrict__ conv_hist,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ replay_lens, const int32_t* __restrict__ rmap,
    __half* __restrict__ output, __half* __restrict__ out_k16,
    float* __restrict__ o_f32_scratch, int32_t num_tokens, int32_t num_k_heads,
    int32_t num_v_heads, int32_t num_slots, int32_t rbuf_nmax,
    int32_t qkv_row_stride, int32_t z_row_stride, int32_t ba_row_stride,
    float rms_eps, bool dt_bias_fp32, bool gemma_norm) {
  constexpr int32_t kBaseRows = 128 / kGridX;
  constexpr int32_t kRemRows = 128 - kBaseRows * kGridX;
  constexpr int32_t kNumWarps = kThreads / 32;
  static_assert(kNumWarps >= 12);
  static_assert((kUse32Lane ? kNumWarps : (kNumWarps * 2)) >=
                kBaseRows + (kRemRows > 0 ? 1 : 0));

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t v_base0 = bx * kBaseRows + (bx < kRemRows ? bx : kRemRows);
  const int32_t v_cnt = kBaseRows + (bx < kRemRows ? 1 : 0);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t hw = lane >> 4;
  const int32_t l16 = lane & 15;
  const int32_t my_v_local = kUse32Lane ? warp : (warp * 2 + hw);
  const bool has_vrow = (my_v_local < v_cnt);
  const int32_t safe_v_local = has_vrow ? my_v_local : 0;

  const int32_t n = static_cast<int32_t>(blockIdx.y) / num_v_heads;
  const int32_t hv = static_cast<int32_t>(blockIdx.y) - n * num_v_heads;

  const int32_t bos =
      (query_start_loc != nullptr) ? __ldg(query_start_loc + n) : 0;
  const int32_t eos =
      (query_start_loc != nullptr) ? __ldg(query_start_loc + n + 1) : 0;
  const int32_t Tc = min(max(0, eos - bos), kGdnVerifyTMax);
  const int32_t R0 = (replay_lens != nullptr)
                         ? min(max(0, __ldg(replay_lens + n)), kGdnVerifyTMax)
                         : 0;
  if (Tc == 0 && R0 == 0) {
    return;
  }

  const int32_t slot0 = __ldg(state_slots + n);
  const int32_t rmap_n = __ldg(rmap + n);
  const int32_t rs = rmap_n >> 1;
  if (slot0 < 0 || slot0 >= num_slots || rmap_n < 0 || rs >= rbuf_nmax) {
    if (Tc > 0 && output != nullptr && warp < Tc && lane < v_cnt) {
      const int32_t tok = bos + warp;
      const int32_t v_col = v_base0 + lane;
      const __half zh = __float2half_rn(0.0f);
      output[(static_cast<int64_t>(tok) * num_v_heads + hv) * 128 + v_col] = zh;
      if (out_k16 != nullptr) {
        const int64_t grp = static_cast<int64_t>(hv) * 8 + (v_col >> 4);
        out_k16[(grp * static_cast<int64_t>(num_tokens) + tok) * 16 +
                (v_col & 15)] = zh;
      }
    }
    return;
  }

  // 1. Issue cold-L2 streaming HBM loads for assigned V-rows immediately so
  //    HBM2 latency overlaps with parallel Phase 1!
  float* st_row =
      ssm_state +
      (static_cast<int64_t>(slot0) * num_v_heads + hv) * (128LL * 128LL) +
      static_cast<int64_t>(v_base0 + safe_v_local) * 128LL;
  float4 st0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 st1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has_vrow) {
    if constexpr (kUse32Lane) {
      st0 = __ldcs(reinterpret_cast<const float4*>(st_row) + lane);
    } else {
      st0 = __ldcs(reinterpret_cast<const float4*>(st_row) + l16);
      st1 = __ldcs(reinterpret_cast<const float4*>(st_row) + 16 + l16);
    }
  }

  if (bx == 0 && Tc > 0 && z_ptr != nullptr) {
    if (warp < Tc && (lane & 3) == 0) {
      gdn_prefetch_l2(z_ptr + static_cast<int64_t>(bos + warp) * z_row_stride +
                      static_cast<int64_t>(hv) * 128 + lane * 4);
    }
    if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
      gdn_prefetch_l2(norm_weight + lane * 4);
    }
  }

  __shared__ GdnVerify512Smem smem;
  __shared__ bool s_is_last_conv;

  // 2 & 3. Parallel hoisted Phase 1 + Phase 1b (scoped so Phase 1 regs die
  //    before the recurrence loop).
  {
    const uint32_t side = static_cast<uint32_t>(rmap_n & 1);
    const uint32_t prev_side = side ^ 1u;
    const int32_t gqa_ratio = num_v_heads / num_k_heads;
    const int32_t kh = hv / gqa_ratio;
    const bool is_h_owner = (hv == kh * gqa_ratio);
    const int32_t q_d = num_k_heads * 128;
    const int32_t v_d = num_v_heads * 128;
    const int32_t qkv_d = 2 * q_d + v_d;
    const int64_t seq_fl = gdn_verify_rbuf_seq_floats(num_k_heads, num_v_heads);
    const int64_t chist_seq = static_cast<int64_t>(kGdnVerifyTMax) * qkv_d;
    float* cur_rb =
        rbuf + (static_cast<int64_t>(side) * rbuf_nmax + rs) * seq_fl;
    const float* prv_rb =
        rbuf + (static_cast<int64_t>(prev_side) * rbuf_nmax + rs) * seq_fl;
    __half* cur_ch =
        conv_hist + (static_cast<int64_t>(side) * rbuf_nmax + rs) * chist_seq;
    const __half* prv_ch =
        conv_hist +
        (static_cast<int64_t>(prev_side) * rbuf_nmax + rs) * chist_seq;
    __half* cs_base = conv_state + static_cast<int64_t>(slot0) * qkv_d * 3;
    if (tid == 0) {
      smem.cur_rb = cur_rb;
    }

    auto load_committed_conv3 = [&](int32_t ch, __half& nc0, __half& nc1,
                                    __half& nc2) {
      const __half* cs = cs_base + static_cast<int64_t>(ch) * 3;
      if (R0 == 0) {
        nc0 = __ldg(cs + 0); nc1 = __ldg(cs + 1); nc2 = __ldg(cs + 2);
      } else if (R0 == 1) {
        nc0 = __ldg(cs + 1); nc1 = __ldg(cs + 2); nc2 = __ldg(prv_ch + ch);
      } else if (R0 == 2) {
        nc0 = __ldg(cs + 2); nc1 = __ldg(prv_ch + ch);
        nc2 = __ldg(prv_ch + qkv_d + ch);
      } else {
        nc0 = __ldg(prv_ch + static_cast<int64_t>(R0 - 3) * qkv_d + ch);
        nc1 = __ldg(prv_ch + static_cast<int64_t>(R0 - 2) * qkv_d + ch);
        nc2 = __ldg(prv_ch + static_cast<int64_t>(R0 - 1) * qkv_d + ch);
      }
    };

    auto run_conv1d_hoisted = [&](int32_t ch, __half nc0, __half nc1,
                                  __half nc2, float* dst_col,
                                  int32_t dst_stride, bool write_hist) {
      const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(
          conv_weight + static_cast<int64_t>(ch) * 4));
      const __half cb_h = (conv_bias != nullptr) ? __ldg(conv_bias + ch)
                                                 : __ushort_as_half(0u);
      const __half* xp =
          qkv_ptr + static_cast<int64_t>(bos) * qkv_row_stride + ch;
      auto ld_x = [&](int32_t t) -> __half {
        return (t < Tc) ? __ldg(xp + static_cast<int64_t>(t) * qkv_row_stride)
                        : __ushort_as_half(0u);
      };
      const __half x0 = ld_x(0), x1 = ld_x(1), x2 = ld_x(2);
      const __half x3 = ld_x(3), x4 = ld_x(4);
      __half x5 = __ushort_as_half(0u), x6 = __ushort_as_half(0u);
      __half x7 = __ushort_as_half(0u);
      if (Tc > 5) {
        x5 = __ldg(xp + static_cast<int64_t>(5) * qkv_row_stride);
        if (Tc > 6) x6 = __ldg(xp + static_cast<int64_t>(6) * qkv_row_stride);
        if (Tc > 7) x7 = __ldg(xp + static_cast<int64_t>(7) * qkv_row_stride);
      }

      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float cb = __half2float(cb_h);
      auto conv4 = [&](float a, float b, float c, float d) -> float {
        return silu_f32(
            fmaf(a, w01.x, fmaf(b, w01.y, fmaf(c, w23.x, fmaf(d, w23.y, cb)))));
      };
      const float f0 = __half2float(nc0), f1 = __half2float(nc1);
      const float f2 = __half2float(nc2);
      const float fx0 = __half2float(x0), fx1 = __half2float(x1);
      const float fx2 = __half2float(x2), fx3 = __half2float(x3);
      const float fx4 = __half2float(x4);

      if (0 < Tc) dst_col[0 * dst_stride] = conv4(f0, f1, f2, fx0);
      if (1 < Tc) dst_col[1 * dst_stride] = conv4(f1, f2, fx0, fx1);
      if (2 < Tc) dst_col[2 * dst_stride] = conv4(f2, fx0, fx1, fx2);
      if (3 < Tc) dst_col[3 * dst_stride] = conv4(fx0, fx1, fx2, fx3);
      if (4 < Tc) dst_col[4 * dst_stride] = conv4(fx1, fx2, fx3, fx4);
      if (Tc > 5) {
        const float fx5 = __half2float(x5);
        dst_col[5 * dst_stride] = conv4(fx2, fx3, fx4, fx5);
        if (Tc > 6) {
          const float fx6 = __half2float(x6);
          dst_col[6 * dst_stride] = conv4(fx3, fx4, fx5, fx6);
          if (Tc > 7) {
            dst_col[7 * dst_stride] = conv4(fx4, fx5, fx6, __half2float(x7));
          }
        }
      }
      if (write_hist) {
        if (0 < Tc) __stcs(cur_ch + static_cast<int64_t>(0) * qkv_d + ch, x0);
        if (1 < Tc) __stcs(cur_ch + static_cast<int64_t>(1) * qkv_d + ch, x1);
        if (2 < Tc) __stcs(cur_ch + static_cast<int64_t>(2) * qkv_d + ch, x2);
        if (3 < Tc) __stcs(cur_ch + static_cast<int64_t>(3) * qkv_d + ch, x3);
        if (4 < Tc) __stcs(cur_ch + static_cast<int64_t>(4) * qkv_d + ch, x4);
        if (Tc > 5) {
          __stcs(cur_ch + static_cast<int64_t>(5) * qkv_d + ch, x5);
          if (Tc > 6) __stcs(cur_ch + static_cast<int64_t>(6) * qkv_d + ch, x6);
          if (Tc > 7) __stcs(cur_ch + static_cast<int64_t>(7) * qkv_d + ch, x7);
        }
      }
    };

    int32_t qk_ch = 0;
    __half qk_nc0 = __ushort_as_half(0u);
    __half qk_nc1 = __ushort_as_half(0u);
    __half qk_nc2 = __ushort_as_half(0u);
    if (tid < 256) {
      const bool is_k = (tid >= 128);
      const int32_t c_local = tid & 127;
      qk_ch = (is_k ? q_d : 0) + kh * 128 + c_local;
      load_committed_conv3(qk_ch, qk_nc0, qk_nc1, qk_nc2);
      if (Tc > 0) {
        run_conv1d_hoisted(qk_ch, qk_nc0, qk_nc1, qk_nc2,
                           is_k ? &smem.k[0][c_local] : &smem.q[0][c_local],
                           128, (bx == 0 && is_h_owner));
      }
    } else if (warp == 8) {
      if (lane < v_cnt) {
        const int32_t v_ch = 2 * q_d + hv * 128 + v_base0 + lane;
        __half vc0, vc1, vc2;
        load_committed_conv3(v_ch, vc0, vc1, vc2);
        if (Tc > 0) {
          run_conv1d_hoisted(v_ch, vc0, vc1, vc2, &smem.v[0][lane], 32, true);
        }
        if (R0 > 0) {
          __half* vcs = cs_base + static_cast<int64_t>(v_ch) * 3;
          __stcs(vcs + 0, vc0);
          __stcs(vcs + 1, vc1);
          __stcs(vcs + 2, vc2);
        }
      }
    } else if (warp == 9) {
      if (Tc > 0 && lane < Tc) {
        const float neg_exp_a = -expf(__ldg(a_log + hv));
        const float dt_b =
            dt_bias_fp32
                ? __ldg(static_cast<const float*>(dt_bias) + hv)
                : __half2float(__ldg(static_cast<const __half*>(dt_bias) + hv));
        const int64_t ba_row = static_cast<int64_t>(bos + lane) * ba_row_stride;
        const float b_val = __half2float(__ldg(b_ptr + ba_row + hv));
        const float a_val = __half2float(__ldg(a_ptr + ba_row + hv));
        smem.gb[lane] = make_float2(
            expf(neg_exp_a * softplus_f32(a_val + dt_b)), sigmoid_f32(b_val));
      }
      if (R0 > 0 && lane < R0) {
        smem.rgb[lane] =
            __ldg(reinterpret_cast<const float2*>(prv_rb +
                                                  kGdnVerifyTMax * (q_d + v_d)) +
                  lane * num_v_heads + hv);
      }
    } else if (R0 > 0) {
      constexpr int32_t kRkWarps = kNumWarps - 10;
      for (int32_t r = warp - 10; r < R0; r += kRkWarps) {
        *reinterpret_cast<float4*>(&smem.rk[r][lane * 4]) = __ldg(
            reinterpret_cast<const float4*>(prv_rb +
                                            (r * num_k_heads + kh) * 128) +
            lane);
        if (lane < v_cnt) {
          smem.rv[r][lane] = __ldg(prv_rb + kGdnVerifyTMax * q_d +
                                   (r * num_v_heads + hv) * 128 + v_base0 +
                                   lane);
        }
      }
    }

    __syncthreads();

    if (R0 >= 3) {
      if (bx == 0 && is_h_owner && tid < 256) {
        __half* qk_cs = cs_base + static_cast<int64_t>(qk_ch) * 3;
        __stcs(qk_cs + 0, qk_nc0);
        __stcs(qk_cs + 1, qk_nc1);
        __stcs(qk_cs + 2, qk_nc2);
      }
    } else if (R0 > 0) {
      if (tid == 0) {
        const unsigned total_h_ctas =
            static_cast<unsigned>(kGridX) * static_cast<unsigned>(gqa_ratio);
        const unsigned key_idx = static_cast<unsigned>(n * num_k_heads + kh);
        const unsigned prev =
            gdn_atomic_add_acq_rel_gpu(&g_gdn_verify_conv_done[key_idx], 1u);
        s_is_last_conv = (prev == total_h_ctas - 1u);
        if (s_is_last_conv) {
          g_gdn_verify_conv_done[key_idx] = 0u;
        }
      }
    }

    // Phase 1b: Warps 0..Tc-1 normalize Q/K; Warps 8..11 precompute rc10.
    if (Tc > 0 && warp < Tc) {
      const float4 q4 =
          *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
      const float4 k4 =
          *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
      float sq = warp_reduce_sum(
          fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w))));
      float sk = warp_reduce_sum(
          fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w))));
      float skq = warp_reduce_sum(
          fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w))));
      constexpr float kInvSqrt128 = 0.08838834764831844f;
      const float rq = rsqrtf(sq + 1e-6f) * kInvSqrt128;
      const float rk = rsqrtf(sk + 1e-6f);
      if (lane == 0) {
        smem.kq[warp] = skq * rq * rk;
      }
      *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
          make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
      *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
          make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
    } else if (warp >= 8 && warp < 12) {
      const int32_t p = warp - 8;
      if (2 * p + 1 < R0) {
        const float4 a =
            *reinterpret_cast<const float4*>(&smem.rk[2 * p][lane * 4]);
        const float4 b =
            *reinterpret_cast<const float4*>(&smem.rk[2 * p + 1][lane * 4]);
        const float c = warp_reduce_sum(
            fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))));
        if (lane == 0) {
          smem.rc10[p] = c;
        }
      }
    }
    __syncthreads();

    if (R0 > 0 && R0 < 3 && s_is_last_conv && tid < 256) {
      __half* qk_cs = cs_base + static_cast<int64_t>(qk_ch) * 3;
      __stcs(qk_cs + 0, qk_nc0);
      __stcs(qk_cs + 1, qk_nc1);
      __stcs(qk_cs + 2, qk_nc2);
    }
  }

  auto dot_st = [&](const float4& a, const float4& b) -> float {
    if constexpr (kUse32Lane) {
      return fmaf(st0.x, a.x, fmaf(st0.y, a.y, fmaf(st0.z, a.z, st0.w * a.w)));
    } else {
      return gdn_dot8(st0, st1, a, b);
    }
  };
  auto dot_vec = [&](const float4& x0, const float4& x1, const float4& y0,
                     const float4& y1) -> float {
    if constexpr (kUse32Lane) {
      return fmaf(x0.x, y0.x, fmaf(x0.y, y0.y, fmaf(x0.z, y0.z, x0.w * y0.w)));
    } else {
      return gdn_dot8(x0, x1, y0, y1);
    }
  };
  auto reduce_lane = [](float v) -> float {
    constexpr int kStart = kUse32Lane ? 16 : 8;
#pragma unroll
    for (int s = kStart; s > 0; s >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    return v;
  };
  const int32_t lane_off = kUse32Lane ? (lane * 4) : (l16 * 4);
  const bool is_lane0 = ((kUse32Lane ? lane : l16) == 0);

  auto load_smem_hi = [&](const float row[128]) -> float4 {
    if constexpr (kUse32Lane) {
      return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
      return *reinterpret_cast<const float4*>(&row[64 + lane_off]);
    }
  };

  // 4. 2-Step Chunked Replay Recurrence (non-divergent FP32, 0 barriers!)
  if (R0 > 0) {
    int32_t t = 0;
#pragma unroll 1
    for (; t + 1 < R0; t += 2) {
      const float4 k0a = *reinterpret_cast<const float4*>(&smem.rk[t][lane_off]);
      const float4 k0b = load_smem_hi(smem.rk[t]);
      const float4 k1a = *reinterpret_cast<const float4*>(&smem.rk[t + 1][lane_off]);
      const float4 k1b = load_smem_hi(smem.rk[t + 1]);
      const float d0 = reduce_lane(dot_st(k0a, k0b));
      const float d1 = reduce_lane(dot_st(k1a, k1b));
      const float c10 = smem.rc10[t >> 1];
      const float2 rgb0 = smem.rgb[t], rgb1 = smem.rgb[t + 1];
      const float g01 = rgb0.x * rgb1.x;
      const float u0 = (smem.rv[t][safe_v_local] - rgb0.x * d0) * rgb0.y;
      const float u1 =
          (smem.rv[t + 1][safe_v_local] - fmaf(rgb1.x * c10, u0, g01 * d1)) *
          rgb1.y;
      const float w0 = rgb1.x * u0;
      gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
      if constexpr (!kUse32Lane) gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
    }
    if (t < R0) {
      const float2 rgb = smem.rgb[t];
      const float4 ka = *reinterpret_cast<const float4*>(&smem.rk[t][lane_off]);
      const float4 kb = load_smem_hi(smem.rk[t]);
      const float d = reduce_lane(dot_st(ka, kb));
      const float u = (smem.rv[t][safe_v_local] - rgb.x * d) * rgb.y;
      gdn_upd_f4_1step(st0, rgb.x, u, ka);
      if constexpr (!kUse32Lane) gdn_upd_f4_1step(st1, rgb.x, u, kb);
    }
    if (has_vrow) {
      if constexpr (kUse32Lane) {
        gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + lane, st0);
      } else {
        gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + l16, st0);
        gdn_stcs_f4(reinterpret_cast<float4*>(st_row) + 16 + l16, st1);
      }
    }
  }

  // 5. 2-Step Chunked Verify Recurrence (non-divergent FP32, SMEM o stage!)
  if (Tc > 0) {
    int32_t tv = 0;
#pragma unroll 1
    for (; tv + 1 < Tc; tv += 2) {
      const float4 k0a = *reinterpret_cast<const float4*>(&smem.k[tv][lane_off]);
      const float4 k0b = load_smem_hi(smem.k[tv]);
      const float4 q0a = *reinterpret_cast<const float4*>(&smem.q[tv][lane_off]);
      const float4 q0b = load_smem_hi(smem.q[tv]);
      const float4 q1a = *reinterpret_cast<const float4*>(&smem.q[tv + 1][lane_off]);
      const float4 q1b = load_smem_hi(smem.q[tv + 1]);
      const float4 k1a = *reinterpret_cast<const float4*>(&smem.k[tv + 1][lane_off]);
      const float4 k1b = load_smem_hi(smem.k[tv + 1]);
      const float d0 = reduce_lane(dot_st(k0a, k0b));
      const float d1 = reduce_lane(dot_st(k1a, k1b));
      const float oq0 = reduce_lane(dot_st(q0a, q0b));
      const float oq1 = reduce_lane(dot_st(q1a, q1b));
      const float c10 = reduce_lane(dot_vec(k1a, k1b, k0a, k0b));
      const float m10 = reduce_lane(dot_vec(q1a, q1b, k0a, k0b));
      const float2 gb0 = smem.gb[tv], gb1 = smem.gb[tv + 1];
      const float g01 = gb0.x * gb1.x;
      const float u0 = (smem.v[tv][safe_v_local] - gb0.x * d0) * gb0.y;
      const float o0 = fmaf(u0, smem.kq[tv], gb0.x * oq0);
      const float u1 =
          (smem.v[tv + 1][safe_v_local] - fmaf(gb1.x * c10, u0, g01 * d1)) *
          gb1.y;
      const float o1 =
          fmaf(u1, smem.kq[tv + 1], fmaf(gb1.x * m10, u0, g01 * oq1));
      if (has_vrow && is_lane0) {
        smem.o[tv][my_v_local] = o0;
        smem.o[tv + 1][my_v_local] = o1;
      }
      if (tv + 2 < Tc) {
        const float w0 = gb1.x * u0;
        gdn_upd_f4_2step(st0, g01, w0, k0a, u1, k1a);
        if constexpr (!kUse32Lane) gdn_upd_f4_2step(st1, g01, w0, k0b, u1, k1b);
      }
    }
    if (tv < Tc) {
      const float2 gb = smem.gb[tv];
      const float4 qa = *reinterpret_cast<const float4*>(&smem.q[tv][lane_off]);
      const float4 qb = load_smem_hi(smem.q[tv]);
      const float4 ka = *reinterpret_cast<const float4*>(&smem.k[tv][lane_off]);
      const float4 kb = load_smem_hi(smem.k[tv]);
      const float d = reduce_lane(dot_st(ka, kb));
      const float oq = reduce_lane(dot_st(qa, qb));
      const float u = (smem.v[tv][safe_v_local] - gb.x * d) * gb.y;
      if (has_vrow && is_lane0) {
        smem.o[tv][my_v_local] = fmaf(u, smem.kq[tv], gb.x * oq);
      }
    }

    // 6. L2-coherent o flush + last-CTA Fused Gated RMSNorm.
    __syncthreads();
    if (warp < Tc && lane < v_cnt) {
      const int64_t o_off =
          (static_cast<int64_t>(bos + warp) * num_v_heads + hv) * 128 + v_base0;
      if (o_f32_scratch != nullptr) {
        gdn_stcg_f32(o_f32_scratch + o_off + lane, smem.o[warp][lane]);
      } else {
        gdn_stcg_half(output + o_off + lane, __float2half_rn(smem.o[warp][lane]));
      }
    }
    __threadfence();
    __syncthreads();

    __shared__ bool s_is_last_norm;
    if (tid == 0) {
      const unsigned prev = gdn_atomic_add_acq_rel_gpu(
          &g_gdn_verify_norm_done[blockIdx.y], 1u);
      s_is_last_norm = (prev == static_cast<unsigned>(kGridX - 1));
      if (s_is_last_norm) {
        g_gdn_verify_norm_done[blockIdx.y] = 0u;
      }
    }
    __syncthreads();

    if (s_is_last_norm) {
      __threadfence();
      gdn_verify_fused_norm_epilogue(
          output, out_k16, o_f32_scratch, z_ptr, norm_weight, bos, Tc, hv,
          num_v_heads, num_tokens, z_row_stride, rms_eps, gemma_norm, warp,
          lane);
    }

    // 7. Deferred non-critical streaming stores into rbuf (V, K, gb).
    const int32_t q_d = num_k_heads * 128;
    const int32_t v_d = num_v_heads * 128;
    float* cur_rb = smem.cur_rb;
    if (warp < Tc && lane < v_cnt) {
      __stcs(cur_rb + kGdnVerifyTMax * q_d +
                 (warp * num_v_heads + hv) * 128 + v_base0 + lane,
             smem.v[warp][lane]);
    }
    if (bx == 0 && warp < Tc) {
      const int32_t gqa_ratio = num_v_heads / num_k_heads;
      const int32_t kh = hv / gqa_ratio;
      if (hv == kh * gqa_ratio) {
        gdn_stcs_f4(reinterpret_cast<float4*>(cur_rb +
                                              (warp * num_k_heads + kh) * 128) +
                        lane,
                    *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
      }
      if (lane == 0) {
        gdn_stcs_f2(reinterpret_cast<float2*>(cur_rb +
                                              kGdnVerifyTMax * (q_d + v_d)) +
                        warp * num_v_heads + hv,
                    smem.gb[warp]);
      }
    }
  }
}

}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_gdn_verify_fused_3in1(OnecatSession sess,
                                          const OnecatGdnVerify3In1Desc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gdn_verify_fused_3in1: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_k_heads = desc->num_k_heads;
  const int32_t num_v_heads = desc->num_v_heads;
  const int32_t num_slots = desc->num_slots;
  const int32_t rbuf_nmax = desc->rbuf_nmax;
  if (num_seqs <= 0) {
    return ONECAT_OK;
  }
  if (num_tokens < 0 || num_k_heads <= 0 || num_v_heads <= 0 ||
      (num_v_heads % num_k_heads) != 0 ||
      num_seqs * num_v_heads > kGdnVerifyMaxHeads || num_slots <= 0 ||
      rbuf_nmax <= 0) {
    onecat::detail::set_last_error(
        "onecat_gdn_verify_fused_3in1: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->conv_state == nullptr || desc->ssm_state == nullptr ||
      desc->rbuf == nullptr || desc->conv_hist == nullptr ||
      desc->state_slots == nullptr || desc->rmap == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gdn_verify_fused_3in1: null required state buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens > 0 &&
      (desc->qkv_ptr == nullptr || desc->z_ptr == nullptr ||
       desc->b_ptr == nullptr || desc->a_ptr == nullptr ||
       desc->conv_weight == nullptr || desc->a_log == nullptr ||
       desc->dt_bias == nullptr || desc->norm_weight == nullptr ||
       desc->query_start_loc == nullptr || desc->output == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_gdn_verify_fused_3in1: null verify input/output buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->o_f32_scratch != nullptr) {
    if ((reinterpret_cast<uintptr_t>(desc->o_f32_scratch) & 15u) != 0u) {
      onecat::detail::set_last_error(
          "onecat_gdn_verify_fused_3in1: o_f32_scratch must be 16-byte "
          "aligned");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (static_cast<const void*>(desc->o_f32_scratch) == desc->output) {
      onecat::detail::set_last_error(
          "onecat_gdn_verify_fused_3in1: o_f32_scratch must not alias output");
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t total_heads = num_seqs * num_v_heads;
  auto launch_3in1 = [&]<int32_t VStrips>() {
    const dim3 grid(static_cast<unsigned int>(8 / VStrips),
                    static_cast<unsigned int>(total_heads));
    gdn_verify_fused_3in1_kernel<VStrips><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qkv_ptr),
        static_cast<const __half*>(desc->z_ptr),
        static_cast<const __half*>(desc->b_ptr),
        static_cast<const __half*>(desc->a_ptr),
        static_cast<const __half*>(desc->conv_weight),
        static_cast<const __half*>(desc->conv_bias),
        static_cast<const float*>(desc->a_log), desc->dt_bias,
        static_cast<const __half*>(desc->norm_weight),
        static_cast<__half*>(desc->conv_state),
        static_cast<float*>(desc->ssm_state), static_cast<float*>(desc->rbuf),
        static_cast<__half*>(desc->conv_hist), desc->state_slots,
        desc->query_start_loc, desc->replay_lens, desc->rmap,
        static_cast<__half*>(desc->output), static_cast<__half*>(desc->out_k16),
        desc->o_f32_scratch, num_tokens, num_k_heads, num_v_heads, num_slots,
        rbuf_nmax, desc->qkv_row_stride, desc->z_row_stride,
        desc->ba_row_stride, desc->rms_eps, desc->dt_bias_fp32,
        desc->gemma_norm);
  };
  auto launch_1wave = [&]<int32_t kGridX, bool kUse32Lane, int32_t kThreads>() {
    const dim3 grid(static_cast<unsigned int>(kGridX),
                    static_cast<unsigned int>(total_heads));
    gdn_verify_fused_3in1_1wave_kernel<kGridX, kUse32Lane, kThreads>
        <<<grid, kThreads, 0, cu_stream>>>(
            static_cast<const __half*>(desc->qkv_ptr),
            static_cast<const __half*>(desc->z_ptr),
            static_cast<const __half*>(desc->b_ptr),
            static_cast<const __half*>(desc->a_ptr),
            static_cast<const __half*>(desc->conv_weight),
            static_cast<const __half*>(desc->conv_bias),
            static_cast<const float*>(desc->a_log), desc->dt_bias,
            static_cast<const __half*>(desc->norm_weight),
            static_cast<__half*>(desc->conv_state),
            static_cast<float*>(desc->ssm_state),
            static_cast<float*>(desc->rbuf),
            static_cast<__half*>(desc->conv_hist), desc->state_slots,
            desc->query_start_loc, desc->replay_lens, desc->rmap,
            static_cast<__half*>(desc->output),
            static_cast<__half*>(desc->out_k16), desc->o_f32_scratch,
            num_tokens, num_k_heads, num_v_heads, num_slots, rbuf_nmax,
            desc->qkv_row_stride, desc->z_row_stride, desc->ba_row_stride,
            desc->rms_eps, desc->dt_bias_fp32, desc->gemma_norm);
  };
  if (total_heads <= 8) {
    launch_1wave.template operator()<10, true, 416>();
  } else if (total_heads <= 13) {
    launch_1wave.template operator()<6, false, 384>();
  } else if (total_heads <= 20) {
    launch_1wave.template operator()<4, false, 512>();
  } else if (total_heads <= 48) {
    launch_3in1.template operator()<2>();
  } else {
    launch_3in1.template operator()<4>();
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gdn_verify_fused_3in1");
}

}  // extern "C"
