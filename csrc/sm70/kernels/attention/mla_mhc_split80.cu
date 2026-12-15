// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 mHC Split-80 & SH5 WMMA Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "comm/nvlink_comm_common.cuh"
#include "mla_common.cuh"

namespace {

__global__ __launch_bounds__(256, 4) void v41_mhc_proj_norm_split80_k20480_kernel(
    const float* __restrict__ hidden_fp32, const __half* __restrict__ fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens) {
  __shared__ float4 s_x[8][64];

  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t bm = min(8, num_tokens - tok_base);
  if (bm <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (warp < bm) {
    const int32_t tok = tok_base + warp;
    const float4* x4 =
        reinterpret_cast<const float4*>(hidden_fp32 + static_cast<int64_t>(tok) * 20480) +
        split * 64;
    const float4 xv0 = __ldg(x4 + lane);
    const float4 xv1 = __ldg(x4 + lane + 32);
    s_x[warp][lane] = xv0;
    s_x[warp][lane + 32] = xv1;
    float sq = fmaf(xv0.x, xv0.x, fmaf(xv0.y, xv0.y, fmaf(xv0.z, xv0.z, xv0.w * xv0.w)));
    sq = fmaf(xv1.x, xv1.x, fmaf(xv1.y, xv1.y, fmaf(xv1.z, xv1.z, fmaf(xv1.w, xv1.w, sq))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    if (lane == 0) {
      partials_fp32[(static_cast<int64_t>(tok) * 25 + 24) * 80 + split] = sq;
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int32_t c = warp * 3 + r;
    const uint2* w4 =
        reinterpret_cast<const uint2*>(fn_fp16 + static_cast<int64_t>(c) * 20480) +
        split * 64;
    const uint2 wu0 = __ldg(w4 + lane);
    const uint2 wu1 = __ldg(w4 + lane + 32);
    const float2 wa0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.x));
    const float2 wb0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.y));
    const float2 wa1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.x));
    const float2 wb1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.y));
    for (int m = 0; m < bm; ++m) {
      const float4 xv0 = s_x[m][lane];
      const float4 xv1 = s_x[m][lane + 32];
      float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
      d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
      }
      if (lane == 0) {
        partials_fp32[(static_cast<int64_t>(tok_base + m) * 25 + c) * 80 + split] = d;
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void v41_mhc_sinkhorn_reduce80_kernel(
    const float* __restrict__ partials_fp32, const float* __restrict__ scale_fp32,
    const float* __restrict__ base_fp32, float* __restrict__ out_pre_fp32,
    float* __restrict__ out_post_fp32, float* __restrict__ out_comb_fp32,
    int32_t num_tokens, float norm_eps, float hc_eps, int32_t sinkhorn_iters) {
  __shared__ float s_m[25];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float* base_p = partials_fp32 + static_cast<int64_t>(tok) * 25 * 80;
  for (int32_t c = warp; c < 25; c += 8) {
    const float* row = base_p + c * 80;
    float s = __ldg(row + lane) + __ldg(row + lane + 32);
    if (lane < 16) s += __ldg(row + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) s_m[c] = s;
  }
  __syncthreads();

  if (warp != 0) return;
  const float inv_rms = rsqrtf(s_m[24] / 20480.0f + norm_eps);
  if (lane < 4) {
    const float p = (s_m[lane] * inv_rms) * __ldg(scale_fp32 + 0) +
                    __ldg(base_fp32 + lane);
    const float q = (s_m[4 + lane] * inv_rms) * __ldg(scale_fp32 + 1) +
                    __ldg(base_fp32 + 4 + lane);
    out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
    out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
  }
  float v = 0.0f;
  if (lane < 16) {
    v = (s_m[8 + lane] * inv_rms) * __ldg(scale_fp32 + 2) +
        __ldg(base_fp32 + 8 + lane);
  }
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

  for (int32_t it = 1; it < sinkhorn_iters; ++it) {
    float rs = v;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    v = (lane < 16) ? (v / (rs + hc_eps)) : 0.0f;

    float cs = v;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    v = (lane < 16) ? (v / (cs + hc_eps)) : 0.0f;
  }
  if (lane < 16) {
    out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
  }
}

// Fused Decode/Verify Expand + Delayed-Pre Collapse + Split-80 Projection
// (H=5120, M<=64): 80 CTAs per 8-token tile (exact V100 SM match), reads
// hidden[4, H] and fn_weight[24, 4, H] ONCE, eliminates 19 launches/stage!
template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 4) void v41_mhc_expand_collapse_proj80_h5120_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ next_fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens) {
  __shared__ float4 s_x[8][4][16];  // 8 KB

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);  // 0..79
  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t bm = min(8, num_tokens - tok_base);
  if (bm <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col_base4 = h_split * 16;  // 16 float4s = 64 floats per stream
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;

  if (warp < bm) {
    const int32_t tok = tok_base + warp;
    float xsq = 0.0f;
    float csq = 0.0f;
    if (lane < 16) {
      const int32_t idx4 = col_base4 + lane;
      const float* p = post_fp32 + static_cast<int64_t>(tok) * 4;
      const float* c = comb_fp32 + static_cast<int64_t>(tok) * 16;
      const float* cp = collapse_pre_fp32 + static_cast<int64_t>(tok) * 4;
      const float p0 = __ldg(p + 0), p1 = __ldg(p + 1), p2 = __ldg(p + 2),
                  p3 = __ldg(p + 3);
      const float cp0 = __ldg(cp + 0), cp1 = __ldg(cp + 1), cp2 = __ldg(cp + 2),
                  cp3 = __ldg(cp + 3);
      const float c00 = __ldg(c + 0), c01 = __ldg(c + 1), c02 = __ldg(c + 2),
                  c03 = __ldg(c + 3);
      const float c10 = __ldg(c + 4), c11 = __ldg(c + 5), c12 = __ldg(c + 6),
                  c13 = __ldg(c + 7);
      const float c20 = __ldg(c + 8), c21 = __ldg(c + 9), c22 = __ldg(c + 10),
                  c23 = __ldg(c + 11);
      const float c30 = __ldg(c + 12), c31 = __ldg(c + 13), c32 = __ldg(c + 14),
                  c33 = __ldg(c + 15);
      float4* b0 = reinterpret_cast<float4*>(
          hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
      const float4 r0 = b0[idx4];
      const float4 r1 = b0[H4 + idx4];
      const float4 r2 = b0[2 * H4 + idx4];
      const float4 r3 = b0[3 * H4 + idx4];
      float4 xv;
      if constexpr (BlockOutFp32) {
        xv = __ldg(reinterpret_cast<const float4*>(
                       static_cast<const float*>(prev_block_out) +
                       static_cast<int64_t>(tok) * H) +
                   idx4);
      } else {
        const uint2 xu = __ldg(reinterpret_cast<const uint2*>(
                                   static_cast<const __half*>(prev_block_out) +
                                   static_cast<int64_t>(tok) * H) +
                               idx4);
        const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
        const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
        xv = make_float4(xa.x, xa.y, xb.x, xb.y);
      }
      auto mix = [](float pv, float x, float a0, float a1, float a2, float a3,
                    float m0, float m1, float m2, float m3) -> float {
        return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
      };
      const float4 n0 = make_float4(
          mix(p0, xv.x, r0.x, r1.x, r2.x, r3.x, c00, c10, c20, c30),
          mix(p0, xv.y, r0.y, r1.y, r2.y, r3.y, c00, c10, c20, c30),
          mix(p0, xv.z, r0.z, r1.z, r2.z, r3.z, c00, c10, c20, c30),
          mix(p0, xv.w, r0.w, r1.w, r2.w, r3.w, c00, c10, c20, c30));
      const float4 n1 = make_float4(
          mix(p1, xv.x, r0.x, r1.x, r2.x, r3.x, c01, c11, c21, c31),
          mix(p1, xv.y, r0.y, r1.y, r2.y, r3.y, c01, c11, c21, c31),
          mix(p1, xv.z, r0.z, r1.z, r2.z, r3.z, c01, c11, c21, c31),
          mix(p1, xv.w, r0.w, r1.w, r2.w, r3.w, c01, c11, c21, c31));
      const float4 n2 = make_float4(
          mix(p2, xv.x, r0.x, r1.x, r2.x, r3.x, c02, c12, c22, c32),
          mix(p2, xv.y, r0.y, r1.y, r2.y, r3.y, c02, c12, c22, c32),
          mix(p2, xv.z, r0.z, r1.z, r2.z, r3.z, c02, c12, c22, c32),
          mix(p2, xv.w, r0.w, r1.w, r2.w, r3.w, c02, c12, c22, c32));
      const float4 n3 = make_float4(
          mix(p3, xv.x, r0.x, r1.x, r2.x, r3.x, c03, c13, c23, c33),
          mix(p3, xv.y, r0.y, r1.y, r2.y, r3.y, c03, c13, c23, c33),
          mix(p3, xv.z, r0.z, r1.z, r2.z, r3.z, c03, c13, c23, c33),
          mix(p3, xv.w, r0.w, r1.w, r2.w, r3.w, c03, c13, c23, c33));
      b0[idx4] = n0;
      b0[H4 + idx4] = n1;
      b0[2 * H4 + idx4] = n2;
      b0[3 * H4 + idx4] = n3;
      s_x[warp][0][lane] = n0;
      s_x[warp][1][lane] = n1;
      s_x[warp][2][lane] = n2;
      s_x[warp][3][lane] = n3;
      const float4 cv = make_float4(
          fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
          fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
          fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
          fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
      reinterpret_cast<float4*>(collapse_cbuf_fp32 + static_cast<int64_t>(tok) * H)[idx4] = cv;
      csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
      xsq = fmaf(n0.x, n0.x, fmaf(n0.y, n0.y, fmaf(n0.z, n0.z, n0.w * n0.w)));
      xsq = fmaf(n1.x, n1.x, fmaf(n1.y, n1.y, fmaf(n1.z, n1.z, fmaf(n1.w, n1.w, xsq))));
      xsq = fmaf(n2.x, n2.x, fmaf(n2.y, n2.y, fmaf(n2.z, n2.z, fmaf(n2.w, n2.w, xsq))));
      xsq = fmaf(n3.x, n3.x, fmaf(n3.y, n3.y, fmaf(n3.z, n3.z, fmaf(n3.w, n3.w, xsq))));
    }
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
      csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
    }
    if (lane == 0) {
      partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 80 + h_split] = xsq;
      partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 80 + h_split] = csq;
    }
  }
  __syncthreads();

  const int32_t s0 = lane >> 4;  // 0 or 1
  const int32_t s1 = s0 + 2;     // 2 or 3
  const int32_t col4 = lane & 15;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int32_t c = warp * 3 + r;
    const uint2* w_row =
        reinterpret_cast<const uint2*>(next_fn_fp16 + static_cast<int64_t>(c) * 20480);
    const uint2 wu0 = __ldg(w_row + s0 * H4 + col_base4 + col4);
    const uint2 wu1 = __ldg(w_row + s1 * H4 + col_base4 + col4);
    const float2 wa0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.x));
    const float2 wb0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.y));
    const float2 wa1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.x));
    const float2 wb1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.y));
    for (int m = 0; m < bm; ++m) {
      const float4 xv0 = s_x[m][s0][col4];
      const float4 xv1 = s_x[m][s1][col4];
      float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
      d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
      }
      if (lane == 0) {
        partials_fp32[(static_cast<int64_t>(tok_base + m) * 26 + c) * 80 + h_split] = d;
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void v41_mhc_sinkhorn_reduce80_scale_kernel(
    const float* __restrict__ partials_fp32,
    const float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ collapse_out_fp16,
    const float* __restrict__ scale_fp32, const float* __restrict__ base_fp32,
    float* __restrict__ out_pre_fp32, float* __restrict__ out_post_fp32,
    float* __restrict__ out_comb_fp32, int32_t num_tokens, float norm_eps,
    float hc_eps, int32_t sinkhorn_iters) {
  __shared__ float s_m[26];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float* base_p = partials_fp32 + static_cast<int64_t>(tok) * 26 * 80;
  for (int32_t c = warp; c < 26; c += 8) {
    const float* row = base_p + c * 80;
    float s = __ldg(row + lane) + __ldg(row + lane + 32);
    if (lane < 16) s += __ldg(row + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) s_m[c] = s;
  }
  __syncthreads();

  // Overlap warp 0 (20-iter Sinkhorn) with warps 1..7 (L2-hot collapse scaling).
  if (warp != 0) {
    const float inv_c = rsqrtf(s_m[25] / 5120.0f + norm_eps);
    const float4* c4 = reinterpret_cast<const float4*>(
        collapse_cbuf_fp32 + static_cast<int64_t>(tok) * 5120);
    const uint2* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
    uint2* o2 = reinterpret_cast<uint2*>(
        collapse_out_fp16 + static_cast<int64_t>(tok) * 5120);
    const int32_t stid = tid - 32;
#pragma unroll
    for (int32_t i = stid; i < 1280; i += 224) {
      const float4 v = __ldg(c4 + i);
      const uint2 wu = __ldg(w2 + i);
      const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
      const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
      const half2 h0 = __floats2half2_rn(v.x * inv_c * wa.x, v.y * inv_c * wa.y);
      const half2 h1 = __floats2half2_rn(v.z * inv_c * wb.x, v.w * inv_c * wb.y);
      o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1));
    }
    return;
  }
  const float inv_rms = rsqrtf(s_m[24] / 20480.0f + norm_eps);
  if (lane < 4) {
    const float p = (s_m[lane] * inv_rms) * __ldg(scale_fp32 + 0) +
                    __ldg(base_fp32 + lane);
    const float q = (s_m[4 + lane] * inv_rms) * __ldg(scale_fp32 + 1) +
                    __ldg(base_fp32 + 4 + lane);
    out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
    out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
  }
  float v = 0.0f;
  if (lane < 16) {
    v = (s_m[8 + lane] * inv_rms) * __ldg(scale_fp32 + 2) +
        __ldg(base_fp32 + 8 + lane);
  }
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

  for (int32_t it = 1; it < sinkhorn_iters; ++it) {
    float rs = v;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    v = (lane < 16) ? (v / (rs + hc_eps)) : 0.0f;

    float cs = v;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    v = (lane < 16) ? (v / (cs + hc_eps)) : 0.0f;
  }
  if (lane < 16) {
    out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
  }
}

// Prefill Split-H (SH=5) Volta WMMA mHC Transition for H=5120, M>=128:
// Launches grid=(ceil_div(M,16), 5) -> 640 CTAs for M=2048 (= 8.0 CTAs/SM,
// zero tail imbalance!) + 196 KB fn_weight slice stays 100% resident in L2!
template <bool HasExpand, bool BlockOutFp32, bool HasCollapse>
__global__ __launch_bounds__(256, 3) void v41_mhc_transition_wmma_sh5_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* prev_post_fp32,
    const float* prev_comb_fp32, const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ next_fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens,
    int32_t hidden_size) {
  using namespace nvcuda;
  __shared__ alignas(16) __half s_x[2][16][72];
  __shared__ alignas(16) __half s_w[2][32][72];
  __shared__ float s_acc[4][16][32];
  __shared__ float s_post[16][4];
  __shared__ float s_comb[16][16];
  __shared__ float s_cpre[16][4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t h_chunk = static_cast<int32_t>(blockIdx.y);  // 0..4
  const int32_t chunk_h = hidden_size / 5;                   // 1024 for H=5120
  const int32_t d_start = h_chunk * chunk_h;
  const int32_t d_end = d_start + chunk_h;

  const int32_t tok_loc = tid >> 4;  // 0..15
  const int32_t col4 = tid & 15;     // 0..15
  const int32_t tok = tok_base + tok_loc;
  const bool active = (tok < num_tokens);

  for (int i = tid; i < 8 * 72; i += 256) {
    s_w[0][24 + (i / 72)][i % 72] = __float2half_rn(0.0f);
    s_w[1][24 + (i / 72)][i % 72] = __float2half_rn(0.0f);
  }
  if constexpr (HasExpand) {
    if (tid < 64) {
      const int tl = tid >> 2;
      const int k = tid & 3;
      const int gt = tok_base + tl;
      s_post[tl][k] =
          (gt < num_tokens) ? __ldg(prev_post_fp32 + static_cast<int64_t>(gt) * 4 + k) : 0.0f;
    }
    {
      const int tl = tid >> 4;
      const int k = tid & 15;
      const int gt = tok_base + tl;
      s_comb[tl][k] =
          (gt < num_tokens) ? __ldg(prev_comb_fp32 + static_cast<int64_t>(gt) * 16 + k) : 0.0f;
    }
  }
  if constexpr (HasCollapse) {
    if (tid < 64) {
      const int tl = tid >> 2;
      const int k = tid & 3;
      const int gt = tok_base + tl;
      s_cpre[tl][k] = (gt < num_tokens)
                          ? __ldg(collapse_pre_fp32 + static_cast<int64_t>(gt) * 4 + k)
                          : 0.0f;
    }
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  const int k_slice = (wid >> 1) * 16;
  const int n_tile = (wid & 1) * 16;

  float xsq = 0.0f;
  float csq = 0.0f;
  const int64_t H = static_cast<int64_t>(hidden_size);
  const int64_t H4 = H >> 2;
  float4* base4 = active
                      ? reinterpret_cast<float4*>(
                            hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H)
                      : nullptr;

  auto stage_stream = [&](int buf, int s_id, int32_t d, float4 v) {
    if (active) {
      constexpr float kScale = 0.0625f;
      const half2 h0 = __floats2half2_rn(v.x * kScale, v.y * kScale);
      const half2 h1 = __floats2half2_rn(v.z * kScale, v.w * kScale);
      *reinterpret_cast<uint2*>(&s_x[buf][tok_loc][col4 * 4]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                     *reinterpret_cast<const uint32_t*>(&h1));
    } else {
      *reinterpret_cast<uint2*>(&s_x[buf][tok_loc][col4 * 4]) = make_uint2(0u, 0u);
    }
    if (tid < 192) {
      const int c = tid >> 3;
      const int q4 = tid & 7;
      const __half* src =
          next_fn_fp16 + (static_cast<int64_t>(c) * 4 + s_id) * H + d + q4 * 8;
      *reinterpret_cast<uint4*>(&s_w[buf][c][q4 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(src));
    }
  };
  auto mma_buf = [&](int buf) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::load_matrix_sync(a_frag, &s_x[buf][0][k_slice], 72);
    wmma::load_matrix_sync(b_frag, &s_w[buf][n_tile][k_slice], 72);
    wmma::mma_sync(acc, a_frag, b_frag, acc);
  };

  for (int32_t d = d_start; d < d_end; d += 64) {
    const int32_t idx4 = (d >> 2) + col4;
    float4 nx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nx3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (active) {
      const float4 r0 = base4[idx4];
      const float4 r1 = base4[H4 + idx4];
      const float4 r2 = base4[2 * H4 + idx4];
      const float4 r3 = base4[3 * H4 + idx4];
      if constexpr (HasExpand) {
        float4 yv;
        if constexpr (BlockOutFp32) {
          yv = __ldg(reinterpret_cast<const float4*>(
                         static_cast<const float*>(prev_block_out) +
                         static_cast<int64_t>(tok) * H) +
                     idx4);
        } else {
          const uint2 yu = __ldg(reinterpret_cast<const uint2*>(
                                     static_cast<const __half*>(prev_block_out) +
                                     static_cast<int64_t>(tok) * H) +
                                 idx4);
          const float2 ya = __half22float2(*reinterpret_cast<const half2*>(&yu.x));
          const float2 yb = __half22float2(*reinterpret_cast<const half2*>(&yu.y));
          yv = make_float4(ya.x, ya.y, yb.x, yb.y);
        }
        const float p0 = s_post[tok_loc][0], p1 = s_post[tok_loc][1],
                    p2 = s_post[tok_loc][2], p3 = s_post[tok_loc][3];
        const float c00 = s_comb[tok_loc][0], c01 = s_comb[tok_loc][1],
                    c02 = s_comb[tok_loc][2], c03 = s_comb[tok_loc][3];
        const float c10 = s_comb[tok_loc][4], c11 = s_comb[tok_loc][5],
                    c12 = s_comb[tok_loc][6], c13 = s_comb[tok_loc][7];
        const float c20 = s_comb[tok_loc][8], c21 = s_comb[tok_loc][9],
                    c22 = s_comb[tok_loc][10], c23 = s_comb[tok_loc][11];
        const float c30 = s_comb[tok_loc][12], c31 = s_comb[tok_loc][13],
                    c32 = s_comb[tok_loc][14], c33 = s_comb[tok_loc][15];
        auto mix = [](float pv, float y, float a0, float a1, float a2, float a3,
                      float m0, float m1, float m2, float m3) -> float {
          return fmaf(pv, y, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
        };
        nx0 = make_float4(mix(p0, yv.x, r0.x, r1.x, r2.x, r3.x, c00, c10, c20, c30),
                          mix(p0, yv.y, r0.y, r1.y, r2.y, r3.y, c00, c10, c20, c30),
                          mix(p0, yv.z, r0.z, r1.z, r2.z, r3.z, c00, c10, c20, c30),
                          mix(p0, yv.w, r0.w, r1.w, r2.w, r3.w, c00, c10, c20, c30));
        nx1 = make_float4(mix(p1, yv.x, r0.x, r1.x, r2.x, r3.x, c01, c11, c21, c31),
                          mix(p1, yv.y, r0.y, r1.y, r2.y, r3.y, c01, c11, c21, c31),
                          mix(p1, yv.z, r0.z, r1.z, r2.z, r3.z, c01, c11, c21, c31),
                          mix(p1, yv.w, r0.w, r1.w, r2.w, r3.w, c01, c11, c21, c31));
        nx2 = make_float4(mix(p2, yv.x, r0.x, r1.x, r2.x, r3.x, c02, c12, c22, c32),
                          mix(p2, yv.y, r0.y, r1.y, r2.y, r3.y, c02, c12, c22, c32),
                          mix(p2, yv.z, r0.z, r1.z, r2.z, r3.z, c02, c12, c22, c32),
                          mix(p2, yv.w, r0.w, r1.w, r2.w, r3.w, c02, c12, c22, c32));
        nx3 = make_float4(mix(p3, yv.x, r0.x, r1.x, r2.x, r3.x, c03, c13, c23, c33),
                          mix(p3, yv.y, r0.y, r1.y, r2.y, r3.y, c03, c13, c23, c33),
                          mix(p3, yv.z, r0.z, r1.z, r2.z, r3.z, c03, c13, c23, c33),
                          mix(p3, yv.w, r0.w, r1.w, r2.w, r3.w, c03, c13, c23, c33));
        base4[idx4] = nx0;
        base4[H4 + idx4] = nx1;
        base4[2 * H4 + idx4] = nx2;
        base4[3 * H4 + idx4] = nx3;
      } else {
        nx0 = r0;
        nx1 = r1;
        nx2 = r2;
        nx3 = r3;
      }
      if constexpr (HasCollapse) {
        const float cp0 = s_cpre[tok_loc][0], cp1 = s_cpre[tok_loc][1],
                    cp2 = s_cpre[tok_loc][2], cp3 = s_cpre[tok_loc][3];
        const float4 cv = make_float4(
            fmaf(cp3, nx3.x, fmaf(cp2, nx2.x, fmaf(cp1, nx1.x, cp0 * nx0.x))),
            fmaf(cp3, nx3.y, fmaf(cp2, nx2.y, fmaf(cp1, nx1.y, cp0 * nx0.y))),
            fmaf(cp3, nx3.z, fmaf(cp2, nx2.z, fmaf(cp1, nx1.z, cp0 * nx0.z))),
            fmaf(cp3, nx3.w, fmaf(cp2, nx2.w, fmaf(cp1, nx1.w, cp0 * nx0.w))));
        reinterpret_cast<float4*>(collapse_cbuf_fp32 + static_cast<int64_t>(tok) * H)[idx4] = cv;
        csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, csq))));
      }
      xsq = fmaf(nx0.x, nx0.x, fmaf(nx0.y, nx0.y, fmaf(nx0.z, nx0.z, fmaf(nx0.w, nx0.w, xsq))));
      xsq = fmaf(nx1.x, nx1.x, fmaf(nx1.y, nx1.y, fmaf(nx1.z, nx1.z, fmaf(nx1.w, nx1.w, xsq))));
      xsq = fmaf(nx2.x, nx2.x, fmaf(nx2.y, nx2.y, fmaf(nx2.z, nx2.z, fmaf(nx2.w, nx2.w, xsq))));
      xsq = fmaf(nx3.x, nx3.x, fmaf(nx3.y, nx3.y, fmaf(nx3.z, nx3.z, fmaf(nx3.w, nx3.w, xsq))));
    }

    stage_stream(0, 0, d, nx0);
    __syncthreads();
    stage_stream(1, 1, d, nx1);
    mma_buf(0);
    __syncthreads();
    stage_stream(0, 2, d, nx2);
    mma_buf(1);
    __syncthreads();
    stage_stream(1, 3, d, nx3);
    mma_buf(0);
    __syncthreads();
    mma_buf(1);
  }

#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
    if constexpr (HasCollapse) {
      csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
    }
  }
  if (col4 == 0 && active) {
    partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 5 + h_chunk] = xsq;
    if constexpr (HasCollapse) {
      partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 5 + h_chunk] = csq;
    }
  }
  wmma::store_matrix_sync(&s_acc[wid >> 1][0][n_tile], acc, 32, wmma::mem_row_major);
  __syncthreads();

  for (int pass = 0; pass < 2; ++pass) {
    const int tl = wid + pass * 8;
    const int gt = tok_base + tl;
    if (gt < num_tokens && lane < 24) {
      const float tot =
          ((s_acc[0][tl][lane] + s_acc[1][tl][lane]) + s_acc[2][tl][lane]) +
          s_acc[3][tl][lane];
      partials_fp32[(static_cast<int64_t>(gt) * 26 + lane) * 5 + h_chunk] = tot;
    }
  }
}

template <bool HasCollapse>
__global__ __launch_bounds__(256, 4) void v41_mhc_sinkhorn_reduce5_kernel(
    const float* __restrict__ partials_fp32,
    const float* __restrict__ scale_fp32, const float* __restrict__ base_fp32,
    float* __restrict__ collapse_inv_rms_fp32, float* __restrict__ out_pre_fp32,
    float* __restrict__ out_post_fp32, float* __restrict__ out_comb_fp32,
    int32_t num_tokens, int32_t hidden_size, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters) {
  __shared__ float s_m[8][26];

  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (tok >= num_tokens) return;

  const float* pbase = partials_fp32 + static_cast<int64_t>(tok) * 26 * 5;
  if (lane < 26) {
    const float* r = pbase + lane * 5;
    s_m[warp][lane] = ((__ldg(r + 0) + __ldg(r + 1)) + (__ldg(r + 2) + __ldg(r + 3))) +
                      __ldg(r + 4);
  }
  __syncwarp();

  if constexpr (HasCollapse) {
    if (lane == 0) {
      collapse_inv_rms_fp32[tok] =
          rsqrtf(s_m[warp][25] / static_cast<float>(hidden_size) + norm_eps);
    }
  }
  const float inv_rms_scaled =
      16.0f * rsqrtf(s_m[warp][24] / static_cast<float>(4 * hidden_size) + norm_eps);

  if (lane < 4) {
    const float p = (s_m[warp][lane] * inv_rms_scaled) * __ldg(scale_fp32 + 0) +
                    __ldg(base_fp32 + lane);
    const float q = (s_m[warp][4 + lane] * inv_rms_scaled) * __ldg(scale_fp32 + 1) +
                    __ldg(base_fp32 + 4 + lane);
    out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
    out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
  }

  float v = 0.0f;
  if (lane < 16) {
    v = (s_m[warp][8 + lane] * inv_rms_scaled) * __ldg(scale_fp32 + 2) +
        __ldg(base_fp32 + 8 + lane);
  }
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

  for (int32_t it = 1; it < sinkhorn_iters; ++it) {
    float rs = v;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    v = (lane < 16) ? (v / (rs + hc_eps)) : 0.0f;

    float cs = v;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    v = (lane < 16) ? (v / (cs + hc_eps)) : 0.0f;
  }
  if (lane < 16) {
    out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
  }
}


// Fused 1-RTT Zero-Barrier NVLink LL AllReduce + mHC Expand + Collapse +
// Split-80 Projection (H=5120, M<=64, TP2/TP4).
// Fixed 80-CTA grid (100% resident on Volta's 80 SMs) shares ll_ar_counter[0..79]
// and disjoint per-block sub-channels [h_split * 1638, (h_split+1) * 1638) with
// p2p_ll_allreduce_kernel. Phase 1 pushes prev_block_out immediately; Phase 2
// hides the ~2.5 us NVLink RTT behind hoisting next_fn_fp16 ONCE into registers
// + loading 4-stream hidden_fp32 + computing 4x4 comb matrix mix!
template <int WORLD_SIZE, bool BlockOutFp32>
__global__ __launch_bounds__(256, 2) void v41_ll_ar_mhc_transition_h5120_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ next_fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  using namespace onecat::comm;
  __shared__ float4 s_x[16][4][16];  // 16 KB (2 tokens/warp = 100% lane utilization!)

  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;
  constexpr int64_t H_FP16_U4 = 640;

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);  // 0..79
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t half_w = lane >> 4;  // 0 or 1
  const int32_t sub = lane & 15;     // 0..15
  const int32_t col_base4 = h_split * 16;
  const int32_t col_u4_fp16 = h_split * 8;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + h_split) & 1u;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const size_t blk_off = static_cast<size_t>(h_split) * kLlArBlockStrideU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p2] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;
  uint4* const tx3 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p3] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;

  const uint4* const in_u4 = reinterpret_cast<const uint4*>(prev_block_out);
  auto push_tile = [&](int32_t tb) {
    const int32_t cnt = min(16, num_tokens - tb);
    if (cnt <= 0) return;
    if constexpr (BlockOutFp32) {
      const int32_t u_cnt = cnt * 16;  // <= 256 -> single step for all 256 threads!
      if (tid < u_cnt) {
        const int32_t tok = tb + (tid >> 4);
        const int32_t l = tid & 15;
        const size_t loc = blk_off + static_cast<size_t>(tok) * 16u + l;
        const uint4 own_v =
            ll_ar_escape_u4<false>(in_u4[static_cast<int64_t>(tok) * H4 + col_base4 + l]);
        st_volatile_v4_u32(tx1 + loc, own_v);
        if constexpr (WORLD_SIZE == 4) {
          st_volatile_v4_u32(tx2 + loc, own_v);
          st_volatile_v4_u32(tx3 + loc, own_v);
        }
      }
    } else {
      const int32_t u_cnt = cnt * 8;  // <= 128 -> single step!
      if (tid < u_cnt) {
        const int32_t tok = tb + (tid >> 3);
        const int32_t l = tid & 7;
        const size_t loc = blk_off + static_cast<size_t>(tok) * 8u + l;
        const uint4 own_v = ll_ar_escape_u4<true>(
            in_u4[static_cast<int64_t>(tok) * H_FP16_U4 + col_u4_fp16 + l]);
        st_volatile_v4_u32(tx1 + loc, own_v);
        if constexpr (WORLD_SIZE == 4) {
          st_volatile_v4_u32(tx2 + loc, own_v);
          st_volatile_v4_u32(tx3 + loc, own_v);
        }
      }
    }
  };

  // Phase 1: Immediately push tile 0 (up to 16 tokens) over NVLink at t = 0!
  push_tile(0);

  // Phase 2: Overlapped behind tile 0 NVLink RTT — hoist next_fn_fp16 ONCE (12 regs)!
  const int32_t s0 = half_w;     // 0 or 1
  const int32_t s1 = s0 + 2;     // 2 or 3
  const int32_t col4 = sub;      // 0..15
  const int32_t c0 = warp * 3;
  const uint2* const w_row0 =
      reinterpret_cast<const uint2*>(next_fn_fp16 + static_cast<int64_t>(c0) * 20480);
  const uint2* const w_row1 =
      reinterpret_cast<const uint2*>(next_fn_fp16 + static_cast<int64_t>(c0 + 1) * 20480);
  const uint2* const w_row2 =
      reinterpret_cast<const uint2*>(next_fn_fp16 + static_cast<int64_t>(c0 + 2) * 20480);
  const int64_t w_off0 = static_cast<int64_t>(s0) * H4 + col_base4 + col4;
  const int64_t w_off1 = static_cast<int64_t>(s1) * H4 + col_base4 + col4;
  const uint2 wu0_0 = __ldg(w_row0 + w_off0);
  const uint2 wu1_0 = __ldg(w_row0 + w_off1);
  const uint2 wu0_1 = __ldg(w_row1 + w_off0);
  const uint2 wu1_1 = __ldg(w_row1 + w_off1);
  const uint2 wu0_2 = __ldg(w_row2 + w_off0);
  const uint2 wu1_2 = __ldg(w_row2 + w_off1);

  auto comb_mix = [](float4 a0, float4 a1, float4 a2, float4 a3, float k0,
                     float k1, float k2, float k3) -> float4 {
    return make_float4(
        fmaf(k3, a3.x, fmaf(k2, a2.x, fmaf(k1, a1.x, k0 * a0.x))),
        fmaf(k3, a3.y, fmaf(k2, a2.y, fmaf(k1, a1.y, k0 * a0.y))),
        fmaf(k3, a3.z, fmaf(k2, a2.z, fmaf(k1, a1.z, k0 * a0.z))),
        fmaf(k3, a3.w, fmaf(k2, a2.w, fmaf(k1, a1.w, k0 * a0.w))));
  };

  auto dot_hoisted = [&](int32_t c_idx, uint2 wu0, uint2 wu1, int32_t tok_base,
                         int32_t bm) {
    const float2 wa0 = __half22float2(u32_to_half2(wu0.x));
    const float2 wb0 = __half22float2(u32_to_half2(wu0.y));
    const float2 wa1 = __half22float2(u32_to_half2(wu1.x));
    const float2 wb1 = __half22float2(u32_to_half2(wu1.y));
    for (int32_t m = 0; m < bm; ++m) {
      const float4 xv0 = s_x[m][s0][col4];
      const float4 xv1 = s_x[m][s1][col4];
      float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
      d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
      }
      if (lane == 0) {
        partials_fp32[(static_cast<int64_t>(tok_base + m) * 26 + c_idx) * 80 + h_split] = d;
      }
    }
  };

  // Phase 3: Pipelined 16-token tiles (2 tokens/warp = 100% of all 256 threads active!).
  // Pushing tile `tok_base + 16` BEFORE tile `tok_base` compute hides NVLink RTT 100%!
  for (int32_t tok_base = 0; tok_base < num_tokens; tok_base += 16) {
    const int32_t bm = min(16, num_tokens - tok_base);
    if (tok_base + 16 < num_tokens) {
      push_tile(tok_base + 16);
    }
    if ((warp << 1) < bm) {
      const int32_t m_loc = (warp << 1) + half_w;
      const int32_t tok = tok_base + m_loc;
      const bool tok_ok = (tok < num_tokens);
      const int32_t idx4 = col_base4 + sub;
      float xsq = 0.0f;
      float csq = 0.0f;

      float4* b0 = nullptr;
      float4 m0{}, m1{}, m2{}, m3{};
      if (tok_ok) {
        b0 = reinterpret_cast<float4*>(
            hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
        const float4 r0 = b0[idx4];
        const float4 r1 = b0[H4 + idx4];
        const float4 r2 = b0[2 * H4 + idx4];
        const float4 r3 = b0[3 * H4 + idx4];
        const float* const cm = comb_fp32 + static_cast<int64_t>(tok) * 16;
        m0 = comb_mix(r0, r1, r2, r3, __ldg(cm + 0), __ldg(cm + 4),
                      __ldg(cm + 8), __ldg(cm + 12));
        m1 = comb_mix(r0, r1, r2, r3, __ldg(cm + 1), __ldg(cm + 5),
                      __ldg(cm + 9), __ldg(cm + 13));
        m2 = comb_mix(r0, r1, r2, r3, __ldg(cm + 2), __ldg(cm + 6),
                      __ldg(cm + 10), __ldg(cm + 14));
        m3 = comb_mix(r0, r1, r2, r3, __ldg(cm + 3), __ldg(cm + 7),
                      __ldg(cm + 11), __ldg(cm + 15));
      }

      float4 xv{};
      if constexpr (BlockOutFp32) {
        if (tok_ok) {
          const size_t loc = blk_off + static_cast<size_t>(tok) * 16u + sub;
          const uint4 own_v =
              ll_ar_escape_u4<false>(in_u4[static_cast<int64_t>(tok) * H4 + idx4]);
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 = (self == 0) ? own_v : ll_ar_poll_peer<false>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<false>(mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<false>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
          } else {
            const uint4 v0 = (self == 0) ? own_v : ll_ar_poll_peer<false>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<false>(mine + kChanU4 + loc);
            const uint4 v2 = (self == 2)
                                 ? own_v
                                 : ll_ar_poll_peer<false>(mine + 2u * kChanU4 + loc);
            const uint4 v3 = (self == 3)
                                 ? own_v
                                 : ll_ar_poll_peer<false>(mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<false>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc, kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc, kEmpty);
          }
          xv = make_float4(__uint_as_float(sum_u4.x), __uint_as_float(sum_u4.y),
                           __uint_as_float(sum_u4.z), __uint_as_float(sum_u4.w));
        }
      } else {
        uint32_t sx0 = 0u, sx1 = 0u, sx2 = 0u, sx3 = 0u;
        if (tok_ok && sub < 8) {
          const size_t loc = blk_off + static_cast<size_t>(tok) * 8u + sub;
          const uint4 own_v = ll_ar_escape_u4<true>(
              in_u4[static_cast<int64_t>(tok) * H_FP16_U4 + col_u4_fp16 + sub]);
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 = (self == 0) ? own_v : ll_ar_poll_peer<true>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<true>(mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<true>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
          } else {
            const uint4 v0 = (self == 0) ? own_v : ll_ar_poll_peer<true>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<true>(mine + kChanU4 + loc);
            const uint4 v2 = (self == 2)
                                 ? own_v
                                 : ll_ar_poll_peer<true>(mine + 2u * kChanU4 + loc);
            const uint4 v3 = (self == 3)
                                 ? own_v
                                 : ll_ar_poll_peer<true>(mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<true>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc, kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc, kEmpty);
          }
          sx0 = sum_u4.x;
          sx1 = sum_u4.y;
          sx2 = sum_u4.z;
          sx3 = sum_u4.w;
        }
        const int src_l = (half_w << 4) | (sub >> 1);
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, sx0, src_l);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, sx1, src_l);
        const uint32_t b0_u = __shfl_sync(0xFFFFFFFFu, sx2, src_l);
        const uint32_t b1_u = __shfl_sync(0xFFFFFFFFu, sx3, src_l);
        if (tok_ok) {
          const uint32_t h0 = (sub & 1) ? b0_u : a0;
          const uint32_t h1 = (sub & 1) ? b1_u : a1;
          const float2 xa = __half22float2(u32_to_half2(h0));
          const float2 xb = __half22float2(u32_to_half2(h1));
          xv = make_float4(xa.x, xa.y, xb.x, xb.y);
        }
      }

      if (tok_ok) {
        const float* const pv = post_fp32 + static_cast<int64_t>(tok) * 4;
        const float* const cp = collapse_pre_fp32 + static_cast<int64_t>(tok) * 4;
        const float p0 = __ldg(pv + 0), p1_w = __ldg(pv + 1),
                    p2_w = __ldg(pv + 2), p3_w = __ldg(pv + 3);
        const float cp0 = __ldg(cp + 0), cp1 = __ldg(cp + 1),
                    cp2 = __ldg(cp + 2), cp3 = __ldg(cp + 3);
        const float4 n0 = make_float4(fmaf(p0, xv.x, m0.x), fmaf(p0, xv.y, m0.y),
                                      fmaf(p0, xv.z, m0.z), fmaf(p0, xv.w, m0.w));
        const float4 n1 = make_float4(fmaf(p1_w, xv.x, m1.x), fmaf(p1_w, xv.y, m1.y),
                                      fmaf(p1_w, xv.z, m1.z), fmaf(p1_w, xv.w, m1.w));
        const float4 n2 = make_float4(fmaf(p2_w, xv.x, m2.x), fmaf(p2_w, xv.y, m2.y),
                                      fmaf(p2_w, xv.z, m2.z), fmaf(p2_w, xv.w, m2.w));
        const float4 n3 = make_float4(fmaf(p3_w, xv.x, m3.x), fmaf(p3_w, xv.y, m3.y),
                                      fmaf(p3_w, xv.z, m3.z), fmaf(p3_w, xv.w, m3.w));
        b0[idx4] = n0;
        b0[H4 + idx4] = n1;
        b0[2 * H4 + idx4] = n2;
        b0[3 * H4 + idx4] = n3;
        s_x[m_loc][0][sub] = n0;
        s_x[m_loc][1][sub] = n1;
        s_x[m_loc][2][sub] = n2;
        s_x[m_loc][3][sub] = n3;
        const float4 cv = make_float4(
            fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
            fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
            fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
            fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
        reinterpret_cast<float4*>(
            collapse_cbuf_fp32 + static_cast<int64_t>(tok) * H)[idx4] = cv;
        csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
        xsq = fmaf(n0.x, n0.x, fmaf(n0.y, n0.y, fmaf(n0.z, n0.z, n0.w * n0.w)));
        xsq = fmaf(n1.x, n1.x, fmaf(n1.y, n1.y, fmaf(n1.z, n1.z, fmaf(n1.w, n1.w, xsq))));
        xsq = fmaf(n2.x, n2.x, fmaf(n2.y, n2.y, fmaf(n2.z, n2.z, fmaf(n2.w, n2.w, xsq))));
        xsq = fmaf(n3.x, n3.x, fmaf(n3.y, n3.y, fmaf(n3.z, n3.z, fmaf(n3.w, n3.w, xsq))));
      }
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
        csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
      }
      if (tok_ok && sub == 0) {
        partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 80 + h_split] = xsq;
        partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 80 + h_split] = csq;
      }
    }
    __syncthreads();

    dot_hoisted(c0, wu0_0, wu1_0, tok_base, bm);
    dot_hoisted(c0 + 1, wu0_1, wu1_1, tok_base, bm);
    dot_hoisted(c0 + 2, wu0_2, wu1_2, tok_base, bm);
    if (tok_base + 16 < num_tokens) {
      __syncthreads();
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[h_split] = parity ^ 1u;
  }
}

}  // namespace

namespace onecat::mla_detail {

OnecatStatus launch_v41_mhc_transition_sh5(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, float* collapse_cbuf_fp32,
    float* collapse_inv_rms_fp32, const void* next_fn_weight_fp16,
    const float* next_scale_fp32, const float* next_base_fp32,
    float* out_pre_fp32, float* out_post_fp32, float* out_comb_fp32,
    float* ws_mixes_fp32, int32_t num_tokens, int32_t hidden_size,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream) {
  const dim3 g(static_cast<unsigned>((num_tokens + 15) / 16), 5u);
  if (prev_block_out_fp32) {
    v41_mhc_transition_wmma_sh5_kernel<true, true, true>
        <<<g, 256, 0, cu_stream>>>(
            prev_block_out, hidden_inout_fp32, prev_post_fp32, prev_comb_fp32,
            collapse_pre_fp32, collapse_cbuf_fp32,
            static_cast<const __half*>(next_fn_weight_fp16), ws_mixes_fp32,
            num_tokens, hidden_size);
  } else {
    v41_mhc_transition_wmma_sh5_kernel<true, false, true>
        <<<g, 256, 0, cu_stream>>>(
            prev_block_out, hidden_inout_fp32, prev_post_fp32, prev_comb_fp32,
            collapse_pre_fp32, collapse_cbuf_fp32,
            static_cast<const __half*>(next_fn_weight_fp16), ws_mixes_fp32,
            num_tokens, hidden_size);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_transition_fp32(wmma_sh5)");
  if (st != ONECAT_OK) return st;
  const unsigned rgrid = static_cast<unsigned>((num_tokens + 7) / 8);
  v41_mhc_sinkhorn_reduce5_kernel<true><<<rgrid, 256, 0, cu_stream>>>(
      ws_mixes_fp32, next_scale_fp32, next_base_fp32, collapse_inv_rms_fp32,
      out_pre_fp32, out_post_fp32, out_comb_fp32, num_tokens, hidden_size,
      norm_eps, hc_eps, sinkhorn_iters);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_transition_fp32(reduce5)");
}

OnecatStatus launch_v41_mhc_transition_proj80(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, const void* collapse_norm_w_fp16,
    void* collapse_out_fp16, float* collapse_cbuf_fp32,
    const void* next_fn_weight_fp16, const float* next_scale_fp32,
    const float* next_base_fp32, float* out_pre_fp32, float* out_post_fp32,
    float* out_comb_fp32, float* ws_mixes_fp32, int32_t num_tokens,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream) {
  const dim3 g(80u, static_cast<unsigned>((num_tokens + 7) / 8));
  if (prev_block_out_fp32) {
    v41_mhc_expand_collapse_proj80_h5120_kernel<true><<<g, 256, 0, cu_stream>>>(
        prev_block_out, hidden_inout_fp32, prev_post_fp32, prev_comb_fp32,
        collapse_pre_fp32, collapse_cbuf_fp32,
        static_cast<const __half*>(next_fn_weight_fp16), ws_mixes_fp32,
        num_tokens);
  } else {
    v41_mhc_expand_collapse_proj80_h5120_kernel<false><<<g, 256, 0, cu_stream>>>(
        prev_block_out, hidden_inout_fp32, prev_post_fp32, prev_comb_fp32,
        collapse_pre_fp32, collapse_cbuf_fp32,
        static_cast<const __half*>(next_fn_weight_fp16), ws_mixes_fp32,
        num_tokens);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_transition_fp32(fused_proj80)");
  if (st != ONECAT_OK) return st;
  v41_mhc_sinkhorn_reduce80_scale_kernel<<<static_cast<unsigned>(num_tokens),
                                           256, 0, cu_stream>>>(
      ws_mixes_fp32, collapse_cbuf_fp32,
      static_cast<const __half*>(collapse_norm_w_fp16),
      static_cast<__half*>(collapse_out_fp16), next_scale_fp32, next_base_fp32,
      out_pre_fp32, out_post_fp32, out_comb_fp32, num_tokens, norm_eps, hc_eps,
      sinkhorn_iters);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_transition_fp32(reduce80_scale)");
}

}  // namespace onecat::mla_detail

// ============================================================================
// DeepSeek-V4.1 mHC Split-80 C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_hc_mixes_split80_fp32(const OnecatHcMixesDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_mixes_split80_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens <= 0) return ONECAT_OK;
  if (!desc->hidden_fp32 || !desc->fn_weight_fp16 || !desc->scale_fp32 ||
      !desc->base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || !desc->ws_mixes_fp32 || hidden_size <= 0 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_mixes_split80_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_mixes_split80_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens >= 128 && hidden_size == 5120) {
    const dim3 g(static_cast<unsigned>((num_tokens + 15) / 16), 5u);
    v41_mhc_transition_wmma_sh5_kernel<false, false, false>
        <<<g, 256, 0, cu_stream>>>(
            nullptr, const_cast<float*>(desc->hidden_fp32), nullptr, nullptr,
            nullptr, nullptr,
            static_cast<const __half*>(desc->fn_weight_fp16),
            desc->ws_mixes_fp32, num_tokens, hidden_size);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_mixes_split80_fp32(wmma_sh5)");
    if (st != ONECAT_OK) return st;
    const unsigned rgrid = static_cast<unsigned>((num_tokens + 7) / 8);
    v41_mhc_sinkhorn_reduce5_kernel<false><<<rgrid, 256, 0, cu_stream>>>(
        desc->ws_mixes_fp32, desc->scale_fp32, desc->base_fp32, nullptr,
        desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32,
        num_tokens, hidden_size, desc->norm_eps, desc->hc_eps,
        desc->sinkhorn_iters);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_mixes_split80_fp32(reduce5)");
  }
  if (num_tokens <= 64 && hidden_size == 5120) {
    const dim3 g(80u, static_cast<unsigned>((num_tokens + 7) / 8));
    v41_mhc_proj_norm_split80_k20480_kernel<<<g, 256, 0, cu_stream>>>(
        desc->hidden_fp32, static_cast<const __half*>(desc->fn_weight_fp16),
        desc->ws_mixes_fp32, num_tokens);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_mixes_split80_fp32(split80)");
    if (st != ONECAT_OK) return st;
    v41_mhc_sinkhorn_reduce80_kernel<<<static_cast<unsigned>(num_tokens), 256,
                                       0, cu_stream>>>(
        desc->ws_mixes_fp32, desc->scale_fp32, desc->base_fp32,
        desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32,
        num_tokens, desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_mixes_split80_fp32(reduce80)");
  }
  return onecat_hc_mixes_fp32(desc, stream);
}

OnecatStatus onecat_comm_ll_ar_mhc_transition_fp32(
    OnecatComm comm, const OnecatHcTransitionDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_comm_ll_ar_mhc_transition_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  if (num_tokens <= 0) return ONECAT_OK;
  if (comm == nullptr || comm->world_size <= 1) {
    return onecat_hc_transition_fp32(desc, stream);
  }
  if (!desc->prev_block_out || !desc->hidden_inout_fp32 ||
      !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->collapse_pre_fp32 || !desc->collapse_norm_w_fp16 ||
      !desc->collapse_out_fp16 || !desc->collapse_cbuf_fp32 ||
      !desc->next_fn_weight_fp16 || !desc->next_scale_fp32 ||
      !desc->next_base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || !desc->ws_mixes_fp32 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_ll_ar_mhc_transition_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->p2p_group == nullptr || !comm->p2p_group->all_p2p ||
      (comm->world_size != 2 && comm->world_size != 4) ||
      desc->hidden_size != 5120 || num_tokens > 64 ||
      ((reinterpret_cast<uintptr_t>(desc->prev_block_out) & 15u) != 0u)) {
    onecat::detail::set_last_error(
        "onecat_comm_ll_ar_mhc_transition_fp32: requires NVLink P2P TP2/TP4, "
        "H=5120, M<=64, 16B-aligned prev_block_out");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(comm->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_comm_ll_ar_mhc_transition_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl =
      comm->p2p_group->dev_tables[comm->rank];
  const int self = comm->rank;
  const int W = comm->world_size;
  if (W == 4) {
    if (desc->prev_block_out_fp32) {
      v41_ll_ar_mhc_transition_h5120_kernel<4, true>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(
              tbl, self, desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->ws_mixes_fp32, num_tokens);
    } else {
      v41_ll_ar_mhc_transition_h5120_kernel<4, false>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(
              tbl, self, desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->ws_mixes_fp32, num_tokens);
    }
  } else {
    if (desc->prev_block_out_fp32) {
      v41_ll_ar_mhc_transition_h5120_kernel<2, true>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(
              tbl, self, desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->ws_mixes_fp32, num_tokens);
    } else {
      v41_ll_ar_mhc_transition_h5120_kernel<2, false>
          <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
             cu_stream>>>(
              tbl, self, desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->ws_mixes_fp32, num_tokens);
    }
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_comm_ll_ar_mhc_transition_fp32(ll_ar_proj80)");
  if (st != ONECAT_OK) return st;
  v41_mhc_sinkhorn_reduce80_scale_kernel<<<static_cast<unsigned>(num_tokens),
                                           256, 0, cu_stream>>>(
      desc->ws_mixes_fp32, desc->collapse_cbuf_fp32,
      static_cast<const __half*>(desc->collapse_norm_w_fp16),
      static_cast<__half*>(desc->collapse_out_fp16), desc->next_scale_fp32,
      desc->next_base_fp32, desc->out_pre_fp32, desc->out_post_fp32,
      desc->out_comb_fp32, num_tokens, desc->norm_eps, desc->hc_eps,
      desc->sinkhorn_iters);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_comm_ll_ar_mhc_transition_fp32(reduce80)");
}

}  // extern "C"
