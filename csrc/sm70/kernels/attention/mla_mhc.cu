// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DeepSeek-V4.1 FP32 4-Stream mHC Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

namespace {

// ----------------------------------------------------------------------------
// 2. DeepSeek-V4.1 Exact FP32 4-Stream mHC Kernels
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void v41_mhc_init_fp32_kernel(
    const __half* __restrict__ embed_fp16, float* __restrict__ hidden_fp32,
    float* __restrict__ pre_fp32, int32_t num_tokens, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(blockIdx.y) * 256 +
                    static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  if (blockIdx.y == 0 && threadIdx.x < 4) {
    pre_fp32[static_cast<int64_t>(tok) * 4 + threadIdx.x] =
        (threadIdx.x == 0) ? 1.0f : 0.0f;
  }
  if (d < hidden_size) {
    const float v =
        __half2float(__ldg(embed_fp16 + static_cast<int64_t>(tok) * hidden_size + d));
    float* base = hidden_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size + d;
    base[0] = v;
    base[hidden_size] = v;
    base[2 * hidden_size] = v;
    base[3 * hidden_size] = v;
  }
}

__global__ __launch_bounds__(256, 4) void v41_mhc_proj_norm_kernel(
    const float* __restrict__ hidden_fp32, const __half* __restrict__ fn_fp16,
    float* __restrict__ out_mixes_fp32, int32_t num_tokens, int32_t k_dim,
    float norm_eps) {
  __shared__ float s_dot[8];
  __shared__ float s_sq[8];

  const int32_t col = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || col >= 24) {
    return;
  }

  const float* x_row = hidden_fp32 + static_cast<int64_t>(tok) * k_dim;
  const __half* w_row = fn_fp16 + static_cast<int64_t>(col) * k_dim;

  float dot = 0.0f;
  float sq = 0.0f;
  const int32_t k4 = k_dim >> 2;
  const auto* x4 = reinterpret_cast<const float4*>(x_row);
  const auto* w4 = reinterpret_cast<const uint2*>(w_row);
  for (int32_t i = tid; i < k4; i += 256) {
    const float4 xv = __ldg(x4 + i);
    const uint2 wu = __ldg(w4 + i);
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
    dot = fmaf(xv.x, w0.x, dot);
    dot = fmaf(xv.y, w0.y, dot);
    dot = fmaf(xv.z, w1.x, dot);
    dot = fmaf(xv.w, w1.y, dot);
    sq = fmaf(xv.x, xv.x, sq);
    sq = fmaf(xv.y, xv.y, sq);
    sq = fmaf(xv.z, xv.z, sq);
    sq = fmaf(xv.w, xv.w, sq);
  }
  const int32_t tail_start = k4 << 2;
  for (int32_t i = tail_start + tid; i < k_dim; i += 256) {
    const float xv = __ldg(x_row + i);
    const float wv = __half2float(__ldg(w_row + i));
    dot = fmaf(xv, wv, dot);
    sq = fmaf(xv, xv, sq);
  }

  const float tot_dot = v41_block_reduce_sum<8>(dot, s_dot);
  const float tot_sq = v41_block_reduce_sum<8>(sq, s_sq);
  if (tid == 0) {
    const float inv_rms =
        rsqrtf(tot_sq / static_cast<float>(k_dim) + norm_eps);
    out_mixes_fp32[static_cast<int64_t>(tok) * 24 + col] = tot_dot * inv_rms;
  }
}

__global__ __launch_bounds__(32, 8) void v41_mhc_sinkhorn_kernel(
    const float* __restrict__ mixes_fp32, const float* __restrict__ scale_fp32,
    const float* __restrict__ base_fp32, float* __restrict__ out_pre_fp32,
    float* __restrict__ out_post_fp32, float* __restrict__ out_comb_fp32,
    int32_t num_tokens, float hc_eps, int32_t sinkhorn_iters) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  const float* m = mixes_fp32 + static_cast<int64_t>(tok) * 24;
  if (lane < 4) {
    const float p = __ldg(m + lane) * __ldg(scale_fp32 + 0) +
                    __ldg(base_fp32 + lane);
    const float q = __ldg(m + 4 + lane) * __ldg(scale_fp32 + 1) +
                    __ldg(base_fp32 + 4 + lane);
    out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] =
        v41_sigmoid_f32(p) + hc_eps;
    out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] =
        2.0f * v41_sigmoid_f32(q);
  }

  // Lanes 0..15 hold the 4x4 matrix element (r = lane >> 2, c = lane & 3).
  // All 32 lanes participate in every warp shuffle for Volta ITS safety.
  float v = 0.0f;
  if (lane < 16) {
    v = __ldg(m + 8 + lane) * __ldg(scale_fp32 + 2) +
        __ldg(base_fp32 + 8 + lane);
  }
  // Row-wise max across 4 columns (lanes differing in bits 0 and 1).
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  // Row-wise softmax + hc_eps
  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

  // First column normalize across 4 rows (lanes differing in bits 2 and 3).
  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

  // Remaining Sinkhorn iterations: row-norm then col-norm.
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

__global__ __launch_bounds__(256, 2) void v41_mhc_collapse_norm_fp16_kernel(
    const float* __restrict__ hidden_fp32, const float* __restrict__ pre_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size, float eps) {
  extern __shared__ float s_buf[];  // [hidden_size] when hidden_size <= 8192
  __shared__ float s_red[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }

  const float p0 = __ldg(pre_fp32 + static_cast<int64_t>(tok) * 4 + 0);
  const float p1 = __ldg(pre_fp32 + static_cast<int64_t>(tok) * 4 + 1);
  const float p2 = __ldg(pre_fp32 + static_cast<int64_t>(tok) * 4 + 2);
  const float p3 = __ldg(pre_fp32 + static_cast<int64_t>(tok) * 4 + 3);

  const float* base = hidden_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size;
  const bool cache_smem = (hidden_size <= 8192);
  const bool vec4 = ((hidden_size & 3) == 0);

  float sq = 0.0f;
  if (vec4) {
    const int32_t h4 = hidden_size >> 2;
    const auto* b0 = reinterpret_cast<const float4*>(base);
    const auto* b1 = reinterpret_cast<const float4*>(base + hidden_size);
    const auto* b2 = reinterpret_cast<const float4*>(base + 2 * hidden_size);
    const auto* b3 = reinterpret_cast<const float4*>(base + 3 * hidden_size);
    auto* s4 = reinterpret_cast<float4*>(s_buf);
    for (int32_t i = tid; i < h4; i += 256) {
      const float4 x0 = __ldg(b0 + i);
      const float4 x1 = __ldg(b1 + i);
      const float4 x2 = __ldg(b2 + i);
      const float4 x3 = __ldg(b3 + i);
      float4 v;
      v.x = fmaf(p3, x3.x, fmaf(p2, x2.x, fmaf(p1, x1.x, p0 * x0.x)));
      v.y = fmaf(p3, x3.y, fmaf(p2, x2.y, fmaf(p1, x1.y, p0 * x0.y)));
      v.z = fmaf(p3, x3.z, fmaf(p2, x2.z, fmaf(p1, x1.z, p0 * x0.z)));
      v.w = fmaf(p3, x3.w, fmaf(p2, x2.w, fmaf(p1, x1.w, p0 * x0.w)));
      if (cache_smem) {
        s4[i] = v;
      }
      sq = fmaf(v.x, v.x, sq);
      sq = fmaf(v.y, v.y, sq);
      sq = fmaf(v.z, v.z, sq);
      sq = fmaf(v.w, v.w, sq);
    }
  } else {
    for (int32_t d = tid; d < hidden_size; d += 256) {
      float v = p0 * __ldg(base + d);
      v = fmaf(p1, __ldg(base + hidden_size + d), v);
      v = fmaf(p2, __ldg(base + 2 * hidden_size + d), v);
      v = fmaf(p3, __ldg(base + 3 * hidden_size + d), v);
      if (cache_smem) {
        s_buf[d] = v;
      }
      sq = fmaf(v, v, sq);
    }
  }

  const float tot_sq = v41_block_reduce_sum<8>(sq, s_red);
  const float inv_rms =
      rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);

  __half* out_row = out_fp16 + static_cast<int64_t>(tok) * hidden_size;
  if (vec4) {
    const int32_t h4 = hidden_size >> 2;
    const auto* b0 = reinterpret_cast<const float4*>(base);
    const auto* b1 = reinterpret_cast<const float4*>(base + hidden_size);
    const auto* b2 = reinterpret_cast<const float4*>(base + 2 * hidden_size);
    const auto* b3 = reinterpret_cast<const float4*>(base + 3 * hidden_size);
    const auto* s4 = reinterpret_cast<const float4*>(s_buf);
    const auto* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
    auto* o2 = reinterpret_cast<uint2*>(out_row);
    for (int32_t i = tid; i < h4; i += 256) {
      float4 v;
      if (cache_smem) {
        v = s4[i];
      } else {
        const float4 x0 = __ldg(b0 + i);
        const float4 x1 = __ldg(b1 + i);
        const float4 x2 = __ldg(b2 + i);
        const float4 x3 = __ldg(b3 + i);
        v.x = fmaf(p3, x3.x, fmaf(p2, x2.x, fmaf(p1, x1.x, p0 * x0.x)));
        v.y = fmaf(p3, x3.y, fmaf(p2, x2.y, fmaf(p1, x1.y, p0 * x0.y)));
        v.z = fmaf(p3, x3.z, fmaf(p2, x2.z, fmaf(p1, x1.z, p0 * x0.z)));
        v.w = fmaf(p3, x3.w, fmaf(p2, x2.w, fmaf(p1, x1.w, p0 * x0.w)));
      }
      const uint2 wu = __ldg(w2 + i);
      const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
      const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
      const half2 h0 =
          __floats2half2_rn(v.x * inv_rms * wa.x, v.y * inv_rms * wa.y);
      const half2 h1 =
          __floats2half2_rn(v.z * inv_rms * wb.x, v.w * inv_rms * wb.y);
      o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1));
    }
  } else {
    for (int32_t d = tid; d < hidden_size; d += 256) {
      float v;
      if (cache_smem) {
        v = s_buf[d];
      } else {
        v = p0 * __ldg(base + d);
        v = fmaf(p1, __ldg(base + hidden_size + d), v);
        v = fmaf(p2, __ldg(base + 2 * hidden_size + d), v);
        v = fmaf(p3, __ldg(base + 3 * hidden_size + d), v);
      }
      const float w = __half2float(__ldg(norm_w_fp16 + d));
      out_row[d] = __float2half_rn(v * inv_rms * w);
    }
  }
}

template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 4) void v41_mhc_expand_fp32_kernel(
    const void* __restrict__ block_out, float* __restrict__ hidden_inout_fp32,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    int32_t num_tokens, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t idx = static_cast<int32_t>(blockIdx.y) * 256 +
                      static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) {
    return;
  }

  const float* c = comb_fp32 + static_cast<int64_t>(tok) * 16;
  const float* p = post_fp32 + static_cast<int64_t>(tok) * 4;
  const float p0 = __ldg(p + 0), p1 = __ldg(p + 1), p2 = __ldg(p + 2),
              p3 = __ldg(p + 3);
  const float c00 = __ldg(c + 0), c01 = __ldg(c + 1), c02 = __ldg(c + 2),
              c03 = __ldg(c + 3);
  const float c10 = __ldg(c + 4), c11 = __ldg(c + 5), c12 = __ldg(c + 6),
              c13 = __ldg(c + 7);
  const float c20 = __ldg(c + 8), c21 = __ldg(c + 9), c22 = __ldg(c + 10),
              c23 = __ldg(c + 11);
  const float c30 = __ldg(c + 12), c31 = __ldg(c + 13), c32 = __ldg(c + 14),
              c33 = __ldg(c + 15);

  if ((hidden_size & 3) == 0) {
    const int32_t h4 = hidden_size >> 2;
    if (idx >= h4) {
      return;
    }
    float* base =
        hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size;
    auto* b0 = reinterpret_cast<float4*>(base);
    auto* b1 = reinterpret_cast<float4*>(base + hidden_size);
    auto* b2 = reinterpret_cast<float4*>(base + 2 * hidden_size);
    auto* b3 = reinterpret_cast<float4*>(base + 3 * hidden_size);
    const float4 r0 = b0[idx];
    const float4 r1 = b1[idx];
    const float4 r2 = b2[idx];
    const float4 r3 = b3[idx];

    float4 xv;
    if constexpr (BlockOutFp32) {
      xv = __ldg(reinterpret_cast<const float4*>(
                     static_cast<const float*>(block_out) +
                     static_cast<int64_t>(tok) * hidden_size) +
                 idx);
    } else {
      const uint2 xu = __ldg(reinterpret_cast<const uint2*>(
                                 static_cast<const __half*>(block_out) +
                                 static_cast<int64_t>(tok) * hidden_size) +
                             idx);
      const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
      const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
      xv = make_float4(xa.x, xa.y, xb.x, xb.y);
    }

    auto mix = [](float pv, float x, float a0, float a1, float a2, float a3,
                  float m0, float m1, float m2, float m3) -> float {
      return fmaf(pv, x,
                  fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
    };
    b0[idx] = make_float4(
        mix(p0, xv.x, r0.x, r1.x, r2.x, r3.x, c00, c10, c20, c30),
        mix(p0, xv.y, r0.y, r1.y, r2.y, r3.y, c00, c10, c20, c30),
        mix(p0, xv.z, r0.z, r1.z, r2.z, r3.z, c00, c10, c20, c30),
        mix(p0, xv.w, r0.w, r1.w, r2.w, r3.w, c00, c10, c20, c30));
    b1[idx] = make_float4(
        mix(p1, xv.x, r0.x, r1.x, r2.x, r3.x, c01, c11, c21, c31),
        mix(p1, xv.y, r0.y, r1.y, r2.y, r3.y, c01, c11, c21, c31),
        mix(p1, xv.z, r0.z, r1.z, r2.z, r3.z, c01, c11, c21, c31),
        mix(p1, xv.w, r0.w, r1.w, r2.w, r3.w, c01, c11, c21, c31));
    b2[idx] = make_float4(
        mix(p2, xv.x, r0.x, r1.x, r2.x, r3.x, c02, c12, c22, c32),
        mix(p2, xv.y, r0.y, r1.y, r2.y, r3.y, c02, c12, c22, c32),
        mix(p2, xv.z, r0.z, r1.z, r2.z, r3.z, c02, c12, c22, c32),
        mix(p2, xv.w, r0.w, r1.w, r2.w, r3.w, c02, c12, c22, c32));
    b3[idx] = make_float4(
        mix(p3, xv.x, r0.x, r1.x, r2.x, r3.x, c03, c13, c23, c33),
        mix(p3, xv.y, r0.y, r1.y, r2.y, r3.y, c03, c13, c23, c33),
        mix(p3, xv.z, r0.z, r1.z, r2.z, r3.z, c03, c13, c23, c33),
        mix(p3, xv.w, r0.w, r1.w, r2.w, r3.w, c03, c13, c23, c33));
    return;
  }

  const int32_t d = idx;
  if (d >= hidden_size) {
    return;
  }
  float* base =
      hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size + d;
  const float r0 = base[0];
  const float r1 = base[hidden_size];
  const float r2 = base[2 * hidden_size];
  const float r3 = base[3 * hidden_size];

  float xv;
  if constexpr (BlockOutFp32) {
    xv = __ldg(static_cast<const float*>(block_out) +
               static_cast<int64_t>(tok) * hidden_size + d);
  } else {
    xv = __half2float(__ldg(static_cast<const __half*>(block_out) +
                            static_cast<int64_t>(tok) * hidden_size + d));
  }

  base[0] = fmaf(p0, xv, fmaf(c30, r3, fmaf(c20, r2, fmaf(c10, r1, c00 * r0))));
  base[hidden_size] =
      fmaf(p1, xv, fmaf(c31, r3, fmaf(c21, r2, fmaf(c11, r1, c01 * r0))));
  base[2 * hidden_size] =
      fmaf(p2, xv, fmaf(c32, r3, fmaf(c22, r2, fmaf(c12, r1, c02 * r0))));
  base[3 * hidden_size] =
      fmaf(p3, xv, fmaf(c33, r3, fmaf(c23, r2, fmaf(c13, r1, c03 * r0))));
}

// Fused decode/small-batch mHC Expand + Delayed-Pre Collapse + RMSNorm
// (1 CTA/token, 256 threads, single pass over hidden[4, H] via SMEM cbuf).
template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 2) void v41_mhc_expand_collapse_norm_fp16_kernel(
    const void* __restrict__ block_out, float* __restrict__ hidden_inout_fp32,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size, float eps) {
  extern __shared__ float s_buf[];  // [hidden_size] (<= 8192 floats)
  __shared__ float s_red[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const float* c = comb_fp32 + static_cast<int64_t>(tok) * 16;
  const float* p = post_fp32 + static_cast<int64_t>(tok) * 4;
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

  float* base = hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * hidden_size;
  auto* b0 = reinterpret_cast<float4*>(base);
  auto* b1 = reinterpret_cast<float4*>(base + hidden_size);
  auto* b2 = reinterpret_cast<float4*>(base + 2 * hidden_size);
  auto* b3 = reinterpret_cast<float4*>(base + 3 * hidden_size);
  auto* sb4 = reinterpret_cast<float4*>(s_buf);
  const int32_t h4 = hidden_size >> 2;

  auto mix = [](float pv, float x, float a0, float a1, float a2, float a3,
                float m0, float m1, float m2, float m3) -> float {
    return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
  };

  float sq = 0.0f;
  for (int32_t i = tid; i < h4; i += 256) {
    const float4 r0 = b0[i];
    const float4 r1 = b1[i];
    const float4 r2 = b2[i];
    const float4 r3 = b3[i];
    float4 xv;
    if constexpr (BlockOutFp32) {
      xv = __ldg(reinterpret_cast<const float4*>(
                     static_cast<const float*>(block_out) +
                     static_cast<int64_t>(tok) * hidden_size) +
                 i);
    } else {
      const uint2 xu = __ldg(reinterpret_cast<const uint2*>(
                                 static_cast<const __half*>(block_out) +
                                 static_cast<int64_t>(tok) * hidden_size) +
                             i);
      const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
      const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
      xv = make_float4(xa.x, xa.y, xb.x, xb.y);
    }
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
    b0[i] = n0;
    b1[i] = n1;
    b2[i] = n2;
    b3[i] = n3;
    const float4 cv = make_float4(
        fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
        fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
        fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
        fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
    sb4[i] = cv;
    sq = fmaf(cv.x, cv.x, sq);
    sq = fmaf(cv.y, cv.y, sq);
    sq = fmaf(cv.z, cv.z, sq);
    sq = fmaf(cv.w, cv.w, sq);
  }

  const float tot_sq = v41_block_reduce_sum<8>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
  const auto* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
  auto* o2 = reinterpret_cast<uint2*>(
      out_fp16 + static_cast<int64_t>(tok) * hidden_size);
  for (int32_t i = tid; i < h4; i += 256) {
    const float4 v = sb4[i];
    const uint2 wu = __ldg(w2 + i);
    const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
    const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
    const half2 h0 = __floats2half2_rn(v.x * inv_rms * wa.x, v.y * inv_rms * wa.y);
    const half2 h1 = __floats2half2_rn(v.z * inv_rms * wb.x, v.w * inv_rms * wb.y);
    o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// Fused Volta WMMA 16-token mHC Transition: optional in-place FP32 expand +
// optional delayed-pre collapse + RMSNorm + [4H -> 24] TensorCore projection +
// 20-iter Sinkhorn (16 tokens/CTA, 256 threads, float4 coalesced HBM, ~16.4 KB
// SMEM, <=64 regs, lmem == 0).
template <bool HasExpand, bool BlockOutFp32, bool HasCollapse>
__global__ __launch_bounds__(256, 3) void v41_mhc_transition_wmma_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* prev_post_fp32,
    const float* prev_comb_fp32, const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    float* __restrict__ collapse_inv_rms_fp32,
    const __half* __restrict__ next_fn_fp16,
    const float* __restrict__ next_scale_fp32,
    const float* __restrict__ next_base_fp32,
    float* __restrict__ out_pre_fp32, float* out_post_fp32,
    float* out_comb_fp32, int32_t num_tokens, int32_t hidden_size,
    float norm_eps, float hc_eps, int32_t sinkhorn_iters) {
  using namespace nvcuda;
  __shared__ alignas(16) __half s_x[2][16][72];
  __shared__ alignas(16) __half s_w[2][32][72];
  __shared__ float s_acc[4][16][32];
  __shared__ float s_post[16][4];
  __shared__ float s_comb[16][16];
  __shared__ float s_cpre[16][4];
  __shared__ float s_xsq[16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t tok_loc = tid >> 4;  // 0..15
  const int32_t col4 = tid & 15;     // 0..15 (float4 within 64-col tile)
  const int32_t tok = tok_base + tok_loc;
  const bool active = (tok < num_tokens);

  // Zero-pad s_w rows 24..31 once in both double-buffers for 32-col WMMA tiles.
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
      constexpr float kScale = 0.0625f;  // exact 2^-4 prevents FP16 overflow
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

  for (int32_t d = 0; d < hidden_size; d += 64) {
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

    // Double-buffered stream WMMA: 4 barriers per 64-col tile instead of 8!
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

  // Half-warp reduce xsq (and csq) strictly within each 16-lane token group.
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
    if constexpr (HasCollapse) {
      csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
    }
  }
  if (col4 == 0) {
    s_xsq[tok_loc] = xsq;
    if constexpr (HasCollapse) {
      if (active) {
        collapse_inv_rms_fp32[tok] =
            rsqrtf(csq / static_cast<float>(hidden_size) + norm_eps);
      }
    }
  }
  wmma::store_matrix_sync(&s_acc[wid >> 1][0][n_tile], acc, 32, wmma::mem_row_major);
  __syncthreads();

  // Epilogue: each of the 8 warps finishes 2 tokens' reduction + 20-iter Sinkhorn!
  for (int pass = 0; pass < 2; ++pass) {
    const int tl = wid + pass * 8;
    const int gt = tok_base + tl;
    if (gt >= num_tokens) continue;
    const float inv_rms_scaled =
        16.0f * rsqrtf(s_xsq[tl] / static_cast<float>(4 * hidden_size) + norm_eps);
    if (lane < 24) {
      const float tot =
          ((s_acc[0][tl][lane] + s_acc[1][tl][lane]) + s_acc[2][tl][lane]) +
          s_acc[3][tl][lane];
      s_acc[0][tl][lane] = tot * inv_rms_scaled;
    }
    __syncwarp();

    if (lane < 4) {
      const float p = s_acc[0][tl][lane] * __ldg(next_scale_fp32 + 0) +
                      __ldg(next_base_fp32 + lane);
      const float q = s_acc[0][tl][4 + lane] * __ldg(next_scale_fp32 + 1) +
                      __ldg(next_base_fp32 + 4 + lane);
      out_pre_fp32[static_cast<int64_t>(gt) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
      out_post_fp32[static_cast<int64_t>(gt) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
    }

    float v = 0.0f;
    if (lane < 16) {
      v = s_acc[0][tl][8 + lane] * __ldg(next_scale_fp32 + 2) +
          __ldg(next_base_fp32 + 8 + lane);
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
      out_comb_fp32[static_cast<int64_t>(gt) * 16 + lane] = v;
    }
  }
}

__global__ __launch_bounds__(256, 4) void v41_rms_scale_fp32_to_fp16_kernel(
    const float* __restrict__ cbuf_fp32, const float* __restrict__ inv_rms_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t idx4 = static_cast<int32_t>(blockIdx.y) * 256 +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t h4 = hidden_size >> 2;
  if (tok >= num_tokens || idx4 >= h4) return;
  const float inv = __ldg(inv_rms_fp32 + tok);
  const float4 v = __ldg(reinterpret_cast<const float4*>(
                             cbuf_fp32 + static_cast<int64_t>(tok) * hidden_size) +
                         idx4);
  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(norm_w_fp16) + idx4);
  const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  const half2 h0 = __floats2half2_rn(v.x * inv * wa.x, v.y * inv * wa.y);
  const half2 h1 = __floats2half2_rn(v.z * inv * wb.x, v.w * inv * wb.y);
  reinterpret_cast<uint2*>(out_fp16 + static_cast<int64_t>(tok) * hidden_size)[idx4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
}

// Fast Decode/Verify Split-80 mHC Projection (k_dim == 20480, M <= 64):
// 80 CTAs/tile (exact V100 SM match), 1 __syncthreads(), reads W and X ONCE!

}  // namespace

// ============================================================================
// DeepSeek-V4.1 mHC C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_hc_init_fp32(const void* embed_fp16, float* hidden_fp32,
                                 float* pre_fp32, int32_t num_tokens,
                                 int32_t hidden_size, OnecatStream stream) {
  if (num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!embed_fp16 || !hidden_fp32 || !pre_fp32 || hidden_size <= 0) {
    onecat::detail::set_last_error("onecat_hc_init_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_init_fp32");
  }
  const dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>((hidden_size + 255) / 256));
  v41_mhc_init_fp32_kernel<<<grid, 256, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(embed_fp16), hidden_fp32, pre_fp32, num_tokens,
      hidden_size);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_hc_init_fp32");
}

OnecatStatus onecat_hc_mixes_fp32(const OnecatHcMixesDesc* desc,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_mixes_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->hidden_fp32 || !desc->fn_weight_fp16 || !desc->scale_fp32 ||
      !desc->base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || !desc->ws_mixes_fp32 || desc->hidden_size <= 0 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error("onecat_hc_mixes_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_mixes_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= 128 && (desc->hidden_size & 63) == 0) {
    const unsigned blocks = static_cast<unsigned>((desc->num_tokens + 15) / 16);
    v41_mhc_transition_wmma_kernel<false, false, false>
        <<<blocks, 256, 0, cu_stream>>>(
            nullptr, const_cast<float*>(desc->hidden_fp32), nullptr, nullptr,
            nullptr, nullptr, nullptr,
            static_cast<const __half*>(desc->fn_weight_fp16), desc->scale_fp32,
            desc->base_fp32, desc->out_pre_fp32, desc->out_post_fp32,
            desc->out_comb_fp32, desc->num_tokens, desc->hidden_size,
            desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_mixes_fp32(wmma)");
  }
  const dim3 grid_proj(static_cast<unsigned int>(desc->num_tokens), 24u);
  v41_mhc_proj_norm_kernel<<<grid_proj, 256, 0, cu_stream>>>(
      desc->hidden_fp32, static_cast<const __half*>(desc->fn_weight_fp16),
      desc->ws_mixes_fp32, desc->num_tokens, desc->hidden_size * 4,
      desc->norm_eps);
  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(),
                                               "onecat_hc_mixes_fp32(proj)");
  if (st != ONECAT_OK) {
    return st;
  }
  v41_mhc_sinkhorn_kernel<<<static_cast<unsigned int>(desc->num_tokens), 32, 0,
                            cu_stream>>>(
      desc->ws_mixes_fp32, desc->scale_fp32, desc->base_fp32,
      desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32,
      desc->num_tokens, desc->hc_eps, desc->sinkhorn_iters);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_mixes_fp32(sinkhorn)");
}

OnecatStatus onecat_hc_collapse_norm_fp16(
    const OnecatHcCollapseExpandDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_collapse_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->hidden_fp32 || !desc->pre_fp32 || !desc->norm_w_fp16 ||
      !desc->out_fp16 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_collapse_norm_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_collapse_norm_fp16");
  }
  const size_t smem =
      (desc->hidden_size <= 8192)
          ? static_cast<size_t>(desc->hidden_size) * sizeof(float)
          : 0u;
  v41_mhc_collapse_norm_fp16_kernel<<<
      static_cast<unsigned int>(desc->num_tokens), 256, smem,
      onecat::detail::unwrap_stream(stream)>>>(
      desc->hidden_fp32, desc->pre_fp32,
      static_cast<const __half*>(desc->norm_w_fp16),
      static_cast<__half*>(desc->out_fp16), desc->num_tokens, desc->hidden_size,
      desc->eps);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_collapse_norm_fp16");
}

OnecatStatus onecat_hc_expand_fp32(const OnecatHcCollapseExpandDesc* desc,
                                   OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_expand_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->block_out || !desc->hidden_inout_fp32 || !desc->post_fp32 ||
      !desc->comb_fp32 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error("onecat_hc_expand_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_expand_fp32");
  }
  const int32_t work_cols = ((desc->hidden_size & 3) == 0)
                                ? (desc->hidden_size >> 2)
                                : desc->hidden_size;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>((work_cols + 255) / 256));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->block_out_fp32) {
    v41_mhc_expand_fp32_kernel<true><<<grid, 256, 0, cu_stream>>>(
        desc->block_out, desc->hidden_inout_fp32, desc->post_fp32,
        desc->comb_fp32, desc->num_tokens, desc->hidden_size);
  } else {
    v41_mhc_expand_fp32_kernel<false><<<grid, 256, 0, cu_stream>>>(
        desc->block_out, desc->hidden_inout_fp32, desc->post_fp32,
        desc->comb_fp32, desc->num_tokens, desc->hidden_size);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_expand_fp32");
}

OnecatStatus onecat_hc_expand_and_mixes_fp32(const OnecatHcTransitionDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_expand_and_mixes_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->prev_block_out || !desc->hidden_inout_fp32 ||
      !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->next_fn_weight_fp16 || !desc->next_scale_fp32 ||
      !desc->next_base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || desc->hidden_size <= 0 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_expand_and_mixes_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_expand_and_mixes_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= 128 && (desc->hidden_size & 63) == 0) {
    const unsigned blocks = static_cast<unsigned>((desc->num_tokens + 15) / 16);
    if (desc->prev_block_out_fp32) {
      v41_mhc_transition_wmma_kernel<true, true, false>
          <<<blocks, 256, 0, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32, nullptr, nullptr,
              nullptr, static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
              desc->out_post_fp32, desc->out_comb_fp32, desc->num_tokens,
              desc->hidden_size, desc->norm_eps, desc->hc_eps,
              desc->sinkhorn_iters);
    } else {
      v41_mhc_transition_wmma_kernel<true, false, false>
          <<<blocks, 256, 0, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32, nullptr, nullptr,
              nullptr, static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
              desc->out_post_fp32, desc->out_comb_fp32, desc->num_tokens,
              desc->hidden_size, desc->norm_eps, desc->hc_eps,
              desc->sinkhorn_iters);
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_expand_and_mixes_fp32");
  }
  OnecatHcCollapseExpandDesc exp_desc{};
  exp_desc.block_out = desc->prev_block_out;
  exp_desc.hidden_inout_fp32 = desc->hidden_inout_fp32;
  exp_desc.post_fp32 = desc->prev_post_fp32;
  exp_desc.comb_fp32 = desc->prev_comb_fp32;
  exp_desc.num_tokens = desc->num_tokens;
  exp_desc.hidden_size = desc->hidden_size;
  exp_desc.block_out_fp32 = desc->prev_block_out_fp32;
  OnecatStatus st = onecat_hc_expand_fp32(&exp_desc, stream);
  if (st != ONECAT_OK) return st;

  OnecatHcMixesDesc mix_desc{};
  mix_desc.hidden_fp32 = desc->hidden_inout_fp32;
  mix_desc.fn_weight_fp16 = desc->next_fn_weight_fp16;
  mix_desc.scale_fp32 = desc->next_scale_fp32;
  mix_desc.base_fp32 = desc->next_base_fp32;
  mix_desc.out_pre_fp32 = desc->out_pre_fp32;
  mix_desc.out_post_fp32 = desc->out_post_fp32;
  mix_desc.out_comb_fp32 = desc->out_comb_fp32;
  mix_desc.ws_mixes_fp32 = desc->ws_mixes_fp32;
  mix_desc.num_tokens = desc->num_tokens;
  mix_desc.hidden_size = desc->hidden_size;
  mix_desc.norm_eps = desc->norm_eps;
  mix_desc.hc_eps = desc->hc_eps;
  mix_desc.sinkhorn_iters = desc->sinkhorn_iters;
  return onecat_hc_mixes_fp32(&mix_desc, stream);
}

OnecatStatus onecat_hc_transition_fp32(const OnecatHcTransitionDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_transition_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens <= 0) return ONECAT_OK;
  if (!desc->prev_block_out || !desc->hidden_inout_fp32 ||
      !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->collapse_pre_fp32 || !desc->collapse_norm_w_fp16 ||
      !desc->collapse_out_fp16 || !desc->collapse_cbuf_fp32 ||
      !desc->collapse_inv_rms_fp32 || !desc->next_fn_weight_fp16 ||
      !desc->next_scale_fp32 || !desc->next_base_fp32 || !desc->out_pre_fp32 ||
      !desc->out_post_fp32 || !desc->out_comb_fp32 || hidden_size <= 0 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error("onecat_hc_transition_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_transition_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens >= 128 && hidden_size == 5120 &&
      desc->ws_mixes_fp32 != desc->collapse_inv_rms_fp32) {
    OnecatStatus st = onecat::mla_detail::launch_v41_mhc_transition_sh5(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
        desc->collapse_inv_rms_fp32, desc->next_fn_weight_fp16,
        desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
        desc->out_post_fp32, desc->out_comb_fp32, desc->ws_mixes_fp32,
        num_tokens, hidden_size, desc->prev_block_out_fp32, desc->norm_eps,
        desc->hc_eps, desc->sinkhorn_iters, cu_stream);
    if (st != ONECAT_OK) return st;
    const dim3 sgrid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(((hidden_size >> 2) + 255) / 256));
    v41_rms_scale_fp32_to_fp16_kernel<<<sgrid, 256, 0, cu_stream>>>(
        desc->collapse_cbuf_fp32, desc->collapse_inv_rms_fp32,
        static_cast<const __half*>(desc->collapse_norm_w_fp16),
        static_cast<__half*>(desc->collapse_out_fp16), num_tokens, hidden_size);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_transition_fp32(scale)");
  }
  if (num_tokens >= 128 && (hidden_size & 63) == 0) {
    const unsigned blocks = static_cast<unsigned>((num_tokens + 15) / 16);
    if (desc->prev_block_out_fp32) {
      v41_mhc_transition_wmma_kernel<true, true, true>
          <<<blocks, 256, 0, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              desc->collapse_inv_rms_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
              desc->out_post_fp32, desc->out_comb_fp32, num_tokens, hidden_size,
              desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    } else {
      v41_mhc_transition_wmma_kernel<true, false, true>
          <<<blocks, 256, 0, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
              desc->collapse_inv_rms_fp32,
              static_cast<const __half*>(desc->next_fn_weight_fp16),
              desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
              desc->out_post_fp32, desc->out_comb_fp32, num_tokens, hidden_size,
              desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
    }
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_transition_fp32(wmma)");
    if (st != ONECAT_OK) return st;
    const dim3 sgrid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(((hidden_size >> 2) + 255) / 256));
    v41_rms_scale_fp32_to_fp16_kernel<<<sgrid, 256, 0, cu_stream>>>(
        desc->collapse_cbuf_fp32, desc->collapse_inv_rms_fp32,
        static_cast<const __half*>(desc->collapse_norm_w_fp16),
        static_cast<__half*>(desc->collapse_out_fp16), num_tokens, hidden_size);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_transition_fp32(scale)");
  }
  if (num_tokens <= 64 && hidden_size == 5120 &&
      desc->ws_mixes_fp32 != desc->collapse_inv_rms_fp32) {
    return onecat::mla_detail::launch_v41_mhc_transition_proj80(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32,
        desc->collapse_norm_w_fp16, desc->collapse_out_fp16,
        desc->collapse_cbuf_fp32, desc->next_fn_weight_fp16,
        desc->next_scale_fp32, desc->next_base_fp32, desc->out_pre_fp32,
        desc->out_post_fp32, desc->out_comb_fp32, desc->ws_mixes_fp32,
        num_tokens, desc->prev_block_out_fp32, desc->norm_eps, desc->hc_eps,
        desc->sinkhorn_iters, cu_stream);
  }
  OnecatStatus st;
  if ((hidden_size & 3) == 0 && hidden_size <= 8192) {
    const size_t smem = static_cast<size_t>(hidden_size) * sizeof(float);
    if (desc->prev_block_out_fp32) {
      v41_mhc_expand_collapse_norm_fp16_kernel<true>
          <<<static_cast<unsigned int>(num_tokens), 256, smem, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32,
              static_cast<const __half*>(desc->collapse_norm_w_fp16),
              static_cast<__half*>(desc->collapse_out_fp16), num_tokens,
              hidden_size, desc->norm_eps);
    } else {
      v41_mhc_expand_collapse_norm_fp16_kernel<false>
          <<<static_cast<unsigned int>(num_tokens), 256, smem, cu_stream>>>(
              desc->prev_block_out, desc->hidden_inout_fp32,
              desc->prev_post_fp32, desc->prev_comb_fp32,
              desc->collapse_pre_fp32,
              static_cast<const __half*>(desc->collapse_norm_w_fp16),
              static_cast<__half*>(desc->collapse_out_fp16), num_tokens,
              hidden_size, desc->norm_eps);
    }
    st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_transition_fp32(expand_collapse)");
    if (st != ONECAT_OK) return st;
  } else {
    OnecatHcCollapseExpandDesc ce{};
    ce.block_out = desc->prev_block_out;
    ce.hidden_fp32 = desc->hidden_inout_fp32;
    ce.hidden_inout_fp32 = desc->hidden_inout_fp32;
    ce.pre_fp32 = desc->collapse_pre_fp32;
    ce.post_fp32 = desc->prev_post_fp32;
    ce.comb_fp32 = desc->prev_comb_fp32;
    ce.norm_w_fp16 = desc->collapse_norm_w_fp16;
    ce.out_fp16 = desc->collapse_out_fp16;
    ce.num_tokens = num_tokens;
    ce.hidden_size = hidden_size;
    ce.eps = desc->norm_eps;
    ce.block_out_fp32 = desc->prev_block_out_fp32;
    st = onecat_hc_expand_fp32(&ce, stream);
    if (st != ONECAT_OK) return st;
    st = onecat_hc_collapse_norm_fp16(&ce, stream);
    if (st != ONECAT_OK) return st;
  }
  OnecatHcMixesDesc mix_desc{};
  mix_desc.hidden_fp32 = desc->hidden_inout_fp32;
  mix_desc.fn_weight_fp16 = desc->next_fn_weight_fp16;
  mix_desc.scale_fp32 = desc->next_scale_fp32;
  mix_desc.base_fp32 = desc->next_base_fp32;
  mix_desc.out_pre_fp32 = desc->out_pre_fp32;
  mix_desc.out_post_fp32 = desc->out_post_fp32;
  mix_desc.out_comb_fp32 = desc->out_comb_fp32;
  mix_desc.num_tokens = num_tokens;
  mix_desc.hidden_size = hidden_size;
  mix_desc.norm_eps = desc->norm_eps;
  mix_desc.hc_eps = desc->hc_eps;
  mix_desc.sinkhorn_iters = desc->sinkhorn_iters;
  if (num_tokens <= 64 && hidden_size == 5120) {
    // Reuse collapse_cbuf_fp32 (5120*M >= 2000*M floats, unused on small-M SMEM path!).
    mix_desc.ws_mixes_fp32 = desc->collapse_cbuf_fp32;
    return onecat_hc_mixes_split80_fp32(&mix_desc, stream);
  }
  mix_desc.ws_mixes_fp32 = desc->ws_mixes_fp32;
  return onecat_hc_mixes_fp32(&mix_desc, stream);
}

}  // extern "C"
