// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Qwen4 DFlash2 Grouped Conv, RMSNorm, SiLU-Mul & Draft Scatter (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

namespace {

using onecat::sm70::hc_detail::ceil_div;
using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::round_f32_to_bf16_rne;
using onecat::sm70::hc_detail::silu_f32;
using onecat::sm70::hc_detail::unpack_u4_to_f32x8;
using onecat::sm70::hc_detail::warp_reduce_sum;

// ============================================================================
// 7. DFlash2 Grouped Causal Conv (qwen3_dflash2.py:825-839)
//    x: [M, H], delta: [M, 2, taps, num_groups] (or side slice [M, taps,
//    num_groups]), base: [taps, H], out: [M, H]
// ============================================================================

// Coalesced 128-bit vectorized fast path for DFlash2 grouped causal conv
// (taps == 2, group_size == 16, 16B-aligned x/base/out, 8 halves per thread ->
// all 8 elements share the exact same group_id = col8 >> 4!).
__global__ __launch_bounds__(64, 8) void qwen4_dflash2_grouped_conv_vec8_kernel(
    const __half* __restrict__ x, const __half* __restrict__ delta_full,
    const __half* __restrict__ base, __half* __restrict__ out,
    const float* __restrict__ in_row_scales, int32_t num_tokens,
    int32_t hidden_size, int32_t block_size, int32_t num_groups,
    int32_t delta_row_stride, int32_t delta_side_offset, float output_scale,
    float inv_in_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col8 = (static_cast<int32_t>(blockIdx.y) * 64 + threadIdx.x) * 8;
  if (row >= num_tokens || col8 >= hidden_size) {
    return;
  }
  const int32_t grp = col8 >> 4;
  const int32_t pos = ((block_size & (block_size - 1)) == 0)
                          ? (row & (block_size - 1))
                          : (row % block_size);
  const __half* delta_row = delta_full +
                            static_cast<int64_t>(row) * delta_row_stride +
                            delta_side_offset;

  const uint4 x0_u4 = __ldg(reinterpret_cast<const uint4*>(
      x + static_cast<int64_t>(row) * hidden_size + col8));
  const uint4 b0_u4 =
      __ldg(reinterpret_cast<const uint4*>(base + col8));
  const float dv0 = __half2float(__ldg(delta_row + grp));

  float x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7;
  float b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7;
  unpack_u4_to_f32x8(x0_u4, x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7);
  unpack_u4_to_f32x8(b0_u4, b0_0, b0_1, b0_2, b0_3, b0_4, b0_5, b0_6, b0_7);
  if (in_row_scales != nullptr) {
    const float rs0 = __ldg(in_row_scales + row) * inv_in_residual_scale;
    x0_0 = __half2float(__float2half_rn(x0_0 * rs0));
    x0_1 = __half2float(__float2half_rn(x0_1 * rs0));
    x0_2 = __half2float(__float2half_rn(x0_2 * rs0));
    x0_3 = __half2float(__float2half_rn(x0_3 * rs0));
    x0_4 = __half2float(__float2half_rn(x0_4 * rs0));
    x0_5 = __half2float(__float2half_rn(x0_5 * rs0));
    x0_6 = __half2float(__float2half_rn(x0_6 * rs0));
    x0_7 = __half2float(__float2half_rn(x0_7 * rs0));
  }

  float a0 = fmaf(b0_0 + dv0, x0_0, 0.0f);
  float a1 = fmaf(b0_1 + dv0, x0_1, 0.0f);
  float a2 = fmaf(b0_2 + dv0, x0_2, 0.0f);
  float a3 = fmaf(b0_3 + dv0, x0_3, 0.0f);
  float a4 = fmaf(b0_4 + dv0, x0_4, 0.0f);
  float a5 = fmaf(b0_5 + dv0, x0_5, 0.0f);
  float a6 = fmaf(b0_6 + dv0, x0_6, 0.0f);
  float a7 = fmaf(b0_7 + dv0, x0_7, 0.0f);

  if (pos >= 1) {
    const uint4 x1_u4 = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(row - 1) * hidden_size + col8));
    const uint4 b1_u4 = __ldg(reinterpret_cast<const uint4*>(
        base + static_cast<int64_t>(hidden_size) + col8));
    const float dv1 = __half2float(__ldg(delta_row + num_groups + grp));

    float x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7;
    float b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7;
    unpack_u4_to_f32x8(x1_u4, x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7);
    unpack_u4_to_f32x8(b1_u4, b1_0, b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7);
    if (in_row_scales != nullptr) {
      const float rs1 = __ldg(in_row_scales + (row - 1)) * inv_in_residual_scale;
      x1_0 = __half2float(__float2half_rn(x1_0 * rs1));
      x1_1 = __half2float(__float2half_rn(x1_1 * rs1));
      x1_2 = __half2float(__float2half_rn(x1_2 * rs1));
      x1_3 = __half2float(__float2half_rn(x1_3 * rs1));
      x1_4 = __half2float(__float2half_rn(x1_4 * rs1));
      x1_5 = __half2float(__float2half_rn(x1_5 * rs1));
      x1_6 = __half2float(__float2half_rn(x1_6 * rs1));
      x1_7 = __half2float(__float2half_rn(x1_7 * rs1));
    }
    a0 = fmaf(b1_0 + dv1, x1_0, a0);
    a1 = fmaf(b1_1 + dv1, x1_1, a1);
    a2 = fmaf(b1_2 + dv1, x1_2, a2);
    a3 = fmaf(b1_3 + dv1, x1_3, a3);
    a4 = fmaf(b1_4 + dv1, x1_4, a4);
    a5 = fmaf(b1_5 + dv1, x1_5, a5);
    a6 = fmaf(b1_6 + dv1, x1_6, a6);
    a7 = fmaf(b1_7 + dv1, x1_7, a7);
  }

  if (output_scale != 1.0f) {
    a0 = __half2float(__float2half_rn(a0)) * output_scale;
    a1 = __half2float(__float2half_rn(a1)) * output_scale;
    a2 = __half2float(__float2half_rn(a2)) * output_scale;
    a3 = __half2float(__float2half_rn(a3)) * output_scale;
    a4 = __half2float(__float2half_rn(a4)) * output_scale;
    a5 = __half2float(__float2half_rn(a5)) * output_scale;
    a6 = __half2float(__float2half_rn(a6)) * output_scale;
    a7 = __half2float(__float2half_rn(a7)) * output_scale;
  }

  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * hidden_size +
                            col8) =
      pack_f32x8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
}

__global__ __launch_bounds__(256, 4) void qwen4_dflash2_grouped_conv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ delta_full,  // [M, delta_row_stride]
    const __half* __restrict__ base,        // [taps, H]
    __half* __restrict__ out,
    const float* __restrict__ in_row_scales,  // optional [M]
    int32_t num_tokens, int32_t hidden_size, int32_t block_size,
    int32_t num_groups, int32_t group_size, int32_t taps,
    int32_t delta_row_stride, int32_t delta_side_offset, float output_scale,
    float inv_in_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const int32_t grp = col / group_size;
  const int32_t pos = row % block_size;
  const __half* delta_row = delta_full +
                            static_cast<int64_t>(row) * delta_row_stride +
                            delta_side_offset;

  float acc = 0.0f;
  for (int32_t tap = 0; tap < taps; ++tap) {
    if (pos >= tap) {
      float xv = __half2float(
          __ldg(x + static_cast<int64_t>(row - tap) * hidden_size + col));
      if (in_row_scales != nullptr) {
        const float rs =
            __ldg(in_row_scales + (row - tap)) * inv_in_residual_scale;
        xv = __half2float(__float2half_rn(xv * rs));
      }
      const float bv = __half2float(
          __ldg(base + static_cast<int64_t>(tap) * hidden_size + col));
      const float dv = __half2float(
          __ldg(delta_row + static_cast<int64_t>(tap) * num_groups + grp));
      acc = fmaf(bv + dv, xv, acc);
    }
  }
  if (output_scale != 1.0f) {
    acc = __half2float(__float2half_rn(acc)) * output_scale;
  }
  out[static_cast<int64_t>(row) * hidden_size + col] = __float2half_rn(acc);
}

// Single-pass 128-bit vectorized BF16-RNE RMSNorm with FP32 residual for H=2048
// (keeps 8 floats in registers -> zero Pass-2 residual/x HBM re-read!).
__global__
__launch_bounds__(256, 4) void qwen4_dflash2_rmsnorm_f32_res_h2048_kernel(
    const __half* __restrict__ x, float* __restrict__ residual_f32,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t num_tokens, float eps, float residual_scale, bool has_residual) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t c8 = tid * 8;
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const __half* x_row = x + static_cast<int64_t>(row) * 2048 + c8;
  float* r_row = (residual_f32 != nullptr)
                     ? (residual_f32 + static_cast<int64_t>(row) * 2048 + c8)
                     : nullptr;
  __half* o_row = out + static_cast<int64_t>(row) * 2048 + c8;

  const uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(x_row));
  const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight + c8));
  float v0, v1, v2, v3, v4, v5, v6, v7;
  unpack_u4_to_f32x8(x_u4, v0, v1, v2, v3, v4, v5, v6, v7);

  if (r_row != nullptr) {
    if (has_residual) {
      const float4 r0 = *reinterpret_cast<const float4*>(r_row);
      const float4 r1 = *reinterpret_cast<const float4*>(r_row + 4);
      v0 = round_f32_to_bf16_rne(fmaf(v0, residual_scale, r0.x));
      v1 = round_f32_to_bf16_rne(fmaf(v1, residual_scale, r0.y));
      v2 = round_f32_to_bf16_rne(fmaf(v2, residual_scale, r0.z));
      v3 = round_f32_to_bf16_rne(fmaf(v3, residual_scale, r0.w));
      v4 = round_f32_to_bf16_rne(fmaf(v4, residual_scale, r1.x));
      v5 = round_f32_to_bf16_rne(fmaf(v5, residual_scale, r1.y));
      v6 = round_f32_to_bf16_rne(fmaf(v6, residual_scale, r1.z));
      v7 = round_f32_to_bf16_rne(fmaf(v7, residual_scale, r1.w));
    }
    *reinterpret_cast<float4*>(r_row) = make_float4(v0, v1, v2, v3);
    *reinterpret_cast<float4*>(r_row + 4) = make_float4(v4, v5, v6, v7);
  }

  float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))) +
             fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)));
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    s_warp[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) {
      s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_u4_to_f32x8(w_u4, w0, w1, w2, w3, w4, w5, w6, w7);
  const float y0 =
      round_f32_to_bf16_rne(v0 * inv_rms * round_f32_to_bf16_rne(w0));
  const float y1 =
      round_f32_to_bf16_rne(v1 * inv_rms * round_f32_to_bf16_rne(w1));
  const float y2 =
      round_f32_to_bf16_rne(v2 * inv_rms * round_f32_to_bf16_rne(w2));
  const float y3 =
      round_f32_to_bf16_rne(v3 * inv_rms * round_f32_to_bf16_rne(w3));
  const float y4 =
      round_f32_to_bf16_rne(v4 * inv_rms * round_f32_to_bf16_rne(w4));
  const float y5 =
      round_f32_to_bf16_rne(v5 * inv_rms * round_f32_to_bf16_rne(w5));
  const float y6 =
      round_f32_to_bf16_rne(v6 * inv_rms * round_f32_to_bf16_rne(w6));
  const float y7 =
      round_f32_to_bf16_rne(v7 * inv_rms * round_f32_to_bf16_rne(w7));
  *reinterpret_cast<uint4*>(o_row) =
      pack_f32x8_to_u4(y0, y1, y2, y3, y4, y5, y6, y7);
}

// Range-preserving BF16-RNE RMSNorm with FP32 residual stream (matches
// dflash_sm70.py).
__global__ __launch_bounds__(256, 4) void qwen4_dflash2_rmsnorm_f32_res_kernel(
    const __half* __restrict__ x, float* __restrict__ residual_f32,
    const __half* __restrict__ weight, __half* __restrict__ out,
    int32_t num_tokens, int32_t hidden_size, float eps, float residual_scale,
    bool has_residual) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const __half* x_row = x + static_cast<int64_t>(row) * hidden_size;
  float* r_row = (residual_f32 != nullptr)
                     ? (residual_f32 + static_cast<int64_t>(row) * hidden_size)
                     : nullptr;
  __half* o_row = out + static_cast<int64_t>(row) * hidden_size;

  float sq = 0.0f;
  for (int32_t c = tid; c < hidden_size; c += 256) {
    float v = __half2float(__ldg(x_row + c));
    if (has_residual && r_row != nullptr) {
      v = round_f32_to_bf16_rne(fmaf(v, residual_scale, r_row[c]));
      r_row[c] = v;
    } else if (r_row != nullptr) {
      r_row[c] = v;
    }
    sq = fmaf(v, v, sq);
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    s_warp[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) {
      s_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int32_t c = tid; c < hidden_size; c += 256) {
    const float v =
        (r_row != nullptr) ? r_row[c] : __half2float(__ldg(x_row + c));
    const float w = round_f32_to_bf16_rne(__half2float(__ldg(weight + c)));
    const float y = round_f32_to_bf16_rne(v * inv_rms * w);
    o_row[c] = __float2half_rn(y);
  }
}

// Compact dedicated vec8 BF16-RNE SwiGLU + IEEE-754 pow2 row-scale fast path
// (fits inside Volta 12 KB L1I: ~5.6 KB SASS vs 33 KB monolithic fallback).
__global__
__launch_bounds__(256, 4) void qwen4_dflash2_silu_mul_vec8_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31, warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_scale;

  const int32_t c8 = tid * 8;
  float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
  float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
  float local_max = 0.0f;
  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  if (c8 < n_cols) {
    const uint4 g_u4 = __ldg(reinterpret_cast<const uint4*>(g_row + c8));
    const uint4 u_u4 =
        __ldg(reinterpret_cast<const uint4*>(g_row + n_cols + c8));
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      const uint32_t gwp =
          (p == 0) ? g_u4.x : ((p == 1) ? g_u4.y : ((p == 2) ? g_u4.z : g_u4.w));
      const uint32_t uwp =
          (p == 0) ? u_u4.x : ((p == 1) ? u_u4.y : ((p == 2) ? u_u4.z : u_u4.w));
      const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gwp));
      const float2 uf = __half22float2(*reinterpret_cast<const half2*>(&uwp));
      const float gs0 = round_f32_to_bf16_rne(gf.x * gate_up_scale);
      const float us0 = round_f32_to_bf16_rne(uf.x * gate_up_scale);
      const float a0 =
          round_f32_to_bf16_rne(round_f32_to_bf16_rne(silu_f32(gs0)) * us0);
      const float gs1 = round_f32_to_bf16_rne(gf.y * gate_up_scale);
      const float us1 = round_f32_to_bf16_rne(uf.y * gate_up_scale);
      const float a1 =
          round_f32_to_bf16_rne(round_f32_to_bf16_rne(silu_f32(gs1)) * us1);
      if (p == 0) {
        y0 = a0; y1 = a1;
      } else if (p == 1) {
        y2 = a0; y3 = a1;
      } else if (p == 2) {
        y4 = a0; y5 = a1;
      } else {
        y6 = a0; y7 = a1;
      }
      local_max = fmaxf(local_max, fmaxf(fabsf(a0), fabsf(a1)));
    }
  }
#pragma unroll 1
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0) s_warp[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll 1
    for (int offset = 4; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    if (lane == 0) {
      const float ratio = fmaxf(mx * (1.0f / 32752.0f), 1.0f);
      const uint32_t pow2_bits =
          (__float_as_uint(ratio) + 0x007fffffu) & 0xff800000u;
      out_row_scales[row] = __uint_as_float(pow2_bits);
      s_inv_scale = __uint_as_float(0x7f000000u - pow2_bits);
    }
  }
  __syncthreads();
  if (c8 < n_cols) {
    const float inv_scale = s_inv_scale;
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * n_cols + c8) =
        pack_f32x8_to_u4(y0 * inv_scale, y1 * inv_scale, y2 * inv_scale,
                         y3 * inv_scale, y4 * inv_scale, y5 * inv_scale,
                         y6 * inv_scale, y7 * inv_scale);
  }
}

// General fallback BF16-RNE SwiGLU with per-row power-of-2 transport scale
// (handles unaligned buffers and n_cols > 2048).
__global__ __launch_bounds__(256, 4) void qwen4_dflash2_silu_mul_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_scale;

  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;
  __half* o_row = out + static_cast<int64_t>(row) * n_cols;

  if (n_cols <= 2048) {
    float y_reg[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      float y = 0.0f;
      if (c < n_cols) {
        const float g = round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) *
                                              gate_up_scale);
        const float u = round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) *
                                              gate_up_scale);
        const float act = round_f32_to_bf16_rne(silu_f32(g));
        y = round_f32_to_bf16_rne(act * u);
        local_max = fmaxf(local_max, fabsf(y));
      }
      y_reg[i] = y;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_max =
          fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    if (lane == 0) {
      s_warp[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
      float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
      }
      if (lane == 0) {
        const float ratio = fmaxf(mx / 32752.0f, 1.0f);
        const float rscale = exp2f(ceilf(log2f(ratio)));
        out_row_scales[row] = rscale;
        s_inv_scale = 1.0f / rscale;
      }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      if (c < n_cols) {
        o_row[c] = __float2half_rn(y_reg[i] * inv_scale);
      }
    }
    return;
  }

  float local_max = 0.0f;
  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    local_max = fmaxf(local_max, fabsf(y));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0) {
    s_warp[warp] = local_max;
  }
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    if (lane == 0) {
      const float ratio = fmaxf(mx / 32752.0f, 1.0f);
      const float rscale = exp2f(ceilf(log2f(ratio)));
      out_row_scales[row] = rscale;
      s_inv_scale = 1.0f / rscale;
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;

  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    o_row[c] = __float2half_rn(y * inv_scale);
  }
}

__global__ __launch_bounds__(64, 8) void dflash2_scatter_draft_tokens_kernel(
    const int32_t* __restrict__ draft_ids, int32_t* __restrict__ ver_tokens,
    int32_t num_seqs, int32_t k) {
  const int32_t idx =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t total = num_seqs * k;
  if (idx >= total) return;
  const int32_t seq = idx / k;
  const int32_t j = idx - seq * k;
  ver_tokens[seq * (k + 1) + 1 + j] = __ldg(draft_ids + idx);
}

__global__ __launch_bounds__(256, 4) void qwen4_dflash2_scale_rows_fp16_kernel(
    __half* __restrict__ x_inout, const float* __restrict__ row_scales,
    int32_t num_tokens, int32_t hidden_size, float inv_residual_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const float sc = __ldg(row_scales + row) * inv_residual_scale;
  const int64_t idx = static_cast<int64_t>(row) * hidden_size + col;
  x_inout[idx] = __float2half_rn(__half2float(x_inout[idx]) * sc);
}

__global__ __launch_bounds__(64, 8) void hc_stream_mean_4_vec8_fp16_kernel(
    const __half* __restrict__ hyper_in, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hidden_size) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col8 = (static_cast<int32_t>(blockIdx.y) * 64 + threadIdx.x) * 8;
  if (row >= num_tokens || col8 >= hidden_size) {
    return;
  }
  const __half* base = hyper_in + static_cast<int64_t>(row) * 4 * hidden_size + col8;
  const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(base));
  const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(base + hidden_size));
  const uint4 u2 = __ldg(reinterpret_cast<const uint4*>(base + 2 * hidden_size));
  const uint4 u3 = __ldg(reinterpret_cast<const uint4*>(base + 3 * hidden_size));
  float a0, a1, a2, a3, a4, a5, a6, a7;
  float b0, b1, b2, b3, b4, b5, b6, b7;
  unpack_u4_to_f32x8(u0, a0, a1, a2, a3, a4, a5, a6, a7);
  unpack_u4_to_f32x8(u1, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 += b0; a1 += b1; a2 += b2; a3 += b3;
  a4 += b4; a5 += b5; a6 += b6; a7 += b7;
  unpack_u4_to_f32x8(u2, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 += b0; a1 += b1; a2 += b2; a3 += b3;
  a4 += b4; a5 += b5; a6 += b6; a7 += b7;
  unpack_u4_to_f32x8(u3, b0, b1, b2, b3, b4, b5, b6, b7);
  a0 = (a0 + b0) * 0.25f; a1 = (a1 + b1) * 0.25f;
  a2 = (a2 + b2) * 0.25f; a3 = (a3 + b3) * 0.25f;
  a4 = (a4 + b4) * 0.25f; a5 = (a5 + b5) * 0.25f;
  a6 = (a6 + b6) * 0.25f; a7 = (a7 + b7) * 0.25f;
  *reinterpret_cast<uint4*>(out_fp16 + static_cast<int64_t>(row) * hidden_size + col8) =
      pack_f32x8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
}

__global__ __launch_bounds__(256, 4) void hc_stream_mean_generic_fp16_kernel(
    const __half* __restrict__ hyper_in, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size,
    float inv_hc_count) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (row >= num_tokens || col >= hidden_size) {
    return;
  }
  const __half* base =
      hyper_in + static_cast<int64_t>(row) * hc_count * hidden_size + col;
  float acc = 0.0f;
  for (int32_t s = 0; s < hc_count; ++s) {
    acc += __half2float(__ldg(base + static_cast<int64_t>(s) * hidden_size));
  }
  out_fp16[static_cast<int64_t>(row) * hidden_size + col] =
      __float2half_rn(acc * inv_hc_count);
}


}  // namespace

extern "C" {

OnecatStatus onecat_spec_grouped_conv_fp16(
    const OnecatSpecGroupedConvDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_grouped_conv_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t block_size = desc->block_size;
  const int32_t num_groups = desc->num_groups;
  const int32_t group_size = desc->group_size;
  const int32_t taps = desc->taps;
  if (num_tokens < 0 || hidden_size <= 0 || block_size <= 0 ||
      num_groups <= 0 || group_size <= 0 || taps <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_grouped_conv_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->x == nullptr || desc->delta_full == nullptr ||
      desc->base == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_grouped_conv_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_grouped_conv_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float inv_in_res_scale =
      (desc->in_residual_scale > 0.0f) ? (1.0f / desc->in_residual_scale) : 1.0f;
  if (taps == 2 && group_size == 16 && (hidden_size & 7) == 0 &&
      hidden_size == num_groups * 16 &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->base) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out) & 15u) == 0u)) {
    const dim3 grid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(ceil_div<int32_t>(hidden_size >> 3, 64)));
    qwen4_dflash2_grouped_conv_vec8_kernel<<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(desc->x),
        static_cast<const __half*>(desc->delta_full),
        static_cast<const __half*>(desc->base), static_cast<__half*>(desc->out),
        desc->in_row_scales, num_tokens, hidden_size, block_size, num_groups,
        desc->delta_row_stride, desc->delta_side_offset, desc->output_scale,
        inv_in_res_scale);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_grouped_conv_fp16(vec8)");
  }
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  qwen4_dflash2_grouped_conv_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->x),
      static_cast<const __half*>(desc->delta_full),
      static_cast<const __half*>(desc->base), static_cast<__half*>(desc->out),
      desc->in_row_scales, num_tokens, hidden_size, block_size, num_groups,
      group_size, taps, desc->delta_row_stride, desc->delta_side_offset,
      desc->output_scale, inv_in_res_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_grouped_conv_fp16");
}

OnecatStatus onecat_spec_rmsnorm_f32_res(const OnecatSpecRmsNormResDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_rmsnorm_f32_res: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_rmsnorm_f32_res: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->x == nullptr || desc->weight == nullptr || desc->out == nullptr) {
    onecat::detail::set_last_error("onecat_spec_rmsnorm_f32_res: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_rmsnorm_f32_res");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (hidden_size == 2048 &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out) & 15u) == 0u) &&
      (desc->residual_f32 == nullptr ||
       ((reinterpret_cast<uintptr_t>(desc->residual_f32) & 15u) == 0u))) {
    qwen4_dflash2_rmsnorm_f32_res_h2048_kernel<<<
        static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->x),
        static_cast<float*>(desc->residual_f32),
        static_cast<const __half*>(desc->weight),
        static_cast<__half*>(desc->out), num_tokens, desc->eps,
        desc->residual_scale, desc->has_residual);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_rmsnorm_f32_res(h2048)");
  }
  qwen4_dflash2_rmsnorm_f32_res_kernel<<<static_cast<unsigned int>(num_tokens),
                                         256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->x),
      static_cast<float*>(desc->residual_f32),
      static_cast<const __half*>(desc->weight), static_cast<__half*>(desc->out),
      num_tokens, hidden_size, desc->eps, desc->residual_scale,
      desc->has_residual);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_rmsnorm_f32_res");
}

OnecatStatus onecat_spec_silu_mul_sm70(const void* gate_up, void* out,
                                       void* out_row_scales, int32_t num_tokens,
                                       int32_t n_cols, float gate_up_scale,
                                       OnecatStream stream) {
  if (num_tokens < 0 || n_cols <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_silu_mul_sm70: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (gate_up == nullptr || out == nullptr || out_row_scales == nullptr) {
    onecat::detail::set_last_error("onecat_spec_silu_mul_sm70: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_silu_mul_sm70");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (n_cols <= 2048 && (n_cols & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
    qwen4_dflash2_silu_mul_vec8_sm70_kernel<<<
        static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
        static_cast<const __half*>(gate_up), static_cast<__half*>(out),
        static_cast<float*>(out_row_scales), num_tokens, n_cols, gate_up_scale);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_silu_mul_sm70(vec8)");
  }
  qwen4_dflash2_silu_mul_sm70_kernel<<<static_cast<unsigned int>(num_tokens),
                                       256, 0, cu_stream>>>(
      static_cast<const __half*>(gate_up), static_cast<__half*>(out),
      static_cast<float*>(out_row_scales), num_tokens, n_cols, gate_up_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_silu_mul_sm70");
}

OnecatStatus onecat_spec_scale_rows_fp16(void* x_inout, const void* row_scales,
                                         int32_t num_tokens,
                                         int32_t hidden_size,
                                         float residual_scale,
                                         OnecatStream stream) {
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_scale_rows_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (x_inout == nullptr || row_scales == nullptr) {
    onecat::detail::set_last_error("onecat_spec_scale_rows_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_scale_rows_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float inv_res_scale =
      (residual_scale > 0.0f) ? (1.0f / residual_scale) : 1.0f;
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  qwen4_dflash2_scale_rows_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<__half*>(x_inout), static_cast<const float*>(row_scales),
      num_tokens, hidden_size, inv_res_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_scale_rows_fp16");
}

OnecatStatus onecat_spec_scatter_draft_tokens(const int32_t* draft_ids,
                                              int32_t* ver_tokens,
                                              int32_t num_seqs, int32_t k,
                                              OnecatStream stream) {
  if (num_seqs <= 0 || k <= 0) return ONECAT_OK;
  if (draft_ids == nullptr || ver_tokens == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_scatter_draft_tokens: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_scatter_draft_tokens");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total = num_seqs * k;
  const unsigned int blocks = static_cast<unsigned int>((total + 63) / 64);
  dflash2_scatter_draft_tokens_kernel<<<blocks, 64u, 0, cu_stream>>>(
      draft_ids, ver_tokens, num_seqs, k);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_scatter_draft_tokens");
}

OnecatStatus onecat_hc_stream_mean_fp16(const void* hyper_in, void* out_fp16,
                                        int32_t num_tokens, int32_t hc_count,
                                        int32_t hidden_size,
                                        OnecatStream stream) {
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_stream_mean_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (hyper_in == nullptr || out_fp16 == nullptr) {
    onecat::detail::set_last_error("onecat_hc_stream_mean_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_stream_mean_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (hc_count == 4 && (hidden_size & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(hyper_in) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u)) {
    const dim3 grid(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>(ceil_div<int32_t>(hidden_size >> 3, 64)));
    hc_stream_mean_4_vec8_fp16_kernel<<<grid, 64, 0, cu_stream>>>(
        static_cast<const __half*>(hyper_in), static_cast<__half*>(out_fp16),
        num_tokens, hidden_size);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_stream_mean_fp16(vec8)");
  }
  const dim3 grid(
      static_cast<unsigned int>(num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(hidden_size, 256)));
  hc_stream_mean_generic_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(hyper_in), static_cast<__half*>(out_fp16),
      num_tokens, hc_count, hidden_size, 1.0f / static_cast<float>(hc_count));
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_stream_mean_fp16");
}

}  // extern "C"
