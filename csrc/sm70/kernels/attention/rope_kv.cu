// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: FP64 RoPE Cache (#1800) + Fused
// QK-Norm/RoPE/KV-Write. STRICT HYGIENE: Zero Torch / ATen / c10 / Python
// headers. Zero env-var lookups. Zero local-memory stack spills (LOCAL == 0,
// STACK == 0) on SM70.

#include "../common/sm70_common.cuh"
#include "tq4_nc_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_max;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

// Pure-register FP64 exp(x) without libdevice stack/lmem usage.
// Accurate to ~1.5e-15 relative error across all RoPE frequency exponents.
__device__ __forceinline__ double exp_fp64_no_spill(double x) {
  constexpr double kLog2E = 1.44269504088896339e+00;
  constexpr double kLn2Hi = 6.93147180559945286e-01;
  constexpr double kLn2Lo = 2.31904681384629956e-17;

  const double kf = rint(x * kLog2E);
  if (kf < -1022.0) {
    return 0.0;
  }
  if (kf > 1023.0) {
    return 1.7976931348623157e+308;
  }
  double r = fma(-kf, kLn2Hi, x);
  r = fma(-kf, kLn2Lo, r);

  // Degree-13 Horner Taylor polynomial for exp(r) on |r| <= ln(2)/2.
  double p = 1.0 / 6227020800.0;
  p = fma(p, r, 1.0 / 479001600.0);
  p = fma(p, r, 1.0 / 39916800.0);
  p = fma(p, r, 1.0 / 3628800.0);
  p = fma(p, r, 1.0 / 362880.0);
  p = fma(p, r, 1.0 / 40320.0);
  p = fma(p, r, 1.0 / 5040.0);
  p = fma(p, r, 1.0 / 720.0);
  p = fma(p, r, 1.0 / 120.0);
  p = fma(p, r, 1.0 / 24.0);
  p = fma(p, r, 1.0 / 6.0);
  p = fma(p, r, 0.5);
  p = fma(p, r, 1.0);
  p = fma(p, r, 1.0);

  const int64_t ki = static_cast<int64_t>(kf);
  const double scale = __longlong_as_double((1023LL + ki) << 52);
  return p * scale;
}

// Pure-register FP64 sincos(angle) using 3-part DFMA Cody-Waite reduction.
// Eliminates 1M-context RoPE drift (#1800) with <= 1.1e-16 max error up to
// pos = 10,000,000 and strictly zero libdevice local/stack memory usage.
__device__ __forceinline__ void sincos_fp64_no_spill(double angle,
                                                     double* out_sin,
                                                     double* out_cos) {
  constexpr double kInvPiOver2 = 6.36619772367581382e-01;
  constexpr double kPiOver2Hi = 1.57079632679489656e+00;
  constexpr double kPiOver2Mid = 6.12323399573676604e-17;
  constexpr double kPiOver2Lo = -1.49738490485916983e-33;

  const double kf = rint(angle * kInvPiOver2);
  double r = fma(-kf, kPiOver2Hi, angle);
  r = fma(-kf, kPiOver2Mid, r);
  r = fma(-kf, kPiOver2Lo, r);

  const double r2 = r * r;

  // Cosine polynomial on [-pi/4, pi/4] up to r^16 (truncation < 2e-18).
  double c = 1.0 / 20922789888000.0;
  c = fma(c, r2, -1.0 / 87178291200.0);
  c = fma(c, r2, 1.0 / 479001600.0);
  c = fma(c, r2, -1.0 / 3628800.0);
  c = fma(c, r2, 1.0 / 40320.0);
  c = fma(c, r2, -1.0 / 720.0);
  c = fma(c, r2, 1.0 / 24.0);
  c = fma(c, r2, -0.5);
  c = fma(c, r2, 1.0);

  // Sine polynomial on [-pi/4, pi/4] up to r^17 (truncation < 8e-20).
  double s = 1.0 / 355687428096000.0;
  s = fma(s, r2, -1.0 / 1307674368000.0);
  s = fma(s, r2, 1.0 / 6227020800.0);
  s = fma(s, r2, -1.0 / 39916800.0);
  s = fma(s, r2, 1.0 / 362880.0);
  s = fma(s, r2, -1.0 / 5040.0);
  s = fma(s, r2, 1.0 / 120.0);
  s = fma(s, r2, -1.0 / 6.0);
  s = fma(s, r2, 1.0);
  s *= r;

  const int64_t q = static_cast<int64_t>(kf) & 3LL;
  double cs = c;
  double sn = s;
  if (q == 1LL) {
    cs = -s;
    sn = c;
  } else if (q == 2LL) {
    cs = -c;
    sn = -s;
  } else if (q == 3LL) {
    cs = s;
    sn = -c;
  }
  *out_cos = cs;
  *out_sin = sn;
}

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
// Exact match with vllm/models/deepseek_v4/common/ops/fp8_software.py.
__device__ __forceinline__ uint8_t fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) {
    return 0u;
  }
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// Kernel 1: FP64 RoPE Cos/Sin Cache Initialization (#1800)
// ============================================================================

__global__ __launch_bounds__(256, 2) void rope_init_fp64_cache_kernel(
    float* __restrict__ cache, int32_t max_position, int32_t rotary_dim,
    double neg_log_theta_over_dim, double yarn_factor, double yarn_low,
    double yarn_inv_span, double mscale) {
  const int32_t half_dim = rotary_dim >> 1;
  const int64_t total = static_cast<int64_t>(max_position) * half_dim;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t pos = static_cast<int32_t>(idx / half_dim);
    const int32_t i =
        static_cast<int32_t>(idx - static_cast<int64_t>(pos) * half_dim);

    double inv_freq =
        exp_fp64_no_spill(neg_log_theta_over_dim * static_cast<double>(2 * i));
    if (yarn_factor > 1.0) {
      double ramp = (static_cast<double>(i) - yarn_low) * yarn_inv_span;
      ramp = (ramp < 0.0) ? 0.0 : ((ramp > 1.0) ? 1.0 : ramp);
      const double extrap_mask = 1.0 - ramp;
      inv_freq = (inv_freq / yarn_factor) * (1.0 - extrap_mask) +
                 inv_freq * extrap_mask;
    }

    const double angle = static_cast<double>(pos) * inv_freq;
    double s = 0.0;
    double c = 1.0;
    sincos_fp64_no_spill(angle, &s, &c);

    const int64_t row_off = static_cast<int64_t>(pos) * rotary_dim;
    cache[row_off + i] = static_cast<float>(c * mscale);
    cache[row_off + half_dim + i] = static_cast<float>(s * mscale);
  }
}

// ============================================================================
// Kernel 2: Fused QK-RMSNorm + Partial/Full RoPE + Paged KV Write
// (FP16/INT8/FP8)
// ============================================================================

template <OnecatKvCodec kCodec, int kBlockThreads>
__device__ __forceinline__ void write_kv_slot_from_smem(
    float* __restrict__ s_buf, float* __restrict__ s_warp,
    const __half* __restrict__ v_src, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t slot, int32_t block_size,
    int32_t num_kv_heads, int32_t head_idx, int32_t head_dim, int32_t tid) {
  constexpr int kWarps = kBlockThreads / 32;
  const int32_t block_idx = slot / block_size;
  const int32_t block_off = slot - block_idx * block_size;
  const int64_t slot_head_idx =
      (static_cast<int64_t>(block_idx) * block_size + block_off) *
          num_kv_heads +
      head_idx;
  const int64_t kv_base = slot_head_idx * head_dim;

  if constexpr (kCodec == ONECAT_KV_FP16) {
    auto* k_dst = static_cast<__half*>(k_cache) + kv_base;
    auto* v_dst = static_cast<__half*>(v_cache) + kv_base;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      k_dst[d] = __float2half_rn(s_buf[d]);
      v_dst[d] = v_src[d];
    }
  } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    auto* k_dst = static_cast<int8_t*>(k_cache) + kv_base;
    auto* v_dst = static_cast<int8_t*>(v_cache) + kv_base;

    float k_amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      k_amax = fmaxf(k_amax, fabsf(s_buf[d]));
    }
    k_amax = block_reduce_max<kWarps>(k_amax, s_warp);
    const float k_scale = fmaxf(k_amax * (1.0f / 127.0f), 1e-6f);
    const float k_inv = 1.0f / k_scale;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      float qv = rintf(s_buf[d] * k_inv);
      qv = fminf(fmaxf(qv, -127.0f), 127.0f);
      k_dst[d] = static_cast<int8_t>(static_cast<int32_t>(qv));
    }
    if (tid == 0) {
      k_scales[slot_head_idx] = k_scale;
    }
    __syncthreads();

    float v_amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      const float vv = __half2float(v_src[d]);
      s_buf[d] = vv;
      v_amax = fmaxf(v_amax, fabsf(vv));
    }
    v_amax = block_reduce_max<kWarps>(v_amax, s_warp);
    const float v_scale = fmaxf(v_amax * (1.0f / 127.0f), 1e-6f);
    const float v_inv = 1.0f / v_scale;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      float qv = rintf(s_buf[d] * v_inv);
      qv = fminf(fmaxf(qv, -127.0f), 127.0f);
      v_dst[d] = static_cast<int8_t>(static_cast<int32_t>(qv));
    }
    if (tid == 0) {
      v_scales[slot_head_idx] = v_scale;
    }
  } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
    auto* k_dst = static_cast<uint8_t*>(k_cache) + kv_base;
    auto* v_dst = static_cast<uint8_t*>(v_cache) + kv_base;

    float k_amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      k_amax = fmaxf(k_amax, fabsf(s_buf[d]));
    }
    k_amax = block_reduce_max<kWarps>(k_amax, s_warp);
    const float k_scale = fmaxf(k_amax * (1.0f / 448.0f), 1e-6f);
    const float k_inv = 1.0f / k_scale;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      k_dst[d] = fp32_to_fp8_e4m3fn(s_buf[d] * k_inv);
    }
    if (tid == 0) {
      k_scales[slot_head_idx] = k_scale;
    }
    __syncthreads();

    float v_amax = 0.0f;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      const float vv = __half2float(v_src[d]);
      s_buf[d] = vv;
      v_amax = fmaxf(v_amax, fabsf(vv));
    }
    v_amax = block_reduce_max<kWarps>(v_amax, s_warp);
    const float v_scale = fmaxf(v_amax * (1.0f / 448.0f), 1e-6f);
    const float v_inv = 1.0f / v_scale;
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      v_dst[d] = fp32_to_fp8_e4m3fn(s_buf[d] * v_inv);
    }
    if (tid == 0) {
      v_scales[slot_head_idx] = v_scale;
    }
  } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    const int32_t num_g = head_dim >> 3;
    auto write_tq4_vec = [&](void* dst_base, float* sc_dst) {
      float norm_sq = 0.0f;
      for (int32_t g = tid; g < num_g; g += kBlockThreads) {
        float x0 = s_buf[g * 8 + 0], x1 = s_buf[g * 8 + 1];
        float x2 = s_buf[g * 8 + 2], x3 = s_buf[g * 8 + 3];
        float x4 = s_buf[g * 8 + 4], x5 = s_buf[g * 8 + 5];
        float x6 = s_buf[g * 8 + 6], x7 = s_buf[g * 8 + 7];
        onecat::tq4::h8_reg_norm(x0, x1, x2, x3, x4, x5, x6, x7);
        s_buf[g * 8 + 0] = x0;
        s_buf[g * 8 + 1] = x1;
        s_buf[g * 8 + 2] = x2;
        s_buf[g * 8 + 3] = x3;
        s_buf[g * 8 + 4] = x4;
        s_buf[g * 8 + 5] = x5;
        s_buf[g * 8 + 6] = x6;
        s_buf[g * 8 + 7] = x7;
        norm_sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 +
                   x6 * x6 + x7 * x7;
      }
      norm_sq = block_reduce_sum<kWarps>(norm_sq, s_warp);
      const float inv_rms = rsqrtf(
          fmaxf(norm_sq / static_cast<float>(head_dim), 1e-12f));
      float q_norm_sq = 0.0f;
      auto* dst32 = static_cast<uint32_t*>(dst_base) + (kv_base >> 3);
      for (int32_t g = tid; g < num_g; g += kBlockThreads) {
        uint32_t packed = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint8_t c =
              onecat::tq4::quantize_scalar(s_buf[g * 8 + i] * inv_rms);
          const float cv = onecat::tq4::centroid(c);
          q_norm_sq += cv * cv;
          packed |= (static_cast<uint32_t>(c) << (i * 4));
        }
        dst32[g] = packed;
      }
      q_norm_sq = block_reduce_sum<kWarps>(q_norm_sq, s_warp);
      if (tid == 0) {
        sc_dst[slot_head_idx] =
            (norm_sq > 1e-12f)
                ? sqrtf(norm_sq / fmaxf(q_norm_sq, 1e-12f))
                : 0.0f;
      }
    };
    write_tq4_vec(k_cache, k_scales);
    __syncthreads();
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      s_buf[d] = __half2float(v_src[d]);
    }
    __syncthreads();
    write_tq4_vec(v_cache, v_scales);
  }
}

template <OnecatKvCodec kCodec, int kBlockThreads>
__global__
__launch_bounds__(kBlockThreads, 2) void qk_norm_rope_kv_write_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, int32_t block_size, float rms_eps,
    bool gemma_norm, bool neox_style) {
  constexpr int kWarps = kBlockThreads / 32;
  extern __shared__ float s_buf[];  // [head_dim]
  __shared__ float s_warp[kWarps];

  const int32_t head_global = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const bool is_q = head_global < num_q_heads;
  const int32_t head_idx = is_q ? head_global : (head_global - num_q_heads);

  __half* target =
      is_q ? (q +
              (static_cast<int64_t>(tok) * num_q_heads + head_idx) * head_dim)
           : (k +
              (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * head_dim);
  const __half* norm_w = is_q ? q_norm_w : k_norm_w;

  // 1. Load head vector to shared memory in FP32 and accumulate sum-of-squares.
  float sq_sum = 0.0f;
  for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
    const float val = __half2float(target[d]);
    s_buf[d] = val;
    sq_sum = fmaf(val, val, sq_sum);
  }

  // 2. Optional exact FP32 RMSNorm (standard w or Gemma 1.0f + w).
  if (norm_w != nullptr) {
    const float total_sq = block_reduce_sum<kWarps>(sq_sum, s_warp);
    const float rstd =
        rsqrtf(total_sq / static_cast<float>(head_dim) + rms_eps);
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      float w = __half2float(norm_w[d]);
      if (gemma_norm) {
        w += 1.0f;
      }
      s_buf[d] = s_buf[d] * rstd * w;
    }
  }
  __syncthreads();

  // 3. Optional RoPE on [0 .. rotary_dim), leaving [rotary_dim .. head_dim)
  // intact.
  if (rotary_dim > 0 && cos_sin_cache != nullptr && positions != nullptr) {
    const int32_t half_rot = rotary_dim >> 1;
    const int32_t pos = positions[tok];
    const float* cos_ptr =
        cos_sin_cache + static_cast<int64_t>(pos) * rotary_dim;
    const float* sin_ptr = cos_ptr + half_rot;

    for (int32_t i = tid; i < half_rot; i += kBlockThreads) {
      const float c = cos_ptr[i];
      const float s = sin_ptr[i];
      if (neox_style) {
        const float x1 = s_buf[i];
        const float x2 = s_buf[i + half_rot];
        s_buf[i] = fmaf(x1, c, -x2 * s);
        s_buf[i + half_rot] = fmaf(x2, c, x1 * s);
      } else {
        const int32_t idx0 = i << 1;
        const float x1 = s_buf[idx0];
        const float x2 = s_buf[idx0 + 1];
        s_buf[idx0] = fmaf(x1, c, -x2 * s);
        s_buf[idx0 + 1] = fmaf(x2, c, x1 * s);
      }
    }
    __syncthreads();
  }

  // 4. Write normalized + rotated Q/K back in-place as FP16.
  for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
    target[d] = __float2half_rn(s_buf[d]);
  }

  // 5. If this is a KV head and slot >= 0, write K and V into paged cache.
  if (is_q || slot_mapping == nullptr || k_cache == nullptr ||
      v_cache == nullptr || v == nullptr) {
    return;
  }

  const int32_t slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  const __half* v_src =
      v + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * head_dim;
  write_kv_slot_from_smem<kCodec, kBlockThreads>(
      s_buf, s_warp, v_src, k_cache, v_cache, k_scales, v_scales, slot,
      block_size, num_kv_heads, head_idx, head_dim, tid);
}

// ============================================================================
// Kernel 3: Fused QK-RMSNorm + 3D M-RoPE ([T, H, W]) + Paged KV Write
// Supports contiguous [T..T, H..H, W..W] & interleaved [T,H,W,...] layouts,
// optional cos_sin_cache or exact FP64 no-spill sincos, and FP16/INT8/FP8 KV.
// ============================================================================

template <OnecatKvCodec kCodec, int kBlockThreads, bool kUseCache>
__global__
__launch_bounds__(kBlockThreads, 2) void qk_norm_mrope_kv_write_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ mrope_positions,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t sec_t, int32_t sec_h, int32_t sec_w,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t rotary_dim, int32_t qkv_stride, int32_t kv_block_size, float eps,
    double neg_log_theta_over_dim, bool gemma_norm, bool neox_style,
    bool interleaved_mrope) {
  constexpr int kWarps = kBlockThreads / 32;
  extern __shared__ float s_buf[];  // [head_dim]
  __shared__ float s_warp[kWarps];

  const int32_t head_global = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const bool is_q = head_global < num_q_heads;
  const int32_t head_idx = is_q ? head_global : (head_global - num_q_heads);

  const int64_t q_row_stride =
      (qkv_stride > 0) ? static_cast<int64_t>(qkv_stride)
                       : static_cast<int64_t>(num_q_heads) * head_dim;
  const int64_t kv_row_stride =
      (qkv_stride > 0) ? static_cast<int64_t>(qkv_stride)
                       : static_cast<int64_t>(num_kv_heads) * head_dim;

  __half* target =
      is_q ? (q + static_cast<int64_t>(tok) * q_row_stride +
              static_cast<int64_t>(head_idx) * head_dim)
           : (k + static_cast<int64_t>(tok) * kv_row_stride +
              static_cast<int64_t>(head_idx) * head_dim);
  const __half* norm_w = is_q ? q_norm_w : k_norm_w;

  // 1. Load head vector to shared memory in FP32 and accumulate sum-of-squares.
  float sq_sum = 0.0f;
  for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
    const float val = __half2float(target[d]);
    s_buf[d] = val;
    sq_sum = fmaf(val, val, sq_sum);
  }

  // 2. Optional exact FP32 RMSNorm (standard w or Gemma 1.0f + w).
  if (norm_w != nullptr) {
    const float total_sq = block_reduce_sum<kWarps>(sq_sum, s_warp);
    const float rstd = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
      float w = __half2float(norm_w[d]);
      if (gemma_norm) {
        w += 1.0f;
      }
      s_buf[d] = s_buf[d] * rstd * w;
    }
  }
  __syncthreads();

  // 3. 3D M-RoPE on [0 .. rotary_dim), leaving [rotary_dim .. head_dim) intact.
  if (rotary_dim > 0 && mrope_positions != nullptr) {
    const int32_t half_rot = rotary_dim >> 1;
    const int64_t pos_base = static_cast<int64_t>(tok) * 3;
    const int32_t pos_t = mrope_positions[pos_base + 0];
    const int32_t pos_h = mrope_positions[pos_base + 1];
    const int32_t pos_w = mrope_positions[pos_base + 2];
    const int32_t sec_th = sec_t + sec_h;
    const int32_t lim_h = sec_h * 3;
    const int32_t lim_w = sec_w * 3;

    for (int32_t i = tid; i < half_rot; i += kBlockThreads) {
      int32_t pos = pos_t;
      if (interleaved_mrope) {
        const int32_t rem = i % 3;
        if (rem == 1 && i < lim_h) {
          pos = pos_h;
        } else if (rem == 2 && i < lim_w) {
          pos = pos_w;
        }
      } else {
        if (i >= sec_th) {
          pos = pos_w;
        } else if (i >= sec_t) {
          pos = pos_h;
        }
      }

      float c = 1.0f;
      float s = 0.0f;
      if constexpr (kUseCache) {
        const int64_t row_off = static_cast<int64_t>(pos) * rotary_dim;
        c = cos_sin_cache[row_off + i];
        s = cos_sin_cache[row_off + half_rot + i];
      } else {
        const double inv_freq = exp_fp64_no_spill(
            neg_log_theta_over_dim * static_cast<double>(2 * i));
        const double angle = static_cast<double>(pos) * inv_freq;
        double sd = 0.0;
        double cd = 1.0;
        sincos_fp64_no_spill(angle, &sd, &cd);
        c = static_cast<float>(cd);
        s = static_cast<float>(sd);
      }

      if (neox_style) {
        const float x1 = s_buf[i];
        const float x2 = s_buf[i + half_rot];
        s_buf[i] = fmaf(x1, c, -x2 * s);
        s_buf[i + half_rot] = fmaf(x2, c, x1 * s);
      } else {
        const int32_t idx0 = i << 1;
        const float x1 = s_buf[idx0];
        const float x2 = s_buf[idx0 + 1];
        s_buf[idx0] = fmaf(x1, c, -x2 * s);
        s_buf[idx0 + 1] = fmaf(x2, c, x1 * s);
      }
    }
    __syncthreads();
  }

  // 4. Write normalized + rotated Q/K back in-place as FP16.
  for (int32_t d = tid; d < head_dim; d += kBlockThreads) {
    target[d] = __float2half_rn(s_buf[d]);
  }

  // 5. If this is a KV head and slot >= 0, write K and V into paged cache.
  if (is_q || slot_mapping == nullptr || k_cache == nullptr ||
      v_cache == nullptr || v == nullptr) {
    return;
  }

  const int32_t slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  const __half* v_src = v + static_cast<int64_t>(tok) * kv_row_stride +
                        static_cast<int64_t>(head_idx) * head_dim;
  write_kv_slot_from_smem<kCodec, kBlockThreads>(
      s_buf, s_warp, v_src, k_cache, v_cache, k_scales, v_scales, slot,
      kv_block_size, num_kv_heads, head_idx, head_dim, tid);
}

template <OnecatKvCodec kCodec, bool kUseCache>
OnecatStatus launch_qk_norm_mrope_kv_impl(const OnecatQkNormMropeKvDesc* desc,
                                          double neg_log_theta_over_dim,
                                          cudaStream_t cu_stream) {
  const int32_t total_heads = desc->num_q_heads + desc->num_kv_heads;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(total_heads));
  const size_t smem_bytes = static_cast<size_t>(desc->head_dim) * sizeof(float);

  if (desc->head_dim <= 128) {
    qk_norm_mrope_kv_write_kernel<kCodec, 128, kUseCache>
        <<<grid, 128, smem_bytes, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache),
            desc->mrope_positions, desc->slot_mapping, desc->k_cache,
            desc->v_cache, static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->mrope_section[0],
            desc->mrope_section[1], desc->mrope_section[2], desc->num_q_heads,
            desc->num_kv_heads, desc->head_dim, desc->rotary_dim,
            desc->qkv_stride, desc->kv_block_size, desc->eps,
            neg_log_theta_over_dim, desc->gemma_norm, desc->neox_style,
            desc->interleaved_mrope);
  } else {
    qk_norm_mrope_kv_write_kernel<kCodec, 256, kUseCache>
        <<<grid, 256, smem_bytes, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache),
            desc->mrope_positions, desc->slot_mapping, desc->k_cache,
            desc->v_cache, static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->mrope_section[0],
            desc->mrope_section[1], desc->mrope_section[2], desc->num_q_heads,
            desc->num_kv_heads, desc->head_dim, desc->rotary_dim,
            desc->qkv_stride, desc->kv_block_size, desc->eps,
            neg_log_theta_over_dim, desc->gemma_norm, desc->neox_style,
            desc->interleaved_mrope);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_qk_norm_mrope_kv_write");
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_qk_norm_mrope_kv(const OnecatQkNormMropeKvDesc* desc,
                                     double neg_log_theta_over_dim,
                                     cudaStream_t cu_stream) {
  if (desc->cos_sin_cache != nullptr) {
    return launch_qk_norm_mrope_kv_impl<kCodec, true>(
        desc, neg_log_theta_over_dim, cu_stream);
  }
  return launch_qk_norm_mrope_kv_impl<kCodec, false>(
      desc, neg_log_theta_over_dim, cu_stream);
}

// ============================================================================
// Kernel 2b: Zero-SMEM, Zero-Barrier 1-Warp/Head QK-Norm + RoPE + Parallel KV
// Fast path for head_dim in {128, 256} with vectorized uint4/uint2 loads &
// stores, __shfl_xor_sync NeoX rotation, and dedicated parallel V-writer warps.
// Strictly <= 128 regs (~48 regs), SHARED == 0, STACK == 0, LOCAL == 0.
// ============================================================================

template <OnecatKvCodec kCodec, int kHeadDim>
__global__ __launch_bounds__(32, 16) void qk_norm_rope_kv_write_warp_fast_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t rotary_dim, float rms_eps, bool gemma_norm, bool neox_style) {
  static_assert(kHeadDim == 256 || kHeadDim == 128);
  constexpr int kElems = kHeadDim / 32;  // 8 for D=256, 4 for D=128
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  auto write_kv_vec = [&](const float vals[kElems], void* cache, float* scales,
                          int32_t head_idx) {
    if (slot_mapping == nullptr || cache == nullptr) return;
    const int32_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;
    const int64_t slot_head_idx =
        static_cast<int64_t>(slot) * num_kv_heads + head_idx;
    const int64_t kv_base = slot_head_idx * kHeadDim;
    if constexpr (kCodec == ONECAT_KV_FP16) {
      auto* dst = static_cast<__half*>(cache) + kv_base + lane * kElems;
      if constexpr (kElems == 8) {
        const half2 h0 = __floats2half2_rn(vals[0], vals[1]);
        const half2 h1 = __floats2half2_rn(vals[2], vals[3]);
        const half2 h2 = __floats2half2_rn(vals[4], vals[5]);
        const half2 h3 = __floats2half2_rn(vals[6], vals[7]);
        *reinterpret_cast<uint4*>(dst) =
            make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1),
                       *reinterpret_cast<const uint32_t*>(&h2),
                       *reinterpret_cast<const uint32_t*>(&h3));
      } else {
        const half2 h0 = __floats2half2_rn(vals[0], vals[1]);
        const half2 h1 = __floats2half2_rn(vals[2], vals[3]);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1));
      }
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < kElems; ++i) amax = fmaxf(amax, fabsf(vals[i]));
      amax = warp_reduce_max(amax);
      const float sc = fmaxf(amax * (1.0f / 127.0f), 1e-6f);
      const float inv = 1.0f / sc;
      auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        const int32_t q0 =
            static_cast<int32_t>(fminf(fmaxf(rintf(a * inv), -127.0f), 127.0f));
        const int32_t q1 =
            static_cast<int32_t>(fminf(fmaxf(rintf(b * inv), -127.0f), 127.0f));
        const int32_t q2 =
            static_cast<int32_t>(fminf(fmaxf(rintf(c * inv), -127.0f), 127.0f));
        const int32_t q3 =
            static_cast<int32_t>(fminf(fmaxf(rintf(d * inv), -127.0f), 127.0f));
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
      };
      auto* dst = static_cast<uint8_t*>(cache) + kv_base + lane * kElems;
      if constexpr (kElems == 8) {
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(pack4(vals[0], vals[1], vals[2], vals[3]),
                       pack4(vals[4], vals[5], vals[6], vals[7]));
      } else {
        *reinterpret_cast<uint32_t*>(dst) =
            pack4(vals[0], vals[1], vals[2], vals[3]);
      }
      if (lane == 0) scales[slot_head_idx] = sc;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      if constexpr (kElems == 8) {
        float r0 = vals[0], r1 = vals[1], r2 = vals[2], r3 = vals[3];
        float r4 = vals[4], r5 = vals[5], r6 = vals[6], r7 = vals[7];
        onecat::tq4::h8_reg_norm(r0, r1, r2, r3, r4, r5, r6, r7);
        float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 +
                   r6 * r6 + r7 * r7;
        const float norm_sq = warp_reduce_sum(ss);
        const float inv_rms =
            rsqrtf(fmaxf(norm_sq * (1.0f / static_cast<float>(kHeadDim)), 1e-12f));
        const float rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        uint32_t packed = 0u;
        float q_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint8_t c = onecat::tq4::quantize_scalar(rs[i] * inv_rms);
          const float cv = onecat::tq4::centroid(c);
          q_ss += cv * cv;
          packed |= (static_cast<uint32_t>(c) << (i * 4));
        }
        const float q_norm_sq = warp_reduce_sum(q_ss);
        static_cast<uint32_t*>(cache)[(kv_base >> 3) + lane] = packed;
        if (lane == 0) {
          scales[slot_head_idx] =
              (norm_sq > 1e-12f)
                  ? sqrtf(norm_sq / fmaxf(q_norm_sq, 1e-12f))
                  : 0.0f;
        }
      }
    } else {
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < kElems; ++i) amax = fmaxf(amax, fabsf(vals[i]));
      amax = warp_reduce_max(amax);
      const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-6f);
      const float inv = 1.0f / sc;
      auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        return static_cast<uint32_t>(fp32_to_fp8_e4m3fn(a * inv)) |
               (static_cast<uint32_t>(fp32_to_fp8_e4m3fn(b * inv)) << 8) |
               (static_cast<uint32_t>(fp32_to_fp8_e4m3fn(c * inv)) << 16) |
               (static_cast<uint32_t>(fp32_to_fp8_e4m3fn(d * inv)) << 24);
      };
      auto* dst = static_cast<uint8_t*>(cache) + kv_base + lane * kElems;
      if constexpr (kElems == 8) {
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(pack4(vals[0], vals[1], vals[2], vals[3]),
                       pack4(vals[4], vals[5], vals[6], vals[7]));
      } else {
        *reinterpret_cast<uint32_t*>(dst) =
            pack4(vals[0], vals[1], vals[2], vals[3]);
      }
      if (lane == 0) scales[slot_head_idx] = sc;
    }
  };

  // Dedicated parallel V-cache writer warps.
  if (by >= num_q_heads + num_kv_heads) {
    if (v == nullptr || slot_mapping == nullptr || v_cache == nullptr) return;
    const int32_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;
    const int32_t head_idx = by - (num_q_heads + num_kv_heads);
    const __half* v_src =
        v + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * kHeadDim +
        lane * kElems;
    if constexpr (kCodec == ONECAT_KV_FP16) {
      const int64_t kv_base =
          (static_cast<int64_t>(slot) * num_kv_heads + head_idx) * kHeadDim;
      auto* dst = static_cast<__half*>(v_cache) + kv_base + lane * kElems;
      if constexpr (kElems == 8) {
        *reinterpret_cast<uint4*>(dst) =
            __ldg(reinterpret_cast<const uint4*>(v_src));
      } else {
        *reinterpret_cast<uint2*>(dst) =
            __ldg(reinterpret_cast<const uint2*>(v_src));
      }
      return;
    }
    float vals[kElems];
    if constexpr (kElems == 8) {
      const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_src));
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v4.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v4.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v4.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v4.w));
      vals[0] = f0.x;
      vals[1] = f0.y;
      vals[2] = f1.x;
      vals[3] = f1.y;
      vals[4] = f2.x;
      vals[5] = f2.y;
      vals[6] = f3.x;
      vals[7] = f3.y;
    } else {
      const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(v_src));
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v2.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v2.y));
      vals[0] = f0.x;
      vals[1] = f0.y;
      vals[2] = f1.x;
      vals[3] = f1.y;
    }
    write_kv_vec(vals, v_cache, v_scales, head_idx);
    return;
  }

  // Q or K head: pure registers, zero SMEM, zero __syncthreads().
  const bool is_q = (by < num_q_heads);
  const int32_t head_idx = is_q ? by : (by - num_q_heads);
  __half* target =
      is_q ? (q +
              (static_cast<int64_t>(tok) * num_q_heads + head_idx) * kHeadDim)
           : (k +
              (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * kHeadDim);
  const __half* norm_w = is_q ? q_norm_w : k_norm_w;

  float x[kElems];
  if constexpr (kElems == 8) {
    const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(target + lane * 8));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v4.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v4.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v4.w));
    x[0] = f0.x;
    x[1] = f0.y;
    x[2] = f1.x;
    x[3] = f1.y;
    x[4] = f2.x;
    x[5] = f2.y;
    x[6] = f3.x;
    x[7] = f3.y;
  } else {
    const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(target + lane * 4));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v2.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v2.y));
    x[0] = f0.x;
    x[1] = f0.y;
    x[2] = f1.x;
    x[3] = f1.y;
  }

  if (norm_w != nullptr) {
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) sq = fmaf(x[i], x[i], sq);
    sq = warp_reduce_sum(sq);
    const float rstd =
        rsqrtf(sq * (1.0f / static_cast<float>(kHeadDim)) + rms_eps);
    const float w_add = gemma_norm ? 1.0f : 0.0f;
    if constexpr (kElems == 8) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(norm_w + lane * 8));
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w4.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w4.w));
      x[0] = x[0] * rstd * (w0.x + w_add);
      x[1] = x[1] * rstd * (w0.y + w_add);
      x[2] = x[2] * rstd * (w1.x + w_add);
      x[3] = x[3] * rstd * (w1.y + w_add);
      x[4] = x[4] * rstd * (w2.x + w_add);
      x[5] = x[5] * rstd * (w2.y + w_add);
      x[6] = x[6] * rstd * (w3.x + w_add);
      x[7] = x[7] * rstd * (w3.y + w_add);
    } else {
      const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w2.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w2.y));
      x[0] = x[0] * rstd * (w0.x + w_add);
      x[1] = x[1] * rstd * (w0.y + w_add);
      x[2] = x[2] * rstd * (w1.x + w_add);
      x[3] = x[3] * rstd * (w1.y + w_add);
    }
  }

  if (rotary_dim > 0 && cos_sin_cache != nullptr && positions != nullptr) {
    const int32_t half_rot = rotary_dim >> 1;
    const int32_t pos = __ldg(positions + tok);
    const float* cos_ptr =
        cos_sin_cache + static_cast<int64_t>(pos) * rotary_dim;
    const float* sin_ptr = cos_ptr + half_rot;
    const int32_t d0 = lane * kElems;
    if (neox_style) {
      const int32_t half_lanes = half_rot / kElems;
      const bool in_rot = (d0 < rotary_dim);
      const bool is_hi = (d0 >= half_rot);
      const int32_t cs_off = is_hi ? (d0 - half_rot) : d0;
      float partner[kElems];
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        partner[i] = __shfl_xor_sync(0xFFFFFFFFu, x[i], half_lanes);
      }
      if (in_rot) {
        auto rot4 = [&](int o, float4 cv, float4 sv) {
          const float cs[4] = {cv.x, cv.y, cv.z, cv.w};
          const float sn[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            x[o + j] = is_hi ? fmaf(x[o + j], cs[j], partner[o + j] * sn[j])
                             : fmaf(x[o + j], cs[j], -partner[o + j] * sn[j]);
          }
        };
        rot4(0, __ldg(reinterpret_cast<const float4*>(cos_ptr + cs_off)),
             __ldg(reinterpret_cast<const float4*>(sin_ptr + cs_off)));
        if constexpr (kElems == 8) {
          rot4(4, __ldg(reinterpret_cast<const float4*>(cos_ptr + cs_off + 4)),
               __ldg(reinterpret_cast<const float4*>(sin_ptr + cs_off + 4)));
        }
      }
    } else if (d0 < rotary_dim) {
      const int32_t i0 = d0 >> 1;
#pragma unroll
      for (int j = 0; j < kElems / 2; ++j) {
        const float c = __ldg(cos_ptr + i0 + j);
        const float s = __ldg(sin_ptr + i0 + j);
        const float a = x[2 * j];
        const float b = x[2 * j + 1];
        x[2 * j] = fmaf(a, c, -b * s);
        x[2 * j + 1] = fmaf(b, c, a * s);
      }
    }
  }

  if constexpr (kElems == 8) {
    const half2 h0 = __floats2half2_rn(x[0], x[1]);
    const half2 h1 = __floats2half2_rn(x[2], x[3]);
    const half2 h2 = __floats2half2_rn(x[4], x[5]);
    const half2 h3 = __floats2half2_rn(x[6], x[7]);
    *reinterpret_cast<uint4*>(target + lane * 8) =
        make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                   *reinterpret_cast<const uint32_t*>(&h1),
                   *reinterpret_cast<const uint32_t*>(&h2),
                   *reinterpret_cast<const uint32_t*>(&h3));
  } else {
    const half2 h0 = __floats2half2_rn(x[0], x[1]);
    const half2 h1 = __floats2half2_rn(x[2], x[3]);
    *reinterpret_cast<uint2*>(target + lane * 4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                   *reinterpret_cast<const uint32_t*>(&h1));
  }

  if (!is_q && slot_mapping != nullptr && k_cache != nullptr &&
      v_cache != nullptr && v != nullptr) {
    write_kv_vec(x, k_cache, k_scales, head_idx);
  }
}

template <OnecatKvCodec kCodec, int kHeadDim>
bool can_use_warp_fast_qk_norm_rope_kv(const OnecatQkNormRopeKvDesc* desc,
                                       bool do_kv_write) {
  constexpr int kElems = kHeadDim / 32;
  if constexpr (kCodec == ONECAT_KV_TQ4_NC && kElems != 8) {
    return false;
  }
  constexpr uintptr_t kHalfAlign = static_cast<uintptr_t>(kElems * 2 - 1);
  constexpr uintptr_t kCacheAlign =
      (kCodec == ONECAT_KV_FP16)
          ? kHalfAlign
          : ((kCodec == ONECAT_KV_TQ4_NC) ? static_cast<uintptr_t>(3u)
                                          : static_cast<uintptr_t>(kElems - 1));
  auto aligned = [](const void* p, uintptr_t mask) {
    return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & mask) == 0u);
  };
  if (!aligned(desc->q, kHalfAlign) || !aligned(desc->k, kHalfAlign) ||
      !aligned(desc->v, kHalfAlign) || !aligned(desc->q_norm_w, kHalfAlign) ||
      !aligned(desc->k_norm_w, kHalfAlign)) {
    return false;
  }
  if (do_kv_write && (!aligned(desc->k_cache, kCacheAlign) ||
                      !aligned(desc->v_cache, kCacheAlign))) {
    return false;
  }
  if (desc->rotary_dim > 0) {
    if (desc->neox_style) {
      if ((desc->rotary_dim % (2 * kElems)) != 0 ||
          !aligned(desc->cos_sin_cache, 15u)) {
        return false;
      }
      const int32_t half_lanes = (desc->rotary_dim >> 1) / kElems;
      if (half_lanes <= 0 || half_lanes > 16 ||
          (half_lanes & (half_lanes - 1)) != 0) {
        return false;
      }
    } else if ((desc->rotary_dim % kElems) != 0) {
      return false;
    }
  }
  return true;
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_qk_norm_rope_kv(const OnecatQkNormRopeKvDesc* desc,
                                    cudaStream_t cu_stream) {
  const bool do_kv_write =
      (desc->num_kv_heads > 0 && desc->slot_mapping != nullptr &&
       desc->k_cache != nullptr && desc->v_cache != nullptr &&
       desc->v != nullptr);
  if (desc->head_dim == 256 &&
      can_use_warp_fast_qk_norm_rope_kv<kCodec, 256>(desc, do_kv_write)) {
    const int32_t total_warps =
        desc->num_q_heads + desc->num_kv_heads +
        (do_kv_write ? desc->num_kv_heads : 0);
    const dim3 fast_grid(static_cast<unsigned int>(desc->num_tokens),
                         static_cast<unsigned int>(total_warps));
    qk_norm_rope_kv_write_warp_fast_kernel<kCodec, 256>
        <<<fast_grid, 32, 0, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, desc->k_cache, desc->v_cache,
            static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->num_q_heads,
            desc->num_kv_heads, desc->rotary_dim, desc->rms_eps,
            desc->gemma_norm, desc->neox_style);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_qk_norm_rope_kv_write");
  }
  if (desc->head_dim == 128 &&
      can_use_warp_fast_qk_norm_rope_kv<kCodec, 128>(desc, do_kv_write)) {
    const int32_t total_warps =
        desc->num_q_heads + desc->num_kv_heads +
        (do_kv_write ? desc->num_kv_heads : 0);
    const dim3 fast_grid(static_cast<unsigned int>(desc->num_tokens),
                         static_cast<unsigned int>(total_warps));
    qk_norm_rope_kv_write_warp_fast_kernel<kCodec, 128>
        <<<fast_grid, 32, 0, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, desc->k_cache, desc->v_cache,
            static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->num_q_heads,
            desc->num_kv_heads, desc->rotary_dim, desc->rms_eps,
            desc->gemma_norm, desc->neox_style);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_qk_norm_rope_kv_write");
  }

  const int32_t total_heads = desc->num_q_heads + desc->num_kv_heads;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(total_heads));
  const size_t smem_bytes = static_cast<size_t>(desc->head_dim) * sizeof(float);

  if (desc->head_dim <= 128) {
    qk_norm_rope_kv_write_kernel<kCodec, 128>
        <<<grid, 128, smem_bytes, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, desc->k_cache, desc->v_cache,
            static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->num_q_heads,
            desc->num_kv_heads, desc->head_dim, desc->rotary_dim,
            desc->block_size, desc->rms_eps, desc->gemma_norm,
            desc->neox_style);
  } else {
    qk_norm_rope_kv_write_kernel<kCodec, 256>
        <<<grid, 256, smem_bytes, cu_stream>>>(
            static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
            static_cast<const __half*>(desc->v),
            static_cast<const __half*>(desc->q_norm_w),
            static_cast<const __half*>(desc->k_norm_w),
            static_cast<const float*>(desc->cos_sin_cache), desc->positions,
            desc->slot_mapping, desc->k_cache, desc->v_cache,
            static_cast<float*>(desc->k_scales),
            static_cast<float*>(desc->v_scales), desc->num_q_heads,
            desc->num_kv_heads, desc->head_dim, desc->rotary_dim,
            desc->block_size, desc->rms_eps, desc->gemma_norm,
            desc->neox_style);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qk_norm_rope_kv_write");
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_rope_init_fp64_cache_ex(
    void* cos_sin_cache_fp32, int32_t max_position, int32_t rotary_dim,
    double rope_theta, double yarn_factor, int32_t yarn_original_max_position,
    OnecatStream stream) {
  if (cos_sin_cache_fp32 == nullptr || max_position <= 0 || rotary_dim <= 0 ||
      (rotary_dim & 1) != 0 || rope_theta <= 0.0 ||
      yarn_original_max_position < 0) {
    onecat::detail::set_last_error(
        "onecat_rope_init_fp64_cache_ex: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }

  const double log_theta = std::log(rope_theta);
  const double neg_log_theta_over_dim =
      -log_theta / static_cast<double>(rotary_dim);

  double yarn_low = 0.0;
  double yarn_inv_span = 1.0;
  double mscale = 1.0;

  if (yarn_factor > 1.0) {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    constexpr double kBetaFast = 32.0;
    constexpr double kBetaSlow = 1.0;
    const double orig_max_pos =
        (yarn_original_max_position > 0)
            ? static_cast<double>(yarn_original_max_position)
            : std::fmax(1.0, static_cast<double>(max_position) / yarn_factor);
    const double denom = 2.0 * log_theta;
    double low = std::floor((static_cast<double>(rotary_dim) *
                             std::log(orig_max_pos / (kBetaFast * 2.0 * kPi))) /
                            denom);
    double high = std::ceil((static_cast<double>(rotary_dim) *
                             std::log(orig_max_pos / (kBetaSlow * 2.0 * kPi))) /
                            denom);
    low = std::fmax(low, 0.0);
    high = std::fmin(high, static_cast<double>(rotary_dim - 1));
    if (high <= low) {
      high = low + 0.001;
    }
    yarn_low = low;
    yarn_inv_span = 1.0 / (high - low);
    mscale = 0.1 * std::log(yarn_factor) + 1.0;
  }

  const int32_t half_dim = rotary_dim >> 1;
  const int64_t total = static_cast<int64_t>(max_position) * half_dim;
  const int64_t blocks64 = (total + 255LL) / 256LL;
  const unsigned int grid_x =
      static_cast<unsigned int>(blocks64 > 65535LL ? 65535LL : blocks64);

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  rope_init_fp64_cache_kernel<<<grid_x, 256, 0, cu_stream>>>(
      static_cast<float*>(cos_sin_cache_fp32), max_position, rotary_dim,
      neg_log_theta_over_dim, yarn_factor, yarn_low, yarn_inv_span, mscale);

  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_rope_init_fp64_cache_ex");
}

OnecatStatus onecat_rope_init_fp64_cache(void* cos_sin_cache_fp32,
                                         int32_t max_position,
                                         int32_t rotary_dim, double rope_theta,
                                         double yarn_factor,
                                         OnecatStream stream) {
  return onecat_rope_init_fp64_cache_ex(cos_sin_cache_fp32, max_position,
                                        rotary_dim, rope_theta, yarn_factor, 0,
                                        stream);
}

OnecatStatus onecat_qk_norm_rope_kv_write(const OnecatQkNormRopeKvDesc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_qk_norm_rope_kv_write: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_q_heads < 0 || desc->num_kv_heads < 0 ||
      desc->head_dim <= 0 || desc->rotary_dim < 0 ||
      desc->rotary_dim > desc->head_dim || (desc->rotary_dim & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_qk_norm_rope_kv_write: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || (desc->num_q_heads + desc->num_kv_heads) == 0) {
    return ONECAT_OK;
  }
  if (desc->num_q_heads > 0 && desc->q == nullptr) {
    onecat::detail::set_last_error("onecat_qk_norm_rope_kv_write: null q");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_kv_heads > 0 && desc->k == nullptr) {
    onecat::detail::set_last_error("onecat_qk_norm_rope_kv_write: null k");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rotary_dim > 0 &&
      (desc->cos_sin_cache == nullptr || desc->positions == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_qk_norm_rope_kv_write: rotary_dim > 0 requires cos_sin_cache "
        "and positions");
    return ONECAT_ERR_INVALID_ARG;
  }

  const bool do_kv_write =
      (desc->num_kv_heads > 0 && desc->slot_mapping != nullptr &&
       desc->k_cache != nullptr && desc->v_cache != nullptr &&
       desc->v != nullptr);
  if (do_kv_write && desc->block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_qk_norm_rope_kv_write: invalid block_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (do_kv_write && desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_qk_norm_rope_kv_write: quantized KV codec requires k_scales "
        "and v_scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_qk_norm_rope_kv<ONECAT_KV_FP16>(desc, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_qk_norm_rope_kv<ONECAT_KV_INT8_PER_TOKEN_HEAD>(desc,
                                                                   cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_qk_norm_rope_kv<ONECAT_KV_FP8_E4M3>(desc, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return launch_qk_norm_rope_kv<ONECAT_KV_TQ4_NC>(desc, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_qk_norm_rope_kv_write: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

OnecatStatus onecat_attn_qk_norm_mrope_kv_write(
    const OnecatQkNormMropeKvDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_qk_norm_mrope_kv_write: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_q_heads < 0 || desc->num_kv_heads < 0 ||
      desc->head_dim <= 0 || desc->rotary_dim < 0 ||
      desc->rotary_dim > desc->head_dim || (desc->rotary_dim & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_attn_qk_norm_mrope_kv_write: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || (desc->num_q_heads + desc->num_kv_heads) == 0) {
    return ONECAT_OK;
  }
  if (desc->num_q_heads > 0 && desc->q == nullptr) {
    onecat::detail::set_last_error("onecat_attn_qk_norm_mrope_kv_write: null q");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_kv_heads > 0 && desc->k == nullptr) {
    onecat::detail::set_last_error("onecat_attn_qk_norm_mrope_kv_write: null k");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rotary_dim > 0) {
    if (desc->mrope_positions == nullptr) {
      onecat::detail::set_last_error(
          "onecat_attn_qk_norm_mrope_kv_write: rotary_dim > 0 requires "
          "mrope_positions");
      return ONECAT_ERR_INVALID_ARG;
    }
    const int32_t half_rot = desc->rotary_dim >> 1;
    if (desc->mrope_section[0] < 0 || desc->mrope_section[1] < 0 ||
        desc->mrope_section[2] < 0 ||
        (desc->mrope_section[0] + desc->mrope_section[1] +
         desc->mrope_section[2]) != half_rot) {
      onecat::detail::set_last_error(
          "onecat_attn_qk_norm_mrope_kv_write: mrope_section must be "
          "non-negative and sum to rotary_dim/2");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (desc->cos_sin_cache == nullptr && !(desc->rope_theta > 0.0)) {
      onecat::detail::set_last_error(
          "onecat_attn_qk_norm_mrope_kv_write: cos_sin_cache == NULL requires "
          "rope_theta > 0");
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  const bool do_kv_write =
      (desc->num_kv_heads > 0 && desc->slot_mapping != nullptr &&
       desc->k_cache != nullptr && desc->v_cache != nullptr &&
       desc->v != nullptr);
  if (do_kv_write && desc->kv_block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_qk_norm_mrope_kv_write: invalid kv_block_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (do_kv_write && desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_attn_qk_norm_mrope_kv_write: quantized KV codec requires "
        "k_scales and v_scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  const double neg_log_theta_over_dim =
      (desc->rotary_dim > 0 && desc->cos_sin_cache == nullptr)
          ? (-std::log(desc->rope_theta) /
             static_cast<double>(desc->rotary_dim))
          : 0.0;

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_qk_norm_mrope_kv<ONECAT_KV_FP16>(
          desc, neg_log_theta_over_dim, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_qk_norm_mrope_kv<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, neg_log_theta_over_dim, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_qk_norm_mrope_kv<ONECAT_KV_FP8_E4M3>(
          desc, neg_log_theta_over_dim, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return launch_qk_norm_mrope_kv<ONECAT_KV_TQ4_NC>(
          desc, neg_log_theta_over_dim, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_attn_qk_norm_mrope_kv_write: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // extern "C"
