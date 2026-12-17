// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Pure-SM70 Vision Tower Kernels (Unlimited Multi-Image).
//   1. onecat_vision_normalize_patchify_fp16
//   2. onecat_vision_layernorm_fp16          (exact FP32 stats + optional residual)
//   3. onecat_vision_gelu_fp16               (exact tanh-approx GELU, in/out-of-place)
//   4. onecat_vision_rope_2d_fp16            (2D RoPE, NeoX & interleaved)
//   5. onecat_vision_varlen_sdpa_fp16        (Flash-style varlen SDPA, D=64/72/80/128)
//   6. onecat_vision_spatial_merge_fp16      (m x m spatial patch merger)
//   7. onecat_vision_scatter_embed_fp16      (multimodal token scatter)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.
// Every kernel stays strictly within SM70 budget: lmem == 0B, regs <= 128.

#include "../common/sm70_common.cuh"

#include <cfloat>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::gelu_tanh_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

inline bool host_is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ int32_t find_first_image_for_token(
    int32_t tok, const int32_t* __restrict__ cu_seqlens, int32_t num_images) {
  int32_t lo = 0;
  int32_t hi = num_images - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(cu_seqlens + mid + 1) <= tok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// ============================================================================
// 1. Normalize & Patchify: uint8 RGB [num_patches, patch_dim] -> FP16
// ============================================================================

template <bool DstChannelFirst>
__global__ __launch_bounds__(256, 4) void vision_normalize_patchify_kernel(
    const uint8_t* __restrict__ src_rgb_u8, half* __restrict__ dst_fp16,
    int32_t num_patches, int32_t pixels_per_patch, float scale_r, float scale_g,
    float scale_b, float shift_r, float shift_g, float shift_b) {
  const int64_t total_pixels =
      static_cast<int64_t>(num_patches) * static_cast<int64_t>(pixels_per_patch);
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t patch_dim = static_cast<int64_t>(pixels_per_patch) * 3;

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_pixels; idx += stride) {
    const int64_t in_base = idx * 3;
    const float r = fmaf(static_cast<float>(__ldg(src_rgb_u8 + in_base + 0)),
                         scale_r, shift_r);
    const float g = fmaf(static_cast<float>(__ldg(src_rgb_u8 + in_base + 1)),
                         scale_g, shift_g);
    const float b = fmaf(static_cast<float>(__ldg(src_rgb_u8 + in_base + 2)),
                         scale_b, shift_b);
    if constexpr (DstChannelFirst) {
      const int64_t patch = idx / pixels_per_patch;
      const int64_t pix = idx - patch * pixels_per_patch;
      const int64_t out_base = patch * patch_dim + pix;
      dst_fp16[out_base + 0 * pixels_per_patch] = __float2half_rn(r);
      dst_fp16[out_base + 1 * pixels_per_patch] = __float2half_rn(g);
      dst_fp16[out_base + 2 * pixels_per_patch] = __float2half_rn(b);
    } else {
      dst_fp16[in_base + 0] = __float2half_rn(r);
      dst_fp16[in_base + 1] = __float2half_rn(g);
      dst_fp16[in_base + 2] = __float2half_rn(b);
    }
  }
}

// ============================================================================
// 2. Exact FP32 LayerNorm (+ Optional Fused Residual Add)
// ============================================================================

__device__ __forceinline__ uint4 pack_f32x8_to_u4(float v0, float v1, float v2,
                                                  float v3, float v4, float v5,
                                                  float v6, float v7) {
  const half2 h01 = __floats2half2_rn(v0, v1);
  const half2 h23 = __floats2half2_rn(v2, v3);
  const half2 h45 = __floats2half2_rn(v4, v5);
  const half2 h67 = __floats2half2_rn(v6, v7);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

__device__ __forceinline__ void unpack_u4_to_f32x8(uint4 u, float& v0,
                                                   float& v1, float& v2,
                                                   float& v3, float& v4,
                                                   float& v5, float& v6,
                                                   float& v7) {
  const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  v0 = f01.x;
  v1 = f01.y;
  v2 = f23.x;
  v3 = f23.y;
  v4 = f45.x;
  v5 = f45.y;
  v6 = f67.x;
  v7 = f67.y;
}

__device__ __forceinline__ float clamp_fp16_overflow(float v) {
  // Matches Qwen2.5/3/3.5-VL cast_overflow_tensors(offset=1000) on SM70 FP16:
  // prevents +/-inf residual accumulation from turning LayerNorm into NaN.
  return fminf(fmaxf(v, -64504.0f), 64504.0f);
}

// Single-HBM-read fast path for hidden_size <= 2048, hidden_size % 8 == 0,
// 16-byte aligned pointers. Explicit scalar registers guarantee lmem == 0B.
__global__ __launch_bounds__(256, 4) void vision_layernorm_small_vec8_kernel(
    const half* input, const half* residual_in, const half* __restrict__ gamma,
    const half* __restrict__ beta, half* output, half* residual_out,
    int32_t num_tokens, int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  __shared__ float smem[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_h = hidden_size >> 3;
  const int64_t row_off = static_cast<int64_t>(tok) * hidden_size;

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
  float sum = 0.0f;

  if (tid < vec_h) {
    unpack_u4_to_f32x8(reinterpret_cast<const uint4*>(input + row_off)[tid], v0,
                       v1, v2, v3, v4, v5, v6, v7);
    if (residual_in != nullptr) {
      float r0, r1, r2, r3, r4, r5, r6, r7;
      unpack_u4_to_f32x8(
          reinterpret_cast<const uint4*>(residual_in + row_off)[tid], r0, r1,
          r2, r3, r4, r5, r6, r7);
      v0 += r0;
      v1 += r1;
      v2 += r2;
      v3 += r3;
      v4 += r4;
      v5 += r5;
      v6 += r6;
      v7 += r7;
    }
    v0 = clamp_fp16_overflow(v0);
    v1 = clamp_fp16_overflow(v1);
    v2 = clamp_fp16_overflow(v2);
    v3 = clamp_fp16_overflow(v3);
    v4 = clamp_fp16_overflow(v4);
    v5 = clamp_fp16_overflow(v5);
    v6 = clamp_fp16_overflow(v6);
    v7 = clamp_fp16_overflow(v7);
    sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
  }

  const float inv_d = 1.0f / static_cast<float>(hidden_size);
  const float mean = block_reduce_sum<8>(sum, smem) * inv_d;

  float var_sum = 0.0f;
  if (tid < vec_h) {
    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float d4 = v4 - mean, d5 = v5 - mean, d6 = v6 - mean, d7 = v7 - mean;
    var_sum = fmaf(
        d0, d0,
        fmaf(d1, d1,
             fmaf(d2, d2,
                  fmaf(d3, d3,
                       fmaf(d4, d4,
                            fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
  }

  const float inv_std = rsqrtf(block_reduce_sum<8>(var_sum, smem) * inv_d + eps);

  if (tid < vec_h) {
    if (residual_out != nullptr) {
      reinterpret_cast<uint4*>(residual_out + row_off)[tid] =
          pack_f32x8_to_u4(v0, v1, v2, v3, v4, v5, v6, v7);
    }
    float g0, g1, g2, g3, g4, g5, g6, g7;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(gamma) + tid), g0,
                       g1, g2, g3, g4, g5, g6, g7);
    if (beta != nullptr) {
      unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(beta) + tid), b0,
                         b1, b2, b3, b4, b5, b6, b7);
    }
    reinterpret_cast<uint4*>(output + row_off)[tid] = pack_f32x8_to_u4(
        fmaf((v0 - mean) * inv_std, g0, b0),
        fmaf((v1 - mean) * inv_std, g1, b1),
        fmaf((v2 - mean) * inv_std, g2, b2),
        fmaf((v3 - mean) * inv_std, g3, b3),
        fmaf((v4 - mean) * inv_std, g4, b4),
        fmaf((v5 - mean) * inv_std, g5, b5),
        fmaf((v6 - mean) * inv_std, g6, b6),
        fmaf((v7 - mean) * inv_std, g7, b7));
  }
}

// Generic LayerNorm supporting arbitrary hidden_size and pointer alignment.
// Passes 1 & 2 never mutate output/residual_out so aliasing is 100% safe.
__global__ __launch_bounds__(256, 4) void vision_layernorm_generic_kernel(
    const half* input, const half* residual_in, const half* __restrict__ gamma,
    const half* __restrict__ beta, half* output, half* residual_out,
    int32_t num_tokens, int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  __shared__ float smem[8];

  const int64_t row_off = static_cast<int64_t>(tok) * hidden_size;
  const half* x_row = input + row_off;
  const half* r_in_row = residual_in ? (residual_in + row_off) : nullptr;
  half* o_row = output + row_off;
  half* r_out_row = residual_out ? (residual_out + row_off) : nullptr;

  float sum = 0.0f;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_size; i += 256) {
    float v = __half2float(x_row[i]);
    if (r_in_row != nullptr) v += __half2float(r_in_row[i]);
    sum += clamp_fp16_overflow(v);
  }
  const float inv_d = 1.0f / static_cast<float>(hidden_size);
  const float mean = block_reduce_sum<8>(sum, smem) * inv_d;

  float var_sum = 0.0f;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_size; i += 256) {
    float v = __half2float(x_row[i]);
    if (r_in_row != nullptr) v += __half2float(r_in_row[i]);
    const float d = clamp_fp16_overflow(v) - mean;
    var_sum = fmaf(d, d, var_sum);
  }
  const float inv_std = rsqrtf(block_reduce_sum<8>(var_sum, smem) * inv_d + eps);

  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_size; i += 256) {
    float v = __half2float(x_row[i]);
    if (r_in_row != nullptr) v += __half2float(r_in_row[i]);
    v = clamp_fp16_overflow(v);
    if (r_out_row != nullptr) r_out_row[i] = __float2half_rn(v);
    const float g = __half2float(__ldg(gamma + i));
    const float b = (beta != nullptr) ? __half2float(__ldg(beta + i)) : 0.0f;
    o_row[i] = __float2half_rn(fmaf((v - mean) * inv_std, g, b));
  }
}

// ============================================================================
// 3. Exact Tanh-Approx GELU FP16 (In-Place or Out-of-Place)
//    0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//  = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
// ============================================================================

__device__ __forceinline__ uint32_t gelu_pair_u32(uint32_t xb) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const half2 o = __floats2half2_rn(gelu_tanh_f32(xf.x), gelu_tanh_f32(xf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void vision_gelu_fp16_kernel(
    const half* input, half* output, int64_t numel) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t start =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if constexpr (Vec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* in_v = reinterpret_cast<const uint4*>(input);
    uint4* out_v = reinterpret_cast<uint4*>(output);
    for (int64_t idx = start; idx < vec_n; idx += stride) {
      const uint4 xv = in_v[idx];
      out_v[idx] = make_uint4(gelu_pair_u32(xv.x), gelu_pair_u32(xv.y),
                              gelu_pair_u32(xv.z), gelu_pair_u32(xv.w));
    }
    const int64_t tail_base = vec_n << 3;
    for (int64_t i = tail_base + start; i < numel; i += stride) {
      output[i] = __float2half_rn(gelu_tanh_f32(__half2float(input[i])));
    }
  } else {
    for (int64_t i = start; i < numel; i += stride) {
      output[i] = __float2half_rn(gelu_tanh_f32(__half2float(input[i])));
    }
  }
}

// ============================================================================
// 4. 2D Rotary Position Embedding (NeoX Split-Half & Interleaved)
// ============================================================================

template <bool NeoxStyle, bool CacheSmem>
__global__ __launch_bounds__(256, 4) void vision_rope_2d_fp16_kernel(
    half* __restrict__ q_inout, half* __restrict__ k_inout,
    const float* __restrict__ rotary_pos_cos,
    const float* __restrict__ rotary_pos_sin, int32_t total_tokens,
    int32_t num_heads, int32_t head_dim) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= total_tokens) return;
  const int32_t half_dim = head_dim >> 1;
  const int64_t freq_base = static_cast<int64_t>(tok) * half_dim;

  __shared__ float s_cos[CacheSmem ? 256 : 1];
  __shared__ float s_sin[CacheSmem ? 256 : 1];
  if constexpr (CacheSmem) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < half_dim; i += 256) {
      s_cos[i] = __ldg(rotary_pos_cos + freq_base + i);
      s_sin[i] = __ldg(rotary_pos_sin + freq_base + i);
    }
    __syncthreads();
  }

  const int32_t total_pairs = num_heads * half_dim;
  const int64_t tok_base = static_cast<int64_t>(tok) * num_heads * head_dim;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_pairs;
       idx += 256) {
    const int32_t head = idx / half_dim;
    const int32_t i = idx - head * half_dim;
    const float c = CacheSmem ? s_cos[i] : __ldg(rotary_pos_cos + freq_base + i);
    const float s = CacheSmem ? s_sin[i] : __ldg(rotary_pos_sin + freq_base + i);

    const int64_t head_off = tok_base + static_cast<int64_t>(head) * head_dim;
    const int32_t off0 = NeoxStyle ? i : (i * 2);
    const int32_t off1 = NeoxStyle ? (i + half_dim) : (i * 2 + 1);

    const float q0 = __half2float(q_inout[head_off + off0]);
    const float q1 = __half2float(q_inout[head_off + off1]);
    q_inout[head_off + off0] = __float2half_rn(fmaf(q0, c, -q1 * s));
    q_inout[head_off + off1] = __float2half_rn(fmaf(q1, c, q0 * s));

    if (k_inout != nullptr) {
      const float k0 = __half2float(k_inout[head_off + off0]);
      const float k1 = __half2float(k_inout[head_off + off1]);
      k_inout[head_off + off0] = __float2half_rn(fmaf(k0, c, -k1 * s));
      k_inout[head_off + off1] = __float2half_rn(fmaf(k1, c, k0 * s));
    }
  }
}

// ============================================================================
// 5. Variable-Length Multi-Image Flash-Style Vision SDPA
//    Zero attention-matrix materialization, FP32 online softmax, unlimited
//    images in ONE launch. Fast paths for D=64/72/80/128 (~48 regs, lmem=0B);
//    generic fallback for any 1 <= D <= 256 (lmem=0B, regs <= 64).
// ============================================================================

template <int32_t kHeadDim>
__global__ __launch_bounds__(256, 2) void vision_varlen_sdpa_fast_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    half* __restrict__ output, int32_t total_tokens, int32_t num_images,
    int32_t num_heads, float softmax_scale) {
  static_assert(kHeadDim == 64 || kHeadDim == 72 || kHeadDim == 80 ||
                    kHeadDim == 128,
                "kHeadDim must be 64, 72, 80, or 128");
  constexpr int32_t kBM = 8;
  constexpr int32_t kBN = 32;
  constexpr int32_t kHalfD = kHeadDim / 2;
  constexpr int32_t kD8 = kHeadDim / 8;
  constexpr bool kHasPair1 = (kHalfD > 32);

  __shared__ alignas(16) half s_k[kBN][kHeadDim];
  __shared__ alignas(16) half s_v[kBN][kHeadDim];

  const int32_t tile_tok_start = static_cast<int32_t>(blockIdx.x) * kBM;
  if (tile_tok_start >= total_tokens) return;
  const int32_t tile_tok_end = min(tile_tok_start + kBM, total_tokens);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t q_tok = tile_tok_start + warp;

  const int32_t img_first =
      find_first_image_for_token(tile_tok_start, cu_seqlens, num_images);

  for (int32_t img = img_first; img < num_images; ++img) {
    const int32_t img_start = __ldg(cu_seqlens + img);
    const int32_t img_end = __ldg(cu_seqlens + img + 1);
    if (img_start >= tile_tok_end) break;
    if (img_end <= tile_tok_start || img_end <= img_start) continue;

    const int32_t seg_q_start = max(tile_tok_start, img_start);
    const int32_t seg_q_end = min(tile_tok_end, img_end);
    const bool active_warp = (q_tok >= seg_q_start && q_tok < seg_q_end);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    if (active_warp) {
      const half2* q_h2 = reinterpret_cast<const half2*>(
          q + (static_cast<int64_t>(q_tok) * num_heads + head) * kHeadDim);
      const float2 f01 = __half22float2(__ldg(q_h2 + lane));
      q0 = f01.x;
      q1 = f01.y;
      if constexpr (kHasPair1) {
        if (lane + 32 < kHalfD) {
          const float2 f23 = __half22float2(__ldg(q_h2 + lane + 32));
          q2 = f23.x;
          q3 = f23.y;
        }
      }
    }

    for (int32_t kv_tile = img_start; kv_tile < img_end; kv_tile += kBN) {
      const int32_t tile_len = min(kBN, img_end - kv_tile);
      const int32_t total_u4 = tile_len * kD8;
      for (int32_t g = tid; g < total_u4; g += 256) {
        const int32_t r = g / kD8;
        const int32_t c8 = g - r * kD8;
        const int64_t off =
            (static_cast<int64_t>(kv_tile + r) * num_heads + head) * kHeadDim +
            c8 * 8;
        reinterpret_cast<uint4*>(&s_k[r][0])[c8] =
            __ldg(reinterpret_cast<const uint4*>(k + off));
        reinterpret_cast<uint4*>(&s_v[r][0])[c8] =
            __ldg(reinterpret_cast<const uint4*>(v + off));
      }
      __syncthreads();

      if (active_warp) {
        float s_val = -FLT_MAX;
        for (int32_t j = 0; j < tile_len; ++j) {
          const half2* k_h2 = reinterpret_cast<const half2*>(&s_k[j][0]);
          const float2 kf01 = __half22float2(k_h2[lane]);
          float dot = fmaf(q0, kf01.x, q1 * kf01.y);
          if constexpr (kHasPair1) {
            if (lane + 32 < kHalfD) {
              const float2 kf23 = __half22float2(k_h2[lane + 32]);
              dot = fmaf(q2, kf23.x, fmaf(q3, kf23.y, dot));
            }
          }
          dot = warp_reduce_sum(dot);
          if (lane == j) s_val = dot * softmax_scale;
        }

        const float tile_max = warp_reduce_max(s_val);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p_val = (lane < tile_len) ? expf(s_val - m_new) : 0.0f;
        const float tile_sum = warp_reduce_sum(p_val);

        l_i = fmaf(l_i, alpha, tile_sum);
        m_i = m_new;
        o0 *= alpha;
        o1 *= alpha;
        if constexpr (kHasPair1) {
          o2 *= alpha;
          o3 *= alpha;
        }

        for (int32_t j = 0; j < tile_len; ++j) {
          const float pj = __shfl_sync(0xFFFFFFFFu, p_val, j);
          const half2* v_h2 = reinterpret_cast<const half2*>(&s_v[j][0]);
          const float2 vf01 = __half22float2(v_h2[lane]);
          o0 = fmaf(pj, vf01.x, o0);
          o1 = fmaf(pj, vf01.y, o1);
          if constexpr (kHasPair1) {
            if (lane + 32 < kHalfD) {
              const float2 vf23 = __half22float2(v_h2[lane + 32]);
              o2 = fmaf(pj, vf23.x, o2);
              o3 = fmaf(pj, vf23.y, o3);
            }
          }
        }
      }
      __syncthreads();
    }

    if (active_warp) {
      const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
      half2* out_h2 = reinterpret_cast<half2*>(
          output + (static_cast<int64_t>(q_tok) * num_heads + head) * kHeadDim);
      out_h2[lane] = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
      if constexpr (kHasPair1) {
        if (lane + 32 < kHalfD) {
          out_h2[lane + 32] = __floats2half2_rn(o2 * inv_l, o3 * inv_l);
        }
      }
    }
    if (img_end >= tile_tok_end) break;
  }
}

__global__ __launch_bounds__(256, 2) void vision_varlen_sdpa_generic_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, const int32_t* __restrict__ cu_seqlens,
    half* __restrict__ output, int32_t total_tokens, int32_t num_images,
    int32_t num_heads, int32_t head_dim, float softmax_scale) {
  constexpr int32_t kBM = 8;
  constexpr int32_t kBN = 16;
  __shared__ half s_k[kBN][256];
  __shared__ half s_v[kBN][256];
  __shared__ float s_o[kBM][256];

  const int32_t tile_tok_start = static_cast<int32_t>(blockIdx.x) * kBM;
  if (tile_tok_start >= total_tokens) return;
  const int32_t tile_tok_end = min(tile_tok_start + kBM, total_tokens);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t q_tok = tile_tok_start + warp;

  const int32_t img_first =
      find_first_image_for_token(tile_tok_start, cu_seqlens, num_images);

  for (int32_t img = img_first; img < num_images; ++img) {
    const int32_t img_start = __ldg(cu_seqlens + img);
    const int32_t img_end = __ldg(cu_seqlens + img + 1);
    if (img_start >= tile_tok_end) break;
    if (img_end <= tile_tok_start || img_end <= img_start) continue;

    const int32_t seg_q_start = max(tile_tok_start, img_start);
    const int32_t seg_q_end = min(tile_tok_end, img_end);
    const bool active_warp = (q_tok >= seg_q_start && q_tok < seg_q_end);
    const half* q_row =
        active_warp
            ? (q + (static_cast<int64_t>(q_tok) * num_heads + head) * head_dim)
            : nullptr;

    if (active_warp) {
      for (int32_t d = lane; d < head_dim; d += 32) s_o[warp][d] = 0.0f;
    }
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int32_t kv_tile = img_start; kv_tile < img_end; kv_tile += kBN) {
      const int32_t tile_len = min(kBN, img_end - kv_tile);
      const int32_t total_elems = tile_len * head_dim;
      for (int32_t g = tid; g < total_elems; g += 256) {
        const int32_t r = g / head_dim;
        const int32_t d = g - r * head_dim;
        const int64_t off =
            (static_cast<int64_t>(kv_tile + r) * num_heads + head) * head_dim +
            d;
        s_k[r][d] = __ldg(k + off);
        s_v[r][d] = __ldg(v + off);
      }
      __syncthreads();

      if (active_warp) {
        float s_val = -FLT_MAX;
        for (int32_t j = 0; j < tile_len; ++j) {
          float dot = 0.0f;
          for (int32_t d = lane; d < head_dim; d += 32) {
            dot = fmaf(__half2float(__ldg(q_row + d)), __half2float(s_k[j][d]),
                       dot);
          }
          dot = warp_reduce_sum(dot);
          if (lane == j) s_val = dot * softmax_scale;
        }

        const float tile_max = warp_reduce_max(s_val);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p_val = (lane < tile_len) ? expf(s_val - m_new) : 0.0f;
        const float tile_sum = warp_reduce_sum(p_val);

        l_i = fmaf(l_i, alpha, tile_sum);
        m_i = m_new;
        for (int32_t d = lane; d < head_dim; d += 32) s_o[warp][d] *= alpha;
        for (int32_t j = 0; j < tile_len; ++j) {
          const float pj = __shfl_sync(0xFFFFFFFFu, p_val, j);
          for (int32_t d = lane; d < head_dim; d += 32) {
            s_o[warp][d] = fmaf(pj, __half2float(s_v[j][d]), s_o[warp][d]);
          }
        }
      }
      __syncthreads();
    }

    if (active_warp) {
      const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
      half* out_row =
          output + (static_cast<int64_t>(q_tok) * num_heads + head) * head_dim;
      for (int32_t d = lane; d < head_dim; d += 32) {
        out_row[d] = __float2half_rn(s_o[warp][d] * inv_l);
      }
    }
    if (img_end >= tile_tok_end) break;
  }
}

// ============================================================================
// 6. Spatial Patch Merger & 7. Multimodal Vision Embedding Scatter
// ============================================================================

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void vision_spatial_merge_grouped_kernel(
    const half* __restrict__ input, half* __restrict__ output, int64_t numel) {
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t start =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (Vec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* in_v = reinterpret_cast<const uint4*>(input);
    uint4* out_v = reinterpret_cast<uint4*>(output);
    for (int64_t idx = start; idx < vec_n; idx += stride) {
      out_v[idx] = __ldg(in_v + idx);
    }
    for (int64_t i = (vec_n << 3) + start; i < numel; i += stride) {
      output[i] = __ldg(input + i);
    }
  } else {
    for (int64_t i = start; i < numel; i += stride) {
      output[i] = __ldg(input + i);
    }
  }
}

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void vision_spatial_merge_grid2d_kernel(
    const half* __restrict__ input, half* __restrict__ output,
    const int32_t* __restrict__ grid_hw,
    const int32_t* __restrict__ cu_seqlens, int32_t num_images,
    int32_t num_merged, int32_t hidden_size, int32_t merge_size) {
  const int32_t out_tok = static_cast<int32_t>(blockIdx.x);
  if (out_tok >= num_merged) return;
  const int32_t m2 = merge_size * merge_size;
  const int32_t base_patch = out_tok * m2;
  const int32_t img =
      find_first_image_for_token(base_patch, cu_seqlens, num_images);
  const int32_t img_start = __ldg(cu_seqlens + img);
  const int32_t img_end = __ldg(cu_seqlens + img + 1);
  if (base_patch < img_start || base_patch + m2 > img_end) return;

  const int32_t gw = __ldg(grid_hw + static_cast<int64_t>(img) * 2 + 1);
  const int32_t gw_m = gw / merge_size;
  if (gw_m <= 0) return;
  const int32_t local_merged = (base_patch - img_start) / m2;
  const int32_t bh = local_merged / gw_m;
  const int32_t bw = local_merged - bh * gw_m;
  const int64_t out_tok_base =
      static_cast<int64_t>(out_tok) * static_cast<int64_t>(m2) * hidden_size;

  for (int32_t sub = 0; sub < m2; ++sub) {
    const int32_t mh = sub / merge_size;
    const int32_t mw = sub - mh * merge_size;
    const int32_t src_patch =
        img_start + (bh * merge_size + mh) * gw + (bw * merge_size + mw);
    const half* src_row = input + static_cast<int64_t>(src_patch) * hidden_size;
    half* dst_row =
        output + out_tok_base + static_cast<int64_t>(sub) * hidden_size;
    if constexpr (Vec8) {
      const int32_t vec_h = hidden_size >> 3;
      const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
      uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
      for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h; i += 256) {
        dst_v[i] = __ldg(src_v + i);
      }
    } else {
      for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_size;
           i += 256) {
        dst_row[i] = __ldg(src_row + i);
      }
    }
  }
}

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void vision_scatter_embed_fp16_kernel(
    const half* __restrict__ vision_embeds,
    const int32_t* __restrict__ vision_positions,
    half* __restrict__ text_embeds_inout, int32_t num_vision_tokens,
    int32_t num_text_tokens, int32_t hidden_size) {
  const int32_t vtok = static_cast<int32_t>(blockIdx.x);
  if (vtok >= num_vision_tokens) return;
  const int32_t dst_row = __ldg(vision_positions + vtok);
  if (dst_row < 0 || dst_row >= num_text_tokens) return;

  const half* src = vision_embeds + static_cast<int64_t>(vtok) * hidden_size;
  half* dst = text_embeds_inout + static_cast<int64_t>(dst_row) * hidden_size;
  if constexpr (Vec8) {
    const int32_t vec_h = hidden_size >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_h; i += 256) {
      dst_v[i] = __ldg(src_v + i);
    }
  } else {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden_size;
         i += 256) {
      dst[i] = __ldg(src + i);
    }
  }
}

}  // namespace

// ============================================================================
// Public Pure-C ABI Entrypoints
// ============================================================================

extern "C" OnecatStatus onecat_vision_normalize_patchify_fp16(
    const OnecatVisionPatchifyDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_normalize_patchify: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_patches = desc->num_patches;
  const int32_t patch_dim = desc->patch_dim;
  if (num_patches < 0 || patch_dim < 0 || (patch_dim % 3) != 0) {
    onecat::detail::set_last_error("vision_normalize_patchify: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_patches == 0 || patch_dim == 0) return ONECAT_OK;
  if (desc->src_rgb_u8 == nullptr || desc->dst_fp16 == nullptr ||
      !(desc->std_r > 0.0f && desc->std_g > 0.0f && desc->std_b > 0.0f)) {
    onecat::detail::set_last_error("vision_normalize_patchify: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_normalize");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int32_t pix = patch_dim / 3;
  const int64_t total_px = static_cast<int64_t>(num_patches) * pix;
  const int32_t blocks = static_cast<int32_t>(
      std::min<int64_t>(ceil_div<int64_t>(total_px, 256), 65535));
  const float sr =
      static_cast<float>(1.0 / (255.0 * static_cast<double>(desc->std_r)));
  const float sg =
      static_cast<float>(1.0 / (255.0 * static_cast<double>(desc->std_g)));
  const float sb =
      static_cast<float>(1.0 / (255.0 * static_cast<double>(desc->std_b)));
  const float br =
      static_cast<float>(-static_cast<double>(desc->mean_r) / desc->std_r);
  const float bg =
      static_cast<float>(-static_cast<double>(desc->mean_g) / desc->std_g);
  const float bb =
      static_cast<float>(-static_cast<double>(desc->mean_b) / desc->std_b);

  if (desc->dst_channel_first) {
    vision_normalize_patchify_kernel<true><<<blocks, 256, 0, cu>>>(
        desc->src_rgb_u8, static_cast<half*>(desc->dst_fp16), num_patches, pix,
        sr, sg, sb, br, bg, bb);
  } else {
    vision_normalize_patchify_kernel<false><<<blocks, 256, 0, cu>>>(
        desc->src_rgb_u8, static_cast<half*>(desc->dst_fp16), num_patches, pix,
        sr, sg, sb, br, bg, bb);
  }
  return check_kernel_launch("vision_normalize_patchify_kernel");
}

extern "C" OnecatStatus onecat_vision_layernorm_fp16(
    const OnecatVisionLayerNormDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_layernorm: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  if (num_tokens < 0 || hidden_size < 0 || !(eps >= 0.0f)) {
    onecat::detail::set_last_error("vision_layernorm: invalid dims or eps");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || hidden_size == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->gamma == nullptr ||
      desc->output == nullptr ||
      (desc->residual_out != nullptr && desc->residual_out == desc->output)) {
    onecat::detail::set_last_error("vision_layernorm: invalid pointers");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_layernorm");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const bool small_vec8 =
      (hidden_size <= 2048) && ((hidden_size & 7) == 0) &&
      host_is_aligned16(desc->input) && host_is_aligned16(desc->gamma) &&
      host_is_aligned16(desc->output) &&
      (desc->residual_in == nullptr || host_is_aligned16(desc->residual_in)) &&
      (desc->beta == nullptr || host_is_aligned16(desc->beta)) &&
      (desc->residual_out == nullptr || host_is_aligned16(desc->residual_out));

  const unsigned int grid = static_cast<unsigned int>(num_tokens);
  if (small_vec8) {
    vision_layernorm_small_vec8_kernel<<<grid, 256, 0, cu>>>(
        static_cast<const half*>(desc->input),
        static_cast<const half*>(desc->residual_in),
        static_cast<const half*>(desc->gamma),
        static_cast<const half*>(desc->beta), static_cast<half*>(desc->output),
        static_cast<half*>(desc->residual_out), num_tokens, hidden_size, eps);
    return check_kernel_launch("vision_layernorm_small_vec8_kernel");
  }
  vision_layernorm_generic_kernel<<<grid, 256, 0, cu>>>(
      static_cast<const half*>(desc->input),
      static_cast<const half*>(desc->residual_in),
      static_cast<const half*>(desc->gamma),
      static_cast<const half*>(desc->beta), static_cast<half*>(desc->output),
      static_cast<half*>(desc->residual_out), num_tokens, hidden_size, eps);
  return check_kernel_launch("vision_layernorm_generic_kernel");
}

extern "C" OnecatStatus onecat_vision_gelu_fp16(const void* input, void* output,
                                                int64_t numel,
                                                OnecatStream stream) {
  if (numel < 0) {
    onecat::detail::set_last_error("vision_gelu: negative numel");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) return ONECAT_OK;
  if (input == nullptr || output == nullptr) {
    onecat::detail::set_last_error("vision_gelu: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_gelu");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const bool vec8 =
      (numel >= 8) && host_is_aligned16(input) && host_is_aligned16(output);
  const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
  const int32_t blocks = static_cast<int32_t>(
      std::min<int64_t>(ceil_div<int64_t>(work, 256), 65535));
  if (vec8) {
    vision_gelu_fp16_kernel<true><<<blocks, 256, 0, cu>>>(
        static_cast<const half*>(input), static_cast<half*>(output), numel);
  } else {
    vision_gelu_fp16_kernel<false><<<blocks, 256, 0, cu>>>(
        static_cast<const half*>(input), static_cast<half*>(output), numel);
  }
  return check_kernel_launch("vision_gelu_fp16_kernel");
}

extern "C" OnecatStatus onecat_vision_rope_2d_fp16(
    const OnecatVisionRope2dDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_rope_2d: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t total_tokens = desc->total_tokens;
  const int32_t num_heads = desc->num_heads;
  const int32_t head_dim = desc->head_dim;
  if (total_tokens < 0 || num_heads < 0 || head_dim < 0 || (head_dim & 1) != 0) {
    onecat::detail::set_last_error("vision_rope_2d: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (total_tokens == 0 || num_heads == 0 || head_dim == 0) return ONECAT_OK;
  if (desc->q_inout == nullptr || desc->rotary_pos_cos == nullptr ||
      desc->rotary_pos_sin == nullptr) {
    onecat::detail::set_last_error("vision_rope_2d: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_rope_2d");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const unsigned int grid = static_cast<unsigned int>(total_tokens);
  auto* qh = static_cast<half*>(desc->q_inout);
  auto* kh = static_cast<half*>(desc->k_inout);
  const bool cache = (head_dim <= 512);
  if (desc->neox_style) {
    if (cache) {
      vision_rope_2d_fp16_kernel<true, true><<<grid, 256, 0, cu>>>(
          qh, kh, desc->rotary_pos_cos, desc->rotary_pos_sin, total_tokens,
          num_heads, head_dim);
    } else {
      vision_rope_2d_fp16_kernel<true, false><<<grid, 256, 0, cu>>>(
          qh, kh, desc->rotary_pos_cos, desc->rotary_pos_sin, total_tokens,
          num_heads, head_dim);
    }
  } else if (cache) {
    vision_rope_2d_fp16_kernel<false, true><<<grid, 256, 0, cu>>>(
        qh, kh, desc->rotary_pos_cos, desc->rotary_pos_sin, total_tokens,
        num_heads, head_dim);
  } else {
    vision_rope_2d_fp16_kernel<false, false><<<grid, 256, 0, cu>>>(
        qh, kh, desc->rotary_pos_cos, desc->rotary_pos_sin, total_tokens,
        num_heads, head_dim);
  }
  return check_kernel_launch("vision_rope_2d_fp16_kernel");
}

extern "C" OnecatStatus onecat_vision_varlen_sdpa_fp16(
    const OnecatVisionSdpaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t total_tokens = desc->total_tokens;
  const int32_t num_images = desc->num_images;
  const int32_t num_heads = desc->num_heads;
  const int32_t head_dim = desc->head_dim;
  if (total_tokens < 0 || num_images < 0 || num_heads < 0 || head_dim < 0 ||
      num_heads > 65535) {
    onecat::detail::set_last_error("vision_varlen_sdpa: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (total_tokens == 0 || num_images == 0 || num_heads == 0 || head_dim == 0) {
    return ONECAT_OK;
  }
  if (head_dim > 256) {
    onecat::detail::set_last_error("vision_varlen_sdpa: head_dim > 256");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cu_seqlens == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("vision_varlen_sdpa: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_varlen_sdpa");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const float scale = (desc->softmax_scale > 0.0f)
                          ? desc->softmax_scale
                          : (1.0f / std::sqrt(static_cast<float>(head_dim)));
  const dim3 grid(static_cast<unsigned int>(ceil_div(total_tokens, 8)),
                  static_cast<unsigned int>(num_heads), 1u);
  const bool aligned16 = host_is_aligned16(desc->q) &&
                         host_is_aligned16(desc->k) &&
                         host_is_aligned16(desc->v) &&
                         host_is_aligned16(desc->output);
  const auto* qh = static_cast<const half*>(desc->q);
  const auto* kh = static_cast<const half*>(desc->k);
  const auto* vh = static_cast<const half*>(desc->v);
  auto* oh = static_cast<half*>(desc->output);

  if (aligned16) {
    if (head_dim == 64) {
      vision_varlen_sdpa_fast_kernel<64><<<grid, 256, 0, cu>>>(
          qh, kh, vh, desc->cu_seqlens, oh, total_tokens, num_images, num_heads,
          scale);
      return check_kernel_launch("vision_varlen_sdpa_fast_kernel<64>");
    }
    if (head_dim == 72) {
      vision_varlen_sdpa_fast_kernel<72><<<grid, 256, 0, cu>>>(
          qh, kh, vh, desc->cu_seqlens, oh, total_tokens, num_images, num_heads,
          scale);
      return check_kernel_launch("vision_varlen_sdpa_fast_kernel<72>");
    }
    if (head_dim == 80) {
      vision_varlen_sdpa_fast_kernel<80><<<grid, 256, 0, cu>>>(
          qh, kh, vh, desc->cu_seqlens, oh, total_tokens, num_images, num_heads,
          scale);
      return check_kernel_launch("vision_varlen_sdpa_fast_kernel<80>");
    }
    if (head_dim == 128) {
      vision_varlen_sdpa_fast_kernel<128><<<grid, 256, 0, cu>>>(
          qh, kh, vh, desc->cu_seqlens, oh, total_tokens, num_images, num_heads,
          scale);
      return check_kernel_launch("vision_varlen_sdpa_fast_kernel<128>");
    }
  }
  vision_varlen_sdpa_generic_kernel<<<grid, 256, 0, cu>>>(
      qh, kh, vh, desc->cu_seqlens, oh, total_tokens, num_images, num_heads,
      head_dim, scale);
  return check_kernel_launch("vision_varlen_sdpa_generic_kernel");
}

extern "C" OnecatStatus onecat_vision_spatial_merge_fp16(
    const OnecatVisionSpatialMergeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("vision_spatial_merge: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_images = desc->num_images;
  const int32_t num_patches = desc->num_patches;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t merge_size = desc->merge_size;
  if (num_patches < 0 || hidden_size < 0 || merge_size <= 0 ||
      (num_patches % (merge_size * merge_size)) != 0) {
    onecat::detail::set_last_error("vision_spatial_merge: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_patches == 0 || hidden_size == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("vision_spatial_merge: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_spatial_merge");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const auto* ih = static_cast<const half*>(desc->input);
  auto* oh = static_cast<half*>(desc->output);

  if (desc->grid_hw == nullptr) {
    const int64_t numel = static_cast<int64_t>(num_patches) * hidden_size;
    const bool vec8 = (numel >= 8) && host_is_aligned16(desc->input) &&
                      host_is_aligned16(desc->output);
    const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
    const int32_t blocks = static_cast<int32_t>(
        std::min<int64_t>(ceil_div<int64_t>(work, 256), 65535));
    if (vec8) {
      vision_spatial_merge_grouped_kernel<true><<<blocks, 256, 0, cu>>>(
          ih, oh, numel);
    } else {
      vision_spatial_merge_grouped_kernel<false><<<blocks, 256, 0, cu>>>(
          ih, oh, numel);
    }
    return check_kernel_launch("vision_spatial_merge_grouped_kernel");
  }

  if (desc->cu_seqlens == nullptr || num_images <= 0) {
    onecat::detail::set_last_error(
        "vision_spatial_merge: grid_hw requires cu_seqlens and num_images > 0");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_merged = num_patches / (merge_size * merge_size);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    host_is_aligned16(desc->input) &&
                    host_is_aligned16(desc->output);
  if (vec8) {
    vision_spatial_merge_grid2d_kernel<true>
        <<<static_cast<unsigned int>(num_merged), 256, 0, cu>>>(
            ih, oh, desc->grid_hw, desc->cu_seqlens, num_images, num_merged,
            hidden_size, merge_size);
  } else {
    vision_spatial_merge_grid2d_kernel<false>
        <<<static_cast<unsigned int>(num_merged), 256, 0, cu>>>(
            ih, oh, desc->grid_hw, desc->cu_seqlens, num_images, num_merged,
            hidden_size, merge_size);
  }
  return check_kernel_launch("vision_spatial_merge_grid2d_kernel");
}

extern "C" OnecatStatus onecat_vision_scatter_embed_fp16(
    const void* vision_embeds, const int32_t* vision_positions,
    void* text_embeds_inout, int32_t num_vision_tokens, int32_t num_text_tokens,
    int32_t hidden_size, OnecatStream stream) {
  if (num_vision_tokens < 0 || num_text_tokens < 0 || hidden_size < 0) {
    onecat::detail::set_last_error("vision_scatter_embed: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_vision_tokens == 0 || num_text_tokens == 0 || hidden_size == 0) {
    return ONECAT_OK;
  }
  if (vision_embeds == nullptr || vision_positions == nullptr ||
      text_embeds_inout == nullptr) {
    onecat::detail::set_last_error("vision_scatter_embed: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_scatter_embed");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    host_is_aligned16(vision_embeds) &&
                    host_is_aligned16(text_embeds_inout);
  const unsigned int grid = static_cast<unsigned int>(num_vision_tokens);
  if (vec8) {
    vision_scatter_embed_fp16_kernel<true><<<grid, 256, 0, cu>>>(
        static_cast<const half*>(vision_embeds), vision_positions,
        static_cast<half*>(text_embeds_inout), num_vision_tokens,
        num_text_tokens, hidden_size);
  } else {
    vision_scatter_embed_fp16_kernel<false><<<grid, 256, 0, cu>>>(
        static_cast<const half*>(vision_embeds), vision_positions,
        static_cast<half*>(text_embeds_inout), num_vision_tokens,
        num_text_tokens, hidden_size);
  }
  return check_kernel_launch("vision_scatter_embed_fp16_kernel");
}

namespace {
__global__ __launch_bounds__(256, 4) void vision_layerscale_add_fp16_kernel(
    half* __restrict__ res, const half* __restrict__ x,
    const half* __restrict__ gamma, int32_t num_tokens, int32_t hidden_size) {
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_size;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t col = static_cast<int32_t>(idx % hidden_size);
    const float r = __half2float(res[idx]);
    const float v = __half2float(__ldg(x + idx));
    const float g = __half2float(__ldg(gamma + col));
    res[idx] = __float2half_rn(fmaf(g, v, r));
  }
}
}  // namespace

extern "C" OnecatStatus onecat_vision_layerscale_add_fp16(
    void* residual_inout, const void* x, const void* gamma, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream) {
  if (num_tokens < 0 || hidden_size < 0) {
    onecat::detail::set_last_error("vision_layerscale_add: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || hidden_size == 0) return ONECAT_OK;
  if (residual_inout == nullptr || x == nullptr || gamma == nullptr) {
    onecat::detail::set_last_error("vision_layerscale_add: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "vision_layerscale_add");
  }
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  const int64_t total = static_cast<int64_t>(num_tokens) * hidden_size;
  const int64_t grid_n = (total + 255LL) / 256LL;
  const uint32_t blocks = (grid_n > 65535LL) ? 65535u : static_cast<uint32_t>(grid_n);
  vision_layerscale_add_fp16_kernel<<<blocks, 256, 0, cu>>>(
      static_cast<half*>(residual_inout), static_cast<const half*>(x),
      static_cast<const half*>(gamma), num_tokens, hidden_size);
  return check_kernel_launch("vision_layerscale_add_fp16_kernel");
}
