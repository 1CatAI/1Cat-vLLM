// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Norm, Activation, Residual & Embedding SM70 Kernels.
//   - onecat_embedding_lookup_fp16
//   - onecat_rms_norm_fp16          (standard & Gemma 1+w)
//   - onecat_fused_add_rms_norm_fp16 (standard & Gemma 1+w)
//   - onecat_rms_norm_gated_fp16    (exact FP32 RMSNorm * SiLU(z), std & Gemma)
//   - onecat_silu_and_mul_fp16      (vectorized + DSv4.1 SwiGLU limit clamp)
//   - onecat_sigmoid_mul_fp16
//   - onecat_add_fp16
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem ==
// 0.

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// 1. Embedding Lookup (FP16, Bounds-Checked, Vectorized float4/uint4)
// ============================================================================

template <bool Vec8>
__global__ void embedding_lookup_fp16_kernel(
    const int32_t* __restrict__ token_ids, const half* __restrict__ embed_table,
    half* __restrict__ output, int num_tokens, int hidden_size,
    int vocab_size) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) {
    return;
  }
  const int32_t tid = __ldg(token_ids + tok);
  const bool valid = (tid >= 0 && tid < vocab_size);
  half* out_row = output + static_cast<size_t>(tok) * hidden_size;

  if constexpr (Vec8) {
    const int vec_h = hidden_size >> 3;
    uint4* out_v = reinterpret_cast<uint4*>(out_row);
    if (valid) {
      const uint4* src_v = reinterpret_cast<const uint4*>(
          embed_table + static_cast<size_t>(tid) * hidden_size);
      for (int i = threadIdx.x; i < vec_h; i += blockDim.x) {
        out_v[i] = __ldg(src_v + i);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int i = threadIdx.x; i < vec_h; i += blockDim.x) {
        out_v[i] = z;
      }
    }
  } else {
    if (valid) {
      const half* src_row =
          embed_table + static_cast<size_t>(tid) * hidden_size;
      for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        out_row[i] = __ldg(src_row + i);
      }
    } else {
      const half z = __ushort_as_half(0u);
      for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        out_row[i] = z;
      }
    }
  }
}

// ============================================================================
// 2. RMSNorm FP16 (Standard & Gemma 1+w, FP32 Variance, Vectorized uint4)
// ============================================================================

__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  s = fmaf(f3.y, f3.y, s);
  return s;
}

template <bool GemmaStyle>
__device__ __forceinline__ uint4 scale_rms_u4(uint4 xv, uint4 wv,
                                              float inv_rms) {
  auto proc_pair = [inv_rms](uint32_t xb, uint32_t wb) -> uint32_t {
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
    const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
    const float w0 = GemmaStyle ? (1.0f + wf.x) : wf.x;
    const float w1 = GemmaStyle ? (1.0f + wf.y) : wf.y;
    const half2 o = __floats2half2_rn(xf.x * inv_rms * w0, xf.y * inv_rms * w1);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc_pair(xv.x, wv.x), proc_pair(xv.y, wv.y),
                    proc_pair(xv.z, wv.z), proc_pair(xv.w, wv.w));
}

template <bool GemmaStyle, bool Vec8>
__global__ __launch_bounds__(256, 4) void rms_norm_fp16_kernel(
    const half* __restrict__ input, const half* __restrict__ weight,
    half* __restrict__ output, int num_tokens, int hidden_size, float eps) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];

  const half* x_row = input + static_cast<size_t>(tok) * hidden_size;
  half* o_row = output + static_cast<size_t>(tok) * hidden_size;
  float sum_sq = 0.0f;

  if constexpr (Vec8) {
    const int vec_h = hidden_size >> 3;
    const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      sum_sq += sum_sq_u4(x_v[i]);
    }
    sum_sq = block_reduce_sum<8>(sum_sq, smem);
    const float inv_rms =
        rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    uint4* o_v = reinterpret_cast<uint4*>(o_row);
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      o_v[i] = scale_rms_u4<GemmaStyle>(x_v[i], __ldg(w_v + i), inv_rms);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      const float v = __half2float(x_row[i]);
      sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum<8>(sum_sq, smem);
    const float inv_rms =
        rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      const float v = __half2float(x_row[i]);
      const float w = __half2float(__ldg(weight + i));
      const float w_eff = GemmaStyle ? (1.0f + w) : w;
      o_row[i] = __float2half_rn(v * inv_rms * w_eff);
    }
  }
}

// ============================================================================
// 3. Fused Residual Add + RMSNorm FP16
//    residual_inout += hidden_inout; hidden_inout = rms_norm(residual_inout, w)
// ============================================================================

__device__ __forceinline__ uint4 add_u4_f32_to_fp16(uint4 a, uint4 b) {
  auto add_pair = [](uint32_t ab, uint32_t bb) -> uint32_t {
    const float2 af = __half22float2(*reinterpret_cast<const half2*>(&ab));
    const float2 bf = __half22float2(*reinterpret_cast<const half2*>(&bb));
    const half2 o = __floats2half2_rn(af.x + bf.x, af.y + bf.y);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(add_pair(a.x, b.x), add_pair(a.y, b.y), add_pair(a.z, b.z),
                    add_pair(a.w, b.w));
}

template <bool GemmaStyle, bool Vec8>
__global__ __launch_bounds__(256, 4) void fused_add_rms_norm_fp16_kernel(
    half* __restrict__ hidden_inout, half* __restrict__ residual_inout,
    const half* __restrict__ weight, int num_tokens, int hidden_size,
    float eps) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];

  half* h_row = hidden_inout + static_cast<size_t>(tok) * hidden_size;
  half* r_row = residual_inout + static_cast<size_t>(tok) * hidden_size;
  float sum_sq = 0.0f;

  if constexpr (Vec8) {
    const int vec_h = hidden_size >> 3;
    uint4* h_v = reinterpret_cast<uint4*>(h_row);
    uint4* r_v = reinterpret_cast<uint4*>(r_row);
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      const uint4 r_new = add_u4_f32_to_fp16(h_v[i], r_v[i]);
      r_v[i] = r_new;
      sum_sq += sum_sq_u4(r_new);
    }
    sum_sq = block_reduce_sum<8>(sum_sq, smem);
    const float inv_rms =
        rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      h_v[i] = scale_rms_u4<GemmaStyle>(r_v[i], __ldg(w_v + i), inv_rms);
    }
  } else {
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      const half r_new =
          __float2half_rn(__half2float(h_row[i]) + __half2float(r_row[i]));
      r_row[i] = r_new;
      const float rf = __half2float(r_new);
      sum_sq = fmaf(rf, rf, sum_sq);
    }
    sum_sq = block_reduce_sum<8>(sum_sq, smem);
    const float inv_rms =
        rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      const float rf = __half2float(r_row[i]);
      const float w = __half2float(__ldg(weight + i));
      const float w_eff = GemmaStyle ? (1.0f + w) : w;
      h_row[i] = __float2half_rn(rf * inv_rms * w_eff);
    }
  }
}

// ============================================================================
// 4. Exact Gated RMSNorm: output = RMSNorm(x, w) * SiLU(z)
//    Exact port of rmsnorm_gated_exact_sm70.cu (D=128 fast path + generic).
// ============================================================================

template <bool GemmaStyle>
__global__ __launch_bounds__(128, 6) void rms_norm_gated_d128_exact_kernel(
    const half* __restrict__ x, const half* __restrict__ z,
    const half* __restrict__ weight, half* __restrict__ output, int total_rows,
    float eps) {
  constexpr int kWarps = 4;
  const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= total_rows) {
    return;
  }

  const size_t base = static_cast<size_t>(row) * 128 + lane * 4;
  const int c0 = lane * 4 + 0;
  const int c1 = lane * 4 + 1;
  const int c2 = lane * 4 + 2;
  const int c3 = lane * 4 + 3;

  // Explicit scalar registers (zero local-memory arrays, exact left-to-right
  // sum).
  const float v0 = __half2float(x[base + 0]);
  const float v1 = __half2float(x[base + 1]);
  const float v2 = __half2float(x[base + 2]);
  const float v3 = __half2float(x[base + 3]);

  const float g0 = __half2float(z[base + 0]);
  const float g1 = __half2float(z[base + 1]);
  const float g2 = __half2float(z[base + 2]);
  const float g3 = __half2float(z[base + 3]);

  const float raw_w0 = __half2float(__ldg(weight + c0));
  const float raw_w1 = __half2float(__ldg(weight + c1));
  const float raw_w2 = __half2float(__ldg(weight + c2));
  const float raw_w3 = __half2float(__ldg(weight + c3));
  const float w0 = GemmaStyle ? __fadd_rn(1.0f, raw_w0) : raw_w0;
  const float w1 = GemmaStyle ? __fadd_rn(1.0f, raw_w1) : raw_w1;
  const float w2 = GemmaStyle ? __fadd_rn(1.0f, raw_w2) : raw_w2;
  const float w3 = GemmaStyle ? __fadd_rn(1.0f, raw_w3) : raw_w3;

  float sum = 0.0f;
  sum = __fadd_rn(sum, __fmul_rn(v0, v0));
  sum = __fadd_rn(sum, __fmul_rn(v1, v1));
  sum = __fadd_rn(sum, __fmul_rn(v2, v2));
  sum = __fadd_rn(sum, __fmul_rn(v3, v3));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xFFFFFFFFu, sum, offset));
  }
  sum = __shfl_sync(0xFFFFFFFFu, sum, 0);
  const float mean = __fmul_rn(sum, 1.0f / 128.0f);
  const float inv = rsqrtf(__fadd_rn(mean, eps));

  const float n0 = __fmul_rn(__fmul_rn(v0, inv), w0);
  const float n1 = __fmul_rn(__fmul_rn(v1, inv), w1);
  const float n2 = __fmul_rn(__fmul_rn(v2, inv), w2);
  const float n3 = __fmul_rn(__fmul_rn(v3, inv), w3);

  const float a0 = g0 / __fadd_rn(1.0f, expf(-g0));
  const float a1 = g1 / __fadd_rn(1.0f, expf(-g1));
  const float a2 = g2 / __fadd_rn(1.0f, expf(-g2));
  const float a3 = g3 / __fadd_rn(1.0f, expf(-g3));

  output[base + 0] = __float2half_rn(__fmul_rn(n0, a0));
  output[base + 1] = __float2half_rn(__fmul_rn(n1, a1));
  output[base + 2] = __float2half_rn(__fmul_rn(n2, a2));
  output[base + 3] = __float2half_rn(__fmul_rn(n3, a3));
}

template <bool GemmaStyle>
__global__ __launch_bounds__(128, 4) void rms_norm_gated_warp_generic_kernel(
    const half* __restrict__ x, const half* __restrict__ z,
    const half* __restrict__ weight, half* __restrict__ output, int total_rows,
    int head_dim, float eps) {
  constexpr int kWarps = 4;
  const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= total_rows) {
    return;
  }

  const size_t row_off = static_cast<size_t>(row) * head_dim;
  float sum = 0.0f;
  for (int c = lane; c < head_dim; c += 32) {
    const float v = __half2float(x[row_off + c]);
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  sum = warp_reduce_sum(sum);
  const float inv = rsqrtf(__fadd_rn(sum / static_cast<float>(head_dim), eps));

  for (int c = lane; c < head_dim; c += 32) {
    const float v = __half2float(x[row_off + c]);
    const float g = __half2float(z[row_off + c]);
    const float rw = __half2float(__ldg(weight + c));
    const float w_eff = GemmaStyle ? __fadd_rn(1.0f, rw) : rw;
    const float norm = __fmul_rn(__fmul_rn(v, inv), w_eff);
    const float act = g / __fadd_rn(1.0f, expf(-g));
    output[row_off + c] = __float2half_rn(__fmul_rn(norm, act));
  }
}

template <bool GemmaStyle>
__global__ __launch_bounds__(256, 4) void rms_norm_gated_block_generic_kernel(
    const half* __restrict__ x, const half* __restrict__ z,
    const half* __restrict__ weight, half* __restrict__ output, int total_rows,
    int head_dim, float eps) {
  const int row = blockIdx.x;
  if (row >= total_rows) {
    return;
  }
  __shared__ float smem[8];

  const size_t row_off = static_cast<size_t>(row) * head_dim;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < head_dim; c += 256) {
    const float v = __half2float(x[row_off + c]);
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  sum = block_reduce_sum<8>(sum, smem);
  const float inv = rsqrtf(__fadd_rn(sum / static_cast<float>(head_dim), eps));

  for (int c = threadIdx.x; c < head_dim; c += 256) {
    const float v = __half2float(x[row_off + c]);
    const float g = __half2float(z[row_off + c]);
    const float rw = __half2float(__ldg(weight + c));
    const float w_eff = GemmaStyle ? __fadd_rn(1.0f, rw) : rw;
    const float norm = __fmul_rn(__fmul_rn(v, inv), w_eff);
    const float act = g / __fadd_rn(1.0f, expf(-g));
    output[row_off + c] = __float2half_rn(__fmul_rn(norm, act));
  }
}

// ============================================================================
// 5. Vectorized SiLU * Mul (with Optional DSv4.1 SwiGLU Limit Clamp)
// ============================================================================

__device__ __forceinline__ uint32_t silu_mul_pair_u32(uint32_t gb, uint32_t ub,
                                                      float limit) {
  float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  float2 uf = __half22float2(*reinterpret_cast<const half2*>(&ub));
  apply_swiglu_limit(gf.x, uf.x, limit);
  apply_swiglu_limit(gf.y, uf.y, limit);
  const half2 o =
      __floats2half2_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
  return *reinterpret_cast<const uint32_t*>(&o);
}

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void silu_and_mul_fp16_kernel(
    const half* __restrict__ gate_up, half* __restrict__ output, int num_tokens,
    int intermediate_size, float limit) {
  const int row = blockIdx.x;
  if (row >= num_tokens) {
    return;
  }
  const half* row_in =
      gate_up + static_cast<size_t>(row) * intermediate_size * 2;
  half* row_out = output + static_cast<size_t>(row) * intermediate_size;

  if constexpr (Vec8) {
    const int vec_h = intermediate_size >> 3;
    const uint4* g_v = reinterpret_cast<const uint4*>(row_in);
    const uint4* u_v =
        reinterpret_cast<const uint4*>(row_in + intermediate_size);
    uint4* o_v = reinterpret_cast<uint4*>(row_out);
    for (int v = threadIdx.x; v < vec_h; v += blockDim.x) {
      const uint4 g4 = g_v[v];
      const uint4 u4 = u_v[v];
      o_v[v] = make_uint4(silu_mul_pair_u32(g4.x, u4.x, limit),
                          silu_mul_pair_u32(g4.y, u4.y, limit),
                          silu_mul_pair_u32(g4.z, u4.z, limit),
                          silu_mul_pair_u32(g4.w, u4.w, limit));
    }
  } else {
    for (int col = threadIdx.x; col < intermediate_size; col += blockDim.x) {
      float gate = __half2float(row_in[col]);
      float up = __half2float(row_in[intermediate_size + col]);
      apply_swiglu_limit(gate, up, limit);
      row_out[col] = __float2half_rn(silu_f32(gate) * up);
    }
  }
}

// ============================================================================
// 6. Elementwise Sigmoid Mul & Residual Add (FP16, Vectorized + Tail)
// ============================================================================

__device__ __forceinline__ uint32_t sigmoid_mul_pair_u32(uint32_t xb,
                                                         uint32_t gb) {
  const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
  const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gb));
  const half2 o =
      __floats2half2_rn(xf.x * sigmoid_f32(gf.x), xf.y * sigmoid_f32(gf.y));
  return *reinterpret_cast<const uint32_t*>(&o);
}

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void sigmoid_mul_fp16_kernel(
    const half* __restrict__ x, const half* __restrict__ gate,
    half* __restrict__ output, int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if constexpr (Vec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* gv = reinterpret_cast<const uint4*>(gate);
    uint4* ov = reinterpret_cast<uint4*>(output);
    for (int64_t i = tid; i < vec_n; i += stride) {
      const uint4 x4 = xv[i];
      const uint4 g4 = gv[i];
      ov[i] = make_uint4(
          sigmoid_mul_pair_u32(x4.x, g4.x), sigmoid_mul_pair_u32(x4.y, g4.y),
          sigmoid_mul_pair_u32(x4.z, g4.z), sigmoid_mul_pair_u32(x4.w, g4.w));
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      output[i] = __float2half_rn(__half2float(x[i]) *
                                  sigmoid_f32(__half2float(gate[i])));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      output[i] = __float2half_rn(__half2float(x[i]) *
                                  sigmoid_f32(__half2float(gate[i])));
    }
  }
}

template <bool Vec8>
__global__ __launch_bounds__(256,
                             4) void add_fp16_kernel(const half* __restrict__ a,
                                                     const half* __restrict__ b,
                                                     half* __restrict__ output,
                                                     int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if constexpr (Vec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a);
    const uint4* bv = reinterpret_cast<const uint4*>(b);
    uint4* ov = reinterpret_cast<uint4*>(output);
    for (int64_t i = tid; i < vec_n; i += stride) {
      ov[i] = add_u4_f32_to_fp16(av[i], bv[i]);
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      output[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      output[i] = __float2half_rn(__half2float(a[i]) + __half2float(b[i]));
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_embedding_lookup_fp16(
    const int32_t* token_ids, const void* embed_table, void* output,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size,
    OnecatStream stream) {
  if (num_tokens < 0 || hidden_size < 0 || vocab_size < 0) {
    onecat::detail::set_last_error(
        "onecat_embedding_lookup_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || hidden_size == 0) {
    return ONECAT_OK;
  }
  if (token_ids == nullptr || embed_table == nullptr || output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_embedding_lookup_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(embed_table) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
  if (vec8) {
    embedding_lookup_fp16_kernel<true><<<num_tokens, 256, 0, cu_stream>>>(
        token_ids, static_cast<const half*>(embed_table),
        static_cast<half*>(output), num_tokens, hidden_size, vocab_size);
  } else {
    embedding_lookup_fp16_kernel<false><<<num_tokens, 256, 0, cu_stream>>>(
        token_ids, static_cast<const half*>(embed_table),
        static_cast<half*>(output), num_tokens, hidden_size, vocab_size);
  }
  return check_kernel_launch("embedding_lookup_fp16_kernel");
}

extern "C" OnecatStatus onecat_rms_norm_fp16(const OnecatRmsNormDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_rms_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* input = desc->input;
  const void* weight = desc->weight;
  void* output = desc->output;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  if (num_tokens < 0 || hidden_size < 0) {
    onecat::detail::set_last_error("onecat_rms_norm_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || hidden_size == 0) {
    return ONECAT_OK;
  }
  if (input == nullptr || weight == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_rms_norm_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);

  const auto* x = static_cast<const half*>(input);
  const auto* w = static_cast<const half*>(weight);
  auto* o = static_cast<half*>(output);

  if (gemma_style) {
    if (vec8) {
      rms_norm_fp16_kernel<true, true><<<num_tokens, 256, 0, cu_stream>>>(
          x, w, o, num_tokens, hidden_size, eps);
    } else {
      rms_norm_fp16_kernel<true, false><<<num_tokens, 256, 0, cu_stream>>>(
          x, w, o, num_tokens, hidden_size, eps);
    }
  } else {
    if (vec8) {
      rms_norm_fp16_kernel<false, true><<<num_tokens, 256, 0, cu_stream>>>(
          x, w, o, num_tokens, hidden_size, eps);
    } else {
      rms_norm_fp16_kernel<false, false><<<num_tokens, 256, 0, cu_stream>>>(
          x, w, o, num_tokens, hidden_size, eps);
    }
  }
  return check_kernel_launch("rms_norm_fp16_kernel");
}

extern "C" OnecatStatus onecat_fused_add_rms_norm_fp16(
    const OnecatRmsNormDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_fused_add_rms_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* hidden_inout = desc->hidden_inout;
  void* residual_inout = desc->residual_inout;
  const void* weight = desc->weight;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  if (num_tokens < 0 || hidden_size < 0) {
    onecat::detail::set_last_error(
        "onecat_fused_add_rms_norm_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || hidden_size == 0) {
    return ONECAT_OK;
  }
  if (hidden_inout == nullptr || residual_inout == nullptr ||
      weight == nullptr) {
    onecat::detail::set_last_error(
        "onecat_fused_add_rms_norm_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 =
      ((hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(hidden_inout) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(residual_inout) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);

  auto* h = static_cast<half*>(hidden_inout);
  auto* r = static_cast<half*>(residual_inout);
  const auto* w = static_cast<const half*>(weight);

  if (gemma_style) {
    if (vec8) {
      fused_add_rms_norm_fp16_kernel<true, true>
          <<<num_tokens, 256, 0, cu_stream>>>(h, r, w, num_tokens, hidden_size,
                                              eps);
    } else {
      fused_add_rms_norm_fp16_kernel<true, false>
          <<<num_tokens, 256, 0, cu_stream>>>(h, r, w, num_tokens, hidden_size,
                                              eps);
    }
  } else {
    if (vec8) {
      fused_add_rms_norm_fp16_kernel<false, true>
          <<<num_tokens, 256, 0, cu_stream>>>(h, r, w, num_tokens, hidden_size,
                                              eps);
    } else {
      fused_add_rms_norm_fp16_kernel<false, false>
          <<<num_tokens, 256, 0, cu_stream>>>(h, r, w, num_tokens, hidden_size,
                                              eps);
    }
  }
  return check_kernel_launch("fused_add_rms_norm_fp16_kernel");
}

extern "C" OnecatStatus onecat_rms_norm_gated_fp16(
    const OnecatRmsNormDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_rms_norm_gated_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* x = desc->input;
  const void* z = desc->gate_z;
  const void* weight = desc->weight;
  void* output = desc->output;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_heads = desc->num_heads;
  const int32_t head_dim = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  if (num_tokens < 0 || num_heads < 0 || head_dim < 0) {
    onecat::detail::set_last_error(
        "onecat_rms_norm_gated_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || num_heads == 0 || head_dim == 0) {
    return ONECAT_OK;
  }
  if (x == nullptr || z == nullptr || weight == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_rms_norm_gated_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int total_rows = num_tokens * num_heads;
  const auto* xh = static_cast<const half*>(x);
  const auto* zh = static_cast<const half*>(z);
  const auto* wh = static_cast<const half*>(weight);
  auto* oh = static_cast<half*>(output);

  if (head_dim == 128) {
    const int blocks = ceil_div(total_rows, 4);
    if (gemma_style) {
      rms_norm_gated_d128_exact_kernel<true>
          <<<blocks, 128, 0, cu_stream>>>(xh, zh, wh, oh, total_rows, eps);
    } else {
      rms_norm_gated_d128_exact_kernel<false>
          <<<blocks, 128, 0, cu_stream>>>(xh, zh, wh, oh, total_rows, eps);
    }
    return check_kernel_launch("rms_norm_gated_d128_exact_kernel");
  }

  if (head_dim <= 512) {
    const int blocks = ceil_div(total_rows, 4);
    if (gemma_style) {
      rms_norm_gated_warp_generic_kernel<true><<<blocks, 128, 0, cu_stream>>>(
          xh, zh, wh, oh, total_rows, head_dim, eps);
    } else {
      rms_norm_gated_warp_generic_kernel<false><<<blocks, 128, 0, cu_stream>>>(
          xh, zh, wh, oh, total_rows, head_dim, eps);
    }
    return check_kernel_launch("rms_norm_gated_warp_generic_kernel");
  }

  if (gemma_style) {
    rms_norm_gated_block_generic_kernel<true>
        <<<total_rows, 256, 0, cu_stream>>>(xh, zh, wh, oh, total_rows,
                                            head_dim, eps);
  } else {
    rms_norm_gated_block_generic_kernel<false>
        <<<total_rows, 256, 0, cu_stream>>>(xh, zh, wh, oh, total_rows,
                                            head_dim, eps);
  }
  return check_kernel_launch("rms_norm_gated_block_generic_kernel");
}

extern "C" OnecatStatus onecat_silu_and_mul_fp16(
    const void* gate_up, void* output, int32_t num_tokens,
    int32_t intermediate_size, float limit, OnecatStream stream) {
  if (num_tokens < 0 || intermediate_size < 0) {
    onecat::detail::set_last_error(
        "onecat_silu_and_mul_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0 || intermediate_size == 0) {
    return ONECAT_OK;
  }
  if (gate_up == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_silu_and_mul_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((intermediate_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
  if (vec8) {
    silu_and_mul_fp16_kernel<true><<<num_tokens, 256, 0, cu_stream>>>(
        static_cast<const half*>(gate_up), static_cast<half*>(output),
        num_tokens, intermediate_size, limit);
  } else {
    silu_and_mul_fp16_kernel<false><<<num_tokens, 256, 0, cu_stream>>>(
        static_cast<const half*>(gate_up), static_cast<half*>(output),
        num_tokens, intermediate_size, limit);
  }
  return check_kernel_launch("silu_and_mul_fp16_kernel");
}

extern "C" OnecatStatus onecat_sigmoid_mul_fp16(const void* x, const void* gate,
                                                void* output, int64_t numel,
                                                OnecatStream stream) {
  if (numel < 0) {
    onecat::detail::set_last_error("onecat_sigmoid_mul_fp16: negative numel");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  if (x == nullptr || gate == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_sigmoid_mul_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = (numel >= 8) &&
                    ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
  const int threads = 256;
  const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
  const int blocks = static_cast<int>(
      std::min<int64_t>(ceil_div<int64_t>(work, threads), 65535));
  if (vec8) {
    sigmoid_mul_fp16_kernel<true><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const half*>(x), static_cast<const half*>(gate),
        static_cast<half*>(output), numel);
  } else {
    sigmoid_mul_fp16_kernel<false><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const half*>(x), static_cast<const half*>(gate),
        static_cast<half*>(output), numel);
  }
  return check_kernel_launch("sigmoid_mul_fp16_kernel");
}

extern "C" OnecatStatus onecat_add_fp16(const void* a, const void* b,
                                        void* output, int64_t numel,
                                        OnecatStream stream) {
  if (numel < 0) {
    onecat::detail::set_last_error("onecat_add_fp16: negative numel");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  if (a == nullptr || b == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_add_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "rmsnorm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = (numel >= 8) &&
                    ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
  const int threads = 256;
  const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
  const int blocks = static_cast<int>(
      std::min<int64_t>(ceil_div<int64_t>(work, threads), 65535));
  if (vec8) {
    add_fp16_kernel<true><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const half*>(a), static_cast<const half*>(b),
        static_cast<half*>(output), numel);
  } else {
    add_fp16_kernel<false><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const half*>(a), static_cast<const half*>(b),
        static_cast<half*>(output), numel);
  }
  return check_kernel_launch("add_fp16_kernel");
}

namespace {

__device__ __forceinline__ float pp_warp_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

__device__ __forceinline__ uint2 pp_f4_to_h4(float4 v, float inv_s) {
  const half2 lo = __floats2half2_rn(v.x * inv_s, v.y * inv_s);
  const half2 hi = __floats2half2_rn(v.z * inv_s, v.w * inv_s);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}

// Single-pass register-cached FP32 -> per-row FP16+FP32 scale packer (cols == 5120).
__global__ __launch_bounds__(256, 4) void tensor_pack_fp32_to_fp16_5120_kernel(
    const float* __restrict__ src_fp32, half* __restrict__ dst_fp16,
    float* __restrict__ dst_scales, int32_t num_rows) {
  __shared__ float s_wmax[8];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float4* src4 = reinterpret_cast<const float4*>(
      src_fp32 + static_cast<size_t>(row) * 5120u);
  uint2* dst4 =
      reinterpret_cast<uint2*>(dst_fp16 + static_cast<size_t>(row) * 5120u);

  const float4 v0 = __ldg(src4 + tid);
  const float4 v1 = __ldg(src4 + tid + 256);
  const float4 v2 = __ldg(src4 + tid + 512);
  const float4 v3 = __ldg(src4 + tid + 768);
  const float4 v4 = __ldg(src4 + tid + 1024);

  auto f4_amax = [](float4 v) -> float {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  };
  float amax = fmaxf(fmaxf(fmaxf(f4_amax(v0), f4_amax(v1)),
                           fmaxf(f4_amax(v2), f4_amax(v3))),
                     f4_amax(v4));
  amax = pp_warp_max(amax);
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float g = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, mask));
    }
    if (lane == 0) s_wmax[0] = g;
  }
  __syncthreads();

  const float gmax = s_wmax[0];
  const float scale = (gmax > 0.0f && isfinite(gmax)) ? (gmax * (1.0f / 32768.0f)) : 0.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) dst_scales[row] = scale;

  dst4[tid] = pp_f4_to_h4(v0, inv_s);
  dst4[tid + 256] = pp_f4_to_h4(v1, inv_s);
  dst4[tid + 512] = pp_f4_to_h4(v2, inv_s);
  dst4[tid + 768] = pp_f4_to_h4(v3, inv_s);
  dst4[tid + 1024] = pp_f4_to_h4(v4, inv_s);
}

// Generic per-row FP32 -> FP16+FP32 scale packer (cols % 4 == 0).
__global__ __launch_bounds__(256, 4) void tensor_pack_fp32_to_fp16_gen_kernel(
    const float* __restrict__ src_fp32, half* __restrict__ dst_fp16,
    float* __restrict__ dst_scales, int32_t num_rows, int32_t cols) {
  __shared__ float s_wmax[8];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t vec_cols = cols >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(
      src_fp32 + static_cast<size_t>(row) * static_cast<size_t>(cols));
  uint2* dst4 = reinterpret_cast<uint2*>(
      dst_fp16 + static_cast<size_t>(row) * static_cast<size_t>(cols));

  float amax = 0.0f;
  for (int32_t i = tid; i < vec_cols; i += 256) {
    const float4 v = __ldg(src4 + i);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                             fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  amax = pp_warp_max(amax);
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float g = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, mask));
    }
    if (lane == 0) s_wmax[0] = g;
  }
  __syncthreads();

  const float gmax = s_wmax[0];
  const float scale = (gmax > 0.0f && isfinite(gmax)) ? (gmax * (1.0f / 32768.0f)) : 0.0f;
  const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) dst_scales[row] = scale;

  for (int32_t i = tid; i < vec_cols; i += 256) {
    dst4[i] = pp_f4_to_h4(__ldg(src4 + i), inv_s);
  }
}

__global__ __launch_bounds__(256, 4) void tensor_unpack_fp16_scaled_to_fp32_kernel(
    const half* __restrict__ src_fp16, const float* __restrict__ src_scales,
    float* __restrict__ dst_fp32, int32_t num_rows, int32_t cols) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_cols = cols >> 2;
  const float sc = __ldg(src_scales + row);
  const uint2* src4 = reinterpret_cast<const uint2*>(
      src_fp16 + static_cast<size_t>(row) * static_cast<size_t>(cols));
  float4* dst4 = reinterpret_cast<float4*>(
      dst_fp32 + static_cast<size_t>(row) * static_cast<size_t>(cols));

  for (int32_t i = tid; i < vec_cols; i += 256) {
    const uint2 h = __ldg(src4 + i);
    const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    dst4[i] = make_float4(lo.x * sc, lo.y * sc, hi.x * sc, hi.y * sc);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_tensor_pack_fp32_to_fp16_scaled(
    const float* src_fp32, void* dst_fp16, float* dst_scales, int32_t num_rows,
    int32_t cols, OnecatStream stream) {
  if (num_rows < 0 || cols <= 0 || (cols & 3) != 0) {
    onecat::detail::set_last_error(
        "onecat_tensor_pack_fp32_to_fp16_scaled: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  if (src_fp32 == nullptr || dst_fp16 == nullptr || dst_scales == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tensor_pack_fp32_to_fp16_scaled: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_tensor_pack_fp32_to_fp16_scaled");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (cols == 5120) {
    tensor_pack_fp32_to_fp16_5120_kernel<<<static_cast<unsigned>(num_rows), 256,
                                           0, cu_stream>>>(
        src_fp32, static_cast<half*>(dst_fp16), dst_scales, num_rows);
  } else {
    tensor_pack_fp32_to_fp16_gen_kernel<<<static_cast<unsigned>(num_rows), 256,
                                          0, cu_stream>>>(
        src_fp32, static_cast<half*>(dst_fp16), dst_scales, num_rows, cols);
  }
  return check_kernel_launch("tensor_pack_fp32_to_fp16_scaled");
}

extern "C" OnecatStatus onecat_tensor_unpack_fp16_scaled_to_fp32(
    const void* src_fp16, const float* src_scales, float* dst_fp32,
    int32_t num_rows, int32_t cols, OnecatStream stream) {
  if (num_rows < 0 || cols <= 0 || (cols & 3) != 0) {
    onecat::detail::set_last_error(
        "onecat_tensor_unpack_fp16_scaled_to_fp32: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  if (src_fp16 == nullptr || src_scales == nullptr || dst_fp32 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_tensor_unpack_fp16_scaled_to_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_tensor_unpack_fp16_scaled_to_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  tensor_unpack_fp16_scaled_to_fp32_kernel<<<static_cast<unsigned>(num_rows),
                                             256, 0, cu_stream>>>(
      static_cast<const half*>(src_fp16), src_scales, dst_fp32, num_rows, cols);
  return check_kernel_launch("tensor_unpack_fp16_scaled_to_fp32");
}
