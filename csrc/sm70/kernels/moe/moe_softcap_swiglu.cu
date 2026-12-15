// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — SM70 Softcapped SwiGLU MoE Kernels (NVFP4 RAW & Dense FP16/BF16).
// Exact formula (matches v1.6.1 ops/moe_ref.py:114-121):
//   y = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
//   (uncapped `g` inside `sigmoid(g)`!).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory spills (lmem == 0), regs <= 128, CUDA-Graph safe.

#include "../common/sm70_common.cuh"
#include "skinny_moe_nvfp4_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::bf16_bits_to_f32;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1_raw_byte_h2;
using onecat::sm70::fp8_e4m3_to_half2_dup;
using onecat::sm70::resolve_device;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int32_t kSoftcapPrefillMinTokens = 16;
constexpr int32_t kSoftcapCublasMinExpertCnt = 16;
constexpr int32_t kSoftcapMaxChunkM = 512;

__device__ __forceinline__ float softcapped_swiglu_f32(float g, float u,
                                                       float gate_cap,
                                                       float up_cap) {
  const float gf = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
  const float uf = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
  return gf * sigmoid_f32(g) * uf;
}

// ============================================================================
// 1. NVFP4 RAW Softcapped SwiGLU MoE
//    w13_codes:  [E, 2*I, H/2] uint8 (first I = gate, next I = up)
//    w13_scales: [E, 2*I, H/16] FP8 E4M3FN
//    w2_codes:   [E, H, I/2] uint8
//    w2_scales:  [E, H, I/16] FP8 E4M3FN
// ============================================================================

__device__ __forceinline__ float dot_nvfp4_raw_group16(
    const uint8_t* __restrict__ code_row, const uint8_t* __restrict__ scale_row,
    const half* __restrict__ x_row, int32_t g) {
  const half2 sc_h2 = fp8_e4m3_to_half2_dup(scale_row[g]);
  const uint2 packed =
      *reinterpret_cast<const uint2*>(code_row + static_cast<int64_t>(g) * 8LL);
  const auto* x_h2 =
      reinterpret_cast<const half2*>(x_row + static_cast<int64_t>(g) * 16LL);

  const uint32_t w0 = packed.x;
  const uint32_t w1 = packed.y;
  float acc = 0.0f;

  {
    const float2 wf = __half22float2(
        dequant_e2m1_raw_byte_h2(static_cast<uint8_t>(w0 & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[0]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 8) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[1]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 16) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[2]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 24) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[3]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(
        dequant_e2m1_raw_byte_h2(static_cast<uint8_t>(w1 & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[4]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 8) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[5]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 16) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[6]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  {
    const float2 wf = __half22float2(dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 24) & 0xFFu), sc_h2));
    const float2 xf = __half22float2(x_h2[7]);
    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
  }
  return acc;
}

__global__ __launch_bounds__(128, 2) void moe_nvfp4_w13_softcap_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales, float w13_gscale_host,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= inter_size) {
    return;
  }

  const int32_t tok = slot / top_k;
  const int32_t eid = expert_ids[slot];
  if (eid < 0 || eid >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int32_t k_bytes = hidden_size >> 1;
  const int32_t groups_k16 = hidden_size >> 4;
  const int64_t exp_code_base =
      static_cast<int64_t>(eid) * (2LL * inter_size) * k_bytes;
  const int64_t exp_scale_base =
      static_cast<int64_t>(eid) * (2LL * inter_size) * groups_k16;

  const uint8_t* g_code = w13_codes + exp_code_base +
                          static_cast<int64_t>(col) * k_bytes;
  const uint8_t* u_code = w13_codes + exp_code_base +
                          static_cast<int64_t>(inter_size + col) * k_bytes;
  const uint8_t* g_scale = w13_scales + exp_scale_base +
                           static_cast<int64_t>(col) * groups_k16;
  const uint8_t* u_scale = w13_scales + exp_scale_base +
                           static_cast<int64_t>(inter_size + col) * groups_k16;
  const half* x_row = hidden + static_cast<int64_t>(tok) * hidden_size;

  float dot_g = 0.0f;
  float dot_u = 0.0f;
  for (int32_t g = lane; g < groups_k16; g += 32) {
    dot_g += dot_nvfp4_raw_group16(g_code, g_scale, x_row, g);
    dot_u += dot_nvfp4_raw_group16(u_code, u_scale, x_row, g);
  }
  dot_g = warp_reduce_sum(dot_g);
  dot_u = warp_reduce_sum(dot_u);

  if (lane == 0) {
    const float gs =
        (w13_gscales != nullptr) ? w13_gscales[eid] : w13_gscale_host;
    const float out_v =
        softcapped_swiglu_f32(dot_g * gs, dot_u * gs, gate_cap, up_cap);
    inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
        __float2half_rn(out_v);
  }
}

__global__ __launch_bounds__(128, 2) void moe_nvfp4_w2_reduce_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_gscales,
    float w2_gscale_host, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, half* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= hidden_size) {
    return;
  }

  const int32_t i_bytes = inter_size >> 1;
  const int32_t groups_i16 = inter_size >> 4;
  float total = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = tok * top_k + k;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || eid >= num_experts) {
      continue;
    }
    const float ew = expert_weights[slot];
    const float gs = (w2_gscales != nullptr) ? w2_gscales[eid] : w2_gscale_host;
    const uint8_t* w_code =
        w2_codes +
        (static_cast<int64_t>(eid) * hidden_size + col) * i_bytes;
    const uint8_t* w_scale =
        w2_scales +
        (static_cast<int64_t>(eid) * hidden_size + col) * groups_i16;
    const half* x_row = inter_slots + static_cast<int64_t>(slot) * inter_size;

    float dot = 0.0f;
    for (int32_t g = lane; g < groups_i16; g += 32) {
      dot += dot_nvfp4_raw_group16(w_code, w_scale, x_row, g);
    }
    dot = warp_reduce_sum(dot);
    total = fmaf(dot, gs * ew, total);
  }

  if (lane == 0) {
    output[static_cast<int64_t>(tok) * hidden_size + col] =
        __float2half_rn(total);
  }
}

// ============================================================================
// 2. Dense FP16 / BF16 Softcapped SwiGLU MoE (covers MXFP8-predecoded layers)
// ============================================================================

template <bool kWeightBf16>
__device__ __forceinline__ float load_dense_weight_f32(
    const uint16_t* __restrict__ ptr, int64_t idx) {
  if constexpr (kWeightBf16) {
    return bf16_bits_to_f32(ptr[idx]);
  } else {
    return __half2float(__ushort_as_half(ptr[idx]));
  }
}

template <bool kWeightBf16>
__global__ __launch_bounds__(128, 2) void moe_dense_w13_softcap_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= inter_size) {
    return;
  }

  const int32_t tok = slot / top_k;
  const int32_t eid = expert_ids[slot];
  if (eid < 0 || eid >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int64_t exp_base =
      static_cast<int64_t>(eid) * (2LL * inter_size) * hidden_size;
  const uint16_t* wg = w13 + exp_base + static_cast<int64_t>(col) * hidden_size;
  const uint16_t* wu =
      w13 + exp_base + static_cast<int64_t>(inter_size + col) * hidden_size;
  const half* x_row = hidden + static_cast<int64_t>(tok) * hidden_size;

  float dot_g = 0.0f;
  float dot_u = 0.0f;
  for (int32_t k = lane; k < hidden_size; k += 32) {
    const float xv = __half2float(x_row[k]);
    dot_g = fmaf(load_dense_weight_f32<kWeightBf16>(wg, k), xv, dot_g);
    dot_u = fmaf(load_dense_weight_f32<kWeightBf16>(wu, k), xv, dot_u);
  }
  dot_g = warp_reduce_sum(dot_g);
  dot_u = warp_reduce_sum(dot_u);

  if (lane == 0) {
    inter_slots[static_cast<int64_t>(slot) * inter_size + col] =
        __float2half_rn(softcapped_swiglu_f32(dot_g, dot_u, gate_cap, up_cap));
  }
}

template <bool kWeightBf16>
__global__ __launch_bounds__(128, 2) void moe_dense_w2_softcap_reduce_kernel(
    const half* __restrict__ inter_slots, const uint16_t* __restrict__ w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t inter_size, bool out_fp32) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (col >= hidden_size) {
    return;
  }

  float total = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = tok * top_k + k;
    const int32_t eid = expert_ids[slot];
    if (eid < 0 || eid >= num_experts) {
      continue;
    }
    const float ew = expert_weights[slot];
    const uint16_t* w_row =
        w2 + (static_cast<int64_t>(eid) * hidden_size + col) * inter_size;
    const half* x_row = inter_slots + static_cast<int64_t>(slot) * inter_size;
    float dot = 0.0f;
    for (int32_t i = lane; i < inter_size; i += 32) {
      dot = fmaf(load_dense_weight_f32<kWeightBf16>(w_row, i),
                 __half2float(x_row[i]), dot);
    }
    dot = warp_reduce_sum(dot);
    total = fmaf(dot, ew, total);
  }

  if (lane == 0) {
    const int64_t out_idx = static_cast<int64_t>(tok) * hidden_size + col;
    if (out_fp32) {
      static_cast<float*>(output)[out_idx] = total;
    } else {
      static_cast<half*>(output)[out_idx] = __float2half_rn(total);
    }
  }
}

// ============================================================================
// 3. Grouped TensorCore Prefill Helpers (cuBLAS FP16 TC + Fused Softcap-SwiGLU)
// ============================================================================

__global__ __launch_bounds__(256, 4) void softcap_count_experts_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t total_slots, int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total_slots) {
    const int32_t e = __ldg(expert_ids + idx);
    if (e >= 0 && e < num_experts) {
      atomicAdd(counts + e, 1);
    }
  }
}

__global__ __launch_bounds__(32, 1) void softcap_prefix_sum_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t num_experts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int32_t acc = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      offsets[e] = acc;
      cursors[e] = acc;
      acc += counts[e];
    }
    offsets[num_experts] = acc;
  }
}

__global__ __launch_bounds__(256, 4) void softcap_scatter_slots_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_slots, int32_t total_slots,
    int32_t num_experts) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (slot < total_slots) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(cursors + e, 1);
      sorted_slots[pos] = slot;
    }
  }
}

__global__ __launch_bounds__(256, 4) void softcap_gather_rows_fp16_kernel(
    const half* __restrict__ hidden, const int32_t* __restrict__ sorted_slots,
    half* __restrict__ dst_rows, int32_t count, int32_t top_k,
    int32_t hidden_size) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  if (r >= count) {
    return;
  }
  const int32_t tok = __ldg(sorted_slots + r) / top_k;
  const half* src = hidden + static_cast<int64_t>(tok) * hidden_size;
  half* dst = dst_rows + static_cast<int64_t>(r) * hidden_size;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (col < hidden_size) {
    dst[col] = __ldg(src + col);
  }
}

__global__ __launch_bounds__(256, 4) void softcap_swiglu_f32_to_fp16_kernel(
    const float* __restrict__ w13_f32, const float* __restrict__ w13_gscales,
    float w13_gscale_host, half* __restrict__ inter_dst, int32_t eid,
    int32_t count, int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r >= count || col >= inter_size) {
    return;
  }
  const float gs =
      (w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host;
  const int64_t row_base = static_cast<int64_t>(r) * (2LL * inter_size);
  const float g = w13_f32[row_base + col] * gs;
  const float u = w13_f32[row_base + inter_size + col] * gs;
  inter_dst[static_cast<int64_t>(r) * inter_size + col] =
      __float2half_rn(softcapped_swiglu_f32(g, u, gate_cap, up_cap));
}

__global__ __launch_bounds__(256, 4) void softcap_scatter_add_f32_kernel(
    const float* __restrict__ y_f32, const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ w2_gscales, float w2_gscale_host,
    float* __restrict__ out_f32, int32_t eid, int32_t count, int32_t top_k,
    int32_t hidden_size) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r >= count || col >= hidden_size) {
    return;
  }
  const int32_t slot = __ldg(sorted_slots + r);
  const int32_t tok = slot / top_k;
  const float gs =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host;
  const float ew = __ldg(expert_weights + slot) * gs;
  atomicAdd(out_f32 + static_cast<int64_t>(tok) * hidden_size + col,
            y_f32[static_cast<int64_t>(r) * hidden_size + col] * ew);
}

__global__ __launch_bounds__(256, 4) void softcap_f32_to_fp16_kernel(
    const float* __restrict__ src, half* __restrict__ dst, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    dst[i] = __float2half_rn(src[i]);
  }
}

__global__ __launch_bounds__(256, 4) void softcap_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src_bf16, half* __restrict__ dst_fp16,
    size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    dst_fp16[i] = __float2half_rn(bf16_bits_to_f32(__ldg(src_bf16 + i)));
  }
}

__global__ __launch_bounds__(256, 4) void softcap_dequant_nvfp4_raw_to_fp16_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    half* __restrict__ dst_fp16, size_t total_groups) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       g < total_groups; g += stride) {
    const half2 sc_h2 = fp8_e4m3_to_half2_dup(__ldg(scales + g));
    const uint2 packed =
        __ldg(reinterpret_cast<const uint2*>(codes + g * 8u));
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    const half2 h0 =
        dequant_e2m1_raw_byte_h2(static_cast<uint8_t>(w0 & 0xFFu), sc_h2);
    const half2 h1 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 8) & 0xFFu), sc_h2);
    const half2 h2 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 16) & 0xFFu), sc_h2);
    const half2 h3 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w0 >> 24) & 0xFFu), sc_h2);
    const half2 h4 =
        dequant_e2m1_raw_byte_h2(static_cast<uint8_t>(w1 & 0xFFu), sc_h2);
    const half2 h5 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 8) & 0xFFu), sc_h2);
    const half2 h6 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 16) & 0xFFu), sc_h2);
    const half2 h7 = dequant_e2m1_raw_byte_h2(
        static_cast<uint8_t>((w1 >> 24) & 0xFFu), sc_h2);
    uint4 out0, out1;
    out0.x = *reinterpret_cast<const uint32_t*>(&h0);
    out0.y = *reinterpret_cast<const uint32_t*>(&h1);
    out0.z = *reinterpret_cast<const uint32_t*>(&h2);
    out0.w = *reinterpret_cast<const uint32_t*>(&h3);
    out1.x = *reinterpret_cast<const uint32_t*>(&h4);
    out1.y = *reinterpret_cast<const uint32_t*>(&h5);
    out1.z = *reinterpret_cast<const uint32_t*>(&h6);
    out1.w = *reinterpret_cast<const uint32_t*>(&h7);
    auto* dst_u4 = reinterpret_cast<uint4*>(dst_fp16 + g * 16u);
    dst_u4[0] = out0;
    dst_u4[1] = out1;
  }
}

template <bool kWeightBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w13_softcap_slice_kernel(
    const half* __restrict__ hidden, const uint16_t* __restrict__ w13_e,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_dst,
    int32_t count, int32_t top_k, int32_t hidden_size, int32_t inter_size,
    float gate_cap, float up_cap) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (r >= count || col >= inter_size) {
    return;
  }
  const int32_t tok = __ldg(sorted_slots + r) / top_k;
  const half* x_row = hidden + static_cast<int64_t>(tok) * hidden_size;
  const uint16_t* wg = w13_e + static_cast<int64_t>(col) * hidden_size;
  const uint16_t* wu =
      w13_e + static_cast<int64_t>(inter_size + col) * hidden_size;
  float dot_g = 0.0f;
  float dot_u = 0.0f;
  for (int32_t k = lane; k < hidden_size; k += 32) {
    const float xv = __half2float(__ldg(x_row + k));
    dot_g = fmaf(load_dense_weight_f32<kWeightBf16>(wg, k), xv, dot_g);
    dot_u = fmaf(load_dense_weight_f32<kWeightBf16>(wu, k), xv, dot_u);
  }
  dot_g = warp_reduce_sum(dot_g);
  dot_u = warp_reduce_sum(dot_u);
  if (lane == 0) {
    inter_dst[static_cast<int64_t>(r) * inter_size + col] =
        __float2half_rn(softcapped_swiglu_f32(dot_g, dot_u, gate_cap, up_cap));
  }
}

template <bool kWeightBf16>
__global__ __launch_bounds__(128, 4) void moe_dense_w2_softcap_slice_kernel(
    const half* __restrict__ inter_src, const uint16_t* __restrict__ w2_e,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights, float* __restrict__ out_f32,
    int32_t count, int32_t top_k, int32_t hidden_size, int32_t inter_size) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (r >= count || col >= hidden_size) {
    return;
  }
  const int32_t slot = __ldg(sorted_slots + r);
  const int32_t tok = slot / top_k;
  const float ew = __ldg(expert_weights + slot);
  const half* a_row = inter_src + static_cast<int64_t>(r) * inter_size;
  const uint16_t* w_row = w2_e + static_cast<int64_t>(col) * inter_size;
  float dot = 0.0f;
  for (int32_t i = lane; i < inter_size; i += 32) {
    dot = fmaf(load_dense_weight_f32<kWeightBf16>(w_row, i),
               __half2float(__ldg(a_row + i)), dot);
  }
  dot = warp_reduce_sum(dot);
  if (lane == 0) {
    atomicAdd(out_f32 + static_cast<int64_t>(tok) * hidden_size + col,
              dot * ew);
  }
}

__global__ __launch_bounds__(128, 4) void moe_nvfp4_w13_softcap_slice_kernel(
    const half* __restrict__ hidden, const uint8_t* __restrict__ w13_c_e,
    const uint8_t* __restrict__ w13_s_e, const float* __restrict__ w13_gscales,
    float w13_gscale_host, const int32_t* __restrict__ sorted_slots,
    half* __restrict__ inter_dst, int32_t eid, int32_t count, int32_t top_k,
    int32_t hidden_size, int32_t inter_size, float gate_cap, float up_cap) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (r >= count || col >= inter_size) {
    return;
  }
  const int32_t tok = __ldg(sorted_slots + r) / top_k;
  const int32_t k_bytes = hidden_size >> 1;
  const int32_t groups_k16 = hidden_size >> 4;
  const uint8_t* g_code = w13_c_e + static_cast<int64_t>(col) * k_bytes;
  const uint8_t* u_code =
      w13_c_e + static_cast<int64_t>(inter_size + col) * k_bytes;
  const uint8_t* g_scale = w13_s_e + static_cast<int64_t>(col) * groups_k16;
  const uint8_t* u_scale =
      w13_s_e + static_cast<int64_t>(inter_size + col) * groups_k16;
  const half* x_row = hidden + static_cast<int64_t>(tok) * hidden_size;
  float dot_g = 0.0f;
  float dot_u = 0.0f;
  for (int32_t g = lane; g < groups_k16; g += 32) {
    dot_g += dot_nvfp4_raw_group16(g_code, g_scale, x_row, g);
    dot_u += dot_nvfp4_raw_group16(u_code, u_scale, x_row, g);
  }
  dot_g = warp_reduce_sum(dot_g);
  dot_u = warp_reduce_sum(dot_u);
  if (lane == 0) {
    const float gs =
        (w13_gscales != nullptr) ? __ldg(w13_gscales + eid) : w13_gscale_host;
    inter_dst[static_cast<int64_t>(r) * inter_size + col] = __float2half_rn(
        softcapped_swiglu_f32(dot_g * gs, dot_u * gs, gate_cap, up_cap));
  }
}

__global__ __launch_bounds__(128, 4) void moe_nvfp4_w2_softcap_slice_kernel(
    const half* __restrict__ inter_src, const uint8_t* __restrict__ w2_c_e,
    const uint8_t* __restrict__ w2_s_e, const float* __restrict__ w2_gscales,
    float w2_gscale_host, const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights, float* __restrict__ out_f32,
    int32_t eid, int32_t count, int32_t top_k, int32_t hidden_size,
    int32_t inter_size) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 4 + warp;
  if (r >= count || col >= hidden_size) {
    return;
  }
  const int32_t slot = __ldg(sorted_slots + r);
  const int32_t tok = slot / top_k;
  const float ew = __ldg(expert_weights + slot);
  const float gs =
      (w2_gscales != nullptr) ? __ldg(w2_gscales + eid) : w2_gscale_host;
  const int32_t i_bytes = inter_size >> 1;
  const int32_t groups_i16 = inter_size >> 4;
  const uint8_t* w_code = w2_c_e + static_cast<int64_t>(col) * i_bytes;
  const uint8_t* w_scale = w2_s_e + static_cast<int64_t>(col) * groups_i16;
  const half* a_row = inter_src + static_cast<int64_t>(r) * inter_size;
  float dot = 0.0f;
  for (int32_t g = lane; g < groups_i16; g += 32) {
    dot += dot_nvfp4_raw_group16(w_code, w_scale, a_row, g);
  }
  dot = warp_reduce_sum(dot);
  if (lane == 0) {
    atomicAdd(out_f32 + static_cast<int64_t>(tok) * hidden_size + col,
              dot * gs * ew);
  }
}

OnecatStatus cublas_gemm_f16_tn_f32(cublasHandle_t handle, int32_t n, int32_t m,
                                    int32_t k, const half* b_nk,
                                    const half* a_mk, float* c_mn) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasStatus_t cst = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b_nk, CUDA_R_16F, k,
      a_mk, CUDA_R_16F, k, &beta, c_mn, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cst == CUBLAS_STATUS_NOT_SUPPORTED) {
    cst = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, b_nk,
                       CUDA_R_16F, k, a_mk, CUDA_R_16F, k, &beta, c_mn,
                       CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }
  return onecat::detail::check_cublas(cst, __FILE__, __LINE__);
}

bool stream_is_capturing(cudaStream_t cu_stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess) &&
         (cap != cudaStreamCaptureStatusNone);
}

OnecatStatus try_nvfp4_softcap_prefill(OnecatSession sess,
                                       const OnecatMoeNvfp4SoftcapDesc* desc,
                                       cudaStream_t cu_stream, bool& handled) {
  handled = false;
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t tk = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * tk;
  if (M < kSoftcapPrefillMinTokens || sess == nullptr ||
      stream_is_capturing(cu_stream)) {
    return ONECAT_OK;
  }
  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  if (handle == nullptr) {
    return ONECAT_OK;
  }

  const size_t inter_b = align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t out_f32_b = align_up_size(static_cast<size_t>(M) * H * sizeof(float), 256u);
  const size_t cnt_b = align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t off_b = align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u);
  const size_t sorted_b = align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t w_deq_elems = std::max(static_cast<size_t>(2 * I) * H,
                                      static_cast<size_t>(H) * I);
  const size_t w_deq_b = align_up_size(w_deq_elems * sizeof(half), 256u);
  const size_t fixed_b =
      inter_b + out_f32_b + 2u * cnt_b + off_b + sorted_b + w_deq_b;
  const size_t row_bytes =
      static_cast<size_t>(H) * sizeof(half) +
      std::max(static_cast<size_t>(2 * I), static_cast<size_t>(H)) *
          sizeof(float);
  if (desc->workspace_bytes <= fixed_b + 512u) {
    return ONECAT_OK;
  }
  const size_t avail = desc->workspace_bytes - fixed_b - 512u;
  const int32_t max_chunk_m = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(kSoftcapMaxChunkM),
      std::min<size_t>(static_cast<size_t>(S), avail / row_bytes)));
  if (max_chunk_m < kSoftcapCublasMinExpertCnt) {
    return ONECAT_OK;
  }

  handled = true;
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t pos = 0;
  auto* inter_sorted = reinterpret_cast<half*>(ws + pos);
  pos += inter_b;
  auto* out_f32 = reinterpret_cast<float*>(ws + pos);
  pos += out_f32_b;
  auto* counts = reinterpret_cast<int32_t*>(ws + pos);
  pos += cnt_b;
  auto* offsets = reinterpret_cast<int32_t*>(ws + pos);
  pos += off_b;
  auto* cursors = reinterpret_cast<int32_t*>(ws + pos);
  pos += cnt_b;
  auto* sorted_slots = reinterpret_cast<int32_t*>(ws + pos);
  pos += sorted_b;
  auto* w_deq = reinterpret_cast<half*>(ws + pos);
  pos += w_deq_b;
  auto* x_chunk = reinterpret_cast<half*>(ws + pos);
  pos += align_up_size(static_cast<size_t>(max_chunk_m) * H * sizeof(half), 256u);
  auto* tmp_f32 = reinterpret_cast<float*>(ws + pos);

  ONECAT_CUDA_CHECK(cudaMemsetAsync(
      out_f32, 0, static_cast<size_t>(M) * H * sizeof(float), cu_stream));
  ONECAT_CUDA_CHECK(cudaMemsetAsync(
      counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream));

  const int32_t slot_blks = ceil_div(S, 256);
  softcap_count_experts_kernel<<<slot_blks, 256, 0, cu_stream>>>(
      desc->expert_ids, counts, S, E);
  softcap_prefix_sum_kernel<<<1, 32, 0, cu_stream>>>(counts, offsets, cursors, E);
  softcap_scatter_slots_kernel<<<slot_blks, 256, 0, cu_stream>>>(
      desc->expert_ids, cursors, sorted_slots, S, E);
  OnecatStatus st = check_kernel_launch("softcap_group_slots(nvfp4)");
  if (st != ONECAT_OK) return st;

  std::vector<int32_t> h_offsets(static_cast<size_t>(E) + 1u, 0);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(
      h_offsets.data(), offsets,
      (static_cast<size_t>(E) + 1u) * sizeof(int32_t), cudaMemcpyDeviceToHost,
      cu_stream));
  ONECAT_CUDA_CHECK(cudaStreamSynchronize(cu_stream));
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu_stream));

  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13_c = static_cast<const uint8_t*>(desc->w13_codes);
  const auto* w13_s = static_cast<const uint8_t*>(desc->w13_scales);
  const auto* w2_c = static_cast<const uint8_t*>(desc->w2_codes);
  const auto* w2_s = static_cast<const uint8_t*>(desc->w2_scales);
  const size_t w13_c_stride = static_cast<size_t>(2 * I) * (H >> 1);
  const size_t w13_s_stride = static_cast<size_t>(2 * I) * (H >> 4);
  const size_t w2_c_stride = static_cast<size_t>(H) * (I >> 1);
  const size_t w2_s_stride = static_cast<size_t>(H) * (I >> 4);

  for (int32_t e = 0; e < E; ++e) {
    const int32_t beg = h_offsets[static_cast<size_t>(e)];
    const int32_t cnt = h_offsets[static_cast<size_t>(e) + 1u] - beg;
    if (cnt <= 0) continue;

    const uint8_t* w13_ce = w13_c + static_cast<size_t>(e) * w13_c_stride;
    const uint8_t* w13_se = w13_s + static_cast<size_t>(e) * w13_s_stride;
    const uint8_t* w2_ce = w2_c + static_cast<size_t>(e) * w2_c_stride;
    const uint8_t* w2_se = w2_s + static_cast<size_t>(e) * w2_s_stride;

    if (cnt < kSoftcapCublasMinExpertCnt) {
      moe_nvfp4_w13_softcap_slice_kernel<<<
          dim3(static_cast<uint32_t>(cnt),
               static_cast<uint32_t>(ceil_div(I, 4))),
          128, 0, cu_stream>>>(
          hidden, w13_ce, w13_se, desc->w13_gscales,
          desc->w13_global_scale_host, sorted_slots + beg,
          inter_sorted + static_cast<size_t>(beg) * I, e, cnt, tk, H, I,
          desc->gate_softcap, desc->up_softcap);
      st = check_kernel_launch("moe_nvfp4_w13_softcap_slice_kernel");
      if (st != ONECAT_OK) return st;

      moe_nvfp4_w2_softcap_slice_kernel<<<
          dim3(static_cast<uint32_t>(cnt),
               static_cast<uint32_t>(ceil_div(H, 4))),
          128, 0, cu_stream>>>(
          inter_sorted + static_cast<size_t>(beg) * I, w2_ce, w2_se,
          desc->w2_gscales, desc->w2_global_scale_host, sorted_slots + beg,
          desc->expert_weights, out_f32, e, cnt, tk, H, I);
      st = check_kernel_launch("moe_nvfp4_w2_softcap_slice_kernel");
      if (st != ONECAT_OK) return st;
      continue;
    }

    const unsigned deq13_blks = static_cast<unsigned>(
        std::min<size_t>(ceil_div<size_t>(w13_s_stride, 256u), 65535u));
    softcap_dequant_nvfp4_raw_to_fp16_kernel<<<deq13_blks, 256, 0, cu_stream>>>(
        w13_ce, w13_se, w_deq, w13_s_stride);
    st = check_kernel_launch("softcap_dequant_nvfp4_raw_to_fp16_kernel(w13)");
    if (st != ONECAT_OK) return st;

    for (int32_t off = 0; off < cnt; off += max_chunk_m) {
      const int32_t cm = std::min(max_chunk_m, cnt - off);
      softcap_gather_rows_fp16_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(H, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(hidden, sorted_slots + beg + off, x_chunk, cm,
                               tk, H);
      st = cublas_gemm_f16_tn_f32(handle, 2 * I, cm, H, w_deq, x_chunk, tmp_f32);
      if (st != ONECAT_OK) return st;
      softcap_swiglu_f32_to_fp16_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(I, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(
          tmp_f32, desc->w13_gscales, desc->w13_global_scale_host,
          inter_sorted + static_cast<size_t>(beg + off) * I, e, cm, I,
          desc->gate_softcap, desc->up_softcap);
      st = check_kernel_launch("softcap_swiglu_f32_to_fp16_kernel(nvfp4)");
      if (st != ONECAT_OK) return st;
    }

    const unsigned deq2_blks = static_cast<unsigned>(
        std::min<size_t>(ceil_div<size_t>(w2_s_stride, 256u), 65535u));
    softcap_dequant_nvfp4_raw_to_fp16_kernel<<<deq2_blks, 256, 0, cu_stream>>>(
        w2_ce, w2_se, w_deq, w2_s_stride);
    st = check_kernel_launch("softcap_dequant_nvfp4_raw_to_fp16_kernel(w2)");
    if (st != ONECAT_OK) return st;

    for (int32_t off = 0; off < cnt; off += max_chunk_m) {
      const int32_t cm = std::min(max_chunk_m, cnt - off);
      st = cublas_gemm_f16_tn_f32(
          handle, H, cm, I, w_deq,
          inter_sorted + static_cast<size_t>(beg + off) * I, tmp_f32);
      if (st != ONECAT_OK) return st;
      softcap_scatter_add_f32_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(H, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(tmp_f32, sorted_slots + beg + off,
                               desc->expert_weights, desc->w2_gscales,
                               desc->w2_global_scale_host, out_f32, e, cm, tk,
                               H);
      st = check_kernel_launch("softcap_scatter_add_f32_kernel(nvfp4)");
      if (st != ONECAT_OK) return st;
    }
  }

  const size_t out_numel = static_cast<size_t>(M) * H;
  const unsigned cast_blks = static_cast<unsigned>(
      std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
  softcap_f32_to_fp16_kernel<<<cast_blks, 256, 0, cu_stream>>>(
      out_f32, static_cast<half*>(desc->output), out_numel);
  return check_kernel_launch("softcap_f32_to_fp16_kernel(nvfp4)");
}

OnecatStatus try_dense_softcap_prefill(OnecatSession sess,
                                       const OnecatMoeDenseSoftcapDesc* desc,
                                       cudaStream_t cu_stream, bool& handled) {
  handled = false;
  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t tk = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int32_t S = M * tk;
  if (M < kSoftcapPrefillMinTokens || sess == nullptr ||
      stream_is_capturing(cu_stream)) {
    return ONECAT_OK;
  }
  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  if (handle == nullptr) {
    return ONECAT_OK;
  }

  const bool is_bf16 = (desc->weight_dtype == ONECAT_DTYPE_BF16);
  const size_t inter_b = align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t out_f32_b =
      desc->out_fp32
          ? 0u
          : align_up_size(static_cast<size_t>(M) * H * sizeof(float), 256u);
  const size_t cnt_b = align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t off_b = align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u);
  const size_t sorted_b = align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t w_deq_elems = is_bf16
                                 ? std::max(static_cast<size_t>(2 * I) * H,
                                            static_cast<size_t>(H) * I)
                                 : 0u;
  const size_t w_deq_b = align_up_size(w_deq_elems * sizeof(half), 256u);
  const size_t fixed_b =
      inter_b + out_f32_b + 2u * cnt_b + off_b + sorted_b + w_deq_b;
  const size_t row_bytes =
      static_cast<size_t>(H) * sizeof(half) +
      std::max(static_cast<size_t>(2 * I), static_cast<size_t>(H)) *
          sizeof(float);
  if (desc->workspace_bytes <= fixed_b + 512u) {
    return ONECAT_OK;
  }
  const size_t avail = desc->workspace_bytes - fixed_b - 512u;
  const int32_t max_chunk_m = static_cast<int32_t>(std::min<size_t>(
      static_cast<size_t>(kSoftcapMaxChunkM),
      std::min<size_t>(static_cast<size_t>(S), avail / row_bytes)));
  if (max_chunk_m < kSoftcapCublasMinExpertCnt) {
    return ONECAT_OK;
  }

  handled = true;
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t pos = 0;
  auto* inter_sorted = reinterpret_cast<half*>(ws + pos);
  pos += inter_b;
  float* out_f32 = desc->out_fp32 ? static_cast<float*>(desc->output)
                                  : reinterpret_cast<float*>(ws + pos);
  pos += out_f32_b;
  auto* counts = reinterpret_cast<int32_t*>(ws + pos);
  pos += cnt_b;
  auto* offsets = reinterpret_cast<int32_t*>(ws + pos);
  pos += off_b;
  auto* cursors = reinterpret_cast<int32_t*>(ws + pos);
  pos += cnt_b;
  auto* sorted_slots = reinterpret_cast<int32_t*>(ws + pos);
  pos += sorted_b;
  auto* w_deq = is_bf16 ? reinterpret_cast<half*>(ws + pos) : nullptr;
  pos += w_deq_b;
  auto* x_chunk = reinterpret_cast<half*>(ws + pos);
  pos += align_up_size(static_cast<size_t>(max_chunk_m) * H * sizeof(half), 256u);
  auto* tmp_f32 = reinterpret_cast<float*>(ws + pos);

  ONECAT_CUDA_CHECK(cudaMemsetAsync(
      out_f32, 0, static_cast<size_t>(M) * H * sizeof(float), cu_stream));
  ONECAT_CUDA_CHECK(cudaMemsetAsync(
      counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cu_stream));

  const int32_t slot_blks = ceil_div(S, 256);
  softcap_count_experts_kernel<<<slot_blks, 256, 0, cu_stream>>>(
      desc->expert_ids, counts, S, E);
  softcap_prefix_sum_kernel<<<1, 32, 0, cu_stream>>>(counts, offsets, cursors, E);
  softcap_scatter_slots_kernel<<<slot_blks, 256, 0, cu_stream>>>(
      desc->expert_ids, cursors, sorted_slots, S, E);
  OnecatStatus st = check_kernel_launch("softcap_group_slots(dense)");
  if (st != ONECAT_OK) return st;

  std::vector<int32_t> h_offsets(static_cast<size_t>(E) + 1u, 0);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(
      h_offsets.data(), offsets,
      (static_cast<size_t>(E) + 1u) * sizeof(int32_t), cudaMemcpyDeviceToHost,
      cu_stream));
  ONECAT_CUDA_CHECK(cudaStreamSynchronize(cu_stream));
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu_stream));

  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13_u16 = static_cast<const uint16_t*>(desc->w13_weight);
  const auto* w2_u16 = static_cast<const uint16_t*>(desc->w2_weight);
  const size_t w13_elems = static_cast<size_t>(2 * I) * H;
  const size_t w2_elems = static_cast<size_t>(H) * I;

  for (int32_t e = 0; e < E; ++e) {
    const int32_t beg = h_offsets[static_cast<size_t>(e)];
    const int32_t cnt = h_offsets[static_cast<size_t>(e) + 1u] - beg;
    if (cnt <= 0) continue;

    const uint16_t* w13_e = w13_u16 + static_cast<size_t>(e) * w13_elems;
    const uint16_t* w2_e = w2_u16 + static_cast<size_t>(e) * w2_elems;

    if (cnt < kSoftcapCublasMinExpertCnt) {
      const dim3 g13(static_cast<uint32_t>(cnt),
                     static_cast<uint32_t>(ceil_div(I, 4)));
      const dim3 g2(static_cast<uint32_t>(cnt),
                    static_cast<uint32_t>(ceil_div(H, 4)));
      if (is_bf16) {
        moe_dense_w13_softcap_slice_kernel<true><<<g13, 128, 0, cu_stream>>>(
            hidden, w13_e, sorted_slots + beg,
            inter_sorted + static_cast<size_t>(beg) * I, cnt, tk, H, I,
            desc->gate_softcap, desc->up_softcap);
        st = check_kernel_launch("moe_dense_w13_softcap_slice_kernel(bf16)");
        if (st != ONECAT_OK) return st;
        moe_dense_w2_softcap_slice_kernel<true><<<g2, 128, 0, cu_stream>>>(
            inter_sorted + static_cast<size_t>(beg) * I, w2_e,
            sorted_slots + beg, desc->expert_weights, out_f32, cnt, tk, H, I);
        st = check_kernel_launch("moe_dense_w2_softcap_slice_kernel(bf16)");
      } else {
        moe_dense_w13_softcap_slice_kernel<false><<<g13, 128, 0, cu_stream>>>(
            hidden, w13_e, sorted_slots + beg,
            inter_sorted + static_cast<size_t>(beg) * I, cnt, tk, H, I,
            desc->gate_softcap, desc->up_softcap);
        st = check_kernel_launch("moe_dense_w13_softcap_slice_kernel(fp16)");
        if (st != ONECAT_OK) return st;
        moe_dense_w2_softcap_slice_kernel<false><<<g2, 128, 0, cu_stream>>>(
            inter_sorted + static_cast<size_t>(beg) * I, w2_e,
            sorted_slots + beg, desc->expert_weights, out_f32, cnt, tk, H, I);
        st = check_kernel_launch("moe_dense_w2_softcap_slice_kernel(fp16)");
      }
      if (st != ONECAT_OK) return st;
      continue;
    }

    const half* w13_fp16 = reinterpret_cast<const half*>(w13_e);
    if (is_bf16) {
      const unsigned cvt_blks = static_cast<unsigned>(
          std::min<size_t>(ceil_div<size_t>(w13_elems, 256u), 65535u));
      softcap_bf16_to_fp16_kernel<<<cvt_blks, 256, 0, cu_stream>>>(
          w13_e, w_deq, w13_elems);
      st = check_kernel_launch("softcap_bf16_to_fp16_kernel(w13)");
      if (st != ONECAT_OK) return st;
      w13_fp16 = w_deq;
    }

    for (int32_t off = 0; off < cnt; off += max_chunk_m) {
      const int32_t cm = std::min(max_chunk_m, cnt - off);
      softcap_gather_rows_fp16_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(H, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(hidden, sorted_slots + beg + off, x_chunk, cm,
                               tk, H);
      st = cublas_gemm_f16_tn_f32(handle, 2 * I, cm, H, w13_fp16, x_chunk,
                                  tmp_f32);
      if (st != ONECAT_OK) return st;
      softcap_swiglu_f32_to_fp16_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(I, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(
          tmp_f32, nullptr, 1.0f,
          inter_sorted + static_cast<size_t>(beg + off) * I, e, cm, I,
          desc->gate_softcap, desc->up_softcap);
      st = check_kernel_launch("softcap_swiglu_f32_to_fp16_kernel(dense)");
      if (st != ONECAT_OK) return st;
    }

    const half* w2_fp16 = reinterpret_cast<const half*>(w2_e);
    if (is_bf16) {
      const unsigned cvt_blks = static_cast<unsigned>(
          std::min<size_t>(ceil_div<size_t>(w2_elems, 256u), 65535u));
      softcap_bf16_to_fp16_kernel<<<cvt_blks, 256, 0, cu_stream>>>(
          w2_e, w_deq, w2_elems);
      st = check_kernel_launch("softcap_bf16_to_fp16_kernel(w2)");
      if (st != ONECAT_OK) return st;
      w2_fp16 = w_deq;
    }

    for (int32_t off = 0; off < cnt; off += max_chunk_m) {
      const int32_t cm = std::min(max_chunk_m, cnt - off);
      st = cublas_gemm_f16_tn_f32(
          handle, H, cm, I, w2_fp16,
          inter_sorted + static_cast<size_t>(beg + off) * I, tmp_f32);
      if (st != ONECAT_OK) return st;
      softcap_scatter_add_f32_kernel<<<
          dim3(static_cast<uint32_t>(ceil_div(H, 256)),
               static_cast<uint32_t>(cm)),
          256, 0, cu_stream>>>(tmp_f32, sorted_slots + beg + off,
                               desc->expert_weights, nullptr, 1.0f, out_f32, e,
                               cm, tk, H);
      st = check_kernel_launch("softcap_scatter_add_f32_kernel(dense)");
      if (st != ONECAT_OK) return st;
    }
  }

  if (desc->out_fp32) {
    return ONECAT_OK;
  }
  const size_t out_numel = static_cast<size_t>(M) * H;
  const unsigned cast_blks = static_cast<unsigned>(
      std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
  softcap_f32_to_fp16_kernel<<<cast_blks, 256, 0, cu_stream>>>(
      out_f32, static_cast<half*>(desc->output), out_numel);
  return check_kernel_launch("softcap_f32_to_fp16_kernel(dense)");
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_nvfp4_softcap_forward(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_nvfp4_softcap_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w13_codes == nullptr ||
      desc->w13_scales == nullptr || desc->w2_codes == nullptr ||
      desc->w2_scales == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0 ||
      (desc->hidden_size % 16) != 0 || (desc->intermediate_size % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_nvfp4_softcap_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
    return onecat::sm70::nvfp4_moe_detail::launch_moe_nvfp4_grouped_softcap(
        sess, desc, stream);
  }
  if (desc->layout != ONECAT_LAYOUT_NVFP4_RAW) {
    onecat::detail::set_last_error(
        "onecat_moe_nvfp4_softcap_forward: requires NVFP4_RAW or NVFP4_QPN2");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t total_slots = desc->num_tokens * desc->top_k;
  const size_t inter_bytes = static_cast<size_t>(total_slots) *
                             desc->intermediate_size * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_nvfp4_softcap_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_nvfp4_softcap_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  bool prefill_handled = false;
  OnecatStatus pf_st =
      try_nvfp4_softcap_prefill(sess, desc, cu_stream, prefill_handled);
  if (pf_st != ONECAT_OK || prefill_handled) {
    return pf_st;
  }
  auto* inter_slots = static_cast<half*>(desc->workspace);
  const dim3 grid_w13(
      static_cast<uint32_t>(total_slots),
      static_cast<uint32_t>(ceil_div(desc->intermediate_size, 4)));
  const dim3 grid_w2(static_cast<uint32_t>(desc->num_tokens),
                     static_cast<uint32_t>(ceil_div(desc->hidden_size, 4)));

  moe_nvfp4_w13_softcap_kernel<<<grid_w13, 128, 0, cu_stream>>>(
      static_cast<const half*>(desc->hidden_states),
      static_cast<const uint8_t*>(desc->w13_codes),
      static_cast<const uint8_t*>(desc->w13_scales), desc->w13_gscales,
      desc->w13_global_scale_host, desc->expert_ids, inter_slots,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->gate_softcap, desc->up_softcap);
  OnecatStatus st = check_kernel_launch("moe_nvfp4_w13_softcap_kernel");
  if (st != ONECAT_OK) {
    return st;
  }

  moe_nvfp4_w2_reduce_kernel<<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, static_cast<const uint8_t*>(desc->w2_codes),
      static_cast<const uint8_t*>(desc->w2_scales), desc->w2_gscales,
      desc->w2_global_scale_host, desc->expert_ids, desc->expert_weights,
      static_cast<half*>(desc->output), desc->num_experts, desc->top_k,
      desc->hidden_size, desc->intermediate_size);
  return check_kernel_launch("moe_nvfp4_w2_reduce_kernel");
}

OnecatStatus onecat_moe_dense_softcap_forward(
    OnecatSession sess, const OnecatMoeDenseSoftcapDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_softcap_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w13_weight == nullptr ||
      desc->w2_weight == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_softcap_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->weight_dtype != ONECAT_DTYPE_FP16 &&
      desc->weight_dtype != ONECAT_DTYPE_BF16) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_softcap_forward: weight_dtype must be FP16 or BF16");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t total_slots = desc->num_tokens * desc->top_k;
  const size_t inter_bytes = static_cast<size_t>(total_slots) *
                             desc->intermediate_size * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_softcap_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_dense_softcap_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  bool prefill_handled = false;
  OnecatStatus pf_st =
      try_dense_softcap_prefill(sess, desc, cu_stream, prefill_handled);
  if (pf_st != ONECAT_OK || prefill_handled) {
    return pf_st;
  }
  auto* inter_slots = static_cast<half*>(desc->workspace);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13 = static_cast<const uint16_t*>(desc->w13_weight);
  const auto* w2 = static_cast<const uint16_t*>(desc->w2_weight);
  const dim3 grid_w13(
      static_cast<uint32_t>(total_slots),
      static_cast<uint32_t>(ceil_div(desc->intermediate_size, 4)));
  const dim3 grid_w2(static_cast<uint32_t>(desc->num_tokens),
                     static_cast<uint32_t>(ceil_div(desc->hidden_size, 4)));

  if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
    moe_dense_w13_softcap_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
        desc->top_k, desc->hidden_size, desc->intermediate_size,
        desc->gate_softcap, desc->up_softcap);
    OnecatStatus st =
        check_kernel_launch("moe_dense_w13_softcap_kernel(bf16)");
    if (st != ONECAT_OK) {
      return st;
    }
    moe_dense_w2_softcap_reduce_kernel<true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
        desc->num_experts, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->out_fp32);
    return check_kernel_launch("moe_dense_w2_softcap_reduce_kernel(bf16)");
  }

  moe_dense_w13_softcap_kernel<false><<<grid_w13, 128, 0, cu_stream>>>(
      hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
      desc->top_k, desc->hidden_size, desc->intermediate_size,
      desc->gate_softcap, desc->up_softcap);
  OnecatStatus st = check_kernel_launch("moe_dense_w13_softcap_kernel(fp16)");
  if (st != ONECAT_OK) {
    return st;
  }
  moe_dense_w2_softcap_reduce_kernel<false><<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->out_fp32);
  return check_kernel_launch("moe_dense_w2_softcap_reduce_kernel(fp16)");
}

}  // extern "C"
