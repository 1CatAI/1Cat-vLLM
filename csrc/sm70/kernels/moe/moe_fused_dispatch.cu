// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Generic Fused MoE (FP8/NVFP4/MXFP4) & Dispatch (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "moe_fused_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::e2m1_to_f32;
using onecat::sm70::e8m0_to_f32;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_dup;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::MmaAcc8;
using onecat::sm70::moe_gated_act_f32;
using onecat::sm70::Nvfp4Qpn2CodeReader;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

// ============================================================================
// Common Device Helpers (Zero Local Memory)
// ============================================================================

__device__ __forceinline__ uint2 load_u2_safe(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
    return *reinterpret_cast<const uint2*>(ptr);
  }
  const uint32_t lo = static_cast<uint32_t>(ptr[0]) |
                      (static_cast<uint32_t>(ptr[1]) << 8) |
                      (static_cast<uint32_t>(ptr[2]) << 16) |
                      (static_cast<uint32_t>(ptr[3]) << 24);
  const uint32_t hi = static_cast<uint32_t>(ptr[4]) |
                      (static_cast<uint32_t>(ptr[5]) << 8) |
                      (static_cast<uint32_t>(ptr[6]) << 16) |
                      (static_cast<uint32_t>(ptr[7]) << 24);
  return make_uint2(lo, hi);
}

__device__ __forceinline__ float dot8_fp8_u2_f32(uint2 q, uint4 av) {
  half2 h01, h23, h45, h67;
  fp8x4_linear_to_half2x2_unscaled(q.x, h01, h23);
  fp8x4_linear_to_half2x2_unscaled(q.y, h45, h67);
  const float2 w01 = __half22float2(h01);
  const float2 w23 = __half22float2(h23);
  const float2 w45 = __half22float2(h45);
  const float2 w67 = __half22float2(h67);
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, w01.x, a01.y * w01.y);
  s = fmaf(a23.x, w23.x, s);
  s = fmaf(a23.y, w23.y, s);
  s = fmaf(a45.x, w45.x, s);
  s = fmaf(a45.y, w45.y, s);
  s = fmaf(a67.x, w67.x, s);
  s = fmaf(a67.y, w67.y, s);
  return s;
}

__device__ __forceinline__ float dot16_raw_e2m1_unscaled_f32(uint2 raw8,
                                                             uint4 a01,
                                                             uint4 a23) {
  const uint32_t w0 = raw8.x;
  const uint32_t w1 = raw8.y;
  float2 f;
  float s = 0.0f;
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.x));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 4), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.y));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 12), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.z));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 16), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.w));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 24), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 28), s);

  f = __half22float2(*reinterpret_cast<const half2*>(&a23.x));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 4), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.y));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 12), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.z));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 16), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.w));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 24), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 28), s);
  return s;
}

__device__ __forceinline__ float dot16_qpn2_e2m1_unscaled_f32(uint2 q,
                                                              uint4 a01,
                                                              uint4 a23) {
  const uint32_t w0 = q.x;
  const uint32_t w1 = q.y;
  float2 f;
  float s = 0.0f;
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.x));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 16), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.y));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 4), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.z));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 24), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.w));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 12), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 28), s);

  f = __half22float2(*reinterpret_cast<const half2*>(&a23.x));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 16), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.y));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 4), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.z));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 24), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.w));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 12), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 28), s);
  return s;
}

// ============================================================================
// Warp-Cooperative Row Dot Products Across Up To 4 Activation Rows
// (Explicit scalars -> lmem == 0; supports all 4 quant layouts!)
// ============================================================================

template <int LayoutMode, int MaxR>
__device__ __forceinline__ void warp_dot_rows(
    const uint8_t* __restrict__ e_codes, const void* __restrict__ e_scales,
    int row_idx, int k, int block_n, int block_k, int num_kb, const half* a0,
    const half* a1, const half* a2, const half* a3, int lane, float& acc0,
    float& acc1, float& acc2, float& acc3) {
  acc0 = 0.0f;
  acc1 = 0.0f;
  acc2 = 0.0f;
  acc3 = 0.0f;

  if constexpr (LayoutMode == ONECAT_LAYOUT_FP8_BLOCK32) {
    const auto* scales_f32 = static_cast<const float*>(e_scales);
    const int nb = row_idx / block_n;
    const float* sc_row = scales_f32 + static_cast<size_t>(nb) * num_kb;
    const uint8_t* w_row = e_codes + static_cast<size_t>(row_idx) * k;

    if ((k & 7) == 0 && (block_k & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a0) & 15u) == 0u)) {
      const int k_vec = k >> 3;
      const uint2* w_u2 = reinterpret_cast<const uint2*>(w_row);
      for (int kv = lane; kv < k_vec; kv += 32) {
        const uint2 q = __ldcs(w_u2 + kv);
        const float sc = __ldg(sc_row + ((kv << 3) / block_k)) * 256.0f;
        acc0 = fmaf(
            dot8_fp8_u2_f32(q, __ldg(reinterpret_cast<const uint4*>(a0) + kv)),
            sc, acc0);
        if constexpr (MaxR >= 2) {
          if (a1 != nullptr)
            acc1 = fmaf(dot8_fp8_u2_f32(
                            q, __ldg(reinterpret_cast<const uint4*>(a1) + kv)),
                        sc, acc1);
        }
        if constexpr (MaxR >= 3) {
          if (a2 != nullptr)
            acc2 = fmaf(dot8_fp8_u2_f32(
                            q, __ldg(reinterpret_cast<const uint4*>(a2) + kv)),
                        sc, acc2);
        }
        if constexpr (MaxR >= 4) {
          if (a3 != nullptr)
            acc3 = fmaf(dot8_fp8_u2_f32(
                            q, __ldg(reinterpret_cast<const uint4*>(a3) + kv)),
                        sc, acc3);
        }
      }
    } else {
      for (int ki = lane; ki < k; ki += 32) {
        const float w =
            fp8_e4m3_to_f32(w_row[ki]) * __ldg(sc_row + (ki / block_k));
        acc0 = fmaf(__half2float(a0[ki]), w, acc0);
        if constexpr (MaxR >= 2) {
          if (a1 != nullptr) acc1 = fmaf(__half2float(a1[ki]), w, acc1);
        }
        if constexpr (MaxR >= 3) {
          if (a2 != nullptr) acc2 = fmaf(__half2float(a2[ki]), w, acc2);
        }
        if constexpr (MaxR >= 4) {
          if (a3 != nullptr) acc3 = fmaf(__half2float(a3[ki]), w, acc3);
        }
      }
    }
  } else if constexpr (LayoutMode == ONECAT_LAYOUT_NVFP4_RAW) {
    const auto* scales_u8 = static_cast<const uint8_t*>(e_scales);
    const int groups_k16 = k >> 4;
    for (int g = lane; g < groups_k16; g += 32) {
      const size_t idx = static_cast<size_t>(row_idx) * groups_k16 + g;
      const uint2 q = load_u2_safe(e_codes + idx * 8);
      const float sc = fp8_e4m3_to_f32(__ldg(scales_u8 + idx));
      const int k_off = g * 16;
      acc0 = fmaf(dot16_raw_e2m1_unscaled_f32(
                      q, __ldg(reinterpret_cast<const uint4*>(a0 + k_off)),
                      __ldg(reinterpret_cast<const uint4*>(a0 + k_off + 8))),
                  sc, acc0);
      if constexpr (MaxR >= 2) {
        if (a1 != nullptr)
          acc1 =
              fmaf(dot16_raw_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a1 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a1 + k_off + 8))),
                   sc, acc1);
      }
      if constexpr (MaxR >= 3) {
        if (a2 != nullptr)
          acc2 =
              fmaf(dot16_raw_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a2 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a2 + k_off + 8))),
                   sc, acc2);
      }
      if constexpr (MaxR >= 4) {
        if (a3 != nullptr)
          acc3 =
              fmaf(dot16_raw_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a3 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a3 + k_off + 8))),
                   sc, acc3);
      }
    }
  } else if constexpr (LayoutMode == ONECAT_LAYOUT_NVFP4_QPN2) {
    const auto* scales_u8 = static_cast<const uint8_t*>(e_scales);
    const int groups_k16 = k >> 4;
    const int tile = row_idx >> 5;
    const int qlane = qpn2_lane_from_col(row_idx & 31);
    for (int g = lane; g < groups_k16; g += 32) {
      const size_t idx =
          (static_cast<size_t>(tile) * groups_k16 + g) * 32 + qlane;
      const uint2 q = __ldcs(reinterpret_cast<const uint2*>(e_codes) + idx);
      const float sc = fp8_e4m3_to_f32(__ldg(scales_u8 + idx));
      const int k_off = g * 16;
      acc0 = fmaf(dot16_qpn2_e2m1_unscaled_f32(
                      q, __ldg(reinterpret_cast<const uint4*>(a0 + k_off)),
                      __ldg(reinterpret_cast<const uint4*>(a0 + k_off + 8))),
                  sc, acc0);
      if constexpr (MaxR >= 2) {
        if (a1 != nullptr)
          acc1 =
              fmaf(dot16_qpn2_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a1 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a1 + k_off + 8))),
                   sc, acc1);
      }
      if constexpr (MaxR >= 3) {
        if (a2 != nullptr)
          acc2 =
              fmaf(dot16_qpn2_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a2 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a2 + k_off + 8))),
                   sc, acc2);
      }
      if constexpr (MaxR >= 4) {
        if (a3 != nullptr)
          acc3 =
              fmaf(dot16_qpn2_e2m1_unscaled_f32(
                       q, __ldg(reinterpret_cast<const uint4*>(a3 + k_off)),
                       __ldg(reinterpret_cast<const uint4*>(a3 + k_off + 8))),
                   sc, acc3);
      }
    }
  } else {
    // ONECAT_LAYOUT_MXFP4_V41: group-32 UE8M0 scales + raw E2M1 codes.
    const auto* scales_u8 = static_cast<const uint8_t*>(e_scales);
    const int groups_k32 = k >> 5;
    for (int g = lane; g < groups_k32; g += 32) {
      const size_t sc_idx = static_cast<size_t>(row_idx) * groups_k32 + g;
      const uint8_t* ptr = e_codes + sc_idx * 16;
      const uint2 q0 = load_u2_safe(ptr);
      const uint2 q1 = load_u2_safe(ptr + 8);
      const float sc = e8m0_to_f32(__ldg(scales_u8 + sc_idx));
      const int k_off = g * 32;

      auto dot32_row = [&](const half* a_ptr) -> float {
        const float d0 = dot16_raw_e2m1_unscaled_f32(
            q0, __ldg(reinterpret_cast<const uint4*>(a_ptr + k_off)),
            __ldg(reinterpret_cast<const uint4*>(a_ptr + k_off + 8)));
        const float d1 = dot16_raw_e2m1_unscaled_f32(
            q1, __ldg(reinterpret_cast<const uint4*>(a_ptr + k_off + 16)),
            __ldg(reinterpret_cast<const uint4*>(a_ptr + k_off + 24)));
        return (d0 + d1) * sc;
      };

      acc0 += dot32_row(a0);
      if constexpr (MaxR >= 2) {
        if (a1 != nullptr) acc1 += dot32_row(a1);
      }
      if constexpr (MaxR >= 3) {
        if (a2 != nullptr) acc2 += dot32_row(a2);
      }
      if constexpr (MaxR >= 4) {
        if (a3 != nullptr) acc3 += dot32_row(a3);
      }
    }
  }
}

// ============================================================================
// 1. Decode Kernels (num_tokens <= 16): Active-Expert W13+SwiGLU & W2 Scatter
// ============================================================================

template <int LayoutMode>
__global__ __launch_bounds__(128, 4) void moe_decode_w13_swiglu_warp_kernel(
    const half* __restrict__ hidden_states,
    const uint8_t* __restrict__ w13_codes, const void* __restrict__ w13_scales,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int num_experts, int top_k, int hidden_size, int inter_size,
    float swiglu_limit, int32_t activation, int block_n, int block_k,
    size_t w13_code_stride, size_t w13_scale_stride_bytes, int num_kb) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  const int slot = blockIdx.y;
  if (col >= inter_size) {
    return;
  }

  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    return;
  }
  const int tok = slot / top_k;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;
  const uint8_t* e_codes = w13_codes + static_cast<size_t>(e) * w13_code_stride;
  const void* e_scales = static_cast<const uint8_t*>(w13_scales) +
                         static_cast<size_t>(e) * w13_scale_stride_bytes;

  float g = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float u = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  warp_dot_rows<LayoutMode, 1>(e_codes, e_scales, col, hidden_size, block_n,
                               block_k, num_kb, x_row, nullptr, nullptr,
                               nullptr, lane, g, d1, d2, d3);
  warp_dot_rows<LayoutMode, 1>(e_codes, e_scales, inter_size + col, hidden_size,
                               block_n, block_k, num_kb, x_row, nullptr,
                               nullptr, nullptr, lane, u, u1, u2, u3);

  g = warp_reduce_sum(g);
  u = warp_reduce_sum(u);
  if (lane == 0) {
    apply_swiglu_limit(g, u, swiglu_limit);
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(moe_gated_act_f32(g, u, activation));
  }
}

template <int LayoutMode>
__global__ __launch_bounds__(128, 4) void moe_decode_w2_scatter_warp_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const void* __restrict__ w2_scales, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int num_experts, int top_k, int hidden_size, int inter_size, int block_n,
    int block_k, size_t w2_code_stride, size_t w2_scale_stride_bytes,
    int num_kb) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  const int slot = blockIdx.y;
  if (col >= hidden_size) {
    return;
  }

  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    return;
  }
  const int tok = slot / top_k;
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
  const float w_tok = __ldg(expert_weights + slot) * e_scale;
  const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;
  const uint8_t* e_codes = w2_codes + static_cast<size_t>(e) * w2_code_stride;
  const void* e_scales = static_cast<const uint8_t*>(w2_scales) +
                         static_cast<size_t>(e) * w2_scale_stride_bytes;

  float acc = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  warp_dot_rows<LayoutMode, 1>(e_codes, e_scales, col, inter_size, block_n,
                               block_k, num_kb, a_row, nullptr, nullptr,
                               nullptr, lane, acc, d1, d2, d3);
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + col,
              acc * w_tok);
  }
}

// Coalesced SM70 QPN2 Decode W13+SwiGLU/GeGLU Tile Kernel (256B coalesced warp
// loads). Each CTA (SplitK=4 warps = 128 threads) computes 32 gate + 32 up
// cols.
__global__ __launch_bounds__(128, 6) void moe_decode_w13_qpn2_tile_kernel(
    const half* __restrict__ hidden_states,
    const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int num_experts, int top_k, int hidden_size, int inter_size,
    float swiglu_limit, int32_t activation, size_t w13_code_stride,
    size_t w13_scale_stride) {
  constexpr int kSplitK = 4;
  __shared__ float s_g[kSplitK][32];
  __shared__ float s_u[kSplitK][32];

  const int slot = blockIdx.y;
  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    return;
  }

  const int tile = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tok = slot / top_k;
  const int groups_k16 = hidden_size >> 4;
  const int g_begin = (warp * groups_k16) / kSplitK;
  const int g_end = ((warp + 1) * groups_k16) / kSplitK;
  const int inter_tiles = inter_size >> 5;

  const uint8_t* e_codes = w13_codes + static_cast<size_t>(e) * w13_code_stride;
  const uint8_t* e_scales =
      w13_scales + static_cast<size_t>(e) * w13_scale_stride;
  const Nvfp4Qpn2CodeReader<false, false, false> reader_g(e_codes, tile,
                                                          groups_k16, lane);
  const Nvfp4Qpn2CodeReader<false, false, false> reader_u(
      e_codes, tile + inter_tiles, groups_k16, lane);
  const uint8_t* sc_g_ptr =
      e_scales + static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const uint8_t* sc_u_ptr =
      e_scales + static_cast<size_t>(tile + inter_tiles) * groups_k16 * 32 +
      lane;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int g = g_begin; g < g_end; ++g) {
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16 + 8));

    const uint2 qg = reader_g.load(g);
    const float sg =
        fp8_e4m3_to_f32(__ldg(sc_g_ptr + static_cast<size_t>(g) * 32));
    acc_g = fmaf(dot16_qpn2_e2m1_unscaled_f32(qg, a01, a23), sg, acc_g);

    const uint2 qu = reader_u.load(g);
    const float su =
        fp8_e4m3_to_f32(__ldg(sc_u_ptr + static_cast<size_t>(g) * 32));
    acc_u = fmaf(dot16_qpn2_e2m1_unscaled_f32(qu, a01, a23), su, acc_u);
  }

  const int col_local = qpn2_col_from_lane(lane);
  s_g[warp][col_local] = acc_g;
  s_u[warp][col_local] = acc_u;
  __syncthreads();

  if (threadIdx.x < 32) {
    const int c = threadIdx.x;
    float gf = s_g[0][c] + s_g[1][c] + s_g[2][c] + s_g[3][c];
    float uf = s_u[0][c] + s_u[1][c] + s_u[2][c] + s_u[3][c];
    apply_swiglu_limit(gf, uf, swiglu_limit);
    inter_slots[static_cast<size_t>(slot) * inter_size + tile * 32 + c] =
        __float2half_rn(moe_gated_act_f32(gf, uf, activation));
  }
}

// Coalesced SM70 QPN2 Decode W2 Weighted Scatter-Reduce Tile Kernel.
__global__ __launch_bounds__(128, 6) void moe_decode_w2_qpn2_tile_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int num_experts, int top_k, int hidden_size, int inter_size,
    size_t w2_code_stride, size_t w2_scale_stride) {
  constexpr int kSplitK = 4;
  __shared__ float s_out[kSplitK][32];

  const int slot = blockIdx.y;
  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    return;
  }

  const int tile = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tok = slot / top_k;
  const int groups_k16 = inter_size >> 4;
  const int g_begin = (warp * groups_k16) / kSplitK;
  const int g_end = ((warp + 1) * groups_k16) / kSplitK;

  const uint8_t* e_codes = w2_codes + static_cast<size_t>(e) * w2_code_stride;
  const uint8_t* e_scales =
      w2_scales + static_cast<size_t>(e) * w2_scale_stride;
  const Nvfp4Qpn2CodeReader<false, false, false> reader(e_codes, tile,
                                                        groups_k16, lane);
  const uint8_t* sc_ptr =
      e_scales + static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;

  float acc = 0.0f;
  for (int g = g_begin; g < g_end; ++g) {
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16 + 8));
    const uint2 q = reader.load(g);
    const float sc =
        fp8_e4m3_to_f32(__ldg(sc_ptr + static_cast<size_t>(g) * 32));
    acc = fmaf(dot16_qpn2_e2m1_unscaled_f32(q, a01, a23), sc, acc);
  }

  s_out[warp][qpn2_col_from_lane(lane)] = acc;
  __syncthreads();

  if (threadIdx.x < 32) {
    const int c = threadIdx.x;
    const float sum = s_out[0][c] + s_out[1][c] + s_out[2][c] + s_out[3][c];
    const float e_scale =
        (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
    const float w_tok = __ldg(expert_weights + slot) * e_scale;
    atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + tile * 32 + c,
              sum * w_tok);
  }
}

// ============================================================================
// 2. Prefill Device-Side Token-by-Expert Grouping (Zero Host Sync!)
// ============================================================================

__global__ void moe_count_experts_kernel(const int32_t* __restrict__ expert_ids,
                                         int32_t* __restrict__ expert_counts,
                                         int total_slots, int num_experts) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_slots) {
    const int32_t e = expert_ids[idx];
    if (e >= 0 && e < num_experts) {
      atomicAdd(expert_counts + e, 1);
    }
  }
}

__global__ void moe_prefix_sum_experts_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets, int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ active_experts, int num_experts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int32_t acc = 0;
    int32_t n_active = 0;
    for (int e = 0; e < num_experts; ++e) {
      expert_offsets[e] = acc;
      expert_cursors[e] = acc;
      const int32_t cnt = expert_counts[e];
      if (cnt > 0 && active_experts != nullptr) {
        active_experts[n_active++] = e;
      }
      acc += cnt;
    }
    expert_offsets[num_experts] = acc;
    if (active_experts != nullptr) {
      active_experts[num_experts] = n_active;
    }
  }
}

__global__ void moe_scatter_slots_kernel(const int32_t* __restrict__ expert_ids,
                                         int32_t* __restrict__ expert_cursors,
                                         int32_t* __restrict__ sorted_slots,
                                         int32_t* __restrict__ inv_perm,
                                         int total_slots, int num_experts) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot < total_slots) {
    const int32_t e = expert_ids[slot];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(expert_cursors + e, 1);
      sorted_slots[pos] = slot;
      if (inv_perm != nullptr) inv_perm[slot] = pos;
    } else if (inv_perm != nullptr) {
      inv_perm[slot] = -1;
    }
  }
}

// ============================================================================
// 3. Prefill Grouped Expert Kernels (4x/8x Weight Reuse, Zero Host Sync!)
// ============================================================================

template <int LayoutMode>
__global__ __launch_bounds__(128, 4) void moe_prefill_grouped_w13_warp_kernel(
    const half* __restrict__ hidden_states,
    const uint8_t* __restrict__ w13_codes, const void* __restrict__ w13_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_slots,
    int top_k, int hidden_size, int inter_size, float swiglu_limit,
    int32_t activation, int block_n, int block_k, size_t w13_code_stride,
    size_t w13_scale_stride_bytes, int num_kb) {
  const int e = blockIdx.y;
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  if (col >= inter_size) {
    return;
  }

  const uint8_t* e_codes = w13_codes + static_cast<size_t>(e) * w13_code_stride;
  const void* e_scales = static_cast<const uint8_t*>(w13_scales) +
                         static_cast<size_t>(e) * w13_scale_stride_bytes;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;

    const half* a0 =
        hidden_states + static_cast<size_t>(s0 / top_k) * hidden_size;
    const half* a1 =
        (s1 >= 0)
            ? (hidden_states + static_cast<size_t>(s1 / top_k) * hidden_size)
            : nullptr;
    const half* a2 =
        (s2 >= 0)
            ? (hidden_states + static_cast<size_t>(s2 / top_k) * hidden_size)
            : nullptr;
    const half* a3 =
        (s3 >= 0)
            ? (hidden_states + static_cast<size_t>(s3 / top_k) * hidden_size)
            : nullptr;

    float g0, g1, g2, g3;
    float u0, u1, u2, u3;
    warp_dot_rows<LayoutMode, 4>(e_codes, e_scales, col, hidden_size, block_n,
                                 block_k, num_kb, a0, a1, a2, a3, lane, g0, g1,
                                 g2, g3);
    warp_dot_rows<LayoutMode, 4>(e_codes, e_scales, inter_size + col,
                                 hidden_size, block_n, block_k, num_kb, a0, a1,
                                 a2, a3, lane, u0, u1, u2, u3);

    g0 = warp_reduce_sum(g0);
    u0 = warp_reduce_sum(u0);
    if (cnt > 1) {
      g1 = warp_reduce_sum(g1);
      u1 = warp_reduce_sum(u1);
    }
    if (cnt > 2) {
      g2 = warp_reduce_sum(g2);
      u2 = warp_reduce_sum(u2);
    }
    if (cnt > 3) {
      g3 = warp_reduce_sum(g3);
      u3 = warp_reduce_sum(u3);
    }

    if (lane == 0) {
      apply_swiglu_limit(g0, u0, swiglu_limit);
      inter_slots[static_cast<size_t>(s0) * inter_size + col] =
          __float2half_rn(moe_gated_act_f32(g0, u0, activation));
      if (cnt > 1) {
        apply_swiglu_limit(g1, u1, swiglu_limit);
        inter_slots[static_cast<size_t>(s1) * inter_size + col] =
            __float2half_rn(moe_gated_act_f32(g1, u1, activation));
      }
      if (cnt > 2) {
        apply_swiglu_limit(g2, u2, swiglu_limit);
        inter_slots[static_cast<size_t>(s2) * inter_size + col] =
            __float2half_rn(moe_gated_act_f32(g2, u2, activation));
      }
      if (cnt > 3) {
        apply_swiglu_limit(g3, u3, swiglu_limit);
        inter_slots[static_cast<size_t>(s3) * inter_size + col] =
            __float2half_rn(moe_gated_act_f32(g3, u3, activation));
      }
    }
  }
}

template <int LayoutMode>
__global__ __launch_bounds__(128, 4) void moe_prefill_grouped_w2_warp_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const void* __restrict__ w2_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int top_k, int hidden_size, int inter_size, int block_n, int block_k,
    size_t w2_code_stride, size_t w2_scale_stride_bytes, int num_kb) {
  const int e = blockIdx.y;
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * (blockDim.x >> 5) + warp;
  if (col >= hidden_size) {
    return;
  }

  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
  const uint8_t* e_codes = w2_codes + static_cast<size_t>(e) * w2_code_stride;
  const void* e_scales = static_cast<const uint8_t*>(w2_scales) +
                         static_cast<size_t>(e) * w2_scale_stride_bytes;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;

    const half* a0 = inter_slots + static_cast<size_t>(s0) * inter_size;
    const half* a1 = (s1 >= 0)
                         ? (inter_slots + static_cast<size_t>(s1) * inter_size)
                         : nullptr;
    const half* a2 = (s2 >= 0)
                         ? (inter_slots + static_cast<size_t>(s2) * inter_size)
                         : nullptr;
    const half* a3 = (s3 >= 0)
                         ? (inter_slots + static_cast<size_t>(s3) * inter_size)
                         : nullptr;

    float y0, y1, y2, y3;
    warp_dot_rows<LayoutMode, 4>(e_codes, e_scales, col, inter_size, block_n,
                                 block_k, num_kb, a0, a1, a2, a3, lane, y0, y1,
                                 y2, y3);

    y0 = warp_reduce_sum(y0);
    if (cnt > 1) y1 = warp_reduce_sum(y1);
    if (cnt > 2) y2 = warp_reduce_sum(y2);
    if (cnt > 3) y3 = warp_reduce_sum(y3);

    if (lane == 0) {
      atomicAdd(out_f32 + static_cast<size_t>(s0 / top_k) * hidden_size + col,
                y0 * __ldg(expert_weights + s0) * e_scale);
      if (cnt > 1) {
        atomicAdd(out_f32 + static_cast<size_t>(s1 / top_k) * hidden_size + col,
                  y1 * __ldg(expert_weights + s1) * e_scale);
      }
      if (cnt > 2) {
        atomicAdd(out_f32 + static_cast<size_t>(s2 / top_k) * hidden_size + col,
                  y2 * __ldg(expert_weights + s2) * e_scale);
      }
      if (cnt > 3) {
        atomicAdd(out_f32 + static_cast<size_t>(s3 / top_k) * hidden_size + col,
                  y3 * __ldg(expert_weights + s3) * e_scale);
      }
    }
  }
}

// Prefill Grouped SM70 QPN2 HMMA884 W13+SwiGLU/GeGLU Kernel (8x weight reuse +
// TensorCores!).
__global__
__launch_bounds__(128, 4) void moe_prefill_grouped_w13_qpn2_hmma_kernel(
    const half* __restrict__ hidden_states,
    const uint8_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_slots,
    int top_k, int hidden_size, int inter_size, float swiglu_limit,
    int32_t activation, size_t w13_code_stride, size_t w13_scale_stride) {
  constexpr int kSplitK = 4;
  __shared__ float partials_g[kSplitK][256];
  __shared__ float partials_u[kSplitK][256];

  const int e = blockIdx.y;
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int tile = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = hidden_size >> 4;
  const int g_begin = (warp * groups_k16) / kSplitK;
  const int g_end = ((warp + 1) * groups_k16) / kSplitK;
  const int inter_tiles = inter_size >> 5;

  const uint8_t* e_codes = w13_codes + static_cast<size_t>(e) * w13_code_stride;
  const uint8_t* e_scales =
      w13_scales + static_cast<size_t>(e) * w13_scale_stride;
  const Nvfp4Qpn2CodeReader<false, false, false> reader_g(e_codes, tile,
                                                          groups_k16, lane);
  const Nvfp4Qpn2CodeReader<false, false, false> reader_u(
      e_codes, tile + inter_tiles, groups_k16, lane);
  const uint8_t* sc_g_ptr =
      e_scales + static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const uint8_t* sc_u_ptr =
      e_scales + static_cast<size_t>(tile + inter_tiles) * groups_k16 * 32 +
      lane;

  for (int pos = beg; pos < end; pos += 8) {
    const int chunk_m = (pos + 8 <= end) ? 8 : (end - pos);
    const int slot_id =
        (local_row < chunk_m) ? __ldg(sorted_slots + pos + local_row) : -1;
    const half* a_ptr =
        (slot_id >= 0) ? (hidden_states +
                          static_cast<size_t>(slot_id / top_k) * hidden_size)
                       : nullptr;

    MmaAcc8 acc_g, acc_u;
    acc_g.zero();
    acc_u.zero();

    for (int g = g_begin; g < g_end; ++g) {
      uint4 a01 = make_uint4(0, 0, 0, 0);
      uint4 a23 = make_uint4(0, 0, 0, 0);
      if (a_ptr != nullptr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr + g * 16));
        a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + g * 16 + 8));
      }

      {
        const uint2 q = reader_g.load(g);
        const half2 sc = fp8_e4m3_to_half2_dup(
            __ldg(sc_g_ptr + static_cast<size_t>(g) * 32));
        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        dequant_e2m1x8_qpn2(q.x, sc, w0, w1, w2, w3);
        dequant_e2m1x8_qpn2(q.y, sc, w4, w5, w6, w7);
        acc_g.mma(a01.x, a01.y, *reinterpret_cast<const uint32_t*>(&w0),
                  *reinterpret_cast<const uint32_t*>(&w1));
        acc_g.mma(a01.z, a01.w, *reinterpret_cast<const uint32_t*>(&w2),
                  *reinterpret_cast<const uint32_t*>(&w3));
        acc_g.mma(a23.x, a23.y, *reinterpret_cast<const uint32_t*>(&w4),
                  *reinterpret_cast<const uint32_t*>(&w5));
        acc_g.mma(a23.z, a23.w, *reinterpret_cast<const uint32_t*>(&w6),
                  *reinterpret_cast<const uint32_t*>(&w7));
      }
      {
        const uint2 qu = reader_u.load(g);
        const half2 scu = fp8_e4m3_to_half2_dup(
            __ldg(sc_u_ptr + static_cast<size_t>(g) * 32));
        half2 w0, w1, w2, w3, w4, w5, w6, w7;
        dequant_e2m1x8_qpn2(qu.x, scu, w0, w1, w2, w3);
        dequant_e2m1x8_qpn2(qu.y, scu, w4, w5, w6, w7);
        acc_u.mma(a01.x, a01.y, *reinterpret_cast<const uint32_t*>(&w0),
                  *reinterpret_cast<const uint32_t*>(&w1));
        acc_u.mma(a01.z, a01.w, *reinterpret_cast<const uint32_t*>(&w2),
                  *reinterpret_cast<const uint32_t*>(&w3));
        acc_u.mma(a23.x, a23.y, *reinterpret_cast<const uint32_t*>(&w4),
                  *reinterpret_cast<const uint32_t*>(&w5));
        acc_u.mma(a23.z, a23.w, *reinterpret_cast<const uint32_t*>(&w6),
                  *reinterpret_cast<const uint32_t*>(&w7));
      }
    }

    acc_g.store_smem(partials_g[warp], 0, 32, lane);
    acc_u.store_smem(partials_u[warp], 0, 32, lane);
    __syncthreads();

    for (int idx = threadIdx.x; idx < 256; idx += 128) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (r < chunk_m) {
        float gf = partials_g[0][idx] + partials_g[1][idx] +
                   partials_g[2][idx] + partials_g[3][idx];
        float uf = partials_u[0][idx] + partials_u[1][idx] +
                   partials_u[2][idx] + partials_u[3][idx];
        apply_swiglu_limit(gf, uf, swiglu_limit);
        const int dst_slot = __ldg(sorted_slots + pos + r);
        inter_slots[static_cast<size_t>(dst_slot) * inter_size + tile * 32 +
                    c] = __float2half_rn(moe_gated_act_f32(gf, uf, activation));
      }
    }
    __syncthreads();
  }
}

// Prefill Grouped SM70 QPN2 HMMA884 W2 Weighted Scatter-Reduce Kernel.
__global__
__launch_bounds__(128, 4) void moe_prefill_grouped_w2_qpn2_hmma_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int top_k, int hidden_size, int inter_size, size_t w2_code_stride,
    size_t w2_scale_stride) {
  constexpr int kSplitK = 4;
  __shared__ float partials[kSplitK][256];

  const int e = blockIdx.y;
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
  const int tile = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = inter_size >> 4;
  const int g_begin = (warp * groups_k16) / kSplitK;
  const int g_end = ((warp + 1) * groups_k16) / kSplitK;

  const uint8_t* e_codes = w2_codes + static_cast<size_t>(e) * w2_code_stride;
  const uint8_t* e_scales =
      w2_scales + static_cast<size_t>(e) * w2_scale_stride;
  const Nvfp4Qpn2CodeReader<false, false, false> reader(e_codes, tile,
                                                        groups_k16, lane);
  const uint8_t* sc_ptr =
      e_scales + static_cast<size_t>(tile) * groups_k16 * 32 + lane;

  for (int pos = beg; pos < end; pos += 8) {
    const int chunk_m = (pos + 8 <= end) ? 8 : (end - pos);
    const int slot_id =
        (local_row < chunk_m) ? __ldg(sorted_slots + pos + local_row) : -1;
    const half* a_ptr =
        (slot_id >= 0)
            ? (inter_slots + static_cast<size_t>(slot_id) * inter_size)
            : nullptr;

    MmaAcc8 acc;
    acc.zero();

    for (int g = g_begin; g < g_end; ++g) {
      uint4 a01 = make_uint4(0, 0, 0, 0);
      uint4 a23 = make_uint4(0, 0, 0, 0);
      if (a_ptr != nullptr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr + g * 16));
        a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + g * 16 + 8));
      }
      const uint2 q = reader.load(g);
      const half2 sc =
          fp8_e4m3_to_half2_dup(__ldg(sc_ptr + static_cast<size_t>(g) * 32));
      half2 w0, w1, w2, w3, w4, w5, w6, w7;
      dequant_e2m1x8_qpn2(q.x, sc, w0, w1, w2, w3);
      dequant_e2m1x8_qpn2(q.y, sc, w4, w5, w6, w7);
      acc.mma(a01.x, a01.y, *reinterpret_cast<const uint32_t*>(&w0),
              *reinterpret_cast<const uint32_t*>(&w1));
      acc.mma(a01.z, a01.w, *reinterpret_cast<const uint32_t*>(&w2),
              *reinterpret_cast<const uint32_t*>(&w3));
      acc.mma(a23.x, a23.y, *reinterpret_cast<const uint32_t*>(&w4),
              *reinterpret_cast<const uint32_t*>(&w5));
      acc.mma(a23.z, a23.w, *reinterpret_cast<const uint32_t*>(&w6),
              *reinterpret_cast<const uint32_t*>(&w7));
    }

    acc.store_smem(partials[warp], 0, 32, lane);
    __syncthreads();

    for (int idx = threadIdx.x; idx < 256; idx += 128) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (r < chunk_m) {
        const float sum = partials[0][idx] + partials[1][idx] +
                          partials[2][idx] + partials[3][idx];
        const int dst_slot = __ldg(sorted_slots + pos + r);
        const int tok = dst_slot / top_k;
        const float w_tok = __ldg(expert_weights + dst_slot) * e_scale;
        atomicAdd(
            out_f32 + static_cast<size_t>(tok) * hidden_size + tile * 32 + c,
            sum * w_tok);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 4. Final FP32 -> FP16 Output Cast
// ============================================================================

__global__ void moe_fp32_to_fp16_kernel(const float* __restrict__ in_f32,
                                        half* __restrict__ out_fp16,
                                        size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    out_fp16[i] = __float2half_rn(in_f32[i]);
  }
}

template <bool OutFp32>
OnecatStatus moe_fused_forward_impl(OnecatSession sess,
                                    const OnecatMoeFusedDesc* desc,
                                    OnecatStream stream) {
  (void)sess;
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_fused_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w13_codes == nullptr ||
      desc->w13_scales == nullptr || desc->w2_codes == nullptr ||
      desc->w2_scales == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->activation != ONECAT_MOE_ACT_SWIGLU &&
      desc->activation != ONECAT_MOE_ACT_GEGLU) {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: invalid activation");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t act_mode = static_cast<int32_t>(desc->activation);

  const int M = desc->num_tokens;
  const int E = desc->num_experts;
  const int top_k = desc->top_k;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const int S = M * top_k;
  const int block_n = (desc->block_n > 0) ? desc->block_n : 128;
  const int block_k = (desc->block_k > 0) ? desc->block_k : 128;

  // Validate layout-specific dimension invariants & compute per-expert strides.
  size_t w13_code_stride = 0;
  size_t w13_scale_stride_bytes = 0;
  size_t w2_code_stride = 0;
  size_t w2_scale_stride_bytes = 0;
  int w13_num_kb = 0;
  int w2_num_kb = 0;

  if (desc->layout == ONECAT_LAYOUT_FP8_BLOCK32) {
    w13_code_stride = static_cast<size_t>(2 * I) * H;
    w13_num_kb = ceil_div(H, block_k);
    w13_scale_stride_bytes = static_cast<size_t>(ceil_div(2 * I, block_n)) *
                             w13_num_kb * sizeof(float);
    w2_code_stride = static_cast<size_t>(H) * I;
    w2_num_kb = ceil_div(I, block_k);
    w2_scale_stride_bytes =
        static_cast<size_t>(ceil_div(H, block_n)) * w2_num_kb * sizeof(float);
  } else if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
    if ((H % 16) != 0 || (I % 16) != 0) {
      onecat::detail::set_last_error(
          "onecat_moe_fused_forward: NVFP4_RAW requires hidden%16==0 and "
          "inter%16==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    w13_code_stride = static_cast<size_t>(2 * I) * (H >> 1);
    w13_scale_stride_bytes = static_cast<size_t>(2 * I) * (H >> 4);
    w2_code_stride = static_cast<size_t>(H) * (I >> 1);
    w2_scale_stride_bytes = static_cast<size_t>(H) * (I >> 4);
  } else if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
    if ((H % 32) != 0 || (I % 16) != 0 || ((2 * I) % 32) != 0) {
      onecat::detail::set_last_error(
          "onecat_moe_fused_forward: NVFP4_QPN2 requires hidden%32==0 and "
          "inter%16==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    w13_code_stride = static_cast<size_t>(2 * I) * (H >> 1);
    w13_scale_stride_bytes = static_cast<size_t>(2 * I) * (H >> 4);
    w2_code_stride = static_cast<size_t>(H) * (I >> 1);
    w2_scale_stride_bytes = static_cast<size_t>(H) * (I >> 4);
  } else if (desc->layout == ONECAT_LAYOUT_MXFP4_V41) {
    if ((H % 32) != 0 || (I % 32) != 0) {
      onecat::detail::set_last_error(
          "onecat_moe_fused_forward: MXFP4_V41 requires hidden%32==0 and "
          "inter%32==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    w13_code_stride = static_cast<size_t>(2 * I) * (H >> 1);
    w13_scale_stride_bytes = static_cast<size_t>(2 * I) * (H >> 5);
    w2_code_stride = static_cast<size_t>(H) * (I >> 1);
    w2_scale_stride_bytes = static_cast<size_t>(H) * (I >> 5);
  } else {
    onecat::detail::set_last_error(
        "onecat_moe_fused_forward: unsupported layout (expected FP8_BLOCK32, "
        "NVFP4_RAW, NVFP4_QPN2, or MXFP4_V41)");
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Partition workspace (256B aligned).
  const bool use_prefill_grouped = (M > 16);
  const size_t inter_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t out_f32_bytes =
      OutFp32 ? 0u
              : align_up_size(static_cast<size_t>(M) * H * sizeof(float), 256u);
  size_t need_bytes = inter_bytes + out_f32_bytes;

  size_t counts_bytes = 0;
  size_t offsets_bytes = 0;
  size_t cursors_bytes = 0;
  size_t sorted_bytes = 0;
  size_t active_bytes = 0;
  if (use_prefill_grouped) {
    counts_bytes =
        align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
    offsets_bytes =
        align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u);
    cursors_bytes =
        align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
    sorted_bytes =
        align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
    active_bytes =
        align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u);
    need_bytes += counts_bytes + offsets_bytes + cursors_bytes + sorted_bytes +
                  active_bytes;
  }

  if (desc->workspace == nullptr || desc->workspace_bytes < need_bytes) {
    char msg[256];
    std::snprintf(
        msg, sizeof(msg),
        "onecat_moe_fused_forward: workspace too small (got %zu B, need %zu B)",
        desc->workspace_bytes, need_bytes);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* inter_slots = reinterpret_cast<half*>(ws);
  float* out_f32 = OutFp32 ? static_cast<float*>(desc->output)
                           : reinterpret_cast<float*>(ws + inter_bytes);
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_fused_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13_codes = static_cast<const uint8_t*>(desc->w13_codes);
  const auto* w2_codes = static_cast<const uint8_t*>(desc->w2_codes);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float),
                      cu_stream),
      "onecat_moe_fused_forward cudaMemsetAsync(out_f32)");
  if (st != ONECAT_OK) {
    return st;
  }

  if (!use_prefill_grouped) {
    if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 && (I % 32) == 0) {
      const dim3 grid_w13(I >> 5, S);
      moe_decode_w13_qpn2_tile_kernel<<<grid_w13, 128, 0, cu_stream>>>(
          hidden, w13_codes, static_cast<const uint8_t*>(desc->w13_scales),
          desc->expert_ids, inter_slots, E, top_k, H, I, desc->swiglu_limit,
          act_mode, w13_code_stride, w13_scale_stride_bytes);
      st = check_kernel_launch("moe_decode_w13_qpn2_tile_kernel");
      if (st != ONECAT_OK) return st;

      const dim3 grid_w2(H >> 5, S);
      moe_decode_w2_qpn2_tile_kernel<<<grid_w2, 128, 0, cu_stream>>>(
          inter_slots, w2_codes, static_cast<const uint8_t*>(desc->w2_scales),
          desc->expert_ids, desc->expert_weights, desc->per_expert_scale,
          out_f32, E, top_k, H, I, w2_code_stride, w2_scale_stride_bytes);
      st = check_kernel_launch("moe_decode_w2_qpn2_tile_kernel");
      if (st != ONECAT_OK) return st;
    } else {
      const dim3 grid_w13(ceil_div(I, 4), S);
      const dim3 grid_w2(ceil_div(H, 4), S);
#define LAUNCH_DECODE_WARP(MODE)                                               \
  do {                                                                         \
    moe_decode_w13_swiglu_warp_kernel<MODE><<<grid_w13, 128, 0, cu_stream>>>(  \
        hidden, w13_codes, desc->w13_scales, desc->expert_ids, inter_slots, E, \
        top_k, H, I, desc->swiglu_limit, act_mode, block_n, block_k,           \
        w13_code_stride, w13_scale_stride_bytes, w13_num_kb);                  \
    st = check_kernel_launch("moe_decode_w13_swiglu_warp_kernel");             \
    if (st != ONECAT_OK) return st;                                            \
    moe_decode_w2_scatter_warp_kernel<MODE><<<grid_w2, 128, 0, cu_stream>>>(   \
        inter_slots, w2_codes, desc->w2_scales, desc->expert_ids,              \
        desc->expert_weights, desc->per_expert_scale, out_f32, E, top_k, H, I, \
        block_n, block_k, w2_code_stride, w2_scale_stride_bytes, w2_num_kb);   \
    st = check_kernel_launch("moe_decode_w2_scatter_warp_kernel");             \
    if (st != ONECAT_OK) return st;                                            \
  } while (0)

      if (desc->layout == ONECAT_LAYOUT_FP8_BLOCK32) {
        LAUNCH_DECODE_WARP(ONECAT_LAYOUT_FP8_BLOCK32);
      } else if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
        LAUNCH_DECODE_WARP(ONECAT_LAYOUT_NVFP4_RAW);
      } else if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
        LAUNCH_DECODE_WARP(ONECAT_LAYOUT_NVFP4_QPN2);
      } else {
        LAUNCH_DECODE_WARP(ONECAT_LAYOUT_MXFP4_V41);
      }
#undef LAUNCH_DECODE_WARP
    }
  } else {
    size_t off = inter_bytes + out_f32_bytes;
    auto* expert_counts = reinterpret_cast<int32_t*>(ws + off);
    off += counts_bytes;
    auto* expert_offsets = reinterpret_cast<int32_t*>(ws + off);
    off += offsets_bytes;
    auto* expert_cursors = reinterpret_cast<int32_t*>(ws + off);
    off += cursors_bytes;
    auto* sorted_slots = reinterpret_cast<int32_t*>(ws + off);
    off += sorted_bytes;
    auto* active_experts = reinterpret_cast<int32_t*>(ws + off);

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(expert_counts, 0,
                        static_cast<size_t>(E) * sizeof(int32_t), cu_stream),
        "onecat_moe_fused_forward cudaMemsetAsync(expert_counts)");
    if (st != ONECAT_OK) return st;

    const int slot_blocks = ceil_div(S, 256);
    moe_count_experts_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, expert_counts, S, E);
    st = check_kernel_launch("moe_count_experts_kernel");
    if (st != ONECAT_OK) return st;

    moe_prefix_sum_experts_kernel<<<1, 1, 0, cu_stream>>>(
        expert_counts, expert_offsets, expert_cursors, active_experts, E);
    st = check_kernel_launch("moe_prefix_sum_experts_kernel");
    if (st != ONECAT_OK) return st;

    moe_scatter_slots_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, expert_cursors, sorted_slots, nullptr, S, E);
    st = check_kernel_launch("moe_scatter_slots_kernel");
    if (st != ONECAT_OK) return st;

    if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 && (I % 32) == 0) {
      const dim3 grid_w13(I >> 5, E);
      moe_prefill_grouped_w13_qpn2_hmma_kernel<<<grid_w13, 128, 0, cu_stream>>>(
          hidden, w13_codes, static_cast<const uint8_t*>(desc->w13_scales),
          expert_offsets, sorted_slots, inter_slots, top_k, H, I,
          desc->swiglu_limit, act_mode, w13_code_stride,
          w13_scale_stride_bytes);
      st = check_kernel_launch("moe_prefill_grouped_w13_qpn2_hmma_kernel");
      if (st != ONECAT_OK) return st;

      const dim3 grid_w2(H >> 5, E);
      moe_prefill_grouped_w2_qpn2_hmma_kernel<<<grid_w2, 128, 0, cu_stream>>>(
          inter_slots, w2_codes, static_cast<const uint8_t*>(desc->w2_scales),
          expert_offsets, sorted_slots, desc->expert_weights,
          desc->per_expert_scale, out_f32, top_k, H, I, w2_code_stride,
          w2_scale_stride_bytes);
      st = check_kernel_launch("moe_prefill_grouped_w2_qpn2_hmma_kernel");
      if (st != ONECAT_OK) return st;
    } else {
      const dim3 grid_w13(ceil_div(I, 4), E);
      const dim3 grid_w2(ceil_div(H, 4), E);
#define LAUNCH_PREFILL_WARP(MODE)                                              \
  do {                                                                         \
    moe_prefill_grouped_w13_warp_kernel<MODE>                                  \
        <<<grid_w13, 128, 0, cu_stream>>>(                                     \
            hidden, w13_codes, desc->w13_scales, expert_offsets, sorted_slots, \
            inter_slots, top_k, H, I, desc->swiglu_limit, act_mode, block_n,   \
            block_k, w13_code_stride, w13_scale_stride_bytes, w13_num_kb);     \
    st = check_kernel_launch("moe_prefill_grouped_w13_warp_kernel");           \
    if (st != ONECAT_OK) return st;                                            \
    moe_prefill_grouped_w2_warp_kernel<MODE><<<grid_w2, 128, 0, cu_stream>>>(  \
        inter_slots, w2_codes, desc->w2_scales, expert_offsets, sorted_slots,  \
        desc->expert_weights, desc->per_expert_scale, out_f32, top_k, H, I,    \
        block_n, block_k, w2_code_stride, w2_scale_stride_bytes, w2_num_kb);   \
    st = check_kernel_launch("moe_prefill_grouped_w2_warp_kernel");            \
    if (st != ONECAT_OK) return st;                                            \
  } while (0)

      if (desc->layout == ONECAT_LAYOUT_FP8_BLOCK32) {
        LAUNCH_PREFILL_WARP(ONECAT_LAYOUT_FP8_BLOCK32);
      } else if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
        LAUNCH_PREFILL_WARP(ONECAT_LAYOUT_NVFP4_RAW);
      } else if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
        LAUNCH_PREFILL_WARP(ONECAT_LAYOUT_NVFP4_QPN2);
      } else {
        LAUNCH_PREFILL_WARP(ONECAT_LAYOUT_MXFP4_V41);
      }
#undef LAUNCH_PREFILL_WARP
    }
  }

  if constexpr (OutFp32) {
    return ONECAT_OK;
  } else {
    auto* output = static_cast<half*>(desc->output);
    const size_t out_numel = static_cast<size_t>(M) * H;
    const int cast_blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
    moe_fp32_to_fp16_kernel<<<cast_blocks, 256, 0, cu_stream>>>(out_f32, output,
                                                                out_numel);
    return check_kernel_launch("moe_fp32_to_fp16_kernel");
  }
}


}  // namespace

namespace onecat::sm70::moe_detail {

OnecatStatus launch_moe_count_experts(const int32_t* expert_ids,
                                      int32_t* counts, int total_slots,
                                      int num_experts, cudaStream_t cu_stream) {
  const int slot_blocks = ceil_div(total_slots, 256);
  moe_count_experts_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
      expert_ids, counts, total_slots, num_experts);
  return check_kernel_launch("moe_count_experts_kernel");
}

OnecatStatus launch_moe_scatter_slots(const int32_t* expert_ids,
                                      int32_t* cursors, int32_t* perm,
                                      int32_t* inv_perm, int total_slots,
                                      int num_experts, cudaStream_t cu_stream) {
  const int slot_blocks = ceil_div(total_slots, 256);
  moe_scatter_slots_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
      expert_ids, cursors, perm, inv_perm, total_slots, num_experts);
  return check_kernel_launch("moe_scatter_slots_kernel");
}

}  // namespace onecat::sm70::moe_detail

extern "C" OnecatStatus onecat_moe_fused_forward(OnecatSession sess,
                                                 const OnecatMoeFusedDesc* desc,
                                                 OnecatStream stream) {
  return moe_fused_forward_impl<false>(sess, desc, stream);
}

extern "C" OnecatStatus onecat_moe_fused_forward_fp32(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream) {
  return moe_fused_forward_impl<true>(sess, desc, stream);
}
