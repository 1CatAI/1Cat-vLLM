// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Unified WNA16 MoE (AWQ / GPTQ / W4A16 / W8A16) SM70.
// Supports both Decode (M <= 16, warp-cooperative direct route execution) and
// Prefill (M > 16, device-side expert-grouped HMMA884 / 4-row reuse execution)
// across 4-bit & 8-bit, symmetric & asymmetric (int4/int8/FP16 zeros),
// ROW_MAJOR, AWQ_QPN, and MARLIN layouts, with optional swiglu_limit clamping.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "../gemm/wna16_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::moe_gated_act_f32;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::wna16_detail::dequant_qpn_to_mma_b;
using onecat::sm70::wna16_detail::dequant_u4x8_qpn_to_h2;
using onecat::sm70::wna16_detail::dequant_u8x8_to_h2;
using onecat::sm70::wna16_detail::dot8_qpn_anygroup_f32;
using onecat::sm70::wna16_detail::dot8_unscaled_linear_f32;
using onecat::sm70::wna16_detail::kZpFp16;
using onecat::sm70::wna16_detail::kZpPackedInt;
using onecat::sm70::wna16_detail::kZpSymmetric;
using onecat::sm70::wna16_detail::load_a8_safe;
using onecat::sm70::wna16_detail::load_zp_qpn_f32;
using onecat::sm70::wna16_detail::load_zp_qpn_half;
using onecat::sm70::wna16_detail::warp_dot_rowmajor_rows;
using onecat::sm70::wna16_detail::wna16_qweight_bytes;
using onecat::sm70::wna16_detail::wna16_qzeros_bytes;
using onecat::sm70::wna16_detail::wna16_scales_bytes;
using onecat::sm70::wna16_detail::wna16_validate_quant_params;
using onecat::sm70::wna16_detail::wna16_zp_mode;

// ============================================================================
// 1. Decode Direct-Route MoE Kernels (num_tokens <= 16)
// ============================================================================

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_decode_w13_qpn_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int total_slots, int num_experts, int top_k, int hidden_size,
    int inter_size, int eff_group, float swiglu_limit, int32_t activation,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kSplitK = 4;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ float s_g[kSplitK][32];
  __shared__ float s_u[kSplitK][32];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const bool valid = (col < inter_size);
  const int n_total = 2 * inter_size;
  const int k_chunks = hidden_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots;
       slot += static_cast<int>(gridDim.y)) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      continue;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (valid && kc_begin < kc_end) {
      const void* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
      const auto* e_sc = reinterpret_cast<const half*>(
          w13_sc + static_cast<size_t>(e) * sc_stride);
      const void* e_qz = (w13_qz != nullptr)
                             ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                             : nullptr;
      const half* x_row =
          hidden_states + static_cast<size_t>(slot / top_k) * hidden_size;

      if ((eff_group & 7) == 0) {
        const int kc_per_group = eff_group >> 3;
        const int row_g = col;
        const int row_u = inter_size + col;
        const int t_g = row_g >> 5;
        const int r_g = row_g & 31;
        const int tile_rows_g =
            ((t_g << 5) + 32 <= n_total) ? 32 : (n_total - (t_g << 5));
        size_t idx_g = static_cast<size_t>(t_g << 5) * k_chunks +
                       static_cast<size_t>(kc_begin) * tile_rows_g + r_g;

        const int t_u = row_u >> 5;
        const int r_u = row_u & 31;
        const int tile_rows_u =
            ((t_u << 5) + 32 <= n_total) ? 32 : (n_total - (t_u << 5));
        size_t idx_u = static_cast<size_t>(t_u << 5) * k_chunks +
                       static_cast<size_t>(kc_begin) * tile_rows_u + r_u;

        const auto* qw_u32 = static_cast<const uint32_t*>(e_qw);
        const auto* qw_u2 = static_cast<const uint2*>(e_qw);

        int kc = kc_begin;
        int g = kc / kc_per_group;
        int rem = kc_per_group - (kc - g * kc_per_group);
        while (kc < kc_end) {
          const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
          const float sc_g = __half2float(
              __ldg(e_sc + static_cast<size_t>(g) * n_total + row_g));
          const float zp_g =
              load_zp_qpn_f32<Bits, ZpMode>(e_qz, row_g, g, n_total);
          const float sc_u = __half2float(
              __ldg(e_sc + static_cast<size_t>(g) * n_total + row_u));
          const float zp_u =
              load_zp_qpn_f32<Bits, ZpMode>(e_qz, row_u, g, n_total);

          float grp_g = 0.0f;
          float grp_u = 0.0f;
#pragma unroll 4
          for (; kc < kc_stop; ++kc) {
            const uint4 a_vec = load_a8_safe(x_row + (kc << 3));
            half2 h0, h1, h2, h3;
            if constexpr (Bits == 4) {
              dequant_u4x8_qpn_to_h2<!kHasZp>(__ldcs(qw_u32 + idx_g), h0, h1,
                                              h2, h3);
            } else {
              dequant_u8x8_to_h2<!kHasZp>(__ldcs(qw_u2 + idx_g), h0, h1, h2,
                                           h3);
            }
            grp_g +=
                dot8_unscaled_linear_f32<kHasZp>(h0, h1, h2, h3, a_vec, zp_g);
            idx_g += static_cast<size_t>(tile_rows_g);

            if constexpr (Bits == 4) {
              dequant_u4x8_qpn_to_h2<!kHasZp>(__ldcs(qw_u32 + idx_u), h0, h1,
                                              h2, h3);
            } else {
              dequant_u8x8_to_h2<!kHasZp>(__ldcs(qw_u2 + idx_u), h0, h1, h2,
                                           h3);
            }
            grp_u +=
                dot8_unscaled_linear_f32<kHasZp>(h0, h1, h2, h3, a_vec, zp_u);
            idx_u += static_cast<size_t>(tile_rows_u);
          }
          acc_g = fmaf(grp_g, sc_g, acc_g);
          acc_u = fmaf(grp_u, sc_u, acc_u);
          ++g;
          rem = kc_per_group;
        }
      } else {
        for (int kc = kc_begin; kc < kc_end; ++kc) {
          const uint4 a_vec = load_a8_safe(x_row + (kc << 3));
          acc_g += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              e_qw, e_sc, e_qz, col, kc, n_total, k_chunks, eff_group, a_vec);
          acc_u += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              e_qw, e_sc, e_qz, inter_size + col, kc, n_total, k_chunks,
              eff_group, a_vec);
        }
      }
    }

    s_g[warp][lane] = acc_g;
    s_u[warp][lane] = acc_u;
    __syncthreads();

    if (warp == 0 && valid) {
      float gf = s_g[0][lane] + s_g[1][lane] + s_g[2][lane] + s_g[3][lane];
      float uf = s_u[0][lane] + s_u[1][lane] + s_u[2][lane] + s_u[3][lane];
      apply_swiglu_limit(gf, uf, swiglu_limit);
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(moe_gated_act_f32(gf, uf, activation));
    }
    if (slot + static_cast<int>(gridDim.y) < total_slots) {
      __syncthreads();
    }
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_decode_w2_qpn_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int total_slots, int num_experts, int top_k, int hidden_size,
    int inter_size, int eff_group, size_t qw_stride, size_t sc_stride,
    size_t qz_stride) {
  constexpr int kSplitK = 4;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ float s_out[kSplitK][32];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const bool valid = (col < hidden_size);
  const int k_chunks = inter_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots;
       slot += static_cast<int>(gridDim.y)) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      continue;
    }

    float acc = 0.0f;
    if (valid && kc_begin < kc_end) {
      const void* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
      const auto* e_sc = reinterpret_cast<const half*>(
          w2_sc + static_cast<size_t>(e) * sc_stride);
      const void* e_qz = (w2_qz != nullptr)
                             ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                             : nullptr;
      const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;

      if ((eff_group & 7) == 0) {
        const int kc_per_group = eff_group >> 3;
        const int t = col >> 5;
        const int r = col & 31;
        const int tile_rows =
            ((t << 5) + 32 <= hidden_size) ? 32 : (hidden_size - (t << 5));
        size_t q_idx = static_cast<size_t>(t << 5) * k_chunks +
                       static_cast<size_t>(kc_begin) * tile_rows + r;
        const auto* qw_u32 = static_cast<const uint32_t*>(e_qw);
        const auto* qw_u2 = static_cast<const uint2*>(e_qw);

        int kc = kc_begin;
        int g = kc / kc_per_group;
        int rem = kc_per_group - (kc - g * kc_per_group);
        while (kc < kc_end) {
          const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
          const float sc = __half2float(
              __ldg(e_sc + static_cast<size_t>(g) * hidden_size + col));
          const float zp =
              load_zp_qpn_f32<Bits, ZpMode>(e_qz, col, g, hidden_size);
          float grp = 0.0f;
#pragma unroll 4
          for (; kc < kc_stop; ++kc) {
            const uint4 a_vec = load_a8_safe(a_row + (kc << 3));
            half2 h0, h1, h2, h3;
            if constexpr (Bits == 4) {
              dequant_u4x8_qpn_to_h2<!kHasZp>(__ldcs(qw_u32 + q_idx), h0, h1,
                                              h2, h3);
            } else {
              dequant_u8x8_to_h2<!kHasZp>(__ldcs(qw_u2 + q_idx), h0, h1, h2,
                                           h3);
            }
            grp +=
                dot8_unscaled_linear_f32<kHasZp>(h0, h1, h2, h3, a_vec, zp);
            q_idx += static_cast<size_t>(tile_rows);
          }
          acc = fmaf(grp, sc, acc);
          ++g;
          rem = kc_per_group;
        }
      } else {
        for (int kc = kc_begin; kc < kc_end; ++kc) {
          const uint4 a_vec = load_a8_safe(a_row + (kc << 3));
          acc += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              e_qw, e_sc, e_qz, col, kc, hidden_size, k_chunks, eff_group,
              a_vec);
        }
      }
    }

    s_out[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && valid) {
      const float sum =
          s_out[0][lane] + s_out[1][lane] + s_out[2][lane] + s_out[3][lane];
      const int tok = slot / top_k;
      const float e_scale =
          (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
      const float w_tok = __ldg(expert_weights + slot) * e_scale;
      atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + col,
                sum * w_tok);
    }
    if (slot + static_cast<int>(gridDim.y) < total_slots) {
      __syncthreads();
    }
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_decode_w13_rowmajor_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int total_slots, int num_experts, int top_k, int hidden_size,
    int inter_size, int eff_group, int num_groups, float swiglu_limit,
    int32_t activation, size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= inter_size) {
    return;
  }

  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots;
       slot += static_cast<int>(gridDim.y)) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      continue;
    }

    const uint8_t* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
    const auto* e_sc = reinterpret_cast<const half*>(
        w13_sc + static_cast<size_t>(e) * sc_stride);
    const void* e_qz = (w13_qz != nullptr)
                           ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                           : nullptr;
    const half* x_row =
        hidden_states + static_cast<size_t>(slot / top_k) * hidden_size;

    float g0, g1, g2, g3, u0, u1, u2, u3;
    warp_dot_rowmajor_rows<Bits, ZpMode, 1>(
        e_qw, e_sc, e_qz, col, hidden_size, eff_group, num_groups, x_row,
        nullptr, nullptr, nullptr, lane, g0, g1, g2, g3);
    warp_dot_rowmajor_rows<Bits, ZpMode, 1>(
        e_qw, e_sc, e_qz, inter_size + col, hidden_size, eff_group, num_groups,
        x_row, nullptr, nullptr, nullptr, lane, u0, u1, u2, u3);
    g0 = warp_reduce_sum(g0);
    u0 = warp_reduce_sum(u0);
    if (lane == 0) {
      apply_swiglu_limit(g0, u0, swiglu_limit);
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(moe_gated_act_f32(g0, u0, activation));
    }
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_decode_w2_rowmajor_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int total_slots, int num_experts, int top_k, int hidden_size,
    int inter_size, int eff_group, int num_groups, size_t qw_stride,
    size_t sc_stride, size_t qz_stride) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= hidden_size) {
    return;
  }

  for (int slot = static_cast<int>(blockIdx.y); slot < total_slots;
       slot += static_cast<int>(gridDim.y)) {
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      continue;
    }

    const uint8_t* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
    const auto* e_sc = reinterpret_cast<const half*>(
        w2_sc + static_cast<size_t>(e) * sc_stride);
    const void* e_qz = (w2_qz != nullptr)
                           ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                           : nullptr;
    const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;

    float y0, y1, y2, y3;
    warp_dot_rowmajor_rows<Bits, ZpMode, 1>(
        e_qw, e_sc, e_qz, col, inter_size, eff_group, num_groups, a_row,
        nullptr, nullptr, nullptr, lane, y0, y1, y2, y3);
    y0 = warp_reduce_sum(y0);
    if (lane == 0) {
      const int tok = slot / top_k;
      const float e_scale =
          (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;
      const float w_tok = __ldg(expert_weights + slot) * e_scale;
      atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + col,
                y0 * w_tok);
    }
  }
}

// ============================================================================
// 3. Prefill Device-Side Token-by-Expert Grouping (Zero Host Sync!)
// ============================================================================

__global__ __launch_bounds__(256, 2) void moe_wna16_count_experts_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ expert_counts,
    int total_slots, int num_experts) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_slots) {
    const int32_t e = expert_ids[idx];
    if (e >= 0 && e < num_experts) {
      atomicAdd(expert_counts + e, 1);
    }
  }
}

__global__ __launch_bounds__(32, 1) void moe_wna16_prefix_sum_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets, int32_t* __restrict__ expert_cursors,
    int num_experts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int32_t acc = 0;
    for (int e = 0; e < num_experts; ++e) {
      expert_offsets[e] = acc;
      expert_cursors[e] = acc;
      acc += expert_counts[e];
    }
    expert_offsets[num_experts] = acc;
  }
}

__global__ __launch_bounds__(256, 2) void moe_wna16_scatter_slots_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ sorted_slots,
    int total_slots, int num_experts) {
  const int slot = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot < total_slots) {
    const int32_t e = expert_ids[slot];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(expert_cursors + e, 1);
      sorted_slots[pos] = slot;
    }
  }
}

// ============================================================================
// 4. Prefill Grouped Expert Kernels (HMMA884 QPN + 4-Row Reuse Warp)
// ============================================================================

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w13_qpn_hmma_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_slots,
    int top_k, int hidden_size, int inter_size, int kc_per_group,
    float swiglu_limit, int32_t activation, size_t qw_stride, size_t sc_stride,
    size_t qz_stride) {
  constexpr int kSplitK = 4;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ float partials_g[kSplitK][256];
  __shared__ float partials_u[kSplitK][256];

  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col_in_tile = qpn2_col_from_lane(lane);
  const int n_total = 2 * inter_size;
  const int inter_tiles = inter_size >> 5;
  const int row_g = tile * 32 + col_in_tile;
  const int row_u = inter_size + row_g;

  const int k_chunks = hidden_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  const void* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w13_qz != nullptr) ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                          : nullptr;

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

    if (kc_begin < kc_end) {
      size_t idx_g =
          (static_cast<size_t>(tile) * k_chunks + kc_begin) * 32u + col_in_tile;
      size_t idx_u =
          (static_cast<size_t>(tile + inter_tiles) * k_chunks + kc_begin) * 32u +
          col_in_tile;
      int kc = kc_begin;
      int g = kc / kc_per_group;
      int rem = kc_per_group - (kc - g * kc_per_group);

      while (kc < kc_end) {
        const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
        const half sc_gh = __ldg(e_sc + static_cast<size_t>(g) * n_total + row_g);
        const half sc_uh = __ldg(e_sc + static_cast<size_t>(g) * n_total + row_u);
        const half2 sc_g2 = __halves2half2(sc_gh, sc_gh);
        const half2 sc_u2 = __halves2half2(sc_uh, sc_uh);
        const uint32_t zero_u32 = 0u;
        half2 zp_g2 = *reinterpret_cast<const half2*>(&zero_u32);
        half2 zp_u2 = *reinterpret_cast<const half2*>(&zero_u32);
        if constexpr (kHasZp) {
          const half zg = load_zp_qpn_half<Bits, ZpMode>(e_qz, row_g, g, n_total);
          const half zu = load_zp_qpn_half<Bits, ZpMode>(e_qz, row_u, g, n_total);
          zp_g2 = __halves2half2(zg, zg);
          zp_u2 = __halves2half2(zu, zu);
        }

        for (; kc < kc_stop; ++kc) {
          const uint4 a_vec =
              (a_ptr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(a_ptr + (kc << 3)))
                  : make_uint4(0u, 0u, 0u, 0u);
          uint32_t w0, w1, w2, w3;
          dequant_qpn_to_mma_b<Bits, ZpMode>(e_qw, idx_g, sc_g2, zp_g2, w0, w1,
                                             w2, w3);
          idx_g += 32u;
          acc_g.mma(a_vec.x, a_vec.y, w0, w1);
          acc_g.mma(a_vec.z, a_vec.w, w2, w3);

          dequant_qpn_to_mma_b<Bits, ZpMode>(e_qw, idx_u, sc_u2, zp_u2, w0, w1,
                                             w2, w3);
          idx_u += 32u;
          acc_u.mma(a_vec.x, a_vec.y, w0, w1);
          acc_u.mma(a_vec.z, a_vec.w, w2, w3);
        }
        ++g;
        rem = kc_per_group;
      }
    }

    acc_g.store_smem(partials_g[warp], 0, 32, lane);
    acc_u.store_smem(partials_u[warp], 0, 32, lane);
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < 256; idx += 128) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (r < chunk_m) {
        float gf = partials_g[0][idx] + partials_g[1][idx] +
                   partials_g[2][idx] + partials_g[3][idx];
        float uf = partials_u[0][idx] + partials_u[1][idx] +
                   partials_u[2][idx] + partials_u[3][idx];
        apply_swiglu_limit(gf, uf, swiglu_limit);
        const int dst_slot = __ldg(sorted_slots + pos + r);
        inter_slots[static_cast<size_t>(dst_slot) * inter_size + tile * 32 + c] =
            __float2half_rn(moe_gated_act_f32(gf, uf, activation));
      }
    }
    __syncthreads();
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w2_qpn_hmma_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int top_k, int hidden_size, int inter_size, int kc_per_group,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kSplitK = 4;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ float partials[kSplitK][256];

  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;

  const int tile = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col_in_tile = qpn2_col_from_lane(lane);
  const int row_n = tile * 32 + col_in_tile;

  const int k_chunks = inter_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  const void* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w2_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w2_qz != nullptr) ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  for (int pos = beg; pos < end; pos += 8) {
    const int chunk_m = (pos + 8 <= end) ? 8 : (end - pos);
    const int slot_id =
        (local_row < chunk_m) ? __ldg(sorted_slots + pos + local_row) : -1;
    const half* a_ptr =
        (slot_id >= 0) ? (inter_slots + static_cast<size_t>(slot_id) * inter_size)
                       : nullptr;

    MmaAcc8 acc;
    acc.zero();

    if (kc_begin < kc_end) {
      size_t q_idx =
          (static_cast<size_t>(tile) * k_chunks + kc_begin) * 32u + col_in_tile;
      int kc = kc_begin;
      int g = kc / kc_per_group;
      int rem = kc_per_group - (kc - g * kc_per_group);

      while (kc < kc_end) {
        const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
        const half sc_h = __ldg(e_sc + static_cast<size_t>(g) * hidden_size + row_n);
        const half2 sc_h2 = __halves2half2(sc_h, sc_h);
        const uint32_t zero_u32 = 0u;
        half2 zp_h2 = *reinterpret_cast<const half2*>(&zero_u32);
        if constexpr (kHasZp) {
          const half zh = load_zp_qpn_half<Bits, ZpMode>(e_qz, row_n, g, hidden_size);
          zp_h2 = __halves2half2(zh, zh);
        }

        for (; kc < kc_stop; ++kc) {
          const uint4 a_vec =
              (a_ptr != nullptr)
                  ? __ldg(reinterpret_cast<const uint4*>(a_ptr + (kc << 3)))
                  : make_uint4(0u, 0u, 0u, 0u);
          uint32_t w0, w1, w2, w3;
          dequant_qpn_to_mma_b<Bits, ZpMode>(e_qw, q_idx, sc_h2, zp_h2, w0, w1,
                                             w2, w3);
          q_idx += 32u;
          acc.mma(a_vec.x, a_vec.y, w0, w1);
          acc.mma(a_vec.z, a_vec.w, w2, w3);
        }
        ++g;
        rem = kc_per_group;
      }
    }

    acc.store_smem(partials[warp], 0, 32, lane);
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < 256; idx += 128) {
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

// Grouped QPN 4-row reuse warp fallback (for I%32!=0, H%32!=0, or odd group_size).
template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w13_qpn_warp_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_slots,
    int top_k, int hidden_size, int inter_size, int eff_group,
    float swiglu_limit, int32_t activation, size_t qw_stride, size_t sc_stride,
    size_t qz_stride) {
  constexpr int kSplitK = 4;
  __shared__ float s_g[kSplitK][4][32];
  __shared__ float s_u[kSplitK][4][32];

  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const bool valid = (col < inter_size);
  const int n_total = 2 * inter_size;
  const int k_chunks = hidden_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  const void* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w13_qz != nullptr) ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                          : nullptr;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;
    const half* a0 = hidden_states + static_cast<size_t>(s0 / top_k) * hidden_size;
    const half* a1 = (s1 >= 0) ? (hidden_states + static_cast<size_t>(s1 / top_k) * hidden_size) : nullptr;
    const half* a2 = (s2 >= 0) ? (hidden_states + static_cast<size_t>(s2 / top_k) * hidden_size) : nullptr;
    const half* a3 = (s3 >= 0) ? (hidden_states + static_cast<size_t>(s3 / top_k) * hidden_size) : nullptr;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (valid && kc_begin < kc_end) {
      for (int kc = kc_begin; kc < kc_end; ++kc) {
        const int k_off = kc << 3;
        const uint4 v0 = load_a8_safe(a0 + k_off);
        g0 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, n_total, k_chunks, eff_group, v0);
        u0 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, inter_size + col, kc, n_total, k_chunks, eff_group, v0);
        if (cnt > 1) {
          const uint4 v1 = load_a8_safe(a1 + k_off);
          g1 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, n_total, k_chunks, eff_group, v1);
          u1 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, inter_size + col, kc, n_total, k_chunks, eff_group, v1);
        }
        if (cnt > 2) {
          const uint4 v2 = load_a8_safe(a2 + k_off);
          g2 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, n_total, k_chunks, eff_group, v2);
          u2 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, inter_size + col, kc, n_total, k_chunks, eff_group, v2);
        }
        if (cnt > 3) {
          const uint4 v3 = load_a8_safe(a3 + k_off);
          g3 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, n_total, k_chunks, eff_group, v3);
          u3 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, inter_size + col, kc, n_total, k_chunks, eff_group, v3);
        }
      }
    }
    s_g[warp][0][lane] = g0;
    s_g[warp][1][lane] = g1;
    s_g[warp][2][lane] = g2;
    s_g[warp][3][lane] = g3;
    s_u[warp][0][lane] = u0;
    s_u[warp][1][lane] = u1;
    s_u[warp][2][lane] = u2;
    s_u[warp][3][lane] = u3;
    __syncthreads();

    if (warp < cnt && valid) {
      float gf = s_g[0][warp][lane] + s_g[1][warp][lane] + s_g[2][warp][lane] + s_g[3][warp][lane];
      float uf = s_u[0][warp][lane] + s_u[1][warp][lane] + s_u[2][warp][lane] + s_u[3][warp][lane];
      apply_swiglu_limit(gf, uf, swiglu_limit);
      const int dst_slot = __ldg(sorted_slots + pos + warp);
      inter_slots[static_cast<size_t>(dst_slot) * inter_size + col] =
          __float2half_rn(moe_gated_act_f32(gf, uf, activation));
    }
    __syncthreads();
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w2_qpn_warp_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int top_k, int hidden_size, int inter_size, int eff_group,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  constexpr int kSplitK = 4;
  __shared__ float s_out[kSplitK][4][32];

  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const bool valid = (col < hidden_size);
  const int k_chunks = inter_size >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  const void* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w2_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w2_qz != nullptr) ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;
    const half* a0 = inter_slots + static_cast<size_t>(s0) * inter_size;
    const half* a1 = (s1 >= 0) ? (inter_slots + static_cast<size_t>(s1) * inter_size) : nullptr;
    const half* a2 = (s2 >= 0) ? (inter_slots + static_cast<size_t>(s2) * inter_size) : nullptr;
    const half* a3 = (s3 >= 0) ? (inter_slots + static_cast<size_t>(s3) * inter_size) : nullptr;

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (valid && kc_begin < kc_end) {
      for (int kc = kc_begin; kc < kc_end; ++kc) {
        const int k_off = kc << 3;
        y0 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, hidden_size, k_chunks, eff_group, load_a8_safe(a0 + k_off));
        if (cnt > 1) y1 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, hidden_size, k_chunks, eff_group, load_a8_safe(a1 + k_off));
        if (cnt > 2) y2 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, hidden_size, k_chunks, eff_group, load_a8_safe(a2 + k_off));
        if (cnt > 3) y3 += dot8_qpn_anygroup_f32<Bits, ZpMode>(e_qw, e_sc, e_qz, col, kc, hidden_size, k_chunks, eff_group, load_a8_safe(a3 + k_off));
      }
    }
    s_out[warp][0][lane] = y0;
    s_out[warp][1][lane] = y1;
    s_out[warp][2][lane] = y2;
    s_out[warp][3][lane] = y3;
    __syncthreads();

    if (warp < cnt && valid) {
      const float sum = s_out[0][warp][lane] + s_out[1][warp][lane] +
                        s_out[2][warp][lane] + s_out[3][warp][lane];
      const int dst_slot = __ldg(sorted_slots + pos + warp);
      const int tok = dst_slot / top_k;
      const float w_tok = __ldg(expert_weights + dst_slot) * e_scale;
      atomicAdd(out_f32 + static_cast<size_t>(tok) * hidden_size + col,
                sum * w_tok);
    }
    __syncthreads();
  }
}

// Grouped ROW_MAJOR / MARLIN 4-row reuse warp kernels.
template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w13_rowmajor_kernel(
    const half* __restrict__ hidden_states, const uint8_t* __restrict__ w13_qw,
    const uint8_t* __restrict__ w13_sc, const uint8_t* __restrict__ w13_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots, half* __restrict__ inter_slots,
    int top_k, int hidden_size, int inter_size, int eff_group, int num_groups,
    float swiglu_limit, int32_t activation, size_t qw_stride, size_t sc_stride,
    size_t qz_stride) {
  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= inter_size) {
    return;
  }

  const uint8_t* e_qw = w13_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w13_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w13_qz != nullptr) ? (w13_qz + static_cast<size_t>(e) * qz_stride)
                          : nullptr;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;
    const half* a0 = hidden_states + static_cast<size_t>(s0 / top_k) * hidden_size;
    const half* a1 = (s1 >= 0) ? (hidden_states + static_cast<size_t>(s1 / top_k) * hidden_size) : nullptr;
    const half* a2 = (s2 >= 0) ? (hidden_states + static_cast<size_t>(s2 / top_k) * hidden_size) : nullptr;
    const half* a3 = (s3 >= 0) ? (hidden_states + static_cast<size_t>(s3 / top_k) * hidden_size) : nullptr;

    float g0, g1, g2, g3, u0, u1, u2, u3;
    warp_dot_rowmajor_rows<Bits, ZpMode, 4>(
        e_qw, e_sc, e_qz, col, hidden_size, eff_group, num_groups, a0, a1, a2,
        a3, lane, g0, g1, g2, g3);
    warp_dot_rowmajor_rows<Bits, ZpMode, 4>(
        e_qw, e_sc, e_qz, inter_size + col, hidden_size, eff_group, num_groups,
        a0, a1, a2, a3, lane, u0, u1, u2, u3);

    g0 = warp_reduce_sum(g0);
    u0 = warp_reduce_sum(u0);
    if (cnt > 1) { g1 = warp_reduce_sum(g1); u1 = warp_reduce_sum(u1); }
    if (cnt > 2) { g2 = warp_reduce_sum(g2); u2 = warp_reduce_sum(u2); }
    if (cnt > 3) { g3 = warp_reduce_sum(g3); u3 = warp_reduce_sum(u3); }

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

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void moe_wna16_prefill_w2_rowmajor_kernel(
    const half* __restrict__ inter_slots, const uint8_t* __restrict__ w2_qw,
    const uint8_t* __restrict__ w2_sc, const uint8_t* __restrict__ w2_qz,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale, float* __restrict__ out_f32,
    int top_k, int hidden_size, int inter_size, int eff_group, int num_groups,
    size_t qw_stride, size_t sc_stride, size_t qz_stride) {
  const int e = static_cast<int>(blockIdx.y);
  const int beg = __ldg(expert_offsets + e);
  const int end = __ldg(expert_offsets + e + 1);
  if (beg >= end) {
    return;
  }
  const float e_scale =
      (per_expert_scale != nullptr) ? __ldg(per_expert_scale + e) : 1.0f;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= hidden_size) {
    return;
  }

  const uint8_t* e_qw = w2_qw + static_cast<size_t>(e) * qw_stride;
  const auto* e_sc =
      reinterpret_cast<const half*>(w2_sc + static_cast<size_t>(e) * sc_stride);
  const void* e_qz =
      (w2_qz != nullptr) ? (w2_qz + static_cast<size_t>(e) * qz_stride)
                         : nullptr;

  for (int pos = beg; pos < end; pos += 4) {
    const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
    const int s0 = __ldg(sorted_slots + pos + 0);
    const int s1 = (cnt > 1) ? __ldg(sorted_slots + pos + 1) : -1;
    const int s2 = (cnt > 2) ? __ldg(sorted_slots + pos + 2) : -1;
    const int s3 = (cnt > 3) ? __ldg(sorted_slots + pos + 3) : -1;
    const half* a0 = inter_slots + static_cast<size_t>(s0) * inter_size;
    const half* a1 = (s1 >= 0) ? (inter_slots + static_cast<size_t>(s1) * inter_size) : nullptr;
    const half* a2 = (s2 >= 0) ? (inter_slots + static_cast<size_t>(s2) * inter_size) : nullptr;
    const half* a3 = (s3 >= 0) ? (inter_slots + static_cast<size_t>(s3) * inter_size) : nullptr;

    float y0, y1, y2, y3;
    warp_dot_rowmajor_rows<Bits, ZpMode, 4>(
        e_qw, e_sc, e_qz, col, inter_size, eff_group, num_groups, a0, a1, a2,
        a3, lane, y0, y1, y2, y3);

    y0 = warp_reduce_sum(y0);
    if (cnt > 1) y1 = warp_reduce_sum(y1);
    if (cnt > 2) y2 = warp_reduce_sum(y2);
    if (cnt > 3) y3 = warp_reduce_sum(y3);

    if (lane == 0) {
      atomicAdd(out_f32 + static_cast<size_t>(s0 / top_k) * hidden_size + col,
                y0 * __ldg(expert_weights + s0) * e_scale);
      if (cnt > 1)
        atomicAdd(out_f32 + static_cast<size_t>(s1 / top_k) * hidden_size + col,
                  y1 * __ldg(expert_weights + s1) * e_scale);
      if (cnt > 2)
        atomicAdd(out_f32 + static_cast<size_t>(s2 / top_k) * hidden_size + col,
                  y2 * __ldg(expert_weights + s2) * e_scale);
      if (cnt > 3)
        atomicAdd(out_f32 + static_cast<size_t>(s3 / top_k) * hidden_size + col,
                  y3 * __ldg(expert_weights + s3) * e_scale);
    }
  }
}

__global__ __launch_bounds__(256, 2) void moe_wna16_fp32_to_fp16_kernel(
    const float* __restrict__ in_f32, half* __restrict__ out_fp16,
    size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += stride) {
    out_fp16[i] = __float2half_rn(in_f32[i]);
  }
}

// ============================================================================
// 5. Typed Launch Helpers for W13 & W2 (Decode + Prefill)
// ============================================================================

template <int Bits, int ZpMode>
OnecatStatus launch_moe_w13_typed(
    bool use_prefill, bool is_qpn, bool use_hmma, const half* hidden,
    const uint8_t* w13_qw, const uint8_t* w13_sc, const uint8_t* w13_qz,
    const int32_t* expert_ids, const int32_t* expert_offsets,
    const int32_t* sorted_slots, half* inter_slots, int S, int E, int top_k,
    int H, int I, int eff_g13, int ng_13, float swiglu_limit,
    int32_t activation, size_t qw_stride, size_t sc_stride, size_t qz_stride,
    cudaStream_t cu_stream) {
  if (!use_prefill) {
    const unsigned grid_y = static_cast<unsigned>(std::min<int>(S, 65535));
    if (is_qpn) {
      const dim3 grid(ceil_div(I, 32), grid_y);
      moe_wna16_decode_w13_qpn_kernel<Bits, ZpMode>
          <<<grid, 128, 0, cu_stream>>>(hidden, w13_qw, w13_sc, w13_qz,
                                        expert_ids, inter_slots, S, E, top_k, H,
                                        I, eff_g13, swiglu_limit, activation,
                                        qw_stride, sc_stride, qz_stride);
      return check_kernel_launch("moe_wna16_decode_w13_qpn_kernel");
    }
    const dim3 grid(ceil_div(I, 4), grid_y);
    moe_wna16_decode_w13_rowmajor_kernel<Bits, ZpMode>
        <<<grid, 128, 0, cu_stream>>>(hidden, w13_qw, w13_sc, w13_qz,
                                      expert_ids, inter_slots, S, E, top_k, H,
                                      I, eff_g13, ng_13, swiglu_limit,
                                      activation, qw_stride, sc_stride,
                                      qz_stride);
    return check_kernel_launch("moe_wna16_decode_w13_rowmajor_kernel");
  }

  if (is_qpn) {
    if (use_hmma) {
      const dim3 grid(I >> 5, E);
      moe_wna16_prefill_w13_qpn_hmma_kernel<Bits, ZpMode>
          <<<grid, 128, 0, cu_stream>>>(hidden, w13_qw, w13_sc, w13_qz,
                                        expert_offsets, sorted_slots,
                                        inter_slots, top_k, H, I, eff_g13 >> 3,
                                        swiglu_limit, activation, qw_stride,
                                        sc_stride, qz_stride);
      return check_kernel_launch("moe_wna16_prefill_w13_qpn_hmma_kernel");
    }
    const dim3 grid(ceil_div(I, 32), E);
    moe_wna16_prefill_w13_qpn_warp_kernel<Bits, ZpMode>
        <<<grid, 128, 0, cu_stream>>>(hidden, w13_qw, w13_sc, w13_qz,
                                      expert_offsets, sorted_slots, inter_slots,
                                      top_k, H, I, eff_g13, swiglu_limit,
                                      activation, qw_stride, sc_stride,
                                      qz_stride);
    return check_kernel_launch("moe_wna16_prefill_w13_qpn_warp_kernel");
  }

  const dim3 grid(ceil_div(I, 4), E);
  moe_wna16_prefill_w13_rowmajor_kernel<Bits, ZpMode>
      <<<grid, 128, 0, cu_stream>>>(hidden, w13_qw, w13_sc, w13_qz,
                                    expert_offsets, sorted_slots, inter_slots,
                                    top_k, H, I, eff_g13, ng_13, swiglu_limit,
                                    activation, qw_stride, sc_stride,
                                    qz_stride);
  return check_kernel_launch("moe_wna16_prefill_w13_rowmajor_kernel");
}

template <int Bits, int ZpMode>
OnecatStatus launch_moe_w2_typed(
    bool use_prefill, bool is_qpn, bool use_hmma, const half* inter_slots,
    const uint8_t* w2_qw, const uint8_t* w2_sc, const uint8_t* w2_qz,
    const int32_t* expert_ids, const int32_t* expert_offsets,
    const int32_t* sorted_slots, const float* expert_weights,
    const float* per_expert_scale, float* out_f32, int S, int E, int top_k,
    int H, int I, int eff_g2, int ng_2, size_t qw_stride, size_t sc_stride,
    size_t qz_stride, cudaStream_t cu_stream) {
  if (!use_prefill) {
    const unsigned grid_y = static_cast<unsigned>(std::min<int>(S, 65535));
    if (is_qpn) {
      const dim3 grid(ceil_div(H, 32), grid_y);
      moe_wna16_decode_w2_qpn_kernel<Bits, ZpMode>
          <<<grid, 128, 0, cu_stream>>>(inter_slots, w2_qw, w2_sc, w2_qz,
                                        expert_ids, expert_weights,
                                        per_expert_scale, out_f32, S, E, top_k,
                                        H, I, eff_g2, qw_stride, sc_stride,
                                        qz_stride);
      return check_kernel_launch("moe_wna16_decode_w2_qpn_kernel");
    }
    const dim3 grid(ceil_div(H, 4), grid_y);
    moe_wna16_decode_w2_rowmajor_kernel<Bits, ZpMode>
        <<<grid, 128, 0, cu_stream>>>(inter_slots, w2_qw, w2_sc, w2_qz,
                                      expert_ids, expert_weights,
                                      per_expert_scale, out_f32, S, E, top_k, H,
                                      I, eff_g2, ng_2, qw_stride, sc_stride,
                                      qz_stride);
    return check_kernel_launch("moe_wna16_decode_w2_rowmajor_kernel");
  }

  if (is_qpn) {
    if (use_hmma) {
      const dim3 grid(H >> 5, E);
      moe_wna16_prefill_w2_qpn_hmma_kernel<Bits, ZpMode>
          <<<grid, 128, 0, cu_stream>>>(inter_slots, w2_qw, w2_sc, w2_qz,
                                        expert_offsets, sorted_slots,
                                        expert_weights, per_expert_scale,
                                        out_f32, top_k, H, I, eff_g2 >> 3,
                                        qw_stride, sc_stride, qz_stride);
      return check_kernel_launch("moe_wna16_prefill_w2_qpn_hmma_kernel");
    }
    const dim3 grid(ceil_div(H, 32), E);
    moe_wna16_prefill_w2_qpn_warp_kernel<Bits, ZpMode>
        <<<grid, 128, 0, cu_stream>>>(inter_slots, w2_qw, w2_sc, w2_qz,
                                      expert_offsets, sorted_slots,
                                      expert_weights, per_expert_scale, out_f32,
                                      top_k, H, I, eff_g2, qw_stride, sc_stride,
                                      qz_stride);
    return check_kernel_launch("moe_wna16_prefill_w2_qpn_warp_kernel");
  }

  const dim3 grid(ceil_div(H, 4), E);
  moe_wna16_prefill_w2_rowmajor_kernel<Bits, ZpMode>
      <<<grid, 128, 0, cu_stream>>>(inter_slots, w2_qw, w2_sc, w2_qz,
                                    expert_offsets, sorted_slots,
                                    expert_weights, per_expert_scale, out_f32,
                                    top_k, H, I, eff_g2, ng_2, qw_stride,
                                    sc_stride, qz_stride);
  return check_kernel_launch("moe_wna16_prefill_w2_rowmajor_kernel");
}

}  // namespace

// ============================================================================
// Public C ABI: onecat_moe_wna16_forward
// ============================================================================

extern "C" OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                                 const OnecatMoeWna16Desc* desc,
                                                 OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w13_qweight == nullptr ||
      desc->w13_scales == nullptr || desc->w2_qweight == nullptr ||
      desc->w2_scales == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->activation != ONECAT_MOE_ACT_SWIGLU &&
      desc->activation != ONECAT_MOE_ACT_GEGLU) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: invalid activation");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t act_mode = static_cast<int32_t>(desc->activation);

  const int32_t M = desc->num_tokens;
  const int32_t E = desc->num_experts;
  const int32_t top_k = desc->top_k;
  const int32_t H = desc->hidden_size;
  const int32_t I = desc->intermediate_size;
  const int64_t s64 = static_cast<int64_t>(M) * static_cast<int64_t>(top_k);
  if (s64 <= 0 || s64 > 2147483647LL) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: num_tokens * top_k overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t S = static_cast<int32_t>(s64);

  int32_t eff_g13 = 0, ng_13 = 0;
  int32_t eff_g2 = 0, ng_2 = 0;
  OnecatStatus st = wna16_validate_quant_params(
      H, desc->bits, desc->group_size, desc->layout, &eff_g13, &ng_13,
      "onecat_moe_wna16_forward(w13)");
  if (st != ONECAT_OK) {
    return st;
  }
  st = wna16_validate_quant_params(I, desc->bits, desc->group_size,
                                   desc->layout, &eff_g2, &ng_2,
                                   "onecat_moe_wna16_forward(w2)");
  if (st != ONECAT_OK) {
    return st;
  }

  const int w13_zp = wna16_zp_mode(desc->has_zero_point, desc->zeros_are_fp16,
                                   desc->w13_qzeros);
  const int w2_zp = wna16_zp_mode(desc->has_zero_point, desc->zeros_are_fp16,
                                  desc->w2_qzeros);

  const size_t w13_qw_stride = wna16_qweight_bytes(2 * I, H, desc->bits);
  const size_t w13_sc_stride = wna16_scales_bytes(2 * I, ng_13);
  const size_t w13_qz_stride = wna16_qzeros_bytes(
      2 * I, ng_13, desc->bits, w13_zp != kZpSymmetric, desc->zeros_are_fp16);
  const size_t w2_qw_stride = wna16_qweight_bytes(H, I, desc->bits);
  const size_t w2_sc_stride = wna16_scales_bytes(H, ng_2);
  const size_t w2_qz_stride = wna16_qzeros_bytes(
      H, ng_2, desc->bits, w2_zp != kZpSymmetric, desc->zeros_are_fp16);

  // Partition workspace (256B aligned).
  const size_t inter_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t out_f32_bytes =
      align_up_size(static_cast<size_t>(M) * H * sizeof(float), 256u);
  const size_t base_need = inter_bytes + out_f32_bytes;

  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t offsets_bytes =
      align_up_size(static_cast<size_t>(E + 1) * sizeof(int32_t), 256u);
  const size_t cursors_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t sorted_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t grouped_extra =
      counts_bytes + offsets_bytes + cursors_bytes + sorted_bytes;

  if (desc->workspace == nullptr || desc->workspace_bytes < base_need) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward: workspace too small (got %zu B, need at "
        "least %zu B)",
        desc->workspace_bytes, base_need);
    return ONECAT_ERR_OOM;
  }

  const bool use_prefill =
      (M > 16) && (desc->workspace_bytes >= base_need + grouped_extra);

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_wna16_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* inter_slots = reinterpret_cast<half*>(ws);
  auto* out_f32 = reinterpret_cast<float*>(ws + inter_bytes);

  st = onecat::detail::check_cuda(
      cudaMemsetAsync(out_f32, 0, static_cast<size_t>(M) * H * sizeof(float),
                      cu_stream),
      "onecat_moe_wna16_forward cudaMemsetAsync(out_f32)");
  if (st != ONECAT_OK) {
    return st;
  }

  int32_t* expert_offsets = nullptr;
  int32_t* sorted_slots = nullptr;
  if (use_prefill) {
    size_t off = base_need;
    auto* expert_counts = reinterpret_cast<int32_t*>(ws + off);
    off += counts_bytes;
    expert_offsets = reinterpret_cast<int32_t*>(ws + off);
    off += offsets_bytes;
    auto* expert_cursors = reinterpret_cast<int32_t*>(ws + off);
    off += cursors_bytes;
    sorted_slots = reinterpret_cast<int32_t*>(ws + off);

    st = onecat::detail::check_cuda(
        cudaMemsetAsync(expert_counts, 0,
                        static_cast<size_t>(E) * sizeof(int32_t), cu_stream),
        "onecat_moe_wna16_forward cudaMemsetAsync(expert_counts)");
    if (st != ONECAT_OK) {
      return st;
    }

    const int slot_blocks = ceil_div(S, 256);
    moe_wna16_count_experts_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, expert_counts, S, E);
    st = check_kernel_launch("moe_wna16_count_experts_kernel");
    if (st != ONECAT_OK) {
      return st;
    }

    moe_wna16_prefix_sum_kernel<<<1, 32, 0, cu_stream>>>(
        expert_counts, expert_offsets, expert_cursors, E);
    st = check_kernel_launch("moe_wna16_prefix_sum_kernel");
    if (st != ONECAT_OK) {
      return st;
    }

    moe_wna16_scatter_slots_kernel<<<slot_blocks, 256, 0, cu_stream>>>(
        desc->expert_ids, expert_cursors, sorted_slots, S, E);
    st = check_kernel_launch("moe_wna16_scatter_slots_kernel");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13_qw = static_cast<const uint8_t*>(desc->w13_qweight);
  const auto* w13_sc = static_cast<const uint8_t*>(desc->w13_scales);
  const auto* w13_qz = static_cast<const uint8_t*>(desc->w13_qzeros);
  const auto* w2_qw = static_cast<const uint8_t*>(desc->w2_qweight);
  const auto* w2_sc = static_cast<const uint8_t*>(desc->w2_scales);
  const auto* w2_qz = static_cast<const uint8_t*>(desc->w2_qzeros);

  const bool use_hmma_w13 =
      is_qpn && ((I & 31) == 0) && ((eff_g13 & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(hidden) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w13_qw) & 7u) == 0u) &&
      ((w13_qw_stride & 7u) == 0u);
  const bool use_hmma_w2 =
      is_qpn && ((H & 31) == 0) && ((eff_g2 & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(inter_slots) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w2_qw) & 7u) == 0u) &&
      ((w2_qw_stride & 7u) == 0u);

#define DISPATCH_MOE_W13(BITS, ZPM)                                           \
  launch_moe_w13_typed<BITS, ZPM>(                                            \
      use_prefill, is_qpn, use_hmma_w13, hidden, w13_qw, w13_sc, w13_qz,      \
      desc->expert_ids, expert_offsets, sorted_slots, inter_slots, S, E,      \
      top_k, H, I, eff_g13, ng_13, desc->swiglu_limit, act_mode,              \
      w13_qw_stride, w13_sc_stride, w13_qz_stride, cu_stream)

  if (desc->bits == 4) {
    if (w13_zp == kZpSymmetric) st = DISPATCH_MOE_W13(4, kZpSymmetric);
    else if (w13_zp == kZpPackedInt) st = DISPATCH_MOE_W13(4, kZpPackedInt);
    else st = DISPATCH_MOE_W13(4, kZpFp16);
  } else {
    if (w13_zp == kZpSymmetric) st = DISPATCH_MOE_W13(8, kZpSymmetric);
    else if (w13_zp == kZpPackedInt) st = DISPATCH_MOE_W13(8, kZpPackedInt);
    else st = DISPATCH_MOE_W13(8, kZpFp16);
  }
#undef DISPATCH_MOE_W13
  if (st != ONECAT_OK) {
    return st;
  }

#define DISPATCH_MOE_W2(BITS, ZPM)                                            \
  launch_moe_w2_typed<BITS, ZPM>(                                             \
      use_prefill, is_qpn, use_hmma_w2, inter_slots, w2_qw, w2_sc, w2_qz,     \
      desc->expert_ids, expert_offsets, sorted_slots, desc->expert_weights,   \
      desc->per_expert_scale, out_f32, S, E, top_k, H, I, eff_g2, ng_2,       \
      w2_qw_stride, w2_sc_stride, w2_qz_stride, cu_stream)

  if (desc->bits == 4) {
    if (w2_zp == kZpSymmetric) st = DISPATCH_MOE_W2(4, kZpSymmetric);
    else if (w2_zp == kZpPackedInt) st = DISPATCH_MOE_W2(4, kZpPackedInt);
    else st = DISPATCH_MOE_W2(4, kZpFp16);
  } else {
    if (w2_zp == kZpSymmetric) st = DISPATCH_MOE_W2(8, kZpSymmetric);
    else if (w2_zp == kZpPackedInt) st = DISPATCH_MOE_W2(8, kZpPackedInt);
    else st = DISPATCH_MOE_W2(8, kZpFp16);
  }
#undef DISPATCH_MOE_W2
  if (st != ONECAT_OK) {
    return st;
  }

  const size_t out_numel = static_cast<size_t>(M) * H;
  const int cast_blocks = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(out_numel, 256u), 65535u));
  moe_wna16_fp32_to_fp16_kernel<<<cast_blocks, 256, 0, cu_stream>>>(
      out_f32, static_cast<half*>(desc->output), out_numel);
  return check_kernel_launch("moe_wna16_fp32_to_fp16_kernel");
}
