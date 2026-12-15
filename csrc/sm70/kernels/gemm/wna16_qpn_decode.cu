// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 WNA16 (AWQ / GPTQ / W4A16 / W8A16) QPN Repack &
// SM70 Decode Kernels (M=1 Split-K Streaming GEMV, M<=16 HMMA884 & Warp GEMM).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "wna16_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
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
using onecat::sm70::wna16_detail::load_u2_safe;
using onecat::sm70::wna16_detail::load_u32_safe;
using onecat::sm70::wna16_detail::load_zp_qpn_f32;
using onecat::sm70::wna16_detail::load_zp_qpn_half;
using onecat::sm70::wna16_detail::pack_wna16_u4_qpn_word;
using onecat::sm70::wna16_detail::qpn_word_index;
using onecat::sm70::wna16_detail::warp_dot_rowmajor_rows;
using onecat::sm70::wna16_detail::wna16_validate_quant_params;
using onecat::sm70::wna16_detail::wna16_zp_mode;

// ============================================================================
// 1. Offline / Load-Time Repack Kernels: ROW_MAJOR -> AWQ_QPN
// ============================================================================

__global__ __launch_bounds__(256, 2) void wna16_repack_qweight_u4_kernel(
    const uint8_t* __restrict__ src_qweight, uint32_t* __restrict__ dst_qweight,
    int n, int k_chunks) {
  const int r = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.y) * 32 + r;
  const int kc = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
  if (row >= n || kc >= k_chunks) {
    return;
  }
  const uint8_t* src_ptr =
      src_qweight + (static_cast<size_t>(row) * k_chunks + kc) * 4u;
  const uint32_t raw_w = load_u32_safe(src_ptr);
  const size_t dst_idx = qpn_word_index(row, kc, n, k_chunks);
  dst_qweight[dst_idx] = pack_wna16_u4_qpn_word(raw_w);
}

__global__ __launch_bounds__(256, 2) void wna16_repack_qweight_u8_kernel(
    const uint8_t* __restrict__ src_qweight, uint2* __restrict__ dst_qweight,
    int n, int k_chunks) {
  const int r = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.y) * 32 + r;
  const int kc = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
  if (row >= n || kc >= k_chunks) {
    return;
  }
  const uint8_t* src_ptr =
      src_qweight + (static_cast<size_t>(row) * k_chunks + kc) * 8u;
  const uint2 raw_w = load_u2_safe(src_ptr);
  const size_t dst_idx = qpn_word_index(row, kc, n, k_chunks);
  dst_qweight[dst_idx] = raw_w;
}

// Bank-conflict-free 32x32 tiled 2D transpose: src[rows, cols] -> dst[cols, rows].
template <typename T>
__global__ __launch_bounds__(256, 2) void wna16_transpose_2d_kernel(
    const T* __restrict__ src, T* __restrict__ dst, int rows, int cols) {
  __shared__ T tile[32][33];
  const int x_in = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  const int y_base = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.y);
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int y = y_base + j;
    if (y < rows && x_in < cols) {
      tile[static_cast<int>(threadIdx.y) + j][static_cast<int>(threadIdx.x)] =
          src[static_cast<size_t>(y) * cols + x_in];
    }
  }
  __syncthreads();
  const int x_out = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
  const int y_out_base = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.y);
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int y = y_out_base + j;
    if (y < cols && x_out < rows) {
      dst[static_cast<size_t>(y) * rows + x_out] =
          tile[static_cast<int>(threadIdx.x)][static_cast<int>(threadIdx.y) + j];
    }
  }
}

// ============================================================================
// 2. Tier A: AWQ_QPN M=1 Ultra-Fast Split-K Streaming GEMV (>75% V100 HBM2)
//    - 32 lanes map 1:1 to 32 contiguous N-rows per tile (100% coalesced __ldcs).
//    - Two-level group loop: scale/zp loaded once per group, #pragma unroll 4
//      inner K-chunk loop with scale factored out once per group.
//    - Handles ANY N (including N % 32 != 0 tail) and optional bias / SwiGLU.
// ============================================================================

template <int Bits, int ZpMode, bool FuseSiluMul, int SplitK>
__global__ __launch_bounds__(SplitK * 32, (SplitK == 4) ? 4 : 2)
void wna16_qpn_m1_splitk_kernel(
    const half* __restrict__ input, const void* __restrict__ qweight,
    const half* __restrict__ scales, const void* __restrict__ qzeros,
    const half* __restrict__ bias, half* __restrict__ output, int n_total,
    int n_out, int k_chunks, int kc_per_group) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ float s_g[SplitK][32];
  __shared__ float s_u[FuseSiluMul ? SplitK : 1][32];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int out_col = tile * 32 + lane;
  const bool valid = (out_col < n_out);

  const int kc_begin = (warp * k_chunks) / SplitK;
  const int kc_end = ((warp + 1) * k_chunks) / SplitK;

  float acc_g = 0.0f;
  float acc_u = 0.0f;

  if (valid && kc_begin < kc_end) {
    const int row_g = out_col;
    const int t_g = row_g >> 5;
    const int r_g = row_g & 31;
    const int tile_rows_g =
        ((t_g << 5) + 32 <= n_total) ? 32 : (n_total - (t_g << 5));
    size_t idx_g = static_cast<size_t>(t_g << 5) * static_cast<size_t>(k_chunks) +
                   static_cast<size_t>(kc_begin) * static_cast<size_t>(tile_rows_g) +
                   static_cast<size_t>(r_g);

    int row_u = 0;
    int tile_rows_u = 0;
    size_t idx_u = 0;
    if constexpr (FuseSiluMul) {
      row_u = n_out + out_col;
      const int t_u = row_u >> 5;
      const int r_u = row_u & 31;
      tile_rows_u = ((t_u << 5) + 32 <= n_total) ? 32 : (n_total - (t_u << 5));
      idx_u = static_cast<size_t>(t_u << 5) * static_cast<size_t>(k_chunks) +
              static_cast<size_t>(kc_begin) * static_cast<size_t>(tile_rows_u) +
              static_cast<size_t>(r_u);
    }

    const auto* a_u4 = reinterpret_cast<const uint4*>(input);
    const auto* qw_u32 = static_cast<const uint32_t*>(qweight);
    const auto* qw_u2 = static_cast<const uint2*>(qweight);

    int kc = kc_begin;
    int g = kc / kc_per_group;
    int rem = kc_per_group - (kc - g * kc_per_group);

    while (kc < kc_end) {
      const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
      const float sc_g = __half2float(
          __ldg(scales + static_cast<size_t>(g) * n_total + row_g));
      const float zp_g = load_zp_qpn_f32<Bits, ZpMode>(qzeros, row_g, g, n_total);
      float sc_u = 0.0f;
      float zp_u = 0.0f;
      if constexpr (FuseSiluMul) {
        sc_u = __half2float(
            __ldg(scales + static_cast<size_t>(g) * n_total + row_u));
        zp_u = load_zp_qpn_f32<Bits, ZpMode>(qzeros, row_u, g, n_total);
      }

      float grp_g = 0.0f;
      float grp_u = 0.0f;
#pragma unroll 4
      for (; kc < kc_stop; ++kc) {
        const uint4 a_vec = __ldg(a_u4 + kc);
        half2 h0, h1, h2, h3;
        if constexpr (Bits == 4) {
          dequant_u4x8_qpn_to_h2<!kHasZp>(__ldcs(qw_u32 + idx_g), h0, h1, h2, h3);
        } else {
          dequant_u8x8_to_h2<!kHasZp>(__ldcs(qw_u2 + idx_g), h0, h1, h2, h3);
        }
        grp_g += dot8_unscaled_linear_f32<kHasZp>(h0, h1, h2, h3, a_vec, zp_g);
        idx_g += static_cast<size_t>(tile_rows_g);

        if constexpr (FuseSiluMul) {
          half2 u0, u1, u2, u3;
          if constexpr (Bits == 4) {
            dequant_u4x8_qpn_to_h2<!kHasZp>(__ldcs(qw_u32 + idx_u), u0, u1, u2, u3);
          } else {
            dequant_u8x8_to_h2<!kHasZp>(__ldcs(qw_u2 + idx_u), u0, u1, u2, u3);
          }
          grp_u += dot8_unscaled_linear_f32<kHasZp>(u0, u1, u2, u3, a_vec, zp_u);
          idx_u += static_cast<size_t>(tile_rows_u);
        }
      }

      acc_g = fmaf(grp_g, sc_g, acc_g);
      if constexpr (FuseSiluMul) {
        acc_u = fmaf(grp_u, sc_u, acc_u);
      }
      ++g;
      rem = kc_per_group;
    }
  }

  s_g[warp][lane] = acc_g;
  if constexpr (FuseSiluMul) {
    s_u[warp][lane] = acc_u;
  }
  __syncthreads();

  if (warp == 0 && valid) {
    float sum_g = 0.0f;
    float sum_u = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s) {
      sum_g += s_g[s][lane];
      if constexpr (FuseSiluMul) {
        sum_u += s_u[s][lane];
      }
    }
    if (bias != nullptr) {
      sum_g += __half2float(__ldg(bias + out_col));
      if constexpr (FuseSiluMul) {
        sum_u += __half2float(__ldg(bias + n_out + out_col));
      }
    }
    const float out_val =
        FuseSiluMul ? (silu_f32(sum_g) * sum_u) : sum_g;
    output[out_col] = __float2half_rn(out_val);
  }
}

// ============================================================================
// 3. Tier B: AWQ_QPN Small-Batch Volta HMMA884 TensorCore Kernel (2 <= M <= 16)
//    - Uses native `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`.
//    - Split-K = 4 warps per projection (128 threads standard, 256 threads
//      fused Gate+Up); explicit scalar MmaAcc8 registers -> lmem == 0.
//    - Grid.y tiles over M in blocks of RowTiles*8 so it works for ANY M >= 2.
// ============================================================================

template <int Bits, int ZpMode, bool FuseSiluMul, int RowTiles>
__global__ __launch_bounds__(128 * (FuseSiluMul ? 2 : 1), FuseSiluMul ? 2 : 4)
void wna16_qpn_hmma_kernel(
    const half* __restrict__ input, const void* __restrict__ qweight,
    const half* __restrict__ scales, const void* __restrict__ qzeros,
    const half* __restrict__ bias, half* __restrict__ output, int m,
    int n_total, int n_out, int k, int kc_per_group) {
  static_assert(RowTiles == 1 || RowTiles == 2, "RowTiles must be 1 or 2");
  constexpr int kSplitK = 4;
  constexpr int kProj = FuseSiluMul ? 2 : 1;
  constexpr int kThreads = 128 * kProj;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);

  __shared__ float partials[kProj][kSplitK][256];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int proj = FuseSiluMul ? (warp >> 2) : 0;
  const int k_warp = warp & 3;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int n_out_tiles = n_out >> 5;
  const int tile = out_tile + proj * n_out_tiles;
  const int col_in_tile = qpn2_col_from_lane(lane);
  const int row_n = tile * 32 + col_in_tile;

  const int row_base = static_cast<int>(blockIdx.y) * (RowTiles * 8);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_r0 = ((row_base + local_row) < m) ? (row_base + local_row) : 0;
  const int safe_r1 = (RowTiles == 2 && (row_base + 8 + local_row) < m)
                          ? (row_base + 8 + local_row)
                          : 0;

  const int k_chunks = k >> 3;
  const int kc_begin = (k_warp * k_chunks) / kSplitK;
  const int kc_end = ((k_warp + 1) * k_chunks) / kSplitK;

  MmaAcc8 acc0;
  acc0.zero();
  MmaAcc8 acc1;
  if constexpr (RowTiles == 2) {
    acc1.zero();
  }

  if (kc_begin < kc_end) {
    const auto* a0_u4 = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(safe_r0) * k);
    const auto* a1_u4 =
        (RowTiles == 2)
            ? reinterpret_cast<const uint4*>(
                  input + static_cast<size_t>(safe_r1) * k)
            : nullptr;
    (void)a1_u4;
    size_t qw_idx = (static_cast<size_t>(tile) * k_chunks + kc_begin) * 32u +
                    static_cast<size_t>(col_in_tile);

    int kc = kc_begin;
    int g = kc / kc_per_group;
    int rem = kc_per_group - (kc - g * kc_per_group);

    while (kc < kc_end) {
      const int kc_stop = (kc + rem < kc_end) ? (kc + rem) : kc_end;
      const half sc_h = __ldg(scales + static_cast<size_t>(g) * n_total + row_n);
      const half2 sc_h2 = __halves2half2(sc_h, sc_h);
      const uint32_t zero_u32 = 0u;
      half2 zp_h2 = *reinterpret_cast<const half2*>(&zero_u32);
      if constexpr (kHasZp) {
        const half zp_h = load_zp_qpn_half<Bits, ZpMode>(qzeros, row_n, g, n_total);
        zp_h2 = __halves2half2(zp_h, zp_h);
      }

#pragma unroll 2
      for (; kc < kc_stop; ++kc) {
        const uint4 a0 = __ldg(a0_u4 + kc);
        uint32_t w0, w1, w2, w3;
        dequant_qpn_to_mma_b<Bits, ZpMode>(qweight, qw_idx, sc_h2, zp_h2, w0,
                                           w1, w2, w3);
        qw_idx += 32u;

        acc0.mma(a0.x, a0.y, w0, w1);
        acc0.mma(a0.z, a0.w, w2, w3);
        if constexpr (RowTiles == 2) {
          const uint4 a1 = __ldg(a1_u4 + kc);
          acc1.mma(a1.x, a1.y, w0, w1);
          acc1.mma(a1.z, a1.w, w2, w3);
        }
      }
      ++g;
      rem = kc_per_group;
    }
  }

  auto write_row_tile = [&](const MmaAcc8& acc, int r_off) {
    acc.store_smem(partials[proj][k_warp], 0, 32, lane);
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < 256; idx += kThreads) {
      const int r = idx >> 5;
      const int c = idx & 31;
      const int out_r = row_base + r_off + r;
      if (out_r < m) {
        const int col = out_tile * 32 + c;
        float vg = partials[0][0][idx] + partials[0][1][idx] +
                   partials[0][2][idx] + partials[0][3][idx];
        if (bias != nullptr) {
          vg += __half2float(__ldg(bias + col));
        }
        float out_v = vg;
        if constexpr (FuseSiluMul) {
          float vu = partials[1][0][idx] + partials[1][1][idx] +
                     partials[1][2][idx] + partials[1][3][idx];
          if (bias != nullptr) {
            vu += __half2float(__ldg(bias + n_out + col));
          }
          out_v = silu_f32(vg) * vu;
        }
        output[static_cast<size_t>(out_r) * n_out + col] =
            __float2half_rn(out_v);
      }
    }
  };

  write_row_tile(acc0, 0);
  if constexpr (RowTiles == 2) {
    __syncthreads();
    write_row_tile(acc1, 8);
  }
}

// ============================================================================
// 4. Tier C1: AWQ_QPN Generic Multi-Row Fallback (N % 32 != 0, unaligned, etc.)
// ============================================================================

template <int Bits, int ZpMode, bool FuseSiluMul>
__global__ __launch_bounds__(128, 4) void wna16_qpn_generic_decode_kernel(
    const half* __restrict__ input, const void* __restrict__ qweight,
    const half* __restrict__ scales, const void* __restrict__ qzeros,
    const half* __restrict__ bias, half* __restrict__ output, int m,
    int n_total, int n_out, int k, int eff_group) {
  constexpr int kSplitK = 4;
  __shared__ float s_g[kSplitK][4][32];
  __shared__ float s_u[FuseSiluMul ? kSplitK : 1][4][32];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int out_col = static_cast<int>(blockIdx.x) * 32 + lane;
  const int m_base = static_cast<int>(blockIdx.y) * 4;
  const int cnt = (m_base + 4 <= m) ? 4 : (m - m_base);
  const bool valid = (out_col < n_out);

  const int k_chunks = k >> 3;
  const int kc_begin = (warp * k_chunks) / kSplitK;
  const int kc_end = ((warp + 1) * k_chunks) / kSplitK;

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  if (valid && kc_begin < kc_end) {
    const half* a0 = input + static_cast<size_t>(m_base + 0) * k;
    const half* a1 = (cnt > 1) ? (input + static_cast<size_t>(m_base + 1) * k) : nullptr;
    const half* a2 = (cnt > 2) ? (input + static_cast<size_t>(m_base + 2) * k) : nullptr;
    const half* a3 = (cnt > 3) ? (input + static_cast<size_t>(m_base + 3) * k) : nullptr;

    for (int kc = kc_begin; kc < kc_end; ++kc) {
      const int k_off = kc << 3;
      const uint4 v0 = load_a8_safe(a0 + k_off);
      g0 += dot8_qpn_anygroup_f32<Bits, ZpMode>(qweight, scales, qzeros,
                                                out_col, kc, n_total, k_chunks,
                                                eff_group, v0);
      if constexpr (FuseSiluMul) {
        u0 += dot8_qpn_anygroup_f32<Bits, ZpMode>(
            qweight, scales, qzeros, n_out + out_col, kc, n_total, k_chunks,
            eff_group, v0);
      }
      if (cnt > 1) {
        const uint4 v1 = load_a8_safe(a1 + k_off);
        g1 += dot8_qpn_anygroup_f32<Bits, ZpMode>(qweight, scales, qzeros,
                                                  out_col, kc, n_total, k_chunks,
                                                  eff_group, v1);
        if constexpr (FuseSiluMul) {
          u1 += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              qweight, scales, qzeros, n_out + out_col, kc, n_total, k_chunks,
              eff_group, v1);
        }
      }
      if (cnt > 2) {
        const uint4 v2 = load_a8_safe(a2 + k_off);
        g2 += dot8_qpn_anygroup_f32<Bits, ZpMode>(qweight, scales, qzeros,
                                                  out_col, kc, n_total, k_chunks,
                                                  eff_group, v2);
        if constexpr (FuseSiluMul) {
          u2 += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              qweight, scales, qzeros, n_out + out_col, kc, n_total, k_chunks,
              eff_group, v2);
        }
      }
      if (cnt > 3) {
        const uint4 v3 = load_a8_safe(a3 + k_off);
        g3 += dot8_qpn_anygroup_f32<Bits, ZpMode>(qweight, scales, qzeros,
                                                  out_col, kc, n_total, k_chunks,
                                                  eff_group, v3);
        if constexpr (FuseSiluMul) {
          u3 += dot8_qpn_anygroup_f32<Bits, ZpMode>(
              qweight, scales, qzeros, n_out + out_col, kc, n_total, k_chunks,
              eff_group, v3);
        }
      }
    }
  }

  s_g[warp][0][lane] = g0;
  s_g[warp][1][lane] = g1;
  s_g[warp][2][lane] = g2;
  s_g[warp][3][lane] = g3;
  if constexpr (FuseSiluMul) {
    s_u[warp][0][lane] = u0;
    s_u[warp][1][lane] = u1;
    s_u[warp][2][lane] = u2;
    s_u[warp][3][lane] = u3;
  }
  __syncthreads();

  if (warp < cnt && valid) {
    float sg = s_g[0][warp][lane] + s_g[1][warp][lane] + s_g[2][warp][lane] +
               s_g[3][warp][lane];
    if (bias != nullptr) {
      sg += __half2float(__ldg(bias + out_col));
    }
    float out_v = sg;
    if constexpr (FuseSiluMul) {
      float su = s_u[0][warp][lane] + s_u[1][warp][lane] + s_u[2][warp][lane] +
                 s_u[3][warp][lane];
      if (bias != nullptr) {
        su += __half2float(__ldg(bias + n_out + out_col));
      }
      out_v = silu_f32(sg) * su;
    }
    output[static_cast<size_t>(m_base + warp) * n_out + out_col] =
        __float2half_rn(out_v);
  }
}

// ============================================================================
// 5. Tier C2: ROW_MAJOR / MARLIN Coalesced-Along-K Warp-Cooperative Decode
//    - 4 warps/CTA (128 threads); each warp handles 1 output column x up to
//      MaxM (1 or 4) activation rows simultaneously with coalesced K loads.
//    - Handles ANY (M, N, K, group_size) with vectorized fast path + scalar tail.
// ============================================================================

template <int Bits, int ZpMode, bool FuseSiluMul, int MaxM>
__global__ __launch_bounds__(128, 4) void wna16_rowmajor_warp_decode_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ qweight,
    const half* __restrict__ scales, const void* __restrict__ qzeros,
    const half* __restrict__ bias, half* __restrict__ output, int m, int n_out,
    int k, int eff_group, int num_groups) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= n_out) {
    return;
  }

  const int m_base = static_cast<int>(blockIdx.y) * MaxM;
  const int cnt = (m_base + MaxM <= m) ? MaxM : (m - m_base);
  const half* a0 = input + static_cast<size_t>(m_base + 0) * k;
  const half* a1 =
      (MaxM >= 2 && cnt > 1) ? (input + static_cast<size_t>(m_base + 1) * k) : nullptr;
  const half* a2 =
      (MaxM >= 3 && cnt > 2) ? (input + static_cast<size_t>(m_base + 2) * k) : nullptr;
  const half* a3 =
      (MaxM >= 4 && cnt > 3) ? (input + static_cast<size_t>(m_base + 3) * k) : nullptr;

  float g0, g1, g2, g3;
  warp_dot_rowmajor_rows<Bits, ZpMode, MaxM>(qweight, scales, qzeros, col, k,
                                             eff_group, num_groups, a0, a1, a2,
                                             a3, lane, g0, g1, g2, g3);
  g0 = warp_reduce_sum(g0);
  if constexpr (MaxM >= 2) {
    if (cnt > 1) g1 = warp_reduce_sum(g1);
  }
  if constexpr (MaxM >= 3) {
    if (cnt > 2) g2 = warp_reduce_sum(g2);
  }
  if constexpr (MaxM >= 4) {
    if (cnt > 3) g3 = warp_reduce_sum(g3);
  }

  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  if constexpr (FuseSiluMul) {
    warp_dot_rowmajor_rows<Bits, ZpMode, MaxM>(
        qweight, scales, qzeros, n_out + col, k, eff_group, num_groups, a0, a1,
        a2, a3, lane, u0, u1, u2, u3);
    u0 = warp_reduce_sum(u0);
    if constexpr (MaxM >= 2) {
      if (cnt > 1) u1 = warp_reduce_sum(u1);
    }
    if constexpr (MaxM >= 3) {
      if (cnt > 2) u2 = warp_reduce_sum(u2);
    }
    if constexpr (MaxM >= 4) {
      if (cnt > 3) u3 = warp_reduce_sum(u3);
    }
  }

  if (lane == 0) {
    const float bg = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
    const float bu = (FuseSiluMul && bias != nullptr)
                         ? __half2float(__ldg(bias + n_out + col))
                         : 0.0f;
    auto finalize = [&](float gv, float uv) -> half {
      gv += bg;
      if constexpr (FuseSiluMul) {
        return __float2half_rn(silu_f32(gv) * (uv + bu));
      }
      return __float2half_rn(gv);
    };
    output[static_cast<size_t>(m_base + 0) * n_out + col] = finalize(g0, u0);
    if constexpr (MaxM >= 2) {
      if (cnt > 1)
        output[static_cast<size_t>(m_base + 1) * n_out + col] =
            finalize(g1, u1);
    }
    if constexpr (MaxM >= 3) {
      if (cnt > 2)
        output[static_cast<size_t>(m_base + 2) * n_out + col] =
            finalize(g2, u2);
    }
    if constexpr (MaxM >= 4) {
      if (cnt > 3)
        output[static_cast<size_t>(m_base + 3) * n_out + col] =
            finalize(g3, u3);
    }
  }
}

// ============================================================================
// 6. Template Dispatch Helpers
// ============================================================================

template <int Bits, int ZpMode, bool FuseSiluMul>
OnecatStatus dispatch_qpn_decode_typed(const OnecatGemmWna16Desc* desc,
                                       int32_t eff_group,
                                       cudaStream_t cu_stream) {
  const int m = desc->m;
  const int n_total = desc->n;
  const int n_out = FuseSiluMul ? (n_total >> 1) : n_total;
  const int k = desc->k;
  const int k_chunks = k >> 3;
  const auto* input = static_cast<const half*>(desc->input);
  const auto* scales = static_cast<const half*>(desc->scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);

  const bool eff_g_aligned8 = ((eff_group & 7) == 0);
  const bool ptrs_aligned =
      ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->qweight) & 7u) == 0u);

  // Fast Path 1: M == 1 Split-K Streaming Warp-32 GEMV (handles ANY N!).
  if (m == 1 && eff_g_aligned8 && ptrs_aligned) {
    const int n_tiles = ceil_div(n_out, 32);
    const int kc_per_group = eff_group >> 3;
    if constexpr (FuseSiluMul) {
      wna16_qpn_m1_splitk_kernel<Bits, ZpMode, true, 4>
          <<<n_tiles, 128, 0, cu_stream>>>(input, desc->qweight, scales,
                                           desc->qzeros, bias, output, n_total,
                                           n_out, k_chunks, kc_per_group);
    } else if (n_tiles < 256 && k_chunks >= 8) {
      wna16_qpn_m1_splitk_kernel<Bits, ZpMode, false, 8>
          <<<n_tiles, 256, 0, cu_stream>>>(input, desc->qweight, scales,
                                           desc->qzeros, bias, output, n_total,
                                           n_out, k_chunks, kc_per_group);
    } else {
      wna16_qpn_m1_splitk_kernel<Bits, ZpMode, false, 4>
          <<<n_tiles, 128, 0, cu_stream>>>(input, desc->qweight, scales,
                                           desc->qzeros, bias, output, n_total,
                                           n_out, k_chunks, kc_per_group);
    }
    return check_kernel_launch("wna16_qpn_m1_splitk_kernel");
  }

  // Fast Path 2: M >= 2 Volta HMMA884 TensorCore Kernel (32-aligned N_out).
  if (m >= 2 && ((n_out & 31) == 0) && eff_g_aligned8 && ptrs_aligned) {
    const int kc_per_group = eff_group >> 3;
    const int threads = FuseSiluMul ? 256 : 128;
    if (m <= 8) {
      const dim3 grid(n_out >> 5, ceil_div(m, 8));
      wna16_qpn_hmma_kernel<Bits, ZpMode, FuseSiluMul, 1>
          <<<grid, threads, 0, cu_stream>>>(input, desc->qweight, scales,
                                            desc->qzeros, bias, output, m,
                                            n_total, n_out, k, kc_per_group);
    } else {
      const dim3 grid(n_out >> 5, ceil_div(m, 16));
      wna16_qpn_hmma_kernel<Bits, ZpMode, FuseSiluMul, 2>
          <<<grid, threads, 0, cu_stream>>>(input, desc->qweight, scales,
                                            desc->qzeros, bias, output, m,
                                            n_total, n_out, k, kc_per_group);
    }
    return check_kernel_launch("wna16_qpn_hmma_kernel");
  }

  // General QPN Fallback (arbitrary N % 32 != 0, odd group_size, or unaligned).
  const dim3 grid(ceil_div(n_out, 32), ceil_div(m, 4));
  wna16_qpn_generic_decode_kernel<Bits, ZpMode, FuseSiluMul>
      <<<grid, 128, 0, cu_stream>>>(input, desc->qweight, scales, desc->qzeros,
                                    bias, output, m, n_total, n_out, k,
                                    eff_group);
  return check_kernel_launch("wna16_qpn_generic_decode_kernel");
}

template <int Bits, int ZpMode, bool FuseSiluMul>
OnecatStatus dispatch_rowmajor_decode_typed(const OnecatGemmWna16Desc* desc,
                                            int32_t eff_group,
                                            int32_t num_groups,
                                            cudaStream_t cu_stream) {
  const int m = desc->m;
  const int n_out = FuseSiluMul ? (desc->n >> 1) : desc->n;
  const int k = desc->k;
  const auto* input = static_cast<const half*>(desc->input);
  const auto* qweight = static_cast<const uint8_t*>(desc->qweight);
  const auto* scales = static_cast<const half*>(desc->scales);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* output = static_cast<half*>(desc->output);

  if (m == 1) {
    const dim3 grid(ceil_div(n_out, 4), 1);
    wna16_rowmajor_warp_decode_kernel<Bits, ZpMode, FuseSiluMul, 1>
        <<<grid, 128, 0, cu_stream>>>(input, qweight, scales, desc->qzeros,
                                      bias, output, m, n_out, k, eff_group,
                                      num_groups);
  } else {
    const dim3 grid(ceil_div(n_out, 4), ceil_div(m, 4));
    wna16_rowmajor_warp_decode_kernel<Bits, ZpMode, FuseSiluMul, 4>
        <<<grid, 128, 0, cu_stream>>>(input, qweight, scales, desc->qzeros,
                                      bias, output, m, n_out, k, eff_group,
                                      num_groups);
  }
  return check_kernel_launch("wna16_rowmajor_warp_decode_kernel");
}

template <int Bits, int ZpMode>
OnecatStatus dispatch_decode_bits_zp(const OnecatGemmWna16Desc* desc,
                                     int32_t eff_group, int32_t num_groups,
                                     cudaStream_t cu_stream) {
  if (desc->layout == ONECAT_LAYOUT_AWQ_QPN) {
    if (desc->fuse_silu_mul) {
      return dispatch_qpn_decode_typed<Bits, ZpMode, true>(desc, eff_group,
                                                           cu_stream);
    }
    return dispatch_qpn_decode_typed<Bits, ZpMode, false>(desc, eff_group,
                                                          cu_stream);
  }
  if (desc->fuse_silu_mul) {
    return dispatch_rowmajor_decode_typed<Bits, ZpMode, true>(
        desc, eff_group, num_groups, cu_stream);
  }
  return dispatch_rowmajor_decode_typed<Bits, ZpMode, false>(
      desc, eff_group, num_groups, cu_stream);
}

}  // namespace

namespace onecat::sm70::wna16_detail {

OnecatStatus launch_wna16_decode(const OnecatGemmWna16Desc* desc,
                                 int32_t eff_group, int32_t num_groups,
                                 cudaStream_t cu_stream) {
  const int zp_mode =
      wna16_zp_mode(desc->has_zero_point, desc->zeros_are_fp16, desc->qzeros);
  if (desc->bits == 4) {
    if (zp_mode == kZpSymmetric) {
      return dispatch_decode_bits_zp<4, kZpSymmetric>(desc, eff_group,
                                                      num_groups, cu_stream);
    }
    if (zp_mode == kZpPackedInt) {
      return dispatch_decode_bits_zp<4, kZpPackedInt>(desc, eff_group,
                                                      num_groups, cu_stream);
    }
    return dispatch_decode_bits_zp<4, kZpFp16>(desc, eff_group, num_groups,
                                               cu_stream);
  }
  if (zp_mode == kZpSymmetric) {
    return dispatch_decode_bits_zp<8, kZpSymmetric>(desc, eff_group, num_groups,
                                                    cu_stream);
  }
  if (zp_mode == kZpPackedInt) {
    return dispatch_decode_bits_zp<8, kZpPackedInt>(desc, eff_group, num_groups,
                                                    cu_stream);
  }
  return dispatch_decode_bits_zp<8, kZpFp16>(desc, eff_group, num_groups,
                                             cu_stream);
}

}  // namespace onecat::sm70::wna16_detail

// ============================================================================
// Public C ABI: onecat_repack_wna16_to_qpn
// ============================================================================

extern "C" OnecatStatus onecat_repack_wna16_to_qpn(
    OnecatSession sess, const void* src_qweight, const void* src_scales,
    const void* src_qzeros, void* dst_qweight, void* dst_scales,
    void* dst_qzeros, int32_t n, int32_t k, int32_t bits, int32_t group_size,
    bool has_zero_point, bool zeros_are_fp16, OnecatStream stream) {
  if (n < 0 || k < 0) {
    onecat::detail::set_last_error(
        "onecat_repack_wna16_to_qpn: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0 || k == 0) {
    return ONECAT_OK;
  }
  if (src_qweight == nullptr || src_scales == nullptr ||
      dst_qweight == nullptr || dst_scales == nullptr) {
    onecat::detail::set_last_error(
        "onecat_repack_wna16_to_qpn: null weight or scale pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (has_zero_point && ((src_qzeros == nullptr) != (dst_qzeros == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_repack_wna16_to_qpn: src_qzeros and dst_qzeros must both be "
        "non-null or both null");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t eff_group = 0;
  int32_t num_groups = 0;
  OnecatStatus st = wna16_validate_quant_params(
      k, bits, group_size, ONECAT_LAYOUT_AWQ_QPN, &eff_group, &num_groups,
      "onecat_repack_wna16_to_qpn");
  if (st != ONECAT_OK) {
    return st;
  }
  (void)eff_group;

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_repack_wna16_to_qpn");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // 1. Repack qweight: ROW_MAJOR -> AWQ_QPN strips ([N/32, K/8, 32] + tail).
  const int k_chunks = k >> 3;
  const dim3 qw_block(32, 8);
  const dim3 qw_grid(ceil_div(k_chunks, 8), ceil_div(n, 32));
  if (bits == 4) {
    wna16_repack_qweight_u4_kernel<<<qw_grid, qw_block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint32_t*>(dst_qweight), n, k_chunks);
    st = check_kernel_launch("wna16_repack_qweight_u4_kernel");
  } else {
    wna16_repack_qweight_u8_kernel<<<qw_grid, qw_block, 0, cu_stream>>>(
        static_cast<const uint8_t*>(src_qweight),
        static_cast<uint2*>(dst_qweight), n, k_chunks);
    st = check_kernel_launch("wna16_repack_qweight_u8_kernel");
  }
  if (st != ONECAT_OK) {
    return st;
  }

  // 2. Transpose scales: [N, num_groups] FP16 -> [num_groups, N] FP16.
  const dim3 tr_block(32, 8);
  const dim3 sc_grid(ceil_div(num_groups, 32), ceil_div(n, 32));
  wna16_transpose_2d_kernel<uint16_t><<<sc_grid, tr_block, 0, cu_stream>>>(
      static_cast<const uint16_t*>(src_scales),
      static_cast<uint16_t*>(dst_scales), n, num_groups);
  st = check_kernel_launch("wna16_transpose_scales_kernel");
  if (st != ONECAT_OK) {
    return st;
  }

  // 3. Transpose qzeros (only when has_zero_point && src_qzeros != nullptr).
  if (has_zero_point && src_qzeros != nullptr && dst_qzeros != nullptr) {
    if (zeros_are_fp16) {
      wna16_transpose_2d_kernel<uint16_t><<<sc_grid, tr_block, 0, cu_stream>>>(
          static_cast<const uint16_t*>(src_qzeros),
          static_cast<uint16_t*>(dst_qzeros), n, num_groups);
      st = check_kernel_launch("wna16_transpose_qzeros_fp16_kernel");
    } else {
      const int gbytes = (bits == 4) ? ((num_groups + 1) >> 1) : num_groups;
      const dim3 qz_grid(ceil_div(gbytes, 32), ceil_div(n, 32));
      wna16_transpose_2d_kernel<uint8_t><<<qz_grid, tr_block, 0, cu_stream>>>(
          static_cast<const uint8_t*>(src_qzeros),
          static_cast<uint8_t*>(dst_qzeros), n, gbytes);
      st = check_kernel_launch("wna16_transpose_qzeros_u8_kernel");
    }
    if (st != ONECAT_OK) {
      return st;
    }
  }

  return ONECAT_OK;
}
