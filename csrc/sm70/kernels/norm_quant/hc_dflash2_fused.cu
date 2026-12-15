// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Speculative Draft Fused SM70 Kernels:
//   - onecat_spec_conv_prepare_pack: prepacks grouped-conv kernel_projection
//     weights into permuted M8 layout for m <= 8.
//   - onecat_spec_conv_prepare_fp16: fused kernel_projection + side-0 grouped
//     causal conv + direct coeff_side1 output (M8 packed for m <= 8, WMMA
//     m16n16k16 for arbitrary m >= 1).
//   - onecat_spec_gate_up_silu_fp16: fused WMMA gate_up_proj + BF16-RNE SwiGLU
//     + power-of-2 row scale (caller workspace, zero dynamic alloc).
//   - onecat_spec_gemm_fp16_wmma_scaled: multi-batch FP16 WMMA with fused
//     inv_input_scale and optional Split-K reduction in caller workspace.
// Ported directly from v1.6.1 dflash2_fp16_m8_sm70.cu.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

#include <mma.h>

namespace {

using onecat::sm70::hc_detail::round_f32_to_bf16_rne;

#define DFLASH_MMA_M8N8K4(C, A0, A1, B0, B1)                        \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ uint4 wmma_scale_u4(uint4 u, float sc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  const half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
  const half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
  const half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
  const half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ uint4 wmma_pack_f8_to_u4(const float f[8]) {
  const half2 h0 = __floats2half2_rn(f[0], f[1]);
  const half2 h1 = __floats2half2_rn(f[2], f[3]);
  const half2 h2 = __floats2half2_rn(f[4], f[5]);
  const half2 h3 = __floats2half2_rn(f[6], f[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ int conv_m8_slot_to_col(int slot, int tile) {
  if (tile == 8) return slot;
  return (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1);
}

// ============================================================================
// 1. Prepacker for M8 Permuted Conv Prepare Weights
//    Maps raw [4 * num_groups, h] -> [n / tile, h / 16, tile, 16] FP16 where
//    out_col = (g_local << 2) | (side << 1) | tap.
// ============================================================================

__global__ __launch_bounds__(256, 4) void spec_conv_prepare_pack_kernel(
    const __half* __restrict__ weight, __half* __restrict__ dst_packed,
    int32_t num_groups, int32_t h, int32_t tile) {
  const int32_t n = 4 * num_groups;
  const int32_t num_tiles = n / tile;
  const int32_t groups_k = h >> 4;
  const int32_t groups_per_tile = tile >> 2;
  const size_t total_slots =
      static_cast<size_t>(num_tiles) * groups_k * static_cast<size_t>(tile);
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_slots) return;

  const int32_t slot = static_cast<int32_t>(idx % static_cast<size_t>(tile));
  const size_t t1 = idx / static_cast<size_t>(tile);
  const int32_t gk = static_cast<int32_t>(t1 % static_cast<size_t>(groups_k));
  const int32_t bx = static_cast<int32_t>(t1 / static_cast<size_t>(groups_k));

  const int32_t out_col = conv_m8_slot_to_col(slot, tile);
  const int32_t g_local = out_col >> 2;
  const int32_t side = (out_col >> 1) & 1;
  const int32_t tap = out_col & 1;
  const int32_t raw_row =
      (side * 2 + tap) * num_groups + bx * groups_per_tile + g_local;

  const __half* src = weight + static_cast<size_t>(raw_row) * h + gk * 16;
  __half* dst = dst_packed + idx * 16;
  *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
  *reinterpret_cast<uint4*>(dst + 8) =
      __ldg(reinterpret_cast<const uint4*>(src + 8));
}

// ============================================================================
// 2. Fused Conv Prepare: M8 Packed (m <= 8) + WMMA m16n16k16 (arbitrary m)
// ============================================================================

template <int Warps, int Tile, bool HasOutScale>
__global__
__launch_bounds__(Warps * 32, (Warps == 8) ? 4 : 1) void spec_conv_prepare_m8_kernel(
    __half* __restrict__ conv_out, __half* __restrict__ coeff_side1,
    const __half* __restrict__ input,
    const __half* __restrict__ packed_weight_perm,
    const __half* __restrict__ base_s0, int m, int h, int num_groups,
    int block_size, int block_mask, __half out_scale_h) {
  static_assert(Tile == 8 || Tile == 16);
  constexpr int GroupsPerCta = Tile / 4;
  constexpr int VecsPerRow = GroupsPerCta * 2;
  constexpr int SplitPerWarp = (Tile == 8) ? 4 : 2;
  constexpr int Split = Warps * SplitPerWarp;

  __shared__ float partials[Split][8 * Tile];
  __shared__ __align__(16) __half s_coeff[8][2][2][GroupsPerCta];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp + ((Tile == 8) ? quad : (quad >> 1));
  const int slot = (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                               : ((lane & 7) | ((lane & 16) >> 1));
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k = h / 16;
  const int count = groups_k / Split;
  const int begin = split * count;

  float accum[2][8] = {};
  uint4 w0, w1;
  auto load_weight = [&](int group, uint4& first, uint4& second) {
    const __half* ptr =
        packed_weight_perm +
        ((static_cast<size_t>(blockIdx.x) * groups_k + group) * Tile + slot) *
            16;
    first = __ldcs(reinterpret_cast<const uint4*>(ptr));
    second = __ldcs(reinterpret_cast<const uint4*>(ptr + 8));
  };
  const __half* x_row =
      (row < m) ? (input + static_cast<size_t>(row) * h) : nullptr;

  if constexpr (Warps == 16 || Tile == 8) {
    auto load_a = [&](int group, uint4& first, uint4& second) {
      if (x_row) {
        const __half* x = x_row + group * 16;
        first = __ldg(reinterpret_cast<const uint4*>(x));
        second = __ldg(reinterpret_cast<const uint4*>(x + 8));
      } else {
        first = make_uint4(0, 0, 0, 0);
        second = make_uint4(0, 0, 0, 0);
      }
    };
    uint4 a0, a1;
    if (count > 0) {
      load_weight(begin, w0, w1);
      load_a(begin, a0, a1);
    }
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      uint4 nw0, nw1, na0, na1;
      if (i + 1 < count) {
        load_weight(begin + i + 1, nw0, nw1);
        load_a(begin + i + 1, na0, na1);
      }
      DFLASH_MMA_M8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
      DFLASH_MMA_M8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
      DFLASH_MMA_M8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
      DFLASH_MMA_M8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
      if (i + 1 < count) {
        w0 = nw0;
        w1 = nw1;
        a0 = na0;
        a1 = na1;
      }
    }
  } else {
#pragma unroll 4
    for (int group = begin; group < begin + count; ++group) {
      load_weight(group, w0, w1);
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
      if (x_row) {
        const __half* x = x_row + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      DFLASH_MMA_M8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
      DFLASH_MMA_M8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
      DFLASH_MMA_M8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
      DFLASH_MMA_M8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
    }
  }

  const int total_vecs = m * VecsPerRow;
  uint4 ep_xv0 = make_uint4(0, 0, 0, 0), ep_bv0 = make_uint4(0, 0, 0, 0);
  uint4 ep_xv1 = make_uint4(0, 0, 0, 0), ep_bv1 = make_uint4(0, 0, 0, 0);
  const int ep_r = tid / VecsPerRow;
  const int ep_v = tid % VecsPerRow;
  const int ep_col =
      static_cast<int>(blockIdx.x) * (GroupsPerCta * 16) + ep_v * 8;
  const int ep_pos =
      (block_mask >= 0) ? (ep_r & block_mask) : (ep_r % block_size);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int tile_quad = (Tile == 8) ? 0 : (quad & 1);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  if (tid < total_vecs) {
    ep_xv0 = __ldg(reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(ep_r) * h + ep_col));
    ep_bv0 = __ldg(reinterpret_cast<const uint4*>(base_s0 + ep_col));
    if (ep_pos >= 1) {
      ep_xv1 = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<int64_t>(ep_r - 1) * h + ep_col));
      ep_bv1 = __ldg(reinterpret_cast<const uint4*>(
          base_s0 + static_cast<int64_t>(h) + ep_col));
    }
  }
  __syncthreads();

  if constexpr (Warps == 8 && Tile == 8) {
    // 4-thread-per-output warp-shuffle reduction over Split=32 (all 256 threads active).
    const int out_id = tid >> 2;
    const int p_grp = tid & 3;
    if (out_id < m * Tile) {
      float value = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) value += partials[p_grp * 8 + k][out_id];
      value += __shfl_xor_sync(0xffffffffu, value, 1);
      value += __shfl_xor_sync(0xffffffffu, value, 2);
      if (p_grp == 0) {
        const int out_row = out_id >> 3;
        const int out_col = out_id & 7;
        s_coeff[out_row][(out_col >> 1) & 1][out_col & 1][out_col >> 2] =
            __float2half_rn(value);
      }
    }
  } else if (tid < m * Tile) {
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Split; ++part) value += partials[part][tid];
    const int out_row = tid / Tile;
    const int out_col = tid % Tile;
    s_coeff[out_row][(out_col >> 1) & 1][out_col & 1][out_col >> 2] =
        __float2half_rn(value);
  }
  __syncthreads();

  if (tid < total_vecs) {
    const int g_local = ep_v >> 1;
    const half2 d0 = __half2half2(s_coeff[ep_r][0][0][g_local]);

    half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv0.x), d0),
                         *reinterpret_cast<const half2*>(&ep_xv0.x));
    half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv0.y), d0),
                         *reinterpret_cast<const half2*>(&ep_xv0.y));
    half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv0.z), d0),
                         *reinterpret_cast<const half2*>(&ep_xv0.z));
    half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv0.w), d0),
                         *reinterpret_cast<const half2*>(&ep_xv0.w));

    if (ep_pos >= 1) {
      const half2 d1 = __half2half2(s_coeff[ep_r][0][1][g_local]);
      acc0 = __hadd2(
          acc0, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv1.x), d1),
                        *reinterpret_cast<const half2*>(&ep_xv1.x)));
      acc1 = __hadd2(
          acc1, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv1.y), d1),
                        *reinterpret_cast<const half2*>(&ep_xv1.y)));
      acc2 = __hadd2(
          acc2, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv1.z), d1),
                        *reinterpret_cast<const half2*>(&ep_xv1.z)));
      acc3 = __hadd2(
          acc3, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&ep_bv1.w), d1),
                        *reinterpret_cast<const half2*>(&ep_xv1.w)));
    }
    if constexpr (HasOutScale) {
      const half2 os = __half2half2(out_scale_h);
      acc0 = __hmul2(acc0, os);
      acc1 = __hmul2(acc1, os);
      acc2 = __hmul2(acc2, os);
      acc3 = __hmul2(acc3, os);
    }
    uint4 out_u4;
    out_u4.x = *reinterpret_cast<const uint32_t*>(&acc0);
    out_u4.y = *reinterpret_cast<const uint32_t*>(&acc1);
    out_u4.z = *reinterpret_cast<const uint32_t*>(&acc2);
    out_u4.w = *reinterpret_cast<const uint32_t*>(&acc3);
    *reinterpret_cast<uint4*>(conv_out + static_cast<int64_t>(ep_r) * h +
                              ep_col) = out_u4;
  }

  const int s1_tid = tid - 64;
  if (s1_tid >= 0 && s1_tid < m * 2) {
    const int r = s1_tid >> 1;
    const int tap = s1_tid & 1;
    __half* dst = coeff_side1 +
                  static_cast<int64_t>(r * 2 + tap) * num_groups +
                  static_cast<int>(blockIdx.x) * GroupsPerCta;
    if constexpr (GroupsPerCta == 2) {
      *reinterpret_cast<half2*>(dst) =
          *reinterpret_cast<const half2*>(&s_coeff[r][1][tap][0]);
    } else {
      *reinterpret_cast<uint2*>(dst) =
          *reinterpret_cast<const uint2*>(&s_coeff[r][1][tap][0]);
    }
  }
}

template <bool HasOutScale>
__global__ __launch_bounds__(256, 3) void spec_conv_prepare_wmma_kernel(
    __half* __restrict__ conv_out, __half* __restrict__ coeff_side1,
    const __half* __restrict__ input, const __half* __restrict__ weight,
    const __half* __restrict__ base_s0, int m, int h, int num_groups,
    int block_size, int block_mask, __half out_scale_h) {
  constexpr int kChunkK = 128;
  constexpr int kLd = kChunkK + 8;  // 136 halves (16B aligned, bank-free)
  constexpr size_t kLoopBytes = 32 * kLd * sizeof(__half);  // 8704 B
  constexpr size_t kEpiBytes = 8 * 256 * sizeof(float);     // 8192 B
  alignas(16) __shared__ unsigned char
      raw_smem[kLoopBytes > kEpiBytes ? kLoopBytes : kEpiBytes];
  __shared__ __align__(16) __half s_coeff[16][2][2][4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int block_g = static_cast<int>(blockIdx.y);  // 4 groups per CTA

  __half* const s_a = reinterpret_cast<__half*>(raw_smem);
  __half* const s_b = s_a + 16 * kLd;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  const int ld_r = tid >> 4;   // 0..15
  const int ld_c8 = tid & 15;  // 0..15 (16 * 8 = 128 halves)
  const int gm_ld = m_base + ld_r;
  const int w_row = (ld_r >> 2) * num_groups + block_g * 4 + (ld_r & 3);

  for (int kb = 0; kb < h; kb += kChunkK) {
    uint4 av = make_uint4(0, 0, 0, 0);
    if (gm_ld < m) {
      av = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<size_t>(gm_ld) * h + kb + ld_c8 * 8));
    }
    *reinterpret_cast<uint4*>(s_a + ld_r * kLd + ld_c8 * 8) = av;
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
        weight + static_cast<size_t>(w_row) * h + kb + ld_c8 * 8));
    *reinterpret_cast<uint4*>(s_b + ld_r * kLd + ld_c8 * 8) = bv;
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                           nvcuda::wmma::row_major>
        fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                           nvcuda::wmma::col_major>
        fb;
    nvcuda::wmma::load_matrix_sync(fa, s_a + warp * 16, kLd);
    nvcuda::wmma::load_matrix_sync(fb, s_b + warp * 16, kLd);
    nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    __syncthreads();
  }

  float* const s_part = reinterpret_cast<float*>(raw_smem);
  nvcuda::wmma::store_matrix_sync(s_part + warp * 256, acc, 16,
                                  nvcuda::wmma::mem_row_major);
  __syncthreads();

  {
    const int r = tid >> 4;
    const int c = tid & 15;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_part[w * 256 + tid];
    s_coeff[r][c >> 3][(c >> 2) & 1][c & 3] = __float2half_rn(sum);
  }
  __syncthreads();

  if (tid < 128) {
    const int r = tid >> 3;  // 0..15
    const int gm = m_base + r;
    if (gm < m) {
      const int vec = tid & 7;       // 0..7 (8 uint4s = 64 halves)
      const int g_local = vec >> 1;  // 0..3
      const int col = block_g * 64 + vec * 8;
      const int pos = (block_mask >= 0) ? (gm & block_mask) : (gm % block_size);
      const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<int64_t>(gm) * h + col));
      const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(base_s0 + col));
      const half2 d0 = __half2half2(s_coeff[r][0][0][g_local]);

      half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                           *reinterpret_cast<const half2*>(&xv0.x));
      half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                           *reinterpret_cast<const half2*>(&xv0.y));
      half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                           *reinterpret_cast<const half2*>(&xv0.z));
      half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                           *reinterpret_cast<const half2*>(&xv0.w));

      if (pos >= 1) {
        const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<int64_t>(gm - 1) * h + col));
        const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(
            base_s0 + static_cast<int64_t>(h) + col));
        const half2 d1 = __half2half2(s_coeff[r][0][1][g_local]);
        acc0 = __hadd2(
            acc0, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                          *reinterpret_cast<const half2*>(&xv1.x)));
        acc1 = __hadd2(
            acc1, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                          *reinterpret_cast<const half2*>(&xv1.y)));
        acc2 = __hadd2(
            acc2, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                          *reinterpret_cast<const half2*>(&xv1.z)));
        acc3 = __hadd2(
            acc3, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                          *reinterpret_cast<const half2*>(&xv1.w)));
      }
      if constexpr (HasOutScale) {
        const half2 os = __half2half2(out_scale_h);
        acc0 = __hmul2(acc0, os);
        acc1 = __hmul2(acc1, os);
        acc2 = __hmul2(acc2, os);
        acc3 = __hmul2(acc3, os);
      }
      uint4 out_u4;
      out_u4.x = *reinterpret_cast<const uint32_t*>(&acc0);
      out_u4.y = *reinterpret_cast<const uint32_t*>(&acc1);
      out_u4.z = *reinterpret_cast<const uint32_t*>(&acc2);
      out_u4.w = *reinterpret_cast<const uint32_t*>(&acc3);
      *reinterpret_cast<uint4*>(conv_out + static_cast<int64_t>(gm) * h + col) =
          out_u4;
    }
  } else if (tid < 160) {
    const int s1_tid = tid - 128;  // 0..31
    const int r = s1_tid >> 1;
    const int gm = m_base + r;
    if (gm < m) {
      const int tap = s1_tid & 1;
      __half* dst = coeff_side1 +
                    static_cast<int64_t>(gm * 2 + tap) * num_groups +
                    block_g * 4;
      *reinterpret_cast<uint2*>(dst) =
          *reinterpret_cast<const uint2*>(&s_coeff[r][1][tap][0]);
    }
  }
}

// ============================================================================
// 3. Fused WMMA Gate+Up + BF16-RNE SwiGLU + Power-of-2 Row Scale
// ============================================================================

template <int TileI, bool HasInputScale>
__global__ __launch_bounds__(128, 4) void spec_wmma_gate_up_unscaled_kernel(
    float* __restrict__ unscaled_out, const __half* __restrict__ x,
    const __half* __restrict__ w_gu, int m, int inter, int k,
    float inv_input_scale, float gate_up_scale) {
  static_assert(TileI == 16 || TileI == 32);
  constexpr int kChunkK = (TileI == 16) ? 64 : 32;
  constexpr int kLd = kChunkK + 8;
  constexpr size_t kLoopBytes = (16 + 2 * TileI) * kLd * sizeof(__half);
  constexpr size_t kEpiBytes = 2 * 4 * 256 * sizeof(float);  // 8192 B
  constexpr size_t kSmemBytes =
      (kLoopBytes > kEpiBytes) ? kLoopBytes : kEpiBytes;
  alignas(16) __shared__ unsigned char raw_smem[kSmemBytes];
  __half* const s_a = reinterpret_cast<__half*>(raw_smem);
  __half* const s_bg = s_a + 16 * kLd;
  __half* const s_bu = s_bg + TileI * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int n_base = static_cast<int>(blockIdx.y) * TileI;
  const __half* const w_gate = w_gu;
  const __half* const w_up = w_gu + static_cast<size_t>(inter) * k;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_g;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_u;
  nvcuda::wmma::fill_fragment(acc_g, 0.0f);
  nvcuda::wmma::fill_fragment(acc_u, 0.0f);

  for (int kb = 0; kb < k; kb += kChunkK) {
    if constexpr (TileI == 16) {
      const int r = tid >> 3;  // 0..15
      const int c8 = tid & 7;  // 0..7 (8x8 = 64 halves)
      const int gm = m_base + r;
      uint4 av = make_uint4(0, 0, 0, 0);
      if (gm < m) {
        av = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(gm) * k + kb + c8 * 8));
        if constexpr (HasInputScale) av = wmma_scale_u4(av, inv_input_scale);
      }
      *reinterpret_cast<uint4*>(s_a + r * kLd + c8 * 8) = av;
      const size_t w_off = static_cast<size_t>(n_base + r) * k + kb + c8 * 8;
      *reinterpret_cast<uint4*>(s_bg + r * kLd + c8 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_gate + w_off));
      *reinterpret_cast<uint4*>(s_bu + r * kLd + c8 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_up + w_off));
    } else {
      if (tid < 64) {
        const int r = tid >> 2;
        const int c4 = tid & 3;
        const int gm = m_base + r;
        uint4 av = make_uint4(0, 0, 0, 0);
        if (gm < m) {
          av = __ldg(reinterpret_cast<const uint4*>(
              x + static_cast<size_t>(gm) * k + kb + c4 * 8));
          if constexpr (HasInputScale) av = wmma_scale_u4(av, inv_input_scale);
        }
        *reinterpret_cast<uint4*>(s_a + r * kLd + c4 * 8) = av;
      }
      const int br = tid >> 2;  // 0..31
      const int bc4 = tid & 3;  // 0..3
      const size_t w_off = static_cast<size_t>(n_base + br) * k + kb + bc4 * 8;
      *reinterpret_cast<uint4*>(s_bg + br * kLd + bc4 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_gate + w_off));
      *reinterpret_cast<uint4*>(s_bu + br * kLd + bc4 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_up + w_off));
    }
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                           nvcuda::wmma::row_major>
        fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                           nvcuda::wmma::col_major>
        fbg, fbu;
    if constexpr (TileI == 16) {
      nvcuda::wmma::load_matrix_sync(fa, s_a + warp * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbg, s_bg + warp * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbu, s_bu + warp * 16, kLd);
    } else {
      const int w_n = warp & 1;
      const int w_k = warp >> 1;
      nvcuda::wmma::load_matrix_sync(fa, s_a + w_k * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbg, s_bg + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
      nvcuda::wmma::load_matrix_sync(fbu, s_bu + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
    }
    nvcuda::wmma::mma_sync(acc_g, fa, fbg, acc_g);
    nvcuda::wmma::mma_sync(acc_u, fa, fbu, acc_u);
    __syncthreads();
  }

  float* const s_cg = reinterpret_cast<float*>(raw_smem);
  float* const s_cu = s_cg + 1024;
  auto swiglu_bf16 = [&](float g_sum, float u_sum) -> float {
    const float gf = __half2float(__float2half_rn(g_sum));
    const float uf = __half2float(__float2half_rn(u_sum));
    const float g = round_f32_to_bf16_rne(gf * gate_up_scale);
    const float u = round_f32_to_bf16_rne(uf * gate_up_scale);
    const float act = round_f32_to_bf16_rne(g * __frcp_rn(1.0f + __expf(-g)));
    return round_f32_to_bf16_rne(act * u);
  };

  if constexpr (TileI == 16) {
    nvcuda::wmma::store_matrix_sync(s_cg + warp * 256, acc_g, 16,
                                    nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(s_cu + warp * 256, acc_u, 16,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    if (tid < 64) {
      const int r = tid >> 2;
      const int gm = m_base + r;
      if (gm < m) {
        const int c4 = (tid & 3) * 4;
        const int idx = r * 16 + c4;
        float out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float gs = s_cg[idx + i] + s_cg[256 + idx + i] +
                           s_cg[512 + idx + i] + s_cg[768 + idx + i];
          const float us = s_cu[idx + i] + s_cu[256 + idx + i] +
                           s_cu[512 + idx + i] + s_cu[768 + idx + i];
          out4[i] = swiglu_bf16(gs, us);
        }
        *reinterpret_cast<float4*>(
            unscaled_out + static_cast<size_t>(gm) * inter + n_base + c4) =
            make_float4(out4[0], out4[1], out4[2], out4[3]);
      }
    }
  } else {
    const int w_n = warp & 1;
    const int w_k = warp >> 1;
    nvcuda::wmma::store_matrix_sync(s_cg + w_k * 512 + w_n * 16, acc_g, 32,
                                    nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(s_cu + w_k * 512 + w_n * 16, acc_u, 32,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    const int r = tid >> 3;
    const int gm = m_base + r;
    if (gm < m) {
      const int c4 = (tid & 7) * 4;
      const int idx = r * 32 + c4;
      float out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gs = s_cg[idx + i] + s_cg[512 + idx + i];
        const float us = s_cu[idx + i] + s_cu[512 + idx + i];
        out4[i] = swiglu_bf16(gs, us);
      }
      *reinterpret_cast<float4*>(
          unscaled_out + static_cast<size_t>(gm) * inter + n_base + c4) =
          make_float4(out4[0], out4[1], out4[2], out4[3]);
    }
  }
}

template <int MaxVecs>
__global__ __launch_bounds__(256, 4) void spec_row_max_scale_kernel(
    __half* __restrict__ output, float* __restrict__ output_scales,
    const float* __restrict__ unscaled, int n_cols) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 3;
  const float4* in_f4 = reinterpret_cast<const float4*>(
      unscaled + static_cast<size_t>(row) * n_cols);
  uint4* out_u4 =
      reinterpret_cast<uint4*>(output + static_cast<size_t>(row) * n_cols);

  float buf[MaxVecs][8];
  float max_abs = 0.0f;
#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      const float4 f0 = __ldg(in_f4 + idx * 2);
      const float4 f1 = __ldg(in_f4 + idx * 2 + 1);
      buf[v][0] = f0.x;
      buf[v][1] = f0.y;
      buf[v][2] = f0.z;
      buf[v][3] = f0.w;
      buf[v][4] = f1.x;
      buf[v][5] = f1.y;
      buf[v][6] = f1.z;
      buf[v][7] = f1.w;
#pragma unroll
      for (int i = 0; i < 8; ++i) max_abs = fmaxf(max_abs, fabsf(buf[v][i]));
    }
  }
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, s));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = max_abs;
  __syncthreads();

  float row_max = s_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) row_max = fmaxf(row_max, s_max[w]);
  const float raw_scale = fmaxf(row_max * (1.0f / 32752.0f), 1.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  float out_scale, inv_scale;
  if (__builtin_expect(bits < 0x7e800000u, 1)) {
    const uint32_t pow2_bits = (bits + 0x007fffffu) & 0xff800000u;
    out_scale = __uint_as_float(pow2_bits);
    inv_scale = __uint_as_float(0x7f000000u - pow2_bits);
  } else {
    out_scale = exp2f(ceilf(log2f(raw_scale)));
    inv_scale = 1.0f / out_scale;
  }
  if (tid == 0) output_scales[row] = out_scale;

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      float sf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) sf[i] = buf[v][i] * inv_scale;
      out_u4[idx] = wmma_pack_f8_to_u4(sf);
    }
  }
}

// ============================================================================
// 4. Multi-Batch FP16 WMMA with Fused Input Scale + Optional Split-K
// ============================================================================

template <int TileN, bool HasInputScale, bool WriteFloatPartials>
__global__ __launch_bounds__(128, 4) void spec_wmma_gemm_scaled_kernel(
    __half* __restrict__ output, float* __restrict__ partials,
    const __half* __restrict__ input, const __half* __restrict__ weight, int m,
    int n, int k, float inv_input_scale) {
  static_assert(TileN == 32 || TileN == 64);
  constexpr int kChunkK = 32;
  constexpr int kLd = kChunkK + 8;  // 40 halves = 80B (16B aligned, bank-free)
  constexpr size_t kLoopBytes = (16 + TileN) * kLd * sizeof(__half);
  constexpr size_t kEpiBytes = 16 * 64 * sizeof(float);
  constexpr size_t kSmemBytes =
      (kLoopBytes > kEpiBytes) ? kLoopBytes : kEpiBytes;
  alignas(16) __shared__ unsigned char raw_smem[kSmemBytes];
  __half* const s_a = reinterpret_cast<__half*>(raw_smem);
  __half* const s_b = s_a + 16 * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int n_base = static_cast<int>(blockIdx.y) * TileN;
  const int split_idx = static_cast<int>(blockIdx.z);
  const int k_per_split = k / static_cast<int>(gridDim.z);
  const int k_start = split_idx * k_per_split;
  const int k_end = k_start + k_per_split;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  const int a_r = tid >> 2;
  const int a_c4 = tid & 3;
  const int gm_a = m_base + a_r;

  for (int kb = k_start; kb < k_end; kb += kChunkK) {
    if (tid < 64) {
      uint4 av = make_uint4(0, 0, 0, 0);
      if (gm_a < m) {
        av = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(gm_a) * k + kb + a_c4 * 8));
        if constexpr (HasInputScale) av = wmma_scale_u4(av, inv_input_scale);
      }
      *reinterpret_cast<uint4*>(s_a + a_r * kLd + a_c4 * 8) = av;
    }
    if constexpr (TileN == 32) {
      const int b_r = tid >> 2;
      const int b_c4 = tid & 3;
      const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
          weight + static_cast<size_t>(n_base + b_r) * k + kb + b_c4 * 8));
      *reinterpret_cast<uint4*>(s_b + b_r * kLd + b_c4 * 8) = bv;
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int b_r = idx >> 2;
        const int b_c4 = idx & 3;
        const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
            weight + static_cast<size_t>(n_base + b_r) * k + kb + b_c4 * 8));
        *reinterpret_cast<uint4*>(s_b + b_r * kLd + b_c4 * 8) = bv;
      }
    }
    __syncthreads();

    if constexpr (TileN == 32) {
      const int w_n = warp & 1;
      const int w_k = warp >> 1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                             nvcuda::wmma::row_major>
          fa;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                             nvcuda::wmma::col_major>
          fb;
      nvcuda::wmma::load_matrix_sync(fa, s_a + w_k * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fb, s_b + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
      nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    } else {
#pragma unroll
      for (int ks = 0; ks < kChunkK; ks += 16) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                               nvcuda::wmma::row_major>
            fa;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                               nvcuda::wmma::col_major>
            fb;
        nvcuda::wmma::load_matrix_sync(fa, s_a + ks, kLd);
        nvcuda::wmma::load_matrix_sync(fb, s_b + (warp * 16) * kLd + ks, kLd);
        nvcuda::wmma::mma_sync(acc, fa, fb, acc);
      }
    }
    __syncthreads();
  }

  float* const s_c = reinterpret_cast<float*>(raw_smem);
  if constexpr (TileN == 32) {
    const int w_n = warp & 1;
    const int w_k = warp >> 1;
    nvcuda::wmma::store_matrix_sync(s_c + w_k * (16 * 32) + w_n * 16, acc, 32,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    if (tid < 64) {
      const int r = tid >> 2;
      const int gm = m_base + r;
      if (gm < m) {
        const int c8 = (tid & 3) * 8;
        float f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          f[i] = s_c[r * 32 + c8 + i] + s_c[512 + r * 32 + c8 + i];
        }
        if constexpr (WriteFloatPartials) {
          float* dst = partials +
                       (static_cast<size_t>(split_idx) * m + gm) * n + n_base +
                       c8;
          *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
          *reinterpret_cast<float4*>(dst + 4) =
              make_float4(f[4], f[5], f[6], f[7]);
        } else {
          *reinterpret_cast<uint4*>(output + static_cast<size_t>(gm) * n +
                                    n_base + c8) = wmma_pack_f8_to_u4(f);
        }
      }
    }
  } else {
    nvcuda::wmma::store_matrix_sync(s_c + warp * 16, acc, 64,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    const int r = tid >> 3;
    const int gm = m_base + r;
    if (gm < m) {
      const int c8 = (tid & 7) * 8;
      float f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = s_c[r * 64 + c8 + i];
      }
      if constexpr (WriteFloatPartials) {
        float* dst = partials + (static_cast<size_t>(split_idx) * m + gm) * n +
                     n_base + c8;
        *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(dst + 4) =
            make_float4(f[4], f[5], f[6], f[7]);
      } else {
        *reinterpret_cast<uint4*>(output + static_cast<size_t>(gm) * n +
                                  n_base + c8) = wmma_pack_f8_to_u4(f);
      }
    }
  }
}

template <int SplitK>
__global__ __launch_bounds__(256, 4) void spec_wmma_splitk_reduce_kernel(
    __half* __restrict__ output, const float* __restrict__ partials,
    int total_vecs, size_t plane_elems) {
  const int vec_idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (vec_idx >= total_vecs) return;
  const size_t base = static_cast<size_t>(vec_idx) * 8;
  float f[8] = {};
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    const float* p = partials + static_cast<size_t>(s) * plane_elems + base;
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(p));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(p + 4));
    f[0] += v0.x;
    f[1] += v0.y;
    f[2] += v0.z;
    f[3] += v0.w;
    f[4] += v1.x;
    f[5] += v1.y;
    f[6] += v1.z;
    f[7] += v1.w;
  }
  reinterpret_cast<uint4*>(output)[vec_idx] = wmma_pack_f8_to_u4(f);
}

#undef DFLASH_MMA_M8N8K4

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_spec_conv_prepare_pack(const void* weight, void* dst_packed,
                                           int32_t num_groups,
                                           int32_t hidden_size, int32_t tile,
                                           OnecatStream stream) {
  if (weight == nullptr || dst_packed == nullptr || num_groups <= 0 ||
      hidden_size <= 0 || (hidden_size & 15) != 0 ||
      (tile != 8 && tile != 16) || ((4 * num_groups) % tile) != 0) {
    onecat::detail::set_last_error(
        "onecat_spec_conv_prepare_pack: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_conv_prepare_pack");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t total_slots =
      static_cast<size_t>(4 * num_groups) * (hidden_size >> 4);
  const unsigned int blocks =
      static_cast<unsigned int>((total_slots + 255u) / 256u);
  spec_conv_prepare_pack_kernel<<<blocks, 256, 0, cu_stream>>>(
      static_cast<const __half*>(weight), static_cast<__half*>(dst_packed),
      num_groups, hidden_size, tile);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_conv_prepare_pack");
}

OnecatStatus onecat_spec_conv_prepare_fp16(
    const OnecatSpecConvPrepareDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_conv_prepare_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t m = desc->num_tokens;
  const int32_t h = desc->hidden_size;
  const int32_t num_groups = desc->num_groups;
  const int32_t bs = desc->block_size;
  const int32_t n = 4 * num_groups;
  if (m < 0 || h <= 0 || num_groups <= 0 || bs <= 0 || h != num_groups * 16 ||
      desc->input == nullptr || desc->base_s0 == nullptr ||
      desc->conv_out == nullptr || desc->coeff_side1 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_conv_prepare_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_conv_prepare_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t tile = (desc->tile == 16) ? 16 : 8;
  const int32_t warps = (desc->warps == 16) ? 16 : 8;
  const int32_t split_per_warp = (tile == 8) ? 4 : 2;
  const __half out_sc_h = __float2half_rn(desc->output_scale);
  const bool has_out = (desc->output_scale != 1.0f);
  const int32_t bmask = ((bs & (bs - 1)) == 0) ? (bs - 1) : -1;

  if (m <= 8 && desc->packed_weight != nullptr &&
      ((tile == 8 && warps == 8) || (tile == 16 && warps == 16)) &&
      (n % tile == 0) && (h % (16 * warps * split_per_warp) == 0)) {
    const unsigned int gx = static_cast<unsigned int>(n / tile);
    auto* co = static_cast<__half*>(desc->conv_out);
    auto* c1 = static_cast<__half*>(desc->coeff_side1);
    const auto* inp = static_cast<const __half*>(desc->input);
    const auto* pk = static_cast<const __half*>(desc->packed_weight);
    const auto* b0 = static_cast<const __half*>(desc->base_s0);
    if (tile == 8 && warps == 8) {
      if (has_out) {
        spec_conv_prepare_m8_kernel<8, 8, true><<<gx, 256, 0, cu_stream>>>(
            co, c1, inp, pk, b0, m, h, num_groups, bs, bmask, out_sc_h);
      } else {
        spec_conv_prepare_m8_kernel<8, 8, false><<<gx, 256, 0, cu_stream>>>(
            co, c1, inp, pk, b0, m, h, num_groups, bs, bmask, out_sc_h);
      }
    } else {
      if (has_out) {
        spec_conv_prepare_m8_kernel<16, 16, true><<<gx, 512, 0, cu_stream>>>(
            co, c1, inp, pk, b0, m, h, num_groups, bs, bmask, out_sc_h);
      } else {
        spec_conv_prepare_m8_kernel<16, 16, false><<<gx, 512, 0, cu_stream>>>(
            co, c1, inp, pk, b0, m, h, num_groups, bs, bmask, out_sc_h);
      }
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_conv_prepare_fp16(m8)");
  }

  if (desc->weight == nullptr || (h % 128) != 0 || (num_groups % 4) != 0) {
    onecat::detail::set_last_error(
        "onecat_spec_conv_prepare_fp16: wmma requires raw weight, h%128==0, "
        "num_groups%4==0");
    return ONECAT_ERR_INVALID_ARG;
  }
  const dim3 grid(static_cast<unsigned int>((m + 15) / 16),
                  static_cast<unsigned int>(num_groups / 4));
  auto* co = static_cast<__half*>(desc->conv_out);
  auto* c1 = static_cast<__half*>(desc->coeff_side1);
  const auto* inp = static_cast<const __half*>(desc->input);
  const auto* w = static_cast<const __half*>(desc->weight);
  const auto* b0 = static_cast<const __half*>(desc->base_s0);
  if (has_out) {
    spec_conv_prepare_wmma_kernel<true><<<grid, 256, 0, cu_stream>>>(
        co, c1, inp, w, b0, m, h, num_groups, bs, bmask, out_sc_h);
  } else {
    spec_conv_prepare_wmma_kernel<false><<<grid, 256, 0, cu_stream>>>(
        co, c1, inp, w, b0, m, h, num_groups, bs, bmask, out_sc_h);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_conv_prepare_fp16(wmma)");
}

OnecatStatus onecat_spec_gate_up_silu_fp16(const OnecatSpecGateUpSiluDesc* desc,
                                           OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_gate_up_silu_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t m = desc->num_tokens;
  const int32_t inter = desc->inter_size;
  const int32_t k = desc->k;
  const size_t need_ws =
      static_cast<size_t>(m) * static_cast<size_t>(inter) * sizeof(float);
  if (m < 0 || inter <= 0 || (inter % 32) != 0 || inter > 8192 || k <= 0 ||
      (k % 64) != 0 || desc->x == nullptr || desc->gate_up_weight == nullptr ||
      desc->output == nullptr || desc->output_scales == nullptr ||
      desc->workspace == nullptr || desc->workspace_bytes < need_ws) {
    onecat::detail::set_last_error(
        "onecat_spec_gate_up_silu_fp16: invalid args or workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_gate_up_silu_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* un_p = static_cast<float*>(desc->workspace);
  const auto* x_p = static_cast<const __half*>(desc->x);
  const auto* w_p = static_cast<const __half*>(desc->gate_up_weight);
  const bool has_in_sc = (desc->inv_input_scale != 1.0f);
  const int32_t m_tiles = (m + 15) / 16;

  if (m <= 16) {
    const dim3 grid(static_cast<unsigned int>(m_tiles),
                    static_cast<unsigned int>(inter / 16));
    if (has_in_sc) {
      spec_wmma_gate_up_unscaled_kernel<16, true><<<grid, 128, 0, cu_stream>>>(
          un_p, x_p, w_p, m, inter, k, desc->inv_input_scale,
          desc->gate_up_scale);
    } else {
      spec_wmma_gate_up_unscaled_kernel<16, false><<<grid, 128, 0, cu_stream>>>(
          un_p, x_p, w_p, m, inter, k, 1.0f, desc->gate_up_scale);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(m_tiles),
                    static_cast<unsigned int>(inter / 32));
    if (has_in_sc) {
      spec_wmma_gate_up_unscaled_kernel<32, true><<<grid, 128, 0, cu_stream>>>(
          un_p, x_p, w_p, m, inter, k, desc->inv_input_scale,
          desc->gate_up_scale);
    } else {
      spec_wmma_gate_up_unscaled_kernel<32, false><<<grid, 128, 0, cu_stream>>>(
          un_p, x_p, w_p, m, inter, k, 1.0f, desc->gate_up_scale);
    }
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_spec_gate_up_silu_fp16(wmma)");
  if (st != ONECAT_OK) return st;

  auto* out_p = static_cast<__half*>(desc->output);
  if (inter <= 2048) {
    spec_row_max_scale_kernel<1><<<static_cast<unsigned int>(m), 256, 0,
                                   cu_stream>>>(out_p, desc->output_scales,
                                                un_p, inter);
  } else if (inter <= 4096) {
    spec_row_max_scale_kernel<2><<<static_cast<unsigned int>(m), 256, 0,
                                   cu_stream>>>(out_p, desc->output_scales,
                                                un_p, inter);
  } else {
    spec_row_max_scale_kernel<4><<<static_cast<unsigned int>(m), 256, 0,
                                   cu_stream>>>(out_p, desc->output_scales,
                                                un_p, inter);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_gate_up_silu_fp16(scale)");
}

OnecatStatus onecat_spec_gemm_fp16_wmma_scaled(
    const OnecatSpecGemmWmmaDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_gemm_fp16_wmma_scaled: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  if (m < 0 || n <= 0 || k <= 0 || (n % 32) != 0 || (k % 32) != 0 ||
      desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_gemm_fp16_wmma_scaled: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_gemm_fp16_wmma_scaled");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m_tiles = (m + 15) / 16;
  const bool has_scale = (desc->inv_input_scale != 1.0f);
  auto* out_p = static_cast<__half*>(desc->output);
  const auto* in_p = static_cast<const __half*>(desc->input);
  const auto* w_p = static_cast<const __half*>(desc->weight);

  if ((n % 64 == 0) && (m_tiles * (n / 64) >= 64)) {
    const dim3 grid(static_cast<unsigned int>(m_tiles),
                    static_cast<unsigned int>(n / 64), 1u);
    if (has_scale) {
      spec_wmma_gemm_scaled_kernel<64, true, false><<<grid, 128, 0, cu_stream>>>(
          out_p, nullptr, in_p, w_p, m, n, k, desc->inv_input_scale);
    } else {
      spec_wmma_gemm_scaled_kernel<64, false, false>
          <<<grid, 128, 0, cu_stream>>>(out_p, nullptr, in_p, w_p, m, n, k,
                                        1.0f);
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_gemm_fp16_wmma_scaled(t64)");
  }

  const int32_t n_tiles = n / 32;
  const int32_t base_ctas = m_tiles * n_tiles;
  const size_t plane = static_cast<size_t>(m) * static_cast<size_t>(n);
  int32_t split_k = 1;
  if (base_ctas < 32 && (k % 128 == 0) && (k / 4 >= 256) &&
      desc->workspace != nullptr &&
      desc->workspace_bytes >= 4u * plane * sizeof(float)) {
    split_k = 4;
  } else if (base_ctas < 64 && (k % 64 == 0) && (k / 2 >= 256) &&
             desc->workspace != nullptr &&
             desc->workspace_bytes >= 2u * plane * sizeof(float)) {
    split_k = 2;
  }

  if (split_k == 1) {
    const dim3 grid(static_cast<unsigned int>(m_tiles),
                    static_cast<unsigned int>(n_tiles), 1u);
    if (has_scale) {
      spec_wmma_gemm_scaled_kernel<32, true, false><<<grid, 128, 0, cu_stream>>>(
          out_p, nullptr, in_p, w_p, m, n, k, desc->inv_input_scale);
    } else {
      spec_wmma_gemm_scaled_kernel<32, false, false>
          <<<grid, 128, 0, cu_stream>>>(out_p, nullptr, in_p, w_p, m, n, k,
                                        1.0f);
    }
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_gemm_fp16_wmma_scaled(t32)");
  }

  auto* part_p = static_cast<float*>(desc->workspace);
  const dim3 grid(static_cast<unsigned int>(m_tiles),
                  static_cast<unsigned int>(n_tiles),
                  static_cast<unsigned int>(split_k));
  if (has_scale) {
    spec_wmma_gemm_scaled_kernel<32, true, true><<<grid, 128, 0, cu_stream>>>(
        nullptr, part_p, in_p, w_p, m, n, k, desc->inv_input_scale);
  } else {
    spec_wmma_gemm_scaled_kernel<32, false, true><<<grid, 128, 0, cu_stream>>>(
        nullptr, part_p, in_p, w_p, m, n, k, 1.0f);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_spec_gemm_fp16_wmma_scaled(splitk)");
  if (st != ONECAT_OK) return st;

  const int32_t total_vecs = static_cast<int32_t>(plane >> 3);
  const unsigned int red_blocks =
      static_cast<unsigned int>((total_vecs + 255) / 256);
  if (split_k == 4) {
    spec_wmma_splitk_reduce_kernel<4>
        <<<red_blocks, 256, 0, cu_stream>>>(out_p, part_p, total_vecs, plane);
  } else {
    spec_wmma_splitk_reduce_kernel<2>
        <<<red_blocks, 256, 0, cu_stream>>>(out_p, part_p, total_vecs, plane);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_gemm_fp16_wmma_scaled(red)");
}

}  // extern "C"
