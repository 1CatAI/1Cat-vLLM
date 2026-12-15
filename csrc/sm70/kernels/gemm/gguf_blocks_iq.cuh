// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Native SM70 Block Decoders & __dp4a Dot Products for
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local/stack arrays (lmem == 0B), low register pressure (regs <= 128).
#pragma once

#include "gguf_blocks_q.cuh"
#include "gguf_codebooks.cuh"

namespace onecat {
namespace sm70 {
namespace gguf {

// ============================================================================
// Shared IQ Dot Helpers (Zero Local Arrays, Bank-Conflict-Free SMEM Codebooks)
// ============================================================================

static __device__ __forceinline__ uint32_t apply_sign_mask4(uint32_t grid_u32,
                                                            uint32_t nib) {
  const uint32_t m = sign_mask_nibble(nib);
  return __vsub4(grid_u32 ^ m, m);
}

static __device__ __forceinline__ uint32_t expand_parity_sign8(uint32_t s7) {
  const uint32_t v = s7 & 0x7Fu;
  return v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
}

template <int kMaxM>
static __device__ __forceinline__ void dp4a_pair_multi(
    int w0, int w1, int u_idx, const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1, const BlockQ8_1* __restrict__ x2,
    const BlockQ8_1* __restrict__ x3, int& s0, int& s1, int& s2, int& s3) {
  s0 = __dp4a(w0, load_q8_word(x0, u_idx + 0), s0);
  s0 = __dp4a(w1, load_q8_word(x0, u_idx + 1), s0);
  if constexpr (kMaxM >= 2) {
    if (x1 != nullptr) {
      s1 = __dp4a(w0, load_q8_word(x1, u_idx + 0), s1);
      s1 = __dp4a(w1, load_q8_word(x1, u_idx + 1), s1);
    }
  }
  if constexpr (kMaxM >= 3) {
    if (x2 != nullptr) {
      s2 = __dp4a(w0, load_q8_word(x2, u_idx + 0), s2);
      s2 = __dp4a(w1, load_q8_word(x2, u_idx + 1), s2);
    }
  }
  if constexpr (kMaxM >= 4) {
    if (x3 != nullptr) {
      s3 = __dp4a(w0, load_q8_word(x3, u_idx + 0), s3);
      s3 = __dp4a(w1, load_q8_word(x3, u_idx + 1), s3);
    }
  }
}

template <int kMaxM>
static __device__ __forceinline__ void accumulate_scaled_multi(
    float d_scale, int tot0, int tot1, int tot2, int tot3,
    const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
    const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  acc0 += d_scale * __low2float(__ldg(&x0->ds)) * static_cast<float>(tot0);
  if constexpr (kMaxM >= 2) {
    if (x1 != nullptr) {
      acc1 += d_scale * __low2float(__ldg(&x1->ds)) * static_cast<float>(tot1);
    }
  }
  if constexpr (kMaxM >= 3) {
    if (x2 != nullptr) {
      acc2 += d_scale * __low2float(__ldg(&x2->ds)) * static_cast<float>(tot2);
    }
  }
  if constexpr (kMaxM >= 4) {
    if (x3 != nullptr) {
      acc3 += d_scale * __low2float(__ldg(&x3->ds)) * static_cast<float>(tot3);
    }
  }
}

static __device__ __forceinline__ void store_signed_octet_fp16(
    half* __restrict__ y, float d, uint32_t g0, uint32_t g1, uint32_t signs) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float v0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
    const float s0 = (signs & (1u << j)) ? -1.0f : 1.0f;
    const float s1 = (signs & (1u << (j + 4))) ? -1.0f : 1.0f;
    y[j + 0] = __float2half_rn(d * v0 * s0);
    y[j + 4] = __float2half_rn(d * v1 * s1);
  }
}

// ============================================================================
// 8. IQ2_XXS (id=16): 256 elems, 66 B [half d, uint16 qs[32]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ2_XXS> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 66;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 512;  // 256 entries split lo/hi planes

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    const uint2* grid_u2 = reinterpret_cast<const uint2*>(iq2xxs_grid);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      const uint2 g = __ldg(grid_u2 + i);
      s_book[i] = g.x;
      s_book[256 + i] = g.y;
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t q_idx = load_u32_b2(b + 2 + 8 * sub);
    const uint32_t aux32 = load_u32_b2(b + 6 + 8 * sub);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t idx = (q_idx >> (8 * il)) & 0xFFu;
      const uint32_t sgn = expand_parity_sign8(aux32 >> (7 * il));
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx], sgn));
      const int w1 =
          static_cast<int>(apply_sign_mask4(s_book[256 + idx], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    const int mult = 1 + 2 * static_cast<int>(aux32 >> 28);
    const float d_scale =
        __half2float(load_half_b2(b)) * static_cast<float>(mult) * 0.125f;
    accumulate_scaled_multi<kMaxM>(d_scale, s0, s1, s2, s3, x0, x1, x2, x3,
                                   acc0, acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;  // 0..3
    const int ib = lane & 7;   // 0..7
    const uint8_t idx = __ldg(blk + 2 + 8 * ib + il);
    const uint32_t aux32 = load_u32_b2(blk + 6 + 8 * ib);
    const float d = __half2float(load_half_b2(blk)) *
                    (0.5f + static_cast<float>(aux32 >> 28)) * 0.25f;
    const uint32_t signs = expand_parity_sign8(aux32 >> (7 * il));
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(iq2xxs_grid) + idx);
    store_signed_octet_fp16(out_fp16 + 32 * ib + 8 * il, d, g.x, g.y, signs);
  }
};

// ============================================================================
// 9. IQ2_XS (id=17): 256 elems, 74 B [half d, uint16 qs[32], uint8 scales[8]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ2_XS> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 74;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 1024;  // 512 entries split lo/hi planes

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    const uint2* grid_u2 = reinterpret_cast<const uint2*>(iq2xs_grid);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
      const uint2 g = __ldg(grid_u2 + i);
      s_book[i] = g.x;
      s_book[512 + i] = g.y;
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t q_lo = load_u32_b2(b + 2 + 8 * sub);
    const uint32_t q_hi = load_u32_b2(b + 6 + 8 * sub);
    const uint8_t sc_b = __ldg(b + 66 + sub);
    const int mult0 = 1 + 2 * static_cast<int>(sc_b & 0x0Fu);
    const int mult1 = 1 + 2 * static_cast<int>(sc_b >> 4);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 2; ++il) {
      const uint32_t q16 = (q_lo >> (16 * il)) & 0xFFFFu;
      const uint32_t idx = q16 & 511u;
      const uint32_t sgn = expand_parity_sign8(q16 >> 9);
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx], sgn));
      const int w1 =
          static_cast<int>(apply_sign_mask4(s_book[512 + idx], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    int tot0 = s0 * mult0;
    int tot1 = s1 * mult0;
    int tot2 = s2 * mult0;
    int tot3 = s3 * mult0;
    s0 = 0;
    s1 = 0;
    s2 = 0;
    s3 = 0;

#pragma unroll
    for (int il = 0; il < 2; ++il) {
      const uint32_t q16 = (q_hi >> (16 * il)) & 0xFFFFu;
      const uint32_t idx = q16 & 511u;
      const uint32_t sgn = expand_parity_sign8(q16 >> 9);
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx], sgn));
      const int w1 =
          static_cast<int>(apply_sign_mask4(s_book[512 + idx], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 4 + 2 * il, x0, x1, x2, x3, s0, s1, s2,
                             s3);
    }

    const float d_scale = __half2float(load_half_b2(b)) * 0.125f;
    accumulate_scaled_multi<kMaxM>(d_scale, tot0 + s0 * mult1,
                                   tot1 + s1 * mult1, tot2 + s2 * mult1,
                                   tot3 + s3 * mult1, x0, x1, x2, x3, acc0,
                                   acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    const uint16_t q16 = load_u16_b2(blk + 2 + 8 * ib + 2 * il);
    const uint8_t sc_b = __ldg(blk + 66 + ib);
    const int ls = static_cast<int>((sc_b >> (4 * (il >> 1))) & 0x0Fu);
    const float d =
        __half2float(load_half_b2(blk)) * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t signs = expand_parity_sign8(q16 >> 9);
    const uint2 g =
        __ldg(reinterpret_cast<const uint2*>(iq2xs_grid) + (q16 & 511u));
    store_signed_octet_fp16(out_fp16 + 32 * ib + 8 * il, d, g.x, g.y, signs);
  }
};

// ============================================================================
// 10. IQ3_XXS (id=18): 256 elems, 98 B [half d, uint8 qs[96]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ3_XXS> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 98;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 256;

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      s_book[i] = __ldg(&iq3xxs_grid[i]);
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t q_lo = load_u32_b2(b + 2 + 8 * sub);
    const uint32_t q_hi = load_u32_b2(b + 6 + 8 * sub);
    const uint32_t aux32 = load_u32_b2(b + 66 + 4 * sub);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t qw = (il < 2) ? q_lo : q_hi;
      const int sh = (il & 1) * 16;
      const uint32_t idx0 = (qw >> sh) & 0xFFu;
      const uint32_t idx1 = (qw >> (sh + 8)) & 0xFFu;
      const uint32_t sgn = expand_parity_sign8(aux32 >> (7 * il));
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx0], sgn));
      const int w1 = static_cast<int>(apply_sign_mask4(s_book[idx1], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    const int mult = 1 + 2 * static_cast<int>(aux32 >> 28);
    const float d_scale =
        __half2float(load_half_b2(b)) * static_cast<float>(mult) * 0.25f;
    accumulate_scaled_multi<kMaxM>(d_scale, s0, s1, s2, s3, x0, x1, x2, x3,
                                   acc0, acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    const uint8_t idx0 = __ldg(blk + 2 + 8 * ib + 2 * il + 0);
    const uint8_t idx1 = __ldg(blk + 2 + 8 * ib + 2 * il + 1);
    const uint32_t aux32 = load_u32_b2(blk + 66 + 4 * ib);
    const float d = __half2float(load_half_b2(blk)) *
                    (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const uint32_t signs = expand_parity_sign8(aux32 >> (7 * il));
    store_signed_octet_fp16(out_fp16 + 32 * ib + 8 * il, d,
                            __ldg(&iq3xxs_grid[idx0]),
                            __ldg(&iq3xxs_grid[idx1]), signs);
  }
};

// ============================================================================
// 11. IQ4_NL (id=20): 32 elems, 18 B [half d, uint8 qs[16]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ4_NL> {
  static constexpr int kBlockElems = 32;
  static constexpr int kBlockBytes = 18;
  static constexpr int kGroupsPerBlock = 1;
  static constexpr int kSmemBookWords = 0;

  static __device__ __forceinline__ void init_smem_book(uint32_t*) {}

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__, float& acc0, float& acc1, float& acc2,
      float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group) * kBlockBytes;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 v = iq4nl_lookup_8(load_u32_b2(b + 2 + 4 * i));
      s0 = __dp4a(v.x, load_q8_word(x0, i), s0);
      s0 = __dp4a(v.y, load_q8_word(x0, i + 4), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          s1 = __dp4a(v.x, load_q8_word(x1, i), s1);
          s1 = __dp4a(v.y, load_q8_word(x1, i + 4), s1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          s2 = __dp4a(v.x, load_q8_word(x2, i), s2);
          s2 = __dp4a(v.y, load_q8_word(x2, i + 4), s2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          s3 = __dp4a(v.x, load_q8_word(x3, i), s3);
          s3 = __dp4a(v.y, load_q8_word(x3, i + 4), s3);
        }
      }
    }

    const float d = __half2float(load_half_b2(b));
    accumulate_scaled_multi<kMaxM>(d, s0, s1, s2, s3, x0, x1, x2, x3, acc0,
                                   acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float d = __half2float(load_half_b2(blk));
    const uint8_t qb = __ldg(blk + 2 + (lane & 15));
    const uint32_t nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
    const int q = static_cast<int>(__ldg(&kvalues_iq4nl[nib]));
    out_fp16[lane] = __float2half_rn(d * static_cast<float>(q));
  }
};

// ============================================================================
// 12. IQ3_S (id=21): 256 elems, 110 B [d, qs[64], qh[8], signs[32], scales[4]]
//     FIRST-CLASS PRODUCTION MIXED-QUANT FORMAT!
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ3_S> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 110;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 512;  // 2 KiB SMEM, zero L1 misses

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
      s_book[i] = __ldg(&iq3s_grid[i]);
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t q_lo = load_u32_b2(b + 2 + 8 * sub);
    const uint32_t q_hi = load_u32_b2(b + 6 + 8 * sub);
    const uint32_t qh = static_cast<uint32_t>(__ldg(b + 66 + sub));
    const uint32_t signs_u32 = load_u32_b2(b + 74 + 4 * sub);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      const uint32_t qw = (il < 2) ? q_lo : q_hi;
      const int sh = (il & 1) * 16;
      const uint32_t idx0 =
          ((qw >> sh) & 0xFFu) | (((qh >> (2 * il)) & 1u) << 8);
      const uint32_t idx1 =
          ((qw >> (sh + 8)) & 0xFFu) | (((qh >> (2 * il + 1)) & 1u) << 8);
      const uint32_t sgn = (signs_u32 >> (8 * il)) & 0xFFu;
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx0], sgn));
      const int w1 = static_cast<int>(apply_sign_mask4(s_book[idx1], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    const int ls =
        static_cast<int>((__ldg(b + 106 + (sub >> 1)) >> (4 * (sub & 1))) &
                         0x0Fu);
    const int mult = 1 + 2 * ls;
    const float d_scale =
        __half2float(load_half_b2(b)) * static_cast<float>(mult);
    accumulate_scaled_multi<kMaxM>(d_scale, s0, s1, s2, s3, x0, x1, x2, x3,
                                   acc0, acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    const uint32_t qh = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t idx0 = static_cast<uint32_t>(__ldg(blk + 2 + 8 * ib + 2 * il)) |
                          (((qh >> (2 * il)) & 1u) << 8);
    const uint32_t idx1 =
        static_cast<uint32_t>(__ldg(blk + 2 + 8 * ib + 2 * il + 1)) |
        (((qh >> (2 * il + 1)) & 1u) << 8);
    const int ls =
        static_cast<int>((__ldg(blk + 106 + (ib >> 1)) >> (4 * (ib & 1))) &
                         0x0Fu);
    const float d =
        __half2float(load_half_b2(blk)) * static_cast<float>(1 + 2 * ls);
    const uint32_t signs = static_cast<uint32_t>(__ldg(blk + 74 + 4 * ib + il));
    store_signed_octet_fp16(out_fp16 + 32 * ib + 8 * il, d,
                            __ldg(&iq3s_grid[idx0]), __ldg(&iq3s_grid[idx1]),
                            signs);
  }
};

// ============================================================================
// 13. IQ2_S (id=22): 256 elems, 82 B [half d, qs[64], qh[8], scales[8]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ2_S> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 82;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 2048;  // 1024 entries split lo/hi planes

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    const uint2* grid_u2 = reinterpret_cast<const uint2*>(iq2s_grid);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
      const uint2 g = __ldg(grid_u2 + i);
      s_book[i] = g.x;
      s_book[1024 + i] = g.y;
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t qs_lo = load_u32_b2(b + 2 + 4 * sub);
    const uint32_t signs_u32 = load_u32_b2(b + 34 + 4 * sub);
    const uint32_t qh = static_cast<uint32_t>(__ldg(b + 66 + sub));
    const uint8_t sc_b = __ldg(b + 74 + sub);
    const int mult0 = 1 + 2 * static_cast<int>(sc_b & 0x0Fu);
    const int mult1 = 1 + 2 * static_cast<int>(sc_b >> 4);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 2; ++il) {
      const uint32_t idx =
          ((qs_lo >> (8 * il)) & 0xFFu) | (((qh >> (2 * il)) & 3u) << 8);
      const uint32_t sgn = (signs_u32 >> (8 * il)) & 0xFFu;
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx], sgn));
      const int w1 =
          static_cast<int>(apply_sign_mask4(s_book[1024 + idx], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    int tot0 = s0 * mult0;
    int tot1 = s1 * mult0;
    int tot2 = s2 * mult0;
    int tot3 = s3 * mult0;
    s0 = 0;
    s1 = 0;
    s2 = 0;
    s3 = 0;

#pragma unroll
    for (int il = 2; il < 4; ++il) {
      const uint32_t idx =
          ((qs_lo >> (8 * il)) & 0xFFu) | (((qh >> (2 * il)) & 3u) << 8);
      const uint32_t sgn = (signs_u32 >> (8 * il)) & 0xFFu;
      const int w0 = static_cast<int>(apply_sign_mask4(s_book[idx], sgn));
      const int w1 =
          static_cast<int>(apply_sign_mask4(s_book[1024 + idx], sgn >> 4));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    const float d_scale = __half2float(load_half_b2(b)) * 0.125f;
    accumulate_scaled_multi<kMaxM>(d_scale, tot0 + s0 * mult1,
                                   tot1 + s1 * mult1, tot2 + s2 * mult1,
                                   tot3 + s3 * mult1, x0, x1, x2, x3, acc0,
                                   acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;
    const int ib = lane & 7;
    const uint32_t qh = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + 2 + 4 * ib + il)) |
                         (((qh >> (2 * il)) & 3u) << 8);
    const uint8_t sc_b = __ldg(blk + 74 + ib);
    const int ls = static_cast<int>((sc_b >> (4 * (il >> 1))) & 0x0Fu);
    const float d =
        __half2float(load_half_b2(blk)) * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t signs = static_cast<uint32_t>(__ldg(blk + 34 + 4 * ib + il));
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(iq2s_grid) + idx);
    store_signed_octet_fp16(out_fp16 + 32 * ib + 8 * il, d, g.x, g.y, signs);
  }
};

// ============================================================================
// 14. IQ4_XS (id=23): 256 elems, 136 B [d, uint16 sc_h, sc_l[4], qs[128]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ4_XS> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 136;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 0;

  static __device__ __forceinline__ void init_smem_book(uint32_t*) {}

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__, float& acc0, float& acc1, float& acc2,
      float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint16_t sc_h = load_u16_b2(b + 2);
    const int ls =
        static_cast<int>((__ldg(b + 4 + (sub >> 1)) >> (4 * (sub & 1))) &
                         0x0Fu) |
        static_cast<int>(((sc_h >> (2 * sub)) & 3u) << 4);
    const int scale_i = ls - 32;
    const uint8_t* q_ptr = b + 8 + 16 * sub;

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 v = iq4nl_lookup_8(load_u32_b4(q_ptr + 4 * i));
      s0 = __dp4a(v.x, load_q8_word(x0, i), s0);
      s0 = __dp4a(v.y, load_q8_word(x0, i + 4), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          s1 = __dp4a(v.x, load_q8_word(x1, i), s1);
          s1 = __dp4a(v.y, load_q8_word(x1, i + 4), s1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          s2 = __dp4a(v.x, load_q8_word(x2, i), s2);
          s2 = __dp4a(v.y, load_q8_word(x2, i + 4), s2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          s3 = __dp4a(v.x, load_q8_word(x3, i), s3);
          s3 = __dp4a(v.y, load_q8_word(x3, i + 4), s3);
        }
      }
    }

    const float d_scale =
        __half2float(load_half_b2(b)) * static_cast<float>(scale_i);
    accumulate_scaled_multi<kMaxM>(d_scale, s0, s1, s2, s3, x0, x1, x2, x3,
                                   acc0, acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;  // 0..3
    const int ib = lane & 7;   // 0..7
    const uint16_t sc_h = load_u16_b2(blk + 2);
    const int ls =
        static_cast<int>((__ldg(blk + 4 + (ib >> 1)) >> (4 * (ib & 1))) &
                         0x0Fu) |
        static_cast<int>(((sc_h >> (2 * ib)) & 3u) << 4);
    const float d = __half2float(load_half_b2(blk)) * static_cast<float>(ls - 32);
    const uint8_t* q4 = blk + 8 + 16 * ib + 4 * il;
    half* y = out_fp16 + 32 * ib + 4 * il;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t qb = __ldg(q4 + j);
      y[j + 0] = __float2half_rn(
          d * static_cast<float>(__ldg(&kvalues_iq4nl[qb & 0x0Fu])));
      y[j + 16] =
          __float2half_rn(d * static_cast<float>(__ldg(&kvalues_iq4nl[qb >> 4])));
    }
  }
};

// ============================================================================
// 15. IQ1_M (id=29): 256 elems, 56 B [qs[32], qh[16], scales[8]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_IQ1_M> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 56;
  static constexpr int kGroupsPerBlock = 8;
  static constexpr int kSmemBookWords = 2048;  // 8 KiB SMEM

  static __device__ __forceinline__ void init_smem_book(uint32_t* s_book) {
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
      s_book[i] = __ldg(&iq1s_grid_gpu[i]);
    }
    __syncthreads();
  }

  template <int kMaxM>
  static __device__ __forceinline__ void dot_group_multi(
      const uint8_t* __restrict__ row, int group,
      const BlockQ8_1* __restrict__ x0, const BlockQ8_1* __restrict__ x1,
      const BlockQ8_1* __restrict__ x2, const BlockQ8_1* __restrict__ x3,
      const uint32_t* __restrict__ s_book, float& acc0, float& acc1,
      float& acc2, float& acc3) {
    const uint8_t* b = row + static_cast<size_t>(group >> 3) * kBlockBytes;
    const int sub = group & 7;
    const uint32_t qs_w = load_u32_b4(b + 4 * sub);
    const uint16_t qh_h = load_u16_b2(b + 32 + 2 * sub);

    const uint32_t sc01 = load_u32_b4(b + 48);
    const uint32_t sc23 = load_u32_b4(b + 52);
    const uint16_t sc0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
    const uint16_t sc1 = static_cast<uint16_t>(sc01 >> 16);
    const uint16_t sc2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
    const uint16_t sc3 = static_cast<uint16_t>(sc23 >> 16);
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) |
        (sc3 & 0xF000u));
    const float d_blk = __half2float(__ushort_as_half(d_bits));

    const uint16_t sc_pair =
        (sub < 2) ? sc0 : ((sub < 4) ? sc1 : ((sub < 6) ? sc2 : sc3));
    const uint32_t tmp = static_cast<uint32_t>(sc_pair) >> (6 * (sub & 1));
    const int mult0 = 2 * static_cast<int>(tmp & 7u) + 1;
    const int mult1 = 2 * static_cast<int>((tmp >> 3) & 7u) + 1;

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int il = 0; il < 2; ++il) {
      const uint32_t qhl = (static_cast<uint32_t>(qh_h) >> (4 * il)) & 0x0Fu;
      const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | ((qhl & 7u) << 8);
      const uint32_t grid = s_book[idx];
      const uint32_t bias = (qhl & 8u) ? 0x09090909u : 0x07070707u;
      const int w0 =
          static_cast<int>(__vsub4((grid & 0x0F0F0F0Fu) << 3, bias));
      const int w1 =
          static_cast<int>(__vsub4(((grid >> 4) & 0x0F0F0F0Fu) << 3, bias));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    int tot0 = s0 * mult0;
    int tot1 = s1 * mult0;
    int tot2 = s2 * mult0;
    int tot3 = s3 * mult0;
    s0 = 0;
    s1 = 0;
    s2 = 0;
    s3 = 0;

#pragma unroll
    for (int il = 2; il < 4; ++il) {
      const uint32_t qhl = (static_cast<uint32_t>(qh_h) >> (4 * il)) & 0x0Fu;
      const uint32_t idx = ((qs_w >> (8 * il)) & 0xFFu) | ((qhl & 7u) << 8);
      const uint32_t grid = s_book[idx];
      const uint32_t bias = (qhl & 8u) ? 0x09090909u : 0x07070707u;
      const int w0 =
          static_cast<int>(__vsub4((grid & 0x0F0F0F0Fu) << 3, bias));
      const int w1 =
          static_cast<int>(__vsub4(((grid >> 4) & 0x0F0F0F0Fu) << 3, bias));
      dp4a_pair_multi<kMaxM>(w0, w1, 2 * il, x0, x1, x2, x3, s0, s1, s2, s3);
    }

    const float d_scale = d_blk * 0.125f;
    accumulate_scaled_multi<kMaxM>(d_scale, tot0 + s0 * mult1,
                                   tot1 + s1 * mult1, tot2 + s2 * mult1,
                                   tot3 + s3 * mult1, x0, x1, x2, x3, acc0,
                                   acc1, acc2, acc3);
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const int il = lane >> 3;  // 0..3
    const int ib = lane & 7;   // 0..7
    const uint32_t sc01 = load_u32_b4(blk + 48);
    const uint32_t sc23 = load_u32_b4(blk + 52);
    const uint16_t sc0 = static_cast<uint16_t>(sc01 & 0xFFFFu);
    const uint16_t sc1 = static_cast<uint16_t>(sc01 >> 16);
    const uint16_t sc2 = static_cast<uint16_t>(sc23 & 0xFFFFu);
    const uint16_t sc3 = static_cast<uint16_t>(sc23 >> 16);
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) |
        (sc3 & 0xF000u));
    const int ib16 = 2 * ib + (il >> 1);
    const uint16_t sc_w =
        (ib16 < 4) ? sc0 : ((ib16 < 8) ? sc1 : ((ib16 < 12) ? sc2 : sc3));
    const int mult = 2 * static_cast<int>((sc_w >> (3 * (ib16 & 3))) & 7u) + 1;
    const float d =
        __half2float(__ushort_as_half(d_bits)) * static_cast<float>(mult);

    const uint8_t qh_b = __ldg(blk + 32 + 2 * ib + (il >> 1));
    const uint32_t qhl = (static_cast<uint32_t>(qh_b) >> (4 * (il & 1))) & 0x0Fu;
    const float delta = (qhl & 8u) ? (-1.0f - kIq1mDelta) : (-1.0f + kIq1mDelta);
    const uint32_t idx =
        static_cast<uint32_t>(__ldg(blk + 4 * ib + il)) | ((qhl & 7u) << 8);
    const uint32_t grid = __ldg(&iq1s_grid_gpu[idx]);
    const uint32_t g0 = grid & 0x0F0F0F0Fu;
    const uint32_t g1 = (grid >> 4) & 0x0F0F0F0Fu;
    half* y = out_fp16 + 32 * ib + 8 * il;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[j + 0] = __float2half_rn(
          d * (static_cast<float>((g0 >> (8 * j)) & 0xFFu) + delta));
      y[j + 4] = __float2half_rn(
          d * (static_cast<float>((g1 >> (8 * j)) & 0xFFu) + delta));
    }
  }
};

}  // namespace gguf
}  // namespace sm70
}  // namespace onecat
