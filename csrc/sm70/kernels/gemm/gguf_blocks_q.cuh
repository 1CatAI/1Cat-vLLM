// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Native SM70 Block Decoders & __dp4a Dot Products for
// Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local/stack arrays (lmem == 0B), low register pressure (regs <= 128).
#pragma once

#include "gguf_codebooks.cuh"

namespace onecat {
namespace sm70 {
namespace gguf {

// ============================================================================
// Shared K-Quant Scale Unpackers (Zero Local Arrays, Pure Register Ops)
// ============================================================================

static __device__ __forceinline__ int unpack_q3_scale(const uint8_t* scales,
                                                      int is) {
  const int lo = (is < 8) ? static_cast<int>(__ldg(scales + is) & 0x0Fu)
                          : static_cast<int>(__ldg(scales + is - 8) >> 4);
  const int hi_byte = static_cast<int>(__ldg(scales + 8 + (is & 3)));
  const int hi = ((hi_byte >> (2 * (is >> 2))) & 3) << 4;
  return (lo | hi) - 32;
}

static __device__ __forceinline__ void unpack_k4_scale_min(
    int j, const uint8_t* scales, int& sc, int& mn) {
  if (j < 4) {
    sc = static_cast<int>(__ldg(scales + j) & 63u);
    mn = static_cast<int>(__ldg(scales + j + 4) & 63u);
  } else {
    const uint8_t s_lo = __ldg(scales + j + 4);
    const uint8_t s_h0 = __ldg(scales + j - 4);
    const uint8_t s_h1 = __ldg(scales + j);
    sc = static_cast<int>((s_lo & 0x0Fu) | ((s_h0 >> 6) << 4));
    mn = static_cast<int>((s_lo >> 4) | ((s_h1 >> 6) << 4));
  }
}

static __device__ __forceinline__ int load_q8_word(const BlockQ8_1* x, int i) {
  return __ldg(reinterpret_cast<const int*>(x->qs) + i);
}

// ============================================================================
// 1. Q4_0 (id=2): 32 elems, 18 B [half d, uint8 qs[16]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q4_0> {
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
    const float d = __half2float(load_half_b2(b));
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q = load_u32_b2(b + 2 + 4 * i);
      const int v0 = static_cast<int>(q & 0x0F0F0F0Fu);
      const int v1 = static_cast<int>((q >> 4) & 0x0F0F0F0Fu);
      s0 = __dp4a(v0, load_q8_word(x0, i), s0);
      s0 = __dp4a(v1, load_q8_word(x0, i + 4), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          s1 = __dp4a(v0, load_q8_word(x1, i), s1);
          s1 = __dp4a(v1, load_q8_word(x1, i + 4), s1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          s2 = __dp4a(v0, load_q8_word(x2, i), s2);
          s2 = __dp4a(v1, load_q8_word(x2, i + 4), s2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          s3 = __dp4a(v0, load_q8_word(x3, i), s3);
          s3 = __dp4a(v1, load_q8_word(x3, i + 4), s3);
        }
      }
    }

    const float2 ds0 = __half22float2(__ldg(&x0->ds));
    acc0 += d * (static_cast<float>(s0) * ds0.x - 8.0f * ds0.y);
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        const float2 ds1 = __half22float2(__ldg(&x1->ds));
        acc1 += d * (static_cast<float>(s1) * ds1.x - 8.0f * ds1.y);
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        const float2 ds2 = __half22float2(__ldg(&x2->ds));
        acc2 += d * (static_cast<float>(s2) * ds2.x - 8.0f * ds2.y);
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        const float2 ds3 = __half22float2(__ldg(&x3->ds));
        acc3 += d * (static_cast<float>(s3) * ds3.x - 8.0f * ds3.y);
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float d = __half2float(load_half_b2(blk));
    const uint8_t qb = __ldg(blk + 2 + (lane & 15));
    const int q = static_cast<int>((lane < 16) ? (qb & 0x0Fu) : (qb >> 4));
    out_fp16[lane] = __float2half_rn(d * static_cast<float>(q - 8));
  }
};

// ============================================================================
// 2. Q8_0 (id=8): 32 elems, 34 B [half d, int8 qs[32]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q8_0> {
  static constexpr int kBlockElems = 32;
  static constexpr int kBlockBytes = 34;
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
    const float d = __half2float(load_half_b2(b));
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = static_cast<int>(load_u32_b2(b + 2 + 4 * i));
      s0 = __dp4a(v, load_q8_word(x0, i), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) s1 = __dp4a(v, load_q8_word(x1, i), s1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) s2 = __dp4a(v, load_q8_word(x2, i), s2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) s3 = __dp4a(v, load_q8_word(x3, i), s3);
      }
    }

    acc0 += d * __low2float(__ldg(&x0->ds)) * static_cast<float>(s0);
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        acc1 += d * __low2float(__ldg(&x1->ds)) * static_cast<float>(s1);
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        acc2 += d * __low2float(__ldg(&x2->ds)) * static_cast<float>(s2);
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        acc3 += d * __low2float(__ldg(&x3->ds)) * static_cast<float>(s3);
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float d = __half2float(load_half_b2(blk));
    const int q = static_cast<int>(static_cast<int8_t>(__ldg(blk + 2 + lane)));
    out_fp16[lane] = __float2half_rn(d * static_cast<float>(q));
  }
};

// ============================================================================
// 3. Q2_K (id=10): 256 elems, 84 B [scales[16], qs[64], half2 dm]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q2_K> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 84;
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
    const uint8_t* q_ptr = b + 16 + 32 * (sub >> 2);
    const int shift = 2 * (sub & 3);
    const uint8_t sc0_b = __ldg(b + 2 * sub + 0);
    const uint8_t sc1_b = __ldg(b + 2 * sub + 1);
    const int sc0 = static_cast<int>(sc0_b & 0x0Fu);
    const int mn0 = static_cast<int>(sc0_b >> 4);
    const int sc1 = static_cast<int>(sc1_b & 0x0Fu);
    const int mn1 = static_cast<int>(sc1_b >> 4);

    int d0_0 = 0, m0_0 = 0, d0_1 = 0, m0_1 = 0;
    int d0_2 = 0, m0_2 = 0, d0_3 = 0, m0_3 = 0;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int vi =
          static_cast<int>((load_u32_b4(q_ptr + 4 * i) >> shift) & 0x03030303u);
      const int u0 = load_q8_word(x0, i);
      d0_0 = __dp4a(vi, u0, d0_0);
      m0_0 = __dp4a(0x01010101, u0, m0_0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          const int u1 = load_q8_word(x1, i);
          d0_1 = __dp4a(vi, u1, d0_1);
          m0_1 = __dp4a(0x01010101, u1, m0_1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          const int u2 = load_q8_word(x2, i);
          d0_2 = __dp4a(vi, u2, d0_2);
          m0_2 = __dp4a(0x01010101, u2, m0_2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          const int u3 = load_q8_word(x3, i);
          d0_3 = __dp4a(vi, u3, d0_3);
          m0_3 = __dp4a(0x01010101, u3, m0_3);
        }
      }
    }

    int sd0 = d0_0 * sc0, sm0 = m0_0 * mn0;
    int sd1 = d0_1 * sc0, sm1 = m0_1 * mn0;
    int sd2 = d0_2 * sc0, sm2 = m0_2 * mn0;
    int sd3 = d0_3 * sc0, sm3 = m0_3 * mn0;

    d0_0 = 0;
    m0_0 = 0;
    d0_1 = 0;
    m0_1 = 0;
    d0_2 = 0;
    m0_2 = 0;
    d0_3 = 0;
    m0_3 = 0;

#pragma unroll
    for (int i = 4; i < 8; ++i) {
      const int vi =
          static_cast<int>((load_u32_b4(q_ptr + 4 * i) >> shift) & 0x03030303u);
      const int u0 = load_q8_word(x0, i);
      d0_0 = __dp4a(vi, u0, d0_0);
      m0_0 = __dp4a(0x01010101, u0, m0_0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) {
          const int u1 = load_q8_word(x1, i);
          d0_1 = __dp4a(vi, u1, d0_1);
          m0_1 = __dp4a(0x01010101, u1, m0_1);
        }
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) {
          const int u2 = load_q8_word(x2, i);
          d0_2 = __dp4a(vi, u2, d0_2);
          m0_2 = __dp4a(0x01010101, u2, m0_2);
        }
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) {
          const int u3 = load_q8_word(x3, i);
          d0_3 = __dp4a(vi, u3, d0_3);
          m0_3 = __dp4a(0x01010101, u3, m0_3);
        }
      }
    }

    sd0 += d0_0 * sc1;
    sm0 += m0_0 * mn1;
    const float2 dmf = __half22float2(load_half2_b4(b + 80));
    acc0 += __low2float(__ldg(&x0->ds)) *
            (dmf.x * static_cast<float>(sd0) - dmf.y * static_cast<float>(sm0));
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        sd1 += d0_1 * sc1;
        sm1 += m0_1 * mn1;
        acc1 += __low2float(__ldg(&x1->ds)) *
                (dmf.x * static_cast<float>(sd1) -
                 dmf.y * static_cast<float>(sm1));
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        sd2 += d0_2 * sc1;
        sm2 += m0_2 * mn1;
        acc2 += __low2float(__ldg(&x2->ds)) *
                (dmf.x * static_cast<float>(sd2) -
                 dmf.y * static_cast<float>(sm2));
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        sd3 += d0_3 * sc1;
        sm3 += m0_3 * mn1;
        acc3 += __low2float(__ldg(&x3->ds)) *
                (dmf.x * static_cast<float>(sd3) -
                 dmf.y * static_cast<float>(sm3));
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float2 dmf = __half22float2(load_half2_b4(blk + 80));
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int is = 8 * n + (lane >> 4);
      const uint8_t q = __ldg(blk + 16 + 32 * n + lane);
      const uint8_t s0 = __ldg(blk + is + 0);
      const uint8_t s2 = __ldg(blk + is + 2);
      const uint8_t s4 = __ldg(blk + is + 4);
      const uint8_t s6 = __ldg(blk + is + 6);
      half* y = out_fp16 + 128 * n + lane;
      y[0] = __float2half_rn(dmf.x * static_cast<float>(s0 & 0x0Fu) *
                                 static_cast<float>((q >> 0) & 3u) -
                             dmf.y * static_cast<float>(s0 >> 4));
      y[32] = __float2half_rn(dmf.x * static_cast<float>(s2 & 0x0Fu) *
                                  static_cast<float>((q >> 2) & 3u) -
                              dmf.y * static_cast<float>(s2 >> 4));
      y[64] = __float2half_rn(dmf.x * static_cast<float>(s4 & 0x0Fu) *
                                  static_cast<float>((q >> 4) & 3u) -
                              dmf.y * static_cast<float>(s4 >> 4));
      y[96] = __float2half_rn(dmf.x * static_cast<float>(s6 & 0x0Fu) *
                                  static_cast<float>((q >> 6) & 3u) -
                              dmf.y * static_cast<float>(s6 >> 4));
    }
  }
};

// ============================================================================
// 4. Q3_K (id=11): 256 elems, 110 B [hmask[32], qs[64], scales[12], half d]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q3_K> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 110;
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
    const uint8_t* q_ptr = b + 32 + 32 * (sub >> 2);
    const int shift = 2 * (sub & 3);
    const int sc0 = unpack_q3_scale(b + 96, 2 * sub + 0);
    const int sc1 = unpack_q3_scale(b + 96, 2 * sub + 1);

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t vl = (load_u32_b2(q_ptr + 4 * i) >> shift) & 0x03030303u;
      const uint32_t hm = ((~load_u32_b2(b + 4 * i)) >> sub) & 0x01010101u;
      const int vi = static_cast<int>(__vsubss4(vl, hm << 2));
      d0 = __dp4a(vi, load_q8_word(x0, i), d0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) d1 = __dp4a(vi, load_q8_word(x1, i), d1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) d2 = __dp4a(vi, load_q8_word(x2, i), d2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) d3 = __dp4a(vi, load_q8_word(x3, i), d3);
      }
    }

    int tot0 = d0 * sc0;
    int tot1 = d1 * sc0;
    int tot2 = d2 * sc0;
    int tot3 = d3 * sc0;
    d0 = 0;
    d1 = 0;
    d2 = 0;
    d3 = 0;

#pragma unroll
    for (int i = 4; i < 8; ++i) {
      const uint32_t vl = (load_u32_b2(q_ptr + 4 * i) >> shift) & 0x03030303u;
      const uint32_t hm = ((~load_u32_b2(b + 4 * i)) >> sub) & 0x01010101u;
      const int vi = static_cast<int>(__vsubss4(vl, hm << 2));
      d0 = __dp4a(vi, load_q8_word(x0, i), d0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) d1 = __dp4a(vi, load_q8_word(x1, i), d1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) d2 = __dp4a(vi, load_q8_word(x2, i), d2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) d3 = __dp4a(vi, load_q8_word(x3, i), d3);
      }
    }

    const float d = __half2float(load_half_b2(b + 108));
    acc0 += d * __low2float(__ldg(&x0->ds)) * static_cast<float>(tot0 + d0 * sc1);
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        acc1 += d * __low2float(__ldg(&x1->ds)) *
                static_cast<float>(tot1 + d1 * sc1);
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        acc2 += d * __low2float(__ldg(&x2->ds)) *
                static_cast<float>(tot2 + d2 * sc1);
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        acc3 += d * __low2float(__ldg(&x3->ds)) *
                static_cast<float>(tot3 + d3 * sc1);
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float d = __half2float(load_half_b2(blk + 108));
    const uint8_t* scales = blk + 96;
    const uint8_t hm = __ldg(blk + lane);
    const int hi_half = lane >> 4;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const uint8_t q = __ldg(blk + 32 + 32 * n + lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sub = 4 * n + j;
        const int sc = unpack_q3_scale(scales, 2 * sub + hi_half);
        const int qv = static_cast<int>((q >> (2 * j)) & 3u) -
                       ((hm & (1u << sub)) ? 0 : 4);
        out_fp16[32 * sub + lane] =
            __float2half_rn(d * static_cast<float>(sc * qv));
      }
    }
  }
};

// ============================================================================
// 5. Q4_K (id=12): 256 elems, 144 B [half2 dm, scales[12], qs[128]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q4_K> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 144;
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
    const uint8_t* q_ptr = b + 16 + 32 * (sub >> 1);
    const int shift = 4 * (sub & 1);
    int sc = 0, mn = 0;
    unpack_k4_scale_min(sub, b + 4, sc, mn);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int vi =
          static_cast<int>((load_u32_b4(q_ptr + 4 * i) >> shift) & 0x0F0F0F0Fu);
      s0 = __dp4a(vi, load_q8_word(x0, i), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) s1 = __dp4a(vi, load_q8_word(x1, i), s1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) s2 = __dp4a(vi, load_q8_word(x2, i), s2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) s3 = __dp4a(vi, load_q8_word(x3, i), s3);
      }
    }

    const float2 dmf = __half22float2(load_half2_b4(b));
    const float fsc = dmf.x * static_cast<float>(sc);
    const float fmn = dmf.y * static_cast<float>(mn);
    const float2 ds0 = __half22float2(__ldg(&x0->ds));
    acc0 += fsc * ds0.x * static_cast<float>(s0) - fmn * ds0.y;
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        const float2 ds1 = __half22float2(__ldg(&x1->ds));
        acc1 += fsc * ds1.x * static_cast<float>(s1) - fmn * ds1.y;
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        const float2 ds2 = __half22float2(__ldg(&x2->ds));
        acc2 += fsc * ds2.x * static_cast<float>(s2) - fmn * ds2.y;
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        const float2 ds3 = __half22float2(__ldg(&x3->ds));
        acc3 += fsc * ds3.x * static_cast<float>(s3) - fmn * ds3.y;
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float2 dmf = __half22float2(load_half2_b4(blk));
    const uint8_t* scales = blk + 4;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      int sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      unpack_k4_scale_min(2 * il + 0, scales, sc1, m1);
      unpack_k4_scale_min(2 * il + 1, scales, sc2, m2);
      const float d1 = dmf.x * static_cast<float>(sc1);
      const float b1 = dmf.y * static_cast<float>(m1);
      const float d2 = dmf.x * static_cast<float>(sc2);
      const float b2 = dmf.y * static_cast<float>(m2);
      const uint8_t q = __ldg(blk + 16 + 32 * il + lane);
      out_fp16[64 * il + lane + 0] =
          __float2half_rn(d1 * static_cast<float>(q & 0x0Fu) - b1);
      out_fp16[64 * il + lane + 32] =
          __float2half_rn(d2 * static_cast<float>(q >> 4) - b2);
    }
  }
};

// ============================================================================
// 6. Q5_K (id=13): 256 elems, 176 B [half2 dm, scales[12], qh[32], qs[128]]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q5_K> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 176;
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
    const uint8_t* qh_ptr = b + 16;
    const uint8_t* qs_ptr = b + 48 + 32 * (sub >> 1);
    const int shift = 4 * (sub & 1);
    int sc = 0, mn = 0;
    unpack_k4_scale_min(sub, b + 4, sc, mn);

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t vl = (load_u32_b4(qs_ptr + 4 * i) >> shift) & 0x0F0F0F0Fu;
      const uint32_t vh = ((load_u32_b4(qh_ptr + 4 * i) >> sub) & 0x01010101u)
                          << 4;
      const int vi = static_cast<int>(vl | vh);
      s0 = __dp4a(vi, load_q8_word(x0, i), s0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) s1 = __dp4a(vi, load_q8_word(x1, i), s1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) s2 = __dp4a(vi, load_q8_word(x2, i), s2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) s3 = __dp4a(vi, load_q8_word(x3, i), s3);
      }
    }

    const float2 dmf = __half22float2(load_half2_b4(b));
    const float fsc = dmf.x * static_cast<float>(sc);
    const float fmn = dmf.y * static_cast<float>(mn);
    const float2 ds0 = __half22float2(__ldg(&x0->ds));
    acc0 += fsc * ds0.x * static_cast<float>(s0) - fmn * ds0.y;
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        const float2 ds1 = __half22float2(__ldg(&x1->ds));
        acc1 += fsc * ds1.x * static_cast<float>(s1) - fmn * ds1.y;
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        const float2 ds2 = __half22float2(__ldg(&x2->ds));
        acc2 += fsc * ds2.x * static_cast<float>(s2) - fmn * ds2.y;
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        const float2 ds3 = __half22float2(__ldg(&x3->ds));
        acc3 += fsc * ds3.x * static_cast<float>(s3) - fmn * ds3.y;
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float2 dmf = __half22float2(load_half2_b4(blk));
    const uint8_t* scales = blk + 4;
    const uint8_t qh_b = __ldg(blk + 16 + lane);
#pragma unroll
    for (int il = 0; il < 4; ++il) {
      int sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      unpack_k4_scale_min(2 * il + 0, scales, sc1, m1);
      unpack_k4_scale_min(2 * il + 1, scales, sc2, m2);
      const float d1 = dmf.x * static_cast<float>(sc1);
      const float b1 = dmf.y * static_cast<float>(m1);
      const float d2 = dmf.x * static_cast<float>(sc2);
      const float b2 = dmf.y * static_cast<float>(m2);
      const uint8_t q = __ldg(blk + 48 + 32 * il + lane);
      const int h1 = (qh_b & (1u << (2 * il + 0))) ? 16 : 0;
      const int h2 = (qh_b & (1u << (2 * il + 1))) ? 16 : 0;
      out_fp16[64 * il + lane + 0] =
          __float2half_rn(d1 * static_cast<float>((q & 0x0Fu) + h1) - b1);
      out_fp16[64 * il + lane + 32] =
          __float2half_rn(d2 * static_cast<float>((q >> 4) + h2) - b2);
    }
  }
};

// ============================================================================
// 7. Q6_K (id=14): 256 elems, 210 B [ql[128], qh[64], int8 scales[16], half d]
// ============================================================================

template <>
struct GgufFormat<ONECAT_GGML_Q6_K> {
  static constexpr int kBlockElems = 256;
  static constexpr int kBlockBytes = 210;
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
    const int ip = sub >> 2;
    const int qtr = sub & 3;
    const uint8_t* ql_ptr = b + 64 * ip + 32 * (qtr & 1);
    const int ql_shift = 4 * (qtr >> 1);
    const uint8_t* qh_ptr = b + 128 + 32 * ip;
    const int qh_shift = 2 * qtr;
    const int sc0 =
        static_cast<int>(static_cast<int8_t>(__ldg(b + 192 + 2 * sub + 0)));
    const int sc1 =
        static_cast<int>(static_cast<int8_t>(__ldg(b + 192 + 2 * sub + 1)));

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t vl =
          (load_u32_b2(ql_ptr + 4 * i) >> ql_shift) & 0x0F0F0F0Fu;
      const uint32_t vh =
          ((load_u32_b2(qh_ptr + 4 * i) >> qh_shift) & 0x03030303u) << 4;
      const int vi = static_cast<int>(__vsubss4(vl | vh, 0x20202020u));
      d0 = __dp4a(vi, load_q8_word(x0, i), d0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) d1 = __dp4a(vi, load_q8_word(x1, i), d1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) d2 = __dp4a(vi, load_q8_word(x2, i), d2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) d3 = __dp4a(vi, load_q8_word(x3, i), d3);
      }
    }

    int tot0 = d0 * sc0;
    int tot1 = d1 * sc0;
    int tot2 = d2 * sc0;
    int tot3 = d3 * sc0;
    d0 = 0;
    d1 = 0;
    d2 = 0;
    d3 = 0;

#pragma unroll
    for (int i = 4; i < 8; ++i) {
      const uint32_t vl =
          (load_u32_b2(ql_ptr + 4 * i) >> ql_shift) & 0x0F0F0F0Fu;
      const uint32_t vh =
          ((load_u32_b2(qh_ptr + 4 * i) >> qh_shift) & 0x03030303u) << 4;
      const int vi = static_cast<int>(__vsubss4(vl | vh, 0x20202020u));
      d0 = __dp4a(vi, load_q8_word(x0, i), d0);
      if constexpr (kMaxM >= 2) {
        if (x1 != nullptr) d1 = __dp4a(vi, load_q8_word(x1, i), d1);
      }
      if constexpr (kMaxM >= 3) {
        if (x2 != nullptr) d2 = __dp4a(vi, load_q8_word(x2, i), d2);
      }
      if constexpr (kMaxM >= 4) {
        if (x3 != nullptr) d3 = __dp4a(vi, load_q8_word(x3, i), d3);
      }
    }

    const float d = __half2float(load_half_b2(b + 208));
    acc0 += d * __low2float(__ldg(&x0->ds)) * static_cast<float>(tot0 + d0 * sc1);
    if constexpr (kMaxM >= 2) {
      if (x1 != nullptr) {
        acc1 += d * __low2float(__ldg(&x1->ds)) *
                static_cast<float>(tot1 + d1 * sc1);
      }
    }
    if constexpr (kMaxM >= 3) {
      if (x2 != nullptr) {
        acc2 += d * __low2float(__ldg(&x2->ds)) *
                static_cast<float>(tot2 + d2 * sc1);
      }
    }
    if constexpr (kMaxM >= 4) {
      if (x3 != nullptr) {
        acc3 += d * __low2float(__ldg(&x3->ds)) *
                static_cast<float>(tot3 + d3 * sc1);
      }
    }
  }

  static __device__ __forceinline__ void dequant_block_warp(
      const uint8_t* __restrict__ blk, half* __restrict__ out_fp16, int lane) {
    const float d = __half2float(load_half_b2(blk + 208));
#pragma unroll
    for (int ip = 0; ip < 2; ++ip) {
      const int is = 8 * ip + (lane >> 4);
      const uint8_t ql0 = __ldg(blk + 64 * ip + lane);
      const uint8_t ql32 = __ldg(blk + 64 * ip + 32 + lane);
      const uint8_t qh = __ldg(blk + 128 + 32 * ip + lane);
      const int sc0 =
          static_cast<int>(static_cast<int8_t>(__ldg(blk + 192 + is + 0)));
      const int sc2 =
          static_cast<int>(static_cast<int8_t>(__ldg(blk + 192 + is + 2)));
      const int sc4 =
          static_cast<int>(static_cast<int8_t>(__ldg(blk + 192 + is + 4)));
      const int sc6 =
          static_cast<int>(static_cast<int8_t>(__ldg(blk + 192 + is + 6)));
      const int q0 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
      const int q1 = static_cast<int>((ql32 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql32 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
      half* y = out_fp16 + 128 * ip + lane;
      y[0] = __float2half_rn(d * static_cast<float>(sc0 * q0));
      y[32] = __float2half_rn(d * static_cast<float>(sc2 * q1));
      y[64] = __float2half_rn(d * static_cast<float>(sc4 * q2));
      y[96] = __float2half_rn(d * static_cast<float>(sc6 * q3));
    }
  }
};

}  // namespace gguf
}  // namespace sm70
}  // namespace onecat
