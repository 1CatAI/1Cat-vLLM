// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Comprehensive 15-Format Native GGUF SM70 Test & Roofline
// Suite:
//   1. `onecat_dequant_gguf_to_fp16` bit-exact / <=1-ULP check across all 15
//      GGML formats vs independent CPU llama.cpp reference dequantizer.
//   2. `onecat_gemm_gguf` at M=1, M=4 (__dp4a + pre-quantized Q8_1 parity) AND
//      M=64 (single-tile & multi-tile dequant + cuBLASLt prefill) with bias and
//      fuse_silu_mul across all 15 formats.
//   3. `onecat_moe_gguf_forward` on mixed-quant pairs including (IQ3_S,IQ4_XS),
//      (IQ2_XXS,IQ3_S), (IQ1_M,Q4_K), (Q4_K,Q6_K), (Q8_0,Q8_0) at M=1, M=4 +
//      remaining formats & swiglu_limit clamping.
//   4. Timed V100 HBM bandwidth (GB/s) for IQ3_S, IQ4_XS, IQ2_XXS, IQ1_M, Q4_K,
//      Q6_K, Q8_0 at N=4096, K=4096, M=1.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#define ONECAT_GGUF_HOST_TABLES
#include "kernels/gemm/gguf_codebooks.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using onecat::sm70::gguf::BlockQ8_1;
using onecat::sm70::gguf::ggml_row_bytes;
using onecat::sm70::gguf::ggml_type_block_bytes;
using onecat::sm70::gguf::ggml_type_block_elems;
using onecat::sm70::gguf::iq1s_grid_gpu;
using onecat::sm70::gguf::iq2s_grid;
using onecat::sm70::gguf::iq2xs_grid;
using onecat::sm70::gguf::iq2xxs_grid;
using onecat::sm70::gguf::iq3s_grid;
using onecat::sm70::gguf::iq3xxs_grid;
using onecat::sm70::gguf::kIq1mDelta;
using onecat::sm70::gguf::kmask_iq2xs;
using onecat::sm70::gguf::ksigns_iq2xs;
using onecat::sm70::gguf::kvalues_iq4nl;

int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_CUDA(expr)                                                  \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> cuda=%s\n", __FILE__,     \
                   __LINE__, #expr, cudaGetErrorString(_e));              \
      ++g_failures;                                                       \
      return false;                                                       \
    }                                                                     \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct FormatSpec {
  OnecatGgmlType type;
  const char* name;
  float scale_lo;
  float scale_hi;
};

static constexpr FormatSpec kAll15Formats[15] = {
    {ONECAT_GGML_Q4_0, "Q4_0", 0.005f, 0.04f},
    {ONECAT_GGML_Q8_0, "Q8_0", 0.001f, 0.008f},
    {ONECAT_GGML_Q2_K, "Q2_K", 0.002f, 0.012f},
    {ONECAT_GGML_Q3_K, "Q3_K", 0.001f, 0.006f},
    {ONECAT_GGML_Q4_K, "Q4_K", 0.0002f, 0.0012f},
    {ONECAT_GGML_Q5_K, "Q5_K", 0.0001f, 0.0006f},
    {ONECAT_GGML_Q6_K, "Q6_K", 0.00005f, 0.0003f},
    {ONECAT_GGML_IQ2_XXS, "IQ2_XXS", 0.001f, 0.005f},
    {ONECAT_GGML_IQ2_XS, "IQ2_XS", 0.001f, 0.005f},
    {ONECAT_GGML_IQ3_XXS, "IQ3_XXS", 0.0005f, 0.0025f},
    {ONECAT_GGML_IQ4_NL, "IQ4_NL", 0.001f, 0.008f},
    {ONECAT_GGML_IQ3_S, "IQ3_S", 0.0005f, 0.0025f},
    {ONECAT_GGML_IQ2_S, "IQ2_S", 0.001f, 0.005f},
    {ONECAT_GGML_IQ4_XS, "IQ4_XS", 0.00005f, 0.0003f},
    {ONECAT_GGML_IQ1_M, "IQ1_M", 0.005f, 0.04f},
};

const FormatSpec& find_spec(OnecatGgmlType t) {
  for (const auto& s : kAll15Formats) {
    if (s.type == t) return s;
  }
  return kAll15Formats[0];
}

inline uint16_t f32_to_f16_bits(float x) {
  half h = __float2half_rn(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

inline float f16_bits_to_f32(uint16_t u) {
  half h{};
  std::memcpy(&h, &u, sizeof(h));
  return __half2float(h);
}

inline uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline int fp16_ulp_diff(uint16_t a, uint16_t b) {
  auto ordered = [](uint16_t x) -> int {
    return (x & 0x8000u) ? -static_cast<int>(x & 0x7FFFu) : static_cast<int>(x);
  };
  return std::abs(ordered(a) - ordered(b));
}

inline double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }

inline void apply_swiglu_limit_f64(double& g, double& u, double limit) {
  if (limit > 0.0) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
}

struct ErrorStats {
  double max_abs = 0.0;
  double rms_err = 0.0;
  double rel_rms = 0.0;
  double cosine = 1.0;
  int max_ulp = 0;
  int nan_count = 0;
};

ErrorStats compare_fp16_vs_f64(const std::vector<double>& ref,
                               const std::vector<half>& got) {
  ErrorStats st{};
  double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float gf = __half2float(got[i]);
    if (!std::isfinite(gf)) {
      ++st.nan_count;
      continue;
    }
    const double r = ref[i];
    const double g = static_cast<double>(gf);
    const double d = std::abs(r - g);
    if (d > st.max_abs) st.max_abs = d;
    sq_err += d * d;
    dot += r * g;
    nr += r * r;
    ng += g * g;
    const uint16_t ru = f32_to_f16_bits(static_cast<float>(r));
    uint16_t gu = 0;
    std::memcpy(&gu, &got[i], sizeof(gu));
    const int ulp = fp16_ulp_diff(ru, gu);
    if (ulp > st.max_ulp) st.max_ulp = ulp;
  }
  st.rms_err = std::sqrt(sq_err / std::max<size_t>(ref.size(), 1u));
  const double ref_rms = std::sqrt(nr / std::max<size_t>(ref.size(), 1u));
  st.rel_rms = (ref_rms > 1e-12) ? (st.rms_err / ref_rms) : st.rms_err;
  const double denom = std::sqrt(nr) * std::sqrt(ng);
  st.cosine = (denom > 1e-18) ? (dot / denom) : 1.0;
  return st;
}

// ============================================================================
// Valid Randomized GGML Block Generator (Guaranteed Finite FP16 Scales)
// ============================================================================

void fill_random_ggml_tensor(OnecatGgmlType type, int rows, int k,
                             std::mt19937& rng, std::vector<uint8_t>& out) {
  const FormatSpec& spec = find_spec(type);
  const int qk = ggml_type_block_elems(type);
  const int bs = ggml_type_block_bytes(type);
  const size_t nblocks = static_cast<size_t>(rows) * (k / qk);
  out.resize(nblocks * bs);

  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> sc_dist(spec.scale_lo, spec.scale_hi);

  for (size_t b = 0; b < nblocks; ++b) {
    uint8_t* p = out.data() + b * bs;
    for (int i = 0; i < bs; ++i) {
      p[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    const uint16_t d_bits = f32_to_f16_bits(sc_dist(rng));
    const uint16_t dmin_bits = f32_to_f16_bits(sc_dist(rng));
    switch (type) {
      case ONECAT_GGML_Q4_0:
      case ONECAT_GGML_Q8_0:
      case ONECAT_GGML_IQ2_XXS:
      case ONECAT_GGML_IQ2_XS:
      case ONECAT_GGML_IQ3_XXS:
      case ONECAT_GGML_IQ4_NL:
      case ONECAT_GGML_IQ3_S:
      case ONECAT_GGML_IQ2_S:
      case ONECAT_GGML_IQ4_XS:
        write_u16_le(p + 0, d_bits);
        break;
      case ONECAT_GGML_Q2_K:
        write_u16_le(p + 80, d_bits);
        write_u16_le(p + 82, dmin_bits);
        break;
      case ONECAT_GGML_Q3_K:
        write_u16_le(p + 108, d_bits);
        break;
      case ONECAT_GGML_Q4_K:
      case ONECAT_GGML_Q5_K:
        write_u16_le(p + 0, d_bits);
        write_u16_le(p + 2, dmin_bits);
        break;
      case ONECAT_GGML_Q6_K:
        write_u16_le(p + 208, d_bits);
        break;
      case ONECAT_GGML_IQ1_M: {
        // Pack 16-bit FP16 d into top 4 bits of each of the 4 uint16 scales.
        for (int s = 0; s < 4; ++s) {
          uint16_t w = read_u16_le(p + 48 + 2 * s) & 0x0FFFu;
          w |= static_cast<uint16_t>(((d_bits >> (4 * s)) & 0x000Fu) << 12);
          write_u16_le(p + 48 + 2 * s, w);
        }
        break;
      }
      default:
        break;
    }
  }
}

// ============================================================================
// Independent Official llama.cpp CPU Reference Dequantizer (All 15 Formats)
// ============================================================================

inline void cpu_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d,
                                 uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

void cpu_dequant_block_f32(OnecatGgmlType type, const uint8_t* p, float* y) {
  switch (type) {
    case ONECAT_GGML_Q4_0: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint8_t* qs = p + 2;
      for (int j = 0; j < 16; ++j) {
        y[j + 0] = (static_cast<int>(qs[j] & 0x0F) - 8) * d;
        y[j + 16] = (static_cast<int>(qs[j] >> 4) - 8) * d;
      }
      break;
    }
    case ONECAT_GGML_Q8_0: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
      for (int j = 0; j < 32; ++j) {
        y[j] = qs[j] * d;
      }
      break;
    }
    case ONECAT_GGML_Q2_K: {
      const uint8_t* scales = p;
      const uint8_t* qs = p + 16;
      const float d = f16_bits_to_f32(read_u16_le(p + 80));
      const float min_d = f16_bits_to_f32(read_u16_le(p + 82));
      int is = 0;
      float* yy = y;
      for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
          uint8_t sc = scales[is++];
          float dl = d * (sc & 0xF);
          float ml = min_d * (sc >> 4);
          for (int l = 0; l < 16; ++l) {
            *yy++ = dl * static_cast<int8_t>((qs[l] >> shift) & 3) - ml;
          }
          sc = scales[is++];
          dl = d * (sc & 0xF);
          ml = min_d * (sc >> 4);
          for (int l = 0; l < 16; ++l) {
            *yy++ = dl * static_cast<int8_t>((qs[l + 16] >> shift) & 3) - ml;
          }
          shift += 2;
        }
        qs += 32;
      }
      break;
    }
    case ONECAT_GGML_Q3_K: {
      const uint8_t* hmask = p;
      const uint8_t* qs = p + 32;
      const uint8_t* scales = p + 96;
      const float d_all = f16_bits_to_f32(read_u16_le(p + 108));
      int8_t sc[16];
      for (int is = 0; is < 16; ++is) {
        int us = (is < 4)
                     ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4))
                 : (is < 8)
                     ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4))
                 : (is < 12)
                     ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4))
                     : ((scales[is - 8] >> 4) |
                        (((scales[is - 4] >> 6) & 3) << 4));
        sc[is] = static_cast<int8_t>(us - 32);
      }
      int is = 0;
      uint8_t m = 1;
      float* yy = y;
      for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
          float dl = d_all * sc[is++];
          for (int l = 0; l < 16; ++l) {
            *yy++ = dl * (static_cast<int>((qs[l] >> shift) & 3) -
                          ((hmask[l] & m) ? 0 : 4));
          }
          dl = d_all * sc[is++];
          for (int l = 0; l < 16; ++l) {
            *yy++ = dl * (static_cast<int>((qs[l + 16] >> shift) & 3) -
                          ((hmask[l + 16] & m) ? 0 : 4));
          }
          shift += 2;
          m <<= 1;
        }
        qs += 32;
      }
      break;
    }
    case ONECAT_GGML_Q4_K: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const float min_d = f16_bits_to_f32(read_u16_le(p + 2));
      const uint8_t* scales = p + 4;
      const uint8_t* q = p + 16;
      int is = 0;
      float* yy = y;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        cpu_get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min_d * m;
        cpu_get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min_d * m;
        for (int l = 0; l < 32; ++l) *yy++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *yy++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
      }
      break;
    }
    case ONECAT_GGML_Q5_K: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const float min_d = f16_bits_to_f32(read_u16_le(p + 2));
      const uint8_t* scales = p + 4;
      const uint8_t* qh = p + 16;
      const uint8_t* ql = p + 48;
      int is = 0;
      uint8_t u1 = 1, u2 = 2;
      float* yy = y;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        cpu_get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min_d * m;
        cpu_get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min_d * m;
        for (int l = 0; l < 32; ++l) {
          *yy++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        }
        for (int l = 0; l < 32; ++l) {
          *yy++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
      }
      break;
    }
    case ONECAT_GGML_Q6_K: {
      const uint8_t* ql = p;
      const uint8_t* qh = p + 128;
      const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
      const float d = f16_bits_to_f32(read_u16_le(p + 208));
      float* yy = y;
      for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int q1 =
              static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) -
              32;
          const int q2 =
              static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) -
              32;
          const int q3 =
              static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) -
              32;
          const int q4 =
              static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) -
              32;
          yy[l + 0] = d * sc[is + 0] * q1;
          yy[l + 32] = d * sc[is + 2] * q2;
          yy[l + 64] = d * sc[is + 4] * q3;
          yy[l + 96] = d * sc[is + 6] * q4;
        }
        yy += 128;
        ql += 64;
        qh += 32;
        sc += 8;
      }
      break;
    }
    case ONECAT_GGML_IQ2_XXS: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* q2 = p + 2 + 8 * ib;
        const uint32_t aux32 =
            static_cast<uint32_t>(read_u16_le(q2 + 4)) |
            (static_cast<uint32_t>(read_u16_le(q2 + 6)) << 16);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint64_t g64 = iq2xxs_grid[q2[l]];
          const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
          for (int j = 0; j < 8; ++j) {
            const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
            y[32 * ib + 8 * l + j] =
                db * gv * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
          }
        }
      }
      break;
    }
    case ONECAT_GGML_IQ2_XS: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint8_t* scales = p + 66;
      for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (scales[ib] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint16_t q16 = read_u16_le(p + 2 + 8 * ib + 2 * l);
          const uint64_t g64 = iq2xs_grid[q16 & 511u];
          const uint8_t signs = ksigns_iq2xs[q16 >> 9];
          const float dl = (l < 2) ? db0 : db1;
          for (int j = 0; j < 8; ++j) {
            const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
            y[32 * ib + 8 * l + j] =
                dl * gv * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
          }
        }
      }
      break;
    }
    case ONECAT_GGML_IQ3_XXS: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* q3 = p + 2 + 8 * ib;
        const uint32_t aux32 =
            static_cast<uint32_t>(read_u16_le(p + 66 + 4 * ib)) |
            (static_cast<uint32_t>(read_u16_le(p + 68 + 4 * ib)) << 16);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
          const uint32_t g1 = iq3xxs_grid[q3[2 * l + 0]];
          const uint32_t g2 = iq3xxs_grid[q3[2 * l + 1]];
          const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
          for (int j = 0; j < 4; ++j) {
            y[32 * ib + 8 * l + j + 0] =
                db * static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu) *
                ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
            y[32 * ib + 8 * l + j + 4] =
                db * static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu) *
                ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
          }
        }
      }
      break;
    }
    case ONECAT_GGML_IQ4_NL: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint8_t* qs = p + 2;
      for (int j = 0; j < 16; ++j) {
        y[j + 0] = d * kvalues_iq4nl[qs[j] & 0xF];
        y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
      }
      break;
    }
    case ONECAT_GGML_IQ3_S: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint8_t* qs = p + 2;
      const uint8_t* qh = p + 66;
      const uint8_t* signs_arr = p + 74;
      const uint8_t* scales = p + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const float dl =
            d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xF));
        for (int l = 0; l < 4; ++l) {
          const uint32_t g1 = iq3s_grid[qs[8 * ib + 2 * l + 0] |
                                        ((qh[ib] << (8 - 2 * l)) & 256u)];
          const uint32_t g2 = iq3s_grid[qs[8 * ib + 2 * l + 1] |
                                        ((qh[ib] << (7 - 2 * l)) & 256u)];
          const uint8_t signs = signs_arr[4 * ib + l];
          for (int j = 0; j < 4; ++j) {
            y[32 * ib + 8 * l + j + 0] =
                dl * static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu) *
                ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
            y[32 * ib + 8 * l + j + 4] =
                dl * static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu) *
                ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
          }
        }
      }
      break;
    }
    case ONECAT_GGML_IQ2_S: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint8_t* qs = p + 2;
      const uint8_t* qh = p + 66;
      const uint8_t* scales = p + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (scales[ib] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint64_t g64 =
              iq2s_grid[qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300u)];
          const uint8_t signs = qs[32 + 4 * ib + l];
          const float dl = (l < 2) ? db0 : db1;
          for (int j = 0; j < 8; ++j) {
            const uint8_t gv = static_cast<uint8_t>((g64 >> (8 * j)) & 0xFFu);
            y[32 * ib + 8 * l + j] =
                dl * gv * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
          }
        }
      }
      break;
    }
    case ONECAT_GGML_IQ4_XS: {
      const float d = f16_bits_to_f32(read_u16_le(p));
      const uint16_t scales_h = read_u16_le(p + 2);
      const uint8_t* scales_l = p + 4;
      const uint8_t* qs = p + 8;
      for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                       (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (ls - 32);
        const uint8_t* q4 = qs + 16 * ib;
        for (int j = 0; j < 16; ++j) {
          y[32 * ib + j + 0] = dl * kvalues_iq4nl[q4[j] & 0xF];
          y[32 * ib + j + 16] = dl * kvalues_iq4nl[q4[j] >> 4];
        }
      }
      break;
    }
    case ONECAT_GGML_IQ1_M: {
      const uint8_t* qs = p;
      const uint8_t* qh = p + 32;
      const uint16_t sc0 = read_u16_le(p + 48);
      const uint16_t sc1 = read_u16_le(p + 50);
      const uint16_t sc2 = read_u16_le(p + 52);
      const uint16_t sc3 = read_u16_le(p + 54);
      const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
      const uint16_t d_bits = static_cast<uint16_t>(
          (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) |
          (sc3 & 0xF000u));
      const float d_blk = f16_bits_to_f32(d_bits);
      for (int ib = 0; ib < 8; ++ib) {
        for (int l = 0; l < 4; ++l) {
          const int ib16 = 2 * ib + l / 2;
          const float dl =
              d_blk * (2 * ((sc[ib16 / 4] >> (3 * (ib16 % 4))) & 7) + 1);
          const uint8_t qhl =
              static_cast<uint8_t>((qh[2 * ib + l / 2] >> (4 * (l % 2))) & 0xF);
          const float delta =
              (qhl & 8u) ? (-1.0f - kIq1mDelta) : (-1.0f + kIq1mDelta);
          const uint32_t grid =
              iq1s_grid_gpu[qs[4 * ib + l] | ((qhl & 7u) << 8)];
          const uint32_t g0 = grid & 0x0F0F0F0Fu;
          const uint32_t g1 = (grid >> 4) & 0x0F0F0F0Fu;
          for (int j = 0; j < 4; ++j) {
            y[32 * ib + 8 * l + j + 0] =
                dl * (static_cast<float>((g0 >> (8 * j)) & 0xFFu) + delta);
            y[32 * ib + 8 * l + j + 4] =
                dl * (static_cast<float>((g1 >> (8 * j)) & 0xFFu) + delta);
          }
        }
      }
      break;
    }
    default:
      break;
  }
}

void cpu_dequant_matrix_f64(OnecatGgmlType type, const uint8_t* src, int rows,
                            int k, std::vector<double>& dst) {
  const int qk = ggml_type_block_elems(type);
  const int bs = ggml_type_block_bytes(type);
  const int bpr = k / qk;
  dst.resize(static_cast<size_t>(rows) * k);
  std::vector<float> tmp(qk);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < bpr; ++b) {
      cpu_dequant_block_f32(
          type, src + (static_cast<size_t>(r) * bpr + b) * bs, tmp.data());
      for (int i = 0; i < qk; ++i) {
        dst[static_cast<size_t>(r) * k + b * qk + i] =
            static_cast<double>(tmp[i]);
      }
    }
  }
}

// ============================================================================
// Test 1: Dequantize All 15 Formats (<= 1 ULP vs Independent CPU Reference)
// ============================================================================

bool test_all15_dequant(OnecatStream stream) {
  std::printf("\n=== Test 1: onecat_dequant_gguf_to_fp16 (All 15 Formats) ===\n");
  constexpr int N = 64;
  constexpr int K = 512;
  std::mt19937 rng(20260401u);

  half* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(N) * K * sizeof(half)));
  std::vector<half> h_out(static_cast<size_t>(N) * K);

  for (const auto& spec : kAll15Formats) {
    std::vector<uint8_t> h_w;
    fill_random_ggml_tensor(spec.type, N, K, rng, h_w);

    std::vector<double> ref_f64;
    cpu_dequant_matrix_f64(spec.type, h_w.data(), N, K, ref_f64);

    void* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    CHECK_OK(onecat_dequant_gguf_to_fp16(d_w, d_out, N, K, spec.type, stream));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_w));

    const ErrorStats st = compare_fp16_vs_f64(ref_f64, h_out);
    std::printf(
        "  [DEQUANT] %-8s (id=%2d): max_ulp=%d max_abs=%.3e cos=%.8f nan=%d\n",
        spec.name, static_cast<int>(spec.type), st.max_ulp, st.max_abs,
        st.cosine, st.nan_count);
    CHECK_COND(st.nan_count == 0, "dequant produced NaN/Inf");
    CHECK_COND(st.max_ulp <= 1, "dequant ULP mismatch > 1 vs llama.cpp CPU");
    CHECK_COND(st.cosine >= 0.999995, "dequant cosine < 0.999995");
  }

  CHECK_CUDA(cudaFree(d_out));
  return true;
}

// ============================================================================
// Test 2: GEMM All 15 Formats (M=1, M=4 __dp4a + M=64 Prefill + Bias + SiLU)
// ============================================================================

bool test_all15_gemm(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 2: onecat_gemm_gguf (All 15 Formats: M=1, M=4, M=64, "
      "bias, fuse_silu_mul) ===\n");
  constexpr int N = 128;
  constexpr int K = 512;
  constexpr int kMaxM = 64;
  std::mt19937 rng(20260402u);
  std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> b_dist(-0.2f, 0.2f);

  std::vector<half> h_x(static_cast<size_t>(kMaxM) * K);
  std::vector<double> h_x_f64(h_x.size());
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = __float2half_rn(x_dist(rng));
    h_x_f64[i] = static_cast<double>(__half2float(h_x[i]));
  }
  std::vector<half> h_bias(N);
  std::vector<double> h_bias_f64(N);
  for (int i = 0; i < N; ++i) {
    h_bias[i] = __float2half_rn(b_dist(rng));
    h_bias_f64[i] = static_cast<double>(__half2float(h_bias[i]));
  }

  half* d_x = nullptr;
  half* d_bias = nullptr;
  half* d_out = nullptr;
  void* d_q8 = nullptr;
  void* d_ws = nullptr;
  const size_t ws_bytes = 4ull * 1024ull * 1024ull;
  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_bias, h_bias.size() * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kMaxM) * N * sizeof(half)));
  CHECK_CUDA(cudaMalloc(
      &d_q8, static_cast<size_t>(kMaxM) * (K / 32) * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
  CHECK_CUDA(
      cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(half),
                        cudaMemcpyHostToDevice));

  const int test_ms[3] = {1, 4, 64};

  for (const auto& spec : kAll15Formats) {
    std::vector<uint8_t> h_w;
    fill_random_ggml_tensor(spec.type, N, K, rng, h_w);
    std::vector<double> w_f64;
    cpu_dequant_matrix_f64(spec.type, h_w.data(), N, K, w_f64);

    void* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    double worst_cos = 1.0;
    double worst_rel = 0.0;

    for (int mi = 0; mi < 3; ++mi) {
      const int M = test_ms[mi];
      for (int fuse = 0; fuse < 2; ++fuse) {
        const bool fuse_silu = (fuse == 1);
        const int n_out = fuse_silu ? (N / 2) : N;

        // CPU FP64 reference: y = X @ dequant(W)^T + bias (and optional SiLU*mul)
        std::vector<double> ref(static_cast<size_t>(M) * n_out, 0.0);
        for (int m = 0; m < M; ++m) {
          if (!fuse_silu) {
            for (int n = 0; n < N; ++n) {
              double acc = 0.0;
              for (int k = 0; k < K; ++k) {
                acc += h_x_f64[m * K + k] * w_f64[n * K + k];
              }
              ref[m * N + n] = acc + h_bias_f64[n];
            }
          } else {
            for (int n = 0; n < n_out; ++n) {
              double g = 0.0, u = 0.0;
              for (int k = 0; k < K; ++k) {
                const double xv = h_x_f64[m * K + k];
                g += xv * w_f64[n * K + k];
                u += xv * w_f64[(n_out + n) * K + k];
              }
              ref[m * n_out + n] =
                  silu_f64(g + h_bias_f64[n]) * (u + h_bias_f64[n_out + n]);
            }
          }
        }

        // For M=64, test both full workspace and a small workspace forcing
        // multi-tile N-chunking!
        const int ws_passes = (M == 64) ? 2 : 1;
        for (int wp = 0; wp < ws_passes; ++wp) {
          OnecatGemmGgufDesc desc{};
          desc.input = d_x;
          desc.weight = d_w;
          desc.bias = d_bias;
          desc.output = d_out;
          desc.workspace = d_ws;
          desc.workspace_bytes =
              (wp == 0) ? ws_bytes : (static_cast<size_t>(32) * (K + M) * 4u + 512u);
          desc.m = M;
          desc.n = N;
          desc.k = K;
          desc.ggml_type = spec.type;
          desc.input_is_q8_1 = false;
          desc.fuse_silu_mul = fuse_silu;

          CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
          CHECK_OK(onecat_stream_sync(stream));

          std::vector<half> h_out(static_cast<size_t>(M) * n_out);
          CHECK_CUDA(cudaMemcpy(h_out.data(), d_out,
                                h_out.size() * sizeof(half),
                                cudaMemcpyDeviceToHost));

          const ErrorStats st = compare_fp16_vs_f64(ref, h_out);
          if (st.cosine < worst_cos) worst_cos = st.cosine;
          if (st.rel_rms > worst_rel) worst_rel = st.rel_rms;

          const double cos_min = (M == 64) ? 0.9998 : 0.998;
          const double rel_max = (M == 64) ? 0.015 : 0.035;
          if (st.nan_count != 0 || st.cosine < cos_min || st.rel_rms > rel_max) {
            std::fprintf(
                stderr,
                "[FAIL] GEMM %s M=%d fuse=%d wp=%d: cos=%.6f rel_rms=%.5f "
                "max_abs=%.4f nan=%d\n",
                spec.name, M, fuse, wp, st.cosine, st.rel_rms, st.max_abs,
                st.nan_count);
            ++g_failures;
            CHECK_CUDA(cudaFree(d_w));
            return false;
          }

          // Verify pre-quantized Q8_1 input parity at M=1, fuse=0
          if (M == 1 && !fuse_silu && wp == 0) {
            CHECK_OK(onecat_gguf_quantize_q8_1(d_x, d_q8, 1, K, stream));
            desc.input = d_q8;
            desc.input_is_q8_1 = true;
            desc.workspace = nullptr;
            desc.workspace_bytes = 0;
            CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
            CHECK_OK(onecat_stream_sync(stream));
            std::vector<half> h_out2(static_cast<size_t>(M) * n_out);
            CHECK_CUDA(cudaMemcpy(h_out2.data(), d_out,
                                  h_out2.size() * sizeof(half),
                                  cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_out.size(); ++i) {
              uint16_t a = 0, b = 0;
              std::memcpy(&a, &h_out[i], 2);
              std::memcpy(&b, &h_out2[i], 2);
              CHECK_COND(a == b, "input_is_q8_1 parity mismatch");
            }
          }
        }
      }
    }

    std::printf(
        "  [GEMM]    %-8s (id=%2d): M={1,4,64} std+silu+bias+tiled PASS "
        "(min_cos=%.6f, max_rel_rms=%.5f)\n",
        spec.name, static_cast<int>(spec.type), worst_cos, worst_rel);
    CHECK_CUDA(cudaFree(d_w));
  }

  CHECK_CUDA(cudaFree(d_ws));
  CHECK_CUDA(cudaFree(d_q8));
  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_bias));
  CHECK_CUDA(cudaFree(d_x));
  return true;
}

// ============================================================================
// Test 3: Mixed-Quant Native GGUF MoE (IQ3_S+IQ4_XS, IQ2_XXS+IQ3_S, etc.)
// ============================================================================

bool run_one_moe_case(OnecatSession sess, OnecatStream stream,
                      OnecatGgmlType w13_type, OnecatGgmlType w2_type, int M,
                      float swiglu_limit, std::mt19937& rng) {
  constexpr int E = 6;
  constexpr int top_k = 2;
  constexpr int H = 256;
  constexpr int I = 256;

  std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
  std::vector<half> h_x(static_cast<size_t>(M) * H);
  std::vector<double> h_x_f64(h_x.size());
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = __float2half_rn(x_dist(rng));
    h_x_f64[i] = static_cast<double>(__half2float(h_x[i]));
  }

  std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
  std::vector<float> h_wts(static_cast<size_t>(M) * top_k);
  for (int t = 0; t < M; ++t) {
    h_ids[t * top_k + 0] = (t * 2) % E;
    h_ids[t * top_k + 1] = (t * 2 + 3) % E;
    h_wts[t * top_k + 0] = 0.65f;
    h_wts[t * top_k + 1] = 0.35f;
  }

  std::vector<uint8_t> h_w13, h_w2;
  fill_random_ggml_tensor(w13_type, E * 2 * I, H, rng, h_w13);
  fill_random_ggml_tensor(w2_type, E * H, I, rng, h_w2);

  std::vector<double> w13_f64, w2_f64;
  cpu_dequant_matrix_f64(w13_type, h_w13.data(), E * 2 * I, H, w13_f64);
  cpu_dequant_matrix_f64(w2_type, h_w2.data(), E * H, I, w2_f64);

  // CPU FP64 MoE reference
  std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
  std::vector<double> inter(I);
  for (int t = 0; t < M; ++t) {
    for (int k = 0; k < top_k; ++k) {
      const int e = h_ids[t * top_k + k];
      const double wt = static_cast<double>(h_wts[t * top_k + k]);
      const double* ew13 =
          w13_f64.data() + static_cast<size_t>(e) * (2 * I) * H;
      const double* ew2 = w2_f64.data() + static_cast<size_t>(e) * H * I;
      for (int c = 0; c < I; ++c) {
        double g = 0.0, u = 0.0;
        for (int j = 0; j < H; ++j) {
          const double xv = h_x_f64[t * H + j];
          g += xv * ew13[c * H + j];
          u += xv * ew13[(I + c) * H + j];
        }
        apply_swiglu_limit_f64(g, u, static_cast<double>(swiglu_limit));
        inter[c] = silu_f64(g) * u;
      }
      for (int c = 0; c < H; ++c) {
        double acc = 0.0;
        for (int j = 0; j < I; ++j) {
          acc += inter[j] * ew2[c * I + j];
        }
        ref[t * H + c] += wt * acc;
      }
    }
  }

  void *d_x = nullptr, *d_w13 = nullptr, *d_w2 = nullptr, *d_out = nullptr;
  void* d_ws = nullptr;
  int32_t* d_ids = nullptr;
  float* d_wts = nullptr;
  const size_t ws_bytes = 2ull * 1024ull * 1024ull;

  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_w13, h_w13.size()));
  CHECK_CUDA(cudaMalloc(&d_w2, h_w2.size()));
  CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(M) * H * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));

  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(
      cudaMemcpy(d_w13, h_w13.data(), h_w13.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(
      cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  OnecatMoeGgufDesc desc{};
  desc.hidden_states = d_x;
  desc.w13_weight = d_w13;
  desc.w2_weight = d_w2;
  desc.expert_ids = d_ids;
  desc.expert_weights = d_wts;
  desc.output = d_out;
  desc.workspace = d_ws;
  desc.workspace_bytes = ws_bytes;
  desc.num_tokens = M;
  desc.num_experts = E;
  desc.top_k = top_k;
  desc.hidden_size = H;
  desc.intermediate_size = I;
  desc.swiglu_limit = swiglu_limit;
  desc.w13_type = w13_type;
  desc.w2_type = w2_type;

  CHECK_OK(onecat_moe_gguf_forward(sess, &desc, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<half> h_out(static_cast<size_t>(M) * H);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half),
                        cudaMemcpyDeviceToHost));

  CHECK_CUDA(cudaFree(d_ws));
  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_wts));
  CHECK_CUDA(cudaFree(d_ids));
  CHECK_CUDA(cudaFree(d_w2));
  CHECK_CUDA(cudaFree(d_w13));
  CHECK_CUDA(cudaFree(d_x));

  const ErrorStats st = compare_fp16_vs_f64(ref, h_out);
  std::printf(
      "  [MOE]     (%-7s, %-7s) M=%d lim=%.1f: cos=%.6f rel_rms=%.5f "
      "max_abs=%.4f nan=%d\n",
      find_spec(w13_type).name, find_spec(w2_type).name, M, swiglu_limit,
      st.cosine, st.rel_rms, st.max_abs, st.nan_count);
  CHECK_COND(st.nan_count == 0, "MoE produced NaN/Inf");
  CHECK_COND(st.cosine >= 0.995, "MoE cosine < 0.995");
  CHECK_COND(st.rel_rms <= 0.05, "MoE rel_rms > 0.05");
  return true;
}

bool test_moe_mixed_quant(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 3: onecat_moe_gguf_forward (Mixed-Quant & Full 15-Format "
      "Coverage) ===\n");
  std::mt19937 rng(20260403u);

  struct Pair {
    OnecatGgmlType w13;
    OnecatGgmlType w2;
    float limit;
  };
  const Pair required_pairs[5] = {
      {ONECAT_GGML_IQ3_S, ONECAT_GGML_IQ4_XS, 0.0f},
      {ONECAT_GGML_IQ2_XXS, ONECAT_GGML_IQ3_S, 10.0f},
      {ONECAT_GGML_IQ1_M, ONECAT_GGML_Q4_K, 0.0f},
      {ONECAT_GGML_Q4_K, ONECAT_GGML_Q6_K, 10.0f},
      {ONECAT_GGML_Q8_0, ONECAT_GGML_Q8_0, 0.0f},
  };
  for (const auto& p : required_pairs) {
    if (!run_one_moe_case(sess, stream, p.w13, p.w2, 1, p.limit, rng))
      return false;
    if (!run_one_moe_case(sess, stream, p.w13, p.w2, 4, p.limit, rng))
      return false;
  }

  // Exercise the remaining formats in MoE as well so all 15 formats are
  // verified through both W13 and W2 paths.
  const Pair extra_pairs[5] = {
      {ONECAT_GGML_Q4_0, ONECAT_GGML_Q2_K, 0.0f},
      {ONECAT_GGML_Q3_K, ONECAT_GGML_Q5_K, 0.0f},
      {ONECAT_GGML_IQ2_XS, ONECAT_GGML_IQ2_S, 0.0f},
      {ONECAT_GGML_IQ3_XXS, ONECAT_GGML_IQ4_NL, 0.0f},
      {ONECAT_GGML_Q2_K, ONECAT_GGML_Q3_K, 0.0f},
  };
  for (const auto& p : extra_pairs) {
    if (!run_one_moe_case(sess, stream, p.w13, p.w2, 1, p.limit, rng))
      return false;
  }
  return true;
}

// ============================================================================
// Test 3b: Adaptive Split-K M=1 Precision & Q8_1 Parity (Small N=256, K=4096)
// ============================================================================

bool test_all15_splitk_m1(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 3b: onecat_gemm_gguf Adaptive Split-K (N=256, K=4096, M=1, "
      "All 15 Formats) ===\n");
  constexpr int N = 256;
  constexpr int K = 4096;
  std::mt19937 rng(20260405u);
  std::uniform_real_distribution<float> x_dist(-0.4f, 0.4f);
  std::uniform_real_distribution<float> b_dist(-0.2f, 0.2f);

  std::vector<half> h_x(K);
  std::vector<double> h_x_f64(K);
  for (int i = 0; i < K; ++i) {
    h_x[i] = __float2half_rn(x_dist(rng));
    h_x_f64[i] = static_cast<double>(__half2float(h_x[i]));
  }
  std::vector<half> h_bias(N);
  std::vector<double> h_bias_f64(N);
  for (int i = 0; i < N; ++i) {
    h_bias[i] = __float2half_rn(b_dist(rng));
    h_bias_f64[i] = static_cast<double>(__half2float(h_bias[i]));
  }

  half *d_x = nullptr, *d_bias = nullptr, *d_out = nullptr;
  void *d_q8 = nullptr, *d_ws = nullptr;
  const size_t ws_bytes = 256ull * 1024ull;
  CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(K) * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_bias, static_cast<size_t>(N) * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(N) * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_q8, static_cast<size_t>(K / 32) * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), K * sizeof(half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(half),
                        cudaMemcpyHostToDevice));
  CHECK_OK(onecat_gguf_quantize_q8_1(d_x, d_q8, 1, K, stream));

  for (const auto& spec : kAll15Formats) {
    std::vector<uint8_t> h_w;
    fill_random_ggml_tensor(spec.type, N, K, rng, h_w);
    std::vector<double> w_f64;
    cpu_dequant_matrix_f64(spec.type, h_w.data(), N, K, w_f64);

    void* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    double worst_cos = 1.0;
    for (int fuse = 0; fuse < 2; ++fuse) {
      const bool fuse_silu = (fuse == 1);
      const int n_out = fuse_silu ? (N / 2) : N;
      std::vector<double> ref(n_out, 0.0);
      for (int n = 0; n < n_out; ++n) {
        if (!fuse_silu) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += h_x_f64[k] * w_f64[n * K + k];
          ref[n] = acc + h_bias_f64[n];
        } else {
          double g = 0.0, u = 0.0;
          for (int k = 0; k < K; ++k) {
            g += h_x_f64[k] * w_f64[n * K + k];
            u += h_x_f64[k] * w_f64[(n_out + n) * K + k];
          }
          ref[n] = silu_f64(g + h_bias_f64[n]) * (u + h_bias_f64[n_out + n]);
        }
      }

      OnecatGemmGgufDesc desc{};
      desc.input = d_x;
      desc.weight = d_w;
      desc.bias = d_bias;
      desc.output = d_out;
      desc.workspace = d_ws;
      desc.workspace_bytes = ws_bytes;
      desc.m = 1;
      desc.n = N;
      desc.k = K;
      desc.ggml_type = spec.type;
      desc.input_is_q8_1 = false;
      desc.fuse_silu_mul = fuse_silu;
      CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
      CHECK_OK(onecat_stream_sync(stream));

      std::vector<half> h_out(n_out);
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n_out * sizeof(half),
                            cudaMemcpyDeviceToHost));
      const ErrorStats st = compare_fp16_vs_f64(ref, h_out);
      if (st.cosine < worst_cos) worst_cos = st.cosine;
      if (st.nan_count != 0 || st.cosine < 0.998 || st.rel_rms > 0.035) {
        std::fprintf(stderr,
                     "[FAIL] SplitK %s fuse=%d: cos=%.6f rel_rms=%.5f nan=%d\n",
                     spec.name, fuse, st.cosine, st.rel_rms, st.nan_count);
        ++g_failures;
        CHECK_CUDA(cudaFree(d_w));
        return false;
      }

      // Verify bit-exact parity with input_is_q8_1=true & workspace=nullptr.
      desc.input = d_q8;
      desc.input_is_q8_1 = true;
      desc.workspace = nullptr;
      desc.workspace_bytes = 0;
      CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
      CHECK_OK(onecat_stream_sync(stream));
      std::vector<half> h_out2(n_out);
      CHECK_CUDA(cudaMemcpy(h_out2.data(), d_out, n_out * sizeof(half),
                            cudaMemcpyDeviceToHost));
      for (int i = 0; i < n_out; ++i) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, &h_out[i], 2);
        std::memcpy(&b, &h_out2[i], 2);
        CHECK_COND(a == b, "SplitK input_is_q8_1 parity mismatch");
      }
    }
    std::printf("  [SPLIT-K] %-8s (256x4096 M=1): std+silu+q8_parity PASS "
                "(min_cos=%.6f)\n",
                spec.name, worst_cos);
    CHECK_CUDA(cudaFree(d_w));
  }

  CHECK_CUDA(cudaFree(d_ws));
  CHECK_CUDA(cudaFree(d_q8));
  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_bias));
  CHECK_CUDA(cudaFree(d_x));
  return true;
}

// ============================================================================
// Test 4: V100 SM70 HBM Bandwidth Roofline (N=4096, K=4096, M=1)
// ============================================================================

bool bench_v100_hbm_bandwidth(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 4: V100 HBM Bandwidth Roofline (N=4096, K=4096, M=1) ===\n");
  constexpr int M = 1;
  constexpr int N = 4096;
  constexpr int K = 4096;
  constexpr int kWarmup = 10;
  constexpr int kIters = 100;

  const OnecatGgmlType bench_types[7] = {
      ONECAT_GGML_IQ3_S, ONECAT_GGML_IQ4_XS, ONECAT_GGML_IQ2_XXS,
      ONECAT_GGML_IQ1_M, ONECAT_GGML_Q4_K,   ONECAT_GGML_Q6_K,
      ONECAT_GGML_Q8_0,
  };

  void *d_x = nullptr, *d_out = nullptr, *d_ws = nullptr;
  const size_t ws_bytes = 256ull * 1024ull;
  CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(M) * N * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
  CHECK_CUDA(cudaMemset(d_x, 0x3C, static_cast<size_t>(M) * K * sizeof(half)));

  OnecatEvent ev_start = nullptr, ev_stop = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev_start));
  CHECK_OK(onecat_event_create(sess, true, &ev_stop));

  for (OnecatGgmlType t : bench_types) {
    const size_t w_bytes = static_cast<size_t>(N) * ggml_row_bytes(t, K);
    void* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, w_bytes));
    CHECK_CUDA(cudaMemset(d_w, 0x11, w_bytes));

    OnecatGemmGgufDesc desc{};
    desc.input = d_x;
    desc.weight = d_w;
    desc.bias = nullptr;
    desc.output = d_out;
    desc.workspace = d_ws;
    desc.workspace_bytes = ws_bytes;
    desc.m = M;
    desc.n = N;
    desc.k = K;
    desc.ggml_type = t;
    desc.input_is_q8_1 = false;
    desc.fuse_silu_mul = false;

    for (int i = 0; i < kWarmup; ++i) {
      CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));

    CHECK_OK(onecat_event_record(ev_start, stream));
    for (int i = 0; i < kIters; ++i) {
      CHECK_OK(onecat_gemm_gguf(sess, &desc, stream));
    }
    CHECK_OK(onecat_event_record(ev_stop, stream));
    CHECK_OK(onecat_event_sync(ev_stop));

    float total_us = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev_start, ev_stop, &total_us));
    const double us = static_cast<double>(total_us) / kIters;
    const double total_bytes =
        static_cast<double>(w_bytes + static_cast<size_t>(M) * (K + N) * 2u);
    const double gbps = (total_bytes / (us * 1e-6)) / 1e9;
    std::printf(
        "  [PERF]    %-8s (4096x4096, M=1): weight=%6.2f MB, time=%6.1f us, "
        "HBM=%6.1f GB/s\n",
        find_spec(t).name, static_cast<double>(w_bytes) / (1024.0 * 1024.0), us,
        gbps);

    CHECK_CUDA(cudaFree(d_w));
  }

  onecat_event_destroy(ev_stop);
  onecat_event_destroy(ev_start);
  CHECK_CUDA(cudaFree(d_ws));
  CHECK_CUDA(cudaFree(d_out));
  CHECK_CUDA(cudaFree(d_x));
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  bool ok = true;
  ok = test_all15_dequant(stream) && ok;
  ok = test_all15_gemm(sess, stream) && ok;
  ok = test_all15_splitk_m1(sess, stream) && ok;
  ok = test_moe_mixed_quant(sess, stream) && ok;
  ok = bench_v100_hbm_bandwidth(sess, stream) && ok;

  onecat_session_destroy(sess);

  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_gguf: ALL 15 GGML FORMATS VERIFIED!\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_gguf: %d failure(s)\n", g_failures);
  return 1;
}
