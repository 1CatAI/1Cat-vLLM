// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone C++/CUDA Precision & Roofline Test Suite for L2
// GEMM (FP16, NVFP4 RAW/QPN2, FP8 Block/QPN8), Norm/Activation/Embedding, and
// MoE (Router + Fused MoE across FP8, NVFP4 RAW/QPN2, MXFP4 V41).
//
// Every test validates GPU outputs against a strict CPU FP64 reference and
// reports measured HBM bandwidth (GB/s) & compute throughput (TFLOPS).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "kernels/common/sm70_common.cuh"
#include "kernels/norm_quant/hc_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {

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

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

// ============================================================================
// Exact Host Reference Format Helpers (FP16, E2M1, FP8 E4M3FN, UE8M0)
// ============================================================================

inline half f32_to_h(float x) { return __float2half_rn(x); }
inline float h_to_f32(half h) { return __half2float(h); }
inline double h_to_f64(half h) { return static_cast<double>(__half2float(h)); }
inline uint16_t h_to_u16(half h) {
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}
inline half u16_to_h(uint16_t u) {
  half h{};
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

static constexpr double kE2M1Host[16] = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

double fp8_e4m3_host_to_f64(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  if (e == 0x0Fu && m == 0x07u) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double val = 0.0;
  if (e == 0u) {
    val = static_cast<double>(m) * std::ldexp(1.0, -9);
  } else {
    val = (1.0 + static_cast<double>(m) / 8.0) *
          std::ldexp(1.0, static_cast<int>(e) - 7);
  }
  return s ? -val : val;
}

double e8m0_host_to_f64(uint8_t b) {
  if (b == 255u) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, static_cast<int>(b) - 127);
}

// Generate clean positive finite FP8 E4M3 scale byte in realistic range
// [0.125, 4.0].
uint8_t random_fp8_pos_scale(std::mt19937& rng) {
  // exp in [4..9] -> 2^-3 (0.125) .. 2^2 (4.0), mant in [0..7]
  std::uniform_int_distribution<int> ed(4, 9);
  std::uniform_int_distribution<int> md(0, 7);
  return static_cast<uint8_t>((ed(rng) << 3) | md(rng));
}

// Generate clean signed finite FP8 E4M3 weight byte (excluding NaN 0x7F/0xFF).
uint8_t random_fp8_weight(std::mt19937& rng) {
  // exp in [0..11] -> avoids giant 448 outliers while exercising subnormals +
  // normals
  std::uniform_int_distribution<int> sd(0, 1);
  std::uniform_int_distribution<int> ed(0, 10);
  std::uniform_int_distribution<int> md(0, 7);
  return static_cast<uint8_t>((sd(rng) << 7) | (ed(rng) << 3) | md(rng));
}

// Generate clean UE8M0 byte in [122..130] -> 2^-5 .. 2^3.
uint8_t random_e8m0_scale(std::mt19937& rng) {
  std::uniform_int_distribution<int> bd(122, 129);
  return static_cast<uint8_t>(bd(rng));
}

double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }

void apply_swiglu_limit_f64(double& g, double& u, double limit) {
  if (limit > 0.0) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
}

struct ErrorMetrics {
  double max_abs = 0.0;
  double rms_err = 0.0;
  double cosine = 1.0;
  int nan_count = 0;
};

ErrorMetrics compare_f64(const std::vector<double>& ref,
                         const std::vector<double>& got) {
  ErrorMetrics em{};
  double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++em.nan_count;
      continue;
    }
    const double d = std::abs(ref[i] - got[i]);
    if (d > em.max_abs) em.max_abs = d;
    sq_err += d * d;
    dot += ref[i] * got[i];
    nr += ref[i] * ref[i];
    ng += got[i] * got[i];
  }
  em.rms_err = std::sqrt(sq_err / std::max<size_t>(ref.size(), 1u));
  if (em.max_abs == 0.0 && em.nan_count == 0) {
    em.cosine = 1.0;
  } else {
    const double denom = std::sqrt(nr) * std::sqrt(ng);
    em.cosine = (denom > 1e-18) ? (dot / denom)
                                : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
  }
  return em;
}

bool check_metrics(const char* name, const ErrorMetrics& em, double max_abs_tol,
                   double min_cos) {
  const bool ok = (em.nan_count == 0) && (em.max_abs <= max_abs_tol) &&
                  (em.cosine >= min_cos);
  std::printf("[%s] %-42s max_abs=%.6f rms=%.6f cos=%.7f nans=%d\n",
              ok ? "PASS" : "FAIL", name, em.max_abs, em.rms_err, em.cosine,
              em.nan_count);
  if (!ok) {
    ++g_failures;
  }
  return ok;
}

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (nbytes > 0) {
      OnecatStatus st = onecat_vram_alloc(sess, nbytes, &ptr);
      if (st != ONECAT_OK) {
        std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                     onecat_last_error());
        std::exit(2);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr && sess != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus copy_h2d(void* dst, const std::vector<T>& src, OnecatStream s) {
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus copy_d2h(std::vector<T>& dst, const void* src, OnecatStream s) {
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  if (st != ONECAT_OK) return st;
  return onecat_stream_sync(s);
}

// ============================================================================
// Test 1: FP16 GEMM (Skinny Decode M=1,4,8 + Prefill M=64,256 + out_fp32 +
// bias)
// ============================================================================

bool test_fp16_gemm(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(1001);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  struct Case {
    int m, n, k;
    float alpha, beta;
    bool bias, out_fp32;
    const char* label;
  };
  const Case cases[] = {
      {1, 512, 1024, 1.0f, 0.0f, true, false, "fp16_gemm M=1 bias fp16"},
      {4, 512, 1024, 1.0f, 0.0f, true, false, "fp16_gemm M=4 bias fp16"},
      {8, 512, 1024, 0.75f, 0.5f, true, true, "fp16_gemm M=8 alpha/beta fp32"},
      {3, 77, 131, 1.0f, 0.0f, true, false, "fp16_gemm M=3 odd K=131"},
      {64, 512, 512, 1.0f, 0.0f, true, false, "fp16_gemm M=64 cuBLAS fp16"},
      {256, 384, 512, 1.0f, 0.25f, true, true, "fp16_gemm M=256 cuBLAS fp32"},
      {16, 512, 512, 1.0f, 1.0f, false, false, "fp16_gemm M=16 beta=1.0 cuBLASLt fp16"},
      {32, 512, 768, 1.0f, 1.0f, false, false, "fp16_gemm M=32 beta=1.0 cuBLASLt fp16"},
      {128, 256, 512, 1.0f, 1.0f, false, false, "fp16_gemm M=128 N=256 beta=1.0 cuBLASLt"},
      {256, 512, 512, 0.5f, 1.0f, true, false, "fp16_gemm M=256 beta=1.0 bias cuBLASLt fp16"},
  };

  for (const auto& tc : cases) {
    std::vector<half> h_a(static_cast<size_t>(tc.m) * tc.k);
    std::vector<half> h_b(static_cast<size_t>(tc.n) * tc.k);
    std::vector<half> h_bias(tc.n);
    std::vector<half> h_c0_h(static_cast<size_t>(tc.m) * tc.n);
    std::vector<float> h_c0_f(static_cast<size_t>(tc.m) * tc.n);

    for (auto& v : h_a) v = f32_to_h(dist(rng));
    for (auto& v : h_b) v = f32_to_h(dist(rng));
    for (auto& v : h_bias) v = f32_to_h(dist(rng));
    for (size_t i = 0; i < h_c0_h.size(); ++i) {
      const float r = dist(rng);
      h_c0_h[i] = f32_to_h(r);
      h_c0_f[i] = r;
    }

    DevBuf d_a(sess, h_a.size() * sizeof(half));
    DevBuf d_b(sess, h_b.size() * sizeof(half));
    DevBuf d_bias(sess, h_bias.size() * sizeof(half));
    DevBuf d_c(sess, static_cast<size_t>(tc.m) * tc.n *
                         (tc.out_fp32 ? sizeof(float) : sizeof(half)));

    CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));
    CHECK_OK(copy_h2d(d_b.ptr, h_b, stream));
    CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));
    if (tc.out_fp32) {
      CHECK_OK(copy_h2d(d_c.ptr, h_c0_f, stream));
    } else {
      CHECK_OK(copy_h2d(d_c.ptr, h_c0_h, stream));
    }

    OnecatGemmFp16Desc desc{};
    desc.a = d_a.ptr;
    desc.b = d_b.ptr;
    desc.bias = tc.bias ? d_bias.ptr : nullptr;
    desc.c = d_c.ptr;
    desc.m = tc.m;
    desc.n = tc.n;
    desc.k = tc.k;
    desc.alpha = tc.alpha;
    desc.beta = tc.beta;
    desc.out_fp32 = tc.out_fp32;
    desc.accumulate_fp32 = true;

    CHECK_OK(onecat_gemm_fp16(sess, &desc, stream));

    std::vector<double> ref(static_cast<size_t>(tc.m) * tc.n, 0.0);
    std::vector<double> got(static_cast<size_t>(tc.m) * tc.n, 0.0);
    if (tc.out_fp32) {
      std::vector<float> out_f(ref.size());
      CHECK_OK(copy_d2h(out_f, d_c.ptr, stream));
      for (size_t i = 0; i < ref.size(); ++i) got[i] = out_f[i];
    } else {
      std::vector<half> out_h(ref.size());
      CHECK_OK(copy_d2h(out_h, d_c.ptr, stream));
      for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(out_h[i]);
    }

    for (int i = 0; i < tc.m; ++i) {
      for (int j = 0; j < tc.n; ++j) {
        double acc = 0.0;
        for (int p = 0; p < tc.k; ++p) {
          acc += h_to_f64(h_a[static_cast<size_t>(i) * tc.k + p]) *
                 h_to_f64(h_b[static_cast<size_t>(j) * tc.k + p]);
        }
        const size_t idx = static_cast<size_t>(i) * tc.n + j;
        double v = static_cast<double>(tc.alpha) * acc;
        if (tc.beta != 0.0f) {
          v += static_cast<double>(tc.beta) *
               (tc.out_fp32 ? static_cast<double>(h_c0_f[idx])
                            : h_to_f64(h_c0_h[idx]));
        }
        if (tc.bias) v += h_to_f64(h_bias[j]);
        ref[idx] = v;
      }
    }

    const double tol = tc.out_fp32 ? 2e-3 : 2e-2;
    check_metrics(tc.label, compare_f64(ref, got), tol, 0.99999);
  }

  // Roofline benchmark: FP16 Decode GEMV (M=1) & Prefill GEMM (M=512).
  {
    const int N = 4096, K = 4096;
    DevBuf d_a(sess, static_cast<size_t>(512) * K * sizeof(half));
    DevBuf d_b(sess, static_cast<size_t>(N) * K * sizeof(half));
    DevBuf d_c(sess, static_cast<size_t>(512) * N * sizeof(half));
    CHECK_OK(onecat_memset_async(d_a.ptr, 0, d_a.bytes, stream));
    CHECK_OK(onecat_memset_async(d_b.ptr, 0, d_b.bytes, stream));

    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    OnecatGemmFp16Desc d1{d_a.ptr, d_b.ptr, nullptr, d_c.ptr, 1,   N,
                          K,       1.0f,    0.0f,    false,   true};
    for (int i = 0; i < 5; ++i) CHECK_OK(onecat_gemm_fp16(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 50; ++i) CHECK_OK(onecat_gemm_fp16(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_dec = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_dec));
    const double gbs =
        (static_cast<double>(N) * K * 2.0 * 50.0) / (us_dec * 1e3);

    OnecatGemmFp16Desc d512{d_a.ptr, d_b.ptr, nullptr, d_c.ptr, 512, N,
                            K,       1.0f,    0.0f,    false,   true};
    for (int i = 0; i < 3; ++i) CHECK_OK(onecat_gemm_fp16(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 20; ++i)
      CHECK_OK(onecat_gemm_fp16(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_pf = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_pf));
    const double tflops = (2.0 * 512.0 * N * K * 20.0) / (us_pf * 1e6);

    std::printf(
        "[PERF] fp16_gemm   M=1 (4096x4096): %.1f GB/s | M=512: %.2f TFLOPS\n",
        gbs, tflops);
    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }
  return true;
}

// ============================================================================
// Test 2 & 3: NVFP4 Repack, Dequant & GEMM (M=1,4,8,64,512 + fuse_silu_mul)
// ============================================================================

bool test_nvfp4(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(2002);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);

  const int N = 256;
  const int K = 512;
  const float gscale = 0.0425f;

  std::vector<uint8_t> h_raw_codes(static_cast<size_t>(N) * (K / 2));
  std::vector<uint8_t> h_raw_scales(static_cast<size_t>(N) * (K / 16));
  std::vector<half> h_bias(N);
  for (auto& b : h_raw_codes) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& s : h_raw_scales) s = random_fp8_pos_scale(rng);
  for (auto& b : h_bias) b = f32_to_h(act_dist(rng));

  // Build exact CPU FP64 dequantized weight W[N, K].
  std::vector<double> w_ref(static_cast<size_t>(N) * K, 0.0);
  for (int r = 0; r < N; ++r) {
    for (int g = 0; g < K / 16; ++g) {
      const double sc =
          fp8_e4m3_host_to_f64(
              h_raw_scales[static_cast<size_t>(r) * (K / 16) + g]) *
          static_cast<double>(gscale);
      for (int i = 0; i < 8; ++i) {
        const uint8_t byte =
            h_raw_codes[static_cast<size_t>(r) * (K / 2) + g * 8 + i];
        w_ref[static_cast<size_t>(r) * K + g * 16 + 2 * i + 0] =
            kE2M1Host[byte & 0x0Fu] * sc;
        w_ref[static_cast<size_t>(r) * K + g * 16 + 2 * i + 1] =
            kE2M1Host[(byte >> 4) & 0x0Fu] * sc;
      }
    }
  }

  DevBuf d_raw_codes(sess, h_raw_codes.size());
  DevBuf d_raw_scales(sess, h_raw_scales.size());
  DevBuf d_qpn2_codes(sess, h_raw_codes.size());
  DevBuf d_qpn2_scales(sess, h_raw_scales.size());
  DevBuf d_deq_raw(sess, static_cast<size_t>(N) * K * sizeof(half));
  DevBuf d_deq_qpn2(sess, static_cast<size_t>(N) * K * sizeof(half));
  DevBuf d_bias(sess, h_bias.size() * sizeof(half));
  DevBuf d_gs(sess, sizeof(float));

  CHECK_OK(copy_h2d(d_raw_codes.ptr, h_raw_codes, stream));
  CHECK_OK(copy_h2d(d_raw_scales.ptr, h_raw_scales, stream));
  CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_gs.ptr, &gscale, sizeof(float), stream));

  // 2a. Repack RAW -> QPN2 and verify dequant parity.
  CHECK_OK(onecat_repack_nvfp4_to_qpn2(sess, d_raw_codes.ptr, d_raw_scales.ptr,
                                       d_qpn2_codes.ptr, d_qpn2_scales.ptr, N,
                                       K, stream));
  OnecatDequantNvfp4Desc dq_raw{};
  dq_raw.weight_codes = d_raw_codes.ptr;
  dq_raw.weight_scales = d_raw_scales.ptr;
  dq_raw.out_fp16 = d_deq_raw.ptr;
  dq_raw.global_scale = gscale;
  dq_raw.n = N;
  dq_raw.k = K;
  dq_raw.layout = ONECAT_LAYOUT_NVFP4_RAW;
  CHECK_OK(onecat_dequant_nvfp4_to_fp16(sess, &dq_raw, stream));
  OnecatDequantNvfp4Desc dq_qpn2 = dq_raw;
  dq_qpn2.weight_codes = d_qpn2_codes.ptr;
  dq_qpn2.weight_scales = d_qpn2_scales.ptr;
  dq_qpn2.out_fp16 = d_deq_qpn2.ptr;
  dq_qpn2.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  CHECK_OK(onecat_dequant_nvfp4_to_fp16(sess, &dq_qpn2, stream));

  std::vector<half> h_deq_raw(static_cast<size_t>(N) * K);
  std::vector<half> h_deq_qpn2(static_cast<size_t>(N) * K);
  CHECK_OK(copy_d2h(h_deq_raw, d_deq_raw.ptr, stream));
  CHECK_OK(copy_d2h(h_deq_qpn2, d_deq_qpn2.ptr, stream));

  int bit_diffs = 0;
  std::vector<double> got_raw(w_ref.size()), got_qpn2(w_ref.size());
  for (size_t i = 0; i < w_ref.size(); ++i) {
    got_raw[i] = h_to_f64(h_deq_raw[i]);
    got_qpn2[i] = h_to_f64(h_deq_qpn2[i]);
    if (h_to_u16(h_deq_raw[i]) != h_to_u16(h_deq_qpn2[i])) {
      ++bit_diffs;
    }
  }
  CHECK_COND(bit_diffs == 0, "dequant(RAW) != dequant(QPN2) bit-for-bit!");
  check_metrics("nvfp4_dequant RAW vs FP64", compare_f64(w_ref, got_raw), 2e-3,
                0.999999);
  check_metrics("nvfp4_dequant QPN2 vs FP64", compare_f64(w_ref, got_qpn2),
                2e-3, 0.999999);

  // 2b. NVFP4 GEMM across M = 1, 5, 13, 25, 40, 64, 512 (covering RowTiles = 1,
  // 2, 4, 5 direct HMMA884 + SMEM-staged dequant prefill, std & fuse_silu_mul).
  // Deliberately use a modest 192 KiB workspace to exercise N-chunking on
  // prefill!
  DevBuf d_ws(sess, 192u * 1024u);
  const int ms[] = {1, 5, 13, 25, 40, 64, 512};

  for (int m : ms) {
    std::vector<half> h_in(static_cast<size_t>(m) * K);
    for (auto& v : h_in) v = f32_to_h(act_dist(rng));
    DevBuf d_in(sess, h_in.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));

    // Reference C = A @ W^T + bias
    std::vector<double> ref_std(static_cast<size_t>(m) * N, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int p = 0; p < K; ++p) {
          acc += h_to_f64(h_in[static_cast<size_t>(i) * K + p]) *
                 w_ref[static_cast<size_t>(j) * K + p];
        }
        ref_std[static_cast<size_t>(i) * N + j] = acc + h_to_f64(h_bias[j]);
      }
    }

    // Reference fused SiLU*Mul: gate = [0..N/2), up = [N/2..N)
    const int n_out = N / 2;
    std::vector<double> ref_fused(static_cast<size_t>(m) * n_out, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n_out; ++j) {
        const double g = ref_std[static_cast<size_t>(i) * N + j];
        const double u = ref_std[static_cast<size_t>(i) * N + n_out + j];
        ref_fused[static_cast<size_t>(i) * n_out + j] = silu_f64(g) * u;
      }
    }

    for (int layout_i = 0; layout_i < 2; ++layout_i) {
      const OnecatQuantLayout layout =
          (layout_i == 0) ? ONECAT_LAYOUT_NVFP4_RAW : ONECAT_LAYOUT_NVFP4_QPN2;
      const void* codes = (layout_i == 0) ? d_raw_codes.ptr : d_qpn2_codes.ptr;
      const void* scales =
          (layout_i == 0) ? d_raw_scales.ptr : d_qpn2_scales.ptr;

      // Standard GEMM (test device global_scale ptr on QPN2, host on RAW)
      DevBuf d_out(sess, static_cast<size_t>(m) * N * sizeof(half));
      OnecatGemmNvfp4Desc desc{};
      desc.input = d_in.ptr;
      desc.weight_codes = codes;
      desc.weight_scales = scales;
      desc.global_scale = (layout_i == 1) ? d_gs.ptr : nullptr;
      desc.global_scale_host = gscale;
      desc.bias = d_bias.ptr;
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.m = m;
      desc.n = N;
      desc.k = K;
      desc.layout = layout;
      desc.fuse_silu_mul = false;

      CHECK_OK(onecat_gemm_nvfp4(sess, &desc, stream));
      std::vector<half> h_out(static_cast<size_t>(m) * N);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(h_out.size());
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);

      char label[96];
      std::snprintf(label, sizeof(label), "nvfp4_gemm %s M=%d",
                    layout_i == 0 ? "RAW " : "QPN2", m);
      check_metrics(label, compare_f64(ref_std, got), 3e-2, 0.9999);

      // Fused SiLU*Mul GEMM
      DevBuf d_out_f(sess, static_cast<size_t>(m) * n_out * sizeof(half));
      desc.output = d_out_f.ptr;
      desc.fuse_silu_mul = true;
      CHECK_OK(onecat_gemm_nvfp4(sess, &desc, stream));
      std::vector<half> h_out_f(static_cast<size_t>(m) * n_out);
      CHECK_OK(copy_d2h(h_out_f, d_out_f.ptr, stream));
      std::vector<double> got_f(h_out_f.size());
      for (size_t i = 0; i < h_out_f.size(); ++i)
        got_f[i] = h_to_f64(h_out_f[i]);

      std::snprintf(label, sizeof(label), "nvfp4_gemm %s M=%d fuse_silu_mul",
                    layout_i == 0 ? "RAW " : "QPN2", m);
      check_metrics(label, compare_f64(ref_fused, got_f), 5e-2, 0.9998);
    }

    // Also verify zero-workspace fallback on M=64 QPN2.
    if (m == 64) {
      DevBuf d_out_nows(sess, static_cast<size_t>(m) * N * sizeof(half));
      OnecatGemmNvfp4Desc desc{};
      desc.input = d_in.ptr;
      desc.weight_codes = d_qpn2_codes.ptr;
      desc.weight_scales = d_qpn2_scales.ptr;
      desc.global_scale = nullptr;
      desc.global_scale_host = gscale;
      desc.bias = d_bias.ptr;
      desc.output = d_out_nows.ptr;
      desc.workspace = nullptr;
      desc.workspace_bytes = 0;
      desc.m = m;
      desc.n = N;
      desc.k = K;
      desc.layout = ONECAT_LAYOUT_NVFP4_QPN2;
      desc.fuse_silu_mul = false;
      CHECK_OK(onecat_gemm_nvfp4(sess, &desc, stream));
      std::vector<half> h_out(static_cast<size_t>(m) * N);
      CHECK_OK(copy_d2h(h_out, d_out_nows.ptr, stream));
      std::vector<double> got(h_out.size());
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
      check_metrics("nvfp4_gemm QPN2 M=64 zero-ws fallback",
                    compare_f64(ref_std, got), 3e-2, 0.9999);
    }
  }

  // Roofline benchmark: NVFP4 QPN2 Decode M=1 (4096x4096) & Prefill M=512.
  {
    const int BN = 4096, BK = 4096;
    DevBuf d_in(sess, static_cast<size_t>(512) * BK * sizeof(half));
    DevBuf d_wc(sess, static_cast<size_t>(BN) * (BK / 2));
    DevBuf d_ws_s(sess, static_cast<size_t>(BN) * (BK / 16));
    DevBuf d_out(sess, static_cast<size_t>(512) * BN * sizeof(half));
    DevBuf d_pf_ws(sess, 32u * 1024u * 1024u);
    CHECK_OK(onecat_memset_async(d_in.ptr, 0, d_in.bytes, stream));
    CHECK_OK(onecat_memset_async(d_wc.ptr, 0, d_wc.bytes, stream));
    CHECK_OK(onecat_memset_async(d_ws_s.ptr, 0x38, d_ws_s.bytes, stream));

    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    OnecatGemmNvfp4Desc d1{d_in.ptr,
                           d_wc.ptr,
                           d_ws_s.ptr,
                           nullptr,
                           1.0f,
                           nullptr,
                           d_out.ptr,
                           d_pf_ws.ptr,
                           d_pf_ws.bytes,
                           1,
                           BN,
                           BK,
                           ONECAT_LAYOUT_NVFP4_QPN2,
                           false};
    for (int i = 0; i < 5; ++i) CHECK_OK(onecat_gemm_nvfp4(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 50; ++i) CHECK_OK(onecat_gemm_nvfp4(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_dec = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_dec));
    const double weight_bytes = static_cast<double>(BN) * (BK / 2) +
                                static_cast<double>(BN) * (BK / 16);
    const double gbs = (weight_bytes * 50.0) / (us_dec * 1e3);

    OnecatGemmNvfp4Desc d512 = d1;
    d512.m = 512;
    for (int i = 0; i < 3; ++i)
      CHECK_OK(onecat_gemm_nvfp4(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 20; ++i)
      CHECK_OK(onecat_gemm_nvfp4(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_pf = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_pf));
    const double tflops = (2.0 * 512.0 * BN * BK * 20.0) / (us_pf * 1e6);

    std::printf(
        "[PERF] nvfp4_qpn2  M=1 (4096x4096): %.1f us (%.1f GB/s) | M=512: %.2f "
        "TFLOPS\n",
        us_dec / 50.0, gbs, tflops);

    // Qwen3.8-27B MLP gate_up (N=8704, K=5120, fuse_silu_mul=true) M=1/5/40.
    {
      const int QN = 8704, QK = 5120;
      DevBuf d_qin(sess, static_cast<size_t>(40) * QK * sizeof(half));
      DevBuf d_qwc(sess, static_cast<size_t>(QN) * (QK / 2));
      DevBuf d_qsc(sess, static_cast<size_t>(QN) * (QK / 16));
      DevBuf d_qout(sess, static_cast<size_t>(40) * (QN / 2) * sizeof(half));
      CHECK_OK(onecat_memset_async(d_qin.ptr, 0, d_qin.bytes, stream));
      CHECK_OK(onecat_memset_async(d_qwc.ptr, 0, d_qwc.bytes, stream));
      CHECK_OK(onecat_memset_async(d_qsc.ptr, 0x38, d_qsc.bytes, stream));

      const double q_weight_bytes = static_cast<double>(QN) * (QK / 2) +
                                    static_cast<double>(QN) * (QK / 16);
      const int q_ms[3] = {1, 5, 40};
      double q_us[3] = {0.0, 0.0, 0.0};
      double q_gbs[3] = {0.0, 0.0, 0.0};
      for (int qi = 0; qi < 3; ++qi) {
        OnecatGemmNvfp4Desc qd{d_qin.ptr,
                               d_qwc.ptr,
                               d_qsc.ptr,
                               nullptr,
                               1.0f,
                               nullptr,
                               d_qout.ptr,
                               d_pf_ws.ptr,
                               d_pf_ws.bytes,
                               q_ms[qi],
                               QN,
                               QK,
                               ONECAT_LAYOUT_NVFP4_QPN2,
                               true};
        for (int i = 0; i < 5; ++i)
          CHECK_OK(onecat_gemm_nvfp4(sess, &qd, stream));
        CHECK_OK(onecat_event_record(ev0, stream));
        for (int i = 0; i < 50; ++i)
          CHECK_OK(onecat_gemm_nvfp4(sess, &qd, stream));
        CHECK_OK(onecat_event_record(ev1, stream));
        CHECK_OK(onecat_event_sync(ev1));
        float us_q = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_q));
        q_us[qi] = us_q / 50.0;
        q_gbs[qi] = (q_weight_bytes * 50.0) / (us_q * 1e3);
      }
      std::printf(
          "[PERF] nvfp4_qpn2  Qwen27B gate_up (8704x5120, fuse_silu_mul): "
          "M=1 %.1f us (%.1f GB/s) | M=5 %.1f us (%.1f GB/s) | M=40 %.1f us "
          "(%.1f GB/s)\n",
          q_us[0], q_gbs[0], q_us[1], q_gbs[1], q_us[2], q_gbs[2]);
    }
    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }
  return true;
}

// ============================================================================
// Test 4: FP8 GEMM (Block 128x128 & 32x32 + QPN8, M = 1, 8, 256)
// ============================================================================

inline int qpn8_lane_from_col_host(int col) {
  return ((col & 24) >> 1) | (col & 3) | ((col & 4) << 2);
}

inline int qpn8_physical_k_host(int logical_k) {
  const int local = logical_k & 7;
  return (logical_k & 8) + ((local & 1) << 2) + (local >> 1);
}

bool test_fp8_gemm(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(3003);
  std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> sc_dist(0.02f, 0.25f);

  const int N = 256, K = 512;
  const int blocks_cfg[2][2] = {{128, 128}, {32, 32}};
  const int ms[] = {1, 8, 256};

  DevBuf d_ws(sess, 128u * 1024u);  // Forces chunked prefill dequant!

  for (int bcfg = 0; bcfg < 2; ++bcfg) {
    const int bn = blocks_cfg[bcfg][0];
    const int bk = blocks_cfg[bcfg][1];
    const int num_nb = (N + bn - 1) / bn;
    const int num_kb = (K + bk - 1) / bk;

    std::vector<uint8_t> h_codes(static_cast<size_t>(N) * K);
    std::vector<float> h_scales(static_cast<size_t>(num_nb) * num_kb);
    std::vector<half> h_bias(N);
    for (auto& c : h_codes) c = random_fp8_weight(rng);
    for (auto& s : h_scales) s = sc_dist(rng);
    for (auto& b : h_bias) b = f32_to_h(act_dist(rng));

    // Also build QPN8 packed codes from h_codes.
    std::vector<uint8_t> h_qpn8(h_codes.size(), 0);
    const int groups_k16 = K / 16;
    for (int row = 0; row < N; ++row) {
      const int tile = row / 32;
      const int lane = qpn8_lane_from_col_host(row & 31);
      for (int lk = 0; lk < K; ++lk) {
        const int group = lk / 16;
        const int pk = qpn8_physical_k_host(lk & 15);
        const size_t dst_idx =
            (((static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane) *
                 16 +
             pk);
        h_qpn8[dst_idx] = h_codes[static_cast<size_t>(row) * K + lk];
      }
    }

    std::vector<double> w_ref(static_cast<size_t>(N) * K, 0.0);
    for (int r = 0; r < N; ++r) {
      for (int p = 0; p < K; ++p) {
        const double sc =
            h_scales[static_cast<size_t>(r / bn) * num_kb + (p / bk)];
        w_ref[static_cast<size_t>(r) * K + p] =
            fp8_e4m3_host_to_f64(h_codes[static_cast<size_t>(r) * K + p]) * sc;
      }
    }

    DevBuf d_codes(sess, h_codes.size());
    DevBuf d_qpn8(sess, h_qpn8.size());
    DevBuf d_scales(sess, h_scales.size() * sizeof(float));
    DevBuf d_bias(sess, h_bias.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_codes.ptr, h_codes, stream));
    CHECK_OK(copy_h2d(d_qpn8.ptr, h_qpn8, stream));
    CHECK_OK(copy_h2d(d_scales.ptr, h_scales, stream));
    CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));

    for (int m : ms) {
      std::vector<half> h_in(static_cast<size_t>(m) * K);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng));
      DevBuf d_in(sess, h_in.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));

      std::vector<double> ref(static_cast<size_t>(m) * N, 0.0);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < N; ++j) {
          double acc = 0.0;
          for (int p = 0; p < K; ++p) {
            acc += h_to_f64(h_in[static_cast<size_t>(i) * K + p]) *
                   w_ref[static_cast<size_t>(j) * K + p];
          }
          ref[static_cast<size_t>(i) * N + j] = acc + h_to_f64(h_bias[j]);
        }
      }

      for (int li = 0; li < 2; ++li) {
        DevBuf d_out(sess, static_cast<size_t>(m) * N * sizeof(half));
        OnecatGemmFp8Desc desc{};
        desc.input = d_in.ptr;
        desc.weight_codes = (li == 0) ? d_codes.ptr : d_qpn8.ptr;
        desc.weight_scales = d_scales.ptr;
        desc.bias = d_bias.ptr;
        desc.output = d_out.ptr;
        desc.workspace = d_ws.ptr;
        desc.workspace_bytes = d_ws.bytes;
        desc.m = m;
        desc.n = N;
        desc.k = K;
        desc.block_n = bn;
        desc.block_k = bk;
        desc.layout =
            (li == 0) ? ONECAT_LAYOUT_FP8_BLOCK32 : ONECAT_LAYOUT_FP8_QPN8;

        CHECK_OK(onecat_gemm_fp8(sess, &desc, stream));
        std::vector<half> h_out(ref.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);

        char label[96];
        std::snprintf(label, sizeof(label), "fp8_gemm %s %dx%d M=%d",
                      li == 0 ? "BLK " : "QPN8", bn, bk, m);
        check_metrics(label, compare_f64(ref, got), 4e-2, 0.9999);
      }
    }
  }

  // Verify QPN8 KN-transposed cuBLASLt(NN) prefill path on non-4-tile-aligned
  // N=288 (n_tiles=9), odd groups_k16 (K=272 -> 17), M=300 (>256, bias=null),
  // balanced multi-chunk workspace (cur=96 -> n_tiles=3), and tiny/normal
  // scales covering both half2 and FP32 scale branches.
  {
    const int N2 = 288, K2 = 272, M2 = 300, bn2 = 32, bk2 = 32;
    const int num_nb2 = (N2 + bn2 - 1) / bn2;
    const int num_kb2 = (K2 + bk2 - 1) / bk2;
    std::vector<uint8_t> h_codes2(static_cast<size_t>(N2) * K2);
    std::vector<float> h_scales2(static_cast<size_t>(num_nb2) * num_kb2);
    for (auto& c : h_codes2) c = random_fp8_weight(rng);
    for (size_t i = 0; i < h_scales2.size(); ++i) {
      h_scales2[i] = (i % 7 == 0) ? 1e-5f : sc_dist(rng);
    }
    std::vector<uint8_t> h_qpn8_2(h_codes2.size(), 0);
    const int g2 = K2 / 16;
    for (int row = 0; row < N2; ++row) {
      const int tile = row / 32;
      const int lane = qpn8_lane_from_col_host(row & 31);
      for (int lk = 0; lk < K2; ++lk) {
        const int group = lk / 16;
        const int pk = qpn8_physical_k_host(lk & 15);
        h_qpn8_2[(((static_cast<size_t>(tile) * g2 + group) * 32 + lane) * 16 +
                  pk)] = h_codes2[static_cast<size_t>(row) * K2 + lk];
      }
    }
    std::vector<half> h_in2(static_cast<size_t>(M2) * K2);
    for (auto& v : h_in2) v = f32_to_h(act_dist(rng));
    std::vector<double> ref2(static_cast<size_t>(M2) * N2, 0.0);
    for (int i = 0; i < M2; ++i) {
      for (int j = 0; j < N2; ++j) {
        double acc = 0.0;
        for (int p = 0; p < K2; ++p) {
          const double sc =
              h_scales2[static_cast<size_t>(j / bn2) * num_kb2 + (p / bk2)];
          acc += h_to_f64(h_in2[static_cast<size_t>(i) * K2 + p]) *
                 fp8_e4m3_host_to_f64(
                     h_codes2[static_cast<size_t>(j) * K2 + p]) *
                 sc;
        }
        ref2[static_cast<size_t>(i) * N2 + j] = acc;
      }
    }
    DevBuf d_q2(sess, h_qpn8_2.size());
    DevBuf d_s2(sess, h_scales2.size() * sizeof(float));
    DevBuf d_i2(sess, h_in2.size() * sizeof(half));
    DevBuf d_o2(sess, static_cast<size_t>(M2) * N2 * sizeof(half));
    DevBuf d_w2(sess, static_cast<size_t>(96) * K2 * sizeof(half));
    CHECK_OK(copy_h2d(d_q2.ptr, h_qpn8_2, stream));
    CHECK_OK(copy_h2d(d_s2.ptr, h_scales2, stream));
    CHECK_OK(copy_h2d(d_i2.ptr, h_in2, stream));
    OnecatGemmFp8Desc desc2{};
    desc2.input = d_i2.ptr;
    desc2.weight_codes = d_q2.ptr;
    desc2.weight_scales = d_s2.ptr;
    desc2.output = d_o2.ptr;
    desc2.workspace = d_w2.ptr;
    desc2.workspace_bytes = d_w2.bytes;
    desc2.m = M2;
    desc2.n = N2;
    desc2.k = K2;
    desc2.block_n = bn2;
    desc2.block_k = bk2;
    desc2.layout = ONECAT_LAYOUT_FP8_QPN8;
    CHECK_OK(onecat_gemm_fp8(sess, &desc2, stream));
    std::vector<half> h_o2(ref2.size());
    CHECK_OK(copy_d2h(h_o2, d_o2.ptr, stream));
    std::vector<double> got2(ref2.size());
    for (size_t i = 0; i < ref2.size(); ++i) got2[i] = h_to_f64(h_o2[i]);
    check_metrics("fp8_gemm QPN8 KN-LtNN 32x32 N=288 K=272 M=300",
                  compare_f64(ref2, got2), 4e-2, 0.9999);
  }

  // Roofline benchmark: FP8 Block 128x128 Decode M=1 & Prefill M=512
  // (4096x4096).
  {
    const int BN = 4096, BK = 4096;
    DevBuf d_in(sess, static_cast<size_t>(512) * BK * sizeof(half));
    DevBuf d_wc(sess, static_cast<size_t>(BN) * BK);
    DevBuf d_sc(sess,
                static_cast<size_t>(BN / 128) * (BK / 128) * sizeof(float));
    DevBuf d_out(sess, static_cast<size_t>(512) * BN * sizeof(half));
    DevBuf d_pf_ws(sess, 32u * 1024u * 1024u);
    CHECK_OK(onecat_memset_async(d_in.ptr, 0, d_in.bytes, stream));
    CHECK_OK(onecat_memset_async(d_wc.ptr, 0, d_wc.bytes, stream));
    CHECK_OK(onecat_memset_async(d_sc.ptr, 0, d_sc.bytes, stream));

    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    OnecatGemmFp8Desc d1{d_in.ptr,
                         d_wc.ptr,
                         d_sc.ptr,
                         nullptr,
                         d_out.ptr,
                         d_pf_ws.ptr,
                         d_pf_ws.bytes,
                         1,
                         BN,
                         BK,
                         128,
                         128,
                         ONECAT_LAYOUT_FP8_BLOCK32};
    for (int i = 0; i < 5; ++i) CHECK_OK(onecat_gemm_fp8(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 50; ++i) CHECK_OK(onecat_gemm_fp8(sess, &d1, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_dec = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_dec));
    const double gbs = (static_cast<double>(BN) * BK * 50.0) / (us_dec * 1e3);

    OnecatGemmFp8Desc d512 = d1;
    d512.m = 512;
    for (int i = 0; i < 3; ++i) CHECK_OK(onecat_gemm_fp8(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < 20; ++i) CHECK_OK(onecat_gemm_fp8(sess, &d512, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float us_pf = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_pf));
    const double tflops = (2.0 * 512.0 * BN * BK * 20.0) / (us_pf * 1e6);

    std::printf(
        "[PERF] fp8_block   M=1 (4096x4096): %.1f GB/s | M=512: %.2f TFLOPS\n",
        gbs, tflops);
    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }
  return true;
}

// ============================================================================
// Test 5: Embedding, RMSNorm (std/gemma), FusedAddRMSNorm, GatedRMSNorm,
//         SiLU*Mul (no-limit & limit=10), SigmoidMul, Add
// ============================================================================

bool test_norm_and_activations(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(4004);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // 5a. Embedding lookup (including OOB safety check)
  {
    const int V = 128, H = 512, T = 6;
    std::vector<half> h_tab(static_cast<size_t>(V) * H);
    for (auto& v : h_tab) v = f32_to_h(dist(rng));
    std::vector<int32_t> h_ids = {0, 17, 127, -1, 128, 42};
    DevBuf d_tab(sess, h_tab.size() * sizeof(half));
    DevBuf d_ids(sess, h_ids.size() * sizeof(int32_t));
    DevBuf d_out(sess, static_cast<size_t>(T) * H * sizeof(half));
    CHECK_OK(copy_h2d(d_tab.ptr, h_tab, stream));
    CHECK_OK(copy_h2d(d_ids.ptr, h_ids, stream));

    CHECK_OK(
        onecat_embedding_lookup_fp16(static_cast<const int32_t*>(d_ids.ptr),
                                     d_tab.ptr, d_out.ptr, T, H, V, stream));
    std::vector<half> h_out(static_cast<size_t>(T) * H);
    CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

    std::vector<double> ref(h_out.size(), 0.0), got(h_out.size(), 0.0);
    for (int t = 0; t < T; ++t) {
      for (int c = 0; c < H; ++c) {
        const size_t idx = static_cast<size_t>(t) * H + c;
        got[idx] = h_to_f64(h_out[idx]);
        if (h_ids[t] >= 0 && h_ids[t] < V) {
          ref[idx] = h_to_f64(h_tab[static_cast<size_t>(h_ids[t]) * H + c]);
        }
      }
    }
    check_metrics("embedding_lookup_fp16 (with OOB guard)",
                  compare_f64(ref, got), 0.0, 1.0);
  }

  // 5b. RMSNorm & FusedAddRMSNorm (std & Gemma 1+w)
  for (int g_i = 0; g_i < 2; ++g_i) {
    const bool gemma = (g_i == 1);
    const int T = 8, H = 1024;
    const float eps = 1e-6f;
    std::vector<half> h_x(static_cast<size_t>(T) * H);
    std::vector<half> h_r(static_cast<size_t>(T) * H);
    std::vector<half> h_w(H);
    for (auto& v : h_x) v = f32_to_h(dist(rng));
    for (auto& v : h_r) v = f32_to_h(dist(rng));
    for (auto& v : h_w) v = f32_to_h(dist(rng) * 0.5f);

    DevBuf d_x(sess, h_x.size() * sizeof(half));
    DevBuf d_r(sess, h_r.size() * sizeof(half));
    DevBuf d_w(sess, h_w.size() * sizeof(half));
    DevBuf d_o(sess, h_x.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));

    OnecatRmsNormDesc rn_desc{};
    rn_desc.input = d_x.ptr;
    rn_desc.weight = d_w.ptr;
    rn_desc.output = d_o.ptr;
    rn_desc.num_tokens = T;
    rn_desc.hidden_size = H;
    rn_desc.eps = eps;
    rn_desc.gemma_style = gemma;
    CHECK_OK(onecat_rms_norm_fp16(&rn_desc, stream));
    std::vector<half> h_o(h_x.size());
    CHECK_OK(copy_d2h(h_o, d_o.ptr, stream));

    std::vector<double> ref(h_x.size()), got(h_x.size());
    for (int t = 0; t < T; ++t) {
      double ss = 0.0;
      for (int c = 0; c < H; ++c) {
        const double v = h_to_f64(h_x[static_cast<size_t>(t) * H + c]);
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / H + static_cast<double>(eps));
      for (int c = 0; c < H; ++c) {
        const size_t idx = static_cast<size_t>(t) * H + c;
        const double w_eff =
            gemma ? (1.0 + h_to_f64(h_w[c])) : h_to_f64(h_w[c]);
        ref[idx] = h_to_f64(h_x[idx]) * inv * w_eff;
        got[idx] = h_to_f64(h_o[idx]);
      }
    }
    check_metrics(gemma ? "rms_norm_fp16 (gemma 1+w)" : "rms_norm_fp16 (std)",
                  compare_f64(ref, got), 5e-3, 0.99999);

    // Fused add + rms_norm
    CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
    CHECK_OK(copy_h2d(d_r.ptr, h_r, stream));
    OnecatRmsNormDesc farn_desc{};
    farn_desc.hidden_inout = d_x.ptr;
    farn_desc.residual_inout = d_r.ptr;
    farn_desc.weight = d_w.ptr;
    farn_desc.num_tokens = T;
    farn_desc.hidden_size = H;
    farn_desc.eps = eps;
    farn_desc.gemma_style = gemma;
    CHECK_OK(onecat_fused_add_rms_norm_fp16(&farn_desc, stream));
    std::vector<half> h_x_out(h_x.size()), h_r_out(h_r.size());
    CHECK_OK(copy_d2h(h_x_out, d_x.ptr, stream));
    CHECK_OK(copy_d2h(h_r_out, d_r.ptr, stream));

    std::vector<double> ref_h(h_x.size()), got_h(h_x.size());
    std::vector<double> ref_res(h_r.size()), got_res(h_r.size());
    for (int t = 0; t < T; ++t) {
      double ss = 0.0;
      for (int c = 0; c < H; ++c) {
        const size_t idx = static_cast<size_t>(t) * H + c;
        const half r_new = f32_to_h(h_to_f32(h_x[idx]) + h_to_f32(h_r[idx]));
        ref_res[idx] = h_to_f64(r_new);
        got_res[idx] = h_to_f64(h_r_out[idx]);
        ss += ref_res[idx] * ref_res[idx];
      }
      const double inv = 1.0 / std::sqrt(ss / H + static_cast<double>(eps));
      for (int c = 0; c < H; ++c) {
        const size_t idx = static_cast<size_t>(t) * H + c;
        const double w_eff =
            gemma ? (1.0 + h_to_f64(h_w[c])) : h_to_f64(h_w[c]);
        ref_h[idx] = ref_res[idx] * inv * w_eff;
        got_h[idx] = h_to_f64(h_x_out[idx]);
      }
    }
    check_metrics(gemma ? "fused_add_rms_norm residual (gemma)"
                        : "fused_add_rms_norm residual (std)",
                  compare_f64(ref_res, got_res), 1e-4, 1.0);
    check_metrics(gemma ? "fused_add_rms_norm hidden (gemma)"
                        : "fused_add_rms_norm hidden (std)",
                  compare_f64(ref_h, got_h), 5e-3, 0.99999);
  }

  // 5c. Gated RMSNorm (head_dim=128 exact & head_dim=64 generic, std & gemma)
  for (int d_case = 0; d_case < 2; ++d_case) {
    const int T = 4, NH = 16, D = (d_case == 0) ? 128 : 64;
    const bool gemma = (d_case == 1);
    const float eps = 1e-6f;
    const size_t numel = static_cast<size_t>(T) * NH * D;
    std::vector<half> h_x(numel), h_z(numel), h_w(D);
    for (auto& v : h_x) v = f32_to_h(dist(rng));
    for (auto& v : h_z) v = f32_to_h(dist(rng));
    for (auto& v : h_w) v = f32_to_h(dist(rng) * 0.5f);

    DevBuf d_x(sess, numel * sizeof(half));
    DevBuf d_z(sess, numel * sizeof(half));
    DevBuf d_w(sess, D * sizeof(half));
    DevBuf d_o(sess, numel * sizeof(half));
    CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
    CHECK_OK(copy_h2d(d_z.ptr, h_z, stream));
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));

    OnecatRmsNormDesc grn_desc{};
    grn_desc.input = d_x.ptr;
    grn_desc.gate_z = d_z.ptr;
    grn_desc.weight = d_w.ptr;
    grn_desc.output = d_o.ptr;
    grn_desc.num_tokens = T;
    grn_desc.num_heads = NH;
    grn_desc.hidden_size = D;
    grn_desc.eps = eps;
    grn_desc.gemma_style = gemma;
    CHECK_OK(onecat_rms_norm_gated_fp16(&grn_desc, stream));
    std::vector<half> h_o(numel);
    CHECK_OK(copy_d2h(h_o, d_o.ptr, stream));

    std::vector<double> ref(numel), got(numel);
    for (int r = 0; r < T * NH; ++r) {
      double ss = 0.0;
      for (int c = 0; c < D; ++c) {
        const double v = h_to_f64(h_x[static_cast<size_t>(r) * D + c]);
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt(ss / D + static_cast<double>(eps));
      for (int c = 0; c < D; ++c) {
        const size_t idx = static_cast<size_t>(r) * D + c;
        const double w_eff =
            gemma ? (1.0 + h_to_f64(h_w[c])) : h_to_f64(h_w[c]);
        ref[idx] =
            h_to_f64(h_x[idx]) * inv * w_eff * silu_f64(h_to_f64(h_z[idx]));
        got[idx] = h_to_f64(h_o[idx]);
      }
    }
    check_metrics(d_case == 0 ? "rms_norm_gated D=128 exact (std)"
                              : "rms_norm_gated D=64 generic (gemma)",
                  compare_f64(ref, got), 5e-3, 0.99999);
  }

  // 5d. SiLU * Mul (no limit vs limit=10.0 with values in [-18, +18])
  {
    std::uniform_real_distribution<float> wide(-18.0f, 18.0f);
    const int T = 8, I = 512;
    std::vector<half> h_gu(static_cast<size_t>(T) * 2 * I);
    for (auto& v : h_gu) v = f32_to_h(wide(rng));
    DevBuf d_gu(sess, h_gu.size() * sizeof(half));
    DevBuf d_out(sess, static_cast<size_t>(T) * I * sizeof(half));
    CHECK_OK(copy_h2d(d_gu.ptr, h_gu, stream));

    for (float lim : {0.0f, 10.0f}) {
      CHECK_OK(
          onecat_silu_and_mul_fp16(d_gu.ptr, d_out.ptr, T, I, lim, stream));
      std::vector<half> h_out(static_cast<size_t>(T) * I);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> ref(h_out.size()), got(h_out.size());
      for (int t = 0; t < T; ++t) {
        for (int c = 0; c < I; ++c) {
          double g = h_to_f64(h_gu[static_cast<size_t>(t) * 2 * I + c]);
          double u = h_to_f64(h_gu[static_cast<size_t>(t) * 2 * I + I + c]);
          apply_swiglu_limit_f64(g, u, static_cast<double>(lim));
          ref[static_cast<size_t>(t) * I + c] = silu_f64(g) * u;
          got[static_cast<size_t>(t) * I + c] =
              h_to_f64(h_out[static_cast<size_t>(t) * I + c]);
        }
      }
      check_metrics(lim > 0.0f ? "silu_and_mul_fp16 (limit=10.0)"
                               : "silu_and_mul_fp16 (no limit)",
                    compare_f64(ref, got), 0.15, 0.999999);
    }
  }

  // 5e. SigmoidMul & Add (with non-multiple-of-8 tail)
  {
    const int64_t numel = 4099;
    std::vector<half> h_a(numel), h_b(numel);
    for (int64_t i = 0; i < numel; ++i) {
      h_a[i] = f32_to_h(dist(rng));
      h_b[i] = f32_to_h(dist(rng));
    }
    DevBuf d_a(sess, numel * sizeof(half));
    DevBuf d_b(sess, numel * sizeof(half));
    DevBuf d_o(sess, numel * sizeof(half));
    CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));
    CHECK_OK(copy_h2d(d_b.ptr, h_b, stream));

    CHECK_OK(onecat_sigmoid_mul_fp16(d_a.ptr, d_b.ptr, d_o.ptr, numel, stream));
    std::vector<half> h_o(numel);
    CHECK_OK(copy_d2h(h_o, d_o.ptr, stream));
    std::vector<double> ref(numel), got(numel);
    for (int64_t i = 0; i < numel; ++i) {
      ref[i] = h_to_f64(h_a[i]) / (1.0 + std::exp(-h_to_f64(h_b[i])));
      got[i] = h_to_f64(h_o[i]);
    }
    check_metrics("sigmoid_mul_fp16 (numel=4099)", compare_f64(ref, got), 3e-3,
                  0.99999);

    CHECK_OK(onecat_add_fp16(d_a.ptr, d_b.ptr, d_o.ptr, numel, stream));
    CHECK_OK(copy_d2h(h_o, d_o.ptr, stream));
    for (int64_t i = 0; i < numel; ++i) {
      ref[i] = h_to_f64(h_a[i]) + h_to_f64(h_b[i]);
      got[i] = h_to_f64(h_o[i]);
    }
    check_metrics("add_fp16 (numel=4099)", compare_f64(ref, got), 3e-3,
                  0.99999);
  }
  return true;
}

// ============================================================================
// Test 6: MoE Router Top-K (softmax, sigmoid, sqrtsoftplus + e_score_bias)
// ============================================================================

bool test_moe_router(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(5005);
  std::uniform_real_distribution<float> ldist(-4.0f, 4.0f);
  std::uniform_real_distribution<float> bdist(-0.5f, 0.5f);

  const int T = 16, E = 128, K = 8;
  std::vector<float> h_logits_f(static_cast<size_t>(T) * E);
  std::vector<half> h_logits_h(static_cast<size_t>(T) * E);
  std::vector<float> h_bias(E);
  for (size_t i = 0; i < h_logits_f.size(); ++i) {
    const float v = ldist(rng);
    h_logits_f[i] = v;
    h_logits_h[i] = f32_to_h(v);
  }
  for (auto& b : h_bias) b = bdist(rng);

  DevBuf d_lf(sess, h_logits_f.size() * sizeof(float));
  DevBuf d_lh(sess, h_logits_h.size() * sizeof(half));
  DevBuf d_bias(sess, h_bias.size() * sizeof(float));
  DevBuf d_ids(sess, static_cast<size_t>(T) * K * sizeof(int32_t));
  DevBuf d_w(sess, static_cast<size_t>(T) * K * sizeof(float));
  CHECK_OK(copy_h2d(d_lf.ptr, h_logits_f, stream));
  CHECK_OK(copy_h2d(d_lh.ptr, h_logits_h, stream));
  CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));

  const char* sf_names[3] = {"softmax", "sigmoid", "sqrtsoftplus"};
  for (int sf = 0; sf < 3; ++sf) {
    for (int fp32_i = 0; fp32_i < 2; ++fp32_i) {
      const bool use_fp32 = (fp32_i == 1);
      const bool use_bias =
          (sf != 0);  // exercise selection bias on sigmoid & sqrtsoftplus
      const float scale_fac = (sf == 2) ? 2.5f : 1.0f;

      OnecatMoeRouterDesc desc{};
      desc.logits = use_fp32 ? d_lf.ptr : d_lh.ptr;
      desc.e_score_bias = use_bias ? d_bias.ptr : nullptr;
      desc.out_expert_ids = static_cast<int32_t*>(d_ids.ptr);
      desc.out_expert_weights = static_cast<float*>(d_w.ptr);
      desc.num_tokens = T;
      desc.num_experts = E;
      desc.top_k = K;
      desc.scoring_func = sf;
      desc.norm_topk_prob = true;
      desc.routed_scaling_factor = scale_fac;
      desc.logits_fp32 = use_fp32;

      CHECK_OK(onecat_moe_router_topk(&desc, stream));
      std::vector<int32_t> got_ids(static_cast<size_t>(T) * K);
      std::vector<float> got_w(static_cast<size_t>(T) * K);
      CHECK_OK(copy_d2h(got_ids, d_ids.ptr, stream));
      CHECK_OK(copy_d2h(got_w, d_w.ptr, stream));

      std::vector<double> ref_w(got_w.size()), got_w64(got_w.size());
      int id_mismatches = 0;

      for (int t = 0; t < T; ++t) {
        std::vector<double> sc(E), ch(E);
        if (sf == 0) {
          double mx = -1e30;
          for (int e = 0; e < E; ++e) {
            const double x = use_fp32
                                 ? static_cast<double>(h_logits_f[t * E + e])
                                 : h_to_f64(h_logits_h[t * E + e]);
            mx = std::max(mx, x);
          }
          double ssum = 0.0;
          for (int e = 0; e < E; ++e) {
            const double x = use_fp32
                                 ? static_cast<double>(h_logits_f[t * E + e])
                                 : h_to_f64(h_logits_h[t * E + e]);
            sc[e] = std::exp(x - mx);
            ssum += sc[e];
          }
          for (int e = 0; e < E; ++e) {
            sc[e] /= ssum;
            ch[e] = sc[e] + (use_bias ? h_bias[e] : 0.0);
          }
        } else if (sf == 1) {
          for (int e = 0; e < E; ++e) {
            const double x = use_fp32
                                 ? static_cast<double>(h_logits_f[t * E + e])
                                 : h_to_f64(h_logits_h[t * E + e]);
            sc[e] = 1.0 / (1.0 + std::exp(-x));
            ch[e] = sc[e] + (use_bias ? h_bias[e] : 0.0);
          }
        } else {
          for (int e = 0; e < E; ++e) {
            const double x = use_fp32
                                 ? static_cast<double>(h_logits_f[t * E + e])
                                 : h_to_f64(h_logits_h[t * E + e]);
            const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
            sc[e] = std::sqrt(std::max(sp, 0.0));
            ch[e] = sc[e] + (use_bias ? h_bias[e] : 0.0);
          }
        }
        std::vector<int> ord(E);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
          if (ch[a] != ch[b]) return ch[a] > ch[b];
          return a < b;
        });

        double wsum = 0.0;
        for (int k = 0; k < K; ++k) wsum += sc[ord[k]];
        const double denom = std::max(wsum, 1e-20);
        for (int k = 0; k < K; ++k) {
          const size_t idx = static_cast<size_t>(t) * K + k;
          if (got_ids[idx] != ord[k]) ++id_mismatches;
          ref_w[idx] = (sc[ord[k]] / denom) * static_cast<double>(scale_fac);
          got_w64[idx] = static_cast<double>(got_w[idx]);
        }
      }

      char label[96];
      std::snprintf(label, sizeof(label), "moe_router %s %s%s", sf_names[sf],
                    use_fp32 ? "FP32" : "FP16", use_bias ? "+bias" : "");
      CHECK_COND(id_mismatches == 0, "moe_router topk expert_ids mismatch!");
      check_metrics(label, compare_f64(ref_w, got_w64), 1e-5, 0.9999999);
    }
  }

  // Regression [P0-16a]: Large-E generic router (`smem_bytes > 96 KiB`)
  // exercises `moe_router_topk_large_e_kernel` across back-to-back top_k steps
  // (SMEM WAR + GMEM RAW before scaling) AND NaN/all-(-inf) clamping.
  {
    const int T = 4, E = 16384, K = 8;
    const float scale_fac = 2.0f;
    std::vector<float> h_logits(static_cast<size_t>(T) * E);
    for (int t = 0; t < T; ++t) {
      for (int e = 0; e < E; ++e) {
        h_logits[static_cast<size_t>(t) * E + e] = ldist(rng);
      }
    }
    DevBuf d_logits(sess, h_logits.size() * sizeof(float));
    DevBuf d_ids(sess, static_cast<size_t>(T) * K * sizeof(int32_t));
    DevBuf d_wts(sess, static_cast<size_t>(T) * K * sizeof(float));
    CHECK_OK(copy_h2d(d_logits.ptr, h_logits, stream));

    OnecatMoeRouterDesc desc{};
    desc.logits = d_logits.ptr;
    desc.e_score_bias = nullptr;
    desc.out_expert_ids = static_cast<int32_t*>(d_ids.ptr);
    desc.out_expert_weights = static_cast<float*>(d_wts.ptr);
    desc.num_tokens = T;
    desc.num_experts = E;
    desc.top_k = K;
    desc.scoring_func = 0;
    desc.norm_topk_prob = true;
    desc.routed_scaling_factor = scale_fac;
    desc.logits_fp32 = true;
    CHECK_OK(onecat_moe_router_topk(&desc, stream));

    std::vector<int32_t> got_ids(static_cast<size_t>(T) * K);
    std::vector<float> got_w(static_cast<size_t>(T) * K);
    CHECK_OK(copy_d2h(got_ids, d_ids.ptr, stream));
    CHECK_OK(copy_d2h(got_w, d_wts.ptr, stream));

    std::vector<double> ref_w(got_w.size()), got_w64(got_w.size());
    int id_mismatches = 0;
    for (int t = 0; t < T; ++t) {
      double mx = -1e30;
      for (int e = 0; e < E; ++e) {
        mx = std::max(mx, static_cast<double>(h_logits[static_cast<size_t>(t) * E + e]));
      }
      std::vector<double> sc(E);
      double ssum = 0.0;
      for (int e = 0; e < E; ++e) {
        sc[e] = std::exp(static_cast<double>(h_logits[static_cast<size_t>(t) * E + e]) - mx);
        ssum += sc[e];
      }
      for (int e = 0; e < E; ++e) sc[e] /= ssum;
      std::vector<int> ord(E);
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                        [&](int a, int b) {
                          if (sc[a] != sc[b]) return sc[a] > sc[b];
                          return a < b;
                        });
      double wsum = 0.0;
      for (int k = 0; k < K; ++k) wsum += sc[ord[k]];
      for (int k = 0; k < K; ++k) {
        const size_t idx = static_cast<size_t>(t) * K + k;
        if (got_ids[idx] != ord[k]) ++id_mismatches;
        ref_w[idx] = (sc[ord[k]] / std::max(wsum, 1e-20)) * scale_fac;
        got_w64[idx] = static_cast<double>(got_w[idx]);
      }
    }
    CHECK_COND(id_mismatches == 0,
               "moe_router_topk_large_e expert_ids mismatch!");
    check_metrics("moe_router large-E=16384 FP32",
                  compare_f64(ref_w, got_w64), 1e-5, 0.999999);

    // All-NaN logits must clamp expert IDs into [0, E) instead of emitting E.
    std::fill(h_logits.begin(), h_logits.end(),
              std::numeric_limits<float>::quiet_NaN());
    CHECK_OK(copy_h2d(d_logits.ptr, h_logits, stream));
    CHECK_OK(onecat_moe_router_topk(&desc, stream));
    CHECK_OK(copy_d2h(got_ids, d_ids.ptr, stream));
    for (int32_t id : got_ids) {
      CHECK_COND(id >= 0 && id < E,
                 "moe_router_topk_large_e NaN id out of bounds!");
    }
  }

  // Regression [P0-16b]: Generic `onecat_moe_router_plan_shared_up`
  // (non-flagship dims -> exercises `moe_shared_up_silu_generic_kernel`,
  // `moe_router_logits_generic_kernel`, and
  // `moe_router_plan_from_logits_generic_kernel`) + 16-bit slot overflow guard.
  {
    const int T = 4, E = 16, H = 128, SI = 32, K = 4;
    const int S = T * K;
    const int max_groups = std::min(S, E);
    std::vector<half> h_x(static_cast<size_t>(T) * H);
    std::vector<half> h_rw(static_cast<size_t>(E) * H);
    std::vector<half> h_sw(static_cast<size_t>(2 * SI) * H);
    for (auto& v : h_x) v = f32_to_h(ldist(rng) * 0.2f);
    for (auto& v : h_rw) v = f32_to_h(ldist(rng) * 0.2f);
    for (auto& v : h_sw) v = f32_to_h(ldist(rng) * 0.2f);

    DevBuf d_x(sess, h_x.size() * sizeof(half));
    DevBuf d_rw(sess, h_rw.size() * sizeof(half));
    DevBuf d_sw(sess, h_sw.size() * sizeof(half));
    DevBuf d_rout(sess, static_cast<size_t>(T) * E * sizeof(half));
    DevBuf d_sout(sess, static_cast<size_t>(T) * SI * sizeof(half));
    DevBuf d_w(sess, static_cast<size_t>(S) * sizeof(float));
    DevBuf d_perm(sess, static_cast<size_t>(S) * sizeof(int32_t));
    DevBuf d_gids(sess, static_cast<size_t>(max_groups) * sizeof(int32_t));
    DevBuf d_goff(sess, static_cast<size_t>(max_groups + 1) * sizeof(int32_t));
    CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
    CHECK_OK(copy_h2d(d_rw.ptr, h_rw, stream));
    CHECK_OK(copy_h2d(d_sw.ptr, h_sw, stream));

    OnecatMoeRouterPlanDesc pdesc{};
    pdesc.x = d_x.ptr;
    pdesc.rw_packed = d_rw.ptr;
    pdesc.sw_packed = d_sw.ptr;
    pdesc.router_out = d_rout.ptr;
    pdesc.shared_out = d_sout.ptr;
    pdesc.weights = static_cast<float*>(d_w.ptr);
    pdesc.perm = static_cast<int32_t*>(d_perm.ptr);
    pdesc.gids = static_cast<int32_t*>(d_gids.ptr);
    pdesc.goff = static_cast<int32_t*>(d_goff.ptr);
    pdesc.num_tokens = T;
    pdesc.num_experts = E;
    pdesc.hidden_size = H;
    pdesc.shared_inter = SI;
    pdesc.top_k = K;
    CHECK_OK(onecat_moe_router_plan_shared_up(&pdesc, stream));

    std::vector<half> got_sout(static_cast<size_t>(T) * SI);
    std::vector<float> got_w(S);
    std::vector<int32_t> got_perm(S), got_gids(max_groups),
        got_goff(max_groups + 1);
    CHECK_OK(copy_d2h(got_sout, d_sout.ptr, stream));
    CHECK_OK(copy_d2h(got_w, d_w.ptr, stream));
    CHECK_OK(copy_d2h(got_perm, d_perm.ptr, stream));
    CHECK_OK(copy_d2h(got_gids, d_gids.ptr, stream));
    CHECK_OK(copy_d2h(got_goff, d_goff.ptr, stream));

    // Verify shared_out against CPU FP64 reference.
    std::vector<double> ref_sout(got_sout.size()), got_sout64(got_sout.size());
    for (int t = 0; t < T; ++t) {
      for (int c = 0; c < SI; ++c) {
        double g = 0.0, u = 0.0;
        for (int d = 0; d < H; ++d) {
          const double xv = h_to_f64(h_x[static_cast<size_t>(t) * H + d]);
          g += xv * h_to_f64(h_sw[static_cast<size_t>(c) * H + d]);
          u += xv * h_to_f64(h_sw[static_cast<size_t>(c + SI) * H + d]);
        }
        ref_sout[static_cast<size_t>(t) * SI + c] =
            (g / (1.0 + std::exp(-g))) * u;
        got_sout64[static_cast<size_t>(t) * SI + c] =
            h_to_f64(got_sout[static_cast<size_t>(t) * SI + c]);
      }
    }
    check_metrics("moe_router_plan_shared_up generic shared_out",
                  compare_f64(ref_sout, got_sout64), 5e-3, 0.9999);

    // Also verify exact router_out logits produced by fused HMMA generic kernel
    // and Flash-Next multi-row-block shape (T=10, E=512, H=2560, SI=160, K=10).
    {
      std::vector<half> got_rout(static_cast<size_t>(T) * E);
      CHECK_OK(copy_d2h(got_rout, d_rout.ptr, stream));
      std::vector<double> ref_rout(got_rout.size()), got_rout64(got_rout.size());
      for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
          double acc = 0.0;
          for (int d = 0; d < H; ++d) {
            acc += h_to_f64(h_x[static_cast<size_t>(t) * H + d]) *
                   h_to_f64(h_rw[static_cast<size_t>(e) * H + d]);
          }
          ref_rout[static_cast<size_t>(t) * E + e] = acc;
          got_rout64[static_cast<size_t>(t) * E + e] =
              h_to_f64(got_rout[static_cast<size_t>(t) * E + e]);
        }
      }
      check_metrics("moe_router_plan_shared_up generic router_out",
                    compare_f64(ref_rout, got_rout64), 5e-3, 0.9999);
    }
    for (int FT : {8, 10}) {
      const int FE = 512, FH = 2560, FSI = 160, FK = 10;
      const int FS = FT * FK;
      const int fmg = std::min(FS, FE);
      std::vector<half> fx(static_cast<size_t>(FT) * FH);
      std::vector<half> frw(static_cast<size_t>(FE) * FH);
      std::vector<half> fsw(static_cast<size_t>(2 * FSI) * FH);
      for (auto& v : fx) v = f32_to_h(ldist(rng) * 0.05f);
      for (auto& v : frw) v = f32_to_h(ldist(rng) * 0.05f);
      for (auto& v : fsw) v = f32_to_h(ldist(rng) * 0.05f);
      DevBuf d_fx(sess, fx.size() * sizeof(half));
      DevBuf d_frw(sess, frw.size() * sizeof(half));
      DevBuf d_fsw(sess, fsw.size() * sizeof(half));
      DevBuf d_frout(sess, static_cast<size_t>(FT) * FE * sizeof(half));
      DevBuf d_fsout(sess, static_cast<size_t>(FT) * FSI * sizeof(half));
      DevBuf d_fw(sess, static_cast<size_t>(FS) * sizeof(float));
      DevBuf d_fperm(sess, static_cast<size_t>(FS) * sizeof(int32_t));
      DevBuf d_fgids(sess, static_cast<size_t>(fmg) * sizeof(int32_t));
      DevBuf d_fgoff(sess, static_cast<size_t>(fmg + 1) * sizeof(int32_t));
      CHECK_OK(copy_h2d(d_fx.ptr, fx, stream));
      CHECK_OK(copy_h2d(d_frw.ptr, frw, stream));
      CHECK_OK(copy_h2d(d_fsw.ptr, fsw, stream));
      OnecatMoeRouterPlanDesc fd{};
      fd.x = d_fx.ptr;
      fd.rw_packed = d_frw.ptr;
      fd.sw_packed = d_fsw.ptr;
      fd.router_out = d_frout.ptr;
      fd.shared_out = d_fsout.ptr;
      fd.weights = static_cast<float*>(d_fw.ptr);
      fd.perm = static_cast<int32_t*>(d_fperm.ptr);
      fd.gids = static_cast<int32_t*>(d_fgids.ptr);
      fd.goff = static_cast<int32_t*>(d_fgoff.ptr);
      fd.num_tokens = FT;
      fd.num_experts = FE;
      fd.hidden_size = FH;
      fd.shared_inter = FSI;
      fd.top_k = FK;
      CHECK_OK(onecat_moe_router_plan_shared_up(&fd, stream));
      std::vector<half> got_fsout(static_cast<size_t>(FT) * FSI);
      std::vector<half> got_frout(static_cast<size_t>(FT) * FE);
      std::vector<float> got_fw(static_cast<size_t>(FS));
      std::vector<int32_t> got_fperm(static_cast<size_t>(FS));
      std::vector<int32_t> got_fgids(static_cast<size_t>(fmg));
      std::vector<int32_t> got_fgoff(static_cast<size_t>(fmg + 1));
      CHECK_OK(copy_d2h(got_fsout, d_fsout.ptr, stream));
      CHECK_OK(copy_d2h(got_frout, d_frout.ptr, stream));
      CHECK_OK(copy_d2h(got_fw, d_fw.ptr, stream));
      CHECK_OK(copy_d2h(got_fperm, d_fperm.ptr, stream));
      CHECK_OK(copy_d2h(got_fgids, d_fgids.ptr, stream));
      CHECK_OK(copy_d2h(got_fgoff, d_fgoff.ptr, stream));
      std::vector<double> ref_fs(got_fsout.size()), got_fs(got_fsout.size());
      for (int t = 0; t < FT; ++t) {
        for (int c = 0; c < FSI; ++c) {
          double g = 0.0, u = 0.0;
          for (int d = 0; d < FH; ++d) {
            const double xv = h_to_f64(fx[static_cast<size_t>(t) * FH + d]);
            g += xv * h_to_f64(fsw[static_cast<size_t>(c) * FH + d]);
            u += xv * h_to_f64(fsw[static_cast<size_t>(c + FSI) * FH + d]);
          }
          ref_fs[static_cast<size_t>(t) * FSI + c] =
              (g / (1.0 + std::exp(-g))) * u;
          got_fs[static_cast<size_t>(t) * FSI + c] =
              h_to_f64(got_fsout[static_cast<size_t>(t) * FSI + c]);
        }
      }
      check_metrics("moe_router_plan_shared_up flash_next shared_out",
                    compare_f64(ref_fs, got_fs), 5e-3, 0.9999);
      std::vector<double> ref_fr(got_frout.size()), got_fr(got_frout.size());
      for (int t = 0; t < FT; ++t) {
        for (int e = 0; e < FE; ++e) {
          double acc = 0.0;
          for (int d = 0; d < FH; ++d) {
            acc += h_to_f64(fx[static_cast<size_t>(t) * FH + d]) *
                   h_to_f64(frw[static_cast<size_t>(e) * FH + d]);
          }
          ref_fr[static_cast<size_t>(t) * FE + e] = acc;
          got_fr[static_cast<size_t>(t) * FE + e] =
              h_to_f64(got_frout[static_cast<size_t>(t) * FE + e]);
        }
      }
      check_metrics("moe_router_plan_shared_up flash_next router_out",
                    compare_f64(ref_fr, got_fr), 5e-3, 0.9999);
      CHECK_COND(got_fgoff[0] == 0 && got_fgoff[fmg] == FS,
                 "moe_router_plan flash_next goff endpoints invalid");
      std::vector<int> fseen(FS, 0);
      for (int g = 0; g < fmg; ++g) {
        CHECK_COND(got_fgoff[g] <= got_fgoff[g + 1],
                   "moe_router_plan flash_next goff not monotonic");
        if (got_fgoff[g] < got_fgoff[g + 1]) {
          CHECK_COND(got_fgids[g] >= 0 && got_fgids[g] < FE,
                     "moe_router_plan flash_next gid out of bounds");
        }
      }
      for (int i = 0; i < FS; ++i) {
        CHECK_COND(got_fperm[i] >= 0 && got_fperm[i] < FS,
                   "moe_router_plan flash_next perm out of bounds");
        fseen[got_fperm[i]]++;
      }
      for (int i = 0; i < FS; ++i) {
        CHECK_COND(fseen[i] == 1,
                   "moe_router_plan flash_next perm is not a bijection");
      }
      for (int t = 0; t < FT; ++t) {
        double wsum = 0.0;
        for (int k = 0; k < FK; ++k) wsum += got_fw[t * FK + k];
        CHECK_COND(std::fabs(wsum - 1.0) < 1e-4,
                   "moe_router_plan flash_next weights must sum to 1");
      }
    }

    // Verify perm is a valid permutation of 0..S-1, goff is monotonic ending at
    // S, gids are valid in [0, E), and weights per token sum to ~1.0.
    CHECK_COND(got_goff[0] == 0 && got_goff[max_groups] == S,
               "moe_router_plan generic goff endpoints invalid");
    std::vector<int> seen_slot(S, 0);
    for (int g = 0; g < max_groups; ++g) {
      CHECK_COND(got_goff[g] <= got_goff[g + 1],
                 "moe_router_plan generic goff not monotonic");
      CHECK_COND(got_gids[g] >= 0 && got_gids[g] < E,
                 "moe_router_plan generic gid out of bounds");
    }
    for (int i = 0; i < S; ++i) {
      CHECK_COND(got_perm[i] >= 0 && got_perm[i] < S,
                 "moe_router_plan generic perm out of bounds");
      seen_slot[got_perm[i]]++;
    }
    for (int i = 0; i < S; ++i) {
      CHECK_COND(seen_slot[i] == 1,
                 "moe_router_plan generic perm is not a bijection");
    }
    for (int t = 0; t < T; ++t) {
      double wsum = 0.0;
      for (int k = 0; k < K; ++k) wsum += got_w[t * K + k];
      CHECK_COND(std::fabs(wsum - 1.0) < 1e-4,
                 "moe_router_plan generic normalized weights must sum to 1");
    }

    // 16-bit packing guard: total_slots > 65535 must return INVALID_ARG.
    OnecatMoeRouterPlanDesc oob_desc = pdesc;
    oob_desc.num_tokens = 20000;
    oob_desc.top_k = 4;  // 80000 > 65535
    CHECK_COND(onecat_moe_router_plan_shared_up(&oob_desc, stream) ==
                   ONECAT_ERR_INVALID_ARG,
               "moe_router_plan generic must reject total_slots > 65535");
  }
  return true;
}

// ============================================================================
// Test 7: Fused MoE (FP8_BLOCK32, NVFP4_RAW, NVFP4_QPN2, MXFP4_V41)
//         Tests BOTH Decode (M=4) & Prefill Grouped (M=32) + swiglu_limit=10.0!
// ============================================================================

bool test_moe_fused(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(6006);
  std::uniform_real_distribution<float> act_dist(-0.6f, 0.6f);
  std::uniform_real_distribution<float> sc_dist(0.05f, 0.3f);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  const int E = 8, top_k = 2, H = 128, I = 64;
  const int ms[2] = {4, 32};  // M=4 (Decode), M=32 (Prefill Grouped!)

  DevBuf d_ws(sess, 4u * 1024u * 1024u);

  auto run_cpu_moe =
      [&](const std::vector<half>& h_in, const std::vector<double>& w13_f64,
          const std::vector<double>& w2_f64, const std::vector<int32_t>& eids,
          const std::vector<float>& ews, int M,
          double swiglu_limit) -> std::vector<double> {
    std::vector<double> out(static_cast<size_t>(M) * H, 0.0);
    for (int t = 0; t < M; ++t) {
      for (int k = 0; k < top_k; ++k) {
        const int e = eids[t * top_k + k];
        const double wt = static_cast<double>(ews[t * top_k + k]);
        std::vector<double> inter(I, 0.0);
        for (int j = 0; j < I; ++j) {
          double g = 0.0, u = 0.0;
          for (int p = 0; p < H; ++p) {
            const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
            g += x * w13_f64[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
            u +=
                x * w13_f64[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
          }
          apply_swiglu_limit_f64(g, u, swiglu_limit);
          inter[j] = silu_f64(g) * u;
        }
        for (int o = 0; o < H; ++o) {
          double y = 0.0;
          for (int j = 0; j < I; ++j) {
            y += inter[j] * w2_f64[(static_cast<size_t>(e) * H + o) * I + j];
          }
          out[static_cast<size_t>(t) * H + o] += y * wt;
        }
      }
    }
    return out;
  };

  auto make_routing = [&](int M, std::vector<int32_t>& eids,
                          std::vector<float>& ews) {
    eids.resize(static_cast<size_t>(M) * top_k);
    ews.resize(static_cast<size_t>(M) * top_k);
    std::uniform_int_distribution<int> ed(0, E - 1);
    for (int t = 0; t < M; ++t) {
      int e0 = ed(rng);
      int e1 = (e0 + 1 + (t % (E - 1))) % E;
      eids[t * top_k + 0] = e0;
      eids[t * top_k + 1] = e1;
      ews[t * top_k + 0] = 0.65f;
      ews[t * top_k + 1] = 0.35f;
    }
  };

  // ---- 7a. FP8_BLOCK32 (32x32) ----
  {
    const int bn = 32, bk = 32;
    const int w13_nb = (2 * I + bn - 1) / bn, w13_kb = (H + bk - 1) / bk;
    const int w2_nb = (H + bn - 1) / bn, w2_kb = (I + bk - 1) / bk;
    std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2 * I * H);
    std::vector<float> h_s13(static_cast<size_t>(E) * w13_nb * w13_kb);
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * I);
    std::vector<float> h_s2(static_cast<size_t>(E) * w2_nb * w2_kb);
    for (auto& c : h_w13) c = random_fp8_weight(rng);
    for (auto& s : h_s13) s = sc_dist(rng);
    for (auto& c : h_w2) c = random_fp8_weight(rng);
    for (auto& s : h_s2) s = sc_dist(rng);

    std::vector<double> w13_ref(h_w13.size()), w2_ref(h_w2.size());
    for (int e = 0; e < E; ++e) {
      for (int r = 0; r < 2 * I; ++r)
        for (int p = 0; p < H; ++p) {
          const size_t idx = (static_cast<size_t>(e) * (2 * I) + r) * H + p;
          const float sc =
              h_s13[(static_cast<size_t>(e) * w13_nb + r / bn) * w13_kb +
                    p / bk];
          w13_ref[idx] = fp8_e4m3_host_to_f64(h_w13[idx]) * sc;
        }
      for (int r = 0; r < H; ++r)
        for (int p = 0; p < I; ++p) {
          const size_t idx = (static_cast<size_t>(e) * H + r) * I + p;
          const float sc =
              h_s2[(static_cast<size_t>(e) * w2_nb + r / bn) * w2_kb + p / bk];
          w2_ref[idx] = fp8_e4m3_host_to_f64(h_w2[idx]) * sc;
        }
    }

    DevBuf d_w13(sess, h_w13.size()), d_s13(sess, h_s13.size() * sizeof(float));
    DevBuf d_w2(sess, h_w2.size()), d_s2(sess, h_s2.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_w13.ptr, h_w13, stream));
    CHECK_OK(copy_h2d(d_s13.ptr, h_s13, stream));
    CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));
    CHECK_OK(copy_h2d(d_s2.ptr, h_s2, stream));

    for (int M : ms) {
      std::vector<half> h_in(static_cast<size_t>(M) * H);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng));
      std::vector<int32_t> eids;
      std::vector<float> ews;
      make_routing(M, eids, ews);

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      OnecatMoeFusedDesc desc{};
      desc.hidden_states = d_in.ptr;
      desc.w13_codes = d_w13.ptr;
      desc.w13_scales = d_s13.ptr;
      desc.w2_codes = d_w2.ptr;
      desc.w2_scales = d_s2.ptr;
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = M;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.swiglu_limit = 0.0f;
      desc.layout = ONECAT_LAYOUT_FP8_BLOCK32;
      desc.block_n = bn;
      desc.block_k = bk;

      CHECK_OK(onecat_moe_fused_forward(sess, &desc, stream));
      std::vector<half> h_out(static_cast<size_t>(M) * H);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(h_out.size());
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
      const auto ref = run_cpu_moe(h_in, w13_ref, w2_ref, eids, ews, M, 0.0);

      char label[96];
      std::snprintf(label, sizeof(label), "moe_fused FP8_BLOCK32 M=%d", M);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));
      check_metrics(label, compare_f64(ref, got), 5e-3 * ref_max + 2e-2,
                    0.9999);
    }
  }

  // ---- 7b. NVFP4_RAW & NVFP4_QPN2 (with swiglu_limit=10.0) ----
  {
    std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2 * I * (H / 2));
    std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2 * I * (H / 16));
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16));
    for (auto& b : h_w13) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s13) s = random_fp8_pos_scale(rng);
    for (auto& b : h_w2) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s2) s = random_fp8_pos_scale(rng);

    std::vector<double> w13_ref(static_cast<size_t>(E) * 2 * I * H);
    std::vector<double> w2_ref(static_cast<size_t>(E) * H * I);
    for (int e = 0; e < E; ++e) {
      for (int r = 0; r < 2 * I; ++r)
        for (int g = 0; g < H / 16; ++g) {
          const double sc = fp8_e4m3_host_to_f64(
              h_s13[(static_cast<size_t>(e) * 2 * I + r) * (H / 16) + g]);
          for (int i = 0; i < 8; ++i) {
            const uint8_t byte =
                h_w13[(static_cast<size_t>(e) * 2 * I + r) * (H / 2) + g * 8 +
                      i];
            const size_t base =
                (static_cast<size_t>(e) * 2 * I + r) * H + g * 16 + 2 * i;
            w13_ref[base + 0] = kE2M1Host[byte & 0x0Fu] * sc;
            w13_ref[base + 1] = kE2M1Host[(byte >> 4) & 0x0Fu] * sc;
          }
        }
      for (int r = 0; r < H; ++r)
        for (int g = 0; g < I / 16; ++g) {
          const double sc = fp8_e4m3_host_to_f64(
              h_s2[(static_cast<size_t>(e) * H + r) * (I / 16) + g]);
          for (int i = 0; i < 8; ++i) {
            const uint8_t byte =
                h_w2[(static_cast<size_t>(e) * H + r) * (I / 2) + g * 8 + i];
            const size_t base =
                (static_cast<size_t>(e) * H + r) * I + g * 16 + 2 * i;
            w2_ref[base + 0] = kE2M1Host[byte & 0x0Fu] * sc;
            w2_ref[base + 1] = kE2M1Host[(byte >> 4) & 0x0Fu] * sc;
          }
        }
    }

    DevBuf d_w13_raw(sess, h_w13.size()), d_s13_raw(sess, h_s13.size());
    DevBuf d_w2_raw(sess, h_w2.size()), d_s2_raw(sess, h_s2.size());
    DevBuf d_w13_qpn(sess, h_w13.size()), d_s13_qpn(sess, h_s13.size());
    DevBuf d_w2_qpn(sess, h_w2.size()), d_s2_qpn(sess, h_s2.size());
    CHECK_OK(copy_h2d(d_w13_raw.ptr, h_w13, stream));
    CHECK_OK(copy_h2d(d_s13_raw.ptr, h_s13, stream));
    CHECK_OK(copy_h2d(d_w2_raw.ptr, h_w2, stream));
    CHECK_OK(copy_h2d(d_s2_raw.ptr, h_s2, stream));

    // Repack each expert to QPN2 using our production repacker.
    const size_t e_w13_c = static_cast<size_t>(2 * I) * (H / 2);
    const size_t e_w13_s = static_cast<size_t>(2 * I) * (H / 16);
    const size_t e_w2_c = static_cast<size_t>(H) * (I / 2);
    const size_t e_w2_s = static_cast<size_t>(H) * (I / 16);
    for (int e = 0; e < E; ++e) {
      CHECK_OK(onecat_repack_nvfp4_to_qpn2(
          sess, static_cast<const uint8_t*>(d_w13_raw.ptr) + e * e_w13_c,
          static_cast<const uint8_t*>(d_s13_raw.ptr) + e * e_w13_s,
          static_cast<uint8_t*>(d_w13_qpn.ptr) + e * e_w13_c,
          static_cast<uint8_t*>(d_s13_qpn.ptr) + e * e_w13_s, 2 * I, H,
          stream));
      CHECK_OK(onecat_repack_nvfp4_to_qpn2(
          sess, static_cast<const uint8_t*>(d_w2_raw.ptr) + e * e_w2_c,
          static_cast<const uint8_t*>(d_s2_raw.ptr) + e * e_w2_s,
          static_cast<uint8_t*>(d_w2_qpn.ptr) + e * e_w2_c,
          static_cast<uint8_t*>(d_s2_qpn.ptr) + e * e_w2_s, H, I, stream));
    }

    for (int M : ms) {
      std::vector<half> h_in(static_cast<size_t>(M) * H);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng) * 0.25f);
      std::vector<int32_t> eids;
      std::vector<float> ews;
      make_routing(M, eids, ews);

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      const float lim = 10.0f;
      const auto ref = run_cpu_moe(h_in, w13_ref, w2_ref, eids, ews, M, lim);

      for (int li = 0; li < 2; ++li) {
        DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
        OnecatMoeFusedDesc desc{};
        desc.hidden_states = d_in.ptr;
        desc.w13_codes = (li == 0) ? d_w13_raw.ptr : d_w13_qpn.ptr;
        desc.w13_scales = (li == 0) ? d_s13_raw.ptr : d_s13_qpn.ptr;
        desc.w2_codes = (li == 0) ? d_w2_raw.ptr : d_w2_qpn.ptr;
        desc.w2_scales = (li == 0) ? d_s2_raw.ptr : d_s2_qpn.ptr;
        desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
        desc.expert_weights = static_cast<const float*>(d_ews.ptr);
        desc.output = d_out.ptr;
        desc.workspace = d_ws.ptr;
        desc.workspace_bytes = d_ws.bytes;
        desc.num_tokens = M;
        desc.num_experts = E;
        desc.top_k = top_k;
        desc.hidden_size = H;
        desc.intermediate_size = I;
        desc.swiglu_limit = lim;
        desc.layout =
            (li == 0) ? ONECAT_LAYOUT_NVFP4_RAW : ONECAT_LAYOUT_NVFP4_QPN2;

        CHECK_OK(onecat_moe_fused_forward(sess, &desc, stream));
        std::vector<half> h_out(ref.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);

        char label[96];
        std::snprintf(label, sizeof(label), "moe_fused %s M=%d lim=10",
                      li == 0 ? "NVFP4_RAW " : "NVFP4_QPN2", M);
        // Scale max_abs tolerance gently with FP16 magnitude while enforcing
        // high cosine.
        double ref_max = 1.0;
        for (double v : ref) ref_max = std::max(ref_max, std::abs(v));
        check_metrics(label, compare_f64(ref, got), 5e-3 * ref_max + 2e-2,
                      0.9998);
      }
    }
  }

  // ---- 7c. MXFP4_V41 (UE8M0 group-32 scales + swiglu_limit=10.0) ----
  {
    std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2 * I * (H / 2));
    std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2 * I * (H / 32));
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 32));
    for (auto& b : h_w13) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s13) s = random_e8m0_scale(rng);
    for (auto& b : h_w2) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s2) s = random_e8m0_scale(rng);

    std::vector<double> w13_ref(static_cast<size_t>(E) * 2 * I * H);
    std::vector<double> w2_ref(static_cast<size_t>(E) * H * I);
    for (int e = 0; e < E; ++e) {
      for (int r = 0; r < 2 * I; ++r)
        for (int g = 0; g < H / 32; ++g) {
          const double sc = e8m0_host_to_f64(
              h_s13[(static_cast<size_t>(e) * 2 * I + r) * (H / 32) + g]);
          for (int i = 0; i < 16; ++i) {
            const uint8_t byte =
                h_w13[(static_cast<size_t>(e) * 2 * I + r) * (H / 2) + g * 16 +
                      i];
            const size_t base =
                (static_cast<size_t>(e) * 2 * I + r) * H + g * 32 + 2 * i;
            w13_ref[base + 0] = kE2M1Host[byte & 0x0Fu] * sc;
            w13_ref[base + 1] = kE2M1Host[(byte >> 4) & 0x0Fu] * sc;
          }
        }
      for (int r = 0; r < H; ++r)
        for (int g = 0; g < I / 32; ++g) {
          const double sc = e8m0_host_to_f64(
              h_s2[(static_cast<size_t>(e) * H + r) * (I / 32) + g]);
          for (int i = 0; i < 16; ++i) {
            const uint8_t byte =
                h_w2[(static_cast<size_t>(e) * H + r) * (I / 2) + g * 16 + i];
            const size_t base =
                (static_cast<size_t>(e) * H + r) * I + g * 32 + 2 * i;
            w2_ref[base + 0] = kE2M1Host[byte & 0x0Fu] * sc;
            w2_ref[base + 1] = kE2M1Host[(byte >> 4) & 0x0Fu] * sc;
          }
        }
    }

    DevBuf d_w13(sess, h_w13.size()), d_s13(sess, h_s13.size());
    DevBuf d_w2(sess, h_w2.size()), d_s2(sess, h_s2.size());
    CHECK_OK(copy_h2d(d_w13.ptr, h_w13, stream));
    CHECK_OK(copy_h2d(d_s13.ptr, h_s13, stream));
    CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));
    CHECK_OK(copy_h2d(d_s2.ptr, h_s2, stream));

    for (int M : ms) {
      std::vector<half> h_in(static_cast<size_t>(M) * H);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng) * 0.25f);
      std::vector<int32_t> eids;
      std::vector<float> ews;
      make_routing(M, eids, ews);

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      const float lim = 10.0f;
      OnecatMoeFusedDesc desc{};
      desc.hidden_states = d_in.ptr;
      desc.w13_codes = d_w13.ptr;
      desc.w13_scales = d_s13.ptr;
      desc.w2_codes = d_w2.ptr;
      desc.w2_scales = d_s2.ptr;
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = M;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.swiglu_limit = lim;
      desc.layout = ONECAT_LAYOUT_MXFP4_V41;

      CHECK_OK(onecat_moe_fused_forward(sess, &desc, stream));
      std::vector<half> h_out(static_cast<size_t>(M) * H);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(h_out.size());
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
      const auto ref = run_cpu_moe(h_in, w13_ref, w2_ref, eids, ews, M, lim);

      char label[96];
      std::snprintf(label, sizeof(label), "moe_fused MXFP4_V41 M=%d lim=10", M);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));
      check_metrics(label, compare_f64(ref, got), 5e-3 * ref_max + 2e-2,
                    0.9998);
    }
  }

  return true;
}

__global__ void block_reduce_war_stress_kernel(int32_t* out_failures,
                                               int32_t iters) {
  __shared__ float s_red[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int blk = static_cast<int>(blockIdx.x);
  int32_t local_fail = 0;
  for (int it = 0; it < iters; ++it) {
    const float v_sum = static_cast<float>((tid + it + blk) & 31);
    const float got_sum = onecat::sm70::block_reduce_sum<8>(v_sum, s_red);
    // 256 threads cover [0..31] exactly 8 times -> sum = 8 * (31 * 32 / 2) = 3968.
    if (fabsf(got_sum - 3968.0f) > 1e-3f) {
      ++local_fail;
    }
    const float v_max = static_cast<float>(tid + it * 7 + blk);
    const float got_max = onecat::sm70::block_reduce_max<8>(v_max, s_red);
    const float exp_max = static_cast<float>(255 + it * 7 + blk);
    if (fabsf(got_max - exp_max) > 1e-3f) {
      ++local_fail;
    }
  }
  if (local_fail > 0) {
    atomicAdd(out_failures, local_fail);
  }
}

bool test_block_reduce_war_stress(OnecatSession sess, OnecatStream stream) {
  CHECK_OK(onecat_session_sync(sess));
  DevBuf d_fail(sess, sizeof(int32_t));
  const std::vector<int32_t> zero(1, 0);
  CHECK_OK(copy_h2d(d_fail.ptr, zero, stream));
  CHECK_OK(onecat_session_sync(sess));

  block_reduce_war_stress_kernel<<<128, 256>>>(
      static_cast<int32_t*>(d_fail.ptr), 64);
  const cudaError_t cerr = cudaDeviceSynchronize();
  CHECK_COND(cerr == cudaSuccess,
             "block_reduce_war_stress_kernel launch/sync failed");
  std::vector<int32_t> h_fail(1, -1);
  CHECK_OK(copy_d2h(h_fail, d_fail.ptr, stream));
  CHECK_COND(h_fail[0] == 0,
             "block_reduce_sum/max back-to-back SMEM WAR race detected!");
  std::printf(
      "[PASS] block_reduce_sum/max back-to-back SMEM WAR stress "
      "(128 CTAs x 256 threads x 64 iters, 0 mismatches)\n");
  return true;
}

// ============================================================================
// Test 8: BF16 Linear (including weights > 65504!) & Dense FP16/BF16 MoE
// ============================================================================

inline uint16_t f32_to_bf16_u16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  // Round-to-nearest-even (finite inputs)
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline double bf16_u16_to_f64(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return static_cast<double>(f);
}

bool test_bf16_linear_and_dense_moe(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(8008);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  // 8a. BF16 Linear: M=1,4,8 (warp), M=16,48 (tiled SGEMM + zero-ws fallback),
  //     including BF16 weights > 65504 (which overflow FP16!) and sub-FP16 weights.
  {
    const int N = 192, K = 384;
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(N) * K);
    std::vector<double> w_f64(static_cast<size_t>(N) * K);
    for (int r = 0; r < N; ++r) {
      for (int c = 0; c < K; ++c) {
        float v = dist(rng);
        // Inject BF16 weights > FP16 max (65504) on selected cols!
        if (r == 0 && c == 0) v = 80000.0f;
        if (r == 1 && c == 7) v = -131072.0f;
        if (r == 2 && c == 13) v = 2.0e-6f;
        const uint16_t b = f32_to_bf16_u16(v);
        h_w_bf16[static_cast<size_t>(r) * K + c] = b;
        w_f64[static_cast<size_t>(r) * K + c] = bf16_u16_to_f64(b);
      }
    }
    std::vector<half> h_bias_h(N);
    std::vector<float> h_bias_f(N);
    for (int r = 0; r < N; ++r) {
      const float bv = dist(rng);
      h_bias_h[r] = f32_to_h(bv);
      h_bias_f[r] = bv;
    }

    DevBuf d_w(sess, h_w_bf16.size() * sizeof(uint16_t));
    DevBuf d_bh(sess, h_bias_h.size() * sizeof(half));
    DevBuf d_bf(sess, h_bias_f.size() * sizeof(float));
    DevBuf d_ws(sess, 4u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_w.ptr, h_w_bf16, stream));
    CHECK_OK(copy_h2d(d_bh.ptr, h_bias_h, stream));
    CHECK_OK(copy_h2d(d_bf.ptr, h_bias_f, stream));

    struct Bf16Case {
      int m;
      bool in_f32, out_f32, bias_f32, use_ws;
      float alpha;
      const char* label;
    };
    const Bf16Case cases[] = {
        {1, false, false, false, false, 1.0f, "bf16_linear M=1 (>65504) fp16"},
        {4, false, true, true, false, 0.75f, "bf16_linear M=4 (>65504) fp32"},
        {8, true, false, false, false, 1.0f, "bf16_linear M=8 in_f32->fp16"},
        {16, false, false, false, true, 1.0f, "bf16_linear M=16 SGEMM ws fp16"},
        {48, true, true, true, true, 1.25f, "bf16_linear M=48 SGEMM ws fp32"},
        {24, false, false, false, false, 1.0f, "bf16_linear M=24 zero-ws fp16"},
    };

    for (const auto& tc : cases) {
      std::vector<half> h_in_h(static_cast<size_t>(tc.m) * K);
      std::vector<float> h_in_f(static_cast<size_t>(tc.m) * K);
      for (int i = 0; i < tc.m; ++i) {
        for (int c = 0; c < K; ++c) {
          float v = dist(rng) * 0.25f;
          // Keep dot with 80000/-131072 finite in FP16 (~8.0 / ~-13.1)!
          if (c == 0 || c == 7) v = 1.0e-4f;
          h_in_h[static_cast<size_t>(i) * K + c] = f32_to_h(v);
          h_in_f[static_cast<size_t>(i) * K + c] = v;
        }
      }
      DevBuf d_in(sess, static_cast<size_t>(tc.m) * K *
                            (tc.in_f32 ? sizeof(float) : sizeof(half)));
      if (tc.in_f32)
        CHECK_OK(copy_h2d(d_in.ptr, h_in_f, stream));
      else
        CHECK_OK(copy_h2d(d_in.ptr, h_in_h, stream));

      DevBuf d_out(sess, static_cast<size_t>(tc.m) * N *
                             (tc.out_f32 ? sizeof(float) : sizeof(half)));
      OnecatGemmBf16Desc desc{};
      desc.input = d_in.ptr;
      desc.weight = d_w.ptr;
      desc.bias = tc.bias_f32 ? d_bf.ptr : d_bh.ptr;
      desc.output = d_out.ptr;
      desc.workspace = tc.use_ws ? d_ws.ptr : nullptr;
      desc.workspace_bytes = tc.use_ws ? d_ws.bytes : 0;
      desc.m = tc.m;
      desc.n = N;
      desc.k = K;
      desc.alpha = tc.alpha;
      desc.input_fp32 = tc.in_f32;
      desc.out_fp32 = tc.out_f32;
      desc.bias_fp32 = tc.bias_f32;

      CHECK_OK(onecat_gemm_bf16_forward(sess, &desc, stream));

      std::vector<double> ref(static_cast<size_t>(tc.m) * N, 0.0);
      for (int i = 0; i < tc.m; ++i) {
        for (int j = 0; j < N; ++j) {
          double acc = 0.0;
          for (int c = 0; c < K; ++c) {
            const double a =
                tc.in_f32
                    ? static_cast<double>(h_in_f[static_cast<size_t>(i) * K + c])
                    : h_to_f64(h_in_h[static_cast<size_t>(i) * K + c]);
            acc += a * w_f64[static_cast<size_t>(j) * K + c];
          }
          const double bv =
              tc.bias_f32 ? static_cast<double>(h_bias_f[j]) : h_to_f64(h_bias_h[j]);
          ref[static_cast<size_t>(i) * N + j] = acc * tc.alpha + bv;
        }
      }
      std::vector<double> got(ref.size());
      if (tc.out_f32) {
        std::vector<float> h_o(ref.size());
        CHECK_OK(copy_d2h(h_o, d_out.ptr, stream));
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_o[i];
      } else {
        std::vector<half> h_o(ref.size());
        CHECK_OK(copy_d2h(h_o, d_out.ptr, stream));
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_o[i]);
      }
      check_metrics(tc.label, compare_f64(ref, got),
                    tc.out_f32 ? 2e-3 : 2e-2, 0.99999);
    }
  }

  // 8b. Dense FP16 & BF16 MoE (`onecat_moe_dense_forward`) with swiglu_limit=10
  //     and BF16 weights > 65504.
  {
    const int M = 6, E = 8, top_k = 2, H = 128, I = 64;
    const float lim = 10.0f;
    std::vector<half> h_in(static_cast<size_t>(M) * H);
    for (int t = 0; t < M; ++t) {
      for (int c = 0; c < H; ++c) {
        h_in[static_cast<size_t>(t) * H + c] =
            f32_to_h((c == 0) ? 1.0e-4f : dist(rng) * 0.5f);
      }
    }
    std::vector<int32_t> h_eids(static_cast<size_t>(M) * top_k);
    std::vector<float> h_ews(static_cast<size_t>(M) * top_k);
    for (int t = 0; t < M; ++t) {
      h_eids[t * 2 + 0] = t % E;
      h_eids[t * 2 + 1] = (t + 3) % E;
      h_ews[t * 2 + 0] = 0.6f;
      h_ews[t * 2 + 1] = 0.4f;
    }

    DevBuf d_in(sess, h_in.size() * sizeof(half));
    DevBuf d_eids(sess, h_eids.size() * sizeof(int32_t));
    DevBuf d_ews(sess, h_ews.size() * sizeof(float));
    DevBuf d_ws(sess, static_cast<size_t>(M) * top_k * I * sizeof(half) + 256u);
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
    CHECK_OK(copy_h2d(d_eids.ptr, h_eids, stream));
    CHECK_OK(copy_h2d(d_ews.ptr, h_ews, stream));

    for (int mode = 0; mode < 2; ++mode) {
      const bool is_bf16 = (mode == 1);
      std::vector<uint16_t> w13_u16(static_cast<size_t>(E) * 2 * I * H);
      std::vector<uint16_t> w2_u16(static_cast<size_t>(E) * H * I);
      std::vector<double> w13_f64(w13_u16.size()), w2_f64(w2_u16.size());
      for (size_t i = 0; i < w13_u16.size(); ++i) {
        float v = dist(rng) * 0.5f;
        if (is_bf16 && (i % H) == 0 && (i / H) % (2 * I) == 0) v = 80000.0f;
        if (is_bf16) {
          w13_u16[i] = f32_to_bf16_u16(v);
          w13_f64[i] = bf16_u16_to_f64(w13_u16[i]);
        } else {
          half h = f32_to_h(v);
          w13_u16[i] = h_to_u16(h);
          w13_f64[i] = h_to_f64(h);
        }
      }
      for (size_t i = 0; i < w2_u16.size(); ++i) {
        float v = dist(rng) * 0.5f;
        if (is_bf16) {
          w2_u16[i] = f32_to_bf16_u16(v);
          w2_f64[i] = bf16_u16_to_f64(w2_u16[i]);
        } else {
          half h = f32_to_h(v);
          w2_u16[i] = h_to_u16(h);
          w2_f64[i] = h_to_f64(h);
        }
      }
      DevBuf d_w13(sess, w13_u16.size() * sizeof(uint16_t));
      DevBuf d_w2(sess, w2_u16.size() * sizeof(uint16_t));
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_w13.ptr, w13_u16, stream));
      CHECK_OK(copy_h2d(d_w2.ptr, w2_u16, stream));

      OnecatMoeDenseDesc desc{};
      desc.hidden_states = d_in.ptr;
      desc.w13_weight = d_w13.ptr;
      desc.w2_weight = d_w2.ptr;
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = M;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.swiglu_limit = lim;
      desc.weight_dtype = is_bf16 ? ONECAT_DTYPE_BF16 : ONECAT_DTYPE_FP16;
      desc.out_fp32 = false;
      CHECK_OK(onecat_moe_dense_forward(sess, &desc, stream));

      std::vector<half> h_out(static_cast<size_t>(M) * H);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(h_out.size()), ref(h_out.size(), 0.0);
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
      for (int t = 0; t < M; ++t) {
        for (int tk = 0; tk < top_k; ++tk) {
          const int e = h_eids[t * top_k + tk];
          const double wt = h_ews[t * top_k + tk];
          std::vector<double> inter(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int c = 0; c < H; ++c) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + c]);
              g += x * w13_f64[(static_cast<size_t>(e) * (2 * I) + j) * H + c];
              u += x *
                   w13_f64[(static_cast<size_t>(e) * (2 * I) + I + j) * H + c];
            }
            apply_swiglu_limit_f64(g, u, lim);
            inter[j] = silu_f64(g) * u;
          }
          for (int o = 0; o < H; ++o) {
            double y = 0.0;
            for (int j = 0; j < I; ++j)
              y += inter[j] * w2_f64[(static_cast<size_t>(e) * H + o) * I + j];
            ref[static_cast<size_t>(t) * H + o] += wt * y;
          }
        }
      }
      check_metrics(is_bf16 ? "moe_dense BF16 (>65504) M=6 lim=10"
                            : "moe_dense FP16 M=6 lim=10",
                    compare_f64(ref, got), 3e-2, 0.9999);
    }
  }
  return true;
}

// ============================================================================
// Test 9: INT8-QPN8 WMMA (`M=16, 32, 64`, TileCols=32/16, SplitK, SplitOut, BA)
// ============================================================================

bool test_int8_qpn8_wmma(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(9009);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  struct WmmaCase {
    int m, k;
    int n0, n1;  // n1==0 -> single output, else split-2
    int ba_n;    // >0 -> fused BA
    float alpha;
    const char* label;
  };
  const WmmaCase cases[] = {
      {16, 1024, 2560, 0, 0, 1.0f, "int8_qpn8_wmma M=16 Tile32 2560x1024"},
      {32, 1024, 1280, 0, 0, 0.5f, "int8_qpn8_wmma M=32 Tile16 1280x1024"},
      {16, 2048, 256, 0, 0, 1.0f, "int8_qpn8_wmma M=16 SplitK 256x2048"},
      {64, 1024, 1024, 512, 32, 1.0f, "int8_qpn8_wmma M=64 Split2+BA"},
      // RSI-0062 regression: odd k_blocks (K=128, 384, 1920, 2176) in
      // int8_qpn8_tile16_gen_k_kernel (M<=8) + WMMA (M=16) must execute all
      // mma.sync.aligned.m8n8k4 warp-uniformly without deadlock or accuracy loss.
      {1, 128, 256, 0, 0, 1.0f, "int8_qpn8_gen_k M=1 odd_kb1 256x128"},
      {7, 384, 512, 0, 0, 1.0f, "int8_qpn8_gen_k M=7 odd_kb3 512x384"},
      {8, 1920, 2560, 0, 0, 1.0f, "int8_qpn8_gen_k M=8 odd_kb15 2560x1920"},
      {8, 2176, 1024, 0, 0, 1.0f, "int8_qpn8_gen_k M=8 odd_kb17 1024x2176"},
      {16, 1920, 2560, 0, 0, 1.0f, "int8_qpn8_wmma M=16 odd_kb15 2560x1920"},
  };

  for (const auto& tc : cases) {
    const int total_n = tc.n0 + tc.n1;
    std::vector<half> h_a(static_cast<size_t>(tc.m) * tc.k);
    std::vector<half> h_w0(static_cast<size_t>(tc.n0) * tc.k);
    std::vector<half> h_w1(static_cast<size_t>(tc.n1) * tc.k);
    for (auto& v : h_a) v = f32_to_h(dist(rng));
    for (auto& v : h_w0) v = f32_to_h(dist(rng));
    for (auto& v : h_w1) v = f32_to_h(dist(rng));

    DevBuf d_a(sess, h_a.size() * sizeof(half));
    DevBuf d_w0(sess, h_w0.size() * sizeof(half));
    DevBuf d_w1(sess, std::max<size_t>(1, h_w1.size()) * sizeof(half));
    DevBuf d_codes(sess, static_cast<size_t>(total_n) * tc.k);
    DevBuf d_scales(
        sess, static_cast<size_t>(tc.k / 128) * total_n * sizeof(half));
    CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));
    CHECK_OK(copy_h2d(d_w0.ptr, h_w0, stream));
    if (tc.n1 > 0) CHECK_OK(copy_h2d(d_w1.ptr, h_w1, stream));

    const void* srcs[2] = {d_w0.ptr, d_w1.ptr};
    const int32_t n_list[2] = {tc.n0, tc.n1};
    const int num_outs = (tc.n1 > 0) ? 2 : 1;
    CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(
        srcs, n_list, num_outs, d_codes.ptr, d_scales.ptr, tc.k, stream));

    DevBuf d_o0(sess, static_cast<size_t>(tc.m) * tc.n0 * sizeof(half));
    DevBuf d_o1(sess,
                std::max<size_t>(1, static_cast<size_t>(tc.m) * tc.n1) *
                    sizeof(half));
    void* outs[2] = {d_o0.ptr, d_o1.ptr};

    // `ba_n` is total rows of `ba_weight` (`[ba_n, K]`), split evenly into
    // `b_out` (`[M, ba_n/2]`) and `a_out` (`[M, ba_n/2]`).
    const int half_ba = tc.ba_n / 2;
    std::vector<half> h_ba;
    DevBuf d_ba(sess, std::max<size_t>(1, static_cast<size_t>(tc.ba_n) * tc.k) *
                          sizeof(half));
    DevBuf d_bo(sess, std::max<size_t>(1, static_cast<size_t>(tc.m) * half_ba) *
                          sizeof(half));
    DevBuf d_ao(sess, std::max<size_t>(1, static_cast<size_t>(tc.m) * half_ba) *
                          sizeof(half));
    if (tc.ba_n > 0) {
      h_ba.resize(static_cast<size_t>(tc.ba_n) * tc.k);
      for (auto& v : h_ba) v = f32_to_h(dist(rng));
      CHECK_OK(copy_h2d(d_ba.ptr, h_ba, stream));
    }

    OnecatGemmInt8Qpn8Desc desc{};
    desc.a = d_a.ptr;
    desc.codes = d_codes.ptr;
    desc.scales_f16 = d_scales.ptr;
    desc.outputs = outs;
    desc.n_list = n_list;
    desc.num_outs = num_outs;
    desc.ba_weight = (tc.ba_n > 0) ? d_ba.ptr : nullptr;
    desc.b_out = (tc.ba_n > 0) ? d_bo.ptr : nullptr;
    desc.a_out = (tc.ba_n > 0) ? d_ao.ptr : nullptr;
    desc.ba_n = tc.ba_n;
    desc.m = tc.m;
    desc.k = tc.k;
    desc.alpha = tc.alpha;
    CHECK_OK(onecat_gemm_int8_qpn8_sm70(&desc, stream));

    // Verify o0 (and o1, b_out, a_out) against FP64 reference of FP16 weights.
    auto check_mat = [&](const std::vector<half>& h_w, void* d_out_ptr, int n,
                         float alpha, const char* lbl, double tol,
                         double min_cos) {
      std::vector<half> h_o(static_cast<size_t>(tc.m) * n);
      CHECK_OK(copy_d2h(h_o, d_out_ptr, stream));
      std::vector<double> ref(h_o.size(), 0.0), got(h_o.size(), 0.0);
      for (int i = 0; i < tc.m; ++i) {
        for (int j = 0; j < n; ++j) {
          double acc = 0.0;
          for (int p = 0; p < tc.k; ++p) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * tc.k + p]) *
                   h_to_f64(h_w[static_cast<size_t>(j) * tc.k + p]);
          }
          ref[static_cast<size_t>(i) * n + j] = acc * alpha;
          got[static_cast<size_t>(i) * n + j] =
              h_to_f64(h_o[static_cast<size_t>(i) * n + j]);
        }
      }
      double rmax = 1.0;
      for (double v : ref) rmax = std::max(rmax, std::abs(v));
      check_metrics(lbl, compare_f64(ref, got), tol * rmax + 5e-2, min_cos);
      return true;
    };

    if (!check_mat(h_w0, d_o0.ptr, tc.n0, tc.alpha, tc.label, 0.03, 0.9995))
      return false;
    if (tc.n1 > 0) {
      if (!check_mat(h_w1, d_o1.ptr, tc.n1, tc.alpha,
                     "int8_qpn8_wmma M=64 split out1", 0.03, 0.9995))
        return false;
    }
    if (tc.ba_n > 0) {
      std::vector<half> h_wb(h_ba.begin(),
                             h_ba.begin() + static_cast<size_t>(half_ba) * tc.k);
      std::vector<half> h_wa(h_ba.begin() + static_cast<size_t>(half_ba) * tc.k,
                             h_ba.end());
      if (!check_mat(h_wb, d_bo.ptr, half_ba, 1.0f,
                     "int8_qpn8_wmma M=64 fused b_out", 0.01, 0.9999))
        return false;
      if (!check_mat(h_wa, d_ao.ptr, half_ba, 1.0f,
                     "int8_qpn8_wmma M=64 fused a_out", 0.01, 0.9999))
        return false;
    }
  }
  return true;
}

// ============================================================================
// Test 10: NVFP4 Skinny & Grouped MoE (Prepack, W13, W2, Decode + BM64 Prefill)
// ============================================================================

bool test_nvfp4_skinny_and_grouped_moe(OnecatSession sess,
                                       OnecatStream stream) {
  std::mt19937 rng(10010);
  std::uniform_real_distribution<float> act_dist(-0.25f, 0.25f);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  auto run_case = [&](int E, int top_k, int H, int I,
                      const std::vector<int>& ms, bool test_standalone_shared,
                      const char* tag) -> bool {
    std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2 * I * (H / 2));
    std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2 * I * (H / 16));
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16));
    std::vector<float> h_gs13(E), h_gs2(E);
    for (auto& b : h_w13) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s13) s = random_fp8_pos_scale(rng);
    for (auto& b : h_w2) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s2) s = random_fp8_pos_scale(rng);
    for (int e = 0; e < E; ++e) {
      // Exercise wide per-expert global scales (tiny to large!)
      h_gs13[e] = (e % 3 == 0) ? 0.02f : ((e % 3 == 1) ? 0.15f : 0.08f);
      h_gs2[e] = (e % 2 == 0) ? 0.05f : 0.12f;
    }

    std::vector<double> w13_ref(static_cast<size_t>(E) * 2 * I * H);
    std::vector<double> w2_ref(static_cast<size_t>(E) * H * I);
    for (int e = 0; e < E; ++e) {
      for (int r = 0; r < 2 * I; ++r) {
        for (int g = 0; g < H / 16; ++g) {
          const double sc =
              fp8_e4m3_host_to_f64(
                  h_s13[(static_cast<size_t>(e) * 2 * I + r) * (H / 16) + g]) *
              h_gs13[e];
          for (int i = 0; i < 8; ++i) {
            const uint8_t b =
                h_w13[(static_cast<size_t>(e) * 2 * I + r) * (H / 2) + g * 8 +
                      i];
            const size_t base =
                (static_cast<size_t>(e) * 2 * I + r) * H + g * 16 + 2 * i;
            w13_ref[base + 0] = kE2M1Host[b & 0x0Fu] * sc;
            w13_ref[base + 1] = kE2M1Host[(b >> 4) & 0x0Fu] * sc;
          }
        }
      }
      for (int r = 0; r < H; ++r) {
        for (int g = 0; g < I / 16; ++g) {
          const double sc =
              fp8_e4m3_host_to_f64(
                  h_s2[(static_cast<size_t>(e) * H + r) * (I / 16) + g]) *
              h_gs2[e];
          for (int i = 0; i < 8; ++i) {
            const uint8_t b =
                h_w2[(static_cast<size_t>(e) * H + r) * (I / 2) + g * 8 + i];
            const size_t base =
                (static_cast<size_t>(e) * H + r) * I + g * 16 + 2 * i;
            w2_ref[base + 0] = kE2M1Host[b & 0x0Fu] * sc;
            w2_ref[base + 1] = kE2M1Host[(b >> 4) & 0x0Fu] * sc;
          }
        }
      }
    }

    DevBuf d_w13_raw(sess, h_w13.size()), d_s13_raw(sess, h_s13.size());
    DevBuf d_w2_raw(sess, h_w2.size()), d_s2_raw(sess, h_s2.size());
    DevBuf d_gs13(sess, h_gs13.size() * sizeof(float));
    DevBuf d_gs2(sess, h_gs2.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_w13_raw.ptr, h_w13, stream));
    CHECK_OK(copy_h2d(d_s13_raw.ptr, h_s13, stream));
    CHECK_OK(copy_h2d(d_w2_raw.ptr, h_w2, stream));
    CHECK_OK(copy_h2d(d_s2_raw.ptr, h_s2, stream));
    CHECK_OK(copy_h2d(d_gs13.ptr, h_gs13, stream));
    CHECK_OK(copy_h2d(d_gs2.ptr, h_gs2, stream));

    // Prepack BOTH QPN2 and VEC4-interleaved layouts via our new prepacker.
    DevBuf d_w13_qpn(sess, h_w13.size()), d_s13_qpn(sess, h_s13.size());
    DevBuf d_w2_qpn(sess, h_w2.size()), d_s2_qpn(sess, h_s2.size());
    DevBuf d_w13_v4(sess, h_w13.size()), d_s13_v4(sess, h_s13.size());
    DevBuf d_w2_v4(sess, h_w2.size()), d_s2_v4(sess, h_s2.size());

    auto prepack = [&](void* rc, void* rs, void* dc, void* ds, int nrows,
                       int kcols, bool v4, bool is_w13) {
      OnecatMoeNvfp4PrepackDesc pd{rc, rs, dc, ds, E, nrows, kcols, v4, is_w13};
      return onecat_moe_nvfp4_qpn_prepack(&pd, stream);
    };
    CHECK_OK(prepack(d_w13_raw.ptr, d_s13_raw.ptr, d_w13_qpn.ptr, d_s13_qpn.ptr,
                     2 * I, H, false, true));
    CHECK_OK(prepack(d_w2_raw.ptr, d_s2_raw.ptr, d_w2_qpn.ptr, d_s2_qpn.ptr, H,
                     I, false, false));
    CHECK_OK(prepack(d_w13_raw.ptr, d_s13_raw.ptr, d_w13_v4.ptr, d_s13_v4.ptr,
                     2 * I, H, true, true));
    CHECK_OK(prepack(d_w2_raw.ptr, d_s2_raw.ptr, d_w2_v4.ptr, d_s2_v4.ptr, H, I,
                     true, false));

    // Workspace sized so M=96 prefill exercises multi-strip W2 loop.
    DevBuf d_ws(sess, 4u * 1024u * 1024u);
    const float lim = 10.0f;

    for (int M : ms) {
      std::vector<half> h_in(static_cast<size_t>(M) * H);
      std::vector<half> h_sh_out(static_cast<size_t>(M) * H);
      std::vector<half> h_sh_gl(M);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng));
      for (auto& v : h_sh_out) v = f32_to_h(act_dist(rng));
      for (auto& v : h_sh_gl) v = f32_to_h(act_dist(rng) * 4.0f);

      std::vector<int32_t> eids(static_cast<size_t>(M) * top_k);
      std::vector<float> ews(static_cast<size_t>(M) * top_k);
      for (int t = 0; t < M; ++t) {
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          eids[t * top_k + k] = (t * 3 + k * 2) % E;
          ews[t * top_k + k] = 1.0f / static_cast<float>(k + 1);
          wsum += ews[t * top_k + k];
        }
        for (int k = 0; k < top_k; ++k)
          ews[t * top_k + k] = static_cast<float>(ews[t * top_k + k] / wsum);
      }

      // CPU FP64 reference (routed + optional gated shared_out)
      std::vector<double> ref_routed(static_cast<size_t>(M) * H, 0.0);
      for (int t = 0; t < M; ++t) {
        for (int k = 0; k < top_k; ++k) {
          const int e = eids[t * top_k + k];
          const double wt = ews[t * top_k + k];
          std::vector<double> inter(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
              u += x *
                   w13_ref[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
            }
            apply_swiglu_limit_f64(g, u, lim);
            inter[j] = silu_f64(g) * u;
          }
          for (int o = 0; o < H; ++o) {
            double y = 0.0;
            for (int j = 0; j < I; ++j)
              y += inter[j] * w2_ref[(static_cast<size_t>(e) * H + o) * I + j];
            ref_routed[static_cast<size_t>(t) * H + o] += wt * y;
          }
        }
      }
      std::vector<double> ref_with_sh = ref_routed;
      for (int t = 0; t < M; ++t) {
        const double sg = 1.0 / (1.0 + std::exp(-h_to_f64(h_sh_gl[t])));
        for (int o = 0; o < H; ++o) {
          ref_with_sh[static_cast<size_t>(t) * H + o] +=
              sg * h_to_f64(h_sh_out[static_cast<size_t>(t) * H + o]);
        }
      }

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_sh_out(sess, h_sh_out.size() * sizeof(half));
      DevBuf d_sh_gl(sess, h_sh_gl.size() * sizeof(half));
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));
      CHECK_OK(copy_h2d(d_sh_out.ptr, h_sh_out, stream));
      CHECK_OK(copy_h2d(d_sh_gl.ptr, h_sh_gl, stream));

      // Test RAW (on small M), QPN2, and VEC4 through onecat_moe_nvfp4_grouped_forward
      for (int mode = 0; mode < 3; ++mode) {
        if (mode == 0 && M > 16) continue;  // RAW checked on decode batch
        OnecatMoeNvfp4GroupedDesc gd{};
        gd.hidden_states = d_in.ptr;
        gd.w13_codes = (mode == 0) ? d_w13_raw.ptr
                                   : ((mode == 1) ? d_w13_qpn.ptr : d_w13_v4.ptr);
        gd.w13_scales = (mode == 0)
                            ? d_s13_raw.ptr
                            : ((mode == 1) ? d_s13_qpn.ptr : d_s13_v4.ptr);
        gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
        gd.w13_global_scale_host = 1.0f;
        gd.w2_codes = (mode == 0) ? d_w2_raw.ptr
                                  : ((mode == 1) ? d_w2_qpn.ptr : d_w2_v4.ptr);
        gd.w2_scales = (mode == 0)
                           ? d_s2_raw.ptr
                           : ((mode == 1) ? d_s2_qpn.ptr : d_s2_v4.ptr);
        gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
        gd.w2_global_scale_host = 1.0f;
        gd.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
        gd.expert_weights = static_cast<const float*>(d_ews.ptr);
        gd.shared_out = d_sh_out.ptr;
        gd.shared_gate_logits = d_sh_gl.ptr;
        gd.output = d_out.ptr;
        gd.workspace = d_ws.ptr;
        gd.workspace_bytes = d_ws.bytes;
        gd.num_tokens = M;
        gd.num_experts = E;
        gd.top_k = top_k;
        gd.hidden_size = H;
        gd.intermediate_size = I;
        gd.swiglu_limit = lim;
        gd.layout =
            (mode == 0) ? ONECAT_LAYOUT_NVFP4_RAW : ONECAT_LAYOUT_NVFP4_QPN2;
        gd.vec4_interleaved = (mode == 2);
        CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));

        std::vector<half> h_out(ref_with_sh.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(h_out.size());
        for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
        double rmax = 1.0;
        for (double v : ref_with_sh) rmax = std::max(rmax, std::abs(v));
        char lbl[96];
        const char* mname = (mode == 0) ? "RAW " : ((mode == 1) ? "QPN2" : "VEC4");
        std::snprintf(lbl, sizeof(lbl), "nvfp4_moe_%s %s M=%d", tag, mname, M);
        check_metrics(lbl, compare_f64(ref_with_sh, got),
                      8e-3 * rmax + 2e-2, 0.9998);
      }

      // Also test standalone skinny W13 + W2 WITH fused shared expert (shared_act/down/gate)!
      if (test_standalone_shared && M <= 16) {
        std::vector<half> h_sact(static_cast<size_t>(M) * I);
        std::vector<half> h_sdown(static_cast<size_t>(H) * I);
        std::vector<half> h_sgate(H);
        for (auto& v : h_sact) v = f32_to_h(act_dist(rng));
        for (auto& v : h_sdown) v = f32_to_h(act_dist(rng));
        for (auto& v : h_sgate) v = f32_to_h(act_dist(rng));

        // Build CPU CSR route plan (perm, gids, goff)
        const int S = M * top_k;
        const int max_groups = std::min(S, E);
        std::vector<std::vector<int>> buckets(E);
        for (int s = 0; s < S; ++s) buckets[eids[s]].push_back(s);
        std::vector<int32_t> h_perm, h_gids(max_groups, 0),
            h_goff(max_groups + 1, 0);
        int grp = 0, off = 0;
        for (int e = 0; e < E; ++e) {
          if (!buckets[e].empty()) {
            h_gids[grp] = e;
            h_goff[grp] = off;
            for (int sl : buckets[e]) h_perm.push_back(sl);
            off += static_cast<int>(buckets[e].size());
            ++grp;
          }
        }
        for (int g = grp; g <= max_groups; ++g) h_goff[g] = off;

        DevBuf d_perm(sess, h_perm.size() * sizeof(int32_t));
        DevBuf d_gids(sess, h_gids.size() * sizeof(int32_t));
        DevBuf d_goff(sess, h_goff.size() * sizeof(int32_t));
        DevBuf d_inter(sess, static_cast<size_t>(S) * I * sizeof(half));
        DevBuf d_sact(sess, h_sact.size() * sizeof(half));
        DevBuf d_sdown(sess, h_sdown.size() * sizeof(half));
        DevBuf d_sgate(sess, h_sgate.size() * sizeof(half));
        CHECK_OK(copy_h2d(d_perm.ptr, h_perm, stream));
        CHECK_OK(copy_h2d(d_gids.ptr, h_gids, stream));
        CHECK_OK(copy_h2d(d_goff.ptr, h_goff, stream));
        CHECK_OK(copy_h2d(d_sact.ptr, h_sact, stream));
        CHECK_OK(copy_h2d(d_sdown.ptr, h_sdown, stream));
        CHECK_OK(copy_h2d(d_sgate.ptr, h_sgate, stream));

        OnecatMoeSkinnyNvfp4W13Desc w13{};
        w13.x = d_in.ptr;
        w13.w13_qcodes = d_w13_v4.ptr;
        w13.w13_qscales = d_s13_v4.ptr;
        w13.w13_gscales = static_cast<const float*>(d_gs13.ptr);
        w13.w13_global_scale_host = 1.0f;
        w13.perm = static_cast<const int32_t*>(d_perm.ptr);
        w13.gids = static_cast<const int32_t*>(d_gids.ptr);
        w13.goff = static_cast<const int32_t*>(d_goff.ptr);
        w13.inter_slots = d_inter.ptr;
        w13.num_tokens = M;
        w13.num_experts = E;
        w13.hidden_size = H;
        w13.inter_size = I;
        w13.top_k = top_k;
        w13.swiglu_limit = lim;
        w13.vec4_interleaved = true;
        CHECK_OK(onecat_moe_skinny_nvfp4_w13_swiglu(&w13, stream));

        OnecatMoeSkinnyNvfp4W2Desc w2{};
        w2.inter_slots = d_inter.ptr;
        w2.w2_qcodes = d_w2_v4.ptr;
        w2.w2_qscales = d_s2_v4.ptr;
        w2.w2_gscales = static_cast<const float*>(d_gs2.ptr);
        w2.w2_global_scale_host = 1.0f;
        w2.topk_weights = static_cast<const float*>(d_ews.ptr);
        w2.perm = static_cast<const int32_t*>(d_perm.ptr);
        w2.gids = static_cast<const int32_t*>(d_gids.ptr);
        w2.goff = static_cast<const int32_t*>(d_goff.ptr);
        w2.hidden_x = d_in.ptr;
        w2.shared_act = d_sact.ptr;
        w2.shared_down_w = d_sdown.ptr;
        w2.shared_gate_w = d_sgate.ptr;
        w2.output = d_out.ptr;
        w2.workspace = d_ws.ptr;
        w2.workspace_bytes = d_ws.bytes;
        w2.num_tokens = M;
        w2.hidden_size = H;
        w2.inter_size = I;
        w2.top_k = top_k;
        w2.num_experts = E;
        w2.vec4_packed = true;
        CHECK_OK(onecat_moe_skinny_nvfp4_w2(&w2, stream));

        std::vector<double> ref_fused = ref_routed;
        for (int t = 0; t < M; ++t) {
          double gl = 0.0;
          for (int d = 0; d < H; ++d)
            gl += h_to_f64(h_in[static_cast<size_t>(t) * H + d]) *
                  h_to_f64(h_sgate[d]);
          const double sg = 1.0 / (1.0 + std::exp(-gl));
          for (int o = 0; o < H; ++o) {
            double sh = 0.0;
            for (int j = 0; j < I; ++j)
              sh += h_to_f64(h_sact[static_cast<size_t>(t) * I + j]) *
                    h_to_f64(h_sdown[static_cast<size_t>(o) * I + j]);
            ref_fused[static_cast<size_t>(t) * H + o] += sg * sh;
          }
        }
        std::vector<half> h_out(ref_fused.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(h_out.size());
        for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
        double rmax = 1.0;
        for (double v : ref_fused) rmax = std::max(rmax, std::abs(v));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "nvfp4_skinny_%s VEC4+sh M=%d", tag, M);
        check_metrics(lbl, compare_f64(ref_fused, got),
                      8e-3 * rmax + 2e-2, 0.9998);
      }
    }
    return true;
  };

  // Flagship skinny shape (H=2048, I=128, top_k=8): M=4 (1k), M=16 (m64), M=96 (ws)
  if (!run_case(16, 8, 2048, 128, {4, 16, 96}, true, "flag")) return false;
  // Flash-Next skinny shape (H=2560, I=160, top_k=10): M=6 (fused 1-kernel M<=8 W2)
  if (!run_case(16, 10, 2560, 160, {6}, true, "flash_m6")) return false;
  // Generic shape (H=512, I=128, top_k=4): M=6 (decode generic), M=72 (ws)
  if (!run_case(8, 4, 512, 128, {6, 72}, true, "gen")) return false;
  // Path C (M >= 512) BM96 SMEM prefill: Qwen4 I=128 all-N, Flash-Next I=160 all-N & odd-tail
  if (!run_case(12, 8, 256, 128, {544}, false, "pf_k8")) return false;
  if (!run_case(12, 10, 256, 160, {544}, false, "pf_k10_i160")) return false;
  if (!run_case(12, 10, 160, 96, {544}, false, "pf_k10_odd")) return false;
  return true;
}

bool test_dflash_fused_and_hc_prefill_peer(OnecatSession sess,
                                           OnecatStream stream,
                                           int32_t dev_count) {
  std::printf(
      "\n[Test 11] DFlash2 Fused Conv/GateUp/WMMA & TP4 SP-HC Prefill Peer-Norm\n");
  std::mt19937 rng(771122);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

  // 11A. spec_conv_prepare_pack + spec_conv_prepare_fp16 (m=8 M8 packed & m=32 WMMA)
  {
    constexpr int32_t H = 2048;
    constexpr int32_t G = H / 16;  // 128
    constexpr int32_t N = 4 * G;   // 512
    constexpr int32_t BS = 8;
    std::vector<half> h_w(N * H), h_base0(2 * H);
    for (auto& v : h_w) v = f32_to_h(dist(rng) * 0.25f);
    for (auto& v : h_base0) v = f32_to_h(dist(rng) * 0.5f);
    DevBuf d_w(sess, h_w.size() * 2), d_wp(sess, h_w.size() * 2),
        d_b0(sess, h_base0.size() * 2);
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
    CHECK_OK(copy_h2d(d_b0.ptr, h_base0, stream));
    CHECK_OK(onecat_spec_conv_prepare_pack(d_w.ptr, d_wp.ptr, G, H, 8, stream));

    for (int32_t M : {8, 32}) {
      for (float out_sc : {1.0f, 1.0f / 32.0f}) {
        std::vector<half> h_in(M * H);
        for (auto& v : h_in) v = f32_to_h(dist(rng));
        DevBuf d_in(sess, h_in.size() * 2), d_co(sess, h_in.size() * 2),
            d_c1(sess, static_cast<size_t>(M) * 2 * G * 2);
        CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
        OnecatSpecConvPrepareDesc cd{};
        cd.input = d_in.ptr;
        cd.weight = d_w.ptr;
        cd.packed_weight = (M <= 8) ? d_wp.ptr : nullptr;
        cd.base_s0 = d_b0.ptr;
        cd.conv_out = d_co.ptr;
        cd.coeff_side1 = d_c1.ptr;
        cd.num_tokens = M;
        cd.hidden_size = H;
        cd.num_groups = G;
        cd.block_size = BS;
        cd.tile = 8;
        cd.warps = 8;
        cd.output_scale = out_sc;
        CHECK_OK(onecat_spec_conv_prepare_fp16(&cd, stream));

        std::vector<half> g_co(M * H), g_c1(M * 2 * G);
        CHECK_OK(copy_d2h(g_co, d_co.ptr, stream));
        CHECK_OK(copy_d2h(g_c1, d_c1.ptr, stream));

        // CPU FP64 reference
        std::vector<double> ref_delta(M * N, 0.0);
        for (int32_t r = 0; r < M; ++r) {
          for (int32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < H; ++k) {
              acc += h_to_f64(h_in[r * H + k]) * h_to_f64(h_w[n * H + k]);
            }
            ref_delta[r * N + n] = acc;
          }
        }
        std::vector<double> ref_c1(M * 2 * G), got_c1(M * 2 * G);
        for (int32_t r = 0; r < M; ++r) {
          for (int32_t j = 0; j < 2 * G; ++j) {
            ref_c1[r * 2 * G + j] = ref_delta[r * N + 2 * G + j];
            got_c1[r * 2 * G + j] = h_to_f64(g_c1[r * 2 * G + j]);
          }
        }
        std::vector<double> ref_co(M * H, 0.0), got_co(M * H, 0.0);
        for (int32_t r = 0; r < M; ++r) {
          const int32_t pos = r % BS;
          for (int32_t d = 0; d < H; ++d) {
            const int32_t g = d / 16;
            const double c0 =
                h_to_f64(h_base0[d]) + ref_delta[r * N + g];
            double y = h_to_f64(h_in[r * H + d]) * c0;
            if (pos > 0) {
              const double c1 =
                  h_to_f64(h_base0[H + d]) + ref_delta[r * N + G + g];
              y += h_to_f64(h_in[(r - 1) * H + d]) * c1;
            }
            ref_co[r * H + d] = y * static_cast<double>(out_sc);
            got_co[r * H + d] = h_to_f64(g_co[r * H + d]);
          }
        }
        check_metrics("spec_conv_prepare_coeff1", compare_f64(ref_c1, got_c1),
                      1.5e-2, 0.9999);
        check_metrics("spec_conv_prepare_out", compare_f64(ref_co, got_co),
                      1.5e-2, 0.9999);
      }
    }
  }

  // 11B. spec_gate_up_silu_fp16 + spec_gemm_fp16_wmma_scaled (m=16 split-K & m=64 t64)
  {
    constexpr int32_t K = 2048;
    constexpr int32_t I = 1024;
    std::vector<half> h_wgu(2 * I * K), h_wd(K * I);
    for (auto& v : h_wgu) v = f32_to_h(dist(rng) * 0.1f);
    for (auto& v : h_wd) v = f32_to_h(dist(rng) * 0.1f);
    DevBuf d_wgu(sess, h_wgu.size() * 2), d_wd(sess, h_wd.size() * 2);
    DevBuf d_ws(sess, 16u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_wgu.ptr, h_wgu, stream));
    CHECK_OK(copy_h2d(d_wd.ptr, h_wd, stream));

    for (int32_t M : {16, 64}) {
      std::vector<half> h_x(M * K);
      for (auto& v : h_x) v = f32_to_h(dist(rng) * 0.25f);
      DevBuf d_x(sess, h_x.size() * 2), d_mid(sess, M * I * 2),
          d_sc(sess, M * 4), d_out(sess, M * K * 2);
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));

      OnecatSpecGateUpSiluDesc gu{};
      gu.x = d_x.ptr;
      gu.gate_up_weight = d_wgu.ptr;
      gu.output = d_mid.ptr;
      gu.output_scales = static_cast<float*>(d_sc.ptr);
      gu.workspace = d_ws.ptr;
      gu.workspace_bytes = d_ws.bytes;
      gu.num_tokens = M;
      gu.inter_size = I;
      gu.k = K;
      gu.inv_input_scale = 1.0f;
      gu.gate_up_scale = 32.0f;
      CHECK_OK(onecat_spec_gate_up_silu_fp16(&gu, stream));

      std::vector<half> g_mid(M * I);
      std::vector<float> g_sc(M);
      CHECK_OK(copy_d2h(g_mid, d_mid.ptr, stream));
      CHECK_OK(copy_d2h(g_sc, d_sc.ptr, stream));

      // Verify fused gate_up_silu against CPU FP64 reference (reconstructed with row scale!)
      std::vector<double> ref_act(M * I, 0.0), got_act(M * I, 0.0);
      for (int32_t r = 0; r < M; ++r) {
        for (int32_t j = 0; j < I; ++j) {
          double g = 0.0, u = 0.0;
          for (int32_t k = 0; k < K; ++k) {
            const double xv = h_to_f64(h_x[r * K + k]);
            g += xv * h_to_f64(h_wgu[j * K + k]);
            u += xv * h_to_f64(h_wgu[(I + j) * K + k]);
          }
          g *= 32.0;
          u *= 32.0;
          ref_act[r * I + j] = (g / (1.0 + std::exp(-g))) * u;
          got_act[r * I + j] =
              h_to_f64(g_mid[r * I + j]) * static_cast<double>(g_sc[r]);
        }
      }
      double rmax = 1.0;
      for (double v : ref_act) rmax = std::max(rmax, std::abs(v));
      check_metrics("spec_gate_up_silu_fp16", compare_f64(ref_act, got_act),
                    3e-2 * rmax + 2e-2, 0.9995);

      OnecatSpecGemmWmmaDesc gd{};
      gd.input = d_mid.ptr;
      gd.weight = d_wd.ptr;
      gd.output = d_out.ptr;
      gd.workspace = d_ws.ptr;
      gd.workspace_bytes = d_ws.bytes;
      gd.m = M;
      gd.n = K;
      gd.k = I;
      gd.inv_input_scale = (M == 16) ? (1.0f / 256.0f) : 1.0f;
      CHECK_OK(onecat_spec_gemm_fp16_wmma_scaled(&gd, stream));

      std::vector<half> g_out(M * K);
      CHECK_OK(copy_d2h(g_out, d_out.ptr, stream));
      std::vector<double> ref_o(M * K, 0.0), got_o(M * K, 0.0);
      for (int32_t r = 0; r < M; ++r) {
        for (int32_t n = 0; n < K; ++n) {
          double acc = 0.0;
          for (int32_t k = 0; k < I; ++k) {
            acc += h_to_f64(g_mid[r * I + k]) * gd.inv_input_scale *
                   h_to_f64(h_wd[n * I + k]);
          }
          ref_o[r * K + n] = acc;
          got_o[r * K + n] = h_to_f64(g_out[r * K + n]);
        }
      }
      check_metrics("spec_gemm_fp16_wmma_scaled", compare_f64(ref_o, got_o),
                    2e-2, 0.9999);
    }
  }

  // 11C. 4-GPU NVLink P2P SP-HC Prefill Peer-Norm + Direct-RS-IPC + Up-Mix-AG
  if (dev_count >= 4) {
    OnecatSession sess4[4] = {};
    OnecatComm comms4[4] = {};
    for (int r = 0; r < 4; ++r) {
      CHECK_OK(onecat_session_create(r, &sess4[r]));
    }
    if (onecat_comm_create_local_p2p(sess4, 4, comms4) == ONECAT_OK &&
        onecat_comm_has_nvlink_p2p(comms4[0])) {
      constexpr int32_t kH = 2048;
      constexpr int32_t kMaxR = 512;
      OnecatHcPeerPool pools[4] = {};
      OnecatStatus cst[4] = {};
      std::thread t_init[4];
      for (int r = 0; r < 4; ++r) {
        t_init[r] = std::thread([&, r]() {
          cst[r] = onecat_hc_prefill_peer_create(
              sess4[r], comms4[r], kMaxR, kH,
              onecat_session_compute_stream(sess4[r]), &pools[r]);
        });
      }
      for (int r = 0; r < 4; ++r) t_init[r].join();
      if (cst[0] == ONECAT_OK && cst[1] == ONECAT_OK && cst[2] == ONECAT_OK &&
          cst[3] == ONECAT_OK) {
        // Test BOTH exact multiple of 4 (256) and non-multiple (259)!
        for (int32_t num_tokens : {256, 259}) {
          const int32_t stride_rows = (num_tokens + 3) / 4;
          std::vector<half> h_part[4];
          for (int r = 0; r < 4; ++r) {
            h_part[r].resize(static_cast<size_t>(num_tokens) * kH);
            for (auto& v : h_part[r]) v = f32_to_h(dist(rng) * 0.2f);
          }
          std::vector<half> h_res(static_cast<size_t>(num_tokens) * 4 * kH);
          std::vector<half> h_inj(static_cast<size_t>(num_tokens) * 4);
          std::vector<half> h_nw(4 * kH), h_nwi(4 * 4 * kH);
          std::vector<half> h_lora(static_cast<size_t>(num_tokens) * 256);
          std::vector<half> h_wup(4 * kH * 256);
          for (auto& v : h_res) v = f32_to_h(dist(rng));
          for (auto& v : h_inj) v = f32_to_h(dist(rng));
          for (auto& v : h_nw) v = f32_to_h(dist(rng) * 0.2f);
          for (auto& v : h_nwi) v = f32_to_h(dist(rng) * 0.05f);
          for (auto& v : h_lora) v = f32_to_h(dist(rng) * 0.2f);
          for (auto& v : h_wup) v = f32_to_h(dist(rng) * 0.1f);

          std::vector<half> g_hyp[4], g_nrm[4], g_ninj[4], g_ag0[4], g_ag1[4];
          OnecatStatus rst[4] = {};
          std::thread workers[4];
          for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r]() {
              OnecatStream cs = onecat_session_compute_stream(sess4[r]);
              const int32_t row0 = r * stride_rows;
              const int32_t lrows =
                  std::max(0, std::min(stride_rows, num_tokens - row0));
              DevBuf d_res(sess4[r], static_cast<size_t>(lrows) * 4 * kH * 2),
                  d_inj(sess4[r], static_cast<size_t>(lrows) * 4 * 2),
                  d_nw(sess4[r], h_nw.size() * 2),
                  d_nwi(sess4[r], h_nwi.size() * 2),
                  d_nrm(sess4[r], static_cast<size_t>(lrows) * 4 * kH * 2),
                  d_lora(sess4[r], static_cast<size_t>(lrows) * 256 * 2),
                  d_wup(sess4[r], h_wup.size() * 2),
                  d_ag_out(sess4[r], static_cast<size_t>(num_tokens) * kH * 2);
              void* rs_ptr = nullptr;
              if ((rst[r] = onecat_hc_prefill_peer_rs_slot_ptr(
                       pools[r], &rs_ptr)) != ONECAT_OK)
                return;
              if ((rst[r] = onecat_memcpy_h2d_async(
                       rs_ptr, h_part[r].data(), h_part[r].size() * 2, cs)) !=
                  ONECAT_OK)
                return;
              if ((rst[r] = onecat_memcpy_h2d_async(
                       d_res.ptr,
                       h_res.data() + static_cast<size_t>(row0) * 4 * kH,
                       static_cast<size_t>(lrows) * 4 * kH * 2, cs)) !=
                  ONECAT_OK)
                return;
              if ((rst[r] = onecat_memcpy_h2d_async(
                       d_inj.ptr, h_inj.data() + static_cast<size_t>(row0) * 4,
                       static_cast<size_t>(lrows) * 4 * 2, cs)) != ONECAT_OK)
                return;
              if ((rst[r] = copy_h2d(d_nw.ptr, h_nw, cs)) != ONECAT_OK ||
                  (rst[r] = copy_h2d(d_nwi.ptr, h_nwi, cs)) != ONECAT_OK ||
                  (rst[r] = copy_h2d(d_wup.ptr, h_wup, cs)) != ONECAT_OK)
                return;
              if ((rst[r] = onecat_memcpy_h2d_async(
                       d_lora.ptr,
                       h_lora.data() + static_cast<size_t>(row0) * 256,
                       static_cast<size_t>(lrows) * 256 * 2, cs)) != ONECAT_OK)
                return;

              OnecatHcPeerReduceDesc rd{};
              rd.x_residual = d_res.ptr;
              rd.inj_logits = d_inj.ptr;
              rd.norm_w = d_nw.ptr;
              rd.next_w_inj = d_nwi.ptr;
              rd.out_hyper = d_res.ptr;
              rd.out_normed = d_nrm.ptr;
              rd.out_next_inj = d_inj.ptr;  // in-place test!
              rd.valid_rows = num_tokens;
              rd.stride_rows = stride_rows;
              rd.local_rows = lrows;
              rd.eps = 1e-6f;
              rd.per_branch_weight = true;
              rd.skip_stage = true;  // Direct-to-RS-IPC!
              rd.pre_scaled8 = false;
              if ((rst[r] = onecat_hc_prefill_peer_reduce_combine_norm(
                       pools[r], &rd, cs)) != ONECAT_OK)
                return;

              // Zero-local-copy AG (out_hidden == nullptr)
              void* ag_slot = nullptr;
              OnecatHcPeerUpMixDesc ud0{};
              ud0.x_normed = d_nrm.ptr;
              ud0.lora = d_lora.ptr;
              ud0.w_up = d_wup.ptr;
              ud0.out_hidden = nullptr;
              ud0.stride_rows = stride_rows;
              ud0.local_rows = lrows;
              ud0.out_rows = num_tokens;
              if ((rst[r] = onecat_hc_prefill_peer_up_mix_allgather(
                       pools[r], &ud0, &ag_slot, cs)) != ONECAT_OK)
                return;

              // Direct-to-out_hidden AG (final HC path)
              OnecatHcPeerUpMixDesc ud1 = ud0;
              ud1.out_hidden = d_ag_out.ptr;
              if ((rst[r] = onecat_hc_prefill_peer_up_mix_allgather(
                       pools[r], &ud1, nullptr, cs)) != ONECAT_OK)
                return;

              g_hyp[r].resize(static_cast<size_t>(lrows) * 4 * kH);
              g_nrm[r].resize(static_cast<size_t>(lrows) * 4 * kH);
              g_ninj[r].resize(static_cast<size_t>(lrows) * 4);
              g_ag0[r].resize(static_cast<size_t>(num_tokens) * kH);
              g_ag1[r].resize(static_cast<size_t>(num_tokens) * kH);
              if ((rst[r] = copy_d2h(g_hyp[r], d_res.ptr, cs)) != ONECAT_OK ||
                  (rst[r] = copy_d2h(g_nrm[r], d_nrm.ptr, cs)) != ONECAT_OK ||
                  (rst[r] = copy_d2h(g_ninj[r], d_inj.ptr, cs)) != ONECAT_OK ||
                  (rst[r] = copy_d2h(g_ag0[r], ag_slot, cs)) != ONECAT_OK ||
                  (rst[r] = copy_d2h(g_ag1[r], d_ag_out.ptr, cs)) != ONECAT_OK)
                return;
            });
          }
          for (int r = 0; r < 4; ++r) workers[r].join();
          for (int r = 0; r < 4; ++r) CHECK_OK(rst[r]);

          // CPU FP64 reference across all tokens (checks rank 0 & rank 3 tail!)
          std::vector<double> ref_nrm_all(static_cast<size_t>(num_tokens) * 4 * kH);
          std::vector<double> ref_ninj_all(static_cast<size_t>(num_tokens) * 4);
          std::vector<double> ref_ag(static_cast<size_t>(num_tokens) * kH);
          for (int32_t t = 0; t < num_tokens; ++t) {
            double blk[kH];
            for (int32_t d = 0; d < kH; ++d) {
              const size_t idx = static_cast<size_t>(t) * kH + d;
              const double s = h_to_f64(h_part[0][idx]) +
                               h_to_f64(h_part[1][idx]) +
                               h_to_f64(h_part[2][idx]) +
                               h_to_f64(h_part[3][idx]);
              blk[d] = h_to_f64(f32_to_h(static_cast<float>(s)));
            }
            for (int32_t br = 0; br < 4; ++br) {
              const double fac =
                  2.0 / (1.0 + std::exp(-h_to_f64(h_inj[t * 4 + br]) * 0.25));
              double ss = 0.0;
              double hv[kH];
              for (int32_t d = 0; d < kH; ++d) {
                const size_t off = (static_cast<size_t>(t) * 4 + br) * kH + d;
                hv[d] = h_to_f64(f32_to_h(static_cast<float>(
                    h_to_f64(h_res[off]) + fac * blk[d])));
                ss += hv[d] * hv[d];
              }
              const double rrms = 1.0 / std::sqrt(ss / kH + 1e-6);
              for (int32_t d = 0; d < kH; ++d) {
                const size_t off = (static_cast<size_t>(t) * 4 + br) * kH + d;
                ref_nrm_all[off] = hv[d] * rrms * (1.0 + h_to_f64(h_nw[br * kH + d]));
              }
            }
            for (int32_t j = 0; j < 4; ++j) {
              double acc = 0.0;
              for (int32_t c = 0; c < 4 * kH; ++c) {
                acc += ref_nrm_all[static_cast<size_t>(t) * 4 * kH + c] *
                       h_to_f64(h_nwi[static_cast<size_t>(j) * 4 * kH + c]);
              }
              ref_ninj_all[t * 4 + j] = acc;
            }
            // Reference up-mix for rows 0, 1, num_tokens-1
            if (t == 0 || t == num_tokens - 1) {
              for (int32_t d = 0; d < kH; ++d) {
                double mix = 0.0;
                for (int32_t s = 0; s < 4; ++s) {
                  double g = 0.0;
                  for (int32_t k = 0; k < 256; ++k) {
                    g += h_to_f64(h_lora[t * 256 + k]) *
                         h_to_f64(h_wup[(s * kH + d) * 256 + k]);
                  }
                  const double sig = 1.0 / (1.0 + std::exp(-g));
                  mix += sig * ref_nrm_all[(static_cast<size_t>(t) * 4 + s) * kH + d];
                }
                ref_ag[static_cast<size_t>(t) * kH + d] = mix * 0.25;
              }
            }
          }
          // Check next_inj & out_normed across all 4 ranks
          std::vector<double> got_ninj_all, ref_ninj_chk;
          for (int r = 0; r < 4; ++r) {
            const int32_t row0 = r * stride_rows;
            const int32_t lrows =
                std::max(0, std::min(stride_rows, num_tokens - row0));
            for (int32_t i = 0; i < lrows * 4; ++i) {
              got_ninj_all.push_back(h_to_f64(g_ninj[r][i]));
              ref_ninj_chk.push_back(ref_ninj_all[row0 * 4 + i]);
            }
          }
          check_metrics("hc_prefill_peer_next_inj",
                        compare_f64(ref_ninj_chk, got_ninj_all), 3e-2, 0.9995);

          // Verify zero-local-copy AG == direct-to-out AG across all 4 ranks!
          for (int r = 0; r < 4; ++r) {
            for (int32_t t : {0, num_tokens - 1}) {
              std::vector<double> ref_row(kH), got0(kH), got1(kH);
              for (int32_t d = 0; d < kH; ++d) {
                const size_t idx = static_cast<size_t>(t) * kH + d;
                ref_row[d] = ref_ag[idx];
                got0[d] = h_to_f64(g_ag0[r][idx]);
                got1[d] = h_to_f64(g_ag1[r][idx]);
              }
              check_metrics("hc_prefill_peer_ag_zero_copy",
                            compare_f64(ref_row, got0), 1e-2, 0.9999);
              check_metrics("hc_prefill_peer_ag_direct_out",
                            compare_f64(ref_row, got1), 1e-2, 0.9999);
            }
          }
        }
        for (int r = 0; r < 4; ++r) onecat_hc_prefill_peer_destroy(pools[r]);
      }
      for (int r = 0; r < 4; ++r) onecat_comm_destroy(comms4[r]);
    }
    for (int r = 0; r < 4; ++r) onecat_session_destroy(sess4[r]);
  }
  return true;
}

// ============================================================================
// Test 12: Unified Single-Pass M=8..512 MoE Suite for BOTH:
//   - Qwen4-35B-A3B (H=2048, I=128, E=256, K=8, packed router/shared)
//   - Flash-Next 123B (H=2560, I=160, E=512, K=10, I%32==0, raw router/shared)
// Covers Router+Plan+SharedUp, NVFP4 VEC4/QPN2 W13+W2 (+grouped), and
// FP8 QPN8 W13+W2 (+prefill) against exact FP64 reference on boundary tokens.
// ============================================================================

bool test_qwen4_and_flashnext_singlepass_moe_m512(OnecatSession sess,
                                                  OnecatStream stream) {
  std::printf(
      "\n[Test 12] Unified Single-Pass M=8..512 MoE (Qwen4 H=2048,I=128,E=256,K=8 "
      "& Flash-Next H=2560,I=160,E=512,K=10)\n");

  auto sample_tokens = [](int M) {
    std::vector<int> pts = {0, 1, 7, 8, 9, 15, 16, 63, 64, 127, 128, 255, 256,
                            M - 2, M - 1};
    std::vector<int> out;
    for (int t : pts) {
      if (t >= 0 && t < M &&
          std::find(out.begin(), out.end(), t) == out.end()) {
        out.push_back(t);
      }
    }
    return out;
  };

  auto verify_shape = [&](const char* tag, int E, int H, int I, int K,
                          bool use_packed_router) -> bool {
    std::mt19937 rng(use_packed_router ? 4041u : 5051u);
    std::uniform_real_distribution<float> act_dist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> sc_dist(0.08f, 0.25f);

    const std::vector<int> ms = {8, 64, 128, 256, 512};
    const int max_M = 512;
    const int max_S = max_M * K;

    // Shared router / shared-expert weights
    std::vector<half> h_rw(static_cast<size_t>(E) * H);
    std::vector<half> h_sw(static_cast<size_t>(2 * I) * H);
    std::vector<half> h_sdown(static_cast<size_t>(H) * I);
    std::vector<half> h_sgate(H);
    for (auto& v : h_rw) v = f32_to_h(act_dist(rng) * 0.25f);
    for (auto& v : h_sw) v = f32_to_h(act_dist(rng) * 0.2f);
    for (auto& v : h_sdown) v = f32_to_h(act_dist(rng) * 0.2f);
    for (auto& v : h_sgate) v = f32_to_h(act_dist(rng) * 0.25f);

    DevBuf d_rw_raw(sess, h_rw.size() * sizeof(half));
    DevBuf d_sw_raw(sess, h_sw.size() * sizeof(half));
    DevBuf d_rw_use(sess, h_rw.size() * sizeof(half));
    DevBuf d_sw_use(sess, h_sw.size() * sizeof(half));
    DevBuf d_sdown(sess, h_sdown.size() * sizeof(half));
    DevBuf d_sgate(sess, h_sgate.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_rw_raw.ptr, h_rw, stream));
    CHECK_OK(copy_h2d(d_sw_raw.ptr, h_sw, stream));
    CHECK_OK(copy_h2d(d_sdown.ptr, h_sdown, stream));
    CHECK_OK(copy_h2d(d_sgate.ptr, h_sgate, stream));
    if (use_packed_router) {
      CHECK_OK(onecat_router_pack_fp16_weights(
          d_rw_raw.ptr, d_rw_use.ptr, d_sw_raw.ptr, d_sw_use.ptr, stream));
    } else {
      CHECK_OK(copy_h2d(d_rw_use.ptr, h_rw, stream));
      CHECK_OK(copy_h2d(d_sw_use.ptr, h_sw, stream));
    }

    DevBuf d_rout(sess, static_cast<size_t>(max_M) * E * sizeof(half));
    DevBuf d_sout(sess, static_cast<size_t>(max_M) * I * sizeof(half));
    DevBuf d_weights(sess, static_cast<size_t>(max_S) * sizeof(float));
    DevBuf d_perm(sess, static_cast<size_t>(max_S) * sizeof(int32_t));
    DevBuf d_gids(sess, static_cast<size_t>(E) * sizeof(int32_t));
    DevBuf d_goff(sess, static_cast<size_t>(E + 1) * sizeof(int32_t));
    DevBuf d_inter(sess, static_cast<size_t>(max_S) * I * sizeof(half));
    DevBuf d_out(sess, static_cast<size_t>(max_M) * H * sizeof(half));
    DevBuf d_ws(sess, 64u * 1024u * 1024u);

    // Prepare activations for max_M tokens (prefix slices used per M).
    std::vector<half> h_in(static_cast<size_t>(max_M) * H);
    for (auto& v : h_in) v = f32_to_h(act_dist(rng));
    DevBuf d_in(sess, h_in.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));

    // ---- Phase A: NVFP4 VEC4 Single-Pass W13 + W2 (M = 8, 64, 128, 256, 512) ----
    {
      const size_t w13_nbytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
      const size_t s13_nbytes = static_cast<size_t>(E) * (2 * I) * (H / 16);
      const size_t w2_nbytes = static_cast<size_t>(E) * H * (I / 2);
      const size_t s2_nbytes = static_cast<size_t>(E) * H * (I / 16);
      std::vector<uint8_t> h_w13(w13_nbytes), h_s13(s13_nbytes);
      std::vector<uint8_t> h_w2(w2_nbytes), h_s2(s2_nbytes);
      std::vector<float> h_gs13(E), h_gs2(E);
      for (int e = 0; e < E; ++e) {
        h_gs13[e] = sc_dist(rng);
        h_gs2[e] = sc_dist(rng);
      }
      // Fast deterministic fill across all E experts
      uint32_t st_r = use_packed_router ? 0x13579BDFu : 0x2468ACE1u;
      auto next_u32 = [&]() -> uint32_t {
        st_r ^= st_r << 13;
        st_r ^= st_r >> 17;
        st_r ^= st_r << 5;
        return st_r;
      };
      for (size_t i = 0; i < w13_nbytes; ++i)
        h_w13[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
      for (size_t i = 0; i < w2_nbytes; ++i)
        h_w2[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
      for (size_t i = 0; i < s13_nbytes; ++i)
        h_s13[i] = static_cast<uint8_t>(40 + (next_u32() % 33));
      for (size_t i = 0; i < s2_nbytes; ++i)
        h_s2[i] = static_cast<uint8_t>(40 + (next_u32() % 33));

      DevBuf d_w13_raw(sess, w13_nbytes), d_s13_raw(sess, s13_nbytes);
      DevBuf d_w2_raw(sess, w2_nbytes), d_s2_raw(sess, s2_nbytes);
      DevBuf d_w13_v4(sess, w13_nbytes), d_s13_v4(sess, s13_nbytes);
      DevBuf d_w2_v4(sess, w2_nbytes), d_s2_v4(sess, s2_nbytes);
      DevBuf d_gs13(sess, static_cast<size_t>(E) * sizeof(float));
      DevBuf d_gs2(sess, static_cast<size_t>(E) * sizeof(float));
      CHECK_OK(copy_h2d(d_w13_raw.ptr, h_w13, stream));
      CHECK_OK(copy_h2d(d_s13_raw.ptr, h_s13, stream));
      CHECK_OK(copy_h2d(d_w2_raw.ptr, h_w2, stream));
      CHECK_OK(copy_h2d(d_s2_raw.ptr, h_s2, stream));
      CHECK_OK(copy_h2d(d_gs13.ptr, h_gs13, stream));
      CHECK_OK(copy_h2d(d_gs2.ptr, h_gs2, stream));

      OnecatMoeNvfp4PrepackDesc p13{d_w13_raw.ptr, d_s13_raw.ptr, d_w13_v4.ptr,
                                    d_s13_v4.ptr,  E,             2 * I,
                                    H,             true,          true};
      OnecatMoeNvfp4PrepackDesc p2{d_w2_raw.ptr, d_s2_raw.ptr, d_w2_v4.ptr,
                                   d_s2_v4.ptr,  E,            H,
                                   I,            true,         false};
      CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p13, stream));
      CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p2, stream));

      for (int M : ms) {
        const int S = M * K;
        const int max_groups = std::min(S, E);
        OnecatMoeRouterPlanDesc rdesc{};
        rdesc.x = d_in.ptr;
        rdesc.rw_packed = d_rw_use.ptr;
        rdesc.sw_packed = d_sw_use.ptr;
        rdesc.router_out = (use_packed_router && M <= 8) ? nullptr : d_rout.ptr;
        rdesc.shared_out = d_sout.ptr;
        rdesc.weights = static_cast<float*>(d_weights.ptr);
        rdesc.perm = static_cast<int32_t*>(d_perm.ptr);
        rdesc.gids = static_cast<int32_t*>(d_gids.ptr);
        rdesc.goff = static_cast<int32_t*>(d_goff.ptr);
        rdesc.num_tokens = M;
        rdesc.num_experts = E;
        rdesc.hidden_size = H;
        rdesc.shared_inter = I;
        rdesc.top_k = K;
        CHECK_OK(onecat_moe_router_plan_shared_up(&rdesc, stream));

        OnecatMoeSkinnyNvfp4W13Desc w13{};
        w13.x = d_in.ptr;
        w13.w13_qcodes = d_w13_v4.ptr;
        w13.w13_qscales = d_s13_v4.ptr;
        w13.w13_gscales = static_cast<const float*>(d_gs13.ptr);
        w13.w13_global_scale_host = 1.0f;
        w13.perm = static_cast<const int32_t*>(d_perm.ptr);
        w13.gids = static_cast<const int32_t*>(d_gids.ptr);
        w13.goff = static_cast<const int32_t*>(d_goff.ptr);
        w13.inter_slots = d_inter.ptr;
        w13.num_tokens = M;
        w13.num_experts = E;
        w13.hidden_size = H;
        w13.inter_size = I;
        w13.top_k = K;
        w13.swiglu_limit = 0.0f;
        w13.vec4_interleaved = true;
        CHECK_OK(onecat_moe_skinny_nvfp4_w13_swiglu(&w13, stream));

        OnecatMoeSkinnyNvfp4W2Desc w2{};
        w2.inter_slots = d_inter.ptr;
        w2.w2_qcodes = d_w2_v4.ptr;
        w2.w2_qscales = d_s2_v4.ptr;
        w2.w2_gscales = static_cast<const float*>(d_gs2.ptr);
        w2.w2_global_scale_host = 1.0f;
        w2.topk_weights = static_cast<const float*>(d_weights.ptr);
        w2.perm = static_cast<const int32_t*>(d_perm.ptr);
        w2.gids = static_cast<const int32_t*>(d_gids.ptr);
        w2.goff = static_cast<const int32_t*>(d_goff.ptr);
        w2.hidden_x = d_in.ptr;
        w2.shared_act = d_sout.ptr;
        w2.shared_down_w = d_sdown.ptr;
        w2.shared_gate_w = d_sgate.ptr;
        w2.output = d_out.ptr;
        w2.workspace = d_ws.ptr;
        w2.workspace_bytes = d_ws.bytes;
        w2.num_tokens = M;
        w2.hidden_size = H;
        w2.inter_size = I;
        w2.top_k = K;
        w2.num_experts = E;
        w2.vec4_packed = true;
        CHECK_OK(onecat_moe_skinny_nvfp4_w2(&w2, stream));

        // Download outputs & verify full CSR plan + exact FP64 sampled rows
        std::vector<int32_t> h_perm(S), h_gids(max_groups),
            h_goff(max_groups + 1);
        std::vector<float> h_wts(S);
        std::vector<half> h_out(static_cast<size_t>(M) * H);
        CHECK_OK(copy_d2h(h_perm, d_perm.ptr, stream));
        CHECK_OK(copy_d2h(h_gids, d_gids.ptr, stream));
        CHECK_OK(copy_d2h(h_goff, d_goff.ptr, stream));
        CHECK_OK(copy_d2h(h_wts, d_weights.ptr, stream));
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

        CHECK_COND(h_goff[0] == 0 && h_goff[max_groups] == S,
                   "Test12 router goff endpoints invalid");
        std::vector<int> slot_exp(S, -1);
        for (int g = 0; g < max_groups; ++g) {
          CHECK_COND(h_goff[g] <= h_goff[g + 1], "Test12 goff not monotonic");
          const int e = h_gids[g];
          for (int p = h_goff[g]; p < h_goff[g + 1]; ++p) {
            const int sl = h_perm[p];
            CHECK_COND(sl >= 0 && sl < S && slot_exp[sl] == -1 && e >= 0 &&
                           e < E,
                       "Test12 perm/gids invalid bijection");
            slot_exp[sl] = e;
          }
        }
        for (int t = 0; t < M; ++t) {
          double ws = 0.0;
          for (int k = 0; k < K; ++k) ws += h_wts[t * K + k];
          CHECK_COND(std::fabs(ws - 1.0) < 2e-3, "Test12 weights sum != 1");
          for (int d = 0; d < H; ++d) {
            CHECK_COND(std::isfinite(h_to_f64(h_out[static_cast<size_t>(t) * H + d])),
                       "Test12 NVFP4 output non-finite");
          }
        }

        const auto toks = sample_tokens(M);
        std::vector<double> ref_s(toks.size() * H, 0.0), got_s(toks.size() * H);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
          const int t = toks[ti];
          // Verify shared_out + routed experts against FP64
          std::vector<double> sh_act(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * h_to_f64(h_sw[static_cast<size_t>(j) * H + p]);
              u += x * h_to_f64(h_sw[static_cast<size_t>(j + I) * H + p]);
            }
            sh_act[j] = silu_f64(g) * u;
          }
          double gl = 0.0;
          for (int p = 0; p < H; ++p)
            gl += h_to_f64(h_in[static_cast<size_t>(t) * H + p]) *
                  h_to_f64(h_sgate[p]);
          const double sg = 1.0 / (1.0 + std::exp(-gl));
          for (int o = 0; o < H; ++o) {
            double sh = 0.0;
            for (int j = 0; j < I; ++j)
              sh += sh_act[j] * h_to_f64(h_sdown[static_cast<size_t>(o) * I + j]);
            ref_s[ti * H + o] = sg * sh;
            got_s[ti * H + o] = h_to_f64(h_out[static_cast<size_t>(t) * H + o]);
          }
          for (int k = 0; k < K; ++k) {
            const int e = slot_exp[t * K + k];
            const double wt = h_wts[t * K + k];
            std::vector<double> inter(I, 0.0);
            for (int j = 0; j < I; ++j) {
              double g = 0.0, u = 0.0;
              for (int g16 = 0; g16 < H / 16; ++g16) {
                const double scg =
                    fp8_e4m3_host_to_f64(
                        h_s13[(static_cast<size_t>(e) * (2 * I) + j) * (H / 16) +
                              g16]) *
                    h_gs13[e];
                const double scu =
                    fp8_e4m3_host_to_f64(
                        h_s13[(static_cast<size_t>(e) * (2 * I) + I + j) *
                                  (H / 16) +
                              g16]) *
                    h_gs13[e];
                const size_t bg =
                    (static_cast<size_t>(e) * (2 * I) + j) * (H / 2) + g16 * 8;
                const size_t bu =
                    (static_cast<size_t>(e) * (2 * I) + I + j) * (H / 2) +
                    g16 * 8;
                for (int bi = 0; bi < 8; ++bi) {
                  const double x0 =
                      h_to_f64(h_in[static_cast<size_t>(t) * H + g16 * 16 +
                                    2 * bi]);
                  const double x1 =
                      h_to_f64(h_in[static_cast<size_t>(t) * H + g16 * 16 +
                                    2 * bi + 1]);
                  const uint8_t qg = h_w13[bg + bi], qu = h_w13[bu + bi];
                  g += (x0 * kE2M1Host[qg & 0xFu] +
                        x1 * kE2M1Host[(qg >> 4) & 0xFu]) *
                       scg;
                  u += (x0 * kE2M1Host[qu & 0xFu] +
                        x1 * kE2M1Host[(qu >> 4) & 0xFu]) *
                       scu;
                }
              }
              inter[j] = silu_f64(g) * u;
            }
            for (int o = 0; o < H; ++o) {
              double y = 0.0;
              for (int g16 = 0; g16 < I / 16; ++g16) {
                const double sc =
                    fp8_e4m3_host_to_f64(
                        h_s2[(static_cast<size_t>(e) * H + o) * (I / 16) +
                             g16]) *
                    h_gs2[e];
                const size_t b2 =
                    (static_cast<size_t>(e) * H + o) * (I / 2) + g16 * 8;
                for (int bi = 0; bi < 8; ++bi) {
                  const uint8_t q = h_w2[b2 + bi];
                  y += (inter[g16 * 16 + 2 * bi] * kE2M1Host[q & 0xFu] +
                        inter[g16 * 16 + 2 * bi + 1] *
                            kE2M1Host[(q >> 4) & 0xFu]) *
                       sc;
                }
              }
              ref_s[ti * H + o] += wt * y;
            }
          }
        }
        double rmax = 1.0;
        for (double v : ref_s) rmax = std::max(rmax, std::abs(v));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "singlepass_nvfp4_%s M=%d", tag, M);
        check_metrics(lbl, compare_f64(ref_s, got_s), 1.5e-2 * rmax + 5e-2,
                      0.9995);
      }
    }

    // ---- Phase B: FP8 QPN8 Single-Pass W13 + W2 (M = 8, 64, 128, 256, 512) ----
    {
      const int nb13 = (2 * I + 127) / 128;
      const int kb13 = (H + 127) / 128;
      const int nb2 = (H + 127) / 128;
      const int kb2 = (I + 127) / 128;
      const size_t w13_nbytes = static_cast<size_t>(E) * (2 * I) * H;
      const size_t s13_cnt = static_cast<size_t>(E) * nb13 * kb13;
      const size_t w2_nbytes = static_cast<size_t>(E) * H * I;
      const size_t s2_cnt = static_cast<size_t>(E) * nb2 * kb2;

      std::vector<uint8_t> h_w13(w13_nbytes), h_w2(w2_nbytes);
      std::vector<float> h_s13_f32(s13_cnt), h_s2_f32(s2_cnt);
      uint32_t st_r = use_packed_router ? 0x9E3779B9u : 0x7F4A7C15u;
      auto next_u32 = [&]() -> uint32_t {
        st_r ^= st_r << 13;
        st_r ^= st_r >> 17;
        st_r ^= st_r << 5;
        return st_r;
      };
      // Restrict FP8 bytes to finite E4M3FN values in [-1.5, 1.5] (mantissa + small exp)
      auto make_fp8 = [&]() -> uint8_t {
        const uint32_t r = next_u32();
        const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
        const uint8_t mag = static_cast<uint8_t>(24 + ((r >> 1) % 36));
        return sign | mag;
      };
      for (size_t i = 0; i < w13_nbytes; ++i) h_w13[i] = make_fp8();
      for (size_t i = 0; i < w2_nbytes; ++i) h_w2[i] = make_fp8();
      for (size_t i = 0; i < s13_cnt; ++i) h_s13_f32[i] = sc_dist(rng);
      for (size_t i = 0; i < s2_cnt; ++i) h_s2_f32[i] = sc_dist(rng);

      DevBuf d_w13_raw(sess, w13_nbytes), d_w13_q(sess, w13_nbytes);
      DevBuf d_w2_raw(sess, w2_nbytes), d_w2_q(sess, w2_nbytes);
      DevBuf d_s13_f32(sess, s13_cnt * sizeof(float));
      DevBuf d_s13_f16(sess, s13_cnt * sizeof(half));
      DevBuf d_s2_f32(sess, s2_cnt * sizeof(float));
      DevBuf d_s2_f16(sess, s2_cnt * sizeof(half));
      CHECK_OK(copy_h2d(d_w13_raw.ptr, h_w13, stream));
      CHECK_OK(copy_h2d(d_w2_raw.ptr, h_w2, stream));
      CHECK_OK(copy_h2d(d_s13_f32.ptr, h_s13_f32, stream));
      CHECK_OK(copy_h2d(d_s2_f32.ptr, h_s2_f32, stream));

      CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w13_raw.ptr, d_w13_q.ptr, E, 2 * I,
                                           H, stream));
      CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w2_raw.ptr, d_w2_q.ptr, E, H, I,
                                           stream));
      CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
          static_cast<const float*>(d_s13_f32.ptr), d_s13_f16.ptr,
          static_cast<int32_t>(s13_cnt), stream));
      CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
          static_cast<const float*>(d_s2_f32.ptr), d_s2_f16.ptr,
          static_cast<int32_t>(s2_cnt), stream));

      for (int M : ms) {
        const int S = M * K;
        const int max_groups = std::min(S, E);
        OnecatMoeRouterPlanDesc rdesc{};
        rdesc.x = d_in.ptr;
        rdesc.rw_packed = d_rw_use.ptr;
        rdesc.sw_packed = d_sw_use.ptr;
        rdesc.router_out = (use_packed_router && M <= 8) ? nullptr : d_rout.ptr;
        rdesc.shared_out = d_sout.ptr;
        rdesc.weights = static_cast<float*>(d_weights.ptr);
        rdesc.perm = static_cast<int32_t*>(d_perm.ptr);
        rdesc.gids = static_cast<int32_t*>(d_gids.ptr);
        rdesc.goff = static_cast<int32_t*>(d_goff.ptr);
        rdesc.num_tokens = M;
        rdesc.num_experts = E;
        rdesc.hidden_size = H;
        rdesc.shared_inter = I;
        rdesc.top_k = K;
        CHECK_OK(onecat_moe_router_plan_shared_up(&rdesc, stream));

        OnecatMoeSkinnyW13Desc w13{};
        w13.x = d_in.ptr;
        w13.w13_qcodes = d_w13_q.ptr;
        w13.w13_scales_f16 = d_s13_f16.ptr;
        w13.perm = static_cast<const int32_t*>(d_perm.ptr);
        w13.gids = static_cast<const int32_t*>(d_gids.ptr);
        w13.goff = static_cast<const int32_t*>(d_goff.ptr);
        w13.inter_slots = d_inter.ptr;
        w13.num_tokens = M;
        w13.num_experts = E;
        w13.hidden_size = H;
        w13.inter_size = I;
        w13.top_k = K;
        w13.swiglu_limit = 0.0f;
        CHECK_OK(onecat_moe_skinny_fp8_w13_silu(&w13, stream));

        OnecatMoeSkinnyW2Desc w2{};
        w2.inter_slots = d_inter.ptr;
        w2.w2_qcodes = d_w2_q.ptr;
        w2.w2_scales_f16 = d_s2_f16.ptr;
        w2.topk_weights = static_cast<const float*>(d_weights.ptr);
        w2.perm = static_cast<const int32_t*>(d_perm.ptr);
        w2.gids = static_cast<const int32_t*>(d_gids.ptr);
        w2.goff = static_cast<const int32_t*>(d_goff.ptr);
        w2.hidden_x = d_in.ptr;
        w2.shared_act = d_sout.ptr;
        w2.shared_down_w = d_sdown.ptr;
        w2.shared_gate_w = d_sgate.ptr;
        w2.output = d_out.ptr;
        w2.workspace = d_ws.ptr;
        w2.workspace_bytes = d_ws.bytes;
        w2.num_tokens = M;
        w2.hidden_size = H;
        w2.inter_size = I;
        w2.top_k = K;
        w2.num_experts = E;
        CHECK_OK(onecat_moe_skinny_fp8_w2_fused(&w2, stream));

        std::vector<int32_t> h_perm(S), h_gids(max_groups),
            h_goff(max_groups + 1);
        std::vector<float> h_wts(S);
        std::vector<half> h_out(static_cast<size_t>(M) * H);
        CHECK_OK(copy_d2h(h_perm, d_perm.ptr, stream));
        CHECK_OK(copy_d2h(h_gids, d_gids.ptr, stream));
        CHECK_OK(copy_d2h(h_goff, d_goff.ptr, stream));
        CHECK_OK(copy_d2h(h_wts, d_weights.ptr, stream));
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

        std::vector<int> slot_exp(S, -1);
        for (int g = 0; g < max_groups; ++g) {
          for (int p = h_goff[g]; p < h_goff[g + 1]; ++p)
            slot_exp[h_perm[p]] = h_gids[g];
        }

        const auto toks = sample_tokens(M);
        std::vector<double> ref_s(toks.size() * H, 0.0), got_s(toks.size() * H);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
          const int t = toks[ti];
          std::vector<double> sh_act(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * h_to_f64(h_sw[static_cast<size_t>(j) * H + p]);
              u += x * h_to_f64(h_sw[static_cast<size_t>(j + I) * H + p]);
            }
            sh_act[j] = silu_f64(g) * u;
          }
          double gl = 0.0;
          for (int p = 0; p < H; ++p)
            gl += h_to_f64(h_in[static_cast<size_t>(t) * H + p]) *
                  h_to_f64(h_sgate[p]);
          const double sg = 1.0 / (1.0 + std::exp(-gl));
          for (int o = 0; o < H; ++o) {
            double sh = 0.0;
            for (int j = 0; j < I; ++j)
              sh += sh_act[j] * h_to_f64(h_sdown[static_cast<size_t>(o) * I + j]);
            ref_s[ti * H + o] = sg * sh;
            got_s[ti * H + o] = h_to_f64(h_out[static_cast<size_t>(t) * H + o]);
          }
          for (int k = 0; k < K; ++k) {
            const int e = slot_exp[t * K + k];
            const double wt = h_wts[t * K + k];
            std::vector<double> inter(I, 0.0);
            for (int j = 0; j < I; ++j) {
              double g = 0.0, u = 0.0;
              const int nb_g = j / 128, nb_u = (j + I) / 128;
              for (int kb = 0; kb < kb13; ++kb) {
                const double scg =
                    h_s13_f32[(static_cast<size_t>(e) * nb13 + nb_g) * kb13 +
                              kb];
                const double scu =
                    h_s13_f32[(static_cast<size_t>(e) * nb13 + nb_u) * kb13 +
                              kb];
                double sg_k = 0.0, su_k = 0.0;
                const int p0 = kb * 128, p1 = std::min(H, p0 + 128);
                for (int p = p0; p < p1; ++p) {
                  const double x =
                      h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
                  sg_k += x * fp8_e4m3_host_to_f64(
                                  h_w13[(static_cast<size_t>(e) * (2 * I) + j) *
                                            H +
                                        p]);
                  su_k += x * fp8_e4m3_host_to_f64(
                                  h_w13[(static_cast<size_t>(e) * (2 * I) + I +
                                         j) *
                                            H +
                                        p]);
                }
                g += sg_k * scg;
                u += su_k * scu;
              }
              inter[j] = silu_f64(g) * u;
            }
            for (int o = 0; o < H; ++o) {
              double y = 0.0;
              const int nb_o = o / 128;
              for (int kb = 0; kb < kb2; ++kb) {
                const double sc =
                    h_s2_f32[(static_cast<size_t>(e) * nb2 + nb_o) * kb2 + kb];
                double yk = 0.0;
                const int j0 = kb * 128, j1 = std::min(I, j0 + 128);
                for (int j = j0; j < j1; ++j)
                  yk += inter[j] *
                        fp8_e4m3_host_to_f64(
                            h_w2[(static_cast<size_t>(e) * H + o) * I + j]);
                y += yk * sc;
              }
              ref_s[ti * H + o] += wt * y;
            }
          }
        }
        double rmax = 1.0;
        for (double v : ref_s) rmax = std::max(rmax, std::abs(v));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "singlepass_fp8_%s M=%d", tag, M);
        check_metrics(lbl, compare_f64(ref_s, got_s), 1.5e-2 * rmax + 5e-2,
                      0.9995);
      }
    }
    return true;
  };

  if (!verify_shape("qwen4_35b", 256, 2048, 128, 8, true)) return false;
  if (!verify_shape("flashnext_123b", 512, 2560, 160, 10, false)) return false;
  return true;
}

bool test_dense_linear_ex_unified(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- Test 13: Unified Dense Linear Ex (FP8-QPN8 / NVFP4 / INT8-QPN8 / BF16 / BoundedLM M=1..160) ---\n");
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_real_distribution<float> sdist(0.0005f, 0.004f);

  const int32_t kK = 512;
  const int32_t kMaxM = 160;
  DevBuf d_ws(sess, 64u * 1024u * 1024u);

  std::vector<half> h_a(static_cast<size_t>(kMaxM) * kK);
  for (auto& v : h_a) v = f32_to_h(adist(rng));
  DevBuf d_a(sess, h_a.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));

  // 1. FP8-QPN8 (block_n=128, block_k=128) across M = 1..160: Standard, SiLU-Mul, MultiWeight+BA
  {
    const int32_t kN = 512;  // 256+256 for gated, or 256+128+64+64 for 4-way
    const int32_t num_bn = kN / 128;
    const int32_t num_bk = kK / 128;
    std::vector<uint8_t> h_raw(static_cast<size_t>(kN) * kK);
    for (auto& b : h_raw) {
      uint8_t v = static_cast<uint8_t>(bdist(rng));
      if ((v & 0x7Fu) == 0x7Fu) v = 0x7Eu;  // keep finite FP8 E4M3FN
      b = v;
    }
    std::vector<float> h_sc(static_cast<size_t>(num_bn) * num_bk);
    for (auto& s : h_sc) s = sdist(rng);

    std::vector<double> h_wf(static_cast<size_t>(kN) * kK);
    for (int r = 0; r < kN; ++r) {
      for (int c = 0; c < kK; ++c) {
        const float sc = h_sc[(r / 128) * num_bk + (c / 128)];
        h_wf[static_cast<size_t>(r) * kK + c] =
            fp8_e4m3_host_to_f64(h_raw[static_cast<size_t>(r) * kK + c]) * sc;
      }
    }

    DevBuf d_raw(sess, h_raw.size());
    DevBuf d_qpn8(sess, h_raw.size());
    DevBuf d_sc(sess, h_sc.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_raw.ptr, h_raw, stream));
    CHECK_OK(copy_h2d(d_sc.ptr, h_sc, stream));
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_raw.ptr, d_qpn8.ptr, 1, kN, kK,
                                         stream));

    // Standard across M = 1, 5, 8, 20, 40, 64, 80, 128, 160
    DevBuf d_out(sess, static_cast<size_t>(kMaxM) * kN * sizeof(half));
    for (int32_t m : {1, 5, 8, 20, 40, 64, 80, 128, 160}) {
      const void* wc[1] = {d_qpn8.ptr};
      const void* ws[1] = {d_sc.ptr};
      void* outs[1] = {d_out.ptr};
      int32_t wn[1] = {kN};
      int32_t on[1] = {kN};
      OnecatDenseLinearExDesc desc{};
      desc.a_fp16 = d_a.ptr;
      desc.w_codes = wc;
      desc.w_scales = ws;
      desc.outputs = outs;
      desc.w_n_list = wn;
      desc.out_n_list = on;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_weights = 1;
      desc.num_outs = 1;
      desc.m = m;
      desc.k = kK;
      desc.block_n = 128;
      desc.block_k = 128;
      desc.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      desc.layout = ONECAT_LAYOUT_FP8_QPN8;
      CHECK_OK(onecat_dense_linear_ex(sess, &desc, stream));

      std::vector<half> got_h(static_cast<size_t>(m) * kN);
      CHECK_OK(copy_d2h(got_h, d_out.ptr, stream));
      std::vector<double> ref(static_cast<size_t>(m) * kN, 0.0);
      std::vector<double> got(static_cast<size_t>(m) * kN, 0.0);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < kN; ++j) {
          double acc = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]) *
                   h_wf[static_cast<size_t>(j) * kK + kk];
          }
          ref[static_cast<size_t>(i) * kN + j] = acc;
          got[static_cast<size_t>(i) * kN + j] =
              h_to_f64(got_h[static_cast<size_t>(i) * kN + j]);
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "dense_ex_fp8_qpn8_std_m%d", m);
      check_metrics(label, compare_f64(ref, got), 3e-2, 0.9998);
    }

    // Fused Gate+Up+SiLU-Mul across M = 5, 20, 40, 80, 128
    const int32_t kNOut = kN / 2;
    DevBuf d_silu(sess, static_cast<size_t>(kMaxM) * kNOut * sizeof(half));
    for (int32_t m : {5, 20, 40, 80, 128}) {
      const void* wc[1] = {d_qpn8.ptr};
      const void* ws[1] = {d_sc.ptr};
      void* outs[1] = {d_silu.ptr};
      int32_t wn[1] = {kN};
      int32_t on[1] = {kNOut};
      OnecatDenseLinearExDesc desc{};
      desc.a_fp16 = d_a.ptr;
      desc.w_codes = wc;
      desc.w_scales = ws;
      desc.outputs = outs;
      desc.w_n_list = wn;
      desc.out_n_list = on;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_weights = 1;
      desc.num_outs = 1;
      desc.m = m;
      desc.k = kK;
      desc.block_n = 128;
      desc.block_k = 128;
      desc.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      desc.layout = ONECAT_LAYOUT_FP8_QPN8;
      desc.fuse_silu_mul = true;
      CHECK_OK(onecat_dense_linear_ex(sess, &desc, stream));

      std::vector<half> got_h(static_cast<size_t>(m) * kNOut);
      CHECK_OK(copy_d2h(got_h, d_silu.ptr, stream));
      std::vector<double> ref(static_cast<size_t>(m) * kNOut, 0.0);
      std::vector<double> got(static_cast<size_t>(m) * kNOut, 0.0);
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < kNOut; ++j) {
          double sg = 0.0, su = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            const double av = h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]);
            sg += av * h_wf[static_cast<size_t>(j) * kK + kk];
            su += av * h_wf[static_cast<size_t>(j + kNOut) * kK + kk];
          }
          ref[static_cast<size_t>(i) * kNOut + j] =
              (sg / (1.0 + std::exp(-sg))) * su;
          got[static_cast<size_t>(i) * kNOut + j] =
              h_to_f64(got_h[static_cast<size_t>(i) * kNOut + j]);
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "dense_ex_fp8_qpn8_silu_m%d", m);
      check_metrics(label, compare_f64(ref, got), 5e-2, 0.9995);
    }

    // Multi-Weight (2 separate FP8-QPN8 weights + FP16 BA tail -> 3 outputs)
    const int32_t n0 = 256, n1 = 256, n_ba = 24;
    DevBuf d_q0(sess, static_cast<size_t>(n0) * kK);
    DevBuf d_q1(sess, static_cast<size_t>(n1) * kK);
    DevBuf d_s0(sess, static_cast<size_t>(n0 / 128) * num_bk * sizeof(float));
    DevBuf d_s1(sess, static_cast<size_t>(n1 / 128) * num_bk * sizeof(float));
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_raw.ptr, d_q0.ptr, 1, n0, kK,
                                         stream));
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(
        static_cast<const uint8_t*>(d_raw.ptr) + static_cast<size_t>(n0) * kK,
        d_q1.ptr, 1, n1, kK, stream));
    CHECK_OK(onecat_memcpy_d2d_async(d_s0.ptr, d_sc.ptr, d_s0.bytes, stream));
    CHECK_OK(onecat_memcpy_d2d_async(
        d_s1.ptr,
        static_cast<const float*>(d_sc.ptr) +
            static_cast<size_t>(n0 / 128) * num_bk,
        d_s1.bytes, stream));

    std::vector<half> h_ba_w(static_cast<size_t>(n_ba) * kK);
    for (auto& v : h_ba_w) v = f32_to_h(adist(rng));
    DevBuf d_ba_w(sess, h_ba_w.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_ba_w.ptr, h_ba_w, stream));
    DevBuf d_o0(sess, static_cast<size_t>(kMaxM) * n0 * sizeof(half));
    DevBuf d_o1(sess, static_cast<size_t>(kMaxM) * n1 * sizeof(half));
    DevBuf d_oba(sess, static_cast<size_t>(kMaxM) * n_ba * sizeof(half));

    for (int32_t m : {5, 20, 80, 128}) {
      const void* wc[2] = {d_q0.ptr, d_q1.ptr};
      const void* ws[2] = {d_s0.ptr, d_s1.ptr};
      void* outs[2] = {d_o0.ptr, d_o1.ptr};
      int32_t wn[2] = {n0, n1};
      int32_t on[2] = {n0, n1};
      OnecatDenseLinearExDesc desc{};
      desc.a_fp16 = d_a.ptr;
      desc.w_codes = wc;
      desc.w_scales = ws;
      desc.ba_fp16_weight = d_ba_w.ptr;
      desc.outputs = outs;
      desc.out_ba = d_oba.ptr;
      desc.w_n_list = wn;
      desc.out_n_list = on;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_weights = 2;
      desc.num_outs = 2;
      desc.n_ba = n_ba;
      desc.m = m;
      desc.k = kK;
      desc.block_n = 128;
      desc.block_k = 128;
      desc.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
      desc.layout = ONECAT_LAYOUT_FP8_QPN8;
      CHECK_OK(onecat_dense_linear_ex(sess, &desc, stream));

      std::vector<half> g0(static_cast<size_t>(m) * n0);
      std::vector<half> g1(static_cast<size_t>(m) * n1);
      std::vector<half> gba(static_cast<size_t>(m) * n_ba);
      CHECK_OK(copy_d2h(g0, d_o0.ptr, stream));
      CHECK_OK(copy_d2h(g1, d_o1.ptr, stream));
      CHECK_OK(copy_d2h(gba, d_oba.ptr, stream));

      std::vector<double> r1(static_cast<size_t>(m) * n1), v1(r1.size());
      std::vector<double> rba(static_cast<size_t>(m) * n_ba), vba(rba.size());
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n1; ++j) {
          double acc = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]) *
                   h_wf[static_cast<size_t>(n0 + j) * kK + kk];
          }
          r1[static_cast<size_t>(i) * n1 + j] = acc;
          v1[static_cast<size_t>(i) * n1 + j] =
              h_to_f64(g1[static_cast<size_t>(i) * n1 + j]);
        }
        for (int j = 0; j < n_ba; ++j) {
          double acc = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]) *
                   h_to_f64(h_ba_w[static_cast<size_t>(j) * kK + kk]);
          }
          rba[static_cast<size_t>(i) * n_ba + j] = acc;
          vba[static_cast<size_t>(i) * n_ba + j] =
              h_to_f64(gba[static_cast<size_t>(i) * n_ba + j]);
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "dense_ex_fp8_multi_out1_m%d", m);
      check_metrics(label, compare_f64(r1, v1), 3e-2, 0.9998);
      std::snprintf(label, sizeof(label), "dense_ex_fp8_multi_ba_m%d", m);
      check_metrics(label, compare_f64(rba, vba), 3e-2, 0.9998);
    }
  }

  // 2. NVFP4-QPN2 Tiled HMMA (M=64, 80, 128, 160) & Split4
  {
    const int32_t kN = 256;
    std::vector<half> h_w(static_cast<size_t>(kN) * kK);
    for (auto& v : h_w) v = f32_to_h(adist(rng));
    DevBuf d_w(sess, h_w.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
    DevBuf d_raw_c(sess, static_cast<size_t>(kN) * (kK / 2));
    DevBuf d_raw_s(sess, static_cast<size_t>(kN) * (kK / 16));
    DevBuf d_qpn_c(sess, d_raw_c.bytes);
    DevBuf d_qpn_s(sess, d_raw_s.bytes);
    const float gs = 0.002f;
    OnecatQuantizeNvfp4Desc qd{};
    qd.src_fp16 = d_w.ptr;
    qd.out_codes = d_raw_c.ptr;
    qd.out_scales = d_raw_s.ptr;
    qd.num_rows = kN;
    qd.k = kK;
    qd.global_scale = gs;
    CHECK_OK(onecat_quantize_fp16_to_nvfp4_raw(&qd, stream));
    CHECK_OK(onecat_repack_nvfp4_to_qpn2(sess, d_raw_c.ptr, d_raw_s.ptr,
                                         d_qpn_c.ptr, d_qpn_s.ptr, kN, kK,
                                         stream));

    DevBuf d_out(sess, static_cast<size_t>(kMaxM) * kN * sizeof(half));
    DevBuf d_ref(sess, static_cast<size_t>(kMaxM) * kN * sizeof(half));
    for (int32_t m : {64, 80, 128, 160}) {
      OnecatGemmNvfp4Desc rd{};
      rd.input = d_a.ptr;
      rd.weight_codes = d_raw_c.ptr;
      rd.weight_scales = d_raw_s.ptr;
      rd.output = d_ref.ptr;
      rd.workspace = d_ws.ptr;
      rd.workspace_bytes = d_ws.bytes;
      rd.m = m;
      rd.n = kN;
      rd.k = kK;
      rd.global_scale_host = gs;
      rd.layout = ONECAT_LAYOUT_NVFP4_RAW;
      CHECK_OK(onecat_gemm_nvfp4(sess, &rd, stream));

      const void* wc[1] = {d_qpn_c.ptr};
      const void* ws[1] = {d_qpn_s.ptr};
      float gsv[1] = {gs};
      void* outs[1] = {d_out.ptr};
      int32_t wn[1] = {kN};
      int32_t on[1] = {kN};
      OnecatDenseLinearExDesc dd{};
      dd.a_fp16 = d_a.ptr;
      dd.w_codes = wc;
      dd.w_scales = ws;
      dd.global_scales = gsv;
      dd.outputs = outs;
      dd.w_n_list = wn;
      dd.out_n_list = on;
      dd.workspace = d_ws.ptr;
      dd.workspace_bytes = d_ws.bytes;
      dd.num_weights = 1;
      dd.num_outs = 1;
      dd.m = m;
      dd.k = kK;
      dd.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1;
      dd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
      CHECK_OK(onecat_dense_linear_ex(sess, &dd, stream));

      std::vector<half> hr(static_cast<size_t>(m) * kN), hg(hr.size());
      CHECK_OK(copy_d2h(hr, d_ref.ptr, stream));
      CHECK_OK(copy_d2h(hg, d_out.ptr, stream));
      std::vector<double> dr(hr.size()), dg(hg.size());
      for (size_t i = 0; i < hr.size(); ++i) {
        dr[i] = h_to_f64(hr[i]);
        dg[i] = h_to_f64(hg[i]);
      }
      char label[64];
      std::snprintf(label, sizeof(label), "dense_ex_nvfp4_tiled_m%d", m);
      check_metrics(label, compare_f64(dr, dg), 2e-2, 0.9999);
    }
  }

  // 2b. INT8-QPN8 Tiled HMMA (M=64, 80, 128, 160) & BF16 Tiled HMMA (Standard + SiLU-Mul)
  {
    const int32_t kN = 256;
    std::vector<half> h_w(static_cast<size_t>(kN) * kK);
    for (auto& v : h_w) v = f32_to_h(adist(rng));
    DevBuf d_w(sess, h_w.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
    DevBuf d_q8(sess, static_cast<size_t>(kN) * kK);
    DevBuf d_sc8(sess, static_cast<size_t>(kK / 128) * kN * sizeof(half));
    const void* srcs[1] = {d_w.ptr};
    int32_t ns[1] = {kN};
    CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, ns, 1, d_q8.ptr, d_sc8.ptr,
                                              kK, stream));

    DevBuf d_out(sess, static_cast<size_t>(kMaxM) * kN * sizeof(half));
    for (int32_t m : {64, 80, 128, 160}) {
      void* outs[1] = {d_out.ptr};
      int32_t on[1] = {kN};
      OnecatGemmInt8Qpn8Desc gd{};
      gd.a = d_a.ptr;
      gd.codes = d_q8.ptr;
      gd.scales_f16 = d_sc8.ptr;
      gd.outputs = outs;
      gd.n_list = on;
      gd.num_outs = 1;
      gd.m = m;
      gd.k = kK;
      gd.alpha = 1.0f;
      CHECK_OK(onecat_gemm_int8_qpn8_sm70(&gd, stream));

      std::vector<half> got_h(static_cast<size_t>(m) * kN);
      CHECK_OK(copy_d2h(got_h, d_out.ptr, stream));
      std::vector<double> ref(got_h.size()), got(got_h.size());
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < kN; ++j) {
          double acc = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]) *
                   h_to_f64(h_w[static_cast<size_t>(j) * kK + kk]);
          }
          ref[static_cast<size_t>(i) * kN + j] = acc;
          got[static_cast<size_t>(i) * kN + j] =
              h_to_f64(got_h[static_cast<size_t>(i) * kN + j]);
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "dense_int8_qpn8_tiled_m%d", m);
      check_metrics(label, compare_f64(ref, got), 0.15, 0.9995);
    }

    // BF16 Tiled HMMA (Standard + Fused SiLU-Mul)
    std::vector<uint16_t> h_bf16(h_w.size());
    for (size_t i = 0; i < h_w.size(); ++i) {
      const float f = h_to_f32(h_w[i]);
      uint32_t u = 0;
      std::memcpy(&u, &f, sizeof(u));
      h_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    DevBuf d_bf16(sess, h_bf16.size() * sizeof(uint16_t));
    CHECK_OK(copy_h2d(d_bf16.ptr, h_bf16, stream));
    const void* bwc[1] = {d_bf16.ptr};
    void* bouts[1] = {d_out.ptr};
    int32_t bwn[1] = {kN};
    int32_t bon[1] = {kN / 2};
    OnecatDenseLinearExDesc bd{};
    bd.a_fp16 = d_a.ptr;
    bd.w_codes = bwc;
    bd.outputs = bouts;
    bd.w_n_list = bwn;
    bd.out_n_list = bon;
    bd.num_weights = 1;
    bd.num_outs = 1;
    bd.m = 80;
    bd.k = kK;
    bd.weight_dtype = ONECAT_DTYPE_BF16;
    bd.layout = ONECAT_LAYOUT_ROW_MAJOR;
    bd.fuse_silu_mul = true;
    CHECK_OK(onecat_dense_linear_ex(sess, &bd, stream));
    std::vector<half> got_bf(static_cast<size_t>(80) * (kN / 2));
    CHECK_OK(copy_d2h(got_bf, d_out.ptr, stream));
    std::vector<double> ref_bf(got_bf.size()), g_bf(got_bf.size());
    for (int i = 0; i < 80; ++i) {
      for (int j = 0; j < kN / 2; ++j) {
        double sg = 0.0, su = 0.0;
        for (int kk = 0; kk < kK; ++kk) {
          const double av = h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]);
          sg += av * onecat::sm70::bf16_bits_to_f32(
                         h_bf16[static_cast<size_t>(j) * kK + kk]);
          su += av * onecat::sm70::bf16_bits_to_f32(
                         h_bf16[static_cast<size_t>(j + kN / 2) * kK + kk]);
        }
        ref_bf[static_cast<size_t>(i) * (kN / 2) + j] =
            (sg / (1.0 + std::exp(-sg))) * su;
        g_bf[static_cast<size_t>(i) * (kN / 2) + j] =
            h_to_f64(got_bf[static_cast<size_t>(i) * (kN / 2) + j]);
      }
    }
    check_metrics("dense_ex_bf16_tiled_silu_m80", compare_f64(ref_bf, g_bf),
                  5e-2, 0.9998);
  }

  // 3. Extended BoundedW8A8 LM Head (M = 64, 80, 128, 160) exact argmax parity
  {
    const int32_t kV = 512;
    std::vector<half> h_lm(static_cast<size_t>(kV) * kK);
    for (auto& v : h_lm) v = f32_to_h(adist(rng));
    DevBuf d_lm(sess, h_lm.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_lm.ptr, h_lm, stream));
    DevBuf d_wi8(sess, static_cast<size_t>(kV) * kK);
    DevBuf d_sg(sess, static_cast<size_t>(kV) * (kK / 128) * sizeof(half));
    DevBuf d_ew(sess, static_cast<size_t>(kV) * 2 * sizeof(float));
    CHECK_OK(onecat_quantize_fp16_to_int8_g128_bounded(
        d_lm.ptr, d_wi8.ptr, d_sg.ptr, static_cast<float*>(d_ew.ptr), kV, kK,
        stream));

    DevBuf d_packed(sess, static_cast<size_t>(kMaxM) * 8u);
    for (int32_t m : {64, 80, 128, 160}) {
      OnecatBoundedLmHeadDesc bd{};
      bd.x_fp16 = d_a.ptr;
      bd.w_fp16 = d_lm.ptr;
      bd.w_i8 = d_wi8.ptr;
      bd.s_g128_fp16 = d_sg.ptr;
      bd.e_row_l2 = static_cast<const float*>(d_ew.ptr);
      bd.gather_packed = d_packed.ptr;
      bd.workspace = d_ws.ptr;
      bd.workspace_bytes = d_ws.bytes;
      bd.out_packed = d_packed.ptr;
      bd.tp_size = 1;
      bd.m = m;
      bd.n_local = kV;
      bd.k = kK;
      bd.vocab_offset = 0;
      CHECK_OK(onecat_bounded_int8_lm_head_phase1(&bd, stream));
      CHECK_OK(onecat_bounded_int8_lm_head_phase2(&bd, stream));

      std::vector<uint32_t> got_p(static_cast<size_t>(m) * 2u);
      CHECK_OK(copy_d2h(got_p, d_packed.ptr, stream));
      int mismatches = 0;
      for (int i = 0; i < m; ++i) {
        double best_v = -1e30;
        int32_t best_id = 0;
        for (int v = 0; v < kV; ++v) {
          double acc = 0.0;
          for (int kk = 0; kk < kK; ++kk) {
            acc += h_to_f64(h_a[static_cast<size_t>(i) * kK + kk]) *
                   h_to_f64(h_lm[static_cast<size_t>(v) * kK + kk]);
          }
          if (acc > best_v) {
            best_v = acc;
            best_id = v;
          }
        }
        const int32_t got_id = static_cast<int32_t>(got_p[i * 2 + 1]);
        if (got_id != best_id) {
          ++mismatches;
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "bounded_w8a8_lm_head_m%d", m);
      CHECK_COND(mismatches == 0, label);
      std::printf("[PASS] %-42s exact_argmax_mismatches=0/%d\n", label, m);
    }
  }
  return true;
}

// ============================================================================
// Test 14: Quantized MoE GeGLU + per_expert_scale (FP8/NVFP4) & LoRA BGMV
// ============================================================================

double gelu_tanh_f64(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

bool test_moe_geglu_and_lora_bgmv(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- 14. Quantized MoE GeGLU + per_expert_scale & LoRA BGMV ---\n");
  std::mt19937 rng(202606);
  std::uniform_real_distribution<float> act_dist(-0.4f, 0.4f);

  // (a) FP8 Block32 / Block128 MoE GeGLU + per_expert_scale
  {
    const int E = 8, top_k = 2, H = 128, I = 128;
    std::vector<float> h_exp_scale(E);
    for (int e = 0; e < E; ++e) h_exp_scale[e] = 0.6f + 0.15f * static_cast<float>(e);
    DevBuf d_exp_scale(sess, h_exp_scale.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_exp_scale.ptr, h_exp_scale, stream));
    DevBuf d_ws(sess, 4u * 1024u * 1024u);

    for (int cfg = 0; cfg < 2; ++cfg) {
      const int bn = (cfg == 0) ? 32 : 128;
      const int bk = (cfg == 0) ? 32 : 128;
      const int n13_blks = (2 * I + bn - 1) / bn;
      const int k13_blks = (H + bk - 1) / bk;
      const int n2_blks = (H + bn - 1) / bn;
      const int k2_blks = (I + bk - 1) / bk;

      std::vector<uint8_t> h_w13(static_cast<size_t>(E) * 2 * I * H);
      std::vector<float> h_s13(static_cast<size_t>(E) * n13_blks * k13_blks);
      std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * I);
      std::vector<float> h_s2(static_cast<size_t>(E) * n2_blks * k2_blks);
      std::uniform_real_distribution<float> sc_dist(0.05f, 0.25f);
      for (auto& b : h_w13) b = random_fp8_weight(rng);
      for (auto& s : h_s13) s = sc_dist(rng);
      for (auto& b : h_w2) b = random_fp8_weight(rng);
      for (auto& s : h_s2) s = sc_dist(rng);

      std::vector<double> w13_ref(h_w13.size()), w2_ref(h_w2.size());
      for (int e = 0; e < E; ++e) {
        for (int n = 0; n < 2 * I; ++n) {
          for (int k = 0; k < H; ++k) {
            const size_t wi = (static_cast<size_t>(e) * (2 * I) + n) * H + k;
            const size_t si =
                (static_cast<size_t>(e) * n13_blks + (n / bn)) * k13_blks + (k / bk);
            w13_ref[wi] = fp8_e4m3_host_to_f64(h_w13[wi]) * h_s13[si];
          }
        }
        for (int n = 0; n < H; ++n) {
          for (int k = 0; k < I; ++k) {
            const size_t wi = (static_cast<size_t>(e) * H + n) * I + k;
            const size_t si =
                (static_cast<size_t>(e) * n2_blks + (n / bn)) * k2_blks + (k / bk);
            w2_ref[wi] = fp8_e4m3_host_to_f64(h_w2[wi]) * h_s2[si];
          }
        }
      }

      DevBuf d_w13(sess, h_w13.size()), d_s13(sess, h_s13.size() * sizeof(float));
      DevBuf d_w2(sess, h_w2.size()), d_s2(sess, h_s2.size() * sizeof(float));
      CHECK_OK(copy_h2d(d_w13.ptr, h_w13, stream));
      CHECK_OK(copy_h2d(d_s13.ptr, h_s13, stream));
      CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));
      CHECK_OK(copy_h2d(d_s2.ptr, h_s2, stream));

      const std::vector<int> ms = (cfg == 0) ? std::vector<int>{1, 24}
                                             : std::vector<int>{24};
      for (int M : ms) {
        std::vector<half> h_in(static_cast<size_t>(M) * H);
        for (auto& v : h_in) v = f32_to_h(act_dist(rng));
        std::vector<int32_t> eids(static_cast<size_t>(M) * top_k);
        std::vector<float> ews(static_cast<size_t>(M) * top_k);
        for (int t = 0; t < M; ++t) {
          eids[t * 2 + 0] = (t * 3) % E;
          eids[t * 2 + 1] = (t * 3 + 5) % E;
          ews[t * 2 + 0] = 0.65f;
          ews[t * 2 + 1] = 0.35f;
        }

        std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
        for (int t = 0; t < M; ++t) {
          for (int ki = 0; ki < top_k; ++ki) {
            const int e = eids[t * top_k + ki];
            const double wt = static_cast<double>(ews[t * top_k + ki]) * h_exp_scale[e];
            std::vector<double> inter(I, 0.0);
            for (int j = 0; j < I; ++j) {
              double g = 0.0, u = 0.0;
              for (int p = 0; p < H; ++p) {
                const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
                g += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
                u += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
              }
              inter[j] = gelu_tanh_f64(g) * u;
            }
            for (int o = 0; o < H; ++o) {
              double y = 0.0;
              for (int j = 0; j < I; ++j) {
                y += inter[j] * w2_ref[(static_cast<size_t>(e) * H + o) * I + j];
              }
              ref[static_cast<size_t>(t) * H + o] += wt * y;
            }
          }
        }

        DevBuf d_in(sess, h_in.size() * sizeof(half));
        DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
        DevBuf d_ews(sess, ews.size() * sizeof(float));
        DevBuf d_out(sess, ref.size() * sizeof(half));
        CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
        CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
        CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

        OnecatMoeFusedDesc md{};
        md.hidden_states = d_in.ptr;
        md.w13_codes = d_w13.ptr;
        md.w13_scales = d_s13.ptr;
        md.w2_codes = d_w2.ptr;
        md.w2_scales = d_s2.ptr;
        md.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
        md.expert_weights = static_cast<const float*>(d_ews.ptr);
        md.output = d_out.ptr;
        md.workspace = d_ws.ptr;
        md.workspace_bytes = d_ws.bytes;
        md.num_tokens = M;
        md.num_experts = E;
        md.top_k = top_k;
        md.hidden_size = H;
        md.intermediate_size = I;
        md.swiglu_limit = 0.0f;
        md.layout = ONECAT_LAYOUT_FP8_BLOCK32;
        md.block_n = bn;
        md.block_k = bk;
        md.per_expert_scale = static_cast<const float*>(d_exp_scale.ptr);
        md.activation = ONECAT_MOE_ACT_GEGLU;

        if (cfg == 0) {
          CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));
        } else {
          CHECK_OK(onecat_moe_fp8_block128_prefill(sess, &md, stream));
        }
        std::vector<half> h_out(ref.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "moe_fp8_b%d_geglu_es_m%d", bn, M);
        check_metrics(lbl, compare_f64(ref, got), 3e-2, 0.9995);

        if (cfg == 0 && M == 1) {
          DevBuf d_out_f32(sess, ref.size() * sizeof(float));
          md.output = d_out_f32.ptr;
          CHECK_OK(onecat_moe_fused_forward_fp32(sess, &md, stream));
          std::vector<float> h_f32(ref.size());
          CHECK_OK(copy_d2h(h_f32, d_out_f32.ptr, stream));
          std::vector<double> got_f32(h_f32.begin(), h_f32.end());
          check_metrics("moe_fp8_b32_geglu_es_fp32_m1", compare_f64(ref, got_f32),
                        3e-2, 0.9995);
        }
      }
    }
  }

  // (b) NVFP4 Grouped (RAW + QPN2) MoE GeGLU + per_expert_scale
  {
    const int E = 8, top_k = 2, H = 128, I = 128;
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::vector<uint8_t> h_w13(static_cast<size_t>(E) * (2 * I) * (H / 2));
    std::vector<uint8_t> h_s13(static_cast<size_t>(E) * (2 * I) * (H / 16));
    std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16));
    std::vector<float> h_gs13(E), h_gs2(E), h_exp_scale(E);
    for (auto& b : h_w13) b = static_cast<uint8_t>((nib_dist(rng) << 4) | nib_dist(rng));
    for (auto& s : h_s13) s = random_fp8_pos_scale(rng);
    for (auto& b : h_w2) b = static_cast<uint8_t>((nib_dist(rng) << 4) | nib_dist(rng));
    for (auto& s : h_s2) s = random_fp8_pos_scale(rng);
    for (int e = 0; e < E; ++e) {
      h_gs13[e] = 0.08f + 0.01f * static_cast<float>(e);
      h_gs2[e] = 0.08f + 0.01f * static_cast<float>(e);
      h_exp_scale[e] = 0.7f + 0.12f * static_cast<float>(e);
    }

    std::vector<double> w13_ref(static_cast<size_t>(E) * (2 * I) * H);
    std::vector<double> w2_ref(static_cast<size_t>(E) * H * I);
    for (int e = 0; e < E; ++e) {
      for (int n = 0; n < 2 * I; ++n) {
        for (int k = 0; k < H; ++k) {
          const uint8_t byte =
              h_w13[(static_cast<size_t>(e) * (2 * I) + n) * (H / 2) + (k / 2)];
          const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0Fu);
          const uint8_t sb =
              h_s13[(static_cast<size_t>(e) * (2 * I) + n) * (H / 16) + (k / 16)];
          w13_ref[(static_cast<size_t>(e) * (2 * I) + n) * H + k] =
              kE2M1Host[nib] * fp8_e4m3_host_to_f64(sb) * h_gs13[e];
        }
      }
      for (int n = 0; n < H; ++n) {
        for (int k = 0; k < I; ++k) {
          const uint8_t byte =
              h_w2[(static_cast<size_t>(e) * H + n) * (I / 2) + (k / 2)];
          const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0Fu);
          const uint8_t sb =
              h_s2[(static_cast<size_t>(e) * H + n) * (I / 16) + (k / 16)];
          w2_ref[(static_cast<size_t>(e) * H + n) * I + k] =
              kE2M1Host[nib] * fp8_e4m3_host_to_f64(sb) * h_gs2[e];
        }
      }
    }

    DevBuf d_w13_raw(sess, h_w13.size()), d_s13_raw(sess, h_s13.size());
    DevBuf d_w2_raw(sess, h_w2.size()), d_s2_raw(sess, h_s2.size());
    DevBuf d_w13_qpn(sess, h_w13.size()), d_s13_qpn(sess, h_s13.size());
    DevBuf d_w2_qpn(sess, h_w2.size()), d_s2_qpn(sess, h_s2.size());
    DevBuf d_gs13(sess, h_gs13.size() * sizeof(float));
    DevBuf d_gs2(sess, h_gs2.size() * sizeof(float));
    DevBuf d_exp_scale(sess, h_exp_scale.size() * sizeof(float));
    DevBuf d_ws(sess, 4u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_w13_raw.ptr, h_w13, stream));
    CHECK_OK(copy_h2d(d_s13_raw.ptr, h_s13, stream));
    CHECK_OK(copy_h2d(d_w2_raw.ptr, h_w2, stream));
    CHECK_OK(copy_h2d(d_s2_raw.ptr, h_s2, stream));
    CHECK_OK(copy_h2d(d_gs13.ptr, h_gs13, stream));
    CHECK_OK(copy_h2d(d_gs2.ptr, h_gs2, stream));
    CHECK_OK(copy_h2d(d_exp_scale.ptr, h_exp_scale, stream));

    OnecatMoeNvfp4PrepackDesc pd13{d_w13_raw.ptr, d_s13_raw.ptr, d_w13_qpn.ptr,
                                   d_s13_qpn.ptr, E, 2 * I, H, false, true};
    OnecatMoeNvfp4PrepackDesc pd2{d_w2_raw.ptr, d_s2_raw.ptr, d_w2_qpn.ptr,
                                  d_s2_qpn.ptr, E, H, I, false, false};
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&pd13, stream));
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&pd2, stream));

    for (int M : {2, 20}) {
      std::vector<half> h_in(static_cast<size_t>(M) * H);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng));
      std::vector<int32_t> eids(static_cast<size_t>(M) * top_k);
      std::vector<float> ews(static_cast<size_t>(M) * top_k);
      for (int t = 0; t < M; ++t) {
        eids[t * 2 + 0] = (t * 2 + 1) % E;
        eids[t * 2 + 1] = (t * 2 + 4) % E;
        ews[t * 2 + 0] = 0.6f;
        ews[t * 2 + 1] = 0.4f;
      }

      std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
      for (int t = 0; t < M; ++t) {
        for (int ki = 0; ki < top_k; ++ki) {
          const int e = eids[t * top_k + ki];
          const double wt = static_cast<double>(ews[t * top_k + ki]) * h_exp_scale[e];
          std::vector<double> inter(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
              u += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
            }
            inter[j] = gelu_tanh_f64(g) * u;
          }
          for (int o = 0; o < H; ++o) {
            double y = 0.0;
            for (int j = 0; j < I; ++j) {
              y += inter[j] * w2_ref[(static_cast<size_t>(e) * H + o) * I + j];
            }
            ref[static_cast<size_t>(t) * H + o] += wt * y;
          }
        }
      }

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out(sess, ref.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      for (int mode = 0; mode < 2; ++mode) {
        OnecatMoeNvfp4GroupedDesc gd{};
        gd.hidden_states = d_in.ptr;
        gd.w13_codes = (mode == 0) ? d_w13_raw.ptr : d_w13_qpn.ptr;
        gd.w13_scales = (mode == 0) ? d_s13_raw.ptr : d_s13_qpn.ptr;
        gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
        gd.w13_global_scale_host = 1.0f;
        gd.w2_codes = (mode == 0) ? d_w2_raw.ptr : d_w2_qpn.ptr;
        gd.w2_scales = (mode == 0) ? d_s2_raw.ptr : d_s2_qpn.ptr;
        gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
        gd.w2_global_scale_host = 1.0f;
        gd.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
        gd.expert_weights = static_cast<const float*>(d_ews.ptr);
        gd.output = d_out.ptr;
        gd.workspace = d_ws.ptr;
        gd.workspace_bytes = d_ws.bytes;
        gd.num_tokens = M;
        gd.num_experts = E;
        gd.top_k = top_k;
        gd.hidden_size = H;
        gd.intermediate_size = I;
        gd.layout =
            (mode == 0) ? ONECAT_LAYOUT_NVFP4_RAW : ONECAT_LAYOUT_NVFP4_QPN2;
        gd.per_expert_scale = static_cast<const float*>(d_exp_scale.ptr);
        gd.activation = ONECAT_MOE_ACT_GEGLU;

        CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
        std::vector<half> h_out(ref.size());
        CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
        std::vector<double> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);
        double rmax = 1.0;
        for (double v : ref) rmax = std::max(rmax, std::abs(v));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "moe_nvfp4_%s_geglu_es_m%d",
                      mode == 0 ? "raw" : "qpn2", M);
        check_metrics(lbl, compare_f64(ref, got), 8e-3 * rmax + 2e-2, 0.9998);
      }
    }
  }

  // (c) Dynamic Multi-Tenant LoRA Batched BGMV (`onecat_lora_bgmv_add_fp16`)
  {
    struct LoraCase {
      int in_f, out_f, max_r, r0, r1;
      const char* name;
    };
    const LoraCase cases[] = {
        {128, 192, 16, 16, 8, "lora_bgmv_aligned_mixed"},
        {77, 95, 13, 13, 5, "lora_bgmv_unaligned_mixed"},
    };
    const std::vector<int32_t> tok_adapters = {-1, 0, 1, 0};
    const std::vector<float> scales = {1.5f, 0.75f};
    const int num_tokens = static_cast<int>(tok_adapters.size());
    const int num_adapters = 2;

    for (const auto& lc : cases) {
      const std::vector<int32_t> ranks = {lc.r0, lc.r1};
      std::vector<half> h_in(static_cast<size_t>(num_tokens) * lc.in_f);
      std::vector<half> h_out_init(static_cast<size_t>(num_tokens) * lc.out_f);
      std::vector<half> h_la(static_cast<size_t>(num_adapters) * lc.max_r * lc.in_f);
      std::vector<half> h_lb(static_cast<size_t>(num_adapters) * lc.out_f * lc.max_r);
      for (auto& v : h_in) v = f32_to_h(act_dist(rng));
      for (auto& v : h_out_init) v = f32_to_h(act_dist(rng));
      for (auto& v : h_la) v = f32_to_h(act_dist(rng));
      for (auto& v : h_lb) v = f32_to_h(act_dist(rng));

      std::vector<double> ref(h_out_init.size());
      for (size_t i = 0; i < h_out_init.size(); ++i) ref[i] = h_to_f64(h_out_init[i]);
      for (int t = 0; t < num_tokens; ++t) {
        const int a = tok_adapters[t];
        if (a < 0) continue;
        const int r_act = ranks[a];
        std::vector<double> mid(r_act, 0.0);
        for (int r = 0; r < r_act; ++r) {
          double acc = 0.0;
          for (int i = 0; i < lc.in_f; ++i) {
            acc += h_to_f64(h_in[static_cast<size_t>(t) * lc.in_f + i]) *
                   h_to_f64(h_la[(static_cast<size_t>(a) * lc.max_r + r) * lc.in_f + i]);
          }
          mid[r] = acc;
        }
        for (int o = 0; o < lc.out_f; ++o) {
          double acc = 0.0;
          for (int r = 0; r < r_act; ++r) {
            acc += mid[r] *
                   h_to_f64(h_lb[(static_cast<size_t>(a) * lc.out_f + o) * lc.max_r + r]);
          }
          ref[static_cast<size_t>(t) * lc.out_f + o] += scales[a] * acc;
        }
      }

      DevBuf d_in(sess, h_in.size() * sizeof(half));
      DevBuf d_out(sess, h_out_init.size() * sizeof(half));
      DevBuf d_la(sess, h_la.size() * sizeof(half));
      DevBuf d_lb(sess, h_lb.size() * sizeof(half));
      DevBuf d_sc(sess, scales.size() * sizeof(float));
      DevBuf d_rk(sess, ranks.size() * sizeof(int32_t));
      DevBuf d_ta(sess, tok_adapters.size() * sizeof(int32_t));
      DevBuf d_scr(sess, static_cast<size_t>(num_tokens) * lc.max_r * sizeof(float));
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(copy_h2d(d_out.ptr, h_out_init, stream));
      CHECK_OK(copy_h2d(d_la.ptr, h_la, stream));
      CHECK_OK(copy_h2d(d_lb.ptr, h_lb, stream));
      CHECK_OK(copy_h2d(d_sc.ptr, scales, stream));
      CHECK_OK(copy_h2d(d_rk.ptr, ranks, stream));
      CHECK_OK(copy_h2d(d_ta.ptr, tok_adapters, stream));

      OnecatLoraBgmvDesc ld{};
      ld.input = d_in.ptr;
      ld.output = d_out.ptr;
      ld.lora_a = d_la.ptr;
      ld.lora_b = d_lb.ptr;
      ld.adapter_scales = static_cast<const float*>(d_sc.ptr);
      ld.adapter_ranks = static_cast<const int32_t*>(d_rk.ptr);
      ld.token_adapters = static_cast<const int32_t*>(d_ta.ptr);
      ld.scratch = d_scr.ptr;
      ld.num_tokens = num_tokens;
      ld.in_features = lc.in_f;
      ld.out_features = lc.out_f;
      ld.num_adapters = num_adapters;
      ld.max_rank = lc.max_r;
      CHECK_OK(onecat_lora_bgmv_add_fp16(&ld, stream));

      std::vector<half> h_out(h_out_init.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      // Token 0 (adapter == -1) must be bit-exact untouched!
      int skip_diffs = 0;
      for (int o = 0; o < lc.out_f; ++o) {
        if (h_to_u16(h_out[o]) != h_to_u16(h_out_init[o])) ++skip_diffs;
      }
      CHECK_COND(skip_diffs == 0, "lora_bgmv modified skipped token (adapter=-1)");
      std::vector<double> got(h_out.size());
      for (size_t i = 0; i < h_out.size(); ++i) got[i] = h_to_f64(h_out[i]);
      check_metrics(lc.name, compare_f64(ref, got), 5e-3, 0.9999);
    }
  }
  return true;
}

// ============================================================================
// Test 15: Mini-PD Dual-Session / Dual-Stream BSS Isolation Regression
//          (fp16_hmma_tiny_n per-session scratch + moe_router m<=8 vs m=16)
// ============================================================================

bool test_mini_pd_concurrent_bss_isolation(OnecatSession sess,
                                           OnecatStream stream) {
  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  OnecatSession sess2 = nullptr;
  CHECK_OK(onecat_session_create(0, &sess2));
  OnecatStream stream2 = onecat_session_compute_stream(sess2);

  // 15a. Concurrent 2-session fp16_hmma_tiny_n_sm70_kernel (split_k > 1):
  //      Session A: Qwen3.5-27B in_proj_ba (M=40, N=24, K=5120 -> split_k=5)
  //      Session B: Qwen4      in_proj_ba (M=16, N=16, K=2048 -> split_k=4)
  {
    const int Ma = 40, Na = 24, Ka = 5120;
    const int Mb = 16, Nb = 16, Kb = 2048;
    std::vector<half> h_aa(static_cast<size_t>(Ma) * Ka);
    std::vector<half> h_ba(static_cast<size_t>(Na) * Ka);
    std::vector<half> h_ab(static_cast<size_t>(Mb) * Kb);
    std::vector<half> h_bb(static_cast<size_t>(Nb) * Kb);
    for (auto& v : h_aa) v = f32_to_h(dist(rng));
    for (auto& v : h_ba) v = f32_to_h(dist(rng));
    for (auto& v : h_ab) v = f32_to_h(dist(rng));
    for (auto& v : h_bb) v = f32_to_h(dist(rng));

    DevBuf d_aa(sess, h_aa.size() * sizeof(half));
    DevBuf d_ba(sess, h_ba.size() * sizeof(half));
    DevBuf d_ca(sess, static_cast<size_t>(Ma) * Na * sizeof(half));
    DevBuf d_ab(sess2, h_ab.size() * sizeof(half));
    DevBuf d_bb(sess2, h_bb.size() * sizeof(half));
    DevBuf d_cb(sess2, static_cast<size_t>(Mb) * Nb * sizeof(half));
    CHECK_OK(copy_h2d(d_aa.ptr, h_aa, stream));
    CHECK_OK(copy_h2d(d_ba.ptr, h_ba, stream));
    CHECK_OK(copy_h2d(d_ab.ptr, h_ab, stream2));
    CHECK_OK(copy_h2d(d_bb.ptr, h_bb, stream2));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_stream_sync(stream2));

    OnecatGemmFp16Desc da{d_aa.ptr, d_ba.ptr, nullptr, d_ca.ptr, Ma, Na, Ka,
                          1.0f,     0.0f,     false,   true};
    OnecatGemmFp16Desc db{d_ab.ptr, d_bb.ptr, nullptr, d_cb.ptr, Mb, Nb, Kb,
                          1.0f,     0.0f,     false,   true};

    // Serial baselines
    CHECK_OK(onecat_gemm_fp16(sess, &da, stream));
    std::vector<half> ref_a(static_cast<size_t>(Ma) * Na);
    CHECK_OK(copy_d2h(ref_a, d_ca.ptr, stream));
    CHECK_OK(onecat_gemm_fp16(sess2, &db, stream2));
    std::vector<half> ref_b(static_cast<size_t>(Mb) * Nb);
    CHECK_OK(copy_d2h(ref_b, d_cb.ptr, stream2));

    // 16 concurrent dual-session waves
    for (int it = 0; it < 16; ++it) {
      CHECK_OK(onecat_memset_async(d_ca.ptr, 0, d_ca.bytes, stream));
      CHECK_OK(onecat_memset_async(d_cb.ptr, 0, d_cb.bytes, stream2));
      CHECK_OK(onecat_gemm_fp16(sess, &da, stream));
      CHECK_OK(onecat_gemm_fp16(sess2, &db, stream2));
      std::vector<half> got_a(ref_a.size()), got_b(ref_b.size());
      CHECK_OK(copy_d2h(got_a, d_ca.ptr, stream));
      CHECK_OK(copy_d2h(got_b, d_cb.ptr, stream2));
      int diff_a = 0, diff_b = 0;
      for (size_t i = 0; i < ref_a.size(); ++i)
        if (h_to_u16(got_a[i]) != h_to_u16(ref_a[i])) ++diff_a;
      for (size_t i = 0; i < ref_b.size(); ++i)
        if (h_to_u16(got_b[i]) != h_to_u16(ref_b[i])) ++diff_b;
      CHECK_COND(diff_a == 0 && diff_b == 0,
                 "concurrent 2-session fp16_hmma_tiny_n drifted vs serial");
    }
    std::printf(
        "[PASS] mini_pd_concurrent_fp16_tiny_n (2 sessions x 16 waves bit-exact)\n");
  }

  // 15b. Concurrent 2-stream moe_router_plan_shared_up: M=8 vs M=16 isolation
  //      (RSI-0001 / RSI-0020: split g_rsp_m16_done_counter from g_rsp_done_counter)
  {
    const int H = 2048, E = 256, I = 128, K = 8;
    std::vector<half> h_rw(static_cast<size_t>(E) * H);
    std::vector<half> h_sw(static_cast<size_t>(2 * I) * H);
    std::vector<half> h_x8(static_cast<size_t>(8) * H);
    std::vector<half> h_x16(static_cast<size_t>(16) * H);
    for (auto& v : h_rw) v = f32_to_h(dist(rng));
    for (auto& v : h_sw) v = f32_to_h(dist(rng));
    for (auto& v : h_x8) v = f32_to_h(dist(rng));
    for (auto& v : h_x16) v = f32_to_h(dist(rng));

    DevBuf d_rw_raw(sess, h_rw.size() * sizeof(half));
    DevBuf d_sw_raw(sess, h_sw.size() * sizeof(half));
    DevBuf d_rw_p(sess, h_rw.size() * sizeof(half));
    DevBuf d_sw_p(sess, h_sw.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_rw_raw.ptr, h_rw, stream));
    CHECK_OK(copy_h2d(d_sw_raw.ptr, h_sw, stream));
    CHECK_OK(onecat_router_pack_fp16_weights(
        d_rw_raw.ptr, d_rw_p.ptr, d_sw_raw.ptr, d_sw_p.ptr, stream));
    CHECK_OK(onecat_stream_sync(stream));

    DevBuf d_x8(sess, h_x8.size() * sizeof(half));
    DevBuf d_sout8(sess, static_cast<size_t>(8) * I * sizeof(half));
    DevBuf d_w8(sess, static_cast<size_t>(8 * K) * sizeof(float));
    DevBuf d_p8(sess, static_cast<size_t>(8 * K) * sizeof(int32_t));
    DevBuf d_g8(sess, static_cast<size_t>(E) * sizeof(int32_t));
    DevBuf d_o8(sess, static_cast<size_t>(E + 1) * sizeof(int32_t));
    CHECK_OK(copy_h2d(d_x8.ptr, h_x8, stream));

    DevBuf d_x16(sess2, h_x16.size() * sizeof(half));
    DevBuf d_rout16(sess2, static_cast<size_t>(16) * E * sizeof(half));
    DevBuf d_sout16(sess2, static_cast<size_t>(16) * I * sizeof(half));
    DevBuf d_w16(sess2, static_cast<size_t>(16 * K) * sizeof(float));
    DevBuf d_p16(sess2, static_cast<size_t>(16 * K) * sizeof(int32_t));
    DevBuf d_g16(sess2, static_cast<size_t>(E) * sizeof(int32_t));
    DevBuf d_o16(sess2, static_cast<size_t>(E + 1) * sizeof(int32_t));
    CHECK_OK(copy_h2d(d_x16.ptr, h_x16, stream2));
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_stream_sync(stream2));

    OnecatMoeRouterPlanDesc d8{};
    d8.x = d_x8.ptr;
    d8.rw_packed = d_rw_p.ptr;
    d8.sw_packed = d_sw_p.ptr;
    d8.router_out = nullptr;
    d8.shared_out = d_sout8.ptr;
    d8.weights = static_cast<float*>(d_w8.ptr);
    d8.perm = static_cast<int32_t*>(d_p8.ptr);
    d8.gids = static_cast<int32_t*>(d_g8.ptr);
    d8.goff = static_cast<int32_t*>(d_o8.ptr);
    d8.num_tokens = 8;
    d8.num_experts = E;
    d8.hidden_size = H;
    d8.shared_inter = I;
    d8.top_k = K;

    OnecatMoeRouterPlanDesc d16{};
    d16.x = d_x16.ptr;
    d16.rw_packed = d_rw_p.ptr;
    d16.sw_packed = d_sw_p.ptr;
    d16.router_out = d_rout16.ptr;
    d16.shared_out = d_sout16.ptr;
    d16.weights = static_cast<float*>(d_w16.ptr);
    d16.perm = static_cast<int32_t*>(d_p16.ptr);
    d16.gids = static_cast<int32_t*>(d_g16.ptr);
    d16.goff = static_cast<int32_t*>(d_o16.ptr);
    d16.num_tokens = 16;
    d16.num_experts = E;
    d16.hidden_size = H;
    d16.shared_inter = I;
    d16.top_k = K;

    // Serial baselines
    CHECK_OK(onecat_moe_router_plan_shared_up(&d8, stream));
    std::vector<float> ref_w8(8 * K);
    std::vector<int32_t> ref_o8(E + 1);
    CHECK_OK(copy_d2h(ref_w8, d_w8.ptr, stream));
    CHECK_OK(copy_d2h(ref_o8, d_o8.ptr, stream));

    CHECK_OK(onecat_moe_router_plan_shared_up(&d16, stream2));
    std::vector<float> ref_w16(16 * K);
    std::vector<int32_t> ref_o16(E + 1);
    CHECK_OK(copy_d2h(ref_w16, d_w16.ptr, stream2));
    CHECK_OK(copy_d2h(ref_o16, d_o16.ptr, stream2));

    // Concurrent M=8 + M=16 stress across 16 waves (sentinel-poison outputs)
    for (int it = 0; it < 16; ++it) {
      CHECK_OK(onecat_memset_async(d_w8.ptr, 0, d_w8.bytes, stream));
      CHECK_OK(onecat_memset_async(d_o8.ptr, 0, d_o8.bytes, stream));
      CHECK_OK(onecat_memset_async(d_w16.ptr, 0, d_w16.bytes, stream2));
      CHECK_OK(onecat_memset_async(d_o16.ptr, 0, d_o16.bytes, stream2));
      CHECK_OK(onecat_moe_router_plan_shared_up(&d8, stream));
      CHECK_OK(onecat_moe_router_plan_shared_up(&d16, stream2));
      std::vector<float> got_w8(8 * K), got_w16(16 * K);
      std::vector<int32_t> got_o8(E + 1), got_o16(E + 1);
      CHECK_OK(copy_d2h(got_w8, d_w8.ptr, stream));
      CHECK_OK(copy_d2h(got_o8, d_o8.ptr, stream));
      CHECK_OK(copy_d2h(got_w16, d_w16.ptr, stream2));
      CHECK_OK(copy_d2h(got_o16, d_o16.ptr, stream2));
      CHECK_COND(got_o8[8 * K] == 8 * K && got_o16[16 * K] == 16 * K,
                 "concurrent M=8 vs M=16 router counter collided or stalled");
      CHECK_COND(got_w8 == ref_w8 && got_w16 == ref_w16,
                 "concurrent M=8 vs M=16 router weights drifted vs serial");
    }
    std::printf(
        "[PASS] mini_pd_concurrent_moe_router_m8_vs_m16 (16 waves bit-exact)\n");
  }

  onecat_session_sync(sess2);
  onecat_session_destroy(sess2);
  return true;
}

// ============================================================================
// Test 16: 1-Hop TP4 Fused HCX (`onecat_hc_1hop_ex`) Row-Invariance (M=1 vs M=8)
//   Verifies `hc_1hop_tp4.cu:561-569` unpermuted balanced-tree Stage-4
//   reduction produces BIT-EXACT outputs across all 8 row indices `rw4 = 0..7`
//   for M=8 vs M=1 (`rw4 = 0`) on replicated row inputs across QPN8_MODE=4/0/1.
// ============================================================================

bool test_hc_1hop_tp4_row_invariance(int32_t dev_count) {
  std::printf(
      "\n[Test 16] 1-Hop TP4 HCX Row-Invariance M=1 vs M=8 (QPN8_MODE=4/0/1)\n");
  if (dev_count < 4) {
    std::printf("[SKIP] hc_1hop_tp4_row_invariance (need 4 GPUs, detected %d)\n",
                dev_count);
    return true;
  }

  OnecatSession sess4[4] = {};
  OnecatComm comms4[4] = {};
  void* p2p_ll[4] = {};
  struct Tp4Cleanup {
    OnecatSession* sess;
    OnecatComm* comms;
    void** ll;
    ~Tp4Cleanup() {
      for (int r = 0; r < 4; ++r) {
        if (ll[r] != nullptr) onecat_p2p_ll_release(ll[r]);
      }
      for (int r = 0; r < 4; ++r) {
        if (comms[r] != nullptr) onecat_comm_destroy(comms[r]);
      }
      for (int r = 0; r < 4; ++r) {
        if (sess[r] != nullptr) onecat_session_destroy(sess[r]);
      }
    }
  } cleanup{sess4, comms4, p2p_ll};

  for (int r = 0; r < 4; ++r) {
    CHECK_OK(onecat_session_create(r, &sess4[r]));
  }
  if (onecat_comm_create_local_p2p(sess4, 4, comms4) != ONECAT_OK ||
      !onecat_comm_has_nvlink_p2p(comms4[0])) {
    std::printf(
        "[SKIP] hc_1hop_tp4_row_invariance (no 4-GPU NVLink P2P topology)\n");
    return true;
  }

  {
    OnecatStatus ist[4] = {};
    std::thread t_init[4];
    for (int r = 0; r < 4; ++r) {
      t_init[r] = std::thread([&, r]() {
        ist[r] = onecat_p2p_ll_init(comms4[r], &p2p_ll[r]);
      });
    }
    for (int r = 0; r < 4; ++r) t_init[r].join();
    for (int r = 0; r < 4; ++r) {
      if (ist[r] == ONECAT_ERR_UNSUPPORTED) {
        std::printf(
            "[SKIP] hc_1hop_tp4_row_invariance (P2P-LL unsupported on rank %d)\n",
            r);
        return true;
      }
      CHECK_OK(ist[r]);
    }
  }

  constexpr int32_t kH = 2048;
  constexpr int32_t kLora = 256;
  constexpr int32_t kHc = 4;
  constexpr int32_t kK = kHc * kH;  // 8192
  constexpr int32_t kM = 8;
  constexpr int32_t kMaxM = 36;
  constexpr int32_t kOxK = 1024;
  constexpr float kEps = 1e-6f;
  constexpr size_t kWdPackedBytes = 64u * 8u * 4u * 32u * 16u;
  constexpr size_t kInjPackedBytes = 64u * 4u * 32u * 2u;
  constexpr size_t kWuPackedBytes = 64u * 8u * 4u * 32u * 16u;
  constexpr size_t kOprojCodeBytes = 64u * 64u * 32u * 16u;

  std::mt19937 rng(42107);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  // Strongly asymmetric per-group scales across the 8 Stage-4 warp groups
  // (256 hidden dims each) so any permutation error in sh.st4_red4[0..7]
  // immediately flips FP32 rounding bits across rows rw4 = 0..7.
  const float grp_scale[8] = {1.0f,  -0.95f, 0.03f, 0.45f,
                              -0.44f, 0.007f, 0.85f, -0.82f};

  std::vector<half> h_wdown(static_cast<size_t>(kLora) * kK);
  std::vector<half> h_winj(static_cast<size_t>(kHc) * kK);
  std::vector<half> h_wup(static_cast<size_t>(kK) * kLora);
  std::vector<half> h_nw(kK);
  std::vector<half> h_res1(kK), h_res8(static_cast<size_t>(kMaxM) * kK);
  std::vector<half> h_inj1(kHc), h_inj8(static_cast<size_t>(kMaxM) * kHc);
  for (int32_t row = 0; row < kLora; ++row) {
    for (int32_t col = 0; col < kK; ++col) {
      const float gs = grp_scale[(col % kH) / 256];
      h_wdown[static_cast<size_t>(row) * kK + col] =
          f32_to_h(dist(rng) * 0.15f * gs);
    }
  }
  for (auto& v : h_winj) v = f32_to_h(dist(rng) * 0.1f);
  for (auto& v : h_wup) v = f32_to_h(dist(rng) * 0.15f);
  for (auto& v : h_nw) v = f32_to_h(dist(rng) * 0.25f);
  for (int32_t col = 0; col < kK; ++col) {
    const float gs = grp_scale[(col % kH) / 256];
    h_res1[col] = f32_to_h(dist(rng) * gs);
  }
  for (int32_t c = 0; c < kHc; ++c) h_inj1[c] = f32_to_h(dist(rng));
  for (int32_t m = 0; m < kMaxM; ++m) {
    std::copy(h_res1.begin(), h_res1.end(),
              h_res8.begin() + static_cast<size_t>(m) * kK);
    std::copy(h_inj1.begin(), h_inj1.end(),
              h_inj8.begin() + static_cast<size_t>(m) * kHc);
  }

  std::vector<half> h_part1[4], h_part8[4];
  std::vector<half> h_ox1[4], h_ox8[4];
  std::vector<uint32_t> h_ocodes[4];
  std::vector<half> h_oscales[4];
  for (int r = 0; r < 4; ++r) {
    h_part1[r].resize(kH);
    h_part8[r].resize(static_cast<size_t>(kMaxM) * kH);
    for (int32_t d = 0; d < kH; ++d) {
      h_part1[r][d] = f32_to_h(dist(rng) * 0.25f * grp_scale[d / 256]);
    }
    h_ox1[r].resize(kOxK);
    h_ox8[r].resize(static_cast<size_t>(kMaxM) * kOxK);
    for (auto& v : h_ox1[r]) v = f32_to_h(dist(rng) * 0.3f);
    for (int32_t m = 0; m < kMaxM; ++m) {
      std::copy(h_part1[r].begin(), h_part1[r].end(),
                h_part8[r].begin() + static_cast<size_t>(m) * kH);
      std::copy(h_ox1[r].begin(), h_ox1[r].end(),
                h_ox8[r].begin() + static_cast<size_t>(m) * kOxK);
    }
    h_ocodes[r].resize(kOprojCodeBytes / sizeof(uint32_t));
    for (auto& w : h_ocodes[r]) w = static_cast<uint32_t>(rng());
    h_oscales[r].resize(static_cast<size_t>(8) * kH);
    for (int32_t kb = 0; kb < 8; ++kb) {
      for (int32_t d = 0; d < kH; ++d) {
        h_oscales[r][static_cast<size_t>(kb) * kH + d] =
            f32_to_h(dist(rng) * 0.12f * grp_scale[d / 256]);
      }
    }
  }

  struct RankBufs {
    DevBuf wd_p, inj_p, wu_p;
    DevBuf nw, res1, res8, inj1, inj8;
    DevBuf part1, part8, ox1, ox8, ocodes, oscales;
    DevBuf res_out1, blk_out1, inj_out1;
    DevBuf res_out8, blk_out8, inj_out8;
    explicit RankBufs(OnecatSession s)
        : wd_p(s, kWdPackedBytes),
          inj_p(s, kInjPackedBytes),
          wu_p(s, kWuPackedBytes),
          nw(s, static_cast<size_t>(kK) * sizeof(half)),
          res1(s, static_cast<size_t>(kK) * sizeof(half)),
          res8(s, static_cast<size_t>(kMaxM) * kK * sizeof(half)),
          inj1(s, static_cast<size_t>(kHc) * sizeof(half)),
          inj8(s, static_cast<size_t>(kMaxM) * kHc * sizeof(half)),
          part1(s, static_cast<size_t>(kH) * sizeof(half)),
          part8(s, static_cast<size_t>(kMaxM) * kH * sizeof(half)),
          ox1(s, static_cast<size_t>(kOxK) * sizeof(half)),
          ox8(s, static_cast<size_t>(kMaxM) * kOxK * sizeof(half)),
          ocodes(s, kOprojCodeBytes),
          oscales(s, static_cast<size_t>(8) * kH * sizeof(half)),
          res_out1(s, static_cast<size_t>(kK) * sizeof(half)),
          blk_out1(s, static_cast<size_t>(kH) * sizeof(half)),
          inj_out1(s, static_cast<size_t>(kHc) * sizeof(half)),
          res_out8(s, static_cast<size_t>(kMaxM) * kK * sizeof(half)),
          blk_out8(s, static_cast<size_t>(kMaxM) * kH * sizeof(half)),
          inj_out8(s, static_cast<size_t>(kMaxM) * kHc * sizeof(half)) {}
  };
  std::unique_ptr<RankBufs> rb[4];

  {
    OnecatStatus setup_st[4] = {};
    std::thread workers[4];
    for (int r = 0; r < 4; ++r) {
      workers[r] = std::thread([&, r]() {
        if ((setup_st[r] = onecat_session_bind_thread(sess4[r])) != ONECAT_OK)
          return;
        OnecatStream cs = onecat_session_compute_stream(sess4[r]);
        rb[r] = std::make_unique<RankBufs>(sess4[r]);
        DevBuf d_wdown(sess4[r], h_wdown.size() * sizeof(half));
        DevBuf d_winj(sess4[r], h_winj.size() * sizeof(half));
        DevBuf d_wup(sess4[r], h_wup.size() * sizeof(half));
        if ((setup_st[r] = copy_h2d(d_wdown.ptr, h_wdown, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(d_winj.ptr, h_winj, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(d_wup.ptr, h_wup, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->nw.ptr, h_nw, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->res1.ptr, h_res1, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->res8.ptr, h_res8, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->inj1.ptr, h_inj1, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->inj8.ptr, h_inj8, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->part1.ptr, h_part1[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->part8.ptr, h_part8[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->ox1.ptr, h_ox1[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->ox8.ptr, h_ox8[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->ocodes.ptr, h_ocodes[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->oscales.ptr, h_oscales[r], cs)) !=
                ONECAT_OK) {
          return;
        }
        OnecatHcPack1HopDesc pd{};
        pd.w_down = d_wdown.ptr;
        pd.w_inj = d_winj.ptr;
        pd.w_up = d_wup.ptr;
        pd.dst_wd_fp16 = rb[r]->wd_p.ptr;
        pd.dst_inj_w = rb[r]->inj_p.ptr;
        pd.dst_wu_fp16 = rb[r]->wu_p.ptr;
        pd.rank = r;
        pd.world_size = 4;
        pd.hidden_size = kH;
        pd.lora_dim = kLora;
        pd.hc_count = kHc;
        if ((setup_st[r] = onecat_hc_pack_1hop_fp16_weights(&pd, cs)) !=
            ONECAT_OK) {
          return;
        }
        setup_st[r] = onecat_stream_sync(cs);
      });
    }
    for (int r = 0; r < 4; ++r) workers[r].join();
    for (int r = 0; r < 4; ++r) CHECK_OK(setup_st[r]);
  }

  for (int32_t mode : {4, 0, 1}) {
    std::vector<half> blk1[4], inj1[4], res1[4];
    std::vector<half> blk8[4], inj8[4], res8[4];

    auto run_tp4_batch = [&](int32_t m_toks, std::vector<half> (&out_blk)[4],
                             std::vector<half> (&out_inj)[4],
                             std::vector<half> (&out_res)[4]) -> bool {
      OnecatStatus rst[4] = {};
      std::thread workers[4];
      for (int r = 0; r < 4; ++r) {
        workers[r] = std::thread([&, r]() {
          if ((rst[r] = onecat_session_bind_thread(sess4[r])) != ONECAT_OK)
            return;
          OnecatStream cs = onecat_session_compute_stream(sess4[r]);
          const bool is_m8 = (m_toks > 1);
          void* d_blk = is_m8 ? rb[r]->blk_out8.ptr : rb[r]->blk_out1.ptr;
          void* d_inj = is_m8 ? rb[r]->inj_out8.ptr : rb[r]->inj_out1.ptr;
          void* d_res = is_m8 ? rb[r]->res_out8.ptr : rb[r]->res_out1.ptr;
          if ((rst[r] = onecat_memset_async(
                   d_blk, 0x5A, static_cast<size_t>(m_toks) * kH * sizeof(half),
                   cs)) != ONECAT_OK ||
              (rst[r] = onecat_memset_async(
                   d_inj, 0x5A,
                   static_cast<size_t>(m_toks) * kHc * sizeof(half), cs)) !=
                  ONECAT_OK) {
            return;
          }
          if (mode != 4 &&
              (rst[r] = onecat_memset_async(
                   d_res, 0x5A, static_cast<size_t>(m_toks) * kK * sizeof(half),
                   cs)) != ONECAT_OK) {
            return;
          }
          OnecatHc1HopDesc hd{};
          hd.p2p_ll_handle = p2p_ll[r];
          hd.qpn8_mode = mode;
          if (mode == 0) {
            hd.partial = is_m8 ? rb[r]->part8.ptr : rb[r]->part1.ptr;
          } else if (mode == 1) {
            hd.partial = is_m8 ? rb[r]->ox8.ptr : rb[r]->ox1.ptr;
            hd.oproj_codes = rb[r]->ocodes.ptr;
            hd.oproj_scales = rb[r]->oscales.ptr;
          }
          hd.res_in = is_m8 ? rb[r]->res8.ptr : rb[r]->res1.ptr;
          hd.inj_in = (mode == 4)
                          ? nullptr
                          : (is_m8 ? rb[r]->inj8.ptr : rb[r]->inj1.ptr);
          hd.norm_w = rb[r]->nw.ptr;
          hd.wd_fp16 = rb[r]->wd_p.ptr;
          hd.inj_w = rb[r]->inj_p.ptr;
          hd.wu_fp16 = rb[r]->wu_p.ptr;
          hd.res_out = (mode == 4) ? nullptr : d_res;
          hd.blk_out = d_blk;
          hd.inj_out = d_inj;
          hd.num_tokens = m_toks;
          hd.hidden_size = kH;
          hd.lora_dim = kLora;
          hd.hc_count = kHc;
          hd.per_branch_norm = true;
          hd.prepushed = false;
          hd.eps = kEps;
          if ((rst[r] = onecat_hc_1hop_ex(&hd, cs)) != ONECAT_OK) return;

          out_blk[r].resize(static_cast<size_t>(m_toks) * kH);
          out_inj[r].resize(static_cast<size_t>(m_toks) * kHc);
          if ((rst[r] = copy_d2h(out_blk[r], d_blk, cs)) != ONECAT_OK ||
              (rst[r] = copy_d2h(out_inj[r], d_inj, cs)) != ONECAT_OK) {
            return;
          }
          if (mode != 4) {
            out_res[r].resize(static_cast<size_t>(m_toks) * kK);
            rst[r] = copy_d2h(out_res[r], d_res, cs);
          }
        });
      }
      for (int r = 0; r < 4; ++r) workers[r].join();
      for (int r = 0; r < 4; ++r) CHECK_OK(rst[r]);
      return true;
    };

    if (!run_tp4_batch(1, blk1, inj1, res1)) return false;
    if (!run_tp4_batch(kM, blk8, inj8, res8)) return false;

    double blk_max = 0.0, inj_max = 0.0;
    for (int32_t d = 0; d < kH; ++d) {
      const float v = h_to_f32(blk1[0][d]);
      CHECK_COND(std::isfinite(v), "hc_1hop M=1 blk_out must be finite");
      blk_max = std::max(blk_max, std::abs(static_cast<double>(v)));
    }
    for (int32_t c = 0; c < kHc; ++c) {
      const float v = h_to_f32(inj1[0][c]);
      CHECK_COND(std::isfinite(v), "hc_1hop M=1 inj_out must be finite");
      inj_max = std::max(inj_max, std::abs(static_cast<double>(v)));
    }
    if (mode != 4) {
      for (int32_t col = 0; col < kK; ++col) {
        CHECK_COND(std::isfinite(h_to_f32(res1[0][col])),
                   "hc_1hop M=1 res_out must be finite");
      }
    }
    CHECK_COND(blk_max > 1e-4 && inj_max > 1e-4,
               "hc_1hop M=1 outputs must be non-trivial");

    for (int r = 0; r < 4; ++r) {
      for (int32_t d = 0; d < kH; ++d) {
        CHECK_COND(h_to_u16(blk1[r][d]) == h_to_u16(blk1[0][d]),
                   "hc_1hop M=1 blk_out must match bit-exact across TP4 ranks");
      }
      for (int32_t c = 0; c < kHc; ++c) {
        CHECK_COND(h_to_u16(inj1[r][c]) == h_to_u16(inj1[0][c]),
                   "hc_1hop M=1 inj_out must match bit-exact across TP4 ranks");
      }
      if (mode != 4) {
        for (int32_t col = 0; col < kK; ++col) {
          CHECK_COND(
              h_to_u16(res1[r][col]) == h_to_u16(res1[0][col]),
              "hc_1hop M=1 res_out must match bit-exact across TP4 ranks");
        }
      }
      for (int32_t rw4 = 0; rw4 < kM; ++rw4) {
        int32_t blk_diffs = 0, inj_diffs = 0, res_diffs = 0;
        for (int32_t d = 0; d < kH; ++d) {
          if (h_to_u16(blk8[r][static_cast<size_t>(rw4) * kH + d]) !=
              h_to_u16(blk1[0][d])) {
            ++blk_diffs;
          }
        }
        for (int32_t c = 0; c < kHc; ++c) {
          if (h_to_u16(inj8[r][static_cast<size_t>(rw4) * kHc + c]) !=
              h_to_u16(inj1[0][c])) {
            ++inj_diffs;
          }
        }
        if (mode != 4) {
          for (int32_t col = 0; col < kK; ++col) {
            if (h_to_u16(res8[r][static_cast<size_t>(rw4) * kK + col]) !=
                h_to_u16(res1[0][col])) {
              ++res_diffs;
            }
          }
        }
        if (blk_diffs != 0 || inj_diffs != 0 || res_diffs != 0) {
          std::fprintf(
              stderr,
              "[FAIL] hc_1hop qpn8_mode=%d rank=%d rw4=%d bit-diffs vs M=1: "
              "blk=%d inj=%d res=%d\n",
              mode, r, rw4, blk_diffs, inj_diffs, res_diffs);
          ++g_failures;
          return false;
        }
      }
    }
    std::printf(
        "[PASS] hc_1hop_tp4_row_invariance qpn8_mode=%d "
        "(4 ranks x 8 rows bit-exact vs M=1; blk_max=%.4f inj_max=%.4f)\n",
        mode, blk_max, inj_max);

    // Also verify M=13 and M=36 (`hc_1hop_tp4_batch.cu`, spanning multiple
    // `r_base += 16` iterations and cross-CTA `sq4`/`dpart` grid barriers).
    for (int32_t mb : {13, kMaxM}) {
      std::vector<half> blkm[4], injm[4], resm[4];
      if (!run_tp4_batch(mb, blkm, injm, resm)) return false;
      double max_blk_diff = 0.0, max_inj_diff = 0.0, max_res_diff = 0.0;
      for (int r = 0; r < 4; ++r) {
        for (int32_t rw = 0; rw < mb; ++rw) {
          for (int32_t d = 0; d < kH; ++d) {
            const uint16_t got = h_to_u16(blkm[r][static_cast<size_t>(rw) * kH + d]);
            CHECK_COND(got == h_to_u16(blkm[0][d]),
                       "hc_1hop mbatch blk_out must be bit-exact across rows & ranks");
            max_blk_diff = std::max(
                max_blk_diff,
                std::abs(static_cast<double>(h_to_f32(blkm[r][static_cast<size_t>(rw) * kH + d])) -
                         static_cast<double>(h_to_f32(blk1[0][d]))));
          }
          for (int32_t c = 0; c < kHc; ++c) {
            const uint16_t got = h_to_u16(injm[r][static_cast<size_t>(rw) * kHc + c]);
            CHECK_COND(got == h_to_u16(injm[0][c]),
                       "hc_1hop mbatch inj_out must be bit-exact across rows & ranks");
            max_inj_diff = std::max(
                max_inj_diff,
                std::abs(static_cast<double>(h_to_f32(injm[r][static_cast<size_t>(rw) * kHc + c])) -
                         static_cast<double>(h_to_f32(inj1[0][c]))));
          }
          if (mode != 4) {
            for (int32_t col = 0; col < kK; ++col) {
              const uint16_t got =
                  h_to_u16(resm[r][static_cast<size_t>(rw) * kK + col]);
              CHECK_COND(got == h_to_u16(resm[0][col]),
                         "hc_1hop mbatch res_out must be bit-exact across rows & ranks");
              max_res_diff = std::max(
                  max_res_diff,
                  std::abs(static_cast<double>(h_to_f32(resm[r][static_cast<size_t>(rw) * kK + col])) -
                           static_cast<double>(h_to_f32(res1[0][col]))));
            }
          }
        }
      }
      CHECK_COND(max_blk_diff <= 1e-2 && max_inj_diff <= 1e-2 &&
                     max_res_diff <= 1e-2,
                 "hc_1hop mbatch outputs must match M=1 within FP16 rounding");
      std::printf(
          "[PASS] hc_1hop_tp4_mbatch_invariance qpn8_mode=%d M=%d "
          "(4 ranks x %d rows bit-exact; max_diff vs M=1: blk=%.5f inj=%.5f res=%.5f)\n",
          mode, mb, mb, max_blk_diff, max_inj_diff, max_res_diff);
    }
  }
  return true;
}

// ============================================================================
// Test 17: 1-Hop TP4 H=2560, LORA=320, HC=4 (NC_T=80) Parity + Row-Invariance
//   Verifies `onecat_hc_1hop_ex` modes 0, 1 (K=1536 QPN8 out_proj), 3
//   (ar_prepushed via exact H=2560 AR ring contract), and 4 (mix_only), plus
//   `onecat_hc_1hop_ar_combine` (prepushed=false & true) across BOTH M<=8
//   (M=1,6,8) and 9<=M<=64 (M=16,32), including CPU FP64 reference parity,
//   bit-exact TP4 rank parity, bit-exact row-invariance, and distinct-row
//   verification.
// ============================================================================

__global__ void test_h2560_prepush_ar_kernel(const half* __restrict__ partial,
                                             uint4* __restrict__ ar_p1,
                                             uint4* __restrict__ ar_p2,
                                             uint4* __restrict__ ar_p3,
                                             const uint32_t* __restrict__ seq,
                                             int32_t rank, int32_t M) {
  using onecat::sm70::hc_detail::hcx_escape_sentinel_u16;
  using onecat::sm70::hc_detail::hcx_st_vol4;
  using onecat::sm70::hc_detail::kH2560ArM64PageU4;
  using onecat::sm70::hc_detail::kH2560ArM8PageU4;
  using onecat::sm70::hc_detail::kH2560ArM8TotalU4;
  using onecat::sm70::hc_detail::kH2560Nc;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool is_m8 = (M <= 8);
  uint32_t ep = 0u;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(ep)
               : "l"(is_m8 ? seq : (seq + 1)));
  const uint32_t page4 = (ep + 1u) & 3u;
  const int32_t total_u4 = M * 4;

  auto esc2 = [](uint32_t pair) -> uint32_t {
    const uint16_t lo =
        hcx_escape_sentinel_u16(static_cast<uint16_t>(pair & 0xffffu));
    const uint16_t hi = hcx_escape_sentinel_u16(static_cast<uint16_t>(pair >> 16));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };

  for (int32_t u = tid; u < total_u4; u += static_cast<int32_t>(blockDim.x)) {
    const int32_t tok = u >> 2;
    const int32_t c4 = u & 3;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        partial + static_cast<size_t>(tok) * 2560 + tile * 32 + c4 * 8));
    const uint4 v = make_uint4(esc2(raw.x), esc2(raw.y), esc2(raw.z), esc2(raw.w));
    const size_t off =
        is_m8
            ? (static_cast<size_t>(page4) * kH2560ArM8PageU4 +
               (static_cast<size_t>(rank) * kH2560Nc + tile) * 32u +
               static_cast<size_t>(tok) * 4u + c4)
            : (kH2560ArM8TotalU4 +
               static_cast<size_t>(page4) * kH2560ArM64PageU4 +
               (static_cast<size_t>(rank) * kH2560Nc + tile) * 256u +
               static_cast<size_t>(tok) * 4u + c4);
    hcx_st_vol4(ar_p1 + off, v);
    hcx_st_vol4(ar_p2 + off, v);
    hcx_st_vol4(ar_p3 + off, v);
  }
}

bool test_hc_1hop_tp4_h2560_parity_and_invariance(int32_t dev_count) {
  std::printf(
      "\n[Test 17] 1-Hop TP4 H=2560 LORA=320 HC=4 Parity + Row-Invariance "
      "(modes 0/1/3/4 & ar_combine, M=1/6/8/16/32)\n");
  if (dev_count < 4) {
    std::printf(
        "[SKIP] hc_1hop_tp4_h2560 (need 4 GPUs, detected %d)\n", dev_count);
    return true;
  }

  OnecatSession sess4[4] = {};
  OnecatComm comms4[4] = {};
  void* p2p_ll[4] = {};
  struct Tp4Cleanup {
    OnecatSession* sess;
    OnecatComm* comms;
    void** ll;
    ~Tp4Cleanup() {
      for (int r = 0; r < 4; ++r) {
        if (ll[r] != nullptr) onecat_p2p_ll_release(ll[r]);
      }
      for (int r = 0; r < 4; ++r) {
        if (comms[r] != nullptr) onecat_comm_destroy(comms[r]);
      }
      for (int r = 0; r < 4; ++r) {
        if (sess[r] != nullptr) onecat_session_destroy(sess[r]);
      }
    }
  } cleanup{sess4, comms4, p2p_ll};

  for (int r = 0; r < 4; ++r) {
    CHECK_OK(onecat_session_create(r, &sess4[r]));
  }
  if (onecat_comm_create_local_p2p(sess4, 4, comms4) != ONECAT_OK ||
      !onecat_comm_has_nvlink_p2p(comms4[0])) {
    std::printf("[SKIP] hc_1hop_tp4_h2560 (no 4-GPU NVLink P2P topology)\n");
    return true;
  }

  {
    OnecatStatus ist[4] = {};
    std::thread t_init[4];
    for (int r = 0; r < 4; ++r) {
      t_init[r] = std::thread([&, r]() {
        ist[r] = onecat_p2p_ll_init(comms4[r], &p2p_ll[r]);
      });
    }
    for (int r = 0; r < 4; ++r) t_init[r].join();
    for (int r = 0; r < 4; ++r) {
      if (ist[r] == ONECAT_ERR_UNSUPPORTED) {
        std::printf(
            "[SKIP] hc_1hop_tp4_h2560 (P2P-LL unsupported on rank %d)\n", r);
        return true;
      }
      CHECK_OK(ist[r]);
    }
  }

  constexpr int32_t kH = 2560;
  constexpr int32_t kLora = 320;
  constexpr int32_t kHc = 4;
  constexpr int32_t kK = kHc * kH;  // 10240
  constexpr int32_t kMaxM = 32;
  constexpr int32_t kOxK = 1536;
  constexpr float kEps = 1e-6f;
  constexpr size_t kWdPackedBytes = 80u * 10u * 4u * 32u * 16u;    // 1,638,400 B
  constexpr size_t kInjPackedBytes = 80u * 4u * 32u * 2u;          // 20,480 B
  constexpr size_t kWuPackedBytes = 80u * 8u * 5u * 32u * 16u;     // 1,638,400 B
  constexpr size_t kOprojCodeBytes = 80u * 96u * 32u * 16u;        // 3,932,160 B
  constexpr size_t kOprojScaleBytes = 12u * kH * sizeof(half);     // 61,440 B

  std::mt19937 rng(2560320);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const float grp_scale[10] = {1.0f,  -0.95f, 0.03f, 0.45f, -0.44f,
                               0.007f, 0.85f, -0.82f, 0.31f, -0.27f};

  std::vector<half> h_wdown(static_cast<size_t>(kLora) * kK);
  std::vector<half> h_winj(static_cast<size_t>(kHc) * kK);
  std::vector<half> h_wup(static_cast<size_t>(kK) * kLora);
  std::vector<half> h_nw(kK);
  std::vector<half> h_res_rep(static_cast<size_t>(kMaxM) * kK);
  std::vector<half> h_inj_rep(static_cast<size_t>(kMaxM) * kHc);
  std::vector<half> h_res_dist(static_cast<size_t>(kMaxM) * kK);
  std::vector<half> h_inj_dist(static_cast<size_t>(kMaxM) * kHc);

  for (int32_t row = 0; row < kLora; ++row) {
    for (int32_t col = 0; col < kK; ++col) {
      const float gs = grp_scale[(col % kH) / 256];
      h_wdown[static_cast<size_t>(row) * kK + col] =
          f32_to_h(dist(rng) * 0.12f * gs);
    }
  }
  for (auto& v : h_winj) v = f32_to_h(dist(rng) * 0.08f);
  for (auto& v : h_wup) v = f32_to_h(dist(rng) * 0.12f);
  for (auto& v : h_nw) v = f32_to_h(dist(rng) * 0.25f);
  for (int32_t col = 0; col < kK; ++col) {
    const float gs = grp_scale[(col % kH) / 256];
    h_res_rep[col] = f32_to_h(dist(rng) * gs);
  }
  for (int32_t c = 0; c < kHc; ++c) h_inj_rep[c] = f32_to_h(dist(rng));
  for (int32_t m = 1; m < kMaxM; ++m) {
    std::copy(h_res_rep.begin(), h_res_rep.begin() + kK,
              h_res_rep.begin() + static_cast<size_t>(m) * kK);
    std::copy(h_inj_rep.begin(), h_inj_rep.begin() + kHc,
              h_inj_rep.begin() + static_cast<size_t>(m) * kHc);
  }
  for (auto& v : h_res_dist) v = f32_to_h(dist(rng) * 0.6f);
  for (auto& v : h_inj_dist) v = f32_to_h(dist(rng));

  std::vector<half> h_part_rep[4], h_part_dist[4], h_ox_rep[4], h_woproj[4];
  std::vector<half> h_qpn8_part0[4];
  for (int r = 0; r < 4; ++r) {
    h_part_rep[r].resize(static_cast<size_t>(kMaxM) * kH);
    h_part_dist[r].resize(static_cast<size_t>(kMaxM) * kH);
    h_ox_rep[r].resize(static_cast<size_t>(kMaxM) * kOxK);
    h_woproj[r].resize(static_cast<size_t>(kH) * kOxK);
    for (int32_t d = 0; d < kH; ++d) {
      h_part_rep[r][d] = f32_to_h(dist(rng) * 0.25f * grp_scale[d / 256]);
    }
    for (int32_t k = 0; k < kOxK; ++k) {
      h_ox_rep[r][k] = f32_to_h(dist(rng) * 0.25f);
    }
    for (int32_t m = 1; m < kMaxM; ++m) {
      std::copy(h_part_rep[r].begin(), h_part_rep[r].begin() + kH,
                h_part_rep[r].begin() + static_cast<size_t>(m) * kH);
      std::copy(h_ox_rep[r].begin(), h_ox_rep[r].begin() + kOxK,
                h_ox_rep[r].begin() + static_cast<size_t>(m) * kOxK);
    }
    for (auto& v : h_part_dist[r]) v = f32_to_h(dist(rng) * 0.25f);
    for (auto& v : h_woproj[r]) v = f32_to_h(dist(rng) * 0.08f);
  }

  struct RankBufs {
    DevBuf wd_p, inj_p, wu_p;
    DevBuf nw, res_rep, inj_rep, res_dist, inj_dist;
    DevBuf part_rep, part_dist, ox_rep, ocodes, oscales;
    DevBuf res_out, blk_out, inj_out;
    explicit RankBufs(OnecatSession s)
        : wd_p(s, kWdPackedBytes),
          inj_p(s, kInjPackedBytes),
          wu_p(s, kWuPackedBytes),
          nw(s, static_cast<size_t>(kK) * sizeof(half)),
          res_rep(s, static_cast<size_t>(kMaxM) * kK * sizeof(half)),
          inj_rep(s, static_cast<size_t>(kMaxM) * kHc * sizeof(half)),
          res_dist(s, static_cast<size_t>(kMaxM) * kK * sizeof(half)),
          inj_dist(s, static_cast<size_t>(kMaxM) * kHc * sizeof(half)),
          part_rep(s, static_cast<size_t>(kMaxM) * kH * sizeof(half)),
          part_dist(s, static_cast<size_t>(kMaxM) * kH * sizeof(half)),
          ox_rep(s, static_cast<size_t>(kMaxM) * kOxK * sizeof(half)),
          ocodes(s, kOprojCodeBytes),
          oscales(s, kOprojScaleBytes),
          res_out(s, static_cast<size_t>(kMaxM) * kK * sizeof(half)),
          blk_out(s, static_cast<size_t>(kMaxM) * kH * sizeof(half)),
          inj_out(s, static_cast<size_t>(kMaxM) * kHc * sizeof(half)) {}
  };
  std::unique_ptr<RankBufs> rb[4];
  onecat::sm70::hc_detail::HcxTp4LlBufs ll_bufs[4] = {};

  {
    OnecatStatus setup_st[4] = {};
    std::thread workers[4];
    for (int r = 0; r < 4; ++r) {
      workers[r] = std::thread([&, r]() {
        if ((setup_st[r] = onecat_session_bind_thread(sess4[r])) != ONECAT_OK)
          return;
        if ((setup_st[r] = onecat_p2p_ll_get_bufs(p2p_ll[r], &ll_bufs[r])) !=
            ONECAT_OK) {
          return;
        }
        OnecatStream cs = onecat_session_compute_stream(sess4[r]);
        rb[r] = std::make_unique<RankBufs>(sess4[r]);
        DevBuf d_wdown(sess4[r], h_wdown.size() * sizeof(half));
        DevBuf d_winj(sess4[r], h_winj.size() * sizeof(half));
        DevBuf d_wup(sess4[r], h_wup.size() * sizeof(half));
        DevBuf d_woproj(sess4[r], h_woproj[r].size() * sizeof(half));
        DevBuf d_qpn8_out(sess4[r], static_cast<size_t>(kH) * sizeof(half));
        if ((setup_st[r] = copy_h2d(d_wdown.ptr, h_wdown, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(d_winj.ptr, h_winj, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(d_wup.ptr, h_wup, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(d_woproj.ptr, h_woproj[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->nw.ptr, h_nw, cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->res_rep.ptr, h_res_rep, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->inj_rep.ptr, h_inj_rep, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->res_dist.ptr, h_res_dist, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->inj_dist.ptr, h_inj_dist, cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->part_rep.ptr, h_part_rep[r], cs)) !=
                ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->part_dist.ptr, h_part_dist[r],
                                    cs)) != ONECAT_OK ||
            (setup_st[r] = copy_h2d(rb[r]->ox_rep.ptr, h_ox_rep[r], cs)) !=
                ONECAT_OK) {
          return;
        }
        OnecatHcPack1HopDesc pd{};
        pd.w_down = d_wdown.ptr;
        pd.w_inj = d_winj.ptr;
        pd.w_up = d_wup.ptr;
        pd.dst_wd_fp16 = rb[r]->wd_p.ptr;
        pd.dst_inj_w = rb[r]->inj_p.ptr;
        pd.dst_wu_fp16 = rb[r]->wu_p.ptr;
        pd.rank = r;
        pd.world_size = 4;
        pd.hidden_size = kH;
        pd.lora_dim = kLora;
        pd.hc_count = kHc;
        if ((setup_st[r] = onecat_hc_pack_1hop_fp16_weights(&pd, cs)) !=
            ONECAT_OK) {
          return;
        }
        const void* srcs[1] = {d_woproj.ptr};
        const int32_t ns[1] = {kH};
        if ((setup_st[r] = onecat_int8_qpn8_quant_pack_fp16(
                 srcs, ns, 1, rb[r]->ocodes.ptr, rb[r]->oscales.ptr, kOxK,
                 cs)) != ONECAT_OK) {
          return;
        }
        void* q_outs[1] = {d_qpn8_out.ptr};
        OnecatGemmInt8Qpn8Desc qd{};
        qd.a = rb[r]->ox_rep.ptr;
        qd.codes = rb[r]->ocodes.ptr;
        qd.scales_f16 = rb[r]->oscales.ptr;
        qd.outputs = q_outs;
        qd.n_list = ns;
        qd.num_outs = 1;
        qd.m = 1;
        qd.k = kOxK;
        qd.alpha = 1.0f;
        if ((setup_st[r] = onecat_gemm_int8_qpn8_sm70(&qd, cs)) != ONECAT_OK) {
          return;
        }
        h_qpn8_part0[r].resize(kH);
        setup_st[r] = copy_d2h(h_qpn8_part0[r], d_qpn8_out.ptr, cs);
      });
    }
    for (int r = 0; r < 4; ++r) workers[r].join();
    for (int r = 0; r < 4; ++r) CHECK_OK(setup_st[r]);
  }

  // Strict CPU FP64 reference for 1 row of HC (combine + RMSNorm + down/silu/inj + up/mix).
  auto cpu_hc_row_ref = [&](bool do_combine, const half* res_row,
                            const half* inj_row, const half* p_r0,
                            const half* p_r1, const half* p_r2,
                            const half* p_r3, std::vector<double>& ref_res,
                            std::vector<double>& ref_blk,
                            std::vector<double>& ref_inj) {
    ref_res.resize(kK);
    ref_blk.resize(kH);
    ref_inj.resize(kHc);
    std::vector<double> cur_res(kK);
    if (do_combine) {
      double g[kHc];
      for (int b = 0; b < kHc; ++b) {
        const double x = h_to_f64(inj_row[b]) * 0.25;
        g[b] = 2.0 / (1.0 + std::exp(-x));
      }
      for (int d = 0; d < kH; ++d) {
        const double B =
            h_to_f64(f32_to_h(static_cast<float>((h_to_f64(p_r0[d]) + h_to_f64(p_r1[d])) +
                                                 (h_to_f64(p_r2[d]) + h_to_f64(p_r3[d])))));
        for (int b = 0; b < kHc; ++b) {
          const double v = h_to_f64(res_row[b * kH + d]) + B * g[b];
          cur_res[b * kH + d] = v;
          ref_res[b * kH + d] = v;
        }
      }
    } else {
      for (int col = 0; col < kK; ++col) {
        cur_res[col] = h_to_f64(res_row[col]);
        ref_res[col] = cur_res[col];
      }
    }
    std::vector<double> x_norm(kK);
    for (int b = 0; b < kHc; ++b) {
      double sq = 0.0;
      for (int d = 0; d < kH; ++d) {
        const double v = cur_res[b * kH + d];
        sq += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(kH) + kEps);
      for (int d = 0; d < kH; ++d) {
        x_norm[b * kH + d] =
            cur_res[b * kH + d] * inv_rms * (1.0 + h_to_f64(h_nw[b * kH + d]));
      }
    }
    std::vector<double> lora(kLora, 0.0);
    for (int l = 0; l < kLora; ++l) {
      double acc = 0.0;
      for (int col = 0; col < kK; ++col) {
        acc += x_norm[col] * h_to_f64(h_wdown[static_cast<size_t>(l) * kK + col]);
      }
      const double xx = acc * 0.25;
      lora[l] = xx / (1.0 + std::exp(-xx));
    }
    for (int c = 0; c < kHc; ++c) {
      double acc = 0.0;
      for (int col = 0; col < kK; ++col) {
        acc += x_norm[col] * h_to_f64(h_winj[static_cast<size_t>(c) * kK + col]);
      }
      ref_inj[c] = acc;
    }
    for (int d = 0; d < kH; ++d) {
      double mixed = 0.0;
      for (int b = 0; b < kHc; ++b) {
        double u = 0.0;
        const size_t row_off = static_cast<size_t>(b * kH + d) * kLora;
        for (int l = 0; l < kLora; ++l) {
          u += lora[l] * h_to_f64(h_wup[row_off + l]);
        }
        const double sg = 1.0 / (1.0 + std::exp(-u));
        mixed += sg * x_norm[b * kH + d];
      }
      ref_blk[d] = mixed * 0.25;
    }
  };

  // Precompute CPU FP64 references for replicated row 0 (modes 4, 0/3, 1).
  std::vector<double> ref_res_m4, ref_blk_m4, ref_inj_m4;
  std::vector<double> ref_res_m0, ref_blk_m0, ref_inj_m0;
  std::vector<double> ref_res_m1, ref_blk_m1, ref_inj_m1;
  cpu_hc_row_ref(false, h_res_rep.data(), h_inj_rep.data(), nullptr, nullptr,
                 nullptr, nullptr, ref_res_m4, ref_blk_m4, ref_inj_m4);
  cpu_hc_row_ref(true, h_res_rep.data(), h_inj_rep.data(), h_part_rep[0].data(),
                 h_part_rep[1].data(), h_part_rep[2].data(),
                 h_part_rep[3].data(), ref_res_m0, ref_blk_m0, ref_inj_m0);
  cpu_hc_row_ref(true, h_res_rep.data(), h_inj_rep.data(),
                 h_qpn8_part0[0].data(), h_qpn8_part0[1].data(),
                 h_qpn8_part0[2].data(), h_qpn8_part0[3].data(), ref_res_m1,
                 ref_blk_m1, ref_inj_m1);

  auto run_h2560_1hop = [&](int32_t mode, int32_t m_toks, bool use_dist,
                            std::vector<half> (&out_blk)[4],
                            std::vector<half> (&out_inj)[4],
                            std::vector<half> (&out_res)[4]) -> bool {
    OnecatStatus rst[4] = {};
    std::thread workers[4];
    for (int r = 0; r < 4; ++r) {
      workers[r] = std::thread([&, r]() {
        if ((rst[r] = onecat_session_bind_thread(sess4[r])) != ONECAT_OK)
          return;
        OnecatStream cs = onecat_session_compute_stream(sess4[r]);
        if ((rst[r] = onecat_memset_async(
                 rb[r]->blk_out.ptr, 0x5A,
                 static_cast<size_t>(m_toks) * kH * sizeof(half), cs)) !=
                ONECAT_OK ||
            (rst[r] = onecat_memset_async(
                 rb[r]->inj_out.ptr, 0x5A,
                 static_cast<size_t>(m_toks) * kHc * sizeof(half), cs)) !=
                ONECAT_OK) {
          return;
        }
        if (mode != 4 &&
            (rst[r] = onecat_memset_async(
                 rb[r]->res_out.ptr, 0x5A,
                 static_cast<size_t>(m_toks) * kK * sizeof(half), cs)) !=
                ONECAT_OK) {
          return;
        }
        const void* part_ptr =
            use_dist ? rb[r]->part_dist.ptr : rb[r]->part_rep.ptr;
        if (mode == 3) {
          cudaStream_t cu_s =
              reinterpret_cast<const OnecatStreamImpl*>(cs)->stream;
          test_h2560_prepush_ar_kernel<<<80u, 128u, 0, cu_s>>>(
              static_cast<const half*>(part_ptr), ll_bufs[r].ar[r ^ 1],
              ll_bufs[r].ar[r ^ 2], ll_bufs[r].ar[r ^ 3], ll_bufs[r].seq, r,
              m_toks);
          if (cudaGetLastError() != cudaSuccess) {
            rst[r] = ONECAT_ERR_CUDA;
            return;
          }
        }
        OnecatHc1HopDesc hd{};
        hd.p2p_ll_handle = p2p_ll[r];
        hd.qpn8_mode = mode;
        if (mode == 0 || mode == 3) {
          hd.partial = part_ptr;
        } else if (mode == 1) {
          hd.partial = rb[r]->ox_rep.ptr;
          hd.oproj_codes = rb[r]->ocodes.ptr;
          hd.oproj_scales = rb[r]->oscales.ptr;
        }
        hd.res_in = use_dist ? rb[r]->res_dist.ptr : rb[r]->res_rep.ptr;
        hd.inj_in =
            (mode == 4) ? nullptr : (use_dist ? rb[r]->inj_dist.ptr : rb[r]->inj_rep.ptr);
        hd.norm_w = rb[r]->nw.ptr;
        hd.wd_fp16 = rb[r]->wd_p.ptr;
        hd.inj_w = rb[r]->inj_p.ptr;
        hd.wu_fp16 = rb[r]->wu_p.ptr;
        hd.res_out = (mode == 4) ? nullptr : rb[r]->res_out.ptr;
        hd.blk_out = rb[r]->blk_out.ptr;
        hd.inj_out = rb[r]->inj_out.ptr;
        hd.num_tokens = m_toks;
        hd.hidden_size = kH;
        hd.lora_dim = kLora;
        hd.hc_count = kHc;
        hd.per_branch_norm = true;
        hd.prepushed = (mode == 3);
        hd.eps = kEps;
        if ((rst[r] = onecat_hc_1hop_ex(&hd, cs)) != ONECAT_OK) return;

        out_blk[r].resize(static_cast<size_t>(m_toks) * kH);
        out_inj[r].resize(static_cast<size_t>(m_toks) * kHc);
        if ((rst[r] = copy_d2h(out_blk[r], rb[r]->blk_out.ptr, cs)) !=
                ONECAT_OK ||
            (rst[r] = copy_d2h(out_inj[r], rb[r]->inj_out.ptr, cs)) !=
                ONECAT_OK) {
          return;
        }
        if (mode != 4) {
          out_res[r].resize(static_cast<size_t>(m_toks) * kK);
          rst[r] = copy_d2h(out_res[r], rb[r]->res_out.ptr, cs);
        }
      });
    }
    for (int r = 0; r < 4; ++r) workers[r].join();
    for (int r = 0; r < 4; ++r) CHECK_OK(rst[r]);
    return true;
  };

  // 1. Test onecat_hc_1hop_ex across modes {4, 0, 3, 1} and M in {1, 6, 8, 16, 32}.
  std::vector<half> m0_blk_saved[5], m0_inj_saved[5], m0_res_saved[5];
  const int32_t m_list[5] = {1, 6, 8, 16, 32};
  for (int32_t mode : {4, 0, 3, 1}) {
    const auto& ref_res =
        (mode == 4) ? ref_res_m4 : ((mode == 1) ? ref_res_m1 : ref_res_m0);
    const auto& ref_blk =
        (mode == 4) ? ref_blk_m4 : ((mode == 1) ? ref_blk_m1 : ref_blk_m0);
    const auto& ref_inj =
        (mode == 4) ? ref_inj_m4 : ((mode == 1) ? ref_inj_m1 : ref_inj_m0);

    std::vector<half> blk_m1_ref, inj_m1_ref, res_m1_ref;
    std::vector<half> blk_m16_ref, inj_m16_ref, res_m16_ref;

    for (int mi = 0; mi < 5; ++mi) {
      const int32_t m_toks = m_list[mi];
      std::vector<half> blk[4], inj[4], res[4];
      if (!run_h2560_1hop(mode, m_toks, false, blk, inj, res)) return false;

      // Verify bit-exact TP4 rank parity across all 4 ranks & all M rows.
      for (int r = 1; r < 4; ++r) {
        for (size_t idx = 0; idx < blk[0].size(); ++idx) {
          CHECK_COND(h_to_u16(blk[r][idx]) == h_to_u16(blk[0][idx]),
                     "H=2560 hc_1hop blk_out must match bit-exact across TP4");
        }
        for (size_t idx = 0; idx < inj[0].size(); ++idx) {
          CHECK_COND(h_to_u16(inj[r][idx]) == h_to_u16(inj[0][idx]),
                     "H=2560 hc_1hop inj_out must match bit-exact across TP4");
        }
        if (mode != 4) {
          for (size_t idx = 0; idx < res[0].size(); ++idx) {
            CHECK_COND(h_to_u16(res[r][idx]) == h_to_u16(res[0][idx]),
                       "H=2560 hc_1hop res_out must match bit-exact across TP4");
          }
        }
      }

      if (m_toks == 1) {
        blk_m1_ref = blk[0];
        inj_m1_ref = inj[0];
        if (mode != 4) res_m1_ref = res[0];
      } else if (m_toks == 16) {
        blk_m16_ref.assign(blk[0].begin(), blk[0].begin() + kH);
        inj_m16_ref.assign(inj[0].begin(), inj[0].begin() + kHc);
        if (mode != 4) res_m16_ref.assign(res[0].begin(), res[0].begin() + kK);
      }

      if (mode == 0) {
        m0_blk_saved[mi] = blk[0];
        m0_inj_saved[mi] = inj[0];
        m0_res_saved[mi] = res[0];
      } else if (mode == 3) {
        // Mode 3 (ar_prepushed) must be 100% bit-exact to Mode 0!
        for (size_t idx = 0; idx < blk[0].size(); ++idx) {
          CHECK_COND(h_to_u16(blk[0][idx]) == h_to_u16(m0_blk_saved[mi][idx]),
                     "H=2560 mode 3 blk_out must be bit-exact to mode 0");
        }
        for (size_t idx = 0; idx < inj[0].size(); ++idx) {
          CHECK_COND(h_to_u16(inj[0][idx]) == h_to_u16(m0_inj_saved[mi][idx]),
                     "H=2560 mode 3 inj_out must be bit-exact to mode 0");
        }
        for (size_t idx = 0; idx < res[0].size(); ++idx) {
          CHECK_COND(h_to_u16(res[0][idx]) == h_to_u16(m0_res_saved[mi][idx]),
                     "H=2560 mode 3 res_out must be bit-exact to mode 0");
        }
      }

      // Verify bit-exact row-invariance within each path (M<=8 vs M=1, M>8 vs M=16).
      const auto& row_blk_ref = (m_toks <= 8) ? blk_m1_ref : blk_m16_ref;
      const auto& row_inj_ref = (m_toks <= 8) ? inj_m1_ref : inj_m16_ref;
      const auto& row_res_ref = (m_toks <= 8) ? res_m1_ref : res_m16_ref;
      for (int32_t rw = 0; rw < m_toks; ++rw) {
        for (int32_t d = 0; d < kH; ++d) {
          CHECK_COND(h_to_u16(blk[0][static_cast<size_t>(rw) * kH + d]) ==
                         h_to_u16(row_blk_ref[d]),
                     "H=2560 hc_1hop blk_out row-invariance bit-exact");
        }
        for (int32_t c = 0; c < kHc; ++c) {
          CHECK_COND(h_to_u16(inj[0][static_cast<size_t>(rw) * kHc + c]) ==
                         h_to_u16(row_inj_ref[c]),
                     "H=2560 hc_1hop inj_out row-invariance bit-exact");
        }
        if (mode != 4) {
          for (int32_t col = 0; col < kK; ++col) {
            CHECK_COND(h_to_u16(res[0][static_cast<size_t>(rw) * kK + col]) ==
                           h_to_u16(row_res_ref[col]),
                       "H=2560 hc_1hop res_out row-invariance bit-exact");
          }
        }
      }

      // Verify row 0 against strict CPU FP64 reference.
      std::vector<double> got_blk(kH), got_inj(kHc);
      for (int32_t d = 0; d < kH; ++d) got_blk[d] = h_to_f64(blk[0][d]);
      for (int32_t c = 0; c < kHc; ++c) got_inj[c] = h_to_f64(inj[0][c]);
      const ErrorMetrics bm = compare_f64(ref_blk, got_blk);
      const ErrorMetrics im = compare_f64(ref_inj, got_inj);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "h2560_1hop_m%d_mode%d_blk", m_toks, mode);
      check_metrics(lbl, bm, 2.0e-2, 0.999);
      std::snprintf(lbl, sizeof(lbl), "h2560_1hop_m%d_mode%d_inj", m_toks, mode);
      check_metrics(lbl, im, 5.0e-2, 0.995);
      if (mode != 4) {
        std::vector<double> got_res(kK);
        for (int32_t col = 0; col < kK; ++col) got_res[col] = h_to_f64(res[0][col]);
        const ErrorMetrics rm = compare_f64(ref_res, got_res);
        std::snprintf(lbl, sizeof(lbl), "h2560_1hop_m%d_mode%d_res", m_toks, mode);
        check_metrics(lbl, rm, 1.5e-2, 0.9995);
      }
    }
    std::printf(
        "[PASS] hc_1hop_tp4_h2560 qpn8_mode=%d (M=1/6/8/16/32: TP4 bit-exact, "
        "row-invariant, CPU FP64 parity)\n",
        mode);
  }

  // 2. Distinct-row verification for M=6 (M<=8 path) and M=16 (9<=M<=64 path).
  for (int32_t m_toks : {6, 16}) {
    std::vector<half> blk[4], inj[4], res[4];
    if (!run_h2560_1hop(0, m_toks, true, blk, inj, res)) return false;
    double worst_blk = 0.0, worst_inj = 0.0, worst_res = 0.0;
    for (int32_t rw = 0; rw < m_toks; ++rw) {
      std::vector<double> r_res, r_blk, r_inj;
      cpu_hc_row_ref(true, h_res_dist.data() + static_cast<size_t>(rw) * kK,
                     h_inj_dist.data() + static_cast<size_t>(rw) * kHc,
                     h_part_dist[0].data() + static_cast<size_t>(rw) * kH,
                     h_part_dist[1].data() + static_cast<size_t>(rw) * kH,
                     h_part_dist[2].data() + static_cast<size_t>(rw) * kH,
                     h_part_dist[3].data() + static_cast<size_t>(rw) * kH,
                     r_res, r_blk, r_inj);
      std::vector<double> g_blk(kH), g_inj(kHc), g_res(kK);
      for (int32_t d = 0; d < kH; ++d)
        g_blk[d] = h_to_f64(blk[0][static_cast<size_t>(rw) * kH + d]);
      for (int32_t c = 0; c < kHc; ++c)
        g_inj[c] = h_to_f64(inj[0][static_cast<size_t>(rw) * kHc + c]);
      for (int32_t col = 0; col < kK; ++col)
        g_res[col] = h_to_f64(res[0][static_cast<size_t>(rw) * kK + col]);
      worst_blk = std::max(worst_blk, compare_f64(r_blk, g_blk).max_abs);
      worst_inj = std::max(worst_inj, compare_f64(r_inj, g_inj).max_abs);
      worst_res = std::max(worst_res, compare_f64(r_res, g_res).max_abs);
    }
    CHECK_COND(worst_blk < 1.5e-2 && worst_inj < 3.0e-2 && worst_res < 1.0e-2,
               "H=2560 distinct-row parity exceeded tolerance");
    std::printf(
        "[PASS] hc_1hop_tp4_h2560 distinct-rows M=%d "
        "(worst max_abs: blk=%.4e inj=%.4e res=%.4e)\n",
        m_toks, worst_blk, worst_inj, worst_res);
  }

  // 3. Test onecat_hc_1hop_ar_combine (prepushed=false & true) across M=1/6/8/16/32.
  std::vector<half> arc_ref_m1;
  for (int mi = 0; mi < 5; ++mi) {
    const int32_t m_toks = m_list[mi];
    std::vector<half> res_normal[4], res_pre[4];
    for (int pass = 0; pass < 2; ++pass) {
      const bool prepushed = (pass == 1);
      auto& out_res = prepushed ? res_pre : res_normal;
      OnecatStatus rst[4] = {};
      std::thread workers[4];
      for (int r = 0; r < 4; ++r) {
        workers[r] = std::thread([&, r]() {
          if ((rst[r] = onecat_session_bind_thread(sess4[r])) != ONECAT_OK)
            return;
          OnecatStream cs = onecat_session_compute_stream(sess4[r]);
          if ((rst[r] = onecat_memset_async(
                   rb[r]->res_out.ptr, 0x5A,
                   static_cast<size_t>(m_toks) * kK * sizeof(half), cs)) !=
              ONECAT_OK) {
            return;
          }
          if (prepushed) {
            cudaStream_t cu_s =
                reinterpret_cast<const OnecatStreamImpl*>(cs)->stream;
            test_h2560_prepush_ar_kernel<<<80u, 128u, 0, cu_s>>>(
                static_cast<const half*>(rb[r]->part_rep.ptr),
                ll_bufs[r].ar[r ^ 1], ll_bufs[r].ar[r ^ 2],
                ll_bufs[r].ar[r ^ 3], ll_bufs[r].seq, r, m_toks);
            if (cudaGetLastError() != cudaSuccess) {
              rst[r] = ONECAT_ERR_CUDA;
              return;
            }
          }
          OnecatHc1HopDesc hd{};
          hd.p2p_ll_handle = p2p_ll[r];
          hd.partial = rb[r]->part_rep.ptr;
          hd.res_in = rb[r]->res_rep.ptr;
          hd.inj_in = rb[r]->inj_rep.ptr;
          hd.res_out = rb[r]->res_out.ptr;
          hd.num_tokens = m_toks;
          hd.hidden_size = kH;
          hd.hc_count = kHc;
          hd.prepushed = prepushed;
          if ((rst[r] = onecat_hc_1hop_ar_combine(&hd, cs)) != ONECAT_OK)
            return;
          out_res[r].resize(static_cast<size_t>(m_toks) * kK);
          rst[r] = copy_d2h(out_res[r], rb[r]->res_out.ptr, cs);
        });
      }
      for (int r = 0; r < 4; ++r) workers[r].join();
      for (int r = 0; r < 4; ++r) CHECK_OK(rst[r]);
    }
    if (m_toks == 1) arc_ref_m1 = res_normal[0];
    for (int r = 0; r < 4; ++r) {
      for (size_t idx = 0; idx < res_normal[0].size(); ++idx) {
        CHECK_COND(h_to_u16(res_normal[r][idx]) == h_to_u16(res_normal[0][idx]),
                   "H=2560 ar_combine normal must match bit-exact across TP4");
        CHECK_COND(h_to_u16(res_pre[r][idx]) == h_to_u16(res_normal[0][idx]),
                   "H=2560 ar_combine prepushed must match normal bit-exact");
      }
      for (int32_t rw = 0; rw < m_toks; ++rw) {
        for (int32_t col = 0; col < kK; ++col) {
          CHECK_COND(
              h_to_u16(res_normal[r][static_cast<size_t>(rw) * kK + col]) ==
                  h_to_u16(arc_ref_m1[col]),
              "H=2560 ar_combine must be bit-exact row-invariant vs M=1");
        }
      }
    }
    std::vector<double> got_res(kK);
    for (int32_t col = 0; col < kK; ++col) got_res[col] = h_to_f64(res_normal[0][col]);
    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "h2560_ar_combine_m%d", m_toks);
    check_metrics(lbl, compare_f64(ref_res_m0, got_res), 1.0e-2, 0.9995);
  }
  std::printf(
      "[PASS] hc_1hop_ar_combine H=2560 (M=1/6/8/16/32, prepushed=false/true: "
      "TP4 bit-exact, row-invariant vs M=1, CPU FP64 parity)\n");
  return true;
}

bool test_qpn4_lm_head_k2560_parity(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n[Test 18] QPN4 LM-Head Certify & Hot Argmax Parity (K=2048 & K=2560, "
      "M=1/6/16/32)\n");
  constexpr int N = 2048;
  constexpr int kVocabOff = 62080;
  std::mt19937 rng(20261215);
  std::uniform_real_distribution<float> wdist(-0.45f, 0.45f);
  std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);

  for (int K : {2048, 2560}) {
    std::vector<half> h_w(static_cast<size_t>(N) * K);
    for (auto& v : h_w) v = __float2half_rn(wdist(rng));
    std::vector<int32_t> h_hot_ids(N);
    for (int i = 0; i < N; ++i) h_hot_ids[i] = 100000 + i * 3;

    DevBuf d_w(sess, h_w.size() * sizeof(half));
    DevBuf d_codes(sess, (static_cast<size_t>(N) * K) / 2);
    DevBuf d_scales(sess, static_cast<size_t>(K / 64) * N * sizeof(half));
    DevBuf d_hot(sess, N * sizeof(int32_t));
    CHECK_OK(onecat_memcpy_h2d_async(d_w.ptr, h_w.data(),
                                     h_w.size() * sizeof(half), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_hot.ptr, h_hot_ids.data(),
                                     N * sizeof(int32_t), stream));
    CHECK_OK(onecat_int4_qpn4_quant_pack_fp16(d_w.ptr, d_codes.ptr,
                                              d_scales.ptr, N, K, stream));

    for (int M : {1, 6, 16, 32}) {
      std::vector<half> h_x(static_cast<size_t>(M) * K);
      for (auto& v : h_x) v = __float2half_rn(xdist(rng));
      // Plant a clear unique winner per row so argmax is unambiguous.
      std::vector<int> expected_col(M);
      for (int r = 0; r < M; ++r) {
        const int win = (r * 61 + (K == 2560 ? 17 : 5)) % N;
        expected_col[r] = win;
        for (int c = 0; c < K; ++c) {
          const float wv = __half2float(h_w[static_cast<size_t>(win) * K + c]);
          h_x[static_cast<size_t>(r) * K + c] = __float2half_rn(
              0.25f * __half2float(h_x[static_cast<size_t>(r) * K + c]) +
              (wv >= 0.0f ? 0.5f : -0.5f));
        }
      }
      // Compute exact CPU FP16-rounded dot argmax reference.
      std::vector<int32_t> ref_ids(M);
      std::vector<float> ref_vals(M);
      for (int r = 0; r < M; ++r) {
        float best_v = -3.4e38f;
        int32_t best_i = 0x7fffffff;
        for (int n = 0; n < N; ++n) {
          float dot = 0.0f;
          for (int c = 0; c < K; ++c) {
            dot = std::fmaf(__half2float(h_x[static_cast<size_t>(r) * K + c]),
                            __half2float(h_w[static_cast<size_t>(n) * K + c]),
                            dot);
          }
          const float v = __half2float(__float2half_rn(dot));
          const int32_t gid = kVocabOff + n;
          if (v > best_v || (v == best_v && gid < best_i)) {
            best_v = v;
            best_i = gid;
          }
        }
        ref_ids[r] = best_i;
        ref_vals[r] = best_v;
      }

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_vals(sess, M * sizeof(float));
      DevBuf d_ids(sess, M * sizeof(int32_t));
      CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(),
                                       h_x.size() * sizeof(half), stream));

      OnecatLmHeadQpnDesc desc{};
      desc.input = d_x.ptr;
      desc.codes = d_codes.ptr;
      desc.scales_f16 = d_scales.ptr;
      desc.fp16_weight = d_w.ptr;
      desc.out_vals = static_cast<float*>(d_vals.ptr);
      desc.out_ids = static_cast<int32_t*>(d_ids.ptr);
      desc.m = M;
      desc.n = N;
      desc.k = K;
      desc.vocab_offset = kVocabOff;

      CHECK_OK(onecat_lm_head_int4_qpn4_certify_fp16_sm70(&desc, stream));
      std::vector<int32_t> got_ids(M);
      std::vector<float> got_vals(M);
      CHECK_OK(onecat_memcpy_d2h_async(got_ids.data(), d_ids.ptr,
                                       M * sizeof(int32_t), stream));
      CHECK_OK(onecat_memcpy_d2h_async(got_vals.data(), d_vals.ptr,
                                       M * sizeof(float), stream));
      CHECK_OK(onecat_session_sync(sess));
      for (int r = 0; r < M; ++r) {
        if (got_ids[r] != ref_ids[r] ||
            std::fabs(got_vals[r] - ref_vals[r]) > 0.5f) {
          std::fprintf(
              stderr,
              "  [FAIL] certify K=%d M=%d row=%d got=(%d,%.3f) ref=(%d,%.3f)\n",
              K, M, r, got_ids[r], got_vals[r], ref_ids[r], ref_vals[r]);
          ++g_failures;
        }
      }

      desc.fp16_weight = nullptr;
      desc.hot_ids = static_cast<const int32_t*>(d_hot.ptr);
      desc.vocab_offset = 0;
      CHECK_OK(onecat_lm_head_int4_qpn4_hot_argmax_sm70(&desc, stream));
      CHECK_OK(onecat_memcpy_d2h_async(got_ids.data(), d_ids.ptr,
                                       M * sizeof(int32_t), stream));
      CHECK_OK(onecat_session_sync(sess));
      for (int r = 0; r < M; ++r) {
        if (got_ids[r] != h_hot_ids[expected_col[r]]) {
          std::fprintf(stderr,
                       "  [FAIL] hot_argmax K=%d M=%d row=%d got=%d exp=%d\n",
                       K, M, r, got_ids[r], h_hot_ids[expected_col[r]]);
          ++g_failures;
        }
      }
    }
    std::printf("  [PASS] qpn4_lm_head K=%d (M=1/6/16/32 certify + hot)\n", K);
  }
  return true;
}

// The sampled Top-64 (INT4 shortlist, exact FP16 values) must list every token above the ceiling it
// reports, and the vocabulary-split Top-64 must match a plain sort, ties and masked rows included.
bool test_lm_head_sampled_topk_ceiling(OnecatSession sess, OnecatStream stream) {
  constexpr int N = 124160, K = 512, kOff = 124160, kTop = 64, kStride = 2 * kTop + 2;
  std::mt19937 rng(20261218);
  std::normal_distribution<float> dist(0.0f, 0.12f);
  std::vector<float> w(static_cast<size_t>(N) * K);
  std::vector<half> h_w(w.size());
  for (size_t i = 0; i < w.size(); ++i) {
    h_w[i] = __float2half_rn(dist(rng));
    w[i] = __half2float(h_w[i]);
  }
  DevBuf d_w(sess, h_w.size() * sizeof(half)), d_codes(sess, h_w.size() / 2),
      d_scales(sess, static_cast<size_t>(K / 64) * N * sizeof(half));
  CHECK_OK(onecat_memcpy_h2d_async(d_w.ptr, h_w.data(), h_w.size() * sizeof(half), stream));
  CHECK_OK(onecat_int4_qpn4_quant_pack_fp16(d_w.ptr, d_codes.ptr, d_scales.ptr, N, K, stream));
  int bad = 0;
  for (int M : {1, 8, 9, 32}) {
    // Rows lean on a few neighbouring tokens, as common words do, so one slice holds most winners.
    std::vector<float> x(static_cast<size_t>(M) * K);
    std::vector<half> h_x(x.size());
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < K; ++c) {
        float v = 4.0f * dist(rng);
        for (int j = 0; j < 40; ++j)
          v += 0.12f * w[static_cast<size_t>((r * 3881 + j * 7) % N) * K + c];
        h_x[static_cast<size_t>(r) * K + c] = __float2half_rn(v);
        x[static_cast<size_t>(r) * K + c] = __half2float(h_x[static_cast<size_t>(r) * K + c]);
      }
    }
    DevBuf d_x(sess, h_x.size() * sizeof(half)),
        d_logits(sess, static_cast<size_t>(M) * N * sizeof(half)),
        d_out(sess, static_cast<size_t>(M) * kStride * sizeof(uint32_t)),
        d_temps(sess, M * sizeof(float));
    CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), h_x.size() * sizeof(half), stream));
    OnecatLmHeadQpnDesc desc{};
    desc.input = d_x.ptr;
    desc.codes = d_codes.ptr;
    desc.scales_f16 = d_scales.ptr;
    desc.fp16_weight = d_w.ptr;
    desc.m = M;
    desc.n = N;
    desc.k = K;
    desc.vocab_offset = kOff;
    CHECK_OK(onecat_lm_head_int4_qpn4_sampled_topk_sm70(&desc, d_logits.ptr, d_out.ptr, stream));
    std::vector<uint32_t> got(static_cast<size_t>(M) * kStride);
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), d_out.ptr, got.size() * 4, stream));
    CHECK_OK(onecat_session_sync(sess));
    auto as_f32 = [](uint32_t u) {
      float f;
      std::memcpy(&f, &u, sizeof(f));
      return f;
    };
    for (int r = 0; r < M; ++r) {
      const uint32_t* row = got.data() + static_cast<size_t>(r) * kStride;
      const float ceiling = as_f32(row[2 * kTop + 1]);
      std::vector<char> listed(N, 0);
      std::vector<float> ref(N);
      for (int n = 0; n < N; ++n) {
        const float *a = x.data() + static_cast<size_t>(r) * K,
                    *b = w.data() + static_cast<size_t>(n) * K;
        float lanes[8] = {};
        for (int c = 0; c < K; c += 8)
          for (int l = 0; l < 8; ++l) lanes[l] += a[c + l] * b[c + l];
        for (float l : lanes) ref[n] += l;
      }
      for (int i = 0; i < kTop; ++i) {
        const float v = as_f32(row[i]);
        const int n = static_cast<int>(row[kTop + i]) - kOff;
        if (n < 0 || n >= N || listed[n] || std::fabs(v - ref[n]) > 0.02f ||
            (i > 0 && v > as_f32(row[i - 1]))) {
          ++bad;
          continue;
        }
        listed[n] = 1;
      }
      if (!std::isfinite(ceiling) || !(as_f32(row[0]) > ceiling)) ++bad;
      for (int n = 0; n < N; ++n)
        if (!listed[n] && ref[n] > std::max(ceiling, as_f32(row[kTop - 1])) + 0.02f) ++bad;
    }

    // Plain Top-64 over logits full of ties; the last row keeps only five tokens.
    std::vector<half> h_l(static_cast<size_t>(M) * N);
    for (auto& v : h_l) v = __float2half_rn(std::round(dist(rng) * 64.0f) * 0.25f);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (M > 1)
      for (int n = 0; n < N; ++n)
        if (n % 24832 != 11) h_l[static_cast<size_t>(M - 1) * N + n] = __float2half_rn(neg_inf);
    const std::vector<float> temps(M, 1.0f);
    CHECK_OK(onecat_memcpy_h2d_async(d_logits.ptr, h_l.data(), h_l.size() * sizeof(half), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_temps.ptr, temps.data(), M * sizeof(float), stream));
    OnecatLocalTopkDesc ld{};
    ld.logits = d_logits.ptr;
    ld.temperatures = static_cast<float*>(d_temps.ptr);
    ld.out_packed = static_cast<uint32_t*>(d_out.ptr);
    ld.num_rows = M;
    ld.local_vocab_size = N;
    ld.vocab_offset = kOff;
    ld.k = kTop;
    ld.rows_per_seq = 1;
    CHECK_OK(onecat_local_topk_fp16(&ld, stream));
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), d_out.ptr, got.size() * 4, stream));
    CHECK_OK(onecat_session_sync(sess));
    for (int r = 0; r < M; ++r) {
      std::vector<std::pair<float, int>> all;
      double sum = 0.0;
      for (int n = 0; n < N; ++n) {
        const float v = __half2float(h_l[static_cast<size_t>(r) * N + n]);
        if (!std::isfinite(v)) continue;
        all.push_back({-v, n + kOff});
        sum += std::exp(static_cast<double>(v));
      }
      std::sort(all.begin(), all.end());
      const uint32_t* row = got.data() + static_cast<size_t>(r) * kStride;
      for (int i = 0; i < kTop; ++i) {
        if (i >= static_cast<int>(all.size())) {
          if (std::isfinite(as_f32(row[i]))) ++bad;
        } else if (as_f32(row[i]) != -all[i].first ||
                   static_cast<int>(row[kTop + i]) != all[i].second) {
          ++bad;
        }
      }
      if (std::fabs(as_f32(row[2 * kTop]) - std::log(sum)) > 1e-3) ++bad;
    }
  }
  if (bad != 0) {
    std::fprintf(stderr, "  [FAIL] sampled Top-64 / split Top-64: %d mismatches\n", bad);
    ++g_failures;
    return false;
  }
  std::printf("  [PASS] sampled Top-64 ceiling and split Top-64 (M=1/8/9/32, N=%d)\n", N);
  return true;
}

bool test_int4_qpn4_lm_head_last_tile_certify(OnecatSession sess,
                                              OnecatStream stream) {
  // Regression test for RowGroups=2 (9 <= M <= 16) last-tile SMEM race in
  // lm_head_int4_qpn4_{generic,argmax}_stage1_kernel: plant exact winning
  // tokens in the VERY LAST tile32 of N=32320 (exact DSV4.1 TP4 shard size).
  constexpr int32_t kN = 32320;
  constexpr int32_t kMaxM = 48;
  constexpr int32_t kVocabOff = 96960;
  const int32_t k_list[2] = {2048, 4096};
  const int32_t m_list[] = {1, 6, 8, 9, 12, 15, 16, 24, 32, 48};
  for (int32_t k : k_list) {
    std::vector<half> h_w(static_cast<size_t>(kN) * k);
    std::vector<half> h_x(static_cast<size_t>(kMaxM) * k);
    uint32_t rng = 0x13572468u ^ static_cast<uint32_t>(k);
    auto next_f = [&]() -> float {
      rng = rng * 1664525u + 1013904223u;
      return (static_cast<float>((rng >> 8) & 0xffffu) / 32768.0f - 1.0f) *
             0.12f;
    };
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_h(next_f());
    for (int32_t r = 0; r < kMaxM; ++r) {
      const int32_t win_col = kN - 1 - r;  // Very last tile32 (960..1009)!
      uint32_t rrng = 0x9e3779b9u * static_cast<uint32_t>(r + 1) ^
                      static_cast<uint32_t>(k);
      for (int32_t c = 0; c < k; ++c) {
        rrng = rrng * 1664525u + 1013904223u;
        const float xv = ((rrng >> 31) ? 0.5f : -0.5f);
        h_x[static_cast<size_t>(r) * k + c] = f32_to_h(xv);
        h_w[static_cast<size_t>(win_col) * k + c] = f32_to_h(xv * 0.4f);
      }
    }
    DevBuf d_w(sess, h_w.size() * sizeof(half));
    DevBuf d_x(sess, h_x.size() * sizeof(half));
    DevBuf d_codes(sess, static_cast<size_t>(kN) * (k / 2));
    DevBuf d_scales(sess, static_cast<size_t>(k / 64) * kN * sizeof(half));
    DevBuf d_ov(sess, kMaxM * sizeof(float));
    DevBuf d_oi(sess, kMaxM * sizeof(int32_t));
    CHECK_OK(onecat_memcpy_h2d_async(d_w.ptr, h_w.data(), d_w.bytes, stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_x.ptr, h_x.data(), d_x.bytes, stream));
    CHECK_OK(onecat_int4_qpn4_quant_pack_fp16(d_w.ptr, d_codes.ptr,
                                              d_scales.ptr, kN, k, stream));
    for (int32_t m : m_list) {
      OnecatLmHeadQpnDesc desc{};
      desc.input = d_x.ptr;
      desc.codes = d_codes.ptr;
      desc.scales_f16 = d_scales.ptr;
      desc.fp16_weight = d_w.ptr;
      desc.out_vals = static_cast<float*>(d_ov.ptr);
      desc.out_ids = static_cast<int32_t*>(d_oi.ptr);
      desc.m = m;
      desc.n = kN;
      desc.k = k;
      desc.vocab_offset = kVocabOff;
      for (int rep = 0; rep < 8; ++rep) {
        CHECK_OK(onecat_lm_head_int4_qpn4_certify_fp16_sm70(&desc, stream));
        std::vector<int32_t> h_oi(m, -1);
        CHECK_OK(onecat_memcpy_d2h_async(h_oi.data(), d_oi.ptr,
                                         m * sizeof(int32_t), stream));
        CHECK_OK(onecat_session_sync(sess));
        for (int32_t r = 0; r < m; ++r) {
          const int32_t exp_id = kVocabOff + (kN - 1 - r);
          if (h_oi[r] != exp_id) {
            std::fprintf(stderr,
                         "[FAIL] qpn4_lm_head_last_tile k=%d m=%d rep=%d "
                         "row=%d got=%d exp=%d\n",
                         k, m, rep, r, h_oi[r], exp_id);
            ++g_failures;
            return false;
          }
        }
      }
    }
    std::printf(
        "[PASS] int4_qpn4_lm_head_last_tile_certify k=%d n=%d m in {1..48}\n", k,
        kN);
  }
  return true;
}

// ============================================================================
// Test 27: Non-Gated Clamped-ReLU^2 LatentMoE (QPN MXFP4 & NVFP4)
//   Verifies M=0, M=1, M=4 (MTP3), M=16, M=64 across E=32/I=256 and
//   E=512/I=1024 (H=768, top_k=10, clamp_limit=16.0 and 0.0, FP16 & FP32 out,
//   bit-exact M=1==M=4 decode parity, tight-workspace chunking, and NVFP4).
// ============================================================================

double clamped_relu2_host_f64(double x, double limit) {
  const double c = (limit > 0.0) ? (limit * std::tanh(x / limit)) : x;
  const double p = (c > 0.0) ? c : 0.0;
  return p * p;
}

std::vector<double> cpu_latent_moe_ref(
    const std::vector<half>& h_x, const std::vector<uint8_t>& w1_codes,
    const std::vector<uint8_t>& w1_scales, const float* w1_gscales,
    const std::vector<uint8_t>& w2_codes, const std::vector<uint8_t>& w2_scales,
    const float* w2_gscales, const std::vector<int32_t>& eids,
    const std::vector<float>& ews, int M, int E, int top_k, int H, int I,
    double clamp_limit, int scale_mode) {
  std::vector<double> out(static_cast<size_t>(M) * H, 0.0);
  std::vector<double> x_row(H);
  std::vector<double> act(I);
  const int grp_sz = (scale_mode == 0) ? 32 : 16;
  const int w1_gs_per_row = H / grp_sz;
  const int w2_gs_per_row = I / grp_sz;
  const int bytes_per_grp = grp_sz / 2;

  for (int t = 0; t < M; ++t) {
    for (int c = 0; c < H; ++c) {
      x_row[c] = h_to_f64(h_x[static_cast<size_t>(t) * H + c]);
    }
    for (int k = 0; k < top_k; ++k) {
      const int e = eids[static_cast<size_t>(t) * top_k + k];
      if (e < 0 || e >= E) continue;
      const double rw = static_cast<double>(ews[static_cast<size_t>(t) * top_k + k]);
      const double g1 = (w1_gscales != nullptr) ? static_cast<double>(w1_gscales[e]) : 1.0;
      const double g2 = (w2_gscales != nullptr) ? static_cast<double>(w2_gscales[e]) : 1.0;

      // y = W1[e] @ x[t], a = clamped_relu2(y, clamp_limit)
      const size_t w1c_e = static_cast<size_t>(e) * I * (H / 2);
      const size_t w1s_e = static_cast<size_t>(e) * I * w1_gs_per_row;
      for (int r = 0; r < I; ++r) {
        const uint8_t* cr = w1_codes.data() + w1c_e + static_cast<size_t>(r) * (H / 2);
        const uint8_t* sr = w1_scales.data() + w1s_e + static_cast<size_t>(r) * w1_gs_per_row;
        double acc = 0.0;
        for (int g = 0; g < w1_gs_per_row; ++g) {
          const double sc = ((scale_mode == 0) ? e8m0_host_to_f64(sr[g])
                                               : fp8_e4m3_host_to_f64(sr[g])) * g1;
          double gdot = 0.0;
          const int kbase = g * grp_sz;
          const uint8_t* cb = cr + g * bytes_per_grp;
          for (int b = 0; b < bytes_per_grp; ++b) {
            const uint8_t byte = cb[b];
            gdot += kE2M1Host[byte & 0x0Fu] * x_row[kbase + 2 * b + 0] +
                    kE2M1Host[(byte >> 4) & 0x0Fu] * x_row[kbase + 2 * b + 1];
          }
          acc += gdot * sc;
        }
        act[r] = clamped_relu2_host_f64(acc, clamp_limit);
      }

      // out[t] += rw * (W2[e] @ act)
      const size_t w2c_e = static_cast<size_t>(e) * H * (I / 2);
      const size_t w2s_e = static_cast<size_t>(e) * H * w2_gs_per_row;
      for (int r = 0; r < H; ++r) {
        const uint8_t* cr = w2_codes.data() + w2c_e + static_cast<size_t>(r) * (I / 2);
        const uint8_t* sr = w2_scales.data() + w2s_e + static_cast<size_t>(r) * w2_gs_per_row;
        double acc = 0.0;
        for (int g = 0; g < w2_gs_per_row; ++g) {
          const double sc = ((scale_mode == 0) ? e8m0_host_to_f64(sr[g])
                                               : fp8_e4m3_host_to_f64(sr[g])) * g2;
          double gdot = 0.0;
          const int kbase = g * grp_sz;
          const uint8_t* cb = cr + g * bytes_per_grp;
          for (int b = 0; b < bytes_per_grp; ++b) {
            const uint8_t byte = cb[b];
            gdot += kE2M1Host[byte & 0x0Fu] * act[kbase + 2 * b + 0] +
                    kE2M1Host[(byte >> 4) & 0x0Fu] * act[kbase + 2 * b + 1];
          }
          acc += gdot * sc;
        }
        out[static_cast<size_t>(t) * H + r] += rw * acc;
      }
    }
  }
  return out;
}

bool test_moe_mxfp4_qpn_latent(OnecatSession sess, OnecatStream stream) {
  std::printf("\n=== Test 27: MXFP4/NVFP4 Non-Gated Clamped-ReLU^2 LatentMoE ===\n");

  // 27a. M=0 early-return guard (null data pointers allowed when num_tokens == 0).
  {
    OnecatMoeMxfp4LatentDesc d0{};
    d0.num_tokens = 0;
    d0.num_experts = 512;
    d0.top_k = 10;
    d0.hidden_size = 768;
    d0.intermediate_size = 1024;
    d0.clamp_limit = 16.0f;
    d0.scale_mode = 0;
    d0.out_fp32 = false;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d0, stream));
  }

  auto make_routing = [](int M, int E, int top_k, uint32_t seed,
                         std::vector<int32_t>& eids, std::vector<float>& ews) {
    eids.resize(static_cast<size_t>(M) * top_k);
    ews.resize(static_cast<size_t>(M) * top_k);
    uint32_t st = seed;
    auto next_u32 = [&]() -> uint32_t {
      st = st * 1664525u + 1013904223u;
      return st;
    };
    for (int t = 0; t < M; ++t) {
      float sum = 0.0f;
      // Pick top_k distinct experts per token deterministically.
      int base = static_cast<int>(next_u32() % static_cast<uint32_t>(E));
      int step = static_cast<int>((next_u32() % static_cast<uint32_t>(E - 1)) + 1);
      while (std::gcd(step, E) != 1) step = (step % (E - 1)) + 1;
      for (int k = 0; k < top_k; ++k) {
        eids[static_cast<size_t>(t) * top_k + k] = (base + k * step) % E;
        float w = 0.1f + static_cast<float>((next_u32() >> 16) & 0xFFu) / 255.0f;
        ews[static_cast<size_t>(t) * top_k + k] = w;
        sum += w;
      }
      // Normalize and multiply by routed_scale = 1.5f.
      const float inv = 1.5f / sum;
      for (int k = 0; k < top_k; ++k) {
        ews[static_cast<size_t>(t) * top_k + k] *= inv;
      }
    }
  };

  auto fill_mxfp4_fast = [](std::vector<uint8_t>& codes,
                            std::vector<uint8_t>& scales, int lo_exp,
                            int hi_exp, uint32_t seed) {
    uint32_t st = seed;
    const uint32_t span = static_cast<uint32_t>(hi_exp - lo_exp + 1);
    for (size_t i = 0; i < codes.size(); ++i) {
      st = st * 1664525u + 1013904223u;
      codes[i] = static_cast<uint8_t>(st >> 24);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
      st = st * 1664525u + 1013904223u;
      scales[i] = static_cast<uint8_t>(lo_exp + ((st >> 20) % span));
    }
  };

  struct ShapeCfg {
    int E;
    int I;
    const char* tag;
    bool run_extra_checks;
    bool run_perf;
  };
  const ShapeCfg cfgs[2] = {
      {32, 256, "E32_I256", true, false},
      {512, 1024, "E512_I1024", false, true},
  };
  constexpr int H = 768;
  constexpr int top_k = 10;
  const int ms[4] = {1, 4, 16, 64};

  DevBuf d_ws(sess, 16u * 1024u * 1024u);

  for (const auto& cfg : cfgs) {
    const int E = cfg.E;
    const int I = cfg.I;
    std::vector<uint8_t> h_w1c(static_cast<size_t>(E) * I * (H / 2));
    std::vector<uint8_t> h_w1s(static_cast<size_t>(E) * I * (H / 32));
    std::vector<uint8_t> h_w2c(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_w2s(static_cast<size_t>(E) * H * (I / 32));
    // W1 scales in [123..126] (2^-4..2^-1) so W1@x spans [-20..+25] and
    // exercises negative ReLU cutoff, quadratic growth, and clamp_limit=16.0.
    // W2 scales in [119..122] (2^-8..2^-5) so outputs stay cleanly in FP16.
    fill_mxfp4_fast(h_w1c, h_w1s, 123, 126, 0x20261218u ^ static_cast<uint32_t>(E));
    fill_mxfp4_fast(h_w2c, h_w2s, 119, 122, 0x51A7E219u ^ static_cast<uint32_t>(I));

    DevBuf d_w1c(sess, h_w1c.size()), d_w1s(sess, h_w1s.size());
    DevBuf d_w1g(sess, static_cast<size_t>(E) * sizeof(float));
    DevBuf d_w2c(sess, h_w2c.size()), d_w2s(sess, h_w2s.size());
    DevBuf d_w2g(sess, static_cast<size_t>(E) * sizeof(float));
    CHECK_OK(copy_h2d(d_w1c.ptr, h_w1c, stream));
    CHECK_OK(copy_h2d(d_w1s.ptr, h_w1s, stream));
    CHECK_OK(copy_h2d(d_w2c.ptr, h_w2c, stream));
    CHECK_OK(copy_h2d(d_w2s.ptr, h_w2s, stream));

    OnecatMoeMxfp4PrepackDesc pp1{};
    pp1.codes_inout = d_w1c.ptr;
    pp1.scales_inout = d_w1s.ptr;
    pp1.gscales_out = static_cast<float*>(d_w1g.ptr);
    pp1.workspace = d_ws.ptr;
    pp1.workspace_bytes = d_ws.bytes;
    pp1.num_experts = E;
    pp1.n_rows = I;
    pp1.k_cols = H;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pp1, stream));

    OnecatMoeMxfp4PrepackDesc pp2 = pp1;
    pp2.codes_inout = d_w2c.ptr;
    pp2.scales_inout = d_w2s.ptr;
    pp2.gscales_out = static_cast<float*>(d_w2g.ptr);
    pp2.n_rows = H;
    pp2.k_cols = I;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pp2, stream));

    std::vector<half> saved_m1_tok0;
    std::vector<half> saved_m4_in;
    std::vector<int32_t> saved_m4_eids;
    std::vector<float> saved_m4_ews;

    for (int M : ms) {
      std::vector<half> h_x(static_cast<size_t>(M) * H);
      uint32_t xst = 0xCAFE0000u ^ static_cast<uint32_t>(M * 97 + E);
      for (size_t i = 0; i < h_x.size(); ++i) {
        xst = xst * 1664525u + 1013904223u;
        const float v = (static_cast<float>((xst >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        h_x[i] = f32_to_h(v);
      }
      std::vector<int32_t> eids;
      std::vector<float> ews;
      make_routing(M, E, top_k, 0xBEEF0000u ^ static_cast<uint32_t>(M * 31 + E),
                   eids, ews);

      // For bit-exact M=1 vs M=4 vs M=16 decode parity: copy token 0 from M=1.
      // At M=16, also route tokens 1..11 to token 0's experts (cnt >= 12 > 8)
      // to exercise full 8-row pass + multi-pass cb/sb rewind with distinct x.
      if (cfg.run_extra_checks && M == 1) {
        saved_m4_in = h_x;
        saved_m4_eids = eids;
        saved_m4_ews = ews;
      } else if (cfg.run_extra_checks && (M == 4 || M == 16)) {
        std::copy(saved_m4_in.begin(), saved_m4_in.end(), h_x.begin());
        std::copy(saved_m4_eids.begin(), saved_m4_eids.end(), eids.begin());
        std::copy(saved_m4_ews.begin(), saved_m4_ews.end(), ews.begin());
        if (M == 16) {
          for (int t = 1; t < 12; ++t) {
            std::copy(saved_m4_eids.begin(), saved_m4_eids.end(),
                      eids.begin() + static_cast<size_t>(t) * top_k);
          }
        }
      }

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out_h(sess, static_cast<size_t>(M) * H * sizeof(half));
      DevBuf d_out_f(sess, static_cast<size_t>(M) * H * sizeof(float));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      const float lim = 16.0f;
      const auto ref = cpu_latent_moe_ref(h_x, h_w1c, h_w1s, nullptr, h_w2c,
                                          h_w2s, nullptr, eids, ews, M, E,
                                          top_k, H, I, lim, 0);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));

      OnecatMoeMxfp4LatentDesc desc{};
      desc.hidden_states = d_x.ptr;
      desc.w1_qcodes = d_w1c.ptr;
      desc.w1_qscales = d_w1s.ptr;
      desc.w1_gscales = static_cast<const float*>(d_w1g.ptr);
      desc.w2_qcodes = d_w2c.ptr;
      desc.w2_qscales = d_w2s.ptr;
      desc.w2_gscales = static_cast<const float*>(d_w2g.ptr);
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out_h.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = M;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.clamp_limit = lim;
      desc.scale_mode = 0;
      desc.out_fp32 = false;

      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      std::vector<half> got_h(static_cast<size_t>(M) * H);
      CHECK_OK(copy_d2h(got_h, d_out_h.ptr, stream));
      std::vector<double> got(got_h.size());
      for (size_t i = 0; i < got_h.size(); ++i) got[i] = h_to_f64(got_h[i]);

      char label[96];
      std::snprintf(label, sizeof(label), "moe_latent MXFP4 %s M=%d fp16",
                    cfg.tag, M);
      check_metrics(label, compare_f64(ref, got), 5e-3 * ref_max + 2e-2, 0.9998);

      if (cfg.run_extra_checks && M == 1) {
        saved_m1_tok0 = got_h;
      } else if (cfg.run_extra_checks && (M == 4 || M == 16)) {
        int bit_diffs = 0;
        for (int c = 0; c < H; ++c) {
          if (h_to_u16(got_h[c]) != h_to_u16(saved_m1_tok0[c])) ++bit_diffs;
        }
        CHECK_COND(bit_diffs == 0,
                   "moe_latent M=1 vs M=4/16 token0 must be bit-exact!");
        std::printf("[PASS] moe_latent MXFP4 %s M=1 vs M=%d token0 bit-exact\n",
                    cfg.tag, M);
      }

      // Verify out_fp32 == true on all M for E32_I256 and on M=4 for E512_I1024.
      if (cfg.run_extra_checks || M == 4) {
        desc.output = d_out_f.ptr;
        desc.out_fp32 = true;
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
        std::vector<float> got_f(static_cast<size_t>(M) * H);
        CHECK_OK(copy_d2h(got_f, d_out_f.ptr, stream));
        std::vector<double> got_fd(got_f.begin(), got_f.end());
        std::snprintf(label, sizeof(label), "moe_latent MXFP4 %s M=%d fp32",
                      cfg.tag, M);
        check_metrics(label, compare_f64(ref, got_fd), 5e-3 * ref_max + 2e-2,
                      0.9998);
      }

      // Plain ReLU^2 (clamp_limit == 0.0f) and tight-workspace chunking checks.
      if (cfg.run_extra_checks && (M == 4 || M == 64)) {
        const auto ref_unclamped = cpu_latent_moe_ref(
            h_x, h_w1c, h_w1s, nullptr, h_w2c, h_w2s, nullptr, eids, ews, M, E,
            top_k, H, I, 0.0, 0);
        double umax = 1.0;
        for (double v : ref_unclamped) umax = std::max(umax, std::abs(v));
        desc.output = d_out_h.ptr;
        desc.out_fp32 = false;
        desc.clamp_limit = 0.0f;
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
        CHECK_OK(copy_d2h(got_h, d_out_h.ptr, stream));
        for (size_t i = 0; i < got_h.size(); ++i) got[i] = h_to_f64(got_h[i]);
        std::snprintf(label, sizeof(label), "moe_latent MXFP4 %s M=%d relu2",
                      cfg.tag, M);
        check_metrics(label, compare_f64(ref_unclamped, got),
                      5e-3 * umax + 2e-2, 0.9998);
      }
      if (cfg.run_extra_checks && M == 64) {
        // Force multi-chunk execution (~20 tokens/chunk).
        desc.output = d_out_h.ptr;
        desc.out_fp32 = false;
        desc.clamp_limit = lim;
        desc.workspace_bytes = 512u * 1024u;
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
        CHECK_OK(copy_d2h(got_h, d_out_h.ptr, stream));
        for (size_t i = 0; i < got_h.size(); ++i) got[i] = h_to_f64(got_h[i]);
        check_metrics("moe_latent MXFP4 E32_I256 M=64 chunked",
                      compare_f64(ref, got), 5e-3 * ref_max + 2e-2, 0.9998);
      }

      // Roofline timing on target E=512, top_k=10, H=768, I=1024.
      if (cfg.run_perf) {
        desc.output = d_out_h.ptr;
        desc.out_fp32 = false;
        desc.clamp_limit = lim;
        desc.workspace_bytes = d_ws.bytes;
        OnecatEvent ev0 = nullptr, ev1 = nullptr;
        CHECK_OK(onecat_event_create(sess, true, &ev0));
        CHECK_OK(onecat_event_create(sess, true, &ev1));
        for (int i = 0; i < 3; ++i)
          CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
        const int iters = (M <= 16) ? 30 : 10;
        CHECK_OK(onecat_event_record(ev0, stream));
        for (int i = 0; i < iters; ++i)
          CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
        CHECK_OK(onecat_event_record(ev1, stream));
        CHECK_OK(onecat_event_sync(ev1));
        float us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us));
        std::printf(
            "[PERF] moe_mxfp4_latent E=%d K=%d H=%d I=%d M=%2d: %.1f us\n",
            E, top_k, H, I, M, static_cast<double>(us) / iters);
        onecat_event_destroy(ev0);
        onecat_event_destroy(ev1);
      }
    }

    // Clustered MTP3 Verify (M=4, ~20 unique active experts out of 512, cnt=1..4)
    // parity, determinism, and roofline timing matching real 128K MTP3 Verify.
    if (cfg.run_perf) {
      constexpr int kMtpM = 4;
      std::vector<half> h_x(static_cast<size_t>(kMtpM) * H);
      uint32_t xst = 0xD15EA5E0u;
      for (size_t i = 0; i < h_x.size(); ++i) {
        xst = xst * 1664525u + 1013904223u;
        h_x[i] = f32_to_h(
            (static_cast<float>((xst >> 8) & 0xFFFFu) / 32768.0f - 1.0f) *
            0.5f);
      }
      // 4 consecutive tokens sharing a 20-expert active pool (cnt in 1..4,
      // exercising cross-32 slot matching in moe_latent_route_plan_small_kernel).
      std::vector<int32_t> eids(static_cast<size_t>(kMtpM) * top_k);
      std::vector<float> ews(static_cast<size_t>(kMtpM) * top_k);
      const int pool[20] = {3,   17,  42,  65,  89,  113, 140, 177, 204, 231,
                            258, 289, 312, 349, 380, 405, 433, 461, 488, 507};
      const int tok_offs[4] = {0, 3, 6, 10};
      for (int t = 0; t < kMtpM; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
          eids[static_cast<size_t>(t) * top_k + k] =
              pool[(tok_offs[t] + k) % 20];
          const float w = 0.2f + 0.05f * static_cast<float>((t + k) % 7);
          ews[static_cast<size_t>(t) * top_k + k] = w;
          wsum += w;
        }
        const float inv = 1.5f / wsum;
        for (int k = 0; k < top_k; ++k)
          ews[static_cast<size_t>(t) * top_k + k] *= inv;
      }

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out1(sess, static_cast<size_t>(kMtpM) * H * sizeof(half));
      DevBuf d_out2(sess, static_cast<size_t>(kMtpM) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      const auto ref = cpu_latent_moe_ref(h_x, h_w1c, h_w1s, nullptr, h_w2c,
                                          h_w2s, nullptr, eids, ews, kMtpM, E,
                                          top_k, H, I, 16.0, 0);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));

      OnecatMoeMxfp4LatentDesc desc{};
      desc.hidden_states = d_x.ptr;
      desc.w1_qcodes = d_w1c.ptr;
      desc.w1_qscales = d_w1s.ptr;
      desc.w1_gscales = static_cast<const float*>(d_w1g.ptr);
      desc.w2_qcodes = d_w2c.ptr;
      desc.w2_qscales = d_w2s.ptr;
      desc.w2_gscales = static_cast<const float*>(d_w2g.ptr);
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out1.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = kMtpM;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.clamp_limit = 16.0f;
      desc.scale_mode = 0;
      desc.out_fp32 = false;

      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      desc.output = d_out2.ptr;
      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      std::vector<half> got1(static_cast<size_t>(kMtpM) * H);
      std::vector<half> got2(static_cast<size_t>(kMtpM) * H);
      CHECK_OK(copy_d2h(got1, d_out1.ptr, stream));
      CHECK_OK(copy_d2h(got2, d_out2.ptr, stream));
      int det_diffs = 0;
      std::vector<double> got_d(got1.size());
      for (size_t i = 0; i < got1.size(); ++i) {
        if (h_to_u16(got1[i]) != h_to_u16(got2[i])) ++det_diffs;
        got_d[i] = h_to_f64(got1[i]);
      }
      CHECK_COND(det_diffs == 0, "moe_latent MTP3 clustered determinism fail!");
      check_metrics("moe_latent MXFP4 E512_I1024 M=4 MTP3~20E",
                    compare_f64(ref, got_d), 5e-3 * ref_max + 2e-2, 0.9998);

      OnecatEvent ev0 = nullptr, ev1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &ev0));
      CHECK_OK(onecat_event_create(sess, true, &ev1));
      for (int i = 0; i < 5; ++i)
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      CHECK_OK(onecat_event_record(ev0, stream));
      for (int i = 0; i < 50; ++i)
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      CHECK_OK(onecat_event_record(ev1, stream));
      CHECK_OK(onecat_event_sync(ev1));
      float us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us));
      std::printf(
          "[PERF] moe_mxfp4_latent E=%d K=%d H=%d I=%d M= 4 (MTP3 ~20E): "
          "%.1f us\n",
          E, top_k, H, I, static_cast<double>(us) / 50.0);
      onecat_event_destroy(ev0);
      onecat_event_destroy(ev1);
    }
  }

  // 27b. Optional NVFP4 scale_mode=1 (FP8 E4M3FN group-16) verification (M=4 & M=64).
  {
    constexpr int E = 32;
    constexpr int I = 256;
    std::mt19937 rng_nv(20261218u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);

    std::vector<uint8_t> h_w1c(static_cast<size_t>(E) * I * (H / 2));
    std::vector<uint8_t> h_w1s(static_cast<size_t>(E) * I * (H / 16));
    std::vector<float> h_w1g(E);
    std::vector<uint8_t> h_w2c(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> h_w2s(static_cast<size_t>(E) * H * (I / 16));
    std::vector<float> h_w2g(E);
    for (auto& b : h_w1c) b = static_cast<uint8_t>(byte_dist(rng_nv));
    for (auto& s : h_w1s) s = random_fp8_pos_scale(rng_nv);
    for (auto& b : h_w2c) b = static_cast<uint8_t>(byte_dist(rng_nv));
    for (auto& s : h_w2s) s = random_fp8_pos_scale(rng_nv);
    for (int e = 0; e < E; ++e) {
      h_w1g[e] = 0.08f + 0.002f * static_cast<float>(e);
      h_w2g[e] = 0.015f + 0.0005f * static_cast<float>(e);
    }

    DevBuf d_w1c_raw(sess, h_w1c.size()), d_w1s_raw(sess, h_w1s.size());
    DevBuf d_w1c(sess, h_w1c.size()), d_w1s(sess, h_w1s.size());
    DevBuf d_w1g(sess, h_w1g.size() * sizeof(float));
    DevBuf d_w2c_raw(sess, h_w2c.size()), d_w2s_raw(sess, h_w2s.size());
    DevBuf d_w2c(sess, h_w2c.size()), d_w2s(sess, h_w2s.size());
    DevBuf d_w2g(sess, h_w2g.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_w1c_raw.ptr, h_w1c, stream));
    CHECK_OK(copy_h2d(d_w1s_raw.ptr, h_w1s, stream));
    CHECK_OK(copy_h2d(d_w1g.ptr, h_w1g, stream));
    CHECK_OK(copy_h2d(d_w2c_raw.ptr, h_w2c, stream));
    CHECK_OK(copy_h2d(d_w2s_raw.ptr, h_w2s, stream));
    CHECK_OK(copy_h2d(d_w2g.ptr, h_w2g, stream));

    OnecatMoeNvfp4PrepackDesc np1{};
    np1.raw_codes = d_w1c_raw.ptr;
    np1.raw_scales = d_w1s_raw.ptr;
    np1.dst_qcodes = d_w1c.ptr;
    np1.dst_qscales = d_w1s.ptr;
    np1.num_experts = E;
    np1.n_rows = I;
    np1.k_cols = H;
    np1.vec4_interleaved = false;
    np1.is_w13 = false;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&np1, stream));

    OnecatMoeNvfp4PrepackDesc np2 = np1;
    np2.raw_codes = d_w2c_raw.ptr;
    np2.raw_scales = d_w2s_raw.ptr;
    np2.dst_qcodes = d_w2c.ptr;
    np2.dst_qscales = d_w2s.ptr;
    np2.n_rows = H;
    np2.k_cols = I;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&np2, stream));

    std::vector<half> nv_m1_tok0;
    std::vector<half> nv_m1_in;
    std::vector<int32_t> nv_m1_eids;
    std::vector<float> nv_m1_ews;
    for (int M : {1, 4, 64}) {
      std::vector<half> h_x(static_cast<size_t>(M) * H);
      for (auto& v : h_x) v = f32_to_h(act_dist(rng_nv));
      std::vector<int32_t> eids;
      std::vector<float> ews;
      make_routing(M, E, top_k, 0xFACE0000u ^ static_cast<uint32_t>(M), eids,
                   ews);
      if (M == 1) {
        nv_m1_in = h_x;
        nv_m1_eids = eids;
        nv_m1_ews = ews;
      } else if (M == 4) {
        std::copy(nv_m1_in.begin(), nv_m1_in.end(), h_x.begin());
        std::copy(nv_m1_eids.begin(), nv_m1_eids.end(), eids.begin());
        std::copy(nv_m1_ews.begin(), nv_m1_ews.end(), ews.begin());
      }
      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
      DevBuf d_ews(sess, ews.size() * sizeof(float));
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
      CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

      const auto ref = cpu_latent_moe_ref(h_x, h_w1c, h_w1s, h_w1g.data(),
                                          h_w2c, h_w2s, h_w2g.data(), eids, ews,
                                          M, E, top_k, H, I, 16.0, 1);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));

      OnecatMoeMxfp4LatentDesc desc{};
      desc.hidden_states = d_x.ptr;
      desc.w1_qcodes = d_w1c.ptr;
      desc.w1_qscales = d_w1s.ptr;
      desc.w1_gscales = static_cast<const float*>(d_w1g.ptr);
      desc.w2_qcodes = d_w2c.ptr;
      desc.w2_qscales = d_w2s.ptr;
      desc.w2_gscales = static_cast<const float*>(d_w2g.ptr);
      desc.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      desc.expert_weights = static_cast<const float*>(d_ews.ptr);
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.num_tokens = M;
      desc.num_experts = E;
      desc.top_k = top_k;
      desc.hidden_size = H;
      desc.intermediate_size = I;
      desc.clamp_limit = 16.0f;
      desc.scale_mode = 1;
      desc.out_fp32 = false;

      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&desc, stream));
      std::vector<half> got_h(static_cast<size_t>(M) * H);
      CHECK_OK(copy_d2h(got_h, d_out.ptr, stream));
      std::vector<double> got(got_h.size());
      for (size_t i = 0; i < got_h.size(); ++i) got[i] = h_to_f64(got_h[i]);
      char label[96];
      std::snprintf(label, sizeof(label), "moe_latent NVFP4 E32_I256 M=%d fp16",
                    M);
      check_metrics(label, compare_f64(ref, got), 5e-3 * ref_max + 2e-2, 0.9998);
      if (M == 1) {
        nv_m1_tok0 = got_h;
      } else if (M == 4) {
        int bit_diffs = 0;
        for (int c = 0; c < H; ++c) {
          if (h_to_u16(got_h[c]) != h_to_u16(nv_m1_tok0[c])) ++bit_diffs;
        }
        CHECK_COND(bit_diffs == 0,
                   "moe_latent NVFP4 M=1 vs M=4 token0 must be bit-exact!");
        std::printf("[PASS] moe_latent NVFP4 E32_I256 M=1 vs M=4 token0 bit-exact\n");
      }
    }
  }

  // Regression 27B: top_k > num_experts guard, Clamped-ReLU^2 NaN propagation
  // & 0-ULP parity (fp16_m8_packed & moe_mxfp4_latent vs wide_res), m8_packed
  // arg guards, and small E8M0 (s < 89) + OCP NaN (s == 255) prepack handling.
  {
    // 1) top_k > num_experts must return ONECAT_ERR_INVALID_ARG.
    OnecatMoeMxfp4LatentDesc bad{};
    bad.num_tokens = 1;
    bad.num_experts = 8;
    bad.top_k = 10;
    bad.hidden_size = 128;
    bad.intermediate_size = 128;
    bad.scale_mode = 0;
    CHECK_COND(onecat_moe_mxfp4_qpn_latent_forward(&bad, stream) ==
                   ONECAT_ERR_INVALID_ARG,
               "moe_latent top_k > num_experts must return INVALID_ARG");

    // 2) fp16_m8_packed vs wide_res: NaN propagation + 0-ULP FP16 parity.
    constexpr int kM = 4, kN = 64, kK = 512;
    std::vector<half> h_a(static_cast<size_t>(kM) * kK, f32_to_h(0.0f));
    std::vector<half> h_w(static_cast<size_t>(kN) * kK, f32_to_h(0.0f));
    for (int r = 0; r < kN; ++r) h_w[static_cast<size_t>(r) * kK + r] = f32_to_h(1.0f);
    // Token 0 contains qNaN -> must propagate NaN through m8_clamped_relu2.
    h_a[3] = u16_to_h(0x7E00u);
    // Tokens 1..3 sweep negative, +/-0, small/medium/large positive FP16 values.
    for (int t = 1; t < kM; ++t) {
      for (int c = 0; c < kN; ++c) {
        const float v = -8.0f + 0.4375f * static_cast<float>(c) + 0.125f * static_cast<float>(t);
        h_a[static_cast<size_t>(t) * kK + c] = f32_to_h(v);
      }
      h_a[static_cast<size_t>(t) * kK + 0] = f32_to_h(-0.0f);
      h_a[static_cast<size_t>(t) * kK + 1] = f32_to_h(0.0f);
      h_a[static_cast<size_t>(t) * kK + 2] = f32_to_h(100.0f);
    }
    std::vector<half> h_a_n(static_cast<size_t>(kM) * kN);
    for (int t = 0; t < kM; ++t) {
      std::copy(h_a.begin() + static_cast<size_t>(t) * kK,
                h_a.begin() + static_cast<size_t>(t) * kK + kN,
                h_a_n.begin() + static_cast<size_t>(t) * kN);
    }

    DevBuf d_a(sess, h_a.size() * sizeof(half));
    DevBuf d_a_n(sess, h_a_n.size() * sizeof(half));
    DevBuf d_w(sess, h_w.size() * sizeof(half));
    DevBuf d_wp(sess, h_w.size() * sizeof(half));
    DevBuf d_c_m8(sess, static_cast<size_t>(kM) * kN * sizeof(half));
    DevBuf d_c_wr(sess, static_cast<size_t>(kM) * kN * sizeof(half));
    CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));
    CHECK_OK(copy_h2d(d_a_n.ptr, h_a_n, stream));
    CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
    const void* srcs[1] = {d_w.ptr};
    const int32_t nlist[1] = {kN};
    CHECK_OK(onecat_fp16_pack_m8_concat(srcs, nlist, 1, d_wp.ptr, kK, 8, stream));

    for (float lim : {16.0f, -1.0f}) {
      OnecatGemmFp16M8PackedDesc md{};
      md.a = d_a.ptr;
      md.w_packed = d_wp.ptr;
      md.c = d_c_m8.ptr;
      md.m = kM;
      md.n = kN;
      md.k = kK;
      md.tile = 8;
      md.warps = 8;
      md.alpha = 1.0f;
      md.beta = 0.0f;
      md.clamp_limit = lim;
      CHECK_OK(onecat_gemm_fp16_m8_packed(&md, stream));
      CHECK_OK(onecat_clamped_relu2_fp16(
          d_a_n.ptr, d_c_wr.ptr, static_cast<int64_t>(kM) * kN,
          (lim > 0.0f) ? lim : 0.0f, stream));
      std::vector<half> got_m8(static_cast<size_t>(kM) * kN);
      std::vector<half> got_wr(static_cast<size_t>(kM) * kN);
      CHECK_OK(copy_d2h(got_m8, d_c_m8.ptr, stream));
      CHECK_OK(copy_d2h(got_wr, d_c_wr.ptr, stream));
      CHECK_COND(std::isnan(h_to_f32(got_m8[3])) &&
                     std::isnan(h_to_f32(got_wr[3])),
                 "fp16_m8_packed & wide_res clamped_relu2 must propagate NaN");
      for (int t = 1; t < kM; ++t) {
        for (int c = 0; c < kN; ++c) {
          const size_t idx = static_cast<size_t>(t) * kN + c;
          CHECK_COND(h_to_u16(got_m8[idx]) == h_to_u16(got_wr[idx]),
                     "fp16_m8_packed vs wide_res clamped_relu2 must have 0-ULP parity");
        }
      }
    }

    // Verify fp16_m8_packed invalid arg guards (out_fp32+beta/clamp, split+beta, align16).
    OnecatGemmFp16M8PackedDesc guard_d{};
    guard_d.a = d_a.ptr;
    guard_d.w_packed = d_wp.ptr;
    guard_d.c = d_c_m8.ptr;
    guard_d.m = 1;
    guard_d.n = kN;
    guard_d.k = kK;
    guard_d.tile = 8;
    guard_d.warps = 8;
    guard_d.alpha = 1.0f;
    guard_d.out_fp32 = 1;
    guard_d.clamp_limit = 16.0f;
    CHECK_COND(onecat_gemm_fp16_m8_packed(&guard_d, stream) == ONECAT_ERR_INVALID_ARG,
               "m8_packed out_fp32 + clamp_limit must fail");
    guard_d.clamp_limit = 0.0f;
    guard_d.beta = 1.0f;
    CHECK_COND(onecat_gemm_fp16_m8_packed(&guard_d, stream) == ONECAT_ERR_INVALID_ARG,
               "m8_packed out_fp32 + beta must fail");
    guard_d.out_fp32 = 0;
    guard_d.beta = 0.0f;
    guard_d.a = static_cast<const uint8_t*>(d_a.ptr) + 2;
    CHECK_COND(onecat_gemm_fp16_m8_packed(&guard_d, stream) == ONECAT_ERR_INVALID_ARG,
               "m8_packed unaligned a must fail");
    void* split_outs[1] = {d_c_m8.ptr};
    guard_d.a = d_a.ptr;
    guard_d.outputs = split_outs;
    guard_d.n_list = nlist;
    guard_d.num_outs = 1;
    guard_d.beta = 1.0f;
    CHECK_COND(onecat_gemm_fp16_m8_packed_split(&guard_d, stream) ==
                   ONECAT_ERR_INVALID_ARG,
               "m8_packed_split beta != 0 must fail");

    // 3) moe_mxfp4_latent vs wide_res: NaN propagation + 0-ULP parity (decode M=2 & prefill M=20).
    constexpr int kIdH = 128, kIdI = 128, kIdE = 1;
    std::vector<uint8_t> h_id_c(static_cast<size_t>(kIdI) * (kIdH / 2), 0u);
    std::vector<uint8_t> h_id_s(static_cast<size_t>(kIdI) * (kIdH / 32), 127u);
    for (int r = 0; r < kIdI; ++r) {
      // E2M1 code 2 == +1.0 at (r, r).
      h_id_c[static_cast<size_t>(r) * (kIdH / 2) + (r >> 1)] |=
          static_cast<uint8_t>((r & 1) ? (2u << 4) : 2u);
    }
    DevBuf d_ic1(sess, h_id_c.size()), d_is1(sess, h_id_s.size()), d_ig1(sess, 4);
    DevBuf d_ic2(sess, h_id_c.size()), d_is2(sess, h_id_s.size()), d_ig2(sess, 4);
    CHECK_OK(copy_h2d(d_ic1.ptr, h_id_c, stream));
    CHECK_OK(copy_h2d(d_is1.ptr, h_id_s, stream));
    CHECK_OK(copy_h2d(d_ic2.ptr, h_id_c, stream));
    CHECK_OK(copy_h2d(d_is2.ptr, h_id_s, stream));
    OnecatMoeMxfp4PrepackDesc ipp{};
    ipp.codes_inout = d_ic1.ptr;
    ipp.scales_inout = d_is1.ptr;
    ipp.gscales_out = static_cast<float*>(d_ig1.ptr);
    ipp.workspace = d_ws.ptr;
    ipp.workspace_bytes = d_ws.bytes;
    ipp.num_experts = kIdE;
    ipp.n_rows = kIdI;
    ipp.k_cols = kIdH;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &ipp, stream));
    ipp.codes_inout = d_ic2.ptr;
    ipp.scales_inout = d_is2.ptr;
    ipp.gscales_out = static_cast<float*>(d_ig2.ptr);
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &ipp, stream));

    for (int test_m : {2, 20, 64}) {
      std::vector<half> h_mx(static_cast<size_t>(test_m) * kIdH, f32_to_h(0.0f));
      h_mx[5] = u16_to_h(0x7E00u);  // Token 0 NaN
      for (int t = 1; t < test_m; ++t) {
        for (int c = 0; c < kIdH; ++c) {
          h_mx[static_cast<size_t>(t) * kIdH + c] =
              f32_to_h(-6.0f + 0.25f * static_cast<float>(c) + 0.0625f * static_cast<float>(t));
        }
      }
      std::vector<int32_t> meids(test_m, 0);
      std::vector<float> mews(test_m, 1.0f);
      DevBuf d_mx(sess, h_mx.size() * sizeof(half));
      DevBuf d_meids(sess, meids.size() * sizeof(int32_t));
      DevBuf d_mews(sess, mews.size() * sizeof(float));
      DevBuf d_mo_l(sess, h_mx.size() * sizeof(half));
      DevBuf d_mo_w(sess, h_mx.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_mx.ptr, h_mx, stream));
      CHECK_OK(copy_h2d(d_meids.ptr, meids, stream));
      CHECK_OK(copy_h2d(d_mews.ptr, mews, stream));

      OnecatMoeMxfp4LatentDesc ld{};
      ld.hidden_states = d_mx.ptr;
      ld.w1_qcodes = d_ic1.ptr;
      ld.w1_qscales = d_is1.ptr;
      ld.w1_gscales = static_cast<const float*>(d_ig1.ptr);
      ld.w2_qcodes = d_ic2.ptr;
      ld.w2_qscales = d_is2.ptr;
      ld.w2_gscales = static_cast<const float*>(d_ig2.ptr);
      ld.expert_ids = static_cast<const int32_t*>(d_meids.ptr);
      ld.expert_weights = static_cast<const float*>(d_mews.ptr);
      ld.output = d_mo_l.ptr;
      ld.workspace = d_ws.ptr;
      ld.workspace_bytes = d_ws.bytes;
      ld.num_tokens = test_m;
      ld.num_experts = kIdE;
      ld.top_k = 1;
      ld.hidden_size = kIdH;
      ld.intermediate_size = kIdI;
      ld.clamp_limit = 16.0f;
      ld.scale_mode = 0;
      ld.out_fp32 = false;
      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&ld, stream));
      CHECK_OK(onecat_clamped_relu2_fp16(
          d_mx.ptr, d_mo_w.ptr, static_cast<int64_t>(test_m) * kIdH, 16.0f,
          stream));
      std::vector<half> got_l(h_mx.size()), got_w(h_mx.size());
      CHECK_OK(copy_d2h(got_l, d_mo_l.ptr, stream));
      CHECK_OK(copy_d2h(got_w, d_mo_w.ptr, stream));
      CHECK_COND(std::isnan(h_to_f32(got_l[5])) &&
                     std::isnan(h_to_f32(got_w[5])),
                 "moe_mxfp4_latent & wide_res clamped_relu2 must propagate NaN");
      for (int t = 1; t < test_m; ++t) {
        for (int c = 0; c < kIdH; ++c) {
          const size_t idx = static_cast<size_t>(t) * kIdH + c;
          CHECK_COND(h_to_u16(got_l[idx]) == h_to_u16(got_w[idx]),
                     "moe_mxfp4_latent vs wide_res clamped_relu2 must have 0-ULP parity");
        }
      }
    }

    // 4) E8M0 small scales (s=80 < 89) preserved & OCP NaN (s=255) propagated.
    std::vector<uint8_t> h_s_small(static_cast<size_t>(kIdI) * (kIdH / 32), 80u);
    h_s_small[0] = 255u;  // Row 0 block 0 = OCP NaN
    CHECK_OK(copy_h2d(d_ic2.ptr, h_id_c, stream));
    CHECK_OK(copy_h2d(d_is2.ptr, h_s_small, stream));
    ipp.codes_inout = d_ic2.ptr;
    ipp.scales_inout = d_is2.ptr;
    ipp.gscales_out = static_cast<float*>(d_ig2.ptr);
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &ipp, stream));

    std::vector<half> h_x2(kIdH, f32_to_h(2.0f));
    std::vector<int32_t> e1(1, 0);
    std::vector<float> w1(1, 1.0f);
    DevBuf d_x2(sess, h_x2.size() * sizeof(half));
    DevBuf d_e1(sess, sizeof(int32_t)), d_w1(sess, sizeof(float));
    DevBuf d_o32(sess, kIdH * sizeof(float));
    CHECK_OK(copy_h2d(d_x2.ptr, h_x2, stream));
    CHECK_OK(copy_h2d(d_e1.ptr, e1, stream));
    CHECK_OK(copy_h2d(d_w1.ptr, w1, stream));
    OnecatMoeMxfp4LatentDesc ed{};
    ed.hidden_states = d_x2.ptr;
    ed.w1_qcodes = d_ic1.ptr;
    ed.w1_qscales = d_is1.ptr;
    ed.w1_gscales = static_cast<const float*>(d_ig1.ptr);
    ed.w2_qcodes = d_ic2.ptr;
    ed.w2_qscales = d_is2.ptr;
    ed.w2_gscales = static_cast<const float*>(d_ig2.ptr);
    ed.expert_ids = static_cast<const int32_t*>(d_e1.ptr);
    ed.expert_weights = static_cast<const float*>(d_w1.ptr);
    ed.output = d_o32.ptr;
    ed.workspace = d_ws.ptr;
    ed.workspace_bytes = d_ws.bytes;
    ed.num_tokens = 1;
    ed.num_experts = 1;
    ed.top_k = 1;
    ed.hidden_size = kIdH;
    ed.intermediate_size = kIdI;
    ed.clamp_limit = 0.0f;
    ed.scale_mode = 0;
    ed.out_fp32 = true;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&ed, stream));
    std::vector<float> got_e8(kIdH);
    CHECK_OK(copy_d2h(got_e8, d_o32.ptr, stream));
    CHECK_COND(std::isnan(got_e8[0]), "E8M0 scale 255 (OCP NaN) must propagate NaN");
    const float exp_small = std::ldexp(4.0f, 80 - 127);
    for (int c = 1; c < kIdH; ++c) {
      CHECK_COND(std::fabs(got_e8[c] - exp_small) <= 1e-6f * exp_small,
                 "E8M0 small scale s=80 (<89) must not be zeroed");
    }
    std::printf(
        "[PASS] moe_latent + m8_packed Clamped-ReLU^2 NaN/0-ULP parity, guards & E8M0 edge cases\n");
  }

  // 27c. Concurrent M=24, 32 fused router + decode path (kDecodeMaxTokens=48)
  //      and M=48 decode path parity vs CPU reference & non-fused decode path.
  {
    constexpr int E = 64;
    constexpr int I = 256;
    constexpr int kH = 768;
    constexpr int kTopK = 10;
    std::vector<uint8_t> h_w1c(static_cast<size_t>(E) * I * (kH / 2));
    std::vector<uint8_t> h_w1s(static_cast<size_t>(E) * I * (kH / 32));
    std::vector<uint8_t> h_w2c(static_cast<size_t>(E) * kH * (I / 2));
    std::vector<uint8_t> h_w2s(static_cast<size_t>(E) * kH * (I / 32));
    fill_mxfp4_fast(h_w1c, h_w1s, 123, 126, 0xA1B2C3D4u);
    fill_mxfp4_fast(h_w2c, h_w2s, 119, 122, 0xD4C3B2A1u);

    DevBuf d_w1c(sess, h_w1c.size()), d_w1s(sess, h_w1s.size());
    DevBuf d_w1g(sess, static_cast<size_t>(E) * sizeof(float));
    DevBuf d_w2c(sess, h_w2c.size()), d_w2s(sess, h_w2s.size());
    DevBuf d_w2g(sess, static_cast<size_t>(E) * sizeof(float));
    CHECK_OK(copy_h2d(d_w1c.ptr, h_w1c, stream));
    CHECK_OK(copy_h2d(d_w1s.ptr, h_w1s, stream));
    CHECK_OK(copy_h2d(d_w2c.ptr, h_w2c, stream));
    CHECK_OK(copy_h2d(d_w2s.ptr, h_w2s, stream));

    OnecatMoeMxfp4PrepackDesc pp{};
    pp.codes_inout = d_w1c.ptr;
    pp.scales_inout = d_w1s.ptr;
    pp.gscales_out = static_cast<float*>(d_w1g.ptr);
    pp.workspace = d_ws.ptr;
    pp.workspace_bytes = d_ws.bytes;
    pp.num_experts = E;
    pp.n_rows = I;
    pp.k_cols = kH;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pp, stream));
    pp.codes_inout = d_w2c.ptr;
    pp.scales_inout = d_w2s.ptr;
    pp.gscales_out = static_cast<float*>(d_w2g.ptr);
    pp.n_rows = kH;
    pp.k_cols = I;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &pp, stream));

    std::mt19937 rng_r(20260718u);
    std::uniform_real_distribution<float> x_dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> lg_dist(-2.5f, 2.5f);
    std::uniform_real_distribution<float> b_dist(-0.3f, 0.3f);

    std::vector<float> h_biases(E);
    for (auto& b : h_biases) b = b_dist(rng_r);
    DevBuf d_biases(sess, h_biases.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_biases.ptr, h_biases, stream));

    for (int M : {24, 32, 48, 64, 400}) {
      const bool test_fused = (M <= 64);
      const float rscale = 1.5f;
      std::vector<half> h_x(static_cast<size_t>(M) * kH);
      for (auto& v : h_x) v = f32_to_h(x_dist(rng_r));

      std::vector<float> h_logits(static_cast<size_t>(M) * E);
      for (auto& v : h_logits) v = lg_dist(rng_r);

      // Compute exact CPU Sigmoid+Bias Top-K routing.
      std::vector<int32_t> ref_ids(static_cast<size_t>(M) * kTopK);
      std::vector<float> ref_ws(static_cast<size_t>(M) * kTopK);
      for (int t = 0; t < M; ++t) {
        std::vector<std::pair<float, int>> keys(E);
        for (int e = 0; e < E; ++e) {
          const float sig = 1.0f / (1.0f + std::exp(-h_logits[static_cast<size_t>(t) * E + e]));
          keys[e] = {sig + h_biases[e], e};
        }
        std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return a.second < b.second;
        });
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
          const int e = keys[k].second;
          ref_ids[static_cast<size_t>(t) * kTopK + k] = e;
          const float sig = 1.0f / (1.0f + std::exp(-h_logits[static_cast<size_t>(t) * E + e]));
          ref_ws[static_cast<size_t>(t) * kTopK + k] = sig;
          wsum += sig;
        }
        for (int k = 0; k < kTopK; ++k) {
          ref_ws[static_cast<size_t>(t) * kTopK + k] =
              (wsum > 0.0f) ? ((ref_ws[static_cast<size_t>(t) * kTopK + k] / wsum) * rscale) : 0.0f;
        }
      }

      const auto ref = cpu_latent_moe_ref(h_x, h_w1c, h_w1s, nullptr, h_w2c,
                                          h_w2s, nullptr, ref_ids, ref_ws, M, E,
                                          kTopK, kH, I, 16.0, 0);
      double ref_max = 1.0;
      for (double v : ref) ref_max = std::max(ref_max, std::abs(v));

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_lg(sess, h_logits.size() * sizeof(float));
      DevBuf d_ref_ids(sess, ref_ids.size() * sizeof(int32_t));
      DevBuf d_ref_ws(sess, ref_ws.size() * sizeof(float));
      DevBuf d_out_ids(sess, ref_ids.size() * sizeof(int32_t));
      DevBuf d_out_ws(sess, ref_ws.size() * sizeof(float));
      DevBuf d_out_sep(sess, static_cast<size_t>(M) * kH * sizeof(half));
      DevBuf d_out_fused(sess, static_cast<size_t>(M) * kH * sizeof(half));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_lg.ptr, h_logits, stream));
      CHECK_OK(copy_h2d(d_ref_ids.ptr, ref_ids, stream));
      CHECK_OK(copy_h2d(d_ref_ws.ptr, ref_ws, stream));

      OnecatMoeMxfp4LatentDesc sep{};
      sep.hidden_states = d_x.ptr;
      sep.w1_qcodes = d_w1c.ptr;
      sep.w1_qscales = d_w1s.ptr;
      sep.w1_gscales = static_cast<const float*>(d_w1g.ptr);
      sep.w2_qcodes = d_w2c.ptr;
      sep.w2_qscales = d_w2s.ptr;
      sep.w2_gscales = static_cast<const float*>(d_w2g.ptr);
      sep.expert_ids = static_cast<const int32_t*>(d_ref_ids.ptr);
      sep.expert_weights = static_cast<const float*>(d_ref_ws.ptr);
      sep.output = d_out_sep.ptr;
      sep.workspace = d_ws.ptr;
      sep.workspace_bytes = d_ws.bytes;
      sep.num_tokens = M;
      sep.num_experts = E;
      sep.top_k = kTopK;
      sep.hidden_size = kH;
      sep.intermediate_size = I;
      sep.clamp_limit = 16.0f;
      sep.scale_mode = 0;
      sep.out_fp32 = false;
      CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&sep, stream));

      std::vector<half> got_sep(static_cast<size_t>(M) * kH);
      CHECK_OK(copy_d2h(got_sep, d_out_sep.ptr, stream));
      std::vector<double> got_sep_d(got_sep.size());
      for (size_t i = 0; i < got_sep.size(); ++i) got_sep_d[i] = h_to_f64(got_sep[i]);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "moe_latent MXFP4 E64 M=%d decode", M);
      check_metrics(lbl, compare_f64(ref, got_sep_d), 5e-3 * ref_max + 2e-2, 0.9998);

      if (test_fused) {
        OnecatMoeMxfp4LatentDesc fd = sep;
        fd.expert_ids = nullptr;
        fd.expert_weights = nullptr;
        fd.output = d_out_fused.ptr;
        fd.router_logits_fp32 = static_cast<const float*>(d_lg.ptr);
        fd.router_biases = static_cast<const float*>(d_biases.ptr);
        fd.out_expert_ids = static_cast<int32_t*>(d_out_ids.ptr);
        fd.out_expert_weights = static_cast<float*>(d_out_ws.ptr);
        fd.routed_scale = rscale;
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&fd, stream));

        std::vector<int32_t> got_ids(ref_ids.size());
        std::vector<float> got_ws(ref_ws.size());
        std::vector<half> got_fused(static_cast<size_t>(M) * kH);
        CHECK_OK(copy_d2h(got_ids, d_out_ids.ptr, stream));
        CHECK_OK(copy_d2h(got_ws, d_out_ws.ptr, stream));
        CHECK_OK(copy_d2h(got_fused, d_out_fused.ptr, stream));

        CHECK_COND(got_ids == ref_ids,
                   "moe_latent fused router M=24/32 expert_ids mismatch!");
        double max_w_err = 0.0;
        for (size_t i = 0; i < ref_ws.size(); ++i) {
          max_w_err = std::max(max_w_err, std::abs(static_cast<double>(got_ws[i]) - ref_ws[i]));
        }
        CHECK_COND(max_w_err <= 1e-5,
                   "moe_latent fused router M=24/32 expert_weights error > 1e-5");
        // Compare fused path against separate path driven by the exact same GPU router weights
        // (eliminating host std::exp vs GPU expf 1-ULP FP32 difference).
        OnecatMoeMxfp4LatentDesc sep_gpuw = sep;
        sep_gpuw.expert_ids = static_cast<const int32_t*>(d_out_ids.ptr);
        sep_gpuw.expert_weights = static_cast<const float*>(d_out_ws.ptr);
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&sep_gpuw, stream));
        std::vector<half> got_sep_gpuw(static_cast<size_t>(M) * kH);
        CHECK_OK(copy_d2h(got_sep_gpuw, d_out_sep.ptr, stream));
        int bit_diffs = 0;
        for (size_t i = 0; i < got_fused.size(); ++i) {
          if (h_to_u16(got_fused[i]) != h_to_u16(got_sep_gpuw[i])) ++bit_diffs;
        }
        CHECK_COND(bit_diffs == 0,
                   "moe_latent fused router vs separate decode must be bit-exact!");
        std::printf("[PASS] moe_latent MXFP4 E64 M=%d fused router+decode bit-exact\n", M);
      }
    }

    // Verify fused router M=65 guard returns INVALID_ARG.
    OnecatMoeMxfp4LatentDesc bad_fr{};
    bad_fr.hidden_states = d_ws.ptr;
    bad_fr.w1_qcodes = d_w1c.ptr;
    bad_fr.w1_qscales = d_w1s.ptr;
    bad_fr.w1_gscales = static_cast<const float*>(d_w1g.ptr);
    bad_fr.w2_qcodes = d_w2c.ptr;
    bad_fr.w2_qscales = d_w2s.ptr;
    bad_fr.w2_gscales = static_cast<const float*>(d_w2g.ptr);
    bad_fr.output = d_ws.ptr;
    bad_fr.workspace = d_ws.ptr;
    bad_fr.workspace_bytes = d_ws.bytes;
    bad_fr.router_logits_fp32 = static_cast<const float*>(d_biases.ptr);
    bad_fr.out_expert_ids = static_cast<int32_t*>(d_ws.ptr);
    bad_fr.out_expert_weights = static_cast<float*>(d_ws.ptr);
    bad_fr.num_tokens = 65;
    bad_fr.num_experts = E;
    bad_fr.top_k = kTopK;
    bad_fr.hidden_size = kH;
    bad_fr.intermediate_size = I;
    bad_fr.scale_mode = 0;
    CHECK_COND(onecat_moe_mxfp4_qpn_latent_forward(&bad_fr, stream) ==
                   ONECAT_ERR_INVALID_ARG,
               "moe_latent fused router M=65 must return INVALID_ARG");
  }
  return true;
}

bool test_fp16_m16_packed(OnecatSession sess, OnecatStream stream) {
  std::printf("\n=== Test 28: Exact-FP16 M8/M16 Packed GEMM (M=9..32) ===\n");
  std::mt19937 rng(282026u);
  std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

  constexpr int kK = 512;
  constexpr int kN = 128;
  std::vector<half> h_w(static_cast<size_t>(kN) * kK);
  for (auto& v : h_w) v = f32_to_h(dist(rng));
  DevBuf d_w(sess, h_w.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));

  const int tiles[3] = {8, 16, 32};
  DevBuf d_wp8(sess, h_w.size() * sizeof(half));
  DevBuf d_wp16(sess, h_w.size() * sizeof(half));
  DevBuf d_wp32(sess, h_w.size() * sizeof(half));
  void* wp_ptrs[3] = {d_wp8.ptr, d_wp16.ptr, d_wp32.ptr};
  const void* srcs1[1] = {d_w.ptr};
  const int32_t nlist1[1] = {kN};
  for (int ti = 0; ti < 3; ++ti) {
    CHECK_OK(onecat_fp16_pack_m8_concat(srcs1, nlist1, 1, wp_ptrs[ti], kK,
                                        tiles[ti], stream));
  }

  auto host_clamped_relu2 = [](double x, float lim) -> double {
    const float xf = h_to_f32(f32_to_h(static_cast<float>(x)));
    if (xf <= 0.0f) return 0.0;
    const float c = (lim > 0.0f) ? (lim * std::tanh(xf / lim)) : xf;
    const float r = std::max(0.0f, h_to_f32(f32_to_h(c)));
    return static_cast<double>(r * r);
  };

  // 28a. Single-output parity across M = 9, 12, 16, 24, 32, 48, 64 (all tiles, warps,
  //      beta=1.0, out_fp32, a_row_stride, dual_a K-concat).
  for (int M : {9, 12, 16, 24, 32, 48, 64}) {
    const int lda = kK + 16;
    std::vector<half> h_a(static_cast<size_t>(M) * lda, f32_to_h(0.0f));
    std::vector<half> h_c0(static_cast<size_t>(M) * kN);
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < kK; ++c) h_a[static_cast<size_t>(r) * lda + c] = f32_to_h(dist(rng));
    }
    for (auto& v : h_c0) v = f32_to_h(dist(rng));

    std::vector<double> ref_lin(static_cast<size_t>(M) * kN, 0.0);
    std::vector<double> ref_beta(static_cast<size_t>(M) * kN, 0.0);
    for (int r = 0; r < M; ++r) {
      for (int j = 0; j < kN; ++j) {
        double acc = 0.0;
        for (int p = 0; p < kK; ++p) {
          acc += h_to_f64(h_a[static_cast<size_t>(r) * lda + p]) *
                 h_to_f64(h_w[static_cast<size_t>(j) * kK + p]);
        }
        const size_t idx = static_cast<size_t>(r) * kN + j;
        ref_lin[idx] = acc;
        ref_beta[idx] = acc + h_to_f64(h_c0[idx]);
      }
    }

    DevBuf d_a(sess, h_a.size() * sizeof(half));
    DevBuf d_c_h(sess, static_cast<size_t>(M) * kN * sizeof(half));
    DevBuf d_c_f(sess, static_cast<size_t>(M) * kN * sizeof(float));
    CHECK_OK(copy_h2d(d_a.ptr, h_a, stream));

    struct Geo { int tile; int warps; void* wp; };
    const Geo geos[5] = {
        {8, 8, d_wp8.ptr},   {16, 8, d_wp16.ptr}, {32, 8, d_wp32.ptr},
        {32, 4, d_wp32.ptr}, {16, 16, d_wp16.ptr},
    };
    for (const auto& g : geos) {
      OnecatGemmFp16M8PackedDesc md{};
      md.a = d_a.ptr;
      md.w_packed = g.wp;
      md.c = d_c_h.ptr;
      md.m = M;
      md.n = kN;
      md.k = kK;
      md.tile = g.tile;
      md.warps = g.warps;
      md.alpha = 1.0f;
      md.beta = 0.0f;
      md.a_row_stride = lda;
      CHECK_OK(onecat_gemm_fp16_m8_packed(&md, stream));
      std::vector<half> got_h(static_cast<size_t>(M) * kN);
      CHECK_OK(copy_d2h(got_h, d_c_h.ptr, stream));
      std::vector<double> got_d(got_h.size());
      for (size_t i = 0; i < got_h.size(); ++i) got_d[i] = h_to_f64(got_h[i]);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "m16_packed M=%d T=%d W=%d fp16", M,
                    g.tile, g.warps);
      check_metrics(lbl, compare_f64(ref_lin, got_d), 1e-3, 0.99999);
    }

    // beta=1.0f accumulate + out_fp32 + dual_a K-concat (k0=256, k1=192 < 512).
    CHECK_OK(copy_h2d(d_c_h.ptr, h_c0, stream));
    OnecatGemmFp16M8PackedDesc mdb{};
    mdb.a = d_a.ptr;
    mdb.w_packed = d_wp16.ptr;
    mdb.c = d_c_h.ptr;
    mdb.m = M;
    mdb.n = kN;
    mdb.k = kK;
    mdb.tile = 16;
    mdb.warps = 8;
    mdb.alpha = 1.0f;
    mdb.beta = 1.0f;
    mdb.a_row_stride = lda;
    CHECK_OK(onecat_gemm_fp16_m8_packed(&mdb, stream));
    std::vector<half> got_bh(static_cast<size_t>(M) * kN);
    CHECK_OK(copy_d2h(got_bh, d_c_h.ptr, stream));
    std::vector<double> got_bd(got_bh.size());
    for (size_t i = 0; i < got_bh.size(); ++i) got_bd[i] = h_to_f64(got_bh[i]);
    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "m16_packed M=%d beta=1.0 fp16", M);
    check_metrics(lbl, compare_f64(ref_beta, got_bd), 1e-3, 0.99999);

    mdb.c = d_c_f.ptr;
    mdb.beta = 0.0f;
    mdb.out_fp32 = 1;
    CHECK_OK(onecat_gemm_fp16_m8_packed(&mdb, stream));
    std::vector<float> got_f(static_cast<size_t>(M) * kN);
    CHECK_OK(copy_d2h(got_f, d_c_f.ptr, stream));
    std::vector<double> got_fd(got_f.begin(), got_f.end());
    std::snprintf(lbl, sizeof(lbl), "m16_packed M=%d out_fp32", M);
    check_metrics(lbl, compare_f64(ref_lin, got_fd), 1e-3, 0.99999);

    constexpr int kK0 = 256, kK1 = 192;
    const int lda0 = kK0 + 16, lda1 = kK1 + 16;
    std::vector<half> h_a0(static_cast<size_t>(M) * lda0, f32_to_h(0.0f));
    std::vector<half> h_a1(static_cast<size_t>(M) * lda1, f32_to_h(0.0f));
    for (int r = 0; r < M; ++r) {
      for (int p = 0; p < kK0; ++p) h_a0[static_cast<size_t>(r) * lda0 + p] = f32_to_h(dist(rng));
      for (int p = 0; p < kK1; ++p) h_a1[static_cast<size_t>(r) * lda1 + p] = f32_to_h(dist(rng));
    }
    std::vector<double> ref_da(static_cast<size_t>(M) * kN, 0.0);
    for (int r = 0; r < M; ++r) {
      for (int j = 0; j < kN; ++j) {
        double acc = 0.0;
        for (int p = 0; p < kK0; ++p)
          acc += h_to_f64(h_a0[static_cast<size_t>(r) * lda0 + p]) *
                 h_to_f64(h_w[static_cast<size_t>(j) * kK + p]);
        for (int p = 0; p < kK1; ++p)
          acc += h_to_f64(h_a1[static_cast<size_t>(r) * lda1 + p]) *
                 h_to_f64(h_w[static_cast<size_t>(j) * kK + kK0 + p]);
        ref_da[static_cast<size_t>(r) * kN + j] = acc;
      }
    }
    DevBuf d_a0(sess, h_a0.size() * sizeof(half));
    DevBuf d_a1(sess, h_a1.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_a0.ptr, h_a0, stream));
    CHECK_OK(copy_h2d(d_a1.ptr, h_a1, stream));
    OnecatGemmFp16M8PackedDesc mda{};
    mda.a = d_a0.ptr;
    mda.a1 = d_a1.ptr;
    mda.w_packed = d_wp32.ptr;
    mda.c = d_c_h.ptr;
    mda.m = M;
    mda.n = kN;
    mda.k = kK;
    mda.k0 = kK0;
    mda.k1 = kK1;
    mda.tile = 32;
    mda.warps = 8;
    mda.alpha = 1.0f;
    mda.a_row_stride = lda0;
    mda.a1_row_stride = lda1;
    CHECK_OK(onecat_gemm_fp16_m8_packed(&mda, stream));
    CHECK_OK(copy_d2h(got_bh, d_c_h.ptr, stream));
    for (size_t i = 0; i < got_bh.size(); ++i) got_bd[i] = h_to_f64(got_bh[i]);
    std::snprintf(lbl, sizeof(lbl), "m16_packed M=%d dual_a K-concat", M);
    check_metrics(lbl, compare_f64(ref_da, got_bd), 1e-3, 0.99999);
  }

  // 28b. Split-output with dual_a (N-split), out_fp32 bitmask, clamp_limit,
  //      and a_row_stride across M = 9, 12, 16, 24, 32.
  {
    const int32_t ns[3] = {64, 64, 128};
    constexpr int kTotN = 256;
    std::vector<half> h_w0(static_cast<size_t>(ns[0]) * kK);
    std::vector<half> h_w1(static_cast<size_t>(ns[1]) * kK);
    std::vector<half> h_w2(static_cast<size_t>(ns[2]) * kK);
    for (auto& v : h_w0) v = f32_to_h(dist(rng));
    for (auto& v : h_w1) v = f32_to_h(dist(rng));
    for (auto& v : h_w2) v = f32_to_h(dist(rng));
    DevBuf d_w0(sess, h_w0.size() * sizeof(half));
    DevBuf d_w1(sess, h_w1.size() * sizeof(half));
    DevBuf d_w2(sess, h_w2.size() * sizeof(half));
    DevBuf d_wps(sess, static_cast<size_t>(kTotN) * kK * sizeof(half));
    CHECK_OK(copy_h2d(d_w0.ptr, h_w0, stream));
    CHECK_OK(copy_h2d(d_w1.ptr, h_w1, stream));
    CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));
    const void* srcs3[3] = {d_w0.ptr, d_w1.ptr, d_w2.ptr};
    CHECK_OK(onecat_fp16_pack_m8_concat(srcs3, ns, 3, d_wps.ptr, kK, 16, stream));

    for (int M : {9, 12, 16, 24, 32, 48, 64}) {
      const int lda0 = kK + 16, lda1 = kK + 32;
      std::vector<half> h_a0(static_cast<size_t>(M) * lda0, f32_to_h(0.0f));
      std::vector<half> h_a1(static_cast<size_t>(M) * lda1, f32_to_h(0.0f));
      for (int r = 0; r < M; ++r) {
        for (int p = 0; p < kK; ++p) {
          h_a0[static_cast<size_t>(r) * lda0 + p] = f32_to_h(dist(rng));
          h_a1[static_cast<size_t>(r) * lda1 + p] = f32_to_h(dist(rng));
        }
      }
      DevBuf d_a0(sess, h_a0.size() * sizeof(half));
      DevBuf d_a1(sess, h_a1.size() * sizeof(half));
      DevBuf d_o0(sess, static_cast<size_t>(M) * ns[0] * sizeof(float));
      DevBuf d_o1(sess, static_cast<size_t>(M) * ns[1] * sizeof(half));
      DevBuf d_o2(sess, static_cast<size_t>(M) * ns[2] * sizeof(half));
      CHECK_OK(copy_h2d(d_a0.ptr, h_a0, stream));
      CHECK_OK(copy_h2d(d_a1.ptr, h_a1, stream));

      void* outs[3] = {d_o0.ptr, d_o1.ptr, d_o2.ptr};
      OnecatGemmFp16M8PackedDesc sp{};
      sp.a = d_a0.ptr;
      sp.a1 = d_a1.ptr;
      sp.w_packed = d_wps.ptr;
      sp.outputs = outs;
      sp.n_list = ns;
      sp.num_outs = 3;
      sp.m = M;
      sp.k = kK;
      sp.k0 = 128;  // Slice 0 & 1 read a0; slice 2 reads a1 + clamp_limit
      sp.k1 = 0;
      sp.tile = 16;
      sp.warps = 8;
      sp.alpha = 1.0f;
      sp.clamp_limit = 16.0f;
      sp.out_fp32 = (1 << 0);
      sp.a_row_stride = lda0;
      sp.a1_row_stride = lda1;
      CHECK_OK(onecat_gemm_fp16_m8_packed_split(&sp, stream));

      std::vector<float> g0(static_cast<size_t>(M) * ns[0]);
      std::vector<half> g1(static_cast<size_t>(M) * ns[1]);
      std::vector<half> g2(static_cast<size_t>(M) * ns[2]);
      CHECK_OK(copy_d2h(g0, d_o0.ptr, stream));
      CHECK_OK(copy_d2h(g1, d_o1.ptr, stream));
      CHECK_OK(copy_d2h(g2, d_o2.ptr, stream));

      std::vector<double> r0(g0.size(), 0.0), r1(g1.size(), 0.0), r2(g2.size(), 0.0);
      for (int r = 0; r < M; ++r) {
        for (int j = 0; j < ns[0]; ++j) {
          double acc = 0.0;
          for (int p = 0; p < kK; ++p)
            acc += h_to_f64(h_a0[static_cast<size_t>(r) * lda0 + p]) *
                   h_to_f64(h_w0[static_cast<size_t>(j) * kK + p]);
          r0[static_cast<size_t>(r) * ns[0] + j] = acc;
        }
        for (int j = 0; j < ns[1]; ++j) {
          double acc = 0.0;
          for (int p = 0; p < kK; ++p)
            acc += h_to_f64(h_a0[static_cast<size_t>(r) * lda0 + p]) *
                   h_to_f64(h_w1[static_cast<size_t>(j) * kK + p]);
          r1[static_cast<size_t>(r) * ns[1] + j] = acc;
        }
        for (int j = 0; j < ns[2]; ++j) {
          double acc = 0.0;
          for (int p = 0; p < kK; ++p)
            acc += h_to_f64(h_a1[static_cast<size_t>(r) * lda1 + p]) *
                   h_to_f64(h_w2[static_cast<size_t>(j) * kK + p]);
          r2[static_cast<size_t>(r) * ns[2] + j] = host_clamped_relu2(acc, 16.0f);
        }
      }
      std::vector<double> g0d(g0.begin(), g0.end());
      std::vector<double> g1d(g1.size()), g2d(g2.size());
      for (size_t i = 0; i < g1.size(); ++i) g1d[i] = h_to_f64(g1[i]);
      for (size_t i = 0; i < g2.size(); ++i) g2d[i] = h_to_f64(g2[i]);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "m16_split M=%d s0(fp32)", M);
      check_metrics(lbl, compare_f64(r0, g0d), 1e-3, 0.99999);
      std::snprintf(lbl, sizeof(lbl), "m16_split M=%d s1(fp16)", M);
      check_metrics(lbl, compare_f64(r1, g1d), 1e-3, 0.99999);
      std::snprintf(lbl, sizeof(lbl), "m16_split M=%d s2(dual_a+clamp)", M);
      check_metrics(lbl, compare_f64(r2, g2d), 1e-3, 0.9999);
    }

    // 28c. 0-ULP Clamped-ReLU^2 + NaN propagation parity at M=12, 24, 32.
    constexpr int kIdN = 64;
    std::vector<half> h_idw(static_cast<size_t>(kIdN) * kK, f32_to_h(0.0f));
    for (int r = 0; r < kIdN; ++r) h_idw[static_cast<size_t>(r) * kK + r] = f32_to_h(1.0f);
    DevBuf d_idw(sess, h_idw.size() * sizeof(half));
    DevBuf d_idwp(sess, h_idw.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_idw.ptr, h_idw, stream));
    const void* id_srcs[1] = {d_idw.ptr};
    const int32_t id_ns[1] = {kIdN};
    CHECK_OK(onecat_fp16_pack_m8_concat(id_srcs, id_ns, 1, d_idwp.ptr, kK, 16, stream));

    for (int M : {12, 24, 32, 48, 64}) {
      std::vector<half> h_ax(static_cast<size_t>(M) * kK, f32_to_h(0.0f));
      h_ax[3] = u16_to_h(0x7E00u);  // qNaN on row 0
      h_ax[static_cast<size_t>(M - 1) * kK + 7] = u16_to_h(0x7E00u);  // qNaN on last row
      for (int t = 1; t < M - 1; ++t) {
        for (int c = 0; c < kIdN; ++c) {
          h_ax[static_cast<size_t>(t) * kK + c] =
              f32_to_h(-8.0f + 0.4375f * static_cast<float>(c) + 0.125f * static_cast<float>(t));
        }
      }
      std::vector<half> h_ax_n(static_cast<size_t>(M) * kIdN);
      for (int t = 0; t < M; ++t) {
        std::copy(h_ax.begin() + static_cast<size_t>(t) * kK,
                  h_ax.begin() + static_cast<size_t>(t) * kK + kIdN,
                  h_ax_n.begin() + static_cast<size_t>(t) * kIdN);
      }
      DevBuf d_ax(sess, h_ax.size() * sizeof(half));
      DevBuf d_axn(sess, h_ax_n.size() * sizeof(half));
      DevBuf d_cm(sess, h_ax_n.size() * sizeof(half));
      DevBuf d_cw(sess, h_ax_n.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_ax.ptr, h_ax, stream));
      CHECK_OK(copy_h2d(d_axn.ptr, h_ax_n, stream));
      for (float lim : {16.0f, -1.0f}) {
        OnecatGemmFp16M8PackedDesc md{};
        md.a = d_ax.ptr;
        md.w_packed = d_idwp.ptr;
        md.c = d_cm.ptr;
        md.m = M;
        md.n = kIdN;
        md.k = kK;
        md.tile = 16;
        md.warps = 8;
        md.alpha = 1.0f;
        md.clamp_limit = lim;
        CHECK_OK(onecat_gemm_fp16_m8_packed(&md, stream));
        CHECK_OK(onecat_clamped_relu2_fp16(
            d_axn.ptr, d_cw.ptr, static_cast<int64_t>(M) * kIdN,
            (lim > 0.0f) ? lim : 0.0f, stream));
        std::vector<half> gm(h_ax_n.size()), gw(h_ax_n.size());
        CHECK_OK(copy_d2h(gm, d_cm.ptr, stream));
        CHECK_OK(copy_d2h(gw, d_cw.ptr, stream));
        CHECK_COND(std::isnan(h_to_f32(gm[3])) &&
                       std::isnan(h_to_f32(gm[static_cast<size_t>(M - 1) * kIdN + 7])),
                   "m16_packed clamped_relu2 must propagate NaN across waves");
        for (int t = 1; t < M - 1; ++t) {
          for (int c = 0; c < kIdN; ++c) {
            const size_t idx = static_cast<size_t>(t) * kIdN + c;
            CHECK_COND(h_to_u16(gm[idx]) == h_to_u16(gw[idx]),
                       "m16_packed vs wide_res clamped_relu2 must have 0-ULP parity");
          }
        }
      }
    }

    // Guard check: M = 65 must return ONECAT_ERR_INVALID_ARG on single & split.
    OnecatGemmFp16M8PackedDesc bad{};
    bad.a = d_w.ptr;
    bad.w_packed = d_wp16.ptr;
    bad.c = d_w.ptr;
    bad.m = 65;
    bad.n = kN;
    bad.k = kK;
    bad.tile = 16;
    bad.warps = 8;
    bad.alpha = 1.0f;
    CHECK_COND(onecat_gemm_fp16_m8_packed(&bad, stream) == ONECAT_ERR_INVALID_ARG,
               "m16_packed M=65 must return INVALID_ARG");
    void* o1[1] = {d_w.ptr};
    bad.outputs = o1;
    bad.n_list = nlist1;
    bad.num_outs = 1;
    CHECK_COND(onecat_gemm_fp16_m8_packed_split(&bad, stream) ==
                   ONECAT_ERR_INVALID_ARG,
               "m16_packed_split M=65 must return INVALID_ARG");
    std::printf("[PASS] m16_packed M=9..64 single+split+0-ULP Clamped-ReLU^2 & guards\n");
  }
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM 2.0.0 L2 GEMM / MoE / Norm SM70 Test Suite ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA devices available: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf("Device 0: %s (sm_%d%d, %d SMs, %.1f GiB VRAM)\n", info.name,
                info.sm_major, info.sm_minor, info.sm_count,
                static_cast<double>(info.total_vram_bytes) /
                    (1024.0 * 1024.0 * 1024.0));
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  test_fp16_gemm(sess, stream);
  test_nvfp4(sess, stream);
  test_fp8_gemm(sess, stream);
  test_norm_and_activations(sess, stream);
  test_block_reduce_war_stress(sess, stream);
  test_moe_router(sess, stream);
  test_moe_fused(sess, stream);
  test_bf16_linear_and_dense_moe(sess, stream);
  test_int8_qpn8_wmma(sess, stream);
  test_nvfp4_skinny_and_grouped_moe(sess, stream);
  test_dflash_fused_and_hc_prefill_peer(sess, stream, dev_count);
  test_qwen4_and_flashnext_singlepass_moe_m512(sess, stream);
  test_dense_linear_ex_unified(sess, stream);
  test_moe_geglu_and_lora_bgmv(sess, stream);
  test_mini_pd_concurrent_bss_isolation(sess, stream);
  test_qpn4_lm_head_k2560_parity(sess, stream);
  test_lm_head_sampled_topk_ceiling(sess, stream);
  {
    // Verify onecat_hc_stream_mean_fp16 on both vec8 (hc=4, H=2560) & generic (hc=3, H=257).
    std::mt19937 rng(737);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (const auto& cfg : std::vector<std::tuple<int32_t, int32_t, int32_t>>{
             {8, 4, 2560}, {3, 3, 257}}) {
      const int32_t m = std::get<0>(cfg);
      const int32_t hc = std::get<1>(cfg);
      const int32_t h = std::get<2>(cfg);
      std::vector<half> h_in(static_cast<size_t>(m) * hc * h);
      for (auto& v : h_in) v = f32_to_h(dist(rng));
      std::vector<double> ref(static_cast<size_t>(m) * h, 0.0);
      for (int32_t t = 0; t < m; ++t) {
        for (int32_t c = 0; c < h; ++c) {
          double acc = 0.0;
          for (int32_t s = 0; s < hc; ++s) {
            acc += static_cast<double>(h_to_f32(
                h_in[(static_cast<size_t>(t) * hc + s) * h + c]));
          }
          ref[static_cast<size_t>(t) * h + c] = acc / static_cast<double>(hc);
        }
      }
      DevBuf d_in(sess, h_in.size() * 2), d_out(sess, ref.size() * 2);
      CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
      CHECK_OK(onecat_hc_stream_mean_fp16(d_in.ptr, d_out.ptr, m, hc, h, stream));
      std::vector<half> got_h(ref.size());
      CHECK_OK(copy_d2h(got_h, d_out.ptr, stream));
      std::vector<double> got(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) got[i] = static_cast<double>(h_to_f32(got_h[i]));
      check_metrics("hc_stream_mean_fp16", compare_f64(ref, got), 1e-3, 0.999999);
    }

    // 25. QPN8 Full-Vocab Top-K (small n=64 direct + wide n=4096 striped, with FP16 exact re-score)
    for (int32_t n : {64, 4096}) {
      constexpr int32_t m = 7;
      constexpr int32_t k = 2560;
      constexpr int32_t top_k = 16;
      constexpr int32_t vocab_off = 12345;
      std::vector<half> h_x(static_cast<size_t>(m) * k);
      std::vector<half> h_w(static_cast<size_t>(n) * k);
      std::mt19937 rng_tk(20261215u + static_cast<unsigned>(n));
      std::normal_distribution<float> dist_tk(0.0f, 0.25f);
      for (auto& v : h_x) v = f32_to_h(dist_tk(rng_tk));
      for (auto& v : h_w) v = f32_to_h(dist_tk(rng_tk));

      DevBuf d_x(sess, h_x.size() * 2);
      DevBuf d_w(sess, h_w.size() * 2);
      DevBuf d_codes(sess, static_cast<size_t>(n) * k);
      DevBuf d_scales(sess, static_cast<size_t>(k / 128) * n * 2);
      DevBuf d_out_v(sess, static_cast<size_t>(m) * top_k * 4);
      DevBuf d_out_i(sess, static_cast<size_t>(m) * top_k * 4);
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
      const void* srcs[1] = {d_w.ptr};
      int32_t ns[1] = {n};
      CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(
          srcs, ns, 1, d_codes.ptr, d_scales.ptr, k, stream));

      OnecatLmHeadQpnDesc td{};
      td.input = d_x.ptr;
      td.codes = d_codes.ptr;
      td.scales_f16 = d_scales.ptr;
      td.fp16_weight = d_w.ptr;
      td.out_vals = static_cast<float*>(d_out_v.ptr);
      td.out_ids = static_cast<int32_t*>(d_out_i.ptr);
      td.m = m;
      td.n = n;
      td.k = k;
      td.vocab_offset = vocab_off;
      CHECK_OK(onecat_lm_head_int8_qpn8_topk_sm70(&td, top_k, stream));
      std::vector<float> got_v(static_cast<size_t>(m) * top_k);
      std::vector<int32_t> got_i(static_cast<size_t>(m) * top_k);
      CHECK_OK(copy_d2h(got_v, d_out_v.ptr, stream));
      CHECK_OK(copy_d2h(got_i, d_out_i.ptr, stream));

      double max_err = 0.0;
      int id_mismatch = 0;
      for (int32_t r = 0; r < m; ++r) {
        std::vector<std::pair<float, int32_t>> ref_row(n);
        for (int32_t c = 0; c < n; ++c) {
          float acc = 0.0f;
          for (int32_t j = 0; j < k; ++j) {
            acc = fmaf(h_to_f32(h_x[static_cast<size_t>(r) * k + j]),
                       h_to_f32(h_w[static_cast<size_t>(c) * k + j]), acc);
          }
          ref_row[c] = {acc, vocab_off + c};
        }
        std::partial_sort(
            ref_row.begin(), ref_row.begin() + top_k, ref_row.end(),
            [](const auto& a, const auto& b) {
              return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
        for (int32_t p = 0; p < top_k; ++p) {
          if (got_i[static_cast<size_t>(r) * top_k + p] != ref_row[p].second) {
            ++id_mismatch;
          }
          max_err = std::max(
              max_err,
              std::abs(static_cast<double>(got_v[static_cast<size_t>(r) * top_k + p]) -
                       static_cast<double>(ref_row[p].first)));
        }
      }
      if (id_mismatch != 0 || max_err > 1e-3) {
        std::fprintf(stderr,
                     "FAIL lm_head_int8_qpn8_topk_sm70(n=%d): id_mismatch=%d max_err=%.6g\n",
                     n, id_mismatch, max_err);
        ++g_failures;
      } else {
        std::printf("PASS lm_head_int8_qpn8_topk_sm70(n=%d): exact top-16 max_err=%.3e\n",
                    n, max_err);
      }
    }

    // 25b. INT4-QPN4 Coarse + Exact FP16-Certified Top-K (64/rank certified -> exact top-16)
    {
      constexpr int32_t m = 7;
      constexpr int32_t n = 10240;
      constexpr int32_t k = 2560;
      constexpr int32_t top_k = 16;
      constexpr int32_t vocab_off = 62080;
      std::mt19937 rng_q4(20261217u);
      std::normal_distribution<float> dist_q4(0.0f, 0.25f);
      std::vector<half> h_x(static_cast<size_t>(m) * k);
      std::vector<half> h_w(static_cast<size_t>(n) * k);
      for (auto& v : h_x) v = f32_to_h(dist_q4(rng_q4));
      for (auto& v : h_w) v = f32_to_h(dist_q4(rng_q4));
      // Spike 16 well-separated winners per row so QPN4 coarse stage cleanly recalls all 16
      for (int32_t r = 0; r < m; ++r) {
        for (int32_t p = 0; p < top_k; ++p) {
          int32_t col = (r * 37 + p * 613) % n;
          float boost = 0.22f - 0.008f * p;
          for (int32_t j = 0; j < k; ++j) {
            float xj = h_to_f32(h_x[static_cast<size_t>(r) * k + j]);
            h_w[static_cast<size_t>(col) * k + j] =
                f32_to_h(h_to_f32(h_w[static_cast<size_t>(col) * k + j]) + boost * xj);
          }
        }
      }

      DevBuf d_x(sess, h_x.size() * 2);
      DevBuf d_w(sess, h_w.size() * 2);
      DevBuf d_codes(sess, static_cast<size_t>(n) * k / 2);
      DevBuf d_scales(sess, static_cast<size_t>(k / 64) * n * 2);
      DevBuf d_out_v(sess, static_cast<size_t>(m) * top_k * 4);
      DevBuf d_out_i(sess, static_cast<size_t>(m) * top_k * 4);
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
      CHECK_OK(onecat_int4_qpn4_quant_pack_fp16(
          d_w.ptr, d_codes.ptr, d_scales.ptr, n, k, stream));

      OnecatLmHeadQpnDesc td{};
      td.input = d_x.ptr;
      td.codes = d_codes.ptr;
      td.scales_f16 = d_scales.ptr;
      td.fp16_weight = d_w.ptr;
      td.out_vals = static_cast<float*>(d_out_v.ptr);
      td.out_ids = static_cast<int32_t*>(d_out_i.ptr);
      td.m = m;
      td.n = n;
      td.k = k;
      td.vocab_offset = vocab_off;
      CHECK_OK(onecat_lm_head_int4_qpn4_topk_sm70(&td, top_k, stream));
      std::vector<float> got_v(static_cast<size_t>(m) * top_k);
      std::vector<int32_t> got_i(static_cast<size_t>(m) * top_k);
      CHECK_OK(copy_d2h(got_v, d_out_v.ptr, stream));
      CHECK_OK(copy_d2h(got_i, d_out_i.ptr, stream));

      double max_err = 0.0;
      int id_mismatch = 0;
      for (int32_t r = 0; r < m; ++r) {
        std::vector<std::pair<float, int32_t>> ref_row(n);
        for (int32_t c = 0; c < n; ++c) {
          float acc = 0.0f;
          for (int32_t j = 0; j < k; ++j) {
            acc = fmaf(h_to_f32(h_x[static_cast<size_t>(r) * k + j]),
                       h_to_f32(h_w[static_cast<size_t>(c) * k + j]), acc);
          }
          ref_row[c] = {acc, vocab_off + c};
        }
        std::partial_sort(
            ref_row.begin(), ref_row.begin() + top_k, ref_row.end(),
            [](const auto& a, const auto& b) {
              return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
        for (int32_t p = 0; p < top_k; ++p) {
          if (got_i[static_cast<size_t>(r) * top_k + p] != ref_row[p].second) {
            ++id_mismatch;
          }
          max_err = std::max(
              max_err,
              std::abs(static_cast<double>(got_v[static_cast<size_t>(r) * top_k + p]) -
                       static_cast<double>(ref_row[p].first)));
        }
      }
      if (id_mismatch != 0 || max_err > 1e-3) {
        std::fprintf(stderr,
                     "FAIL lm_head_int4_qpn4_topk_sm70(n=%d): id_mismatch=%d max_err=%.6g\n",
                     n, id_mismatch, max_err);
        ++g_failures;
      } else {
        std::printf("PASS lm_head_int4_qpn4_topk_sm70(n=%d): exact top-16 max_err=%.3e\n",
                    n, max_err);
      }
    }

    // 26. Speculative Top-K Pack/Merge + Low-Rank Bilinear CandidateSelector (k=16, r=256)
    {
      constexpr int32_t batch = 2;
      constexpr int32_t steps = 7;
      constexpr int32_t top_k = 16;
      constexpr int32_t rank_dim = 256;
      constexpr int32_t vocab = 256;
      constexpr int32_t tp = 4;
      constexpr int32_t rows_per_rank = vocab / tp;
      constexpr int32_t anchor_stride = steps + 1;
      constexpr int32_t bl_total = batch * steps;
      constexpr int32_t rows_per_b = steps * top_k + 1 + (steps - 1) * top_k;

      std::mt19937 rng_s(20261216u);
      std::normal_distribution<float> nd(0.0f, 0.3f);
      std::uniform_int_distribution<int32_t> id_dist(0, vocab - 1);

      // Test pack + TP4 merge
      std::vector<float> h_rank_v(static_cast<size_t>(tp) * bl_total * top_k);
      std::vector<int32_t> h_rank_i(static_cast<size_t>(tp) * bl_total * top_k);
      for (int32_t r = 0; r < tp; ++r) {
        for (int32_t row = 0; row < bl_total; ++row) {
          for (int32_t j = 0; j < top_k; ++j) {
            size_t idx = (static_cast<size_t>(r) * bl_total + row) * top_k + j;
            h_rank_v[idx] = nd(rng_s) * 5.0f;
            h_rank_i[idx] = r * rows_per_rank + ((row * 7 + j * 3) % rows_per_rank);
          }
        }
      }
      DevBuf d_rv(sess, h_rank_v.size() * 4), d_ri(sess, h_rank_i.size() * 4);
      DevBuf d_pk(sess, h_rank_v.size() * 8);
      DevBuf d_mv(sess, static_cast<size_t>(bl_total) * top_k * 4);
      DevBuf d_mi(sess, static_cast<size_t>(bl_total) * top_k * 4);
      CHECK_OK(copy_h2d(d_rv.ptr, h_rank_v, stream));
      CHECK_OK(copy_h2d(d_ri.ptr, h_rank_i, stream));
      CHECK_OK(onecat_spec_topk_pack_pairs_u64(
          static_cast<const float*>(d_rv.ptr),
          static_cast<const int32_t*>(d_ri.ptr),
          static_cast<uint64_t*>(d_pk.ptr),
          static_cast<int32_t>(h_rank_v.size()), stream));
      CHECK_OK(onecat_spec_topk_merge_packed_u64(
          static_cast<const uint64_t*>(d_pk.ptr),
          static_cast<float*>(d_mv.ptr), static_cast<int32_t*>(d_mi.ptr),
          tp, bl_total, top_k, stream));
      std::vector<float> merged_v(static_cast<size_t>(bl_total) * top_k);
      std::vector<int32_t> merged_i(static_cast<size_t>(bl_total) * top_k);
      CHECK_OK(copy_d2h(merged_v, d_mv.ptr, stream));
      CHECK_OK(copy_d2h(merged_i, d_mi.ptr, stream));

      int merge_err = 0;
      for (int32_t row = 0; row < bl_total; ++row) {
        std::vector<std::pair<float, int32_t>> all_p;
        for (int32_t r = 0; r < tp; ++r) {
          for (int32_t j = 0; j < top_k; ++j) {
            size_t idx = (static_cast<size_t>(r) * bl_total + row) * top_k + j;
            all_p.push_back({h_rank_v[idx], h_rank_i[idx]});
          }
        }
        std::partial_sort(
            all_p.begin(), all_p.begin() + top_k, all_p.end(),
            [](const auto& a, const auto& b) {
              return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
        for (int32_t j = 0; j < top_k; ++j) {
          if (merged_i[row * top_k + j] != all_p[j].second ||
              merged_v[row * top_k + j] != all_p[j].first) {
            ++merge_err;
          }
        }
      }
      if (merge_err != 0) {
        std::fprintf(stderr, "FAIL spec_topk_merge_packed_u64: err=%d\n", merge_err);
        ++g_failures;
      } else {
        std::printf("PASS spec_topk_merge_packed_u64: exact TP4 top-16 merge\n");
      }

      // Test sharded lookup + score_edges + greedy walk vs exact CPU FP32 reference
      std::vector<half> h_pred(static_cast<size_t>(vocab) * rank_dim);
      std::vector<half> h_succ(static_cast<size_t>(vocab) * rank_dim);
      std::vector<half> h_hproj(static_cast<size_t>(bl_total) * rank_dim);
      for (auto& v : h_pred) v = f32_to_h(nd(rng_s));
      for (auto& v : h_succ) v = f32_to_h(nd(rng_s));
      for (auto& v : h_hproj) v = f32_to_h(nd(rng_s));
      std::vector<int32_t> h_anchors(batch * anchor_stride, 0);
      for (int32_t b = 0; b < batch; ++b) h_anchors[b * anchor_stride] = id_dist(rng_s);

      // Sum sharded lookups across 4 virtual ranks on host to verify exact parity
      DevBuf d_hproj(sess, h_hproj.size() * 2);
      DevBuf d_anchors(sess, h_anchors.size() * 4);
      DevBuf d_pred_full(sess, h_pred.size() * 2);
      DevBuf d_succ_full(sess, h_succ.size() * 2);
      DevBuf d_lkp_part(sess, static_cast<size_t>(batch) * rows_per_b * rank_dim * 2);
      DevBuf d_lkp_sum(sess, static_cast<size_t>(batch) * rows_per_b * rank_dim * 2);
      DevBuf d_scores_sh(sess, static_cast<size_t>(bl_total) * top_k * top_k * 4);
      DevBuf d_scores_un(sess, static_cast<size_t>(bl_total) * top_k * top_k * 4);
      DevBuf d_draft_sh(sess, static_cast<size_t>(bl_total) * 4);
      DevBuf d_draft_un(sess, static_cast<size_t>(bl_total) * 4);
      CHECK_OK(copy_h2d(d_hproj.ptr, h_hproj, stream));
      CHECK_OK(copy_h2d(d_anchors.ptr, h_anchors, stream));
      CHECK_OK(copy_h2d(d_pred_full.ptr, h_pred, stream));
      CHECK_OK(copy_h2d(d_succ_full.ptr, h_succ, stream));

      std::vector<float> lkp_acc(static_cast<size_t>(batch) * rows_per_b * rank_dim, 0.0f);
      for (int32_t r = 0; r < tp; ++r) {
        size_t shard_off = static_cast<size_t>(r) * rows_per_rank * rank_dim * 2;
        OnecatSpecSelectorDesc ld{};
        ld.pred_table = static_cast<const char*>(d_pred_full.ptr) + shard_off;
        ld.succ_table = static_cast<const char*>(d_succ_full.ptr) + shard_off;
        ld.candidate_ids = static_cast<const int32_t*>(d_mi.ptr);
        ld.anchor_ids = static_cast<const int32_t*>(d_anchors.ptr);
        ld.out_lookup = d_lkp_part.ptr;
        ld.batch_size = batch;
        ld.steps = steps;
        ld.top_k = top_k;
        ld.rank_dim = rank_dim;
        ld.vocab_size = vocab;
        ld.vocab_start = r * rows_per_rank;
        ld.rows_per_rank = rows_per_rank;
        ld.anchor_stride = anchor_stride;
        CHECK_OK(onecat_spec_selector_lookup_sharded(&ld, stream));
        std::vector<half> part_h(lkp_acc.size());
        CHECK_OK(copy_d2h(part_h, d_lkp_part.ptr, stream));
        for (size_t i = 0; i < lkp_acc.size(); ++i) lkp_acc[i] += h_to_f32(part_h[i]);
      }
      std::vector<half> lkp_sum_h(lkp_acc.size());
      for (size_t i = 0; i < lkp_acc.size(); ++i) lkp_sum_h[i] = f32_to_h(lkp_acc[i]);
      CHECK_OK(copy_h2d(d_lkp_sum.ptr, lkp_sum_h, stream));

      OnecatSpecSelectorDesc sd{};
      sd.hidden_proj = d_hproj.ptr;
      sd.unary_logits = static_cast<const float*>(d_mv.ptr);
      sd.lookup_reduced = d_lkp_sum.ptr;
      sd.candidate_ids = static_cast<const int32_t*>(d_mi.ptr);
      sd.anchor_ids = static_cast<const int32_t*>(d_anchors.ptr);
      sd.out_scores = static_cast<float*>(d_scores_sh.ptr);
      sd.out_draft_ids = static_cast<int32_t*>(d_draft_sh.ptr);
      sd.batch_size = batch;
      sd.steps = steps;
      sd.top_k = top_k;
      sd.rank_dim = rank_dim;
      sd.vocab_size = vocab;
      sd.anchor_stride = anchor_stride;
      CHECK_OK(onecat_spec_selector_score_and_walk_greedy(&sd, stream));

      OnecatSpecSelectorDesc ud = sd;
      ud.lookup_reduced = nullptr;
      ud.pred_table = d_pred_full.ptr;
      ud.succ_table = d_succ_full.ptr;
      ud.out_scores = static_cast<float*>(d_scores_un.ptr);
      ud.out_draft_ids = static_cast<int32_t*>(d_draft_un.ptr);
      CHECK_OK(onecat_spec_selector_score_and_walk_greedy(&ud, stream));

      std::vector<float> got_sc_sh(static_cast<size_t>(bl_total) * top_k * top_k);
      std::vector<float> got_sc_un(got_sc_sh.size());
      std::vector<int32_t> got_dr_sh(bl_total), got_dr_un(bl_total);
      CHECK_OK(copy_d2h(got_sc_sh, d_scores_sh.ptr, stream));
      CHECK_OK(copy_d2h(got_sc_un, d_scores_un.ptr, stream));
      CHECK_OK(copy_d2h(got_dr_sh, d_draft_sh.ptr, stream));
      CHECK_OK(copy_d2h(got_dr_un, d_draft_un.ptr, stream));

      std::vector<double> ref_sc(got_sc_sh.size(), 0.0);
      std::vector<int32_t> ref_dr(bl_total, 0);
      for (int32_t b = 0; b < batch; ++b) {
        int32_t prev = 0;
        for (int32_t l = 0; l < steps; ++l) {
          int32_t bl = b * steps + l;
          for (int32_t p = 0; p < top_k; ++p) {
            int32_t pid = (l == 0) ? h_anchors[b * anchor_stride]
                                   : merged_i[(bl - 1) * top_k + p];
            for (int32_t c = 0; c < top_k; ++c) {
              int32_t cid = merged_i[bl * top_k + c];
              float dot = 0.0f;
              for (int32_t r = 0; r < rank_dim; ++r) {
                float ph = h_to_f32(f32_to_h(
                    h_to_f32(h_pred[static_cast<size_t>(pid) * rank_dim + r]) *
                    h_to_f32(h_hproj[static_cast<size_t>(bl) * rank_dim + r])));
                dot = fmaf(ph, h_to_f32(h_succ[static_cast<size_t>(cid) * rank_dim + r]), dot);
              }
              ref_sc[(static_cast<size_t>(bl) * top_k + p) * top_k + c] =
                  static_cast<double>(merged_v[bl * top_k + c]) +
                  static_cast<double>(h_to_f32(f32_to_h(dot)));
            }
          }
          int32_t best_c = 0;
          double best_v = -1e30;
          for (int32_t c = 0; c < top_k; ++c) {
            double v = ref_sc[(static_cast<size_t>(bl) * top_k + prev) * top_k + c];
            if (v > best_v) {
              best_v = v;
              best_c = c;
            }
          }
          ref_dr[bl] = merged_i[bl * top_k + best_c];
          prev = best_c;
        }
      }
      std::vector<double> got_sh_d(got_sc_sh.begin(), got_sc_sh.end());
      std::vector<double> got_un_d(got_sc_un.begin(), got_sc_un.end());
      check_metrics("spec_selector_scores(sharded)", compare_f64(ref_sc, got_sh_d), 2e-2, 0.99999);
      check_metrics("spec_selector_scores(unsharded)", compare_f64(ref_sc, got_un_d), 2e-2, 0.99999);
      if (got_dr_sh != ref_dr || got_dr_un != ref_dr) {
        std::fprintf(stderr, "FAIL spec_selector_walk_greedy: draft ID mismatch\n");
        ++g_failures;
      } else {
        std::printf("PASS spec_selector_walk_greedy: exact sharded & unsharded path\n");
      }
    }
  }

  test_int4_qpn4_lm_head_last_tile_certify(sess, stream);
  test_moe_mxfp4_qpn_latent(sess, stream);
  test_fp16_m16_packed(sess, stream);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  test_hc_1hop_tp4_row_invariance(dev_count);
  test_hc_1hop_tp4_h2560_parity_and_invariance(dev_count);

  if (g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL L2 GEMM / MoE / NORM TESTS PASSED ===\n");
  return 0;
}
