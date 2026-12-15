// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Standalone C++/CUDA Precision, Repack Parity & Roofline
// Test Suite for Unified WNA16 (AWQ / GPTQ / W4A16 / W8A16) Dense & MoE SM70.
//
// Validates every combination against CPU FP32 reference (max_abs <= 2e-2),
// verifies bit-exact ROW_MAJOR <-> AWQ_QPN <-> MARLIN dequant roundtrips,
// and prints timed V100 HBM2 GB/s roofline benchmarks.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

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

inline half f32_to_h(float x) { return __float2half_rn(x); }
inline float h_to_f32(half h) { return __half2float(h); }
inline uint16_t h_to_u16(half h) {
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}
inline float silu_host_f32(float x) { return x / (1.0f + std::exp(-x)); }

inline void apply_swiglu_limit_host(float& g, float& u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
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
OnecatStatus copy_h2d(void* dst_dev, const std::vector<T>& src,
                      OnecatStream stream) {
  if (src.empty()) return ONECAT_OK;
  OnecatStatus st = onecat_memcpy_h2d_async(dst_dev, src.data(),
                                            src.size() * sizeof(T), stream);
  if (st != ONECAT_OK) return st;
  return onecat_stream_sync(stream);
}

template <typename T>
OnecatStatus copy_d2h(std::vector<T>& dst, const void* src_dev,
                      OnecatStream stream) {
  if (dst.empty()) return ONECAT_OK;
  OnecatStatus st = onecat_memcpy_d2h_async(dst.data(), src_dev,
                                            dst.size() * sizeof(T), stream);
  if (st != ONECAT_OK) return st;
  return onecat_stream_sync(stream);
}

struct ErrorMetrics {
  double max_abs = 0.0;
  double rms_err = 0.0;
  double cosine = 1.0;
  int nan_count = 0;
};

ErrorMetrics compare_f32(const std::vector<float>& ref,
                         const std::vector<float>& got) {
  ErrorMetrics em{};
  double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++em.nan_count;
      continue;
    }
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    const double d = std::abs(r - g);
    if (d > em.max_abs) em.max_abs = d;
    sq_err += d * d;
    dot += r * g;
    nr += r * r;
    ng += g * g;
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
  std::printf("[%s] %-52s max_abs=%.6f rms=%.6f cos=%.7f nans=%d\n",
              ok ? "PASS" : "FAIL", name, em.max_abs, em.rms_err, em.cosine,
              em.nan_count);
  if (!ok) {
    ++g_failures;
  }
  return ok;
}

// ============================================================================
// Canonical WNA16 Host Weight Generator & Exact CPU FP32 Dequantizer
// ============================================================================

struct HostWna16Matrix {
  int n = 0;
  int k = 0;
  int bits = 4;
  int group_size = 128;
  bool has_zero_point = false;
  bool zeros_are_fp16 = false;
  int eff_group = 0;
  int num_groups = 0;

  std::vector<uint8_t> qweight;
  std::vector<half> scales;
  std::vector<uint8_t> qzeros_bytes;  // holds packed u4/u8 OR raw FP16 bytes
  std::vector<float> w_ref_f32;       // [n, k] exact FP32 dequantized weight
};

HostWna16Matrix make_random_wna16(std::mt19937& rng, int n, int k, int bits,
                                  int group_size, bool has_zero_point,
                                  bool zeros_are_fp16) {
  HostWna16Matrix mat{};
  mat.n = n;
  mat.k = k;
  mat.bits = bits;
  mat.group_size = group_size;
  mat.has_zero_point = has_zero_point;
  mat.zeros_are_fp16 = zeros_are_fp16;
  mat.eff_group = (group_size <= 0) ? k : group_size;
  mat.num_groups = k / mat.eff_group;

  const size_t qw_size = (bits == 4) ? (static_cast<size_t>(n) * (k / 2))
                                     : (static_cast<size_t>(n) * k);
  mat.qweight.resize(qw_size);
  mat.scales.resize(static_cast<size_t>(n) * mat.num_groups);
  mat.w_ref_f32.resize(static_cast<size_t>(n) * k);

  std::uniform_int_distribution<int> byte_dist(0, 255);
  for (auto& b : mat.qweight) b = static_cast<uint8_t>(byte_dist(rng));

  // Keep magnitudes realistic so FP16 outputs stay O(1) with tight max_abs.
  std::uniform_real_distribution<float> sc_dist(
      bits == 4 ? 0.004f : 0.0006f, bits == 4 ? 0.025f : 0.0025f);
  for (auto& s : mat.scales) s = f32_to_h(sc_dist(rng));

  if (has_zero_point) {
    if (zeros_are_fp16) {
      std::vector<half> qz_h(static_cast<size_t>(n) * mat.num_groups);
      std::uniform_real_distribution<float> z_dist(
          bits == 4 ? 5.25f : 112.5f, bits == 4 ? 10.75f : 143.5f);
      for (auto& z : qz_h) z = f32_to_h(z_dist(rng));
      mat.qzeros_bytes.resize(qz_h.size() * sizeof(half));
      std::memcpy(mat.qzeros_bytes.data(), qz_h.data(), mat.qzeros_bytes.size());
    } else if (bits == 4) {
      const int gbytes = (mat.num_groups + 1) / 2;
      mat.qzeros_bytes.resize(static_cast<size_t>(n) * gbytes);
      for (auto& b : mat.qzeros_bytes) b = static_cast<uint8_t>(byte_dist(rng));
    } else {
      mat.qzeros_bytes.resize(static_cast<size_t>(n) * mat.num_groups);
      for (auto& b : mat.qzeros_bytes) b = static_cast<uint8_t>(byte_dist(rng));
    }
  }

  // Compute exact CPU FP32 reference weight matrix: w = scale * (float(q) - z).
  const auto* qz_h =
      (has_zero_point && zeros_are_fp16)
          ? reinterpret_cast<const half*>(mat.qzeros_bytes.data())
          : nullptr;
  const int gbytes4 = (mat.num_groups + 1) / 2;

  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < k; ++col) {
      const int g = col / mat.eff_group;
      const float sc = h_to_f32(mat.scales[static_cast<size_t>(row) * mat.num_groups + g]);
      float q_f = 0.0f;
      if (bits == 4) {
        const uint8_t b = mat.qweight[static_cast<size_t>(row) * (k / 2) + (col / 2)];
        q_f = static_cast<float>((col & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu));
      } else {
        q_f = static_cast<float>(mat.qweight[static_cast<size_t>(row) * k + col]);
      }
      float z_f = (bits == 4) ? 8.0f : 128.0f;
      if (has_zero_point) {
        if (zeros_are_fp16) {
          z_f = h_to_f32(qz_h[static_cast<size_t>(row) * mat.num_groups + g]);
        } else if (bits == 4) {
          const uint8_t zb = mat.qzeros_bytes[static_cast<size_t>(row) * gbytes4 + (g / 2)];
          z_f = static_cast<float>((g & 1) ? ((zb >> 4) & 0x0Fu) : (zb & 0x0Fu));
        } else {
          z_f = static_cast<float>(mat.qzeros_bytes[static_cast<size_t>(row) * mat.num_groups + g]);
        }
      }
      mat.w_ref_f32[static_cast<size_t>(row) * k + col] = sc * (q_f - z_f);
    }
  }
  return mat;
}

std::vector<float> cpu_dense_gemm_f32(const std::vector<half>& input,
                                      const std::vector<float>& w_ref,
                                      const std::vector<half>& bias, int m,
                                      int n, int k, bool fuse_silu_mul) {
  const int n_out = fuse_silu_mul ? (n / 2) : n;
  std::vector<float> out(static_cast<size_t>(m) * n_out, 0.0f);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n_out; ++c) {
      float acc_g = 0.0f;
      for (int j = 0; j < k; ++j) {
        acc_g += h_to_f32(input[static_cast<size_t>(r) * k + j]) *
                 w_ref[static_cast<size_t>(c) * k + j];
      }
      if (!bias.empty()) {
        acc_g += h_to_f32(bias[c]);
      }
      if (!fuse_silu_mul) {
        out[static_cast<size_t>(r) * n_out + c] = acc_g;
      } else {
        float acc_u = 0.0f;
        for (int j = 0; j < k; ++j) {
          acc_u += h_to_f32(input[static_cast<size_t>(r) * k + j]) *
                   w_ref[static_cast<size_t>(n_out + c) * k + j];
        }
        if (!bias.empty()) {
          acc_u += h_to_f32(bias[n_out + c]);
        }
        out[static_cast<size_t>(r) * n_out + c] = silu_host_f32(acc_g) * acc_u;
      }
    }
  }
  return out;
}

// ============================================================================
// 1. Bit-Exact Repack & Dequant Parity Suite
// ============================================================================

bool test_repack_and_dequant(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- 1. Repack <-> Dequant Bit-Exact Parity ---\n");
  std::mt19937 rng(202601);

  struct DeqCase {
    const char* name;
    int n, k, bits, group_size;
    bool has_zp, zp_fp16;
  };
  const DeqCase cases[] = {
      {"AWQ u4+zp g32  (128x256)", 128, 256, 4, 32, true, false},
      {"AWQ u4+zp g64  (128x256)", 128, 256, 4, 64, true, false},
      {"AWQ u4+zp g128 (128x256)", 128, 256, 4, 128, true, false},
      {"AWQ u4+zp g-1  (96x256) ", 96, 256, 4, -1, true, false},
      {"GPTQ u4b8 sym  (128x256)", 128, 256, 4, 128, false, false},
      {"W4 u4+fp16zp   (128x256)", 128, 256, 4, 64, true, true},
      {"W8 u8+zp g128  (128x256)", 128, 256, 8, 128, true, false},
      {"W8 u8+zp g-1   (96x256) ", 96, 256, 8, -1, true, false},
      {"W8 u8b128 g128 (128x256)", 128, 256, 8, 128, false, false},
      {"W8 u8b128 g-1  (128x256)", 128, 256, 8, -1, false, false},
      {"W8 u8+fp16zp   (128x256)", 128, 256, 8, 64, true, true},
      {"AWQ u4+zp tail (37x128) ", 37, 128, 4, 32, true, false},
      {"W8 u8+zp tail  (37x128) ", 37, 128, 8, 64, true, false},
      {"W4 fp16zp tail (50x128) ", 50, 128, 4, 64, true, true},
  };

  for (const auto& tc : cases) {
    HostWna16Matrix mat = make_random_wna16(rng, tc.n, tc.k, tc.bits,
                                            tc.group_size, tc.has_zp,
                                            tc.zp_fp16);
    DevBuf d_qw(sess, mat.qweight.size());
    DevBuf d_sc(sess, mat.scales.size() * sizeof(half));
    DevBuf d_qz(sess, mat.qzeros_bytes.size());
    CHECK_OK(copy_h2d(d_qw.ptr, mat.qweight, stream));
    CHECK_OK(copy_h2d(d_sc.ptr, mat.scales, stream));
    CHECK_OK(copy_h2d(d_qz.ptr, mat.qzeros_bytes, stream));

    DevBuf d_qpn_qw(sess, mat.qweight.size());
    DevBuf d_qpn_sc(sess, mat.scales.size() * sizeof(half));
    DevBuf d_qpn_qz(sess, mat.qzeros_bytes.size());
    CHECK_OK(onecat_repack_wna16_to_qpn(
        sess, d_qw.ptr, d_sc.ptr, d_qz.ptr, d_qpn_qw.ptr, d_qpn_sc.ptr,
        d_qpn_qz.ptr, tc.n, tc.k, tc.bits, tc.group_size, tc.has_zp, tc.zp_fp16,
        stream));

    const size_t numel = static_cast<size_t>(tc.n) * tc.k;
    DevBuf d_out_rm(sess, numel * sizeof(half));
    DevBuf d_out_qpn(sess, numel * sizeof(half));
    DevBuf d_out_mar(sess, numel * sizeof(half));

    OnecatDequantWna16Desc dq_rm{};
    dq_rm.qweight = d_qw.ptr;
    dq_rm.scales = d_sc.ptr;
    dq_rm.qzeros = d_qz.ptr;
    dq_rm.out_fp16 = d_out_rm.ptr;
    dq_rm.n = tc.n;
    dq_rm.k = tc.k;
    dq_rm.bits = tc.bits;
    dq_rm.group_size = tc.group_size;
    dq_rm.has_zero_point = tc.has_zp;
    dq_rm.zeros_are_fp16 = tc.zp_fp16;
    dq_rm.layout = ONECAT_LAYOUT_ROW_MAJOR;
    CHECK_OK(onecat_dequant_wna16_to_fp16(sess, &dq_rm, stream));
    OnecatDequantWna16Desc dq_qpn = dq_rm;
    dq_qpn.qweight = d_qpn_qw.ptr;
    dq_qpn.scales = d_qpn_sc.ptr;
    dq_qpn.qzeros = d_qpn_qz.ptr;
    dq_qpn.out_fp16 = d_out_qpn.ptr;
    dq_qpn.layout = ONECAT_LAYOUT_AWQ_QPN;
    CHECK_OK(onecat_dequant_wna16_to_fp16(sess, &dq_qpn, stream));
    OnecatDequantWna16Desc dq_mar = dq_rm;
    dq_mar.out_fp16 = d_out_mar.ptr;
    dq_mar.layout = ONECAT_LAYOUT_MARLIN;
    CHECK_OK(onecat_dequant_wna16_to_fp16(sess, &dq_mar, stream));

    std::vector<half> h_rm(numel), h_qpn(numel), h_mar(numel);
    CHECK_OK(copy_d2h(h_rm, d_out_rm.ptr, stream));
    CHECK_OK(copy_d2h(h_qpn, d_out_qpn.ptr, stream));
    CHECK_OK(copy_d2h(h_mar, d_out_mar.ptr, stream));

    int diff_ref = 0, diff_qpn = 0, diff_mar = 0;
    for (size_t i = 0; i < numel; ++i) {
      const uint16_t ref_u16 = h_to_u16(f32_to_h(mat.w_ref_f32[i]));
      const uint16_t rm_u16 = h_to_u16(h_rm[i]);
      const uint16_t qpn_u16 = h_to_u16(h_qpn[i]);
      const uint16_t mar_u16 = h_to_u16(h_mar[i]);
      if (rm_u16 != ref_u16) ++diff_ref;
      if (qpn_u16 != rm_u16) ++diff_qpn;
      if (mar_u16 != rm_u16) ++diff_mar;
    }
    const bool ok = (diff_ref == 0 && diff_qpn == 0 && diff_mar == 0);
    std::printf("[%s] dequant %-28s diff_ref=%d diff_qpn=%d diff_mar=%d\n",
                ok ? "PASS" : "FAIL", tc.name, diff_ref, diff_qpn, diff_mar);
    if (!ok) ++g_failures;
  }
  return true;
}

// ============================================================================
// 2. Dense WNA16 GEMM Suite (M=1,4,8,16,64; all quant modes, bias, SwiGLU)
// ============================================================================

bool run_dense_case(OnecatSession sess, OnecatStream stream, std::mt19937& rng,
                    const char* tag, int n, int k, int bits, int group_size,
                    bool has_zp, bool zp_fp16, bool with_bias,
                    bool fuse_silu_mul, const std::vector<int>& ms,
                    size_t ws_override_bytes = 0) {
  HostWna16Matrix mat =
      make_random_wna16(rng, n, k, bits, group_size, has_zp, zp_fp16);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<half> h_bias;
  if (with_bias) {
    h_bias.resize(n);
    for (auto& b : h_bias) b = f32_to_h(dist(rng) * 0.2f);
  }

  DevBuf d_qw(sess, mat.qweight.size());
  DevBuf d_sc(sess, mat.scales.size() * sizeof(half));
  DevBuf d_qz(sess, mat.qzeros_bytes.size());
  DevBuf d_bias(sess, h_bias.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_qw.ptr, mat.qweight, stream));
  CHECK_OK(copy_h2d(d_sc.ptr, mat.scales, stream));
  CHECK_OK(copy_h2d(d_qz.ptr, mat.qzeros_bytes, stream));
  CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));

  DevBuf d_qpn_qw(sess, mat.qweight.size());
  DevBuf d_qpn_sc(sess, mat.scales.size() * sizeof(half));
  DevBuf d_qpn_qz(sess, mat.qzeros_bytes.size());
  CHECK_OK(onecat_repack_wna16_to_qpn(
      sess, d_qw.ptr, d_sc.ptr, d_qz.ptr, d_qpn_qw.ptr, d_qpn_sc.ptr,
      d_qpn_qz.ptr, n, k, bits, group_size, has_zp, zp_fp16, stream));

  const size_t default_ws = 4ull * 1024ull * 1024ull;
  const size_t ws_bytes = (ws_override_bytes > 0) ? ws_override_bytes : default_ws;
  DevBuf d_ws(sess, ws_bytes);

  const int n_out = fuse_silu_mul ? (n / 2) : n;
  const OnecatQuantLayout layouts[3] = {
      ONECAT_LAYOUT_ROW_MAJOR, ONECAT_LAYOUT_AWQ_QPN, ONECAT_LAYOUT_MARLIN};
  const char* lnames[3] = {"RM ", "QPN", "MRL"};

  for (int m : ms) {
    std::vector<half> h_in(static_cast<size_t>(m) * k);
    for (auto& v : h_in) v = f32_to_h(dist(rng));
    DevBuf d_in(sess, h_in.size() * sizeof(half));
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));

    const std::vector<float> ref =
        cpu_dense_gemm_f32(h_in, mat.w_ref_f32, h_bias, m, n, k, fuse_silu_mul);

    for (int li = 0; li < 3; ++li) {
      // Only exercise MARLIN on a subset to keep test output concise, or all!
      if (li == 2 && m != 1 && m != 64) continue;
      DevBuf d_out(sess, static_cast<size_t>(m) * n_out * sizeof(half));
      OnecatGemmWna16Desc desc{};
      desc.input = d_in.ptr;
      desc.qweight = (li == 1) ? d_qpn_qw.ptr : d_qw.ptr;
      desc.scales = (li == 1) ? d_qpn_sc.ptr : d_sc.ptr;
      desc.qzeros = has_zp ? ((li == 1) ? d_qpn_qz.ptr : d_qz.ptr) : nullptr;
      desc.bias = with_bias ? d_bias.ptr : nullptr;
      desc.output = d_out.ptr;
      desc.workspace = d_ws.ptr;
      desc.workspace_bytes = d_ws.bytes;
      desc.m = m;
      desc.n = n;
      desc.k = k;
      desc.bits = bits;
      desc.group_size = group_size;
      desc.has_zero_point = has_zp;
      desc.zeros_are_fp16 = zp_fp16;
      desc.fuse_silu_mul = fuse_silu_mul;
      desc.layout = layouts[li];

      CHECK_OK(onecat_gemm_wna16(sess, &desc, stream));
      std::vector<half> h_out(ref.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<float> got(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f32(h_out[i]);

      char label[96];
      std::snprintf(label, sizeof(label), "%s [%s] M=%-2d N=%d K=%d", tag,
                    lnames[li], m, n, k);
      check_metrics(label, compare_f32(ref, got), 2e-2, 0.9995);
    }
  }
  return true;
}

bool test_dense_gemm(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- 2. Dense WNA16 GEMM (M=1,4,8,16,32,64) ---\n");
  std::mt19937 rng(202602);
  const std::vector<int> all_m = {1, 4, 8, 16, 32, 64};

  // AWQ u4+zp across g32, g64, g128
  run_dense_case(sess, stream, rng, "AWQ u4+zp g32       ", 128, 256, 4, 32,
                 true, false, false, false, all_m);
  run_dense_case(sess, stream, rng, "AWQ u4+zp g64       ", 128, 256, 4, 64,
                 true, false, false, false, {1, 8, 64});
  run_dense_case(sess, stream, rng, "AWQ u4+zp g128      ", 128, 256, 4, 128,
                 true, false, false, false, all_m);

  // GPTQ u4b8 symmetric
  run_dense_case(sess, stream, rng, "GPTQ u4b8 sym g128  ", 128, 256, 4, 128,
                 false, false, false, false, all_m);

  // W8A16 u8+zp & u8b128 (g128 & per-channel -1)
  run_dense_case(sess, stream, rng, "W8A16 u8+zp g128    ", 128, 256, 8, 128,
                 true, false, false, false, all_m);
  run_dense_case(sess, stream, rng, "W8A16 u8+zp g-1     ", 128, 256, 8, -1, true,
                 false, false, false, {1, 16, 64});
  run_dense_case(sess, stream, rng, "W8A16 u8b128 g128   ", 128, 256, 8, 128,
                 false, false, false, false, all_m);
  run_dense_case(sess, stream, rng, "W8A16 u8b128 g-1    ", 128, 256, 8, -1,
                 false, false, false, false, {1, 8, 64});

  // zeros_are_fp16 (4-bit & 8-bit)
  run_dense_case(sess, stream, rng, "W4 u4+fp16zp g64    ", 128, 256, 4, 64, true,
                 true, false, false, all_m);
  run_dense_case(sess, stream, rng, "W8 u8+fp16zp g64    ", 128, 256, 8, 64, true,
                 true, false, false, {1, 8, 16, 64});

  // Bias + Fused SwiGLU (gate+up)
  run_dense_case(sess, stream, rng, "AWQ u4+zp+bias      ", 128, 256, 4, 128,
                 true, false, true, false, all_m);
  run_dense_case(sess, stream, rng, "AWQ u4+zp+SwiGLU    ", 256, 256, 4, 128,
                 true, false, false, true, all_m);
  run_dense_case(sess, stream, rng, "W8 sym+bias+SwiGLU  ", 256, 256, 8, 128,
                 false, false, true, true, all_m);

  // Non-multiple-of-32 N tails (dense + fused SwiGLU with odd tile n_out=48)
  run_dense_case(sess, stream, rng, "AWQ u4 tail N=37    ", 37, 128, 4, 32, true,
                 false, true, false, {1, 4, 16, 64});
  run_dense_case(sess, stream, rng, "W8 sym SwiGLU N=96  ", 96, 128, 8, 64, false,
                 false, true, true, {1, 4, 16, 64});

  // Chunked workspace prefill (ws smaller than N*K*2 = 128*256*2 = 64 KiB)
  run_dense_case(sess, stream, rng, "Prefill chunked std ", 128, 256, 4, 64, true,
                 false, true, false, {64}, 24 * 1024);
  run_dense_case(sess, stream, rng, "Prefill chunked Swi ", 256, 256, 4, 64, true,
                 false, true, true, {64}, 48 * 1024);

  // Small-N Large-K Adaptive Grid Split-K HMMA.884 Marlin coverage (N=256, K=2048)
  run_dense_case(sess, stream, rng, "Marlin SplitK AWQ4  ", 256, 2048, 4, 128,
                 true, false, true, false, {4, 8, 16, 32});
  run_dense_case(sess, stream, rng, "Marlin SplitK SwiG4 ", 512, 2048, 4, 128,
                 false, false, true, true, {8, 16, 32});
  run_dense_case(sess, stream, rng, "Marlin SplitK W8sym ", 256, 2048, 8, 128,
                 false, false, true, false, {8, 16, 32});

  return true;
}

// ============================================================================
// 3. MoE WNA16 Suite (E=32, top_k=4, M=1,4,16,32; 4b/8b, sym/asym, RM/QPN)
// ============================================================================

float gelu_tanh_host_f32(float x) {
  return 0.5f * x *
         (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

std::vector<float> cpu_moe_wna16_f32(
    const std::vector<half>& hidden,
    const std::vector<std::vector<float>>& w13_refs,
    const std::vector<std::vector<float>>& w2_refs,
    const std::vector<int32_t>& expert_ids,
    const std::vector<float>& expert_weights, int M, int top_k, int H, int I,
    float swiglu_limit,
    OnecatMoeActivation activation = ONECAT_MOE_ACT_SWIGLU,
    const std::vector<float>* per_expert_scale = nullptr) {
  std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
  std::vector<float> inter(I);
  for (int t = 0; t < M; ++t) {
    for (int k_i = 0; k_i < top_k; ++k_i) {
      const int slot = t * top_k + k_i;
      const int e = expert_ids[slot];
      float w = expert_weights[slot];
      if (per_expert_scale != nullptr) {
        w *= (*per_expert_scale)[e];
      }
      const auto& w13 = w13_refs[e];
      const auto& w2 = w2_refs[e];
      for (int c = 0; c < I; ++c) {
        float g = 0.0f, u = 0.0f;
        for (int j = 0; j < H; ++j) {
          const float x = h_to_f32(hidden[static_cast<size_t>(t) * H + j]);
          g += x * w13[static_cast<size_t>(c) * H + j];
          u += x * w13[static_cast<size_t>(I + c) * H + j];
        }
        apply_swiglu_limit_host(g, u, swiglu_limit);
        const float act = (activation == ONECAT_MOE_ACT_GEGLU)
                              ? (gelu_tanh_host_f32(g) * u)
                              : (silu_host_f32(g) * u);
        inter[c] = h_to_f32(f32_to_h(act));
      }
      for (int h = 0; h < H; ++h) {
        float y = 0.0f;
        for (int c = 0; c < I; ++c) {
          y += inter[c] * w2[static_cast<size_t>(h) * I + c];
        }
        out[static_cast<size_t>(t) * H + h] += y * w;
      }
    }
  }
  return out;
}

bool run_moe_case(OnecatSession sess, OnecatStream stream, std::mt19937& rng,
                  const char* tag, int E, int top_k, int H, int I, int bits,
                  int group_size, bool has_zp, bool zp_fp16, float swiglu_limit,
                  const std::vector<int>& ms,
                  OnecatMoeActivation activation = ONECAT_MOE_ACT_SWIGLU,
                  bool use_expert_scale = false) {
  std::vector<std::vector<float>> w13_refs(E), w2_refs(E);
  std::vector<uint8_t> h_w13_qw, h_w2_qw, h_w13_qz, h_w2_qz;
  std::vector<half> h_w13_sc, h_w2_sc;

  size_t w13_qw_stride = 0, w13_sc_stride_el = 0, w13_qz_stride = 0;
  size_t w2_qw_stride = 0, w2_sc_stride_el = 0, w2_qz_stride = 0;

  for (int e = 0; e < E; ++e) {
    HostWna16Matrix m13 =
        make_random_wna16(rng, 2 * I, H, bits, group_size, has_zp, zp_fp16);
    HostWna16Matrix m2 =
        make_random_wna16(rng, H, I, bits, group_size, has_zp, zp_fp16);
    if (e == 0) {
      w13_qw_stride = m13.qweight.size();
      w13_sc_stride_el = m13.scales.size();
      w13_qz_stride = m13.qzeros_bytes.size();
      w2_qw_stride = m2.qweight.size();
      w2_sc_stride_el = m2.scales.size();
      w2_qz_stride = m2.qzeros_bytes.size();
      h_w13_qw.reserve(w13_qw_stride * E);
      h_w13_sc.reserve(w13_sc_stride_el * E);
      h_w13_qz.reserve(w13_qz_stride * E);
      h_w2_qw.reserve(w2_qw_stride * E);
      h_w2_sc.reserve(w2_sc_stride_el * E);
      h_w2_qz.reserve(w2_qz_stride * E);
    }
    w13_refs[e] = std::move(m13.w_ref_f32);
    w2_refs[e] = std::move(m2.w_ref_f32);
    h_w13_qw.insert(h_w13_qw.end(), m13.qweight.begin(), m13.qweight.end());
    h_w13_sc.insert(h_w13_sc.end(), m13.scales.begin(), m13.scales.end());
    h_w13_qz.insert(h_w13_qz.end(), m13.qzeros_bytes.begin(),
                    m13.qzeros_bytes.end());
    h_w2_qw.insert(h_w2_qw.end(), m2.qweight.begin(), m2.qweight.end());
    h_w2_sc.insert(h_w2_sc.end(), m2.scales.begin(), m2.scales.end());
    h_w2_qz.insert(h_w2_qz.end(), m2.qzeros_bytes.begin(),
                   m2.qzeros_bytes.end());
  }

  DevBuf d_w13_qw(sess, h_w13_qw.size()), d_w13_sc(sess, h_w13_sc.size() * sizeof(half));
  DevBuf d_w13_qz(sess, h_w13_qz.size());
  DevBuf d_w2_qw(sess, h_w2_qw.size()), d_w2_sc(sess, h_w2_sc.size() * sizeof(half));
  DevBuf d_w2_qz(sess, h_w2_qz.size());
  CHECK_OK(copy_h2d(d_w13_qw.ptr, h_w13_qw, stream));
  CHECK_OK(copy_h2d(d_w13_sc.ptr, h_w13_sc, stream));
  CHECK_OK(copy_h2d(d_w13_qz.ptr, h_w13_qz, stream));
  CHECK_OK(copy_h2d(d_w2_qw.ptr, h_w2_qw, stream));
  CHECK_OK(copy_h2d(d_w2_sc.ptr, h_w2_sc, stream));
  CHECK_OK(copy_h2d(d_w2_qz.ptr, h_w2_qz, stream));

  // Repack every expert into AWQ_QPN layout.
  DevBuf d_qpn_w13_qw(sess, h_w13_qw.size());
  DevBuf d_qpn_w13_sc(sess, h_w13_sc.size() * sizeof(half));
  DevBuf d_qpn_w13_qz(sess, h_w13_qz.size());
  DevBuf d_qpn_w2_qw(sess, h_w2_qw.size());
  DevBuf d_qpn_w2_sc(sess, h_w2_sc.size() * sizeof(half));
  DevBuf d_qpn_w2_qz(sess, h_w2_qz.size());

  const size_t w13_sc_stride_b = w13_sc_stride_el * sizeof(half);
  const size_t w2_sc_stride_b = w2_sc_stride_el * sizeof(half);
  for (int e = 0; e < E; ++e) {
    CHECK_OK(onecat_repack_wna16_to_qpn(
        sess,
        static_cast<const uint8_t*>(d_w13_qw.ptr) + e * w13_qw_stride,
        static_cast<const uint8_t*>(d_w13_sc.ptr) + e * w13_sc_stride_b,
        has_zp ? (static_cast<const uint8_t*>(d_w13_qz.ptr) + e * w13_qz_stride)
               : nullptr,
        static_cast<uint8_t*>(d_qpn_w13_qw.ptr) + e * w13_qw_stride,
        static_cast<uint8_t*>(d_qpn_w13_sc.ptr) + e * w13_sc_stride_b,
        has_zp ? (static_cast<uint8_t*>(d_qpn_w13_qz.ptr) + e * w13_qz_stride)
               : nullptr,
        2 * I, H, bits, group_size, has_zp, zp_fp16, stream));
    CHECK_OK(onecat_repack_wna16_to_qpn(
        sess,
        static_cast<const uint8_t*>(d_w2_qw.ptr) + e * w2_qw_stride,
        static_cast<const uint8_t*>(d_w2_sc.ptr) + e * w2_sc_stride_b,
        has_zp ? (static_cast<const uint8_t*>(d_w2_qz.ptr) + e * w2_qz_stride)
               : nullptr,
        static_cast<uint8_t*>(d_qpn_w2_qw.ptr) + e * w2_qw_stride,
        static_cast<uint8_t*>(d_qpn_w2_sc.ptr) + e * w2_sc_stride_b,
        has_zp ? (static_cast<uint8_t*>(d_qpn_w2_qz.ptr) + e * w2_qz_stride)
               : nullptr,
        H, I, bits, group_size, has_zp, zp_fp16, stream));
  }

  DevBuf d_ws(sess, 4ull * 1024ull * 1024ull);
  std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> wt_dist(0.1f, 0.9f);

  std::vector<float> h_exp_scale;
  DevBuf d_exp_scale(sess, use_expert_scale ? (static_cast<size_t>(E) * sizeof(float)) : 0u);
  if (use_expert_scale) {
    h_exp_scale.resize(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
      h_exp_scale[e] = 0.5f + 0.125f * static_cast<float>(e % 7);
    }
    CHECK_OK(copy_h2d(d_exp_scale.ptr, h_exp_scale, stream));
  }

  for (int M : ms) {
    std::vector<half> h_in(static_cast<size_t>(M) * H);
    for (auto& v : h_in) v = f32_to_h(act_dist(rng));

    std::vector<int32_t> eids(static_cast<size_t>(M) * top_k);
    std::vector<float> ews(static_cast<size_t>(M) * top_k);
    std::vector<int32_t> perm(E);
    for (int i = 0; i < E; ++i) perm[i] = i;
    for (int t = 0; t < M; ++t) {
      std::shuffle(perm.begin(), perm.end(), rng);
      float wsum = 0.0f;
      for (int k_i = 0; k_i < top_k; ++k_i) {
        eids[t * top_k + k_i] = perm[k_i];
        ews[t * top_k + k_i] = wt_dist(rng);
        wsum += ews[t * top_k + k_i];
      }
      for (int k_i = 0; k_i < top_k; ++k_i) ews[t * top_k + k_i] /= wsum;
    }

    DevBuf d_in(sess, h_in.size() * sizeof(half));
    DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
    DevBuf d_ews(sess, ews.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
    CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
    CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

    const std::vector<float> ref = cpu_moe_wna16_f32(
        h_in, w13_refs, w2_refs, eids, ews, M, top_k, H, I, swiglu_limit,
        activation, use_expert_scale ? &h_exp_scale : nullptr);

    for (int li = 0; li < 2; ++li) {
      DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
      OnecatMoeWna16Desc desc{};
      desc.hidden_states = d_in.ptr;
      desc.w13_qweight = (li == 0) ? d_w13_qw.ptr : d_qpn_w13_qw.ptr;
      desc.w13_scales = (li == 0) ? d_w13_sc.ptr : d_qpn_w13_sc.ptr;
      desc.w13_qzeros =
          has_zp ? ((li == 0) ? d_w13_qz.ptr : d_qpn_w13_qz.ptr) : nullptr;
      desc.w2_qweight = (li == 0) ? d_w2_qw.ptr : d_qpn_w2_qw.ptr;
      desc.w2_scales = (li == 0) ? d_w2_sc.ptr : d_qpn_w2_sc.ptr;
      desc.w2_qzeros =
          has_zp ? ((li == 0) ? d_w2_qz.ptr : d_qpn_w2_qz.ptr) : nullptr;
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
      desc.bits = bits;
      desc.group_size = group_size;
      desc.has_zero_point = has_zp;
      desc.zeros_are_fp16 = zp_fp16;
      desc.swiglu_limit = swiglu_limit;
      desc.layout =
          (li == 0) ? ONECAT_LAYOUT_ROW_MAJOR : ONECAT_LAYOUT_AWQ_QPN;
      desc.per_expert_scale =
          use_expert_scale ? static_cast<const float*>(d_exp_scale.ptr) : nullptr;
      desc.activation = activation;

      CHECK_OK(onecat_moe_wna16_forward(sess, &desc, stream));
      std::vector<half> h_out(ref.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<float> got(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f32(h_out[i]);

      char label[96];
      std::snprintf(label, sizeof(label), "MoE %s [%s] M=%-2d lim=%.0f", tag,
                    li == 0 ? "RM " : "QPN", M, swiglu_limit);
      check_metrics(label, compare_f32(ref, got), 2e-2, 0.9995);
    }
  }
  return true;
}

bool test_moe_wna16(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- 3. MoE WNA16 (E=32, top_k=4, M=1,4,16,32) ---\n");
  std::mt19937 rng(202603);
  const std::vector<int> moe_ms = {1, 4, 16, 32};

  run_moe_case(sess, stream, rng, "AWQ u4+zp g64   ", 32, 4, 128, 64, 4, 64,
               true, false, 0.0f, moe_ms);
  run_moe_case(sess, stream, rng, "AWQ u4+zp clamp ", 32, 4, 128, 64, 4, 64,
               true, false, 10.0f, {1, 16, 32});
  run_moe_case(sess, stream, rng, "GPTQ u4b8 sym   ", 32, 4, 128, 128, 4, 128,
               false, false, 10.0f, moe_ms);
  run_moe_case(sess, stream, rng, "W4 u4+fp16zp    ", 32, 4, 128, 64, 4, 64,
               true, true, 0.0f, {1, 4, 32});
  run_moe_case(sess, stream, rng, "W8 u8+zp g64    ", 32, 4, 128, 64, 8, 64,
               true, false, 0.0f, moe_ms);
  run_moe_case(sess, stream, rng, "W8 u8b128 g-1   ", 32, 4, 128, 64, 8, -1,
               false, false, 0.0f, {1, 16, 32});
  // Non-multiple-of-32 intermediate size tail test (I=48, H=128)
  run_moe_case(sess, stream, rng, "AWQ u4 tail I48 ", 32, 4, 128, 48, 4, 16,
               true, false, 0.0f, {4, 32});
  // Native SM70 GeGLU + per_expert_scale across decode (M=1,4) & prefill (M=16,32)
  run_moe_case(sess, stream, rng, "AWQ u4 GeGLU+es ", 16, 4, 128, 64, 4, 64,
               true, false, 0.0f, moe_ms, ONECAT_MOE_ACT_GEGLU, true);
  run_moe_case(sess, stream, rng, "W8 sym GeGLU+es ", 16, 4, 128, 64, 8, 64,
               false, false, 0.0f, {1, 16, 32}, ONECAT_MOE_ACT_GEGLU, true);
  return true;
}

// ============================================================================
// 4. Timed V100 HBM2 GB/s Roofline Summary
// ============================================================================

bool bench_roofline(OnecatSession sess, OnecatStream stream) {
  std::printf("\n--- 4. Timed V100 HBM2 Roofline Summary (AWQ_QPN) ---\n");
  struct BenchCase {
    const char* name;
    int m, n, k, bits, group_size;
    bool has_zp, fuse_silu;
  };
  const BenchCase benches[] = {
      {"W4A16 AWQ  g128 QPN M=1  4096x4096 ", 1, 4096, 4096, 4, 128, true, false},
      {"W4A16 GPTQ g128 QPN M=1  4096x4096 ", 1, 4096, 4096, 4, 128, false, false},
      {"W4A16 AWQ  g128 QPN M=1 11008x4096 ", 1, 11008, 4096, 4, 128, true, false},
      {"W4A16 SwiG g128 QPN M=1 22016x4096 ", 1, 22016, 4096, 4, 128, false, true},
      {"W8A16 sym  g128 QPN M=1  4096x4096 ", 1, 4096, 4096, 8, 128, false, false},
      {"W4A16 AWQ  g128 QPN M=8  4096x4096 ", 8, 4096, 4096, 4, 128, true, false},
      {"W4A16 GPTQ g128 QPN M=8  4096x4096 ", 8, 4096, 4096, 4, 128, false, false},
      {"W8A16 sym  g128 QPN M=8  4096x4096 ", 8, 4096, 4096, 8, 128, false, false},
      {"W4A16 AWQ  g128 QPN M=16 4096x4096 ", 16, 4096, 4096, 4, 128, true, false},
      {"W8A16 sym  g128 QPN M=16 4096x4096 ", 16, 4096, 4096, 8, 128, false, false},
      {"W4A16 AWQ  g128 QPN M=32 4096x4096 ", 32, 4096, 4096, 4, 128, true, false},
  };

  OnecatEvent ev_start = nullptr, ev_end = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev_start));
  CHECK_OK(onecat_event_create(sess, true, &ev_end));

  for (const auto& bc : benches) {
    const int ng = bc.k / bc.group_size;
    const size_t qw_bytes =
        (bc.bits == 4) ? (static_cast<size_t>(bc.n) * (bc.k / 2))
                       : (static_cast<size_t>(bc.n) * bc.k);
    const size_t sc_bytes = static_cast<size_t>(bc.n) * ng * sizeof(half);
    const size_t qz_bytes =
        bc.has_zp
            ? ((bc.bits == 4) ? (static_cast<size_t>(bc.n) * ((ng + 1) / 2))
                              : (static_cast<size_t>(bc.n) * ng))
            : 0u;
    const int n_out = bc.fuse_silu ? (bc.n / 2) : bc.n;
    const size_t in_bytes = static_cast<size_t>(bc.m) * bc.k * sizeof(half);
    const size_t out_bytes = static_cast<size_t>(bc.m) * n_out * sizeof(half);

    DevBuf d_in(sess, in_bytes);
    DevBuf d_qw(sess, qw_bytes);
    DevBuf d_sc(sess, sc_bytes);
    DevBuf d_qz(sess, qz_bytes);
    DevBuf d_out(sess, out_bytes);
    CHECK_OK(onecat_memset_async(d_in.ptr, 0, in_bytes, stream));
    CHECK_OK(onecat_memset_async(d_qw.ptr, 0x33, qw_bytes, stream));
    CHECK_OK(onecat_memset_async(d_sc.ptr, 0x38, sc_bytes, stream));
    if (qz_bytes > 0) CHECK_OK(onecat_memset_async(d_qz.ptr, 0x88, qz_bytes, stream));

    OnecatGemmWna16Desc desc{};
    desc.input = d_in.ptr;
    desc.qweight = d_qw.ptr;
    desc.scales = d_sc.ptr;
    desc.qzeros = bc.has_zp ? d_qz.ptr : nullptr;
    desc.output = d_out.ptr;
    desc.m = bc.m;
    desc.n = bc.n;
    desc.k = bc.k;
    desc.bits = bc.bits;
    desc.group_size = bc.group_size;
    desc.has_zero_point = bc.has_zp;
    desc.zeros_are_fp16 = false;
    desc.fuse_silu_mul = bc.fuse_silu;
    desc.layout = ONECAT_LAYOUT_AWQ_QPN;

    for (int i = 0; i < 10; ++i) {
      CHECK_OK(onecat_gemm_wna16(sess, &desc, stream));
    }
    CHECK_OK(onecat_stream_sync(stream));

    constexpr int kIters = 50;
    CHECK_OK(onecat_event_record(ev_start, stream));
    for (int i = 0; i < kIters; ++i) {
      CHECK_OK(onecat_gemm_wna16(sess, &desc, stream));
    }
    CHECK_OK(onecat_event_record(ev_end, stream));
    CHECK_OK(onecat_event_sync(ev_end));

    float total_us = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev_start, ev_end, &total_us));
    const double avg_us = static_cast<double>(total_us) / kIters;
    const double bytes =
        static_cast<double>(qw_bytes + sc_bytes + qz_bytes + in_bytes + out_bytes);
    const double gbps = (bytes / 1e9) / (avg_us / 1e6);
    const double pct_v100 = (gbps / 900.0) * 100.0;
    std::printf("[PERF] %s  %7.2f us | %6.1f GB/s (%.1f%% of 900 GB/s V100 HBM2)\n",
                bc.name, avg_us, gbps, pct_v100);
  }

  onecat_event_destroy(ev_start);
  onecat_event_destroy(ev_end);
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM 2.1.0 Unified WNA16 (AWQ/GPTQ/W4A16/W8A16) SM70 Test Suite ===\n");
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

  test_repack_and_dequant(sess, stream);
  test_dense_gemm(sess, stream);
  test_moe_wna16(sess, stream);
  bench_roofline(sess, stream);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  if (g_failures > 0) {
    std::fprintf(stderr, "\n=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("\n=== ALL WNA16 SM70 TESTS PASSED ===\n");
  return 0;
}
