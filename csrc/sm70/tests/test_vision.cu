// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Real-V100 FP64-Reference Precision & Throughput Test Suite
// for L2 Pure-SM70 Vision Tower Kernels (`csrc/sm70/kernels/vision/vit_ops.cu`).
//
// Validates all 7 vision C ABI kernels against exact CPU FP64 references
// (including 4-image variable-length packed batches across head_dim 64/72/80/128
// and generic fallback, checking cos >= 0.99999, max_abs < 5e-3, nans == 0)
// and reports measured HBM bandwidth (GB/s) & compute throughput (TFLOPS).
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
#include <limits>
#include <random>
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

inline half f32_to_h(float x) { return __float2half_rn(x); }
inline double h_to_f64(half h) { return static_cast<double>(__half2float(h)); }

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    if (n > 0) {
      void* raw = nullptr;
      if (onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
        ptr = static_cast<T*>(raw);
      }
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& host, OnecatStream st) {
    if (host.empty()) return true;
    return onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
                                   st) == ONECAT_OK;
  }

  bool download(std::vector<T>& host, OnecatStream st) const {
    if (count == 0) return true;
    host.resize(count);
    if (onecat_memcpy_d2h_async(host.data(), ptr, count * sizeof(T), st) !=
        ONECAT_OK) {
      return false;
    }
    return onecat_stream_sync(st) == ONECAT_OK;
  }
};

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

std::vector<double> halves_to_f64(const std::vector<half>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    out[i] = h_to_f64(v[i]);
  }
  return out;
}

template <typename Fn>
float bench_us(OnecatSession sess, OnecatStream st, int warmup, int iters,
               Fn&& fn) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  onecat_stream_sync(st);
  OnecatEvent ev0 = nullptr;
  OnecatEvent ev1 = nullptr;
  onecat_event_create(sess, true, &ev0);
  onecat_event_create(sess, true, &ev1);
  onecat_event_record(ev0, st);
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  onecat_event_record(ev1, st);
  onecat_event_sync(ev1);
  float total_us = 0.0f;
  onecat_event_elapsed_us(ev0, ev1, &total_us);
  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  return total_us / static_cast<float>(iters);
}

bool check_metrics(const char* name, const ErrorMetrics& em, double min_cos,
                   double max_abs_lim) {
  if (em.nan_count != 0 || em.cosine < min_cos || em.max_abs >= max_abs_lim) {
    std::fprintf(stderr,
                 "[FAIL] %s: cos=%.8f (min %.6f), max_abs=%.6e (lim %.2e), "
                 "rms=%.6e, nans=%d\n",
                 name, em.cosine, min_cos, em.max_abs, max_abs_lim, em.rms_err,
                 em.nan_count);
    ++g_failures;
    return false;
  }
  return true;
}

// ============================================================================
// Test 1: Normalize & Patchify (Interleaved HWC & Planar CHW)
// ============================================================================

bool test_normalize_patchify(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(1001);
  std::uniform_int_distribution<int> u8_dist(0, 255);

  const int32_t num_patches = 1024;
  const int32_t pixels_per_patch = 2 * 14 * 14;  // Qwen-VL T=2, P=14
  const int32_t patch_dim = pixels_per_patch * 3;
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};

  std::vector<uint8_t> h_src(static_cast<size_t>(num_patches) * patch_dim);
  for (auto& b : h_src) b = static_cast<uint8_t>(u8_dist(rng));

  DevBuf<uint8_t> d_src(sess, h_src.size());
  DevBuf<half> d_dst(sess, h_src.size());
  CHECK_COND(d_src.upload(h_src, st), "upload rgb");

  for (bool chw : {false, true}) {
    OnecatVisionPatchifyDesc p_desc{};
    p_desc.src_rgb_u8 = d_src.ptr;
    p_desc.dst_fp16 = d_dst.ptr;
    p_desc.num_patches = num_patches;
    p_desc.patch_dim = patch_dim;
    p_desc.mean_r = mean[0];
    p_desc.mean_g = mean[1];
    p_desc.mean_b = mean[2];
    p_desc.std_r = stdv[0];
    p_desc.std_g = stdv[1];
    p_desc.std_b = stdv[2];
    p_desc.dst_channel_first = chw;
    CHECK_OK(onecat_vision_normalize_patchify_fp16(&p_desc, st));

    std::vector<half> h_got;
    CHECK_COND(d_dst.download(h_got, st), "download patchify");

    std::vector<double> ref(h_src.size(), 0.0);
    for (int32_t p = 0; p < num_patches; ++p) {
      for (int32_t pix = 0; pix < pixels_per_patch; ++pix) {
        const size_t in_base =
            (static_cast<size_t>(p) * pixels_per_patch + pix) * 3;
        for (int c = 0; c < 3; ++c) {
          const double v =
              (static_cast<double>(h_src[in_base + c]) / 255.0 - mean[c]) /
              stdv[c];
          const size_t out_idx =
              chw ? (static_cast<size_t>(p) * patch_dim +
                     static_cast<size_t>(c) * pixels_per_patch + pix)
                  : (in_base + c);
          ref[out_idx] = v;
        }
      }
    }

    const ErrorMetrics em = compare_f64(ref, halves_to_f64(h_got));
    if (!check_metrics(chw ? "normalize_patchify(CHW)" : "normalize_patchify(HWC)",
                       em, 0.99999, 5e-3)) {
      return false;
    }

    const float us = bench_us(sess, st, 5, 30, [&]() {
      onecat_vision_normalize_patchify_fp16(&p_desc, st);
    });
    const double bytes =
        static_cast<double>(h_src.size()) * (sizeof(uint8_t) + sizeof(half));
    std::printf(
        "[PASS] normalize_patchify(%s) [%d x %d]: cos=%.7f max_abs=%.2e "
        "nans=%d | %.1f us (%.1f GB/s)\n",
        chw ? "CHW" : "HWC", num_patches, patch_dim, em.cosine, em.max_abs,
        em.nan_count, us, (bytes / 1e9) / (us * 1e-6));
  }
  return true;
}

// ============================================================================
// Test 2: LayerNorm FP16 (Small Vec8 + Fused In-Place Residual + Generic)
// ============================================================================

bool test_layernorm(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(2002);
  std::normal_distribution<float> nd(0.25f, 0.75f);
  std::uniform_real_distribution<float> gd(0.5f, 1.2f);
  std::uniform_real_distribution<float> bd(-0.25f, 0.25f);

  struct Case {
    const char* label;
    int32_t n;
    int32_t d;
    bool use_residual;
    bool inplace_res;
    bool use_beta;
  };
  const Case cases[] = {
      {"layernorm_small_vec8(D=1152)", 512, 1152, false, false, true},
      {"layernorm_fused_res_inplace(D=1280)", 512, 1280, true, true, true},
      {"layernorm_generic_large(D=2560)", 128, 2560, true, false, true},
      {"layernorm_generic_odd(D=771,nobeta)", 128, 771, false, false, false},
  };

  const float eps = 1e-6f;
  for (const auto& tc : cases) {
    const size_t total = static_cast<size_t>(tc.n) * tc.d;
    std::vector<half> h_x(total), h_res(total), h_g(tc.d), h_b(tc.d);
    for (auto& v : h_x) v = f32_to_h(nd(rng));
    for (auto& v : h_res) v = f32_to_h(nd(rng));
    for (auto& v : h_g) v = f32_to_h(gd(rng));
    for (auto& v : h_b) v = f32_to_h(bd(rng));

    DevBuf<half> d_x(sess, total), d_res(sess, total), d_res_out(sess, total);
    DevBuf<half> d_g(sess, tc.d), d_b(sess, tc.d), d_out(sess, total);
    CHECK_COND(d_x.upload(h_x, st), "upload x");
    CHECK_COND(d_res.upload(h_res, st), "upload res");
    CHECK_COND(d_g.upload(h_g, st), "upload gamma");
    CHECK_COND(d_b.upload(h_b, st), "upload beta");

    const void* res_in_ptr = tc.use_residual ? d_res.ptr : nullptr;
    void* res_out_ptr =
        tc.use_residual ? (tc.inplace_res ? d_res.ptr : d_res_out.ptr)
                        : nullptr;
    const void* beta_ptr = tc.use_beta ? d_b.ptr : nullptr;

    OnecatVisionLayerNormDesc ln_desc{};
    ln_desc.input = d_x.ptr;
    ln_desc.residual_in = res_in_ptr;
    ln_desc.gamma = d_g.ptr;
    ln_desc.beta = beta_ptr;
    ln_desc.output = d_out.ptr;
    ln_desc.residual_out = res_out_ptr;
    ln_desc.num_tokens = tc.n;
    ln_desc.hidden_size = tc.d;
    ln_desc.eps = eps;
    CHECK_OK(onecat_vision_layernorm_fp16(&ln_desc, st));

    std::vector<half> h_out, h_res_got;
    CHECK_COND(d_out.download(h_out, st), "download ln out");
    if (tc.use_residual) {
      CHECK_COND((tc.inplace_res ? d_res : d_res_out).download(h_res_got, st),
                 "download ln res_out");
    }

    std::vector<double> ref_out(total), ref_res(total);
    for (int32_t r = 0; r < tc.n; ++r) {
      double mean = 0.0;
      for (int32_t c = 0; c < tc.d; ++c) {
        const size_t idx = static_cast<size_t>(r) * tc.d + c;
        const double xv =
            h_to_f64(h_x[idx]) + (tc.use_residual ? h_to_f64(h_res[idx]) : 0.0);
        ref_res[idx] = xv;
        mean += xv;
      }
      mean /= static_cast<double>(tc.d);
      double var = 0.0;
      for (int32_t c = 0; c < tc.d; ++c) {
        const double diff = ref_res[static_cast<size_t>(r) * tc.d + c] - mean;
        var += diff * diff;
      }
      var /= static_cast<double>(tc.d);
      const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
      for (int32_t c = 0; c < tc.d; ++c) {
        const size_t idx = static_cast<size_t>(r) * tc.d + c;
        const double gv = h_to_f64(h_g[c]);
        const double bv = tc.use_beta ? h_to_f64(h_b[c]) : 0.0;
        ref_out[idx] = (ref_res[idx] - mean) * inv_std * gv + bv;
      }
    }

    const ErrorMetrics em = compare_f64(ref_out, halves_to_f64(h_out));
    if (!check_metrics(tc.label, em, 0.99999, 5e-3)) return false;

    if (tc.use_residual) {
      const ErrorMetrics em_r = compare_f64(ref_res, halves_to_f64(h_res_got));
      if (!check_metrics("layernorm_res_out", em_r, 0.99999, 5e-3)) return false;
    }

    OnecatVisionLayerNormDesc ln_bench = ln_desc;
    ln_bench.residual_out = tc.inplace_res ? nullptr : res_out_ptr;
    const float us = bench_us(sess, st, 5, 30, [&]() {
      onecat_vision_layernorm_fp16(&ln_bench, st);
    });
    const double bytes =
        static_cast<double>(total) * sizeof(half) * (tc.use_residual ? 3.0 : 2.0);
    std::printf(
        "[PASS] %s: cos=%.7f max_abs=%.2e nans=%d | %.1f us (%.1f GB/s)\n",
        tc.label, em.cosine, em.max_abs, em.nan_count, us,
        (bytes / 1e9) / (us * 1e-6));
  }
  return true;
}

// ============================================================================
// Test 3: Tanh-Approx GELU FP16 (Out-of-Place & In-Place, with Tail)
// ============================================================================

bool test_gelu(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(3003);
  std::uniform_real_distribution<float> ud(-5.0f, 5.0f);

  const int64_t numel = 1024LL * 4304LL + 5LL;
  std::vector<half> h_in(static_cast<size_t>(numel));
  for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = f32_to_h(ud(rng));
  h_in[0] = f32_to_h(0.0f);
  h_in[1] = f32_to_h(-4.0f);
  h_in[2] = f32_to_h(4.0f);

  std::vector<double> ref(h_in.size());
  const double kSqrt2OverPi = std::sqrt(2.0 / 3.14159265358979323846);
  for (size_t i = 0; i < h_in.size(); ++i) {
    const double x = h_to_f64(h_in[i]);
    const double z = kSqrt2OverPi * (x + 0.044715 * x * x * x);
    ref[i] = 0.5 * x * (1.0 + std::tanh(z));
  }

  DevBuf<half> d_in(sess, h_in.size()), d_out(sess, h_in.size());
  CHECK_COND(d_in.upload(h_in, st), "upload gelu");

  // Out-of-place
  CHECK_OK(onecat_vision_gelu_fp16(d_in.ptr, d_out.ptr, numel, st));
  std::vector<half> h_got;
  CHECK_COND(d_out.download(h_got, st), "download gelu out");
  const ErrorMetrics em_oop = compare_f64(ref, halves_to_f64(h_got));
  if (!check_metrics("gelu_oop", em_oop, 0.99999, 5e-3)) return false;

  // In-place
  CHECK_OK(onecat_vision_gelu_fp16(d_in.ptr, d_in.ptr, numel, st));
  CHECK_COND(d_in.download(h_got, st), "download gelu inplace");
  const ErrorMetrics em_ip = compare_f64(ref, halves_to_f64(h_got));
  if (!check_metrics("gelu_inplace", em_ip, 0.99999, 5e-3)) return false;

  const float us = bench_us(sess, st, 5, 30, [&]() {
    onecat_vision_gelu_fp16(d_in.ptr, d_out.ptr, numel, st);
  });
  const double bytes = static_cast<double>(numel) * sizeof(half) * 2.0;
  std::printf(
      "[PASS] gelu_fp16 [%lld elems, oop+inplace]: cos=%.7f max_abs=%.2e "
      "nans=%d | %.1f us (%.1f GB/s)\n",
      static_cast<long long>(numel), em_oop.cosine, em_oop.max_abs,
      em_oop.nan_count, us, (bytes / 1e9) / (us * 1e-6));
  return true;
}

// ============================================================================
// Test 4: 2D Vision RoPE (4-Image Dynamic Grids, NeoX & Interleaved)
// ============================================================================

void build_2d_rope_cpu(const std::vector<std::pair<int32_t, int32_t>>& grids,
                       int32_t head_dim, double theta,
                       std::vector<float>& cos_out,
                       std::vector<float>& sin_out) {
  const int32_t half_dim = head_dim / 2;
  const int32_t quarter_dim = half_dim / 2;
  std::vector<double> inv_freq(quarter_dim);
  for (int32_t j = 0; j < quarter_dim; ++j) {
    inv_freq[j] = 1.0 / std::pow(theta, static_cast<double>(2 * j) /
                                            static_cast<double>(half_dim));
  }
  cos_out.clear();
  sin_out.clear();
  for (auto [gh, gw] : grids) {
    for (int32_t h = 0; h < gh; ++h) {
      for (int32_t w = 0; w < gw; ++w) {
        const size_t base = cos_out.size();
        cos_out.resize(base + half_dim);
        sin_out.resize(base + half_dim);
        for (int32_t j = 0; j < quarter_dim; ++j) {
          const double ah = static_cast<double>(h) * inv_freq[j];
          const double aw = static_cast<double>(w) * inv_freq[j];
          cos_out[base + j] = static_cast<float>(std::cos(ah));
          sin_out[base + j] = static_cast<float>(std::sin(ah));
          cos_out[base + quarter_dim + j] = static_cast<float>(std::cos(aw));
          sin_out[base + quarter_dim + j] = static_cast<float>(std::sin(aw));
        }
      }
    }
  }
}

bool test_rope_2d(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(4004);
  std::normal_distribution<float> nd(0.0f, 0.7f);

  const std::vector<std::pair<int32_t, int32_t>> grids = {
      {4, 4}, {6, 8}, {10, 12}, {14, 16}};
  int32_t total_tokens = 0;
  for (auto [h, w] : grids) total_tokens += h * w;  // 408

  struct Case {
    const char* label;
    int32_t num_heads;
    int32_t head_dim;
    bool neox;
  };
  const Case cases[] = {
      {"rope_2d_neox(D=72,4imgs)", 16, 72, true},
      {"rope_2d_interleaved(D=80,4imgs)", 16, 80, false},
  };

  for (const auto& tc : cases) {
    std::vector<float> h_cos, h_sin;
    build_2d_rope_cpu(grids, tc.head_dim, 10000.0, h_cos, h_sin);

    const size_t qk_elems =
        static_cast<size_t>(total_tokens) * tc.num_heads * tc.head_dim;
    std::vector<half> h_q(qk_elems), h_k(qk_elems);
    for (auto& v : h_q) v = f32_to_h(nd(rng));
    for (auto& v : h_k) v = f32_to_h(nd(rng));

    DevBuf<half> d_q(sess, qk_elems), d_k(sess, qk_elems);
    DevBuf<float> d_cos(sess, h_cos.size()), d_sin(sess, h_sin.size());
    CHECK_COND(d_q.upload(h_q, st) && d_k.upload(h_k, st), "upload qk");
    CHECK_COND(d_cos.upload(h_cos, st) && d_sin.upload(h_sin, st), "upload rope");

    OnecatVisionRope2dDesc r2d_desc{};
    r2d_desc.q_inout = d_q.ptr;
    r2d_desc.k_inout = d_k.ptr;
    r2d_desc.rotary_pos_cos = d_cos.ptr;
    r2d_desc.rotary_pos_sin = d_sin.ptr;
    r2d_desc.total_tokens = total_tokens;
    r2d_desc.num_heads = tc.num_heads;
    r2d_desc.head_dim = tc.head_dim;
    r2d_desc.neox_style = tc.neox;
    CHECK_OK(onecat_vision_rope_2d_fp16(&r2d_desc, st));

    std::vector<half> got_q, got_k;
    CHECK_COND(d_q.download(got_q, st) && d_k.download(got_k, st), "dl rope");

    const int32_t half_dim = tc.head_dim / 2;
    std::vector<double> ref_q(qk_elems), ref_k(qk_elems);
    for (int32_t t = 0; t < total_tokens; ++t) {
      for (int32_t h = 0; h < tc.num_heads; ++h) {
        const size_t base =
            (static_cast<size_t>(t) * tc.num_heads + h) * tc.head_dim;
        for (int32_t i = 0; i < half_dim; ++i) {
          const double c = static_cast<double>(h_cos[t * half_dim + i]);
          const double s = static_cast<double>(h_sin[t * half_dim + i]);
          const size_t o0 = tc.neox ? (base + i) : (base + 2 * i);
          const size_t o1 = tc.neox ? (base + i + half_dim) : (base + 2 * i + 1);
          const double q0 = h_to_f64(h_q[o0]), q1 = h_to_f64(h_q[o1]);
          const double k0 = h_to_f64(h_k[o0]), k1 = h_to_f64(h_k[o1]);
          ref_q[o0] = q0 * c - q1 * s;
          ref_q[o1] = q1 * c + q0 * s;
          ref_k[o0] = k0 * c - k1 * s;
          ref_k[o1] = k1 * c + k0 * s;
        }
      }
    }

    const ErrorMetrics em_q = compare_f64(ref_q, halves_to_f64(got_q));
    const ErrorMetrics em_k = compare_f64(ref_k, halves_to_f64(got_k));
    if (!check_metrics(tc.label, em_q, 0.99999, 5e-3)) return false;
    if (!check_metrics(tc.label, em_k, 0.99999, 5e-3)) return false;

    const float us = bench_us(sess, st, 5, 30, [&]() {
      onecat_vision_rope_2d_fp16(&r2d_desc, st);
    });
    const double bytes =
        static_cast<double>(qk_elems) * sizeof(half) * 4.0 +
        static_cast<double>(h_cos.size()) * sizeof(float) * 2.0;
    std::printf(
        "[PASS] %s: cos_q=%.7f cos_k=%.7f max_abs=%.2e nans=%d | %.1f us "
        "(%.1f GB/s)\n",
        tc.label, em_q.cosine, em_k.cosine,
        std::max(em_q.max_abs, em_k.max_abs), em_q.nan_count + em_k.nan_count,
        us, (bytes / 1e9) / (us * 1e-6));
  }
  return true;
}

// ============================================================================
// Test 5: Variable-Length Multi-Image Flash SDPA (D = 64, 72, 80, 128, 96)
// ============================================================================

bool test_varlen_sdpa(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(5005);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  struct Case {
    const char* label;
    int32_t num_heads;
    int32_t head_dim;
    std::vector<int32_t> img_lens;
  };
  const Case cases[] = {
      // 4-image variable-length batches with diverse grid sizes (including
      // non-multiple-of-8 cross-tile boundaries and an empty 0-token image!)
      {"varlen_sdpa(D=64,4imgs)", 8, 64, {16, 48, 120, 224}},
      {"varlen_sdpa(D=72,4imgs_unaligned)", 16, 72, {5, 13, 0, 37, 105}},
      {"varlen_sdpa(D=80,4imgs)", 16, 80, {16, 64, 144, 196}},
      {"varlen_sdpa(D=128,4imgs)", 8, 128, {12, 36, 77, 131}},
      {"varlen_sdpa_generic(D=96,4imgs)", 8, 96, {7, 25, 41, 63}},
  };

  for (const auto& tc : cases) {
    std::vector<int32_t> cu(tc.img_lens.size() + 1, 0);
    for (size_t i = 0; i < tc.img_lens.size(); ++i) {
      cu[i + 1] = cu[i] + tc.img_lens[i];
    }
    const int32_t total_tokens = cu.back();
    const int32_t num_images = static_cast<int32_t>(tc.img_lens.size());
    const float scale = 1.0f / std::sqrt(static_cast<float>(tc.head_dim));
    const size_t elems =
        static_cast<size_t>(total_tokens) * tc.num_heads * tc.head_dim;

    std::vector<half> h_q(elems), h_k(elems), h_v(elems);
    for (auto& x : h_q) x = f32_to_h(nd(rng));
    for (auto& x : h_k) x = f32_to_h(nd(rng));
    for (auto& x : h_v) x = f32_to_h(nd(rng));

    DevBuf<half> d_q(sess, elems), d_k(sess, elems), d_v(sess, elems),
        d_out(sess, elems);
    DevBuf<int32_t> d_cu(sess, cu.size());
    CHECK_COND(d_q.upload(h_q, st) && d_k.upload(h_k, st) &&
                   d_v.upload(h_v, st) && d_cu.upload(cu, st),
               "upload sdpa");

    OnecatVisionSdpaDesc sdpa_desc{};
    sdpa_desc.q = d_q.ptr;
    sdpa_desc.k = d_k.ptr;
    sdpa_desc.v = d_v.ptr;
    sdpa_desc.cu_seqlens = d_cu.ptr;
    sdpa_desc.output = d_out.ptr;
    sdpa_desc.total_tokens = total_tokens;
    sdpa_desc.num_images = num_images;
    sdpa_desc.num_heads = tc.num_heads;
    sdpa_desc.head_dim = tc.head_dim;
    sdpa_desc.softmax_scale = scale;
    CHECK_OK(onecat_vision_varlen_sdpa_fp16(&sdpa_desc, st));

    std::vector<half> h_got;
    CHECK_COND(d_out.download(h_got, st), "download sdpa");

    // Exact CPU FP64 bidirectional per-image self-attention reference.
    std::vector<double> ref(elems, 0.0);
    for (int32_t img = 0; img < num_images; ++img) {
      const int32_t s0 = cu[img];
      const int32_t s1 = cu[img + 1];
      const int32_t len = s1 - s0;
      if (len <= 0) continue;
      std::vector<double> scores(len);
      for (int32_t h = 0; h < tc.num_heads; ++h) {
        for (int32_t qi = 0; qi < len; ++qi) {
          const size_t q_off =
              (static_cast<size_t>(s0 + qi) * tc.num_heads + h) * tc.head_dim;
          double max_s = -std::numeric_limits<double>::infinity();
          for (int32_t ki = 0; ki < len; ++ki) {
            const size_t k_off =
                (static_cast<size_t>(s0 + ki) * tc.num_heads + h) * tc.head_dim;
            double dot = 0.0;
            for (int32_t d = 0; d < tc.head_dim; ++d) {
              dot += h_to_f64(h_q[q_off + d]) * h_to_f64(h_k[k_off + d]);
            }
            scores[ki] = dot * static_cast<double>(scale);
            if (scores[ki] > max_s) max_s = scores[ki];
          }
          double sum_exp = 0.0;
          for (int32_t ki = 0; ki < len; ++ki) {
            scores[ki] = std::exp(scores[ki] - max_s);
            sum_exp += scores[ki];
          }
          for (int32_t d = 0; d < tc.head_dim; ++d) {
            double acc = 0.0;
            for (int32_t ki = 0; ki < len; ++ki) {
              const size_t v_off =
                  (static_cast<size_t>(s0 + ki) * tc.num_heads + h) *
                  tc.head_dim;
              acc += scores[ki] * h_to_f64(h_v[v_off + d]);
            }
            ref[q_off + d] = acc / sum_exp;
          }
        }
      }
    }

    const ErrorMetrics em = compare_f64(ref, halves_to_f64(h_got));
    if (!check_metrics(tc.label, em, 0.99999, 5e-3)) return false;

    const float us = bench_us(sess, st, 5, 25, [&]() {
      onecat_vision_varlen_sdpa_fp16(&sdpa_desc, st);
    });
    double flops = 0.0;
    for (int32_t len : tc.img_lens) {
      flops += 4.0 * static_cast<double>(tc.num_heads) * len * len * tc.head_dim;
    }
    std::printf(
        "[PASS] %s: cos=%.7f max_abs=%.2e nans=%d | %.1f us (%.2f TFLOPS)\n",
        tc.label, em.cosine, em.max_abs, em.nan_count, us,
        (flops / 1e12) / (us * 1e-6));
  }

  // Throughput benchmark on realistic 4-image high-res ViT batch (4 x 576 tok).
  {
    const int32_t num_images = 4;
    const int32_t seq_per_img = 576;
    const int32_t total_tokens = num_images * seq_per_img;
    const int32_t num_heads = 16;
    const int32_t head_dim = 72;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t elems =
        static_cast<size_t>(total_tokens) * num_heads * head_dim;
    std::vector<int32_t> cu = {0, 576, 1152, 1728, 2304};
    DevBuf<half> d_q(sess, elems), d_k(sess, elems), d_v(sess, elems),
        d_o(sess, elems);
    DevBuf<int32_t> d_cu(sess, cu.size());
    CHECK_OK(onecat_memset_async(d_q.ptr, 0, elems * sizeof(half), st));
    CHECK_OK(onecat_memset_async(d_k.ptr, 0, elems * sizeof(half), st));
    CHECK_OK(onecat_memset_async(d_v.ptr, 0, elems * sizeof(half), st));
    CHECK_COND(d_cu.upload(cu, st), "upload bench cu");

    OnecatVisionSdpaDesc bench_sdpa{};
    bench_sdpa.q = d_q.ptr;
    bench_sdpa.k = d_k.ptr;
    bench_sdpa.v = d_v.ptr;
    bench_sdpa.cu_seqlens = d_cu.ptr;
    bench_sdpa.output = d_o.ptr;
    bench_sdpa.total_tokens = total_tokens;
    bench_sdpa.num_images = num_images;
    bench_sdpa.num_heads = num_heads;
    bench_sdpa.head_dim = head_dim;
    bench_sdpa.softmax_scale = scale;
    const float us = bench_us(sess, st, 5, 30, [&]() {
      onecat_vision_varlen_sdpa_fp16(&bench_sdpa, st);
    });
    const double flops = 4.0 * num_images * num_heads *
                         static_cast<double>(seq_per_img) * seq_per_img *
                         head_dim;
    std::printf(
        "[BENCH] varlen_sdpa(4x576 tok, H=16, D=72): %.1f us (%.2f TFLOPS)\n",
        us, (flops / 1e12) / (us * 1e-6));
  }
  return true;
}

// ============================================================================
// Test 6: Spatial Patch Merger (Pre-Grouped & Multi-Image Row-Major 2D Grid)
// ============================================================================

bool test_spatial_merge(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(6006);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  const std::vector<std::pair<int32_t, int32_t>> grids = {
      {4, 4}, {6, 8}, {10, 12}, {14, 16}};
  const int32_t merge_size = 2;
  const int32_t m2 = merge_size * merge_size;
  const int32_t hidden = 1152;

  std::vector<int32_t> cu(grids.size() + 1, 0);
  std::vector<int32_t> grid_hw;
  for (size_t i = 0; i < grids.size(); ++i) {
    cu[i + 1] = cu[i] + grids[i].first * grids[i].second;
    grid_hw.push_back(grids[i].first);
    grid_hw.push_back(grids[i].second);
  }
  const int32_t num_patches = cu.back();  // 408
  const size_t total_elems = static_cast<size_t>(num_patches) * hidden;

  std::vector<half> h_in(total_elems);
  for (auto& x : h_in) x = f32_to_h(nd(rng));

  DevBuf<half> d_in(sess, total_elems), d_out(sess, total_elems);
  DevBuf<int32_t> d_hw(sess, grid_hw.size()), d_cu(sess, cu.size());
  CHECK_COND(d_in.upload(h_in, st) && d_hw.upload(grid_hw, st) &&
                 d_cu.upload(cu, st),
             "upload spatial_merge");

  // Mode 1: pre-grouped (grid_hw == nullptr)
  OnecatVisionSpatialMergeDesc sm_desc1{};
  sm_desc1.input = d_in.ptr;
  sm_desc1.output = d_out.ptr;
  sm_desc1.num_patches = num_patches;
  sm_desc1.hidden_size = hidden;
  sm_desc1.merge_size = merge_size;
  CHECK_OK(onecat_vision_spatial_merge_fp16(&sm_desc1, st));
  std::vector<half> h_got;
  CHECK_COND(d_out.download(h_got, st), "dl merge mode1");
  const ErrorMetrics em1 =
      compare_f64(halves_to_f64(h_in), halves_to_f64(h_got));
  if (!check_metrics("spatial_merge(grouped)", em1, 0.999999, 1e-6)) {
    return false;
  }

  // Mode 2: multi-image row-major 2D grids
  OnecatVisionSpatialMergeDesc sm_desc2 = sm_desc1;
  sm_desc2.grid_hw = d_hw.ptr;
  sm_desc2.cu_seqlens = d_cu.ptr;
  sm_desc2.num_images = static_cast<int32_t>(grids.size());
  CHECK_OK(onecat_vision_spatial_merge_fp16(&sm_desc2, st));
  CHECK_COND(d_out.download(h_got, st), "dl merge mode2");

  std::vector<double> ref(total_elems, 0.0);
  int32_t out_tok = 0;
  for (size_t img = 0; img < grids.size(); ++img) {
    const int32_t gh = grids[img].first;
    const int32_t gw = grids[img].second;
    const int32_t img_start = cu[img];
    for (int32_t bh = 0; bh < gh / merge_size; ++bh) {
      for (int32_t bw = 0; bw < gw / merge_size; ++bw) {
        for (int32_t mh = 0; mh < merge_size; ++mh) {
          for (int32_t mw = 0; mw < merge_size; ++mw) {
            const int32_t sub = mh * merge_size + mw;
            const int32_t src_p =
                img_start + (bh * merge_size + mh) * gw + (bw * merge_size + mw);
            const size_t src_off = static_cast<size_t>(src_p) * hidden;
            const size_t dst_off =
                (static_cast<size_t>(out_tok) * m2 + sub) * hidden;
            for (int32_t d = 0; d < hidden; ++d) {
              ref[dst_off + d] = h_to_f64(h_in[src_off + d]);
            }
          }
        }
        ++out_tok;
      }
    }
  }
  const ErrorMetrics em2 = compare_f64(ref, halves_to_f64(h_got));
  if (!check_metrics("spatial_merge(grid2d,4imgs)", em2, 0.999999, 1e-6)) {
    return false;
  }

  const float us = bench_us(sess, st, 5, 30, [&]() {
    onecat_vision_spatial_merge_fp16(&sm_desc2, st);
  });
  const double bytes = static_cast<double>(total_elems) * sizeof(half) * 2.0;
  std::printf(
      "[PASS] spatial_merge(grouped+grid2d,4imgs) [%d -> %d]: cos=%.7f "
      "max_abs=%.2e nans=%d | %.1f us (%.1f GB/s)\n",
      num_patches, num_patches / m2, em2.cosine, em2.max_abs, em2.nan_count, us,
      (bytes / 1e9) / (us * 1e-6));
  return true;
}

// ============================================================================
// Test 7: Multimodal Vision Embedding Scatter
// ============================================================================

bool test_scatter_embed(OnecatSession sess, OnecatStream st) {
  std::mt19937 rng(7007);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  const int32_t num_vision = 102;
  const int32_t num_text = 256;
  const int32_t hidden = 3584;

  std::vector<half> h_vis(static_cast<size_t>(num_vision) * hidden);
  std::vector<half> h_txt(static_cast<size_t>(num_text) * hidden);
  for (auto& x : h_vis) x = f32_to_h(nd(rng));
  for (auto& x : h_txt) x = f32_to_h(nd(rng));

  // Place 4 non-contiguous image spans inside the text prompt + 1 out-of-range
  // sentinel (-1) that must be safely skipped.
  std::vector<int32_t> h_pos(num_vision);
  int32_t p = 0;
  for (int32_t i = 0; i < 4; ++i) h_pos[p++] = 5 + i;
  for (int32_t i = 0; i < 12; ++i) h_pos[p++] = 20 + i;
  for (int32_t i = 0; i < 30; ++i) h_pos[p++] = 60 + i;
  for (int32_t i = 0; i < 55; ++i) h_pos[p++] = 140 + i;
  h_pos[p++] = -1;  // sentinel

  std::vector<double> ref = halves_to_f64(h_txt);
  for (int32_t v = 0; v < num_vision; ++v) {
    const int32_t dst = h_pos[v];
    if (dst >= 0 && dst < num_text) {
      for (int32_t d = 0; d < hidden; ++d) {
        ref[static_cast<size_t>(dst) * hidden + d] =
            h_to_f64(h_vis[static_cast<size_t>(v) * hidden + d]);
      }
    }
  }

  DevBuf<half> d_vis(sess, h_vis.size()), d_txt(sess, h_txt.size());
  DevBuf<int32_t> d_pos(sess, h_pos.size());
  CHECK_COND(d_vis.upload(h_vis, st) && d_txt.upload(h_txt, st) &&
                 d_pos.upload(h_pos, st),
             "upload scatter");

  CHECK_OK(onecat_vision_scatter_embed_fp16(d_vis.ptr, d_pos.ptr, d_txt.ptr,
                                            num_vision, num_text, hidden, st));
  std::vector<half> h_got;
  CHECK_COND(d_txt.download(h_got, st), "dl scatter");

  const ErrorMetrics em = compare_f64(ref, halves_to_f64(h_got));
  if (!check_metrics("scatter_embed", em, 0.999999, 1e-6)) return false;

  const float us = bench_us(sess, st, 5, 30, [&]() {
    onecat_vision_scatter_embed_fp16(d_vis.ptr, d_pos.ptr, d_txt.ptr,
                                     num_vision, num_text, hidden, st);
  });
  const double bytes =
      static_cast<double>(num_vision - 1) * hidden * sizeof(half) * 2.0;
  std::printf(
      "[PASS] scatter_embed [%d -> %d x %d]: cos=%.7f max_abs=%.2e nans=%d | "
      "%.1f us (%.1f GB/s)\n",
      num_vision, num_text, hidden, em.cosine, em.max_abs, em.nan_count, us,
      (bytes / 1e9) / (us * 1e-6));
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_vision.\n");
    return 1;
  }

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf("=== 1Cat v2 Pure-SM70 Vision Tower Suite on %s (SM %d.%d) ===\n",
                info.name, info.sm_major, info.sm_minor);
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create OnecatSession: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  bool ok = true;
  ok &= test_normalize_patchify(sess, st);
  ok &= test_layernorm(sess, st);
  ok &= test_gelu(sess, st);
  ok &= test_rope_2d(sess, st);
  ok &= test_varlen_sdpa(sess, st);
  ok &= test_spatial_merge(sess, st);
  ok &= test_scatter_embed(sess, st);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_vision FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("=== ALL 7 PURE-SM70 VISION KERNEL TESTS PASSED ===\n");
  return 0;
}
