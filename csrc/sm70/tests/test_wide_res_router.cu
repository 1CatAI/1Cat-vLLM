// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Real-V100 FP64-Reference Precision & Microbenchmark Suite
// for L2 Pure-SM70 Multi-Stream Wide Residual, Clamped-ReLU2 & Sigmoid-Bias
// Top-K Router Kernels (`csrc/sm70/kernels/norm_quant/wide_res.cu`).
//
// Validates all 5 C ABI kernels against CPU FP64 references across production
// shapes, in-place aliasing, tail/fallback shapes, NaN/tie-break edge cases,
// and reports V100 microbenchmark latency (us) and effective HBM bandwidth.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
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

#define CHECK_ERR(expr, expected)                                             \
  do {                                                                        \
    OnecatStatus _st = (expr);                                                \
    if (_st != (expected)) {                                                  \
      std::fprintf(stderr,                                                    \
                   "[FAIL] %s:%d: %s -> status=%d expected=%d err='%s'\n",    \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),          \
                   static_cast<int>(expected), onecat_last_error());          \
      ++g_failures;                                                           \
      return false;                                                           \
    }                                                                         \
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
inline half raw_bits_to_h(uint16_t bits) {
  half h;
  std::memcpy(&h, &bits, sizeof(h));
  return h;
}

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
  double max_rel = 0.0;
  double rms_err = 0.0;
  double cosine = 1.0;
  int nan_count = 0;
};

ErrorMetrics compare_f64(const std::vector<double>& ref,
                         const std::vector<double>& got) {
  ErrorMetrics em{};
  double dot = 0.0;
  double nr = 0.0;
  double ng = 0.0;
  double sq_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++em.nan_count;
      continue;
    }
    const double d = std::abs(ref[i] - got[i]);
    if (d > em.max_abs) em.max_abs = d;
    const double denom_r = std::max(std::abs(ref[i]), 1e-3);
    const double rel = d / denom_r;
    if (rel > em.max_rel) em.max_rel = rel;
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

bool check_metrics(const char* name, const ErrorMetrics& em, double min_cos,
                   double max_abs_tol) {
  if (em.nan_count != 0 || em.cosine < min_cos || em.max_abs > max_abs_tol) {
    std::fprintf(stderr,
                 "[FAIL] %s: cos=%.7f (min %.7f) max_abs=%.4e (tol %.4e) "
                 "max_rel=%.4e rms=%.4e nans=%d\n",
                 name, em.cosine, min_cos, em.max_abs, max_abs_tol, em.max_rel,
                 em.rms_err, em.nan_count);
    ++g_failures;
    return false;
  }
  return true;
}

std::vector<half> rand_fp16(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<half> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = f32_to_h(dist(rng));
  }
  return out;
}

std::vector<float> rand_fp32(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = dist(rng);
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

// ============================================================================
// 1. Wide Residual Init Tests + Microbenchmark
// ============================================================================

bool run_wide_res_init_case(OnecatSession sess, OnecatStream st,
                            const char* label, int32_t num_tokens,
                            int32_t num_streams, int32_t hidden_size,
                            uint32_t seed, bool do_bench) {
  const auto h_in =
      rand_fp16(static_cast<size_t>(num_tokens) * hidden_size, seed, -2.0f, 2.0f);
  std::vector<double> ref(static_cast<size_t>(num_tokens) * num_streams *
                          hidden_size);
  for (int32_t t = 0; t < num_tokens; ++t) {
    for (int32_t s = 0; s < num_streams; ++s) {
      for (int32_t c = 0; c < hidden_size; ++c) {
        ref[(static_cast<size_t>(t) * num_streams + s) * hidden_size + c] =
            h_to_f64(h_in[static_cast<size_t>(t) * hidden_size + c]);
      }
    }
  }

  DevBuf<half> d_in(sess, h_in.size());
  DevBuf<half> d_out(sess, ref.size());
  CHECK_COND(d_in.upload(h_in, st), "upload wide_res_init");
  CHECK_OK(onecat_wide_res_init_fp16(d_in.ptr, d_out.ptr, num_tokens,
                                     num_streams, hidden_size, st));
  std::vector<half> h_got;
  CHECK_COND(d_out.download(h_got, st), "download wide_res_init");

  const ErrorMetrics em = compare_f64(ref, halves_to_f64(h_got));
  if (!check_metrics(label, em, 1.0, 0.0)) return false;

  if (do_bench) {
    const float us = bench_us(sess, st, 20, 200, [&]() {
      onecat_wide_res_init_fp16(d_in.ptr, d_out.ptr, num_tokens, num_streams,
                                hidden_size, st);
    });
    const double bytes =
        static_cast<double>(num_tokens) * hidden_size * (1 + num_streams) * 2.0;
    std::printf(
        "[PASS] %s [M=%d, S=%d, H=%d]: cos=%.7f max_abs=%.2e | %.2f us "
        "(%.1f GB/s)\n",
        label, num_tokens, num_streams, hidden_size, em.cosine, em.max_abs, us,
        (bytes / 1e9) / (us * 1e-6));
  } else {
    std::printf("[PASS] %s [M=%d, S=%d, H=%d]: cos=%.7f max_abs=%.2e\n", label,
                num_tokens, num_streams, hidden_size, em.cosine, em.max_abs);
  }
  return true;
}

bool test_wide_res_init(OnecatSession sess, OnecatStream st) {
  bool ok = true;
  ok &= run_wide_res_init_case(sess, st, "wide_res_init_vec8", 4, 3, 3072, 101,
                               true);
  ok &= run_wide_res_init_case(sess, st, "wide_res_init_tail", 3, 5, 133, 102,
                               false);
  CHECK_OK(onecat_wide_res_init_fp16(nullptr, nullptr, 0, 3, 3072, st));
  return ok;
}

// ============================================================================
// 2. Wide Residual Fused Write + Dual-Read RMSNorm Tests + Microbenchmark
// ============================================================================

struct WideResCase {
  const char* label;
  int32_t num_tokens;
  int32_t num_streams;
  int32_t hidden_size;
  bool has_write;
  bool has_extra;
  bool in_place;
  bool has_read1;
  bool has_read2;
  uint32_t seed;
  bool do_bench;
};

bool run_wide_res_case(OnecatSession sess, OnecatStream st,
                       const WideResCase& cfg) {
  const size_t stream_elems = static_cast<size_t>(cfg.num_tokens) *
                              cfg.num_streams * cfg.hidden_size;
  const size_t tok_elems =
      static_cast<size_t>(cfg.num_tokens) * cfg.hidden_size;

  const auto h_streams = rand_fp16(stream_elems, cfg.seed + 1, -1.5f, 1.5f);
  const auto h_upd = rand_fp16(tok_elems, cfg.seed + 2, -1.0f, 1.0f);
  const auto h_extra = rand_fp16(tok_elems, cfg.seed + 3, -0.5f, 0.5f);
  const auto h_wlogit = rand_fp32(cfg.num_streams, cfg.seed + 4, -2.0f, 2.0f);
  const auto h_rlogit = rand_fp32(cfg.num_streams, cfg.seed + 5, -2.0f, 2.0f);
  const auto h_rd1 = rand_fp32(cfg.num_streams, cfg.seed + 6, -2.0f, 2.0f);
  const auto h_rd2 = rand_fp32(cfg.num_streams, cfg.seed + 7, -2.0f, 2.0f);
  const auto h_nw1 = rand_fp16(cfg.hidden_size, cfg.seed + 8, 0.5f, 1.5f);
  const auto h_nw2 = rand_fp16(cfg.hidden_size, cfg.seed + 9, 0.5f, 1.5f);

  const float max_forget = 0.1f;
  const float eps1 = 1e-5f;
  const float eps2 = 2e-5f;

  // CPU FP64 Reference (exact mathematical formula matching wide_residual.py).
  std::vector<double> ref_streams(stream_elems);
  std::vector<double> ref_out1(tok_elems, 0.0);
  std::vector<double> ref_out2(tok_elems, 0.0);

  std::vector<double> w_f64(cfg.num_streams, 0.0);
  std::vector<double> r_f64(cfg.num_streams, 0.0);
  std::vector<double> f1_f64(cfg.num_streams, 0.0);
  std::vector<double> f2_f64(cfg.num_streams, 0.0);
  for (int32_t s = 0; s < cfg.num_streams; ++s) {
    w_f64[s] = 2.0 / (1.0 + std::exp(-static_cast<double>(h_wlogit[s])));
    r_f64[s] = 1.0 - static_cast<double>(max_forget) /
                         (1.0 + std::exp(static_cast<double>(h_rlogit[s])));
    f1_f64[s] = h_to_f64(
        f32_to_h(static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(h_rd1[s]))))));
    f2_f64[s] = h_to_f64(
        f32_to_h(static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(h_rd2[s]))))));
  }

  for (int32_t t = 0; t < cfg.num_tokens; ++t) {
    std::vector<double> mix1(cfg.hidden_size, 0.0);
    std::vector<double> mix2(cfg.hidden_size, 0.0);
    for (int32_t c = 0; c < cfg.hidden_size; ++c) {
      double u = 0.0;
      if (cfg.has_write) {
        u = h_to_f64(h_upd[static_cast<size_t>(t) * cfg.hidden_size + c]);
        if (cfg.has_extra) {
          u += h_to_f64(h_extra[static_cast<size_t>(t) * cfg.hidden_size + c]);
        }
      }
      for (int32_t s = 0; s < cfg.num_streams; ++s) {
        const size_t off =
            (static_cast<size_t>(t) * cfg.num_streams + s) * cfg.hidden_size +
            c;
        double x = h_to_f64(h_streams[off]);
        if (cfg.has_write) {
          x = h_to_f64(f32_to_h(static_cast<float>(x * r_f64[s] + u * w_f64[s])));
        }
        ref_streams[off] = x;
        if (cfg.has_read1) mix1[c] += f1_f64[s] * x;
        if (cfg.has_read2) mix2[c] += f2_f64[s] * x;
      }
    }
    if (cfg.has_read1) {
      double ss = 0.0;
      for (int32_t c = 0; c < cfg.hidden_size; ++c) {
        mix1[c] = h_to_f64(f32_to_h(static_cast<float>(mix1[c])));
        ss += mix1[c] * mix1[c];
      }
      const double inv =
          1.0 / std::sqrt(ss / static_cast<double>(cfg.hidden_size) +
                          static_cast<double>(eps1));
      for (int32_t c = 0; c < cfg.hidden_size; ++c) {
        ref_out1[static_cast<size_t>(t) * cfg.hidden_size + c] =
            mix1[c] * inv * h_to_f64(h_nw1[c]);
      }
    }
    if (cfg.has_read2) {
      double ss = 0.0;
      for (int32_t c = 0; c < cfg.hidden_size; ++c) {
        mix2[c] = h_to_f64(f32_to_h(static_cast<float>(mix2[c])));
        ss += mix2[c] * mix2[c];
      }
      const double inv =
          1.0 / std::sqrt(ss / static_cast<double>(cfg.hidden_size) +
                          static_cast<double>(eps2));
      for (int32_t c = 0; c < cfg.hidden_size; ++c) {
        ref_out2[static_cast<size_t>(t) * cfg.hidden_size + c] =
            mix2[c] * inv * h_to_f64(h_nw2[c]);
      }
    }
  }

  DevBuf<half> d_streams_in(sess, stream_elems);
  DevBuf<half> d_streams_out(sess, cfg.in_place ? 0 : stream_elems);
  DevBuf<half> d_upd(sess, tok_elems);
  DevBuf<half> d_extra(sess, tok_elems);
  DevBuf<float> d_wlogit(sess, cfg.num_streams);
  DevBuf<float> d_rlogit(sess, cfg.num_streams);
  DevBuf<float> d_rd1(sess, cfg.num_streams);
  DevBuf<float> d_rd2(sess, cfg.num_streams);
  DevBuf<half> d_nw1(sess, cfg.hidden_size);
  DevBuf<half> d_nw2(sess, cfg.hidden_size);
  DevBuf<half> d_out1(sess, tok_elems);
  DevBuf<half> d_out2(sess, tok_elems);

  CHECK_COND(d_streams_in.upload(h_streams, st) && d_upd.upload(h_upd, st) &&
                 d_extra.upload(h_extra, st) && d_wlogit.upload(h_wlogit, st) &&
                 d_rlogit.upload(h_rlogit, st) && d_rd1.upload(h_rd1, st) &&
                 d_rd2.upload(h_rd2, st) && d_nw1.upload(h_nw1, st) &&
                 d_nw2.upload(h_nw2, st),
             "upload wide_res");

  OnecatWideResDesc desc{};
  desc.streams_in = d_streams_in.ptr;
  desc.streams_out =
      cfg.has_write ? (cfg.in_place ? d_streams_in.ptr : d_streams_out.ptr)
                    : nullptr;
  desc.update = cfg.has_write ? d_upd.ptr : nullptr;
  desc.extra_update = (cfg.has_write && cfg.has_extra) ? d_extra.ptr : nullptr;
  desc.write_logit = cfg.has_write ? d_wlogit.ptr : nullptr;
  desc.retention_logit = cfg.has_write ? d_rlogit.ptr : nullptr;
  desc.read_logit1 = cfg.has_read1 ? d_rd1.ptr : nullptr;
  desc.norm_weight1 = cfg.has_read1 ? d_nw1.ptr : nullptr;
  desc.out1 = cfg.has_read1 ? d_out1.ptr : nullptr;
  desc.read_logit2 = cfg.has_read2 ? d_rd2.ptr : nullptr;
  desc.norm_weight2 = cfg.has_read2 ? d_nw2.ptr : nullptr;
  desc.out2 = cfg.has_read2 ? d_out2.ptr : nullptr;
  desc.num_tokens = cfg.num_tokens;
  desc.num_streams = cfg.num_streams;
  desc.hidden_size = cfg.hidden_size;
  desc.max_forget = max_forget;
  desc.eps1 = eps1;
  desc.eps2 = eps2;

  CHECK_OK(onecat_wide_res_write_read_rmsnorm_fp16(&desc, st));

  ErrorMetrics em_s{};
  ErrorMetrics em_1{};
  ErrorMetrics em_2{};
  if (cfg.has_write) {
    std::vector<half> h_got_s;
    const DevBuf<half>& out_buf = cfg.in_place ? d_streams_in : d_streams_out;
    CHECK_COND(out_buf.download(h_got_s, st), "dl wide_res streams");
    em_s = compare_f64(ref_streams, halves_to_f64(h_got_s));
    if (!check_metrics(cfg.label, em_s, 0.99999, 5e-3)) return false;
  }
  if (cfg.has_read1) {
    std::vector<half> h_got1;
    CHECK_COND(d_out1.download(h_got1, st), "dl wide_res out1");
    em_1 = compare_f64(ref_out1, halves_to_f64(h_got1));
    if (!check_metrics(cfg.label, em_1, 0.99999, 8e-3)) return false;
  }
  if (cfg.has_read2) {
    std::vector<half> h_got2;
    CHECK_COND(d_out2.download(h_got2, st), "dl wide_res out2");
    em_2 = compare_f64(ref_out2, halves_to_f64(h_got2));
    if (!check_metrics(cfg.label, em_2, 0.99999, 8e-3)) return false;
  }

  if (cfg.do_bench) {
    // Re-upload clean finite input before timing repeated in-place runs.
    if (cfg.in_place) {
      CHECK_COND(d_streams_in.upload(h_streams, st), "reupload wide_res");
    }
    const float us = bench_us(sess, st, 20, 200, [&]() {
      onecat_wide_res_write_read_rmsnorm_fp16(&desc, st);
    });
    double bytes = static_cast<double>(stream_elems) * 2.0;
    if (cfg.has_write) {
      bytes += static_cast<double>(stream_elems) * 2.0 +
               static_cast<double>(tok_elems) * 2.0;
      if (cfg.has_extra) bytes += static_cast<double>(tok_elems) * 2.0;
    }
    if (cfg.has_read1) {
      bytes += static_cast<double>(tok_elems + cfg.hidden_size) * 2.0;
    }
    if (cfg.has_read2) {
      bytes += static_cast<double>(tok_elems + cfg.hidden_size) * 2.0;
    }
    std::printf(
        "[PASS] %s [M=%d, S=%d, H=%d]: s_err=%.2e o1_err=%.2e o2_err=%.2e | "
        "%.2f us (%.1f GB/s)\n",
        cfg.label, cfg.num_tokens, cfg.num_streams, cfg.hidden_size,
        em_s.max_abs, em_1.max_abs, em_2.max_abs, us,
        (bytes / 1e9) / (us * 1e-6));
  } else {
    std::printf(
        "[PASS] %s [M=%d, S=%d, H=%d]: s_err=%.2e o1_err=%.2e o2_err=%.2e\n",
        cfg.label, cfg.num_tokens, cfg.num_streams, cfg.hidden_size,
        em_s.max_abs, em_1.max_abs, em_2.max_abs);
  }
  return true;
}

bool test_wide_res_write_read_rmsnorm(OnecatSession sess, OnecatStream st) {
  const WideResCase cases[] = {
      {"wide_res_w_dual_oop_m4", 4, 3, 3072, true, false, false, true, true,
       201, true},
      {"wide_res_w_extra_dual_inplace_m4", 4, 3, 3072, true, true, true, true,
       true, 202, true},
      {"wide_res_w_dual_inplace_m1", 1, 3, 3072, true, false, true, true, true,
       203, true},
      {"wide_res_write_only", 4, 3, 3072, true, false, true, false, false, 204,
       false},
      {"wide_res_read1_only", 4, 3, 3072, false, false, false, true, false, 205,
       false},
      {"wide_res_read2_only_slot", 4, 3, 3072, false, false, false, false, true,
       206, false},
      {"wide_res_h2048_s4", 4, 4, 2048, true, true, true, true, true, 207,
       false},
      {"wide_res_h4096_s2", 4, 2, 4096, true, false, false, true, true, 208,
       false},
      {"wide_res_generic_h5120_inplace", 3, 3, 5120, true, true, true, true,
       true, 209, false},
      {"wide_res_generic_h137_s8", 3, 8, 137, true, false, false, true, true,
       210, false},
  };
  bool ok = true;
  for (const auto& c : cases) {
    ok &= run_wide_res_case(sess, st, c);
  }
  return ok;
}

// ============================================================================
// 3. Clamped Squared-ReLU Activation Tests + Microbenchmark
// ============================================================================

bool test_clamped_relu2(OnecatSession sess, OnecatStream st) {
  auto run_case = [&](const char* label, int64_t numel, float clamp_scale,
                      bool in_place, bool test_nan, uint32_t seed,
                      bool do_bench) -> bool {
    auto h_in =
        rand_fp16(static_cast<size_t>(numel), seed, -15.0f, 25.0f);
    if (test_nan && numel >= 16) {
      h_in[0] = raw_bits_to_h(0x7E00u);  // canonical FP16 qNaN
      h_in[7] = raw_bits_to_h(0x7E00u);
      h_in[1] = f32_to_h(-0.0f);
      h_in[2] = f32_to_h(0.0f);
      h_in[3] = f32_to_h(-100.0f);
      h_in[4] = f32_to_h(100.0f);
    }

    std::vector<double> ref_finite;
    std::vector<size_t> finite_idx;
    std::vector<size_t> nan_idx;
    ref_finite.reserve(static_cast<size_t>(numel));
    finite_idx.reserve(static_cast<size_t>(numel));
    for (int64_t i = 0; i < numel; ++i) {
      const double x = h_to_f64(h_in[static_cast<size_t>(i)]);
      if (std::isnan(x)) {
        nan_idx.push_back(static_cast<size_t>(i));
      } else {
        const double clamped =
            (clamp_scale > 0.0f)
                ? (static_cast<double>(clamp_scale) *
                   std::tanh(x / static_cast<double>(clamp_scale)))
                : x;
        const double r = std::max(0.0, clamped);
        ref_finite.push_back(r * r);
        finite_idx.push_back(static_cast<size_t>(i));
      }
    }

    DevBuf<half> d_in(sess, static_cast<size_t>(numel));
    DevBuf<half> d_out(sess, in_place ? 0 : static_cast<size_t>(numel));
    CHECK_COND(d_in.upload(h_in, st), "upload clamped_relu2");
    void* out_ptr = in_place ? d_in.ptr : d_out.ptr;
    CHECK_OK(onecat_clamped_relu2_fp16(d_in.ptr, out_ptr, numel, clamp_scale,
                                       st));

    std::vector<half> h_got;
    CHECK_COND((in_place ? d_in : d_out).download(h_got, st),
               "download clamped_relu2");

    for (size_t idx : nan_idx) {
      CHECK_COND(std::isnan(__half2float(h_got[idx])),
                 "clamped_relu2 failed to propagate NaN");
    }
    std::vector<double> got_finite(finite_idx.size());
    for (size_t k = 0; k < finite_idx.size(); ++k) {
      got_finite[k] = h_to_f64(h_got[finite_idx[k]]);
    }
    const ErrorMetrics em = compare_f64(ref_finite, got_finite);
    // Output magnitudes can reach clamp_scale^2 (~100), where 1 FP16 ULP is
    // 0.0625; check relative error + cosine.
    if (em.nan_count != 0 || em.cosine < 0.99999 || em.max_rel > 5e-3) {
      std::fprintf(stderr,
                   "[FAIL] %s: cos=%.7f max_abs=%.4e max_rel=%.4e nans=%d\n",
                   label, em.cosine, em.max_abs, em.max_rel, em.nan_count);
      ++g_failures;
      return false;
    }

    if (do_bench) {
      if (in_place) CHECK_COND(d_in.upload(h_in, st), "reupload clamped_relu2");
      const float us = bench_us(sess, st, 20, 200, [&]() {
        onecat_clamped_relu2_fp16(d_in.ptr, out_ptr, numel, clamp_scale, st);
      });
      const double bytes = static_cast<double>(numel) * sizeof(half) * 2.0;
      std::printf(
          "[PASS] %s [N=%lld, scale=%.1f]: cos=%.7f max_rel=%.2e | %.2f us "
          "(%.1f GB/s)\n",
          label, static_cast<long long>(numel), clamp_scale, em.cosine,
          em.max_rel, us, (bytes / 1e9) / (us * 1e-6));
    } else {
      std::printf("[PASS] %s [N=%lld, scale=%.1f]: cos=%.7f max_rel=%.2e\n",
                  label, static_cast<long long>(numel), clamp_scale, em.cosine,
                  em.max_rel);
    }
    return true;
  };

  bool ok = true;
  ok &= run_case("clamped_relu2_oop_64k", 4LL * 16384LL, 10.0f, false, true,
                 301, true);
  ok &= run_case("clamped_relu2_inplace_64k", 4LL * 16384LL, 10.0f, true, false,
                 302, true);
  ok &= run_case("clamped_relu2_tail_unclamped", 1003LL, 0.0f, false, true, 303,
                 false);
  ok &= run_case("clamped_relu2_small_unaligned_count", 5LL, 7.5f, true, false,
                 304, false);
  ok &= run_case("clamped_relu2_large_8m", 512LL * 16384LL, 10.0f, false, false,
                 305, true);
  CHECK_OK(onecat_clamped_relu2_fp16(nullptr, nullptr, 0, 10.0f, st));
  return ok;
}

// ============================================================================
// 4 & 5. Sigmoid-Bias Top-K Router & Fused FP16 Gate Router Tests + Benchmark
// ============================================================================

void cpu_sigmoid_bias_topk_f64(const std::vector<double>& logits,
                               const std::vector<float>* biases,
                               int32_t num_tokens, int32_t num_experts,
                               int32_t top_k, float routed_scale,
                               bool bias_on_logits,
                               std::vector<int32_t>& ref_ids,
                               std::vector<double>& ref_weights) {
  ref_ids.resize(static_cast<size_t>(num_tokens) * top_k);
  ref_weights.resize(static_cast<size_t>(num_tokens) * top_k);
  std::vector<int32_t> order(num_experts);
  std::vector<double> scores(num_experts);
  std::vector<double> keys(num_experts);

  for (int32_t t = 0; t < num_tokens; ++t) {
    for (int32_t e = 0; e < num_experts; ++e) {
      const double lg = logits[static_cast<size_t>(t) * num_experts + e];
      const double sc = 1.0 / (1.0 + std::exp(-lg));
      const double b = (biases != nullptr) ? static_cast<double>((*biases)[e])
                                           : 0.0;
      double k = bias_on_logits ? (lg + b) : (sc + b);
      if (std::isnan(k)) k = std::numeric_limits<double>::infinity();
      if (k == 0.0) k = 0.0;
      scores[e] = sc;
      keys[e] = k;
      order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      if (keys[a] != keys[b]) return keys[a] > keys[b];
      return a < b;
    });
    double w_sum = 0.0;
    for (int32_t j = 0; j < top_k; ++j) {
      const int32_t eid = order[j];
      ref_ids[static_cast<size_t>(t) * top_k + j] = eid;
      w_sum += scores[eid];
    }
    for (int32_t j = 0; j < top_k; ++j) {
      const int32_t eid = order[j];
      ref_weights[static_cast<size_t>(t) * top_k + j] =
          (w_sum > 0.0)
              ? ((scores[eid] / w_sum) * static_cast<double>(routed_scale))
              : 0.0;
    }
  }
}

bool verify_router_outputs(const char* label,
                           const std::vector<int32_t>& ref_ids,
                           const std::vector<double>& ref_w,
                           const std::vector<int32_t>& got_ids,
                           const std::vector<float>& got_w,
                           double max_w_tol) {
  if (ref_ids.size() != got_ids.size() || ref_w.size() != got_w.size()) {
    std::fprintf(stderr, "[FAIL] %s: output size mismatch\n", label);
    ++g_failures;
    return false;
  }
  int id_mismatches = 0;
  double max_abs_w = 0.0;
  for (size_t i = 0; i < ref_ids.size(); ++i) {
    if (ref_ids[i] != got_ids[i]) {
      if (id_mismatches < 5) {
        std::fprintf(stderr, "[FAIL] %s: idx=%zu id got=%d ref=%d\n", label, i,
                     got_ids[i], ref_ids[i]);
      }
      ++id_mismatches;
    }
    const double dw = std::abs(ref_w[i] - static_cast<double>(got_w[i]));
    if (!std::isfinite(got_w[i]) && !std::isnan(ref_w[i])) {
      std::fprintf(stderr, "[FAIL] %s: unexpected non-finite weight at %zu\n",
                   label, i);
      ++g_failures;
      return false;
    }
    if (std::isfinite(dw) && dw > max_abs_w) max_abs_w = dw;
  }
  if (id_mismatches > 0 || max_abs_w > max_w_tol) {
    std::fprintf(stderr,
                 "[FAIL] %s: id_mismatches=%d max_abs_w=%.4e (tol %.4e)\n",
                 label, id_mismatches, max_abs_w, max_w_tol);
    ++g_failures;
    return false;
  }
  return true;
}

bool test_moe_sigmoid_bias_topk_fp32(OnecatSession sess, OnecatStream st) {
  auto run_case = [&](const char* label, int32_t num_tokens,
                      int32_t num_experts, int32_t top_k, float routed_scale,
                      bool has_bias, bool bias_on_logits, bool inject_ties_nan,
                      uint32_t seed, bool do_bench) -> bool {
    auto h_logits = rand_fp32(static_cast<size_t>(num_tokens) * num_experts,
                              seed, -4.0f, 4.0f);
    auto h_bias = rand_fp32(num_experts, seed + 17, -0.3f, 0.3f);

    if (inject_ties_nan && num_tokens >= 2 && num_experts >= 512) {
      // Row 0: exact ties across distant experts + explicit NaNs.
      for (int32_t e = 0; e < num_experts; ++e) h_logits[e] = -2.0f;
      if (has_bias) {
        for (int32_t e = 0; e < num_experts; ++e) h_bias[e] = 0.0f;
      }
      const int32_t tie_ids[] = {400, 12, 255, 3, 511, 77};
      for (int32_t id : tie_ids) h_logits[id] = 1.25f;
      h_logits[300] = std::numeric_limits<float>::quiet_NaN();
      h_logits[5] = std::numeric_limits<float>::quiet_NaN();
      // Row 1: -0.0f vs +0.0f tie-break.
      const size_t r1 = static_cast<size_t>(num_experts);
      for (int32_t e = 0; e < num_experts; ++e) h_logits[r1 + e] = -5.0f;
      h_logits[r1 + 9] = -0.0f;
      h_logits[r1 + 42] = +0.0f;
      h_logits[r1 + 2] = +0.0f;
    }

    std::vector<double> logits_f64(h_logits.size());
    for (size_t i = 0; i < h_logits.size(); ++i) {
      logits_f64[i] = static_cast<double>(h_logits[i]);
    }
    std::vector<int32_t> ref_ids;
    std::vector<double> ref_w;
    cpu_sigmoid_bias_topk_f64(logits_f64, has_bias ? &h_bias : nullptr,
                              num_tokens, num_experts, top_k, routed_scale,
                              bias_on_logits, ref_ids, ref_w);

    DevBuf<float> d_logits(sess, h_logits.size());
    DevBuf<float> d_bias(sess, has_bias ? num_experts : 0);
    DevBuf<int32_t> d_ids(sess, ref_ids.size());
    DevBuf<float> d_w(sess, ref_w.size());
    CHECK_COND(d_logits.upload(h_logits, st) &&
                   (!has_bias || d_bias.upload(h_bias, st)),
               "upload sigmoid_bias_topk");

    OnecatMoeSigmoidTopkDesc desc{};
    desc.logits_fp32 = d_logits.ptr;
    desc.router_biases = has_bias ? d_bias.ptr : nullptr;
    desc.out_topk_ids = d_ids.ptr;
    desc.out_topk_weights = d_w.ptr;
    desc.num_tokens = num_tokens;
    desc.num_experts = num_experts;
    desc.top_k = top_k;
    desc.routed_scale = routed_scale;
    desc.bias_on_logits = bias_on_logits;

    CHECK_OK(onecat_moe_sigmoid_bias_topk_fp32(&desc, st));

    std::vector<int32_t> got_ids;
    std::vector<float> got_w;
    CHECK_COND(d_ids.download(got_ids, st) && d_w.download(got_w, st),
               "dl sigmoid_bias_topk");

    if (inject_ties_nan) {
      // For row 0 with NaNs, verify deterministic ID order: NaNs (5, 300) first,
      // then tied experts (3, 12, 77, 255, 400, 511) in ascending ID order.
      const int32_t expected_prefix[] = {5, 300, 3, 12, 77, 255, 400, 511};
      for (int j = 0; j < 8; ++j) {
        CHECK_COND(got_ids[j] == expected_prefix[j],
                   "tie/NaN deterministic order mismatch");
      }
      // For row 1: experts {2, 9, 42} tied at 0.0 -> ascending order.
      CHECK_COND(got_ids[top_k + 0] == 2 && got_ids[top_k + 1] == 9 &&
                     got_ids[top_k + 2] == 42,
                 "-0.0/+0.0 tie-break order mismatch");
      std::printf("[PASS] %s [M=%d, E=%d, K=%d]: NaN & tie-break exact match\n",
                  label, num_tokens, num_experts, top_k);
      return true;
    }

    if (!verify_router_outputs(label, ref_ids, ref_w, got_ids, got_w, 1e-5)) {
      return false;
    }

    if (do_bench) {
      const float us = bench_us(sess, st, 20, 200, [&]() {
        onecat_moe_sigmoid_bias_topk_fp32(&desc, st);
      });
      std::printf("[PASS] %s [M=%d, E=%d, K=%d]: exact IDs | %.2f us\n", label,
                  num_tokens, num_experts, top_k, us);
    } else {
      std::printf("[PASS] %s [M=%d, E=%d, K=%d]: exact IDs\n", label,
                  num_tokens, num_experts, top_k);
    }
    return true;
  };

  bool ok = true;
  ok &= run_case("sigmoid_topk_score_m4_e512_k10", 4, 512, 10, 3.16f, true,
                 false, false, 401, true);
  ok &= run_case("sigmoid_topk_logit_m4_e512_k10", 4, 512, 10, 3.16f, true,
                 true, false, 402, true);
  ok &= run_case("sigmoid_topk_nobias_e512_k10", 4, 512, 10, 3.16f, false,
                 false, false, 403, false);
  ok &= run_case("sigmoid_topk_e128_k4", 8, 128, 4, 2.5f, true, false, false,
                 404, false);
  ok &= run_case("sigmoid_topk_e1024_k32", 4, 1024, 32, 1.0f, true, true, false,
                 405, false);
  ok &= run_case("sigmoid_topk_generic_e1536_k8", 4, 1536, 8, 3.16f, true,
                 false, false, 406, false);
  ok &= run_case("sigmoid_topk_ties_and_nan", 2, 512, 10, 3.16f, true, true,
                 true, 407, false);
  ok &= run_case("sigmoid_topk_prefill_m512_e512_k10", 512, 512, 10, 3.16f,
                 true, false, false, 408, true);
  return ok;
}

bool test_moe_gate_sigmoid_bias_topk_fp16(OnecatSession sess, OnecatStream st) {
  auto run_case = [&](const char* label, int32_t num_tokens,
                      int32_t hidden_size, int32_t num_experts, int32_t top_k,
                      float routed_scale, bool bias_on_logits, uint32_t seed,
                      bool do_bench) -> bool {
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(hidden_size));
    const auto h_x = rand_fp16(static_cast<size_t>(num_tokens) * hidden_size,
                               seed + 1, -1.0f, 1.0f);
    const auto h_w = rand_fp16(static_cast<size_t>(num_experts) * hidden_size,
                               seed + 2, -2.0f * w_scale, 2.0f * w_scale);
    const auto h_bias = rand_fp32(num_experts, seed + 3, -0.25f, 0.25f);

    // CPU FP64 reference gate GEMM + sigmoid-bias Top-K.
    std::vector<double> ref_logits(static_cast<size_t>(num_tokens) *
                                   num_experts);
    for (int32_t t = 0; t < num_tokens; ++t) {
      for (int32_t e = 0; e < num_experts; ++e) {
        double acc = 0.0;
        for (int32_t k = 0; k < hidden_size; ++k) {
          acc += h_to_f64(h_x[static_cast<size_t>(t) * hidden_size + k]) *
                 h_to_f64(h_w[static_cast<size_t>(e) * hidden_size + k]);
        }
        ref_logits[static_cast<size_t>(t) * num_experts + e] = acc;
      }
    }
    std::vector<int32_t> ref_ids;
    std::vector<double> ref_w;
    cpu_sigmoid_bias_topk_f64(ref_logits, &h_bias, num_tokens, num_experts,
                              top_k, routed_scale, bias_on_logits, ref_ids,
                              ref_w);

    DevBuf<half> d_x(sess, h_x.size());
    DevBuf<half> d_w(sess, h_w.size());
    DevBuf<float> d_bias(sess, h_bias.size());
    DevBuf<float> d_scratch(sess,
                            static_cast<size_t>(num_tokens) * num_experts);
    DevBuf<int32_t> d_ids_a(sess, ref_ids.size());
    DevBuf<float> d_wt_a(sess, ref_w.size());
    DevBuf<int32_t> d_ids_b(sess, ref_ids.size());
    DevBuf<float> d_wt_b(sess, ref_w.size());

    CHECK_COND(d_x.upload(h_x, st) && d_w.upload(h_w, st) &&
                   d_bias.upload(h_bias, st),
               "upload gate_sigmoid_topk");

    // Path A: High-occupancy 2D split-E GEMV with logits_scratch.
    OnecatMoeSigmoidTopkDesc desc_a{};
    desc_a.hidden_fp16 = d_x.ptr;
    desc_a.gate_weight_fp16 = d_w.ptr;
    desc_a.router_biases = d_bias.ptr;
    desc_a.logits_scratch = d_scratch.ptr;
    desc_a.out_topk_ids = d_ids_a.ptr;
    desc_a.out_topk_weights = d_wt_a.ptr;
    desc_a.num_tokens = num_tokens;
    desc_a.hidden_size = hidden_size;
    desc_a.num_experts = num_experts;
    desc_a.top_k = top_k;
    desc_a.routed_scale = routed_scale;
    desc_a.bias_on_logits = bias_on_logits;
    CHECK_OK(onecat_moe_gate_sigmoid_bias_topk_fp16(&desc_a, st));

    // Path B: Zero-workspace single-CTA fallback (logits_scratch == nullptr).
    OnecatMoeSigmoidTopkDesc desc_b = desc_a;
    desc_b.logits_scratch = nullptr;
    desc_b.out_topk_ids = d_ids_b.ptr;
    desc_b.out_topk_weights = d_wt_b.ptr;
    CHECK_OK(onecat_moe_gate_sigmoid_bias_topk_fp16(&desc_b, st));

    std::vector<int32_t> got_ids_a;
    std::vector<float> got_wt_a;
    std::vector<int32_t> got_ids_b;
    std::vector<float> got_wt_b;
    CHECK_COND(d_ids_a.download(got_ids_a, st) &&
                   d_wt_a.download(got_wt_a, st) &&
                   d_ids_b.download(got_ids_b, st) &&
                   d_wt_b.download(got_wt_b, st),
               "dl gate_sigmoid_topk");

    if (!verify_router_outputs(label, ref_ids, ref_w, got_ids_a, got_wt_a,
                               2e-4)) {
      return false;
    }
    if (!verify_router_outputs(label, ref_ids, ref_w, got_ids_b, got_wt_b,
                               2e-4)) {
      return false;
    }
    CHECK_COND(got_ids_a == got_ids_b,
               "gate scratch path and zero-workspace path ID mismatch");

    if (do_bench) {
      const float us_a = bench_us(sess, st, 20, 200, [&]() {
        onecat_moe_gate_sigmoid_bias_topk_fp16(&desc_a, st);
      });
      const float us_b = bench_us(sess, st, 20, 200, [&]() {
        onecat_moe_gate_sigmoid_bias_topk_fp16(&desc_b, st);
      });
      const double w_bytes =
          static_cast<double>(num_experts) * hidden_size * sizeof(half);
      std::printf(
          "[PASS] %s [M=%d, H=%d, E=%d, K=%d]: exact IDs (scratch+zero-ws) | "
          "scratch=%.2f us (%.1f GB/s), zero-ws=%.2f us\n",
          label, num_tokens, hidden_size, num_experts, top_k, us_a,
          (w_bytes / 1e9) / (us_a * 1e-6), us_b);
    } else {
      std::printf(
          "[PASS] %s [M=%d, H=%d, E=%d, K=%d]: exact IDs (scratch+zero-ws)\n",
          label, num_tokens, hidden_size, num_experts, top_k);
    }
    return true;
  };

  bool ok = true;
  ok &= run_case("gate_topk_score_m4_h3072_e512", 4, 3072, 512, 10, 3.16f,
                 false, 501, true);
  ok &= run_case("gate_topk_logit_m4_h3072_e512", 4, 3072, 512, 10, 3.16f, true,
                 502, true);
  ok &= run_case("gate_topk_score_m1_h3072_e512", 1, 3072, 512, 10, 3.16f,
                 false, 503, true);
  ok &= run_case("gate_topk_unaligned_m7_h133_e65", 7, 133, 65, 6, 2.0f, true,
                 504, false);
  ok &= run_case("gate_topk_generic_m2_h512_e1200", 2, 512, 1200, 8, 3.16f,
                 false, 505, false);
  return ok;
}

// ============================================================================
// 6. Invalid-Argument Validation Tests
// ============================================================================

bool test_invalid_args(OnecatStream st) {
  CHECK_ERR(onecat_wide_res_init_fp16(nullptr, nullptr, -1, 3, 64, st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_wide_res_init_fp16(nullptr, nullptr, 1, 3, 64, st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_wide_res_write_read_rmsnorm_fp16(nullptr, st),
            ONECAT_ERR_INVALID_ARG);
  {
    OnecatWideResDesc bad{};
    bad.num_tokens = 1;
    bad.num_streams = 9;
    bad.hidden_size = 64;
    CHECK_ERR(onecat_wide_res_write_read_rmsnorm_fp16(&bad, st),
              ONECAT_ERR_INVALID_ARG);
  }
  CHECK_ERR(onecat_clamped_relu2_fp16(nullptr, nullptr, -1, 10.0f, st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_clamped_relu2_fp16(
                nullptr, nullptr, 8, std::numeric_limits<float>::quiet_NaN(), st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_moe_sigmoid_bias_topk_fp32(nullptr, st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_moe_gate_sigmoid_bias_topk_fp16(nullptr, st),
            ONECAT_ERR_INVALID_ARG);
  {
    OnecatMoeSigmoidTopkDesc bad{};
    bad.num_tokens = 1;
    bad.num_experts = 16;
    bad.top_k = 33;
    CHECK_ERR(onecat_moe_sigmoid_bias_topk_fp32(&bad, st),
              ONECAT_ERR_INVALID_ARG);
  }
  std::printf("[PASS] invalid_args validation checks\n");
  return true;
}

// ============================================================================
// 7. 1-Stage Sentinel-Push Fused AR + Wide Residual + RMSNorm Tests (TP2/TP4)
// ============================================================================

static_assert(sizeof(OnecatCommWideResDesc) == 112,
              "OnecatCommWideResDesc C ABI size mismatch");
static_assert(offsetof(OnecatCommWideResDesc, streams_in) == 0,
              "OnecatCommWideResDesc::streams_in offset");
static_assert(offsetof(OnecatCommWideResDesc, streams_out) == 8,
              "OnecatCommWideResDesc::streams_out offset");
static_assert(offsetof(OnecatCommWideResDesc, update_partial) == 16,
              "OnecatCommWideResDesc::update_partial offset");
static_assert(offsetof(OnecatCommWideResDesc, write_logit) == 24,
              "OnecatCommWideResDesc::write_logit offset");
static_assert(offsetof(OnecatCommWideResDesc, retention_logit) == 32,
              "OnecatCommWideResDesc::retention_logit offset");
static_assert(offsetof(OnecatCommWideResDesc, read_logit1) == 40,
              "OnecatCommWideResDesc::read_logit1 offset");
static_assert(offsetof(OnecatCommWideResDesc, norm_weight1) == 48,
              "OnecatCommWideResDesc::norm_weight1 offset");
static_assert(offsetof(OnecatCommWideResDesc, out1) == 56,
              "OnecatCommWideResDesc::out1 offset");
static_assert(offsetof(OnecatCommWideResDesc, read_logit2) == 64,
              "OnecatCommWideResDesc::read_logit2 offset");
static_assert(offsetof(OnecatCommWideResDesc, norm_weight2) == 72,
              "OnecatCommWideResDesc::norm_weight2 offset");
static_assert(offsetof(OnecatCommWideResDesc, out2) == 80,
              "OnecatCommWideResDesc::out2 offset");
static_assert(offsetof(OnecatCommWideResDesc, num_tokens) == 88,
              "OnecatCommWideResDesc::num_tokens offset");
static_assert(offsetof(OnecatCommWideResDesc, num_streams) == 92,
              "OnecatCommWideResDesc::num_streams offset");
static_assert(offsetof(OnecatCommWideResDesc, hidden_size) == 96,
              "OnecatCommWideResDesc::hidden_size offset");
static_assert(offsetof(OnecatCommWideResDesc, max_forget) == 100,
              "OnecatCommWideResDesc::max_forget offset");
static_assert(offsetof(OnecatCommWideResDesc, eps1) == 104,
              "OnecatCommWideResDesc::eps1 offset");
static_assert(offsetof(OnecatCommWideResDesc, eps2) == 108,
              "OnecatCommWideResDesc::eps2 offset");

bool test_comm_wide_res_single_gpu_validation(OnecatSession sess,
                                              OnecatStream st) {
  OnecatComm comm1 = nullptr;
  CHECK_OK(onecat_comm_create_local_p2p(&sess, 1, &comm1));

  DevBuf<half> d_buf(sess, 3 * 64);
  DevBuf<float> d_logits(sess, 3);

  OnecatCommWideResDesc desc{};
  desc.streams_in = d_buf.ptr;
  desc.streams_out = d_buf.ptr;
  desc.update_partial = d_buf.ptr;
  desc.write_logit = d_logits.ptr;
  desc.retention_logit = d_logits.ptr;
  desc.read_logit1 = d_logits.ptr;
  desc.norm_weight1 = d_buf.ptr;
  desc.out1 = d_buf.ptr;
  desc.num_tokens = 1;
  desc.num_streams = 3;
  desc.hidden_size = 64;
  desc.max_forget = 0.1f;
  desc.eps1 = 1e-5f;

  CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(nullptr, &desc, st),
            ONECAT_ERR_INVALID_ARG);
  CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, nullptr, st),
            ONECAT_ERR_INVALID_ARG);
  {
    OnecatCommWideResDesc z = desc;
    z.num_tokens = 0;
    CHECK_OK(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, &z, st));
  }
  {
    OnecatCommWideResDesc bad = desc;
    bad.num_tokens = -1;
    CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, &bad, st),
              ONECAT_ERR_INVALID_ARG);
  }
  {
    OnecatCommWideResDesc bad = desc;
    bad.streams_in = nullptr;
    CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, &bad, st),
              ONECAT_ERR_INVALID_ARG);
  }
  {
    OnecatCommWideResDesc bad = desc;
    bad.out1 = nullptr;
    CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, &bad, st),
              ONECAT_ERR_INVALID_ARG);
  }
  // Single-GPU world_size == 1 must return ONECAT_ERR_UNSUPPORTED.
  CHECK_ERR(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm1, &desc, st),
            ONECAT_ERR_UNSUPPORTED);

  onecat_comm_destroy(comm1);
  std::printf("[PASS] comm_1stage_push_wide_res single-GPU layout & validation\n");
  return true;
}

bool run_comm_wide_res_tp(int world) {
  OnecatSession sess[4] = {};
  OnecatStream streams[4] = {};
  OnecatComm comms[4] = {};
  for (int r = 0; r < world; ++r) {
    CHECK_OK(onecat_session_create(r, &sess[r]));
    CHECK_OK(onecat_stream_create(sess[r], 0, &streams[r]));
  }
  CHECK_OK(onecat_comm_create_local_p2p(sess, world, comms));

  auto cleanup = [&]() {
    for (int r = 0; r < world; ++r) {
      if (comms[r]) onecat_comm_destroy(comms[r]);
      if (streams[r]) onecat_stream_destroy(streams[r]);
      if (sess[r]) onecat_session_destroy(sess[r]);
    }
  };

  if (!onecat_comm_has_nvlink_p2p(comms[0])) {
    std::printf(
        "[SKIP] comm_1stage_push_wide_res TP%d (NVLink P2P unavailable)\n",
        world);
    cleanup();
    return true;
  }

  // Unsupported shape / alignment guard checks on multi-GPU comm (rank 0).
  {
    DevBuf<half> d_tmp(sess[0], 4 * 3 * 64);
    DevBuf<float> d_lg(sess[0], 4);
    OnecatCommWideResDesc base{};
    base.streams_in = d_tmp.ptr;
    base.streams_out = d_tmp.ptr;
    base.update_partial = d_tmp.ptr;
    base.write_logit = d_lg.ptr;
    base.retention_logit = d_lg.ptr;
    base.num_tokens = 1;
    base.num_streams = 3;
    base.hidden_size = 64;

    OnecatCommWideResDesc b1 = base;
    b1.num_streams = 4;
    if (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[0], &b1,
                                                      streams[0]) !=
        ONECAT_ERR_UNSUPPORTED) {
      std::fprintf(stderr, "[FAIL] expected UNSUPPORTED for num_streams=4\n");
      ++g_failures;
      cleanup();
      return false;
    }
    OnecatCommWideResDesc b2 = base;
    b2.hidden_size = 3076;
    if (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[0], &b2,
                                                      streams[0]) !=
        ONECAT_ERR_UNSUPPORTED) {
      std::fprintf(stderr, "[FAIL] expected UNSUPPORTED for H%%8!=0\n");
      ++g_failures;
      cleanup();
      return false;
    }
    OnecatCommWideResDesc b3 = base;
    b3.hidden_size = 6152;
    if (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[0], &b3,
                                                      streams[0]) !=
        ONECAT_ERR_UNSUPPORTED) {
      std::fprintf(stderr, "[FAIL] expected UNSUPPORTED for H>6144\n");
      ++g_failures;
      cleanup();
      return false;
    }
    OnecatCommWideResDesc b4 = base;
    b4.streams_in = static_cast<const half*>(d_tmp.ptr) + 1;
    if (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[0], &b4,
                                                      streams[0]) !=
        ONECAT_ERR_UNSUPPORTED) {
      std::fprintf(stderr, "[FAIL] expected UNSUPPORTED for unaligned ptr\n");
      ++g_failures;
      cleanup();
      return false;
    }
  }

  struct CommCase {
    const char* name;
    int32_t m;
    int32_t h;
    bool in_place;
    bool r1;
    bool r2;
    uint32_t seed;
    bool do_bench;
  };
  const CommCase cases[] = {
      {"dual_inplace_m4_h3072", 4, 3072, true, true, true, 701, true},
      {"single_oop_m4_h3072", 4, 3072, false, true, false, 702, false},
      {"read2_only_m1_h3072", 1, 3072, true, false, true, 703, false},
      {"write_only_m4_h3072", 4, 3072, true, false, false, 704, false},
      {"grid_stride_m40_h3072", 40, 3072, true, true, true, 705, false},
  };

  bool ok = true;
  for (const auto& c : cases) {
    const size_t s_elems = static_cast<size_t>(c.m) * 3u * c.h;
    const size_t t_elems = static_cast<size_t>(c.m) * c.h;
    const auto h_streams = rand_fp16(s_elems, c.seed + 1, -1.5f, 1.5f);
    std::vector<half> h_part[4];
    for (int r = 0; r < world; ++r) {
      h_part[r] = rand_fp16(t_elems, c.seed + 10u + static_cast<uint32_t>(r),
                            -0.4f, 0.4f);
    }
    const auto h_wl = rand_fp32(3, c.seed + 2, -2.0f, 2.0f);
    const auto h_rl = rand_fp32(3, c.seed + 3, -2.0f, 2.0f);
    const auto h_rd1 = rand_fp32(3, c.seed + 4, -2.0f, 2.0f);
    const auto h_rd2 = rand_fp32(3, c.seed + 5, -2.0f, 2.0f);
    const auto h_nw1 = rand_fp16(c.h, c.seed + 6, 0.5f, 1.5f);
    const auto h_nw2 = rand_fp16(c.h, c.seed + 7, 0.5f, 1.5f);
    const float max_forget = 0.1f;
    const float eps1 = 1e-5f;
    const float eps2 = 2e-5f;

    std::vector<DevBuf<half>*> d_st_in(world), d_st_out(world), d_upd(world),
        d_nw1(world), d_nw2(world), d_o1(world), d_o2(world);
    std::vector<DevBuf<half>*> d_ref_st(world), d_ref_upd(world),
        d_ref_o1(world), d_ref_o2(world);
    std::vector<DevBuf<float>*> d_wl(world), d_rl(world), d_rd1(world),
        d_rd2(world);

    for (int r = 0; r < world; ++r) {
      d_st_in[r] = new DevBuf<half>(sess[r], s_elems);
      d_st_out[r] = new DevBuf<half>(sess[r], c.in_place ? 0 : s_elems);
      d_upd[r] = new DevBuf<half>(sess[r], t_elems);
      d_nw1[r] = new DevBuf<half>(sess[r], c.h);
      d_nw2[r] = new DevBuf<half>(sess[r], c.h);
      d_o1[r] = new DevBuf<half>(sess[r], t_elems);
      d_o2[r] = new DevBuf<half>(sess[r], t_elems);
      d_ref_st[r] = new DevBuf<half>(sess[r], s_elems);
      d_ref_upd[r] = new DevBuf<half>(sess[r], t_elems);
      d_ref_o1[r] = new DevBuf<half>(sess[r], t_elems);
      d_ref_o2[r] = new DevBuf<half>(sess[r], t_elems);
      d_wl[r] = new DevBuf<float>(sess[r], 3);
      d_rl[r] = new DevBuf<float>(sess[r], 3);
      d_rd1[r] = new DevBuf<float>(sess[r], 3);
      d_rd2[r] = new DevBuf<float>(sess[r], 3);

      ok &= d_st_in[r]->upload(h_streams, streams[r]);
      ok &= d_upd[r]->upload(h_part[r], streams[r]);
      ok &= d_nw1[r]->upload(h_nw1, streams[r]);
      ok &= d_nw2[r]->upload(h_nw2, streams[r]);
      ok &= d_ref_st[r]->upload(h_streams, streams[r]);
      ok &= d_ref_upd[r]->upload(h_part[r], streams[r]);
      ok &= d_wl[r]->upload(h_wl, streams[r]);
      ok &= d_rl[r]->upload(h_rl, streams[r]);
      ok &= d_rd1[r]->upload(h_rd1, streams[r]);
      ok &= d_rd2[r]->upload(h_rd2, streams[r]);
    }
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_stream_sync(streams[r]) == ONECAT_OK);
    }

    // Fused 1-stage sentinel-push launch across all ranks.
    OnecatCommWideResDesc fdesc[4] = {};
    for (int r = 0; r < world; ++r) {
      fdesc[r].streams_in = d_st_in[r]->ptr;
      fdesc[r].streams_out = c.in_place ? d_st_in[r]->ptr : d_st_out[r]->ptr;
      fdesc[r].update_partial = d_upd[r]->ptr;
      fdesc[r].write_logit = d_wl[r]->ptr;
      fdesc[r].retention_logit = d_rl[r]->ptr;
      fdesc[r].read_logit1 = c.r1 ? d_rd1[r]->ptr : nullptr;
      fdesc[r].norm_weight1 = c.r1 ? d_nw1[r]->ptr : nullptr;
      fdesc[r].out1 = c.r1 ? d_o1[r]->ptr : nullptr;
      fdesc[r].read_logit2 = c.r2 ? d_rd2[r]->ptr : nullptr;
      fdesc[r].norm_weight2 = c.r2 ? d_nw2[r]->ptr : nullptr;
      fdesc[r].out2 = c.r2 ? d_o2[r]->ptr : nullptr;
      fdesc[r].num_tokens = c.m;
      fdesc[r].num_streams = 3;
      fdesc[r].hidden_size = c.h;
      fdesc[r].max_forget = max_forget;
      fdesc[r].eps1 = eps1;
      fdesc[r].eps2 = eps2;
      ok &= (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
                 comms[r], &fdesc[r], streams[r]) == ONECAT_OK);
    }
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_stream_sync(streams[r]) == ONECAT_OK);
    }
    // Unfused reference: launch all-rank all_reduce first, then wide_res
    // (never interleave a lazy-loaded kernel inside a collective launch loop).
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_comm_all_reduce(comms[r], d_ref_upd[r]->ptr,
                                    d_ref_upd[r]->ptr, t_elems,
                                    ONECAT_DTYPE_FP16, streams[r]) ==
             ONECAT_OK);
    }
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_stream_sync(streams[r]) == ONECAT_OK);
    }
    OnecatWideResDesc udesc[4] = {};
    for (int r = 0; r < world; ++r) {
      udesc[r].streams_in = d_ref_st[r]->ptr;
      udesc[r].streams_out = d_ref_st[r]->ptr;
      udesc[r].update = d_ref_upd[r]->ptr;
      udesc[r].write_logit = d_wl[r]->ptr;
      udesc[r].retention_logit = d_rl[r]->ptr;
      udesc[r].read_logit1 = c.r1 ? d_rd1[r]->ptr : nullptr;
      udesc[r].norm_weight1 = c.r1 ? d_nw1[r]->ptr : nullptr;
      udesc[r].out1 = c.r1 ? d_ref_o1[r]->ptr : nullptr;
      udesc[r].read_logit2 = c.r2 ? d_rd2[r]->ptr : nullptr;
      udesc[r].norm_weight2 = c.r2 ? d_nw2[r]->ptr : nullptr;
      udesc[r].out2 = c.r2 ? d_ref_o2[r]->ptr : nullptr;
      udesc[r].num_tokens = c.m;
      udesc[r].num_streams = 3;
      udesc[r].hidden_size = c.h;
      udesc[r].max_forget = max_forget;
      udesc[r].eps1 = eps1;
      udesc[r].eps2 = eps2;
      ok &= (onecat_wide_res_write_read_rmsnorm_fp16(&udesc[r], streams[r]) ==
             ONECAT_OK);
    }
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_stream_sync(streams[r]) == ONECAT_OK);
    }

    std::vector<half> got_s[4], got_o1[4], got_o2[4];
    std::vector<half> ref_s0, ref_o1_0, ref_o2_0;
    for (int r = 0; r < world; ++r) {
      const DevBuf<half>* st_buf = c.in_place ? d_st_in[r] : d_st_out[r];
      ok &= st_buf->download(got_s[r], streams[r]);
      if (c.r1) ok &= d_o1[r]->download(got_o1[r], streams[r]);
      if (c.r2) ok &= d_o2[r]->download(got_o2[r], streams[r]);
    }
    ok &= d_ref_st[0]->download(ref_s0, streams[0]);
    if (c.r1) ok &= d_ref_o1[0]->download(ref_o1_0, streams[0]);
    if (c.r2) ok &= d_ref_o2[0]->download(ref_o2_0, streams[0]);

    // 1. Cross-rank bit-exactness: rank 0 == rank r for all r.
    for (int r = 1; r < world; ++r) {
      if (std::memcmp(got_s[0].data(), got_s[r].data(),
                      s_elems * sizeof(half)) != 0) {
        std::fprintf(stderr, "[FAIL] TP%d %s: streams rank0 != rank%d\n", world,
                     c.name, r);
        ++g_failures;
        ok = false;
      }
      if (c.r1 && std::memcmp(got_o1[0].data(), got_o1[r].data(),
                              t_elems * sizeof(half)) != 0) {
        std::fprintf(stderr, "[FAIL] TP%d %s: out1 rank0 != rank%d\n", world,
                     c.name, r);
        ++g_failures;
        ok = false;
      }
      if (c.r2 && std::memcmp(got_o2[0].data(), got_o2[r].data(),
                              t_elems * sizeof(half)) != 0) {
        std::fprintf(stderr, "[FAIL] TP%d %s: out2 rank0 != rank%d\n", world,
                     c.name, r);
        ++g_failures;
        ok = false;
      }
    }

    // 2. Parity vs unfused all_reduce + wide_res_write_read_rmsnorm.
    const double tol_s = (world == 2) ? 0.0 : 4e-3;
    const double tol_o = (world == 2) ? 0.0 : 8e-3;
    const double min_c = (world == 2) ? 1.0 : 0.99999;
    const ErrorMetrics em_s =
        compare_f64(halves_to_f64(ref_s0), halves_to_f64(got_s[0]));
    ok &= check_metrics(c.name, em_s, min_c, tol_s);
    ErrorMetrics em_1{};
    ErrorMetrics em_2{};
    if (c.r1) {
      em_1 = compare_f64(halves_to_f64(ref_o1_0), halves_to_f64(got_o1[0]));
      ok &= check_metrics(c.name, em_1, min_c, tol_o);
    }
    if (c.r2) {
      em_2 = compare_f64(halves_to_f64(ref_o2_0), halves_to_f64(got_o2[0]));
      ok &= check_metrics(c.name, em_2, min_c, tol_o);
    }

    if (c.do_bench && ok) {
      for (int r = 0; r < world; ++r) {
        d_st_in[r]->upload(h_streams, streams[r]);
      }
      for (int r = 0; r < world; ++r) onecat_stream_sync(streams[r]);
      for (int it = 0; it < 20; ++it) {
        for (int r = 0; r < world; ++r) {
          onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[r], &fdesc[r],
                                                        streams[r]);
        }
      }
      for (int r = 0; r < world; ++r) onecat_stream_sync(streams[r]);
      OnecatEvent ev0 = nullptr;
      OnecatEvent ev1 = nullptr;
      onecat_event_create(sess[0], true, &ev0);
      onecat_event_create(sess[0], true, &ev1);
      onecat_event_record(ev0, streams[0]);
      for (int it = 0; it < 200; ++it) {
        for (int r = 0; r < world; ++r) {
          onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comms[r], &fdesc[r],
                                                        streams[r]);
        }
      }
      onecat_event_record(ev1, streams[0]);
      for (int r = 0; r < world; ++r) onecat_stream_sync(streams[r]);
      float fused_us = 0.0f;
      onecat_event_elapsed_us(ev0, ev1, &fused_us);
      fused_us /= 200.0f;
      onecat_event_destroy(ev0);
      onecat_event_destroy(ev1);
      std::printf(
          "[PASS] comm_1stage_push_wide_res TP%d %s: rank_exact=1 "
          "s_err=%.2e o1_err=%.2e o2_err=%.2e | %.2f us\n",
          world, c.name, em_s.max_abs, em_1.max_abs, em_2.max_abs, fused_us);
    } else if (ok) {
      std::printf(
          "[PASS] comm_1stage_push_wide_res TP%d %s: rank_exact=1 "
          "s_err=%.2e o1_err=%.2e o2_err=%.2e\n",
          world, c.name, em_s.max_abs, em_1.max_abs, em_2.max_abs);
    }

    for (int r = 0; r < world; ++r) {
      delete d_st_in[r];
      delete d_st_out[r];
      delete d_upd[r];
      delete d_nw1[r];
      delete d_nw2[r];
      delete d_o1[r];
      delete d_o2[r];
      delete d_ref_st[r];
      delete d_ref_upd[r];
      delete d_ref_o1[r];
      delete d_ref_o2[r];
      delete d_wl[r];
      delete d_rl[r];
      delete d_rd1[r];
      delete d_rd2[r];
    }
  }

  // Interleaved 64x back-to-back lockstep test: wide_res (H=3072) +
  // overwrite_res (H=768, residual_inout=nullptr) sharing push_gen/push_buf.
  {
    constexpr int32_t kM = 4;
    constexpr int32_t kH = 3072;
    constexpr int32_t kHMoe = 768;
    const auto h_st = rand_fp16(kM * 3 * kH, 801, -0.5f, 0.5f);
    const auto h_up = rand_fp16(kM * kH, 802, -0.05f, 0.05f);
    const auto h_moe = rand_fp16(kM * kHMoe, 803, -0.5f, 0.5f);
    const auto h_w1 = rand_fp16(kH, 804, 0.8f, 1.2f);
    const auto h_w2 = rand_fp16(kH, 805, 0.8f, 1.2f);
    const auto h_wm = rand_fp16(kHMoe, 806, 0.8f, 1.2f);
    const std::vector<float> h_lg = {0.1f, -0.2f, 0.3f};

    std::vector<DevBuf<half>*> d_st(world), d_up(world), d_o1(world),
        d_o2(world), d_w1(world), d_w2(world), d_moe(world), d_wm(world);
    std::vector<DevBuf<float>*> d_lg(world);
    for (int r = 0; r < world; ++r) {
      d_st[r] = new DevBuf<half>(sess[r], h_st.size());
      d_up[r] = new DevBuf<half>(sess[r], h_up.size());
      d_o1[r] = new DevBuf<half>(sess[r], h_up.size());
      d_o2[r] = new DevBuf<half>(sess[r], h_up.size());
      d_w1[r] = new DevBuf<half>(sess[r], kH);
      d_w2[r] = new DevBuf<half>(sess[r], kH);
      d_moe[r] = new DevBuf<half>(sess[r], h_moe.size());
      d_wm[r] = new DevBuf<half>(sess[r], kHMoe);
      d_lg[r] = new DevBuf<float>(sess[r], 3);
      ok &= d_st[r]->upload(h_st, streams[r]);
      ok &= d_up[r]->upload(h_up, streams[r]);
      ok &= d_w1[r]->upload(h_w1, streams[r]);
      ok &= d_w2[r]->upload(h_w2, streams[r]);
      ok &= d_moe[r]->upload(h_moe, streams[r]);
      ok &= d_wm[r]->upload(h_wm, streams[r]);
      ok &= d_lg[r]->upload(h_lg, streams[r]);
    }
    for (int r = 0; r < world; ++r) onecat_stream_sync(streams[r]);

    for (int it = 0; it < 64; ++it) {
      for (int r = 0; r < world; ++r) {
        OnecatCommWideResDesc wd{};
        wd.streams_in = d_st[r]->ptr;
        wd.streams_out = d_st[r]->ptr;
        wd.update_partial = d_up[r]->ptr;
        wd.write_logit = d_lg[r]->ptr;
        wd.retention_logit = d_lg[r]->ptr;
        wd.read_logit1 = d_lg[r]->ptr;
        wd.norm_weight1 = d_w1[r]->ptr;
        wd.out1 = d_o1[r]->ptr;
        wd.read_logit2 = d_lg[r]->ptr;
        wd.norm_weight2 = d_w2[r]->ptr;
        wd.out2 = d_o2[r]->ptr;
        wd.num_tokens = kM;
        wd.num_streams = 3;
        wd.hidden_size = kH;
        wd.max_forget = 0.1f;
        wd.eps1 = 1e-5f;
        wd.eps2 = 1e-5f;
        ok &= (onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
                   comms[r], &wd, streams[r]) == ONECAT_OK);
      }
      for (int r = 0; r < world; ++r) {
        OnecatCommRmsNormDesc md{};
        md.hidden_inout = d_moe[r]->ptr;
        md.residual_inout = nullptr;
        md.norm_weight = d_wm[r]->ptr;
        md.num_tokens = kM;
        md.hidden_size = kHMoe;
        md.eps = 1e-5f;
        ok &= (onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
                   comms[r], &md, streams[r]) == ONECAT_OK);
      }
    }
    for (int r = 0; r < world; ++r) {
      ok &= (onecat_stream_sync(streams[r]) == ONECAT_OK);
    }

    std::vector<half> o1_0, o1_r, moe_0, moe_r;
    ok &= d_o1[0]->download(o1_0, streams[0]);
    ok &= d_moe[0]->download(moe_0, streams[0]);
    for (int r = 1; r < world; ++r) {
      ok &= d_o1[r]->download(o1_r, streams[r]);
      ok &= d_moe[r]->download(moe_r, streams[r]);
      if (std::memcmp(o1_0.data(), o1_r.data(), o1_0.size() * sizeof(half)) !=
              0 ||
          std::memcmp(moe_0.data(), moe_r.data(),
                      moe_0.size() * sizeof(half)) != 0) {
        std::fprintf(stderr,
                     "[FAIL] TP%d interleaved_64x rank0 != rank%d\n", world, r);
        ++g_failures;
        ok = false;
      }
    }
    if (ok) {
      std::printf(
          "[PASS] comm_1stage_push_wide_res TP%d interleaved_64x "
          "(wide_res+overwrite_res): rank_exact=1\n",
          world);
    }
    for (int r = 0; r < world; ++r) {
      delete d_st[r];
      delete d_up[r];
      delete d_o1[r];
      delete d_o2[r];
      delete d_w1[r];
      delete d_w2[r];
      delete d_moe[r];
      delete d_wm[r];
      delete d_lg[r];
    }
  }

  cleanup();
  return ok;
}

bool test_comm_1stage_push_wide_res_rmsnorm(int32_t dev_count) {
  bool ok = true;
  if (dev_count >= 2) {
    ok &= run_comm_wide_res_tp(2);
  }
  if (dev_count >= 4) {
    ok &= run_comm_wide_res_tp(4);
  }
  return ok;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_wide_res_router.\n");
    return 1;
  }

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf(
        "=== 1Cat v2 SM70 Wide Residual / Clamped-ReLU2 / Sigmoid Router "
        "Suite on %s (SM %d.%d) ===\n",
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
  ok &= test_invalid_args(st);
  ok &= test_wide_res_init(sess, st);
  ok &= test_wide_res_write_read_rmsnorm(sess, st);
  ok &= test_clamped_relu2(sess, st);
  ok &= test_moe_sigmoid_bias_topk_fp32(sess, st);
  ok &= test_moe_gate_sigmoid_bias_topk_fp16(sess, st);
  ok &= test_comm_wide_res_single_gpu_validation(sess, st);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  ok &= test_comm_1stage_push_wide_res_rmsnorm(dev_count);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_wide_res_router FAILED with %d failure(s).\n",
                 g_failures);
    return 1;
  }
  std::printf("=== ALL 5 PURE-SM70 WIDE-RESIDUAL & ROUTER TESTS PASSED ===\n");
  return 0;
}
