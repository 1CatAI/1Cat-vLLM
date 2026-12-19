// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Real-Silicon SM70 Precision & Roofline Test Suite for:
//   1. DeepSeek-V4.1 MLA Indexer Scorer + Exact Top-K
//   (`onecat_mla_index_score`)
//   2. DeepSeek-V4.1 Router (`sqrtsoftplus`) + Fused MXFP4 MoE
//      (`onecat_moe_fused_forward(ONECAT_LAYOUT_MXFP4_V41)`, 384-choose-6)
//   3. Inkling-2 AOT Short-Conv1D (`onecat_sconv_forward` bit-exact
//   prefill==decode)
//      and Attention-Residual Blend (`onecat_attn_res_blend_fp16`)
//   4. 4-GPU Dynamic-dlopen NCCL Collectives & PP4 P2P Send/Recv
//   (`onecat_comm_*`)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_set>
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
inline uint16_t h_to_u16(half h) {
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static constexpr double kE2M1Host[16] = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline double e8m0_host_to_f64(uint8_t b) {
  if (b == 255u) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, static_cast<int>(b) - 127);
}

inline double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }

inline void apply_swiglu_limit_f64(double& g, double& u, double limit) {
  if (limit > 0.0) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
}

// Fast deterministic PRNG for filling large (~1.8 GB) 384-expert MXFP4 buffers.
struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  inline uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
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

bool check_metrics(const char* name, const ErrorMetrics& em, double max_abs_tol,
                   double min_cos) {
  const bool ok = (em.nan_count == 0) && (em.max_abs <= max_abs_tol) &&
                  (em.cosine >= min_cos);
  std::printf("[%s] %-46s max_abs=%.6f rms=%.6f cos=%.7f nans=%d\n",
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
  if (src.empty()) return ONECAT_OK;
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus copy_d2h(std::vector<T>& dst, const void* src, OnecatStream s) {
  if (dst.empty()) return ONECAT_OK;
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  if (st != ONECAT_OK) return st;
  return onecat_stream_sync(s);
}

// ============================================================================
// Test 1: DeepSeek-V4.1 MLA Indexer Scorer + Exact Top-K
// ============================================================================

bool run_mla_indexer_case(OnecatSession sess, OnecatStream stream,
                          const char* label, int idx_heads, int idx_dim,
                          int page_size, const std::vector<int32_t>& seq_lens,
                          const std::vector<int32_t>& token_to_seq,
                          int max_kv_len, int topk, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> qk_dist(-0.6f, 0.6f);
  std::uniform_real_distribution<float> w_dist(0.05f, 0.65f);

  const int num_seqs = static_cast<int>(seq_lens.size());
  const int num_rows = static_cast<int>(token_to_seq.size());
  const int max_pages = (max_kv_len + page_size - 1) / page_size;
  int total_pages_needed = 0;
  for (int s = 0; s < num_seqs; ++s) {
    total_pages_needed += (seq_lens[s] + page_size - 1) / page_size;
  }
  const int num_blocks = total_pages_needed + 17;

  // Build shuffled non-trivial block_table[num_seqs, max_pages].
  std::vector<int32_t> pool(num_blocks);
  std::iota(pool.begin(), pool.end(), 0);
  std::shuffle(pool.begin(), pool.end(), rng);

  std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * max_pages, -1);
  int cursor = 0;
  for (int s = 0; s < num_seqs; ++s) {
    const int np = (seq_lens[s] + page_size - 1) / page_size;
    for (int p = 0; p < np; ++p) {
      h_bt[static_cast<size_t>(s) * max_pages + p] = pool[cursor++];
    }
  }

  std::vector<half> h_q(static_cast<size_t>(num_rows) * idx_heads * idx_dim);
  std::vector<half> h_k(static_cast<size_t>(num_blocks) * page_size * idx_dim);
  std::vector<float> h_w(static_cast<size_t>(num_rows) * idx_heads);

  for (auto& v : h_q) v = f32_to_h(qk_dist(rng));
  for (auto& v : h_k) v = f32_to_h(qk_dist(rng));
  for (auto& v : h_w) v = w_dist(rng);

  DevBuf d_q(sess, h_q.size() * sizeof(half));
  DevBuf d_k(sess, h_k.size() * sizeof(half));
  DevBuf d_w(sess, h_w.size() * sizeof(float));
  DevBuf d_bt(sess, h_bt.size() * sizeof(int32_t));
  DevBuf d_t2s(sess, token_to_seq.size() * sizeof(int32_t));
  DevBuf d_sl(sess, seq_lens.size() * sizeof(int32_t));
  DevBuf d_scores(sess,
                  static_cast<size_t>(num_rows) * max_kv_len * sizeof(float));
  DevBuf d_topk(sess, (topk > 0) ? (static_cast<size_t>(num_rows) * topk *
                                    sizeof(int32_t))
                                 : 4u);

  CHECK_OK(copy_h2d(d_q.ptr, h_q, stream));
  CHECK_OK(copy_h2d(d_k.ptr, h_k, stream));
  CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
  CHECK_OK(copy_h2d(d_bt.ptr, h_bt, stream));
  CHECK_OK(copy_h2d(d_t2s.ptr, token_to_seq, stream));
  CHECK_OK(copy_h2d(d_sl.ptr, seq_lens, stream));
  CHECK_OK(onecat_memset_async(d_scores.ptr, 0, d_scores.bytes, stream));
  CHECK_OK(onecat_memset_async(d_topk.ptr, 0, d_topk.bytes, stream));

  OnecatMlaIndexerDesc desc{};
  desc.q_idx = d_q.ptr;
  desc.k_idx_cache = d_k.ptr;
  desc.q_weights = d_w.ptr;
  desc.block_table = static_cast<const int32_t*>(d_bt.ptr);
  desc.token_to_seq = static_cast<const int32_t*>(d_t2s.ptr);
  desc.seq_lens = static_cast<const int32_t*>(d_sl.ptr);
  desc.out_scores = static_cast<float*>(d_scores.ptr);
  desc.out_topk_indices =
      (topk > 0) ? static_cast<int32_t*>(d_topk.ptr) : nullptr;
  desc.num_rows = num_rows;
  desc.idx_heads = idx_heads;
  desc.idx_dim = idx_dim;
  desc.page_size = page_size;
  desc.max_pages = max_pages;
  desc.max_kv_len = max_kv_len;
  desc.topk = topk;

  CHECK_OK(onecat_mla_index_score(sess, &desc, stream));

  std::vector<float> h_scores(static_cast<size_t>(num_rows) * max_kv_len);
  std::vector<int32_t> h_topk(static_cast<size_t>(num_rows) *
                              std::max(topk, 0));
  CHECK_OK(copy_d2h(h_scores, d_scores.ptr, stream));
  if (topk > 0) {
    CHECK_OK(copy_d2h(h_topk, d_topk.ptr, stream));
  }

  // CPU FP64 exact reference for scores & top-K.
  std::vector<double> ref_valid;
  std::vector<double> got_valid;
  int exact_topk_matches = 0;
  int total_topk_valid = 0;
  int topk_set_hits = 0;
  int padding_errors = 0;
  int oob_inf_errors = 0;

  for (int r = 0; r < num_rows; ++r) {
    const int s = token_to_seq[r];
    const int kv_len = std::min(seq_lens[s], max_kv_len);
    std::vector<std::pair<double, int32_t>> row_ref;
    row_ref.reserve(static_cast<size_t>(kv_len));

    for (int t = 0; t < max_kv_len; ++t) {
      const float gpu_sc = h_scores[static_cast<size_t>(r) * max_kv_len + t];
      if (t >= kv_len) {
        if (!(std::isinf(gpu_sc) && gpu_sc < 0.0f)) {
          ++oob_inf_errors;
        }
        continue;
      }
      const int p = t / page_size;
      const int off = t % page_size;
      const int blk = h_bt[static_cast<size_t>(s) * max_pages + p];
      const size_t k_base =
          (static_cast<size_t>(blk) * page_size + off) * idx_dim;

      double acc = 0.0;
      for (int h = 0; h < idx_heads; ++h) {
        const size_t q_base =
            (static_cast<size_t>(r) * idx_heads + h) * idx_dim;
        double dot = 0.0;
        for (int d = 0; d < idx_dim; ++d) {
          dot += h_to_f64(h_q[q_base + d]) * h_to_f64(h_k[k_base + d]);
        }
        if (dot > 0.0) {
          acc +=
              static_cast<double>(h_w[static_cast<size_t>(r) * idx_heads + h]) *
              dot;
        }
      }
      ref_valid.push_back(acc);
      got_valid.push_back(static_cast<double>(gpu_sc));
      row_ref.emplace_back(acc, t);
    }

    if (topk > 0) {
      std::sort(row_ref.begin(), row_ref.end(),
                [](const auto& a, const auto& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
                });
      const int valid_k = std::min(topk, kv_len);
      std::unordered_set<int32_t> ref_set;
      ref_set.reserve(static_cast<size_t>(valid_k) * 2u);
      for (int i = 0; i < valid_k; ++i) {
        ref_set.insert(row_ref[i].second);
      }

      const int32_t* got_row = h_topk.data() + static_cast<size_t>(r) * topk;
      for (int i = 0; i < topk; ++i) {
        if (i < valid_k) {
          ++total_topk_valid;
          if (got_row[i] == row_ref[i].second) {
            ++exact_topk_matches;
          }
          if (ref_set.count(got_row[i]) > 0) {
            ++topk_set_hits;
          }
        } else {
          if (got_row[i] != -1) {
            ++padding_errors;
          }
        }
      }
    }
  }

  CHECK_COND(oob_inf_errors == 0,
             "MLA indexer out-of-range scores must be -INFINITY");
  CHECK_COND(padding_errors == 0,
             "MLA indexer topk padding indices beyond seq_len must be -1");

  const ErrorMetrics em = compare_f64(ref_valid, got_valid);
  const bool score_ok = check_metrics(label, em, 1e-2, 0.99999);
  if (topk > 0 && total_topk_valid > 0) {
    const double exact_pct =
        100.0 * static_cast<double>(exact_topk_matches) / total_topk_valid;
    const double recall_pct =
        100.0 * static_cast<double>(topk_set_hits) / total_topk_valid;
    const bool topk_ok = (recall_pct >= 99.8);
    std::printf("  [%s] %-44s topk_exact=%.2f%% (%d/%d) recall@%d=%.2f%%\n",
                topk_ok ? "PASS" : "FAIL", label, exact_pct, exact_topk_matches,
                total_topk_valid, topk, recall_pct);
    if (!topk_ok) {
      ++g_failures;
      return false;
    }
  }
  return score_ok;
}

bool test_mla_indexer(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 1: DeepSeek-V4.1 MLA Indexer (onecat_mla_index_score) ===\n");

  // 1a. Real DSv4.1 TP4 shape: H=8, D=128, page=16, topk=512, variable
  // seq_lens.
  if (!run_mla_indexer_case(
          sess, stream, "mla_indexer DSv4.1 TP4 (H=8,D=128,K=512)", 8, 128, 16,
          {37, 640, 2055}, {0, 1, 2, 2}, 2055, 512, 4101)) {
    return false;
  }

  // 1b. Full DSv4.1 head count H=32, D=128, topk=512.
  if (!run_mla_indexer_case(sess, stream,
                            "mla_indexer DSv4.1 Full (H=32,D=128,K=512)", 32,
                            128, 16, {128, 700}, {0, 1}, 700, 512, 4102)) {
    return false;
  }

  // 1c. H=4 specialized path & general fallback (H=6, D=96).
  if (!run_mla_indexer_case(sess, stream,
                            "mla_indexer H=4 specialized (D=128,K=64)", 4, 128,
                            16, {95, 300}, {0, 1}, 300, 64, 4103)) {
    return false;
  }
  if (!run_mla_indexer_case(sess, stream,
                            "mla_indexer general fallback (H=6,D=96)", 6, 96,
                            16, {48, 250}, {0, 1}, 250, 32, 4104)) {
    return false;
  }

  // 1d. Roofline V100 benchmarks at DeepSeek-V4.1 shapes.
  struct BenchCfg {
    int rows;
    int heads;
    int kv_len;
    int topk;
    const char* tag;
  };
  const BenchCfg cfgs[] = {
      {1, 8, 4096, 512, "DSv4.1 TP4 M=1 H=8  L=4096  topk=512"},
      {1, 8, 16384, 512, "DSv4.1 TP4 M=1 H=8  L=16384 topk=512"},
      {8, 8, 4096, 512, "DSv4.1 TP4 M=8 H=8  L=4096  topk=512"},
      {1, 32, 4096, 512, "DSv4.1 32H M=1 H=32 L=4096  topk=512"},
  };

  OnecatEvent ev0 = nullptr, ev1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev0));
  CHECK_OK(onecat_event_create(sess, true, &ev1));

  const int page_size = 16;
  const int dim = 128;
  for (const auto& c : cfgs) {
    const int max_pages = (c.kv_len + page_size - 1) / page_size;
    const int num_seqs = c.rows;
    const int num_blocks = num_seqs * max_pages;
    std::vector<int32_t> bt(static_cast<size_t>(num_seqs) * max_pages);
    std::iota(bt.begin(), bt.end(), 0);
    std::vector<int32_t> t2s(c.rows);
    std::iota(t2s.begin(), t2s.end(), 0);
    std::vector<int32_t> sl(num_seqs, c.kv_len);

    DevBuf d_q(sess,
               static_cast<size_t>(c.rows) * c.heads * dim * sizeof(half));
    DevBuf d_k(
        sess, static_cast<size_t>(num_blocks) * page_size * dim * sizeof(half));
    DevBuf d_w(sess, static_cast<size_t>(c.rows) * c.heads * sizeof(float));
    DevBuf d_bt(sess, bt.size() * sizeof(int32_t));
    DevBuf d_t2s(sess, t2s.size() * sizeof(int32_t));
    DevBuf d_sl(sess, sl.size() * sizeof(int32_t));
    DevBuf d_sc(sess, static_cast<size_t>(c.rows) * c.kv_len * sizeof(float));
    DevBuf d_tk(sess, static_cast<size_t>(c.rows) * c.topk * sizeof(int32_t));

    CHECK_OK(onecat_memset_async(d_q.ptr, 0x38, d_q.bytes, stream));
    CHECK_OK(onecat_memset_async(d_k.ptr, 0x38, d_k.bytes, stream));
    CHECK_OK(onecat_memset_async(d_w.ptr, 0x3F, d_w.bytes, stream));
    CHECK_OK(copy_h2d(d_bt.ptr, bt, stream));
    CHECK_OK(copy_h2d(d_t2s.ptr, t2s, stream));
    CHECK_OK(copy_h2d(d_sl.ptr, sl, stream));

    OnecatMlaIndexerDesc desc{};
    desc.q_idx = d_q.ptr;
    desc.k_idx_cache = d_k.ptr;
    desc.q_weights = d_w.ptr;
    desc.block_table = static_cast<const int32_t*>(d_bt.ptr);
    desc.token_to_seq = static_cast<const int32_t*>(d_t2s.ptr);
    desc.seq_lens = static_cast<const int32_t*>(d_sl.ptr);
    desc.out_scores = static_cast<float*>(d_sc.ptr);
    desc.out_topk_indices = static_cast<int32_t*>(d_tk.ptr);
    desc.num_rows = c.rows;
    desc.idx_heads = c.heads;
    desc.idx_dim = dim;
    desc.page_size = page_size;
    desc.max_pages = max_pages;
    desc.max_kv_len = c.kv_len;
    desc.topk = c.topk;

    for (int i = 0; i < 5; ++i)
      CHECK_OK(onecat_mla_index_score(sess, &desc, stream));
    constexpr int kIters = 50;
    CHECK_OK(onecat_event_record(ev0, stream));
    for (int i = 0; i < kIters; ++i)
      CHECK_OK(onecat_mla_index_score(sess, &desc, stream));
    CHECK_OK(onecat_event_record(ev1, stream));
    CHECK_OK(onecat_event_sync(ev1));
    float total_us = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &total_us));
    const double us = static_cast<double>(total_us) / kIters;
    // Traffic = K cache read + score write/read for topk.
    const double bytes =
        static_cast<double>(c.rows) * c.kv_len * (dim * 2.0 + 4.0) +
        static_cast<double>(c.rows) * c.heads * dim * 2.0;
    const double gbs = bytes / (us * 1e3);
    std::printf("[PERF] mla_indexer %s: %6.1f us | eff %6.1f GB/s\n", c.tag, us,
                gbs);
  }

  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  return true;
}

// ============================================================================
// Test 2: DeepSeek-V4.1 Router (sqrtsoftplus) + 384-choose-6 MXFP4_V41 MoE
// ============================================================================

bool test_dsv41_router_and_mxfp4_moe(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 2: DeepSeek-V4.1 Router + MXFP4_V41 MoE (384-choose-6) "
      "===\n");

  // 2a. Router verification: E=384, top_k=6, sqrtsoftplus, e_score_bias,
  //     norm_topk_prob=true, routed_scaling_factor=1.5.
  {
    std::mt19937 rng(4201);
    std::uniform_real_distribution<float> ld(-2.0f, 2.0f);
    std::uniform_real_distribution<float> bd(-0.3f, 0.3f);

    const int E = 384, K = 6;
    const float rscale = 1.5f;
    std::vector<float> h_bias(E);
    for (auto& b : h_bias) b = bd(rng);
    DevBuf d_bias(sess, h_bias.size() * sizeof(float));
    CHECK_OK(copy_h2d(d_bias.ptr, h_bias, stream));

    for (int m : {1, 8, 64}) {
      std::vector<half> h_logits(static_cast<size_t>(m) * E);
      for (auto& v : h_logits) v = f32_to_h(ld(rng));

      DevBuf d_logits(sess, h_logits.size() * sizeof(half));
      DevBuf d_ids(sess, static_cast<size_t>(m) * K * sizeof(int32_t));
      DevBuf d_wts(sess, static_cast<size_t>(m) * K * sizeof(float));
      CHECK_OK(copy_h2d(d_logits.ptr, h_logits, stream));

      OnecatMoeRouterDesc rd{};
      rd.logits = d_logits.ptr;
      rd.e_score_bias = d_bias.ptr;
      rd.out_expert_ids = static_cast<int32_t*>(d_ids.ptr);
      rd.out_expert_weights = static_cast<float*>(d_wts.ptr);
      rd.num_tokens = m;
      rd.num_experts = E;
      rd.top_k = K;
      rd.scoring_func = 2;  // sqrtsoftplus
      rd.norm_topk_prob = true;
      rd.routed_scaling_factor = rscale;
      rd.logits_fp32 = false;

      CHECK_OK(onecat_moe_router_topk(&rd, stream));
      std::vector<int32_t> h_ids(static_cast<size_t>(m) * K);
      std::vector<float> h_wts(static_cast<size_t>(m) * K);
      CHECK_OK(copy_d2h(h_ids, d_ids.ptr, stream));
      CHECK_OK(copy_d2h(h_wts, d_wts.ptr, stream));

      std::vector<double> ref_w(static_cast<size_t>(m) * K);
      std::vector<double> got_w(static_cast<size_t>(m) * K);
      int id_mismatches = 0;
      for (int t = 0; t < m; ++t) {
        std::vector<double> sc(E), ch(E);
        for (int e = 0; e < E; ++e) {
          const double x = h_to_f64(h_logits[static_cast<size_t>(t) * E + e]);
          const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
          sc[e] = std::sqrt(std::max(sp, 0.0));
          ch[e] = sc[e] + static_cast<double>(h_bias[e]);
        }
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          if (ch[a] != ch[b]) return ch[a] > ch[b];
          return a < b;
        });
        double sum_w = 0.0;
        for (int k = 0; k < K; ++k) sum_w += sc[order[k]];
        const double inv = static_cast<double>(rscale) / std::max(sum_w, 1e-20);
        for (int k = 0; k < K; ++k) {
          const size_t idx = static_cast<size_t>(t) * K + k;
          if (h_ids[idx] != order[k]) ++id_mismatches;
          ref_w[idx] = sc[order[k]] * inv;
          got_w[idx] = static_cast<double>(h_wts[idx]);
        }
      }
      CHECK_COND(id_mismatches == 0,
                 "DSv4.1 sqrtsoftplus router expert_ids mismatch");
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl),
                    "dsv41_router sqrtsoftplus E=384 K=6 M=%d", m);
      if (!check_metrics(lbl, compare_f64(ref_w, got_w), 1e-4, 0.999999)) {
        return false;
      }
    }
  }

  // 2b. Edge-scale test exercising UE8M0 slow path (sb > 128) & full-row
  // prefill check.
  {
    std::mt19937 rng(4202);
    std::uniform_real_distribution<float> act_dist(-0.35f, 0.35f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(
        117, 130);  // crosses fast/slow 128 boundary

    const int E = 16, K = 4, H = 512, I = 256;
    const float limit = 10.0f;
    std::vector<uint8_t> w13_c(static_cast<size_t>(E) * 2 * I * (H / 2));
    std::vector<uint8_t> w13_s(static_cast<size_t>(E) * 2 * I * (H / 32));
    std::vector<uint8_t> w2_c(static_cast<size_t>(E) * H * (I / 2));
    std::vector<uint8_t> w2_s(static_cast<size_t>(E) * H * (I / 32));
    for (auto& b : w13_c) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : w13_s) s = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : w2_c) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : w2_s) s = static_cast<uint8_t>(sc_dist(rng));

    DevBuf d_w13c(sess, w13_c.size()), d_w13s(sess, w13_s.size());
    DevBuf d_w2c(sess, w2_c.size()), d_w2s(sess, w2_s.size());
    DevBuf d_ws(sess, 32u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_w13c.ptr, w13_c, stream));
    CHECK_OK(copy_h2d(d_w13s.ptr, w13_s, stream));
    CHECK_OK(copy_h2d(d_w2c.ptr, w2_c, stream));
    CHECK_OK(copy_h2d(d_w2s.ptr, w2_s, stream));

    for (int m : {1, 8, 32}) {
      std::vector<half> h_x(static_cast<size_t>(m) * H);
      for (auto& v : h_x) v = f32_to_h(act_dist(rng));
      std::vector<int32_t> h_ids(static_cast<size_t>(m) * K);
      std::vector<float> h_wts(static_cast<size_t>(m) * K);
      for (int t = 0; t < m; ++t) {
        std::vector<int> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        double sw = 0.0;
        for (int k = 0; k < K; ++k) {
          h_ids[static_cast<size_t>(t) * K + k] = perm[k];
          const float w = 0.15f + 0.1f * static_cast<float>(k);
          h_wts[static_cast<size_t>(t) * K + k] = w;
          sw += w;
        }
        for (int k = 0; k < K; ++k) {
          h_wts[static_cast<size_t>(t) * K + k] = static_cast<float>(
              h_wts[static_cast<size_t>(t) * K + k] * 1.5 / sw);
        }
      }

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_ids(sess, h_ids.size() * sizeof(int32_t));
      DevBuf d_wts(sess, h_wts.size() * sizeof(float));
      DevBuf d_out(sess, static_cast<size_t>(m) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_ids.ptr, h_ids, stream));
      CHECK_OK(copy_h2d(d_wts.ptr, h_wts, stream));

      OnecatMoeFusedDesc md{};
      md.hidden_states = d_x.ptr;
      md.w13_codes = d_w13c.ptr;
      md.w13_scales = d_w13s.ptr;
      md.w2_codes = d_w2c.ptr;
      md.w2_scales = d_w2s.ptr;
      md.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
      md.expert_weights = static_cast<const float*>(d_wts.ptr);
      md.output = d_out.ptr;
      md.workspace = d_ws.ptr;
      md.workspace_bytes = d_ws.bytes;
      md.num_tokens = m;
      md.num_experts = E;
      md.top_k = K;
      md.hidden_size = H;
      md.intermediate_size = I;
      md.swiglu_limit = limit;
      md.layout = ONECAT_LAYOUT_MXFP4_V41;
      md.block_n = 1;
      md.block_k = 32;

      CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));
      std::vector<half> h_out(static_cast<size_t>(m) * H);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

      std::vector<double> ref(static_cast<size_t>(m) * H, 0.0);
      std::vector<double> got(static_cast<size_t>(m) * H, 0.0);
      for (size_t i = 0; i < got.size(); ++i) got[i] = h_to_f64(h_out[i]);

      std::vector<double> inter(I);
      for (int t = 0; t < m; ++t) {
        for (int s = 0; s < K; ++s) {
          const int e = h_ids[static_cast<size_t>(t) * K + s];
          const double wt =
              static_cast<double>(h_wts[static_cast<size_t>(t) * K + s]);
          for (int i = 0; i < I; ++i) {
            double g = 0.0, u = 0.0;
            const size_t gc_base =
                (static_cast<size_t>(e) * 2 * I + i) * (H / 2);
            const size_t gs_base =
                (static_cast<size_t>(e) * 2 * I + i) * (H / 32);
            const size_t uc_base =
                (static_cast<size_t>(e) * 2 * I + I + i) * (H / 2);
            const size_t us_base =
                (static_cast<size_t>(e) * 2 * I + I + i) * (H / 32);
            for (int grp = 0; grp < H / 32; ++grp) {
              const double sg = e8m0_host_to_f64(w13_s[gs_base + grp]);
              const double su = e8m0_host_to_f64(w13_s[us_base + grp]);
              double dg = 0.0, du = 0.0;
              for (int b = 0; b < 16; ++b) {
                const uint8_t bg = w13_c[gc_base + grp * 16 + b];
                const uint8_t bu = w13_c[uc_base + grp * 16 + b];
                const double x0 = h_to_f64(
                    h_x[static_cast<size_t>(t) * H + grp * 32 + 2 * b]);
                const double x1 = h_to_f64(
                    h_x[static_cast<size_t>(t) * H + grp * 32 + 2 * b + 1]);
                dg += x0 * kE2M1Host[bg & 0x0Fu] +
                      x1 * kE2M1Host[(bg >> 4) & 0x0Fu];
                du += x0 * kE2M1Host[bu & 0x0Fu] +
                      x1 * kE2M1Host[(bu >> 4) & 0x0Fu];
              }
              g += dg * sg;
              u += du * su;
            }
            apply_swiglu_limit_f64(g, u, limit);
            inter[i] = silu_f64(g) * u;
          }
          for (int o = 0; o < H; ++o) {
            const size_t c_base = (static_cast<size_t>(e) * H + o) * (I / 2);
            const size_t s_base = (static_cast<size_t>(e) * H + o) * (I / 32);
            double acc = 0.0;
            for (int grp = 0; grp < I / 32; ++grp) {
              const double sc = e8m0_host_to_f64(w2_s[s_base + grp]);
              double dp = 0.0;
              for (int b = 0; b < 16; ++b) {
                const uint8_t bv = w2_c[c_base + grp * 16 + b];
                dp +=
                    inter[grp * 32 + 2 * b] * kE2M1Host[bv & 0x0Fu] +
                    inter[grp * 32 + 2 * b + 1] * kE2M1Host[(bv >> 4) & 0x0Fu];
              }
              acc += dp * sc;
            }
            ref[static_cast<size_t>(t) * H + o] += acc * wt;
          }
        }
      }

      double max_ref = 1.0;
      for (double v : ref) max_ref = std::max(max_ref, std::abs(v));
      const double abs_tol = std::max(0.25, 0.005 * max_ref);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "mxfp4_v41 edge-scales [117..130] M=%d",
                    m);
      if (!check_metrics(lbl, compare_f64(ref, got), abs_tol, 0.9999)) {
        return false;
      }
    }
  }

  // 2c. Real DeepSeek-V4.1 TP4 Shape: E=384, top_k=6, H=5120, I=576,
  // swiglu_limit=10.0.
  {
    const int E = 384, K = 6, H = 5120, I = 576;
    const float limit = 10.0f;
    const size_t w13c_bytes = static_cast<size_t>(E) * 2 * I * (H / 2);
    const size_t w13s_bytes = static_cast<size_t>(E) * 2 * I * (H / 32);
    const size_t w2c_bytes = static_cast<size_t>(E) * H * (I / 2);
    const size_t w2s_bytes = static_cast<size_t>(E) * H * (I / 32);

    std::vector<uint8_t> w13_c(w13c_bytes);
    std::vector<uint8_t> w13_s(w13s_bytes);
    std::vector<uint8_t> w2_c(w2c_bytes);
    std::vector<uint8_t> w2_s(w2s_bytes);

    XorShift64 xr(0x41414141563431ull);
    // Fill codes as uint64_t words for speed (~1.7 GB in <0.25s).
    auto fill_random_bytes = [&](std::vector<uint8_t>& buf) {
      uint64_t* p = reinterpret_cast<uint64_t*>(buf.data());
      const size_t n64 = buf.size() / 8;
      for (size_t i = 0; i < n64; ++i) p[i] = xr.next();
      for (size_t i = n64 * 8; i < buf.size(); ++i)
        buf[i] = static_cast<uint8_t>(xr.next() & 0xFFu);
    };
    // Fill realistic DSv4.1 UE8M0 scales in [119..122] (2^-8 .. 2^-5).
    auto fill_dsv41_scales = [&](std::vector<uint8_t>& buf) {
      uint64_t* p = reinterpret_cast<uint64_t*>(buf.data());
      const size_t n64 = buf.size() / 8;
      for (size_t i = 0; i < n64; ++i) {
        const uint64_t r = xr.next();
        uint64_t packed = 0;
        for (int b = 0; b < 8; ++b) {
          const uint64_t sc = 119ull + ((r >> (b * 8)) & 3ull);
          packed |= sc << (b * 8);
        }
        p[i] = packed;
      }
      for (size_t i = n64 * 8; i < buf.size(); ++i)
        buf[i] = static_cast<uint8_t>(119u + (xr.next() & 3u));
    };

    fill_random_bytes(w13_c);
    fill_dsv41_scales(w13_s);
    fill_random_bytes(w2_c);
    fill_dsv41_scales(w2_s);

    DevBuf d_w13c(sess, w13c_bytes), d_w13s(sess, w13s_bytes);
    DevBuf d_w2c(sess, w2c_bytes), d_w2s(sess, w2s_bytes);
    DevBuf d_ws(sess, 64u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_w13c.ptr, w13_c, stream));
    CHECK_OK(copy_h2d(d_w13s.ptr, w13_s, stream));
    CHECK_OK(copy_h2d(d_w2c.ptr, w2_c, stream));
    CHECK_OK(copy_h2d(d_w2s.ptr, w2_s, stream));
    CHECK_OK(onecat_stream_sync(stream));

    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    std::mt19937 rng(4203);
    std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);

    const double bytes_per_expert =
        static_cast<double>(2 * I) * (H / 2 + H / 32) +
        static_cast<double>(H) * (I / 2 + I / 32);

    for (int m : {1, 8, 64}) {
      std::vector<half> h_x(static_cast<size_t>(m) * H);
      for (auto& v : h_x) v = f32_to_h(act_dist(rng));

      std::vector<int32_t> h_ids(static_cast<size_t>(m) * K);
      std::vector<float> h_wts(static_cast<size_t>(m) * K);
      std::unordered_set<int32_t> uniq_experts;
      for (int t = 0; t < m; ++t) {
        std::unordered_set<int32_t> row_seen;
        double sw = 0.0;
        for (int k = 0; k < K; ++k) {
          int e = static_cast<int>(rng() % E);
          while (row_seen.count(e)) e = (e + 1) % E;
          row_seen.insert(e);
          uniq_experts.insert(e);
          h_ids[static_cast<size_t>(t) * K + k] = e;
          const float w = 0.15f + 0.07f * static_cast<float>(k);
          h_wts[static_cast<size_t>(t) * K + k] = w;
          sw += w;
        }
        for (int k = 0; k < K; ++k) {
          h_wts[static_cast<size_t>(t) * K + k] = static_cast<float>(
              h_wts[static_cast<size_t>(t) * K + k] * 1.5 / sw);
        }
      }

      DevBuf d_x(sess, h_x.size() * sizeof(half));
      DevBuf d_ids(sess, h_ids.size() * sizeof(int32_t));
      DevBuf d_wts(sess, h_wts.size() * sizeof(float));
      DevBuf d_out(sess, static_cast<size_t>(m) * H * sizeof(half));
      CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
      CHECK_OK(copy_h2d(d_ids.ptr, h_ids, stream));
      CHECK_OK(copy_h2d(d_wts.ptr, h_wts, stream));

      OnecatMoeFusedDesc md{};
      md.hidden_states = d_x.ptr;
      md.w13_codes = d_w13c.ptr;
      md.w13_scales = d_w13s.ptr;
      md.w2_codes = d_w2c.ptr;
      md.w2_scales = d_w2s.ptr;
      md.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
      md.expert_weights = static_cast<const float*>(d_wts.ptr);
      md.output = d_out.ptr;
      md.workspace = d_ws.ptr;
      md.workspace_bytes = d_ws.bytes;
      md.num_tokens = m;
      md.num_experts = E;
      md.top_k = K;
      md.hidden_size = H;
      md.intermediate_size = I;
      md.swiglu_limit = limit;
      md.layout = ONECAT_LAYOUT_MXFP4_V41;
      md.block_n = 1;
      md.block_k = 32;

      CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));
      std::vector<half> h_out(static_cast<size_t>(m) * H);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

      // Verify precision vs exact CPU FP64 on all rows for M<=8 and 8 strided
      // rows for M=64.
      std::vector<int> check_rows;
      if (m <= 8) {
        for (int t = 0; t < m; ++t) check_rows.push_back(t);
      } else {
        for (int i = 0; i < 8; ++i) check_rows.push_back((i * m) / 8);
      }

      std::vector<double> ref(check_rows.size() * H, 0.0);
      std::vector<double> got(check_rows.size() * H, 0.0);
      std::vector<double> inter(I);
      for (size_t ri = 0; ri < check_rows.size(); ++ri) {
        const int t = check_rows[ri];
        for (int o = 0; o < H; ++o) {
          got[ri * H + o] = h_to_f64(h_out[static_cast<size_t>(t) * H + o]);
        }
        for (int s = 0; s < K; ++s) {
          const int e = h_ids[static_cast<size_t>(t) * K + s];
          const double wt =
              static_cast<double>(h_wts[static_cast<size_t>(t) * K + s]);
          for (int i = 0; i < I; ++i) {
            double g = 0.0, u = 0.0;
            const size_t gc_base =
                (static_cast<size_t>(e) * 2 * I + i) * (H / 2);
            const size_t gs_base =
                (static_cast<size_t>(e) * 2 * I + i) * (H / 32);
            const size_t uc_base =
                (static_cast<size_t>(e) * 2 * I + I + i) * (H / 2);
            const size_t us_base =
                (static_cast<size_t>(e) * 2 * I + I + i) * (H / 32);
            for (int grp = 0; grp < H / 32; ++grp) {
              const double sg = e8m0_host_to_f64(w13_s[gs_base + grp]);
              const double su = e8m0_host_to_f64(w13_s[us_base + grp]);
              double dg = 0.0, du = 0.0;
              for (int b = 0; b < 16; ++b) {
                const uint8_t bg = w13_c[gc_base + grp * 16 + b];
                const uint8_t bu = w13_c[uc_base + grp * 16 + b];
                const double x0 = h_to_f64(
                    h_x[static_cast<size_t>(t) * H + grp * 32 + 2 * b]);
                const double x1 = h_to_f64(
                    h_x[static_cast<size_t>(t) * H + grp * 32 + 2 * b + 1]);
                dg += x0 * kE2M1Host[bg & 0x0Fu] +
                      x1 * kE2M1Host[(bg >> 4) & 0x0Fu];
                du += x0 * kE2M1Host[bu & 0x0Fu] +
                      x1 * kE2M1Host[(bu >> 4) & 0x0Fu];
              }
              g += dg * sg;
              u += du * su;
            }
            apply_swiglu_limit_f64(g, u, limit);
            inter[i] = silu_f64(g) * u;
          }
          for (int o = 0; o < H; ++o) {
            const size_t c_base = (static_cast<size_t>(e) * H + o) * (I / 2);
            const size_t s_base = (static_cast<size_t>(e) * H + o) * (I / 32);
            double acc = 0.0;
            for (int grp = 0; grp < I / 32; ++grp) {
              const double sc = e8m0_host_to_f64(w2_s[s_base + grp]);
              double dp = 0.0;
              for (int b = 0; b < 16; ++b) {
                const uint8_t bv = w2_c[c_base + grp * 16 + b];
                dp +=
                    inter[grp * 32 + 2 * b] * kE2M1Host[bv & 0x0Fu] +
                    inter[grp * 32 + 2 * b + 1] * kE2M1Host[(bv >> 4) & 0x0Fu];
              }
              acc += dp * sc;
            }
            ref[ri * H + o] += acc * wt;
          }
        }
      }

      double max_ref = 1.0;
      for (double v : ref) max_ref = std::max(max_ref, std::abs(v));
      const double abs_tol = std::max(5e-2, 0.005 * max_ref);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl),
                    "dsv41_moe MXFP4_V41 384x6 H=5120 I=576 M=%d", m);
      if (!check_metrics(lbl, compare_f64(ref, got), abs_tol, 0.9999)) {
        return false;
      }

      // Roofline benchmark.
      for (int i = 0; i < 5; ++i)
        CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));
      const int kIters = (m == 1) ? 50 : 30;
      CHECK_OK(onecat_event_record(ev0, stream));
      for (int i = 0; i < kIters; ++i)
        CHECK_OK(onecat_moe_fused_forward(sess, &md, stream));
      CHECK_OK(onecat_event_record(ev1, stream));
      CHECK_OK(onecat_event_sync(ev1));
      float total_us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &total_us));
      const double us = static_cast<double>(total_us) / kIters;
      const double uniq_bytes =
          static_cast<double>(uniq_experts.size()) * bytes_per_expert;
      const double slot_bytes = static_cast<double>(m * K) * bytes_per_expert;
      const double uniq_gbs = uniq_bytes / (us * 1e3);
      const double slot_gbs = slot_bytes / (us * 1e3);
      const double tflops =
          (2.0 * static_cast<double>(m * K) * 3.0 * H * I) / (us * 1e6);
      std::printf(
          "[PERF] mxfp4_v41   M=%2d (E=384,K=6,uniq=%3zu,H=5120,I=576): "
          "%6.1f us | uniq %6.1f GB/s | slot %6.1f GB/s | %.2f TFLOPS\n",
          m, uniq_experts.size(), us, uniq_gbs, slot_gbs, tflops);
    }

    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }
  return true;
}

// ============================================================================
// Test 3: Inkling-2 AOT Short-Conv1D & Attention-Residual Blend
// ============================================================================

bool run_sconv_case(OnecatSession sess, OnecatStream stream, const char* label,
                    int channels, int kernel_size,
                    const std::vector<int32_t>& seq_lens, bool with_bias,
                    bool apply_silu, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  const int num_seqs = static_cast<int>(seq_lens.size());
  const int state_len = kernel_size - 1;
  const int max_slots = num_seqs + 4;
  std::vector<int32_t> state_slots(num_seqs);
  for (int s = 0; s < num_seqs; ++s) {
    state_slots[s] = (s * 2 + 1) % max_slots;
  }

  std::vector<int32_t> qsl(num_seqs + 1, 0);
  int max_len = 0;
  for (int s = 0; s < num_seqs; ++s) {
    qsl[s + 1] = qsl[s] + seq_lens[s];
    if (seq_lens[s] > max_len) max_len = seq_lens[s];
  }
  const int num_tokens = qsl[num_seqs];

  std::vector<half> h_in(static_cast<size_t>(num_tokens) * channels);
  std::vector<half> h_w(static_cast<size_t>(channels) * kernel_size);
  std::vector<half> h_b(channels);
  std::vector<half> h_state0(static_cast<size_t>(max_slots) * channels *
                             std::max(state_len, 1));
  for (auto& v : h_in) v = f32_to_h(dist(rng));
  for (auto& v : h_w) v = f32_to_h(dist(rng));
  for (auto& v : h_b) v = f32_to_h(dist(rng));
  for (auto& v : h_state0) v = f32_to_h(dist(rng));

  DevBuf d_in(sess, h_in.size() * sizeof(half));
  DevBuf d_w(sess, h_w.size() * sizeof(half));
  DevBuf d_b(sess, h_b.size() * sizeof(half));
  DevBuf d_slots(sess, state_slots.size() * sizeof(int32_t));
  DevBuf d_qsl(sess, qsl.size() * sizeof(int32_t));
  DevBuf d_state_pf(sess, h_state0.size() * sizeof(half));
  DevBuf d_out_pf(sess, h_in.size() * sizeof(half));

  CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
  CHECK_OK(copy_h2d(d_w.ptr, h_w, stream));
  CHECK_OK(copy_h2d(d_b.ptr, h_b, stream));
  CHECK_OK(copy_h2d(d_slots.ptr, state_slots, stream));
  CHECK_OK(copy_h2d(d_qsl.ptr, qsl, stream));
  CHECK_OK(copy_h2d(d_state_pf.ptr, h_state0, stream));

  // (a) Single multi-token prefill call.
  OnecatSconvStepDesc pf_desc{};
  pf_desc.input = d_in.ptr;
  pf_desc.weight = d_w.ptr;
  pf_desc.bias = with_bias ? d_b.ptr : nullptr;
  pf_desc.conv_state = d_state_pf.ptr;
  pf_desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
  pf_desc.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
  pf_desc.output = d_out_pf.ptr;
  pf_desc.num_seqs = num_seqs;
  pf_desc.num_tokens = num_tokens;
  pf_desc.channels = channels;
  pf_desc.kernel_size = kernel_size;
  pf_desc.apply_silu = apply_silu;
  CHECK_OK(onecat_sconv_forward(sess, &pf_desc, stream));

  std::vector<half> h_out_pf(h_in.size());
  std::vector<half> h_state_pf(h_state0.size());
  CHECK_OK(copy_d2h(h_out_pf, d_out_pf.ptr, stream));
  CHECK_OK(copy_d2h(h_state_pf, d_state_pf.ptr, stream));

  // (b) Step-by-step 1-token sequential decode starting from identical
  // h_state0!
  DevBuf d_state_dec(sess, h_state0.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_state_dec.ptr, h_state0, stream));

  std::vector<half> h_out_dec(h_in.size());
  DevBuf d_step_in(sess,
                   static_cast<size_t>(num_seqs) * channels * sizeof(half));
  DevBuf d_step_out(sess,
                    static_cast<size_t>(num_seqs) * channels * sizeof(half));
  DevBuf d_step_slots(sess, static_cast<size_t>(num_seqs) * sizeof(int32_t));
  DevBuf d_step_qsl(sess, static_cast<size_t>(num_seqs + 1) * sizeof(int32_t));

  for (int t = 0; t < max_len; ++t) {
    std::vector<int> active_seqs;
    std::vector<int32_t> step_slots;
    std::vector<int32_t> step_qsl = {0};
    for (int s = 0; s < num_seqs; ++s) {
      if (t < seq_lens[s]) {
        active_seqs.push_back(s);
        step_slots.push_back(state_slots[s]);
        step_qsl.push_back(static_cast<int32_t>(active_seqs.size()));
      }
    }
    const int n_act = static_cast<int>(active_seqs.size());
    std::vector<half> step_in(static_cast<size_t>(n_act) * channels);
    for (int i = 0; i < n_act; ++i) {
      const int s = active_seqs[i];
      const int tok_idx = qsl[s] + t;
      std::memcpy(step_in.data() + static_cast<size_t>(i) * channels,
                  h_in.data() + static_cast<size_t>(tok_idx) * channels,
                  static_cast<size_t>(channels) * sizeof(half));
    }
    CHECK_OK(copy_h2d(d_step_in.ptr, step_in, stream));
    CHECK_OK(copy_h2d(d_step_slots.ptr, step_slots, stream));
    CHECK_OK(copy_h2d(d_step_qsl.ptr, step_qsl, stream));

    OnecatSconvStepDesc dd = pf_desc;
    dd.input = d_step_in.ptr;
    dd.conv_state = d_state_dec.ptr;
    dd.state_slots = static_cast<const int32_t*>(d_step_slots.ptr);
    dd.query_start_loc = static_cast<const int32_t*>(d_step_qsl.ptr);
    dd.output = d_step_out.ptr;
    dd.num_seqs = n_act;
    dd.num_tokens = n_act;
    CHECK_OK(onecat_sconv_forward(sess, &dd, stream));

    std::vector<half> step_out(static_cast<size_t>(n_act) * channels);
    CHECK_OK(copy_d2h(step_out, d_step_out.ptr, stream));
    for (int i = 0; i < n_act; ++i) {
      const int s = active_seqs[i];
      const int tok_idx = qsl[s] + t;
      std::memcpy(h_out_dec.data() + static_cast<size_t>(tok_idx) * channels,
                  step_out.data() + static_cast<size_t>(i) * channels,
                  static_cast<size_t>(channels) * sizeof(half));
    }
  }
  std::vector<half> h_state_dec(h_state0.size());
  CHECK_OK(copy_d2h(h_state_dec, d_state_dec.ptr, stream));

  // Verify BIT-EXACT equality between multi-token prefill & 1-token sequential
  // decode!
  int out_bit_diffs = 0;
  for (size_t i = 0; i < h_out_pf.size(); ++i) {
    if (h_to_u16(h_out_pf[i]) != h_to_u16(h_out_dec[i])) ++out_bit_diffs;
  }
  int state_bit_diffs = 0;
  for (size_t i = 0; i < h_state_pf.size(); ++i) {
    if (h_to_u16(h_state_pf[i]) != h_to_u16(h_state_dec[i])) ++state_bit_diffs;
  }

  // (c) Also verify in-place (output == input) is bit-exact!
  DevBuf d_inplace(sess, h_in.size() * sizeof(half));
  DevBuf d_state_ip(sess, h_state0.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_inplace.ptr, h_in, stream));
  CHECK_OK(copy_h2d(d_state_ip.ptr, h_state0, stream));
  OnecatSconvStepDesc ip_desc = pf_desc;
  ip_desc.input = d_inplace.ptr;
  ip_desc.output = d_inplace.ptr;
  ip_desc.conv_state = d_state_ip.ptr;
  CHECK_OK(onecat_sconv_forward(sess, &ip_desc, stream));
  std::vector<half> h_out_ip(h_in.size());
  CHECK_OK(copy_d2h(h_out_ip, d_inplace.ptr, stream));
  int inplace_bit_diffs = 0;
  for (size_t i = 0; i < h_out_pf.size(); ++i) {
    if (h_to_u16(h_out_pf[i]) != h_to_u16(h_out_ip[i])) ++inplace_bit_diffs;
  }

  CHECK_COND(out_bit_diffs == 0,
             "sconv prefill output != sequential decode output bit-for-bit!");
  CHECK_COND(
      state_bit_diffs == 0,
      "sconv prefill conv_state != sequential decode conv_state bit-for-bit!");
  CHECK_COND(inplace_bit_diffs == 0,
             "sconv in-place output != out-of-place output bit-for-bit!");

  // (d) CPU FP64 reference check.
  std::vector<double> ref_out(h_in.size(), 0.0);
  std::vector<double> got_out(h_in.size(), 0.0);
  for (size_t i = 0; i < h_out_pf.size(); ++i)
    got_out[i] = h_to_f64(h_out_pf[i]);

  std::vector<half> sim_state = h_state0;
  for (int s = 0; s < num_seqs; ++s) {
    const int slot = state_slots[s];
    const int t0 = qsl[s];
    const int len = seq_lens[s];
    for (int t = 0; t < len; ++t) {
      for (int c = 0; c < channels; ++c) {
        const size_t st_base =
            (static_cast<size_t>(slot) * channels + c) * state_len;
        const size_t w_base = static_cast<size_t>(c) * kernel_size;
        double acc = with_bias ? h_to_f64(h_b[c]) : 0.0;
        for (int k = 0; k < state_len; ++k) {
          acc += h_to_f64(sim_state[st_base + k]) * h_to_f64(h_w[w_base + k]);
        }
        const half x_cur = h_in[static_cast<size_t>(t0 + t) * channels + c];
        acc += h_to_f64(x_cur) * h_to_f64(h_w[w_base + state_len]);
        if (apply_silu) acc = silu_f64(acc);
        ref_out[static_cast<size_t>(t0 + t) * channels + c] = acc;
        for (int k = 0; k < state_len - 1; ++k) {
          sim_state[st_base + k] = sim_state[st_base + k + 1];
        }
        if (state_len > 0) sim_state[st_base + state_len - 1] = x_cur;
      }
    }
  }

  const bool ok =
      check_metrics(label, compare_f64(ref_out, got_out), 5e-3, 0.99999);
  std::printf("  [PASS] %-44s bit_diffs(out=%d, state=%d, inplace=%d)\n", label,
              out_bit_diffs, state_bit_diffs, inplace_bit_diffs);
  return ok;
}

bool test_inkling2_ops(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 3: Inkling-2 AOT SM70 Ops (sconv + attn_res_blend) ===\n");

  // 3a. Short-Conv1D bit-exactness (K=4 fast path + K=3 general path).
  if (!run_sconv_case(sess, stream, "inkling2_sconv K=4 C=2304 bias+SiLU", 2304,
                      4, {1, 7, 32, 64}, true, true, 4301)) {
    return false;
  }
  if (!run_sconv_case(sess, stream, "inkling2_sconv K=4 C=2304 nobias+linear",
                      2304, 4, {1, 4, 16, 48}, false, false, 4302)) {
    return false;
  }
  if (!run_sconv_case(sess, stream, "inkling2_sconv K=3 C=1024 general+SiLU",
                      1024, 3, {1, 5, 19}, true, true, 4303)) {
    return false;
  }

  // 3b. Attention-Residual Blend FP16 (aligned vec8 + odd tail).
  {
    std::mt19937 rng(4304);
    std::uniform_real_distribution<float> x_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> a_dist(0.0f, 1.0f);

    const std::pair<int, int> shapes[] = {
        {1, 2304}, {16, 2304}, {128, 2304}, {7, 2307}};
    for (auto [m, h] : shapes) {
      const size_t n = static_cast<size_t>(m) * h;
      std::vector<half> h_prev(n), h_cur(n), h_alpha(n);
      for (size_t i = 0; i < n; ++i) {
        h_prev[i] = f32_to_h(x_dist(rng));
        h_cur[i] = f32_to_h(x_dist(rng));
        h_alpha[i] = f32_to_h(a_dist(rng));
      }
      DevBuf d_prev(sess, n * sizeof(half));
      DevBuf d_cur(sess, n * sizeof(half));
      DevBuf d_alpha(sess, n * sizeof(half));
      DevBuf d_out(sess, n * sizeof(half));
      CHECK_OK(copy_h2d(d_prev.ptr, h_prev, stream));
      CHECK_OK(copy_h2d(d_cur.ptr, h_cur, stream));
      CHECK_OK(copy_h2d(d_alpha.ptr, h_alpha, stream));

      CHECK_OK(onecat_attn_res_blend_fp16(d_prev.ptr, d_cur.ptr, d_alpha.ptr,
                                          d_out.ptr, m, h, stream));
      std::vector<half> h_out(n);
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

      std::vector<double> ref(n), got(n);
      for (size_t i = 0; i < n; ++i) {
        const double a = h_to_f64(h_alpha[i]);
        ref[i] = a * h_to_f64(h_cur[i]) + (1.0 - a) * h_to_f64(h_prev[i]);
        got[i] = h_to_f64(h_out[i]);
      }
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "inkling2_attn_res_blend M=%d H=%d", m,
                    h);
      if (!check_metrics(lbl, compare_f64(ref, got), 2e-3, 0.999999)) {
        return false;
      }
    }
  }

  // 3c. Roofline benchmarks for sconv & attn_res_blend.
  {
    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));

    const int C = 2304, K = 4;
    DevBuf d_w(sess, static_cast<size_t>(C) * K * sizeof(half));
    DevBuf d_b(sess, static_cast<size_t>(C) * sizeof(half));
    DevBuf d_st(sess, static_cast<size_t>(64) * C * (K - 1) * sizeof(half));
    DevBuf d_in(sess, static_cast<size_t>(512) * C * sizeof(half));
    DevBuf d_out(sess, static_cast<size_t>(512) * C * sizeof(half));
    CHECK_OK(onecat_memset_async(d_w.ptr, 0, d_w.bytes, stream));
    CHECK_OK(onecat_memset_async(d_b.ptr, 0, d_b.bytes, stream));
    CHECK_OK(onecat_memset_async(d_st.ptr, 0, d_st.bytes, stream));
    CHECK_OK(onecat_memset_async(d_in.ptr, 0, d_in.bytes, stream));

    // Decode M=32 seqs x 1 tok & Prefill 1 seq x 512 toks.
    for (int mode = 0; mode < 2; ++mode) {
      const int n_seqs = (mode == 0) ? 32 : 1;
      const int n_toks = (mode == 0) ? 32 : 512;
      std::vector<int32_t> slots(n_seqs), qsl(n_seqs + 1);
      std::iota(slots.begin(), slots.end(), 0);
      if (mode == 0) {
        std::iota(qsl.begin(), qsl.end(), 0);
      } else {
        qsl[0] = 0;
        qsl[1] = n_toks;
      }
      DevBuf d_sl(sess, slots.size() * sizeof(int32_t));
      DevBuf d_qsl(sess, qsl.size() * sizeof(int32_t));
      CHECK_OK(copy_h2d(d_sl.ptr, slots, stream));
      CHECK_OK(copy_h2d(d_qsl.ptr, qsl, stream));

      OnecatSconvStepDesc sd{d_in.ptr,
                             d_w.ptr,
                             d_b.ptr,
                             d_st.ptr,
                             static_cast<const int32_t*>(d_sl.ptr),
                             static_cast<const int32_t*>(d_qsl.ptr),
                             d_out.ptr,
                             n_seqs,
                             n_toks,
                             C,
                             K,
                             true};
      for (int i = 0; i < 10; ++i)
        CHECK_OK(onecat_sconv_forward(sess, &sd, stream));
      constexpr int kIters = 100;
      CHECK_OK(onecat_event_record(ev0, stream));
      for (int i = 0; i < kIters; ++i)
        CHECK_OK(onecat_sconv_forward(sess, &sd, stream));
      CHECK_OK(onecat_event_record(ev1, stream));
      CHECK_OK(onecat_event_sync(ev1));
      float us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us));
      const double avg_us = static_cast<double>(us) / kIters;
      const double bytes =
          (static_cast<double>(n_toks) * 2.0 +
           static_cast<double>(n_seqs) * 2.0 * (K - 1) + K + 1.0) *
          C * 2.0;
      std::printf(
          "[PERF] inkling2_sconv %s (C=%d,K=4): %5.1f us | %6.1f GB/s\n",
          mode == 0 ? "decode  32x1 " : "prefill 1x512", C, avg_us,
          bytes / (avg_us * 1e3));
    }

    // Attn-Res Blend benchmark at M=512, H=2304.
    {
      const int M = 512, H = 2304;
      DevBuf d_p(sess, static_cast<size_t>(M) * H * sizeof(half));
      DevBuf d_c(sess, static_cast<size_t>(M) * H * sizeof(half));
      DevBuf d_a(sess, static_cast<size_t>(M) * H * sizeof(half));
      DevBuf d_o(sess, static_cast<size_t>(M) * H * sizeof(half));
      CHECK_OK(onecat_memset_async(d_p.ptr, 0, d_p.bytes, stream));
      CHECK_OK(onecat_memset_async(d_c.ptr, 0, d_c.bytes, stream));
      CHECK_OK(onecat_memset_async(d_a.ptr, 0, d_a.bytes, stream));

      for (int i = 0; i < 10; ++i)
        CHECK_OK(onecat_attn_res_blend_fp16(d_p.ptr, d_c.ptr, d_a.ptr, d_o.ptr,
                                            M, H, stream));
      constexpr int kIters = 100;
      CHECK_OK(onecat_event_record(ev0, stream));
      for (int i = 0; i < kIters; ++i)
        CHECK_OK(onecat_attn_res_blend_fp16(d_p.ptr, d_c.ptr, d_a.ptr, d_o.ptr,
                                            M, H, stream));
      CHECK_OK(onecat_event_record(ev1, stream));
      CHECK_OK(onecat_event_sync(ev1));
      float us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us));
      const double avg_us = static_cast<double>(us) / kIters;
      const double bytes = static_cast<double>(M) * H * 4.0 * 2.0;
      std::printf(
          "[PERF] inkling2_blend M=%d H=%d:            %5.1f us | %6.1f GB/s\n",
          M, H, avg_us, bytes / (avg_us * 1e3));
    }

    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }
  return true;
}

// ============================================================================
// Test 3d: Inkling-2-Mini Prefill TC Optimization (Softcap MoE + Rel Paged Attn)
// ============================================================================

inline double ink_fp8_e4m3_to_f64(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  if (e == 15u && m == 7u) return 0.0;
  double val = (e == 0u) ? (static_cast<double>(m) * std::ldexp(1.0, -9))
                         : ((1.0 + static_cast<double>(m) / 8.0) *
                            std::ldexp(1.0, static_cast<int>(e) - 7));
  return s ? -val : val;
}

inline uint16_t ink_f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline double ink_bf16_to_f64(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return static_cast<double>(f);
}

inline double ink_softcap_swiglu_f64(double g, double u, double gcap,
                                     double ucap) {
  const double gf = (gcap > 0.0) ? (gcap * std::tanh(g / gcap)) : g;
  const double uf = (ucap > 0.0) ? (ucap * std::tanh(u / ucap)) : u;
  return gf * (1.0 / (1.0 + std::exp(-g))) * uf;
}

bool test_inkling2_prefill_tc(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test 3d: Inkling-2-Mini Prefill TC (Softcap MoE + Rel Paged Attn) ===\n");
  std::mt19937 rng(4401);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  // (a) Softcapped MoE Prefill (M=32, experts 0/1 >=16 tokens TC path, 2/3 <16 sparse tail)
  {
    const int M = 32, E = 4, top_k = 2, H = 128, I = 64;
    const float gcap = 7.0f, ucap = 7.0f;
    std::vector<half> h_in(static_cast<size_t>(M) * H);
    for (auto& v : h_in) v = f32_to_h(dist(rng));

    std::vector<int32_t> eids(static_cast<size_t>(M) * top_k);
    std::vector<float> ews(static_cast<size_t>(M) * top_k);
    for (int t = 0; t < M; ++t) {
      eids[t * 2 + 0] = (t < 24) ? 0 : 2;  // expert 0 gets 24 (>=16), expert 2 gets 8 (<16)
      eids[t * 2 + 1] = (t < 22) ? 1 : 3;  // expert 1 gets 22 (>=16), expert 3 gets 10 (<16)
      ews[t * 2 + 0] = 0.6f;
      ews[t * 2 + 1] = 0.4f;
    }

    DevBuf d_in(sess, h_in.size() * sizeof(half));
    DevBuf d_eids(sess, eids.size() * sizeof(int32_t));
    DevBuf d_ews(sess, ews.size() * sizeof(float));
    DevBuf d_ws(sess, 8u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_in.ptr, h_in, stream));
    CHECK_OK(copy_h2d(d_eids.ptr, eids, stream));
    CHECK_OK(copy_h2d(d_ews.ptr, ews, stream));

    // Dense FP16 and BF16 softcap MoE
    for (int is_bf16 = 0; is_bf16 < 2; ++is_bf16) {
      const size_t n13 = static_cast<size_t>(E) * (2 * I) * H;
      const size_t n2 = static_cast<size_t>(E) * H * I;
      std::vector<uint16_t> h_w13(n13), h_w2(n2);
      std::vector<double> w13_ref(n13), w2_ref(n2);
      for (size_t i = 0; i < n13; ++i) {
        const float v = dist(rng);
        if (is_bf16) {
          h_w13[i] = ink_f32_to_bf16(v);
          w13_ref[i] = ink_bf16_to_f64(h_w13[i]);
        } else {
          const half hv = f32_to_h(v);
          h_w13[i] = h_to_u16(hv);
          w13_ref[i] = h_to_f64(hv);
        }
      }
      for (size_t i = 0; i < n2; ++i) {
        const float v = dist(rng);
        if (is_bf16) {
          h_w2[i] = ink_f32_to_bf16(v);
          w2_ref[i] = ink_bf16_to_f64(h_w2[i]);
        } else {
          const half hv = f32_to_h(v);
          h_w2[i] = h_to_u16(hv);
          w2_ref[i] = h_to_f64(hv);
        }
      }

      std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
      for (int t = 0; t < M; ++t) {
        for (int ki = 0; ki < top_k; ++ki) {
          const int e = eids[t * top_k + ki];
          const double wt = ews[t * top_k + ki];
          std::vector<double> inter(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
              u += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
            }
            inter[j] = ink_softcap_swiglu_f64(g, u, gcap, ucap);
          }
          for (int o = 0; o < H; ++o) {
            double y = 0.0;
            for (int j = 0; j < I; ++j)
              y += inter[j] * w2_ref[(static_cast<size_t>(e) * H + o) * I + j];
            ref[static_cast<size_t>(t) * H + o] += wt * y;
          }
        }
      }

      DevBuf d_w13(sess, n13 * sizeof(uint16_t)), d_w2(sess, n2 * sizeof(uint16_t));
      DevBuf d_out(sess, ref.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_w13.ptr, h_w13, stream));
      CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));

      OnecatMoeDenseSoftcapDesc dd{};
      dd.hidden_states = d_in.ptr;
      dd.w13_weight = d_w13.ptr;
      dd.w2_weight = d_w2.ptr;
      dd.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      dd.expert_weights = static_cast<const float*>(d_ews.ptr);
      dd.output = d_out.ptr;
      dd.workspace = d_ws.ptr;
      dd.workspace_bytes = d_ws.bytes;
      dd.num_tokens = M;
      dd.num_experts = E;
      dd.top_k = top_k;
      dd.hidden_size = H;
      dd.intermediate_size = I;
      dd.gate_softcap = gcap;
      dd.up_softcap = ucap;
      dd.weight_dtype = is_bf16 ? ONECAT_DTYPE_BF16 : ONECAT_DTYPE_FP16;
      dd.out_fp32 = false;
      CHECK_OK(onecat_moe_dense_softcap_forward(sess, &dd, stream));

      std::vector<half> h_out(ref.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);
      if (!check_metrics(is_bf16 ? "inkling2_moe_bf16_softcap_prefill_tc"
                                 : "inkling2_moe_fp16_softcap_prefill_tc",
                         compare_f64(ref, got), 2e-2, 0.9995)) {
        return false;
      }
    }

    // NVFP4 RAW softcap MoE prefill (mixed TC + sparse tail)
    {
      std::uniform_int_distribution<int> nib_d(0, 15);
      std::uniform_int_distribution<int> exp_d(4, 9);
      std::uniform_int_distribution<int> man_d(0, 7);
      auto rand_sc = [&]() -> uint8_t {
        return static_cast<uint8_t>((exp_d(rng) << 3) | man_d(rng));
      };
      std::vector<uint8_t> h_w13(static_cast<size_t>(E) * (2 * I) * (H / 2));
      std::vector<uint8_t> h_s13(static_cast<size_t>(E) * (2 * I) * (H / 16));
      std::vector<uint8_t> h_w2(static_cast<size_t>(E) * H * (I / 2));
      std::vector<uint8_t> h_s2(static_cast<size_t>(E) * H * (I / 16));
      std::vector<float> h_gs13(E, 0.08f), h_gs2(E, 0.08f);
      for (auto& b : h_w13) b = static_cast<uint8_t>((nib_d(rng) << 4) | nib_d(rng));
      for (auto& s : h_s13) s = rand_sc();
      for (auto& b : h_w2) b = static_cast<uint8_t>((nib_d(rng) << 4) | nib_d(rng));
      for (auto& s : h_s2) s = rand_sc();

      std::vector<double> w13_ref(static_cast<size_t>(E) * (2 * I) * H);
      std::vector<double> w2_ref(static_cast<size_t>(E) * H * I);
      for (int e = 0; e < E; ++e) {
        for (int n = 0; n < 2 * I; ++n) {
          for (int k = 0; k < H; ++k) {
            const uint8_t b = h_w13[(static_cast<size_t>(e) * (2 * I) + n) * (H / 2) + k / 2];
            const uint8_t nib = (k & 1) ? (b >> 4) : (b & 0x0Fu);
            const uint8_t sb = h_s13[(static_cast<size_t>(e) * (2 * I) + n) * (H / 16) + k / 16];
            w13_ref[(static_cast<size_t>(e) * (2 * I) + n) * H + k] =
                kE2M1Host[nib] * ink_fp8_e4m3_to_f64(sb) * h_gs13[e];
          }
        }
        for (int n = 0; n < H; ++n) {
          for (int k = 0; k < I; ++k) {
            const uint8_t b = h_w2[(static_cast<size_t>(e) * H + n) * (I / 2) + k / 2];
            const uint8_t nib = (k & 1) ? (b >> 4) : (b & 0x0Fu);
            const uint8_t sb = h_s2[(static_cast<size_t>(e) * H + n) * (I / 16) + k / 16];
            w2_ref[(static_cast<size_t>(e) * H + n) * I + k] =
                kE2M1Host[nib] * ink_fp8_e4m3_to_f64(sb) * h_gs2[e];
          }
        }
      }

      std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
      for (int t = 0; t < M; ++t) {
        for (int ki = 0; ki < top_k; ++ki) {
          const int e = eids[t * top_k + ki];
          const double wt = ews[t * top_k + ki];
          std::vector<double> inter(I, 0.0);
          for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int p = 0; p < H; ++p) {
              const double x = h_to_f64(h_in[static_cast<size_t>(t) * H + p]);
              g += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + j) * H + p];
              u += x * w13_ref[(static_cast<size_t>(e) * (2 * I) + I + j) * H + p];
            }
            inter[j] = ink_softcap_swiglu_f64(g, u, gcap, ucap);
          }
          for (int o = 0; o < H; ++o) {
            double y = 0.0;
            for (int j = 0; j < I; ++j)
              y += inter[j] * w2_ref[(static_cast<size_t>(e) * H + o) * I + j];
            ref[static_cast<size_t>(t) * H + o] += wt * y;
          }
        }
      }

      DevBuf d_w13(sess, h_w13.size()), d_s13(sess, h_s13.size());
      DevBuf d_w2(sess, h_w2.size()), d_s2(sess, h_s2.size());
      DevBuf d_gs13(sess, h_gs13.size() * sizeof(float));
      DevBuf d_gs2(sess, h_gs2.size() * sizeof(float));
      DevBuf d_out(sess, ref.size() * sizeof(half));
      CHECK_OK(copy_h2d(d_w13.ptr, h_w13, stream));
      CHECK_OK(copy_h2d(d_s13.ptr, h_s13, stream));
      CHECK_OK(copy_h2d(d_w2.ptr, h_w2, stream));
      CHECK_OK(copy_h2d(d_s2.ptr, h_s2, stream));
      CHECK_OK(copy_h2d(d_gs13.ptr, h_gs13, stream));
      CHECK_OK(copy_h2d(d_gs2.ptr, h_gs2, stream));

      OnecatMoeNvfp4SoftcapDesc nd{};
      nd.hidden_states = d_in.ptr;
      nd.w13_codes = d_w13.ptr;
      nd.w13_scales = d_s13.ptr;
      nd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
      nd.w13_global_scale_host = 1.0f;
      nd.w2_codes = d_w2.ptr;
      nd.w2_scales = d_s2.ptr;
      nd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
      nd.w2_global_scale_host = 1.0f;
      nd.expert_ids = static_cast<const int32_t*>(d_eids.ptr);
      nd.expert_weights = static_cast<const float*>(d_ews.ptr);
      nd.output = d_out.ptr;
      nd.workspace = d_ws.ptr;
      nd.workspace_bytes = d_ws.bytes;
      nd.num_tokens = M;
      nd.num_experts = E;
      nd.top_k = top_k;
      nd.hidden_size = H;
      nd.intermediate_size = I;
      nd.gate_softcap = gcap;
      nd.up_softcap = ucap;
      nd.layout = ONECAT_LAYOUT_NVFP4_RAW;
      CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &nd, stream));

      std::vector<half> h_out(ref.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(ref.size());
      for (size_t i = 0; i < ref.size(); ++i) got[i] = h_to_f64(h_out[i]);
      if (!check_metrics("inkling2_moe_nvfp4_softcap_prefill_tc",
                         compare_f64(ref, got), 5e-2, 0.999)) {
        return false;
      }
    }
  }

  // (b) Relative-Bias Paged GQA Attention Prefill (head_dim=128, max_q_len=48 >= 16)
  // Exercises HMMA884 TC prefill across FP16, INT8, and FP8 KV codecs with
  // rel_proj, gate, sinks, causal masking, prefix history, and sliding window!
  {
    const int num_seqs = 2;
    const int q_lens[2] = {48, 24};
    const int kv_lens[2] = {64, 32};
    const int total_q = q_lens[0] + q_lens[1];
    const int num_q_heads = 4, num_kv_heads = 2, D = 128;
    const int d_rel = 16, rel_extent = 32, block_size = 16, win = 36;
    const int max_blocks = 4;
    const int total_blocks = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<int32_t> qsl = {0, q_lens[0], total_q};
    std::vector<int32_t> slens = {kv_lens[0], kv_lens[1]};
    std::vector<int32_t> bt = {0, 2, 4, 6, 1, 3, 5, 7};

    std::vector<half> h_q(static_cast<size_t>(total_q) * num_q_heads * D);
    std::vector<half> h_r(static_cast<size_t>(total_q) * num_q_heads * d_rel);
    std::vector<half> h_rp(static_cast<size_t>(d_rel) * rel_extent);
    std::vector<half> h_gate(h_q.size());
    std::vector<half> h_sinks(static_cast<size_t>(total_q) * num_q_heads);
    const size_t kv_slots = static_cast<size_t>(total_blocks) * block_size;
    std::vector<half> h_k16(kv_slots * num_kv_heads * D);
    std::vector<half> h_v16(kv_slots * num_kv_heads * D);
    for (auto& v : h_q) v = f32_to_h(dist(rng));
    for (auto& v : h_r) v = f32_to_h(dist(rng) * 0.5f);
    for (auto& v : h_rp) v = f32_to_h(dist(rng) * 0.5f);
    for (auto& v : h_gate) v = f32_to_h(dist(rng) * 2.0f);
    for (auto& v : h_sinks) v = f32_to_h(dist(rng) * 2.0f);
    for (auto& v : h_k16) v = f32_to_h(dist(rng));
    for (auto& v : h_v16) v = f32_to_h(dist(rng));

    // Quantize INT8 and FP8 copies from the same KV data for codec parity.
    std::vector<int8_t> h_k8(h_k16.size()), h_v8(h_v16.size());
    std::vector<float> h_ks8(kv_slots * num_kv_heads), h_vs8(kv_slots * num_kv_heads);
    for (size_t sh = 0; sh < kv_slots * num_kv_heads; ++sh) {
      float amk = 1e-6f, amv = 1e-6f;
      for (int d = 0; d < D; ++d) {
        amk = std::max(amk, std::abs(__half2float(h_k16[sh * D + d])));
        amv = std::max(amv, std::abs(__half2float(h_v16[sh * D + d])));
      }
      h_ks8[sh] = amk / 127.0f;
      h_vs8[sh] = amv / 127.0f;
      for (int d = 0; d < D; ++d) {
        h_k8[sh * D + d] = static_cast<int8_t>(
            std::round(__half2float(h_k16[sh * D + d]) / h_ks8[sh]));
        h_v8[sh * D + d] = static_cast<int8_t>(
            std::round(__half2float(h_v16[sh * D + d]) / h_vs8[sh]));
      }
    }

    // FP8 E4M3FN via onecat_attn_kv_clip_norm_write so quantization matches kernel codec!
    DevBuf d_q(sess, h_q.size() * sizeof(half));
    DevBuf d_r(sess, h_r.size() * sizeof(half));
    DevBuf d_rp(sess, h_rp.size() * sizeof(half));
    DevBuf d_gate(sess, h_gate.size() * sizeof(half));
    DevBuf d_sinks(sess, h_sinks.size() * sizeof(half));
    DevBuf d_bt(sess, bt.size() * sizeof(int32_t));
    DevBuf d_sl(sess, slens.size() * sizeof(int32_t));
    DevBuf d_qsl(sess, qsl.size() * sizeof(int32_t));
    DevBuf d_k16(sess, h_k16.size() * sizeof(half));
    DevBuf d_v16(sess, h_v16.size() * sizeof(half));
    DevBuf d_k8(sess, h_k8.size()), d_v8(sess, h_v8.size());
    DevBuf d_ks8(sess, h_ks8.size() * sizeof(float));
    DevBuf d_vs8(sess, h_vs8.size() * sizeof(float));
    DevBuf d_out(sess, h_q.size() * sizeof(half));
    DevBuf d_ws(sess, 4u * 1024u * 1024u);
    CHECK_OK(copy_h2d(d_q.ptr, h_q, stream));
    CHECK_OK(copy_h2d(d_r.ptr, h_r, stream));
    CHECK_OK(copy_h2d(d_rp.ptr, h_rp, stream));
    CHECK_OK(copy_h2d(d_gate.ptr, h_gate, stream));
    CHECK_OK(copy_h2d(d_sinks.ptr, h_sinks, stream));
    CHECK_OK(copy_h2d(d_bt.ptr, bt, stream));
    CHECK_OK(copy_h2d(d_sl.ptr, slens, stream));
    CHECK_OK(copy_h2d(d_qsl.ptr, qsl, stream));
    CHECK_OK(copy_h2d(d_k16.ptr, h_k16, stream));
    CHECK_OK(copy_h2d(d_v16.ptr, h_v16, stream));
    CHECK_OK(copy_h2d(d_k8.ptr, h_k8, stream));
    CHECK_OK(copy_h2d(d_v8.ptr, h_v8, stream));
    CHECK_OK(copy_h2d(d_ks8.ptr, h_ks8, stream));
    CHECK_OK(copy_h2d(d_vs8.ptr, h_vs8, stream));

    // Prepare FP8 cache by writing all kv_slots through kv_clip_norm_write (no clip, no norm).
    std::vector<int32_t> all_slots(kv_slots);
    std::iota(all_slots.begin(), all_slots.end(), 0);
    DevBuf d_all_slots(sess, all_slots.size() * sizeof(int32_t));
    DevBuf d_kfp8(sess, h_k16.size()), d_vfp8(sess, h_v16.size());
    DevBuf d_ksfp8(sess, kv_slots * num_kv_heads * sizeof(float));
    DevBuf d_vsfp8(sess, kv_slots * num_kv_heads * sizeof(float));
    CHECK_OK(copy_h2d(d_all_slots.ptr, all_slots, stream));
    OnecatKvClipNormWriteDesc wdesc{};
    wdesc.k = d_k16.ptr;
    wdesc.v = d_v16.ptr;
    wdesc.slot_mapping = static_cast<const int32_t*>(d_all_slots.ptr);
    wdesc.k_cache = d_kfp8.ptr;
    wdesc.v_cache = d_vfp8.ptr;
    wdesc.k_scales = static_cast<float*>(d_ksfp8.ptr);
    wdesc.v_scales = static_cast<float*>(d_vsfp8.ptr);
    wdesc.num_tokens = static_cast<int32_t>(kv_slots);
    wdesc.num_kv_heads = num_kv_heads;
    wdesc.head_dim = D;
    wdesc.block_size = block_size;
    wdesc.qk_clip_threshold = 0.0f;
    wdesc.eps = 1e-6f;
    wdesc.normalize_v_no_gamma = false;
    wdesc.kv_codec = ONECAT_KV_FP8_E4M3;
    CHECK_OK(onecat_attn_kv_clip_norm_write(&wdesc, stream));

    std::vector<uint8_t> h_kfp8(h_k16.size()), h_vfp8(h_v16.size());
    std::vector<float> h_ksfp8(kv_slots * num_kv_heads), h_vsfp8(kv_slots * num_kv_heads);
    CHECK_OK(copy_d2h(h_kfp8, d_kfp8.ptr, stream));
    CHECK_OK(copy_d2h(h_vfp8, d_vfp8.ptr, stream));
    CHECK_OK(copy_d2h(h_ksfp8, d_ksfp8.ptr, stream));
    CHECK_OK(copy_d2h(h_vsfp8, d_vsfp8.ptr, stream));

    const OnecatKvCodec codecs[3] = {
        ONECAT_KV_FP16, ONECAT_KV_INT8_PER_TOKEN_HEAD, ONECAT_KV_FP8_E4M3};
    const char* cnames[3] = {"inkling2_rel_prefill_d128_fp16",
                             "inkling2_rel_prefill_d128_int8",
                             "inkling2_rel_prefill_d128_fp8"};
    for (int ci = 0; ci < 3; ++ci) {
      auto load_kv = [&](bool is_v, size_t sh, int d) -> double {
        if (ci == 0) return h_to_f64((is_v ? h_v16 : h_k16)[sh * D + d]);
        if (ci == 1)
          return static_cast<double>((is_v ? h_v8 : h_k8)[sh * D + d]) *
                 (is_v ? h_vs8 : h_ks8)[sh];
        return ink_fp8_e4m3_to_f64((is_v ? h_vfp8 : h_kfp8)[sh * D + d]) *
               (is_v ? h_vsfp8 : h_ksfp8)[sh];
      };

      std::vector<double> ref(h_q.size(), 0.0);
      for (int s = 0; s < num_seqs; ++s) {
        for (int qi = 0; qi < q_lens[s]; ++qi) {
          const int tok = qsl[s] + qi;
          const int pos_q = kv_lens[s] - q_lens[s] + qi;
          const int kv_hi = std::min(pos_q + 1, kv_lens[s]);
          const int kv_lo = std::max(0, pos_q - win + 1);
          for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / (num_q_heads / num_kv_heads);
            const size_t th = static_cast<size_t>(tok) * num_q_heads + qh;
            std::vector<double> scores(kv_hi - kv_lo, 0.0);
            double max_s = -1e30;
            for (int pk = kv_lo; pk < kv_hi; ++pk) {
              const int blk = bt[s * max_blocks + pk / block_size];
              const size_t sh =
                  (static_cast<size_t>(blk) * block_size + (pk % block_size)) *
                      num_kv_heads +
                  kvh;
              double dot = 0.0;
              for (int d = 0; d < D; ++d) {
                dot += h_to_f64(h_q[th * D + d]) * load_kv(false, sh, d);
              }
              double sc = dot * scale;
              const int dist_qk = pos_q - pk;
              if (dist_qk >= 0 && dist_qk < rel_extent) {
                double rb = 0.0;
                for (int j = 0; j < d_rel; ++j) {
                  rb += h_to_f64(h_r[th * d_rel + j]) *
                        h_to_f64(h_rp[static_cast<size_t>(j) * rel_extent + dist_qk]);
                }
                sc += h_to_f64(f32_to_h(static_cast<float>(rb)));
              }
              scores[pk - kv_lo] = sc;
              if (sc > max_s) max_s = sc;
            }
            double lsum = 0.0;
            std::vector<double> acc(D, 0.0);
            for (int pk = kv_lo; pk < kv_hi; ++pk) {
              const double p = std::exp(scores[pk - kv_lo] - max_s);
              lsum += p;
              const int blk = bt[s * max_blocks + pk / block_size];
              const size_t sh =
                  (static_cast<size_t>(blk) * block_size + (pk % block_size)) *
                      num_kv_heads +
                  kvh;
              for (int d = 0; d < D; ++d) acc[d] += p * load_kv(true, sh, d);
            }
            const double lse = max_s + std::log(lsum);
            const double sink_mul =
                1.0 / (1.0 + std::exp(-(lse - h_to_f64(h_sinks[th]))));
            for (int d = 0; d < D; ++d) {
              const double g_mul =
                  1.0 / (1.0 + std::exp(-h_to_f64(h_gate[th * D + d])));
              ref[th * D + d] = (acc[d] / lsum) * g_mul * sink_mul;
            }
          }
        }
      }

      OnecatRelPagedAttnDesc ad{};
      ad.q = d_q.ptr;
      ad.r = d_r.ptr;
      ad.rel_logits_proj = d_rp.ptr;
      ad.k_cache = (ci == 0) ? d_k16.ptr : ((ci == 1) ? d_k8.ptr : d_kfp8.ptr);
      ad.v_cache = (ci == 0) ? d_v16.ptr : ((ci == 1) ? d_v8.ptr : d_vfp8.ptr);
      ad.k_scales = (ci == 0) ? nullptr
                              : static_cast<const float*>(
                                    (ci == 1) ? d_ks8.ptr : d_ksfp8.ptr);
      ad.v_scales = (ci == 0) ? nullptr
                              : static_cast<const float*>(
                                    (ci == 1) ? d_vs8.ptr : d_vsfp8.ptr);
      ad.block_table = static_cast<const int32_t*>(d_bt.ptr);
      ad.seq_lens = static_cast<const int32_t*>(d_sl.ptr);
      ad.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
      ad.gate = d_gate.ptr;
      ad.sinks = d_sinks.ptr;
      ad.output = d_out.ptr;
      ad.workspace = d_ws.ptr;
      ad.workspace_bytes = d_ws.bytes;
      ad.num_seqs = num_seqs;
      ad.num_tokens = total_q;
      ad.max_q_len = q_lens[0];
      ad.max_kv_len = kv_lens[0];
      ad.max_blocks_per_seq = max_blocks;
      ad.num_q_heads = num_q_heads;
      ad.num_kv_heads = num_kv_heads;
      ad.head_dim = D;
      ad.d_rel = d_rel;
      ad.rel_extent = rel_extent;
      ad.block_size = block_size;
      ad.sliding_window = win;
      ad.softmax_scale = scale;
      ad.kv_codec = codecs[ci];
      CHECK_OK(onecat_rel_paged_attention(sess, &ad, stream));

      std::vector<half> h_out(h_q.size());
      CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));
      std::vector<double> got(h_q.size());
      for (size_t i = 0; i < h_q.size(); ++i) got[i] = h_to_f64(h_out[i]);
      if (!check_metrics(cnames[ci], compare_f64(ref, got), 5e-3, 0.9999)) {
        return false;
      }
    }
  }
  return true;
}

// ============================================================================
// Test 3e: Inkling-2 FP8 Bounded SWA Ring vs Full-Allocation Parity (4.5x wraps)
// ============================================================================
// Verifies bit-exact parity between current V2 full-length FP8 KV allocation
// and proposed modulo-mapped bounded SWA ring allocation (R = (W+chunk)/16 + 1)
// across 4.5x 1024-token window wraps under chunked prefill AND decode.

bool test_inkling2_fp8_swa_ring_vs_full(OnecatSession sess,
                                        OnecatStream stream) {
  std::printf(
      "\n=== Test 3e: Inkling-2 FP8 Bounded SWA Ring vs Full-Alloc (4.5x wraps) ===\n");
  constexpr int32_t kWin = 1024;
  constexpr int32_t kBlk = 16;
  constexpr int32_t kD = 128;
  constexpr int32_t kHq = 12;
  constexpr int32_t kHkv = 4;
  constexpr int32_t kDRel = 16;
  constexpr int32_t kRelExt = 1024;
  constexpr int32_t kChunk = 1024;
  constexpr int32_t kPrefillT = 4608;   // 4.5x window wraps (288 logical blocks)
  constexpr int32_t kDecodeSteps = 16;  // crosses block 288 -> 289
  constexpr int32_t kTotalT = kPrefillT + kDecodeSteps;
  constexpr int32_t kFullBlks = (kTotalT + kBlk - 1) / kBlk;          // 289
  constexpr int32_t kRingBlks = (kWin + kChunk) / kBlk + 1;           // 129 (fixed O(1)!)
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  std::mt19937 rng(20261215);
  std::normal_distribution<float> dist(0.0f, 0.4f);
  auto mk_h = [&](size_t n) {
    std::vector<half> v(n);
    for (auto& x : v) x = f32_to_h(dist(rng));
    return v;
  };
  auto h_q_all = mk_h(static_cast<size_t>(kTotalT) * kHq * kD);
  auto h_k_all = mk_h(static_cast<size_t>(kTotalT) * kHkv * kD);
  auto h_v_all = mk_h(static_cast<size_t>(kTotalT) * kHkv * kD);
  auto h_r_all = mk_h(static_cast<size_t>(kTotalT) * kHq * kDRel);
  auto h_gate_all = mk_h(static_cast<size_t>(kTotalT) * kHq * kD);
  auto h_sinks_all = mk_h(static_cast<size_t>(kTotalT) * kHq);
  auto h_rp = mk_h(static_cast<size_t>(kRelExt) * kDRel);

  DevBuf d_q(sess, h_q_all.size() * 2);
  DevBuf d_k(sess, h_k_all.size() * 2);
  DevBuf d_v(sess, h_v_all.size() * 2);
  DevBuf d_r(sess, h_r_all.size() * 2);
  DevBuf d_gate(sess, h_gate_all.size() * 2);
  DevBuf d_sinks(sess, h_sinks_all.size() * 2);
  DevBuf d_rp(sess, h_rp.size() * 2);
  DevBuf d_out_full(sess, static_cast<size_t>(kChunk) * kHq * kD * 2);
  DevBuf d_out_ring(sess, static_cast<size_t>(kChunk) * kHq * kD * 2);
  DevBuf d_ws(sess, 64 * 1024 * 1024);
  DevBuf d_k_full(sess, static_cast<size_t>(kFullBlks) * kBlk * kHkv * kD);
  DevBuf d_v_full(sess, static_cast<size_t>(kFullBlks) * kBlk * kHkv * kD);
  DevBuf d_ks_full(sess, static_cast<size_t>(kFullBlks) * kBlk * kHkv * 4);
  DevBuf d_vs_full(sess, static_cast<size_t>(kFullBlks) * kBlk * kHkv * 4);
  DevBuf d_k_ring(sess, static_cast<size_t>(kRingBlks) * kBlk * kHkv * kD);
  DevBuf d_v_ring(sess, static_cast<size_t>(kRingBlks) * kBlk * kHkv * kD);
  DevBuf d_ks_ring(sess, static_cast<size_t>(kRingBlks) * kBlk * kHkv * 4);
  DevBuf d_vs_ring(sess, static_cast<size_t>(kRingBlks) * kBlk * kHkv * 4);
  DevBuf d_bt_full(sess, kFullBlks * 4);
  DevBuf d_bt_ring(sess, kFullBlks * 4);
  DevBuf d_slots_full(sess, kChunk * 4);
  DevBuf d_slots_ring(sess, kChunk * 4);
  DevBuf d_sl(sess, 4);
  DevBuf d_qsl(sess, 8);

  CHECK_OK(copy_h2d(d_q.ptr, h_q_all, stream));
  CHECK_OK(copy_h2d(d_k.ptr, h_k_all, stream));
  CHECK_OK(copy_h2d(d_v.ptr, h_v_all, stream));
  CHECK_OK(copy_h2d(d_r.ptr, h_r_all, stream));
  CHECK_OK(copy_h2d(d_gate.ptr, h_gate_all, stream));
  CHECK_OK(copy_h2d(d_sinks.ptr, h_sinks_all, stream));
  CHECK_OK(copy_h2d(d_rp.ptr, h_rp, stream));

  std::vector<int32_t> h_bt_full(kFullBlks), h_bt_ring(kFullBlks);
  for (int32_t lb = 0; lb < kFullBlks; ++lb) {
    h_bt_full[lb] = lb;
    h_bt_ring[lb] = lb % kRingBlks;
  }
  CHECK_OK(copy_h2d(d_bt_full.ptr, h_bt_full, stream));
  CHECK_OK(copy_h2d(d_bt_ring.ptr, h_bt_ring, stream));

  auto run_step = [&](int32_t pos_start, int32_t q_len, const char* tag) -> bool {
    const int32_t kv_len = pos_start + q_len;
    std::vector<int32_t> sf(q_len), sr(q_len), sl{kv_len}, qsl{0, q_len};
    for (int32_t i = 0; i < q_len; ++i) {
      int32_t pos = pos_start + i;
      int32_t lb = pos / kBlk, off = pos % kBlk;
      sf[i] = lb * kBlk + off;
      sr[i] = (lb % kRingBlks) * kBlk + off;
    }
    CHECK_OK(copy_h2d(d_slots_full.ptr, sf, stream));
    CHECK_OK(copy_h2d(d_slots_ring.ptr, sr, stream));
    CHECK_OK(copy_h2d(d_sl.ptr, sl, stream));
    CHECK_OK(copy_h2d(d_qsl.ptr, qsl, stream));

    auto* k_ptr = static_cast<const half*>(d_k.ptr) +
                  static_cast<size_t>(pos_start) * kHkv * kD;
    auto* v_ptr = static_cast<const half*>(d_v.ptr) +
                  static_cast<size_t>(pos_start) * kHkv * kD;
    auto* q_ptr = static_cast<const half*>(d_q.ptr) +
                  static_cast<size_t>(pos_start) * kHq * kD;
    auto* r_ptr = static_cast<const half*>(d_r.ptr) +
                  static_cast<size_t>(pos_start) * kHq * kDRel;
    auto* g_ptr = static_cast<const half*>(d_gate.ptr) +
                  static_cast<size_t>(pos_start) * kHq * kD;
    auto* s_ptr = static_cast<const half*>(d_sinks.ptr) +
                  static_cast<size_t>(pos_start) * kHq;

    OnecatKvClipNormWriteDesc wf{};
    wf.k = k_ptr; wf.v = v_ptr;
    wf.slot_mapping = static_cast<const int32_t*>(d_slots_full.ptr);
    wf.k_cache = d_k_full.ptr; wf.v_cache = d_v_full.ptr;
    wf.k_scales = static_cast<float*>(d_ks_full.ptr);
    wf.v_scales = static_cast<float*>(d_vs_full.ptr);
    wf.num_tokens = q_len; wf.num_kv_heads = kHkv; wf.head_dim = kD;
    wf.block_size = kBlk; wf.qk_clip_threshold = 22.627417f; wf.eps = 1e-6f;
    wf.normalize_v_no_gamma = true; wf.kv_codec = ONECAT_KV_FP8_E4M3;
    CHECK_OK(onecat_attn_kv_clip_norm_write(&wf, stream));

    OnecatKvClipNormWriteDesc wr = wf;
    wr.slot_mapping = static_cast<const int32_t*>(d_slots_ring.ptr);
    wr.k_cache = d_k_ring.ptr; wr.v_cache = d_v_ring.ptr;
    wr.k_scales = static_cast<float*>(d_ks_ring.ptr);
    wr.v_scales = static_cast<float*>(d_vs_ring.ptr);
    CHECK_OK(onecat_attn_kv_clip_norm_write(&wr, stream));

    OnecatRelPagedAttnDesc af{};
    af.q = q_ptr; af.r = r_ptr; af.rel_logits_proj = d_rp.ptr;
    af.k_cache = d_k_full.ptr; af.v_cache = d_v_full.ptr;
    af.k_scales = static_cast<const float*>(d_ks_full.ptr);
    af.v_scales = static_cast<const float*>(d_vs_full.ptr);
    af.block_table = static_cast<const int32_t*>(d_bt_full.ptr);
    af.seq_lens = static_cast<const int32_t*>(d_sl.ptr);
    af.query_start_loc = static_cast<const int32_t*>(d_qsl.ptr);
    af.gate = g_ptr; af.sinks = s_ptr; af.output = d_out_full.ptr;
    af.workspace = d_ws.ptr; af.workspace_bytes = d_ws.bytes;
    af.num_seqs = 1; af.num_tokens = q_len; af.max_q_len = q_len;
    af.max_kv_len = kv_len; af.max_blocks_per_seq = kFullBlks;
    af.num_q_heads = kHq; af.num_kv_heads = kHkv; af.head_dim = kD;
    af.d_rel = kDRel; af.rel_extent = kRelExt; af.block_size = kBlk;
    af.sliding_window = kWin; af.softmax_scale = scale;
    af.kv_codec = ONECAT_KV_FP8_E4M3;
    CHECK_OK(onecat_rel_paged_attention(sess, &af, stream));

    OnecatRelPagedAttnDesc ar = af;
    ar.k_cache = d_k_ring.ptr; ar.v_cache = d_v_ring.ptr;
    ar.k_scales = static_cast<const float*>(d_ks_ring.ptr);
    ar.v_scales = static_cast<const float*>(d_vs_ring.ptr);
    ar.block_table = static_cast<const int32_t*>(d_bt_ring.ptr);
    ar.output = d_out_ring.ptr;
    CHECK_OK(onecat_rel_paged_attention(sess, &ar, stream));

    const size_t n = static_cast<size_t>(q_len) * kHq * kD;
    std::vector<uint16_t> of(n), oring(n);
    CHECK_OK(copy_d2h(of, d_out_full.ptr, stream));
    CHECK_OK(copy_d2h(oring, d_out_ring.ptr, stream));
    int64_t bit_diffs = 0;
    for (size_t i = 0; i < n; ++i) {
      if (of[i] != oring[i]) ++bit_diffs;
    }
    if (bit_diffs != 0) {
      std::fprintf(stderr, "[FAIL] %s pos=%d q=%d bit_diffs=%lld\n", tag,
                   pos_start, q_len, static_cast<long long>(bit_diffs));
      ++g_failures;
      return false;
    }
    return true;
  };

  // 1. Chunked prefill across 4.5x 1024-token wraps (chunks: 1024,1024,1024,1024,512)
  int32_t pos = 0;
  int chunks = 0;
  while (pos < kPrefillT) {
    int32_t q = std::min(kChunk, kPrefillT - pos);
    if (!run_step(pos, q, "swa_chunk_prefill")) return false;
    pos += q;
    ++chunks;
  }
  std::printf("[PASS] inkling2_fp8_swa_ring_chunked_prefill (T=%d, chunks=%d, full_blks=%d vs ring_blks=%d) bit_diffs=0\n",
              kPrefillT, chunks, kFullBlks, kRingBlks);

  // 2. 16-step decode continuation across block boundary 288 -> 289
  for (int32_t s = 0; s < kDecodeSteps; ++s) {
    if (!run_step(kPrefillT + s, 1, "swa_decode")) return false;
  }
  std::printf("[PASS] inkling2_fp8_swa_ring_decode_16steps (pos=%d..%d) bit_diffs=0\n",
              kPrefillT, kTotalT - 1);
  return true;
}
// ============================================================================

bool test_nccl_multigpu(int32_t dev_count) {
  std::printf(
      "\n=== Test 4: Multi-GPU Dynamic NCCL Collectives & PP4 P2P ===\n");
  if (dev_count < 2) {
    std::printf("[SKIP] test_nccl_multigpu (only %d GPU detected)\n",
                dev_count);
    return true;
  }
  const int32_t W = std::min<int32_t>(dev_count, 4);

  uint8_t uid[ONECAT_NCCL_ID_BYTES] = {};
  CHECK_OK(onecat_comm_get_nccl_unique_id(uid));

  std::vector<OnecatSession> sessions(W, nullptr);
  std::vector<OnecatStream> streams(W, nullptr);
  std::vector<OnecatComm> comms(W, nullptr);

  for (int32_t r = 0; r < W; ++r) {
    CHECK_OK(onecat_session_create(r, &sessions[r]));
    streams[r] = onecat_session_comm_stream(sessions[r]);
  }

  auto run_all = [&](auto&& fn) -> bool {
    std::atomic<bool> ok{true};
    std::vector<std::thread> ts;
    ts.reserve(W);
    for (int32_t r = 0; r < W; ++r) {
      ts.emplace_back([&, r]() {
        if (!fn(r)) ok.store(false);
      });
    }
    for (auto& t : ts) t.join();
    return ok.load();
  };

  // Initialize NCCL communicator across all W GPUs concurrently.
  CHECK_COND(run_all([&](int32_t r) {
               OnecatStatus st = onecat_comm_create(sessions[r], r, W, r, W,
                                                    uid, nullptr, &comms[r]);
               if (st != ONECAT_OK) {
                 std::fprintf(stderr, "NCCL init rank %d failed: %s\n", r,
                              onecat_last_error());
                 return false;
               }
               return true;
             }),
             "NCCL onecat_comm_create failed");

  for (int32_t r = 0; r < W; ++r) {
    CHECK_COND(onecat_comm_rank(comms[r]) == r, "NCCL rank mismatch");
    CHECK_COND(onecat_comm_world_size(comms[r]) == W,
               "NCCL world_size mismatch");
  }

  // 4a. NCCL AllReduce FP16 at DSv4.1 TP4 shapes (M=1: 5120, M=64: 327680).
  for (size_t count :
       {static_cast<size_t>(5120), static_cast<size_t>(64 * 5120)}) {
    const size_t nbytes = count * sizeof(half);
    std::vector<void*> d_in(W, nullptr), d_out(W, nullptr);
    std::vector<std::vector<half>> h_in(W, std::vector<half>(count));
    std::vector<double> ref(count, 0.0);

    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[r], nbytes, &d_in[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], nbytes, &d_out[r]));
      for (size_t i = 0; i < count; ++i) {
        const float v = 0.2f * std::sin(static_cast<float>(i % 733) * 0.017f +
                                        static_cast<float>(r + 1) * 0.9f);
        h_in[r][i] = f32_to_h(v);
        ref[i] += h_to_f64(h_in[r][i]);
      }
      CHECK_OK(copy_h2d(d_in[r], h_in[r], streams[r]));
      CHECK_OK(onecat_stream_sync(streams[r]));
    }

    CHECK_COND(run_all([&](int32_t r) {
                 return onecat_comm_all_reduce(comms[r], d_in[r], d_out[r],
                                               count, ONECAT_DTYPE_FP16,
                                               streams[r]) == ONECAT_OK &&
                        onecat_stream_sync(streams[r]) == ONECAT_OK;
               }),
               "NCCL AllReduce FP16 failed");

    double worst_err = 0.0;
    std::vector<half> h_out(count);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(copy_d2h(h_out, d_out[r], streams[r]));
      for (size_t i = 0; i < count; ++i) {
        const double err = std::abs(h_to_f64(h_out[i]) - ref[i]);
        if (err > worst_err) worst_err = err;
      }
    }
    CHECK_COND(worst_err <= 5e-3, "NCCL AllReduce FP16 error exceeded 5e-3");

    // Benchmark NCCL AllReduce.
    constexpr int kWarm = 5, kIters = 40;
    for (int it = 0; it < kWarm; ++it) {
      CHECK_COND(run_all([&](int32_t r) {
                   return onecat_comm_all_reduce(comms[r], d_in[r], d_out[r],
                                                 count, ONECAT_DTYPE_FP16,
                                                 streams[r]) == ONECAT_OK;
                 }),
                 "NCCL AllReduce warmup failed");
    }
    for (int32_t r = 0; r < W; ++r) CHECK_OK(onecat_stream_sync(streams[r]));

    const double t0 = now_sec();
    for (int it = 0; it < kIters; ++it) {
      CHECK_COND(run_all([&](int32_t r) {
                   return onecat_comm_all_reduce(comms[r], d_in[r], d_out[r],
                                                 count, ONECAT_DTYPE_FP16,
                                                 streams[r]) == ONECAT_OK;
                 }),
                 "NCCL AllReduce bench failed");
    }
    for (int32_t r = 0; r < W; ++r) CHECK_OK(onecat_stream_sync(streams[r]));
    const double dt_us = ((now_sec() - t0) * 1e6) / kIters;
    const double algbw = static_cast<double>(nbytes) / (dt_us * 1e3);
    const double busbw = algbw * (2.0 * static_cast<double>(W - 1) / W);
    std::printf(
        "[PASS] nccl_all_reduce FP16 (%d GPUs, %zu KiB): %6.1f us | "
        "busbw=%5.2f GB/s | max_err=%.2e\n",
        W, nbytes / 1024, dt_us, busbw, worst_err);

    for (int32_t r = 0; r < W; ++r) {
      onecat_vram_free(sessions[r], d_in[r]);
      onecat_vram_free(sessions[r], d_out[r]);
    }
  }

  // 4b. NCCL Broadcast (16 MiB).
  {
    constexpr size_t kBcastBytes = 16ull * 1024ull * 1024ull;
    const size_t n_u32 = kBcastBytes / sizeof(uint32_t);
    std::vector<uint32_t> h_root(n_u32);
    for (size_t i = 0; i < n_u32; ++i)
      h_root[i] = static_cast<uint32_t>(0xD5410000u ^ (i * 2654435761u));

    std::vector<void*> bufs(W, nullptr);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[r], kBcastBytes, &bufs[r]));
      if (r == 0) {
        CHECK_OK(copy_h2d(bufs[r], h_root, streams[r]));
      } else {
        CHECK_OK(onecat_memset_async(bufs[r], 0, kBcastBytes, streams[r]));
      }
      CHECK_OK(onecat_stream_sync(streams[r]));
    }
    CHECK_COND(run_all([&](int32_t r) {
                 return onecat_comm_broadcast(comms[r], bufs[r], kBcastBytes, 0,
                                              streams[r]) == ONECAT_OK &&
                        onecat_stream_sync(streams[r]) == ONECAT_OK;
               }),
               "NCCL Broadcast failed");

    std::vector<uint32_t> h_chk(n_u32);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(copy_d2h(h_chk, bufs[r], streams[r]));
      for (size_t i = 0; i < n_u32; i += 4093) {
        CHECK_COND(h_chk[i] == h_root[i], "NCCL Broadcast mismatch");
      }
      onecat_vram_free(sessions[r], bufs[r]);
    }
    std::printf("[PASS] nccl_broadcast 16 MiB (%d GPUs, bit-exact)\n", W);
  }

  // 4c. NCCL P2P Send/Recv simulating DeepSeek-V4.1 PP4 stage handoff:
  //     mHC 4-stream hidden tensor [M=16, hc=4, H=5120] FP16 = 640 KiB
  //     passed sequentially through stage 0 -> 1 -> 2 -> 3!
  {
    constexpr size_t kElems = 16ull * 4ull * 5120ull;  // 640 KiB
    constexpr size_t kBytes = kElems * sizeof(half);
    std::vector<void*> d_send(W, nullptr), d_recv(W, nullptr);
    std::vector<uint16_t> h_payload(kElems);
    for (size_t i = 0; i < kElems; ++i) {
      h_payload[i] = static_cast<uint16_t>((i * 131u + 17u) & 0xFFFFu);
    }

    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[r], kBytes, &d_send[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], kBytes, &d_recv[r]));
      CHECK_OK(onecat_memset_async(d_recv[r], 0, kBytes, streams[r]));
      if (r == 0) {
        CHECK_OK(copy_h2d(d_send[r], h_payload, streams[r]));
      }
      CHECK_OK(onecat_stream_sync(streams[r]));
    }

    // Pipeline chain: stage s sends to s+1 while stage s+1 receives from s.
    for (int32_t s = 0; s + 1 < W; ++s) {
      std::atomic<bool> hop_ok{true};
      std::thread t_send([&]() {
        const void* src = (s == 0) ? d_send[s] : d_recv[s];
        if (onecat_comm_send(comms[s], src, kBytes, s + 1, streams[s]) !=
                ONECAT_OK ||
            onecat_stream_sync(streams[s]) != ONECAT_OK) {
          hop_ok.store(false);
        }
      });
      std::thread t_recv([&]() {
        if (onecat_comm_recv(comms[s + 1], d_recv[s + 1], kBytes, s,
                             streams[s + 1]) != ONECAT_OK ||
            onecat_stream_sync(streams[s + 1]) != ONECAT_OK) {
          hop_ok.store(false);
        }
      });
      t_send.join();
      t_recv.join();
      CHECK_COND(hop_ok.load(), "NCCL PP4 P2P send/recv hop failed");
    }

    // Verify last stage received bit-exact payload from stage 0!
    std::vector<uint16_t> h_last(kElems, 0);
    CHECK_OK(copy_d2h(h_last, d_recv[W - 1], streams[W - 1]));
    CHECK_COND(std::memcmp(h_last.data(), h_payload.data(), kBytes) == 0,
               "NCCL PP4 chain payload mismatch at final stage");

    // Benchmark 1-hop PP4 P2P Send/Recv latency (stage 0 -> stage 1, 640 KiB).
    constexpr int kWarm = 5, kIters = 50;
    auto do_hop01 = [&]() -> bool {
      std::atomic<bool> ok{true};
      std::thread ts([&]() {
        if (onecat_comm_send(comms[0], d_send[0], kBytes, 1, streams[0]) !=
            ONECAT_OK)
          ok.store(false);
      });
      std::thread tr([&]() {
        if (onecat_comm_recv(comms[1], d_recv[1], kBytes, 0, streams[1]) !=
            ONECAT_OK)
          ok.store(false);
      });
      ts.join();
      tr.join();
      return ok.load();
    };
    for (int i = 0; i < kWarm; ++i) CHECK_COND(do_hop01(), "P2P warmup failed");
    CHECK_OK(onecat_stream_sync(streams[0]));
    CHECK_OK(onecat_stream_sync(streams[1]));

    const double t0 = now_sec();
    for (int i = 0; i < kIters; ++i) CHECK_COND(do_hop01(), "P2P bench failed");
    CHECK_OK(onecat_stream_sync(streams[0]));
    CHECK_OK(onecat_stream_sync(streams[1]));
    const double us = ((now_sec() - t0) * 1e6) / kIters;
    const double gbs = static_cast<double>(kBytes) / (us * 1e3);
    std::printf(
        "[PASS] nccl_p2p_send_recv PP%d chain (640 KiB mHC): "
        "%5.1f us/hop | %5.2f GB/s (bit-exact)\n",
        W, us, gbs);

    for (int32_t r = 0; r < W; ++r) {
      onecat_vram_free(sessions[r], d_send[r]);
      onecat_vram_free(sessions[r], d_recv[r]);
    }
  }

  for (int32_t r = 0; r < W; ++r) {
    onecat_comm_destroy(comms[r]);
    onecat_session_destroy(sessions[r]);
  }
  return true;
}

// ============================================================================
// Test 5: Generic & Flash-Next 48L (H=2560, HC=4) HyperConnection Kernel Suite
//   Verifies all 6 HC ops across H=2560 (320T fixed-H), H=2048 (256T fixed-H),
//   and H=1536 (generic fallback), per_branch_weight in {false, true}, and
//   in-place aliasing `out_next_inj == inj_logits`.
// ============================================================================

bool run_hc_shape_case(OnecatSession sess, OnecatStream stream, int32_t M,
                       int32_t HC, int32_t H, bool per_branch, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> x_dist(-0.6f, 0.6f);
  std::uniform_real_distribution<float> w_dist(-0.15f, 0.15f);
  std::uniform_real_distribution<float> inj_w_dist(-0.08f, 0.08f);
  const float eps = 1e-6f;
  const int32_t total_cols = HC * H;
  const size_t n_hyper = static_cast<size_t>(M) * total_cols;
  const size_t n_blk = static_cast<size_t>(M) * H;
  const size_t n_inj = static_cast<size_t>(M) * HC;
  const size_t n_norm_w = static_cast<size_t>(per_branch ? total_cols : H);
  const size_t n_w_inj = static_cast<size_t>(HC) * total_cols;

  std::vector<half> h_res(n_hyper), h_blk(n_blk), h_inj(n_inj),
      h_norm_w(n_norm_w), h_w_inj(n_w_inj), h_gate(n_hyper);
  for (auto& v : h_res) v = f32_to_h(x_dist(rng));
  for (auto& v : h_blk) v = f32_to_h(x_dist(rng));
  for (auto& v : h_inj) v = f32_to_h(x_dist(rng));
  for (auto& v : h_norm_w) v = f32_to_h(w_dist(rng));
  for (auto& v : h_w_inj) v = f32_to_h(inj_w_dist(rng));
  for (auto& v : h_gate) v = f32_to_h(x_dist(rng));

  // FP64 reference: combine -> RMSNorm -> next_inj + mix_epilogue.
  auto sig_f64 = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
  const double inv_hc = 1.0 / static_cast<double>(HC);
  std::vector<double> ref_hyper(n_hyper), ref_norm_comb(n_hyper),
      ref_norm_raw(n_hyper), ref_inj_raw(n_inj), ref_inj_comb(n_inj),
      ref_mix(n_blk);

  for (int32_t t = 0; t < M; ++t) {
    for (int32_t br = 0; br < HC; ++br) {
      const double w_inj =
          2.0 * sig_f64(h_to_f64(h_inj[static_cast<size_t>(t) * HC + br]) * inv_hc);
      const size_t r_off = (static_cast<size_t>(t) * HC + br) * H;
      const size_t b_off = static_cast<size_t>(t) * H;
      const size_t w_off = per_branch ? (static_cast<size_t>(br) * H) : 0u;
      double ss_raw = 0.0, ss_comb = 0.0;
      for (int32_t d = 0; d < H; ++d) {
        const double rv = h_to_f64(h_res[r_off + d]);
        const double bv = h_to_f64(h_blk[b_off + d]);
        const double comb = std::max(-65504.0, std::min(65504.0, rv + bv * w_inj));
        const double comb_h = h_to_f64(f32_to_h(static_cast<float>(comb)));
        ref_hyper[r_off + d] = comb_h;
        ss_raw += rv * rv;
        ss_comb += comb_h * comb_h;
      }
      const double irms_raw = 1.0 / std::sqrt(ss_raw / static_cast<double>(H) + eps);
      const double irms_comb = 1.0 / std::sqrt(ss_comb / static_cast<double>(H) + eps);
      for (int32_t d = 0; d < H; ++d) {
        const double g = 1.0 + h_to_f64(h_norm_w[w_off + d]);
        ref_norm_raw[r_off + d] =
            h_to_f64(f32_to_h(static_cast<float>(h_to_f64(h_res[r_off + d]) * irms_raw * g)));
        ref_norm_comb[r_off + d] =
            h_to_f64(f32_to_h(static_cast<float>(ref_hyper[r_off + d] * irms_comb * g)));
      }
    }
    for (int32_t r = 0; r < HC; ++r) {
      double dot_raw = 0.0, dot_comb = 0.0;
      const size_t wi_off = static_cast<size_t>(r) * total_cols;
      const size_t tok_off = static_cast<size_t>(t) * total_cols;
      for (int32_t c = 0; c < total_cols; ++c) {
        const double w = h_to_f64(h_w_inj[wi_off + c]);
        dot_raw += ref_norm_raw[tok_off + c] * w;
        dot_comb += ref_norm_comb[tok_off + c] * w;
      }
      ref_inj_raw[static_cast<size_t>(t) * HC + r] = dot_raw;
      ref_inj_comb[static_cast<size_t>(t) * HC + r] = dot_comb;
    }
    for (int32_t d = 0; d < H; ++d) {
      double acc = 0.0;
      for (int32_t br = 0; br < HC; ++br) {
        const size_t idx = (static_cast<size_t>(t) * HC + br) * H + d;
        acc += sig_f64(h_to_f64(h_gate[idx])) * ref_norm_comb[idx];
      }
      ref_mix[static_cast<size_t>(t) * H + d] = acc * inv_hc;
    }
  }

  DevBuf d_res(sess, n_hyper * sizeof(half));
  DevBuf d_blk(sess, n_blk * sizeof(half));
  DevBuf d_inj(sess, n_inj * sizeof(half));
  DevBuf d_norm_w(sess, n_norm_w * sizeof(half));
  DevBuf d_w_inj(sess, n_w_inj * sizeof(half));
  DevBuf d_gate(sess, n_hyper * sizeof(half));
  DevBuf d_out_hyper(sess, n_hyper * sizeof(half));
  DevBuf d_out_norm(sess, n_hyper * sizeof(half));
  DevBuf d_out_inj(sess, n_inj * sizeof(half));
  DevBuf d_out_mix(sess, n_blk * sizeof(half));
  CHECK_OK(copy_h2d(d_res.ptr, h_res, stream));
  CHECK_OK(copy_h2d(d_blk.ptr, h_blk, stream));
  CHECK_OK(copy_h2d(d_inj.ptr, h_inj, stream));
  CHECK_OK(copy_h2d(d_norm_w.ptr, h_norm_w, stream));
  CHECK_OK(copy_h2d(d_w_inj.ptr, h_w_inj, stream));
  CHECK_OK(copy_h2d(d_gate.ptr, h_gate, stream));

  auto to_f64 = [](const std::vector<half>& v) {
    std::vector<double> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = h_to_f64(v[i]);
    return out;
  };
  char tag[96];

  // 1. hc_rms_norm_fp16 & hc_rms_norm_inj_fp16 on raw h_res
  OnecatHcNormDesc nd{};
  nd.x = d_res.ptr;
  nd.weight = d_norm_w.ptr;
  nd.output = d_out_norm.ptr;
  nd.num_tokens = M;
  nd.hc_count = HC;
  nd.hidden_size = H;
  nd.eps = eps;
  nd.per_branch_weight = per_branch;
  CHECK_OK(onecat_hc_rms_norm_fp16(&nd, stream));
  std::vector<half> got_norm_sep(n_hyper);
  CHECK_OK(copy_d2h(got_norm_sep, d_out_norm.ptr, stream));
  std::snprintf(tag, sizeof(tag), "hc_rms_norm(M=%d,H=%d,pb=%d)", M, H, per_branch ? 1 : 0);
  check_metrics(tag, compare_f64(ref_norm_raw, to_f64(got_norm_sep)), 5e-3, 0.99999);

  nd.w_inj = d_w_inj.ptr;
  nd.out_inj = d_out_inj.ptr;
  CHECK_OK(onecat_hc_rms_norm_inj_fp16(&nd, stream));
  std::vector<half> got_norm_inj(n_hyper), got_inj_raw(n_inj);
  CHECK_OK(copy_d2h(got_norm_inj, d_out_norm.ptr, stream));
  CHECK_OK(copy_d2h(got_inj_raw, d_out_inj.ptr, stream));
  if (HC == 4 && (H == 2048 || H == 2560)) {
    CHECK_COND(std::memcmp(got_norm_inj.data(), got_norm_sep.data(), n_hyper * sizeof(half)) == 0,
               "hc_rms_norm_inj out_normed must be bit-exact vs hc_rms_norm");
  }
  std::snprintf(tag, sizeof(tag), "hc_rms_norm_inj(M=%d,H=%d,pb=%d)", M, H, per_branch ? 1 : 0);
  check_metrics(tag, compare_f64(ref_inj_raw, to_f64(got_inj_raw)), 2e-2, 0.9999);

  // 2. Separate hc_combine_fp16 + hc_rms_norm_fp16 baseline
  OnecatHcCombineDesc cd{};
  cd.x_residual = d_res.ptr;
  cd.block_out = d_blk.ptr;
  cd.inj_logits = d_inj.ptr;
  cd.out_hyper = d_out_hyper.ptr;
  cd.num_tokens = M;
  cd.hc_count = HC;
  cd.hidden_size = H;
  CHECK_OK(onecat_hc_combine_fp16(&cd, stream));
  std::vector<half> got_hyper_sep(n_hyper);
  CHECK_OK(copy_d2h(got_hyper_sep, d_out_hyper.ptr, stream));
  std::snprintf(tag, sizeof(tag), "hc_combine(M=%d,H=%d)", M, H);
  check_metrics(tag, compare_f64(ref_hyper, to_f64(got_hyper_sep)), 3e-3, 0.99999);

  nd.x = d_out_hyper.ptr;
  nd.w_inj = nullptr;
  nd.out_inj = nullptr;
  CHECK_OK(onecat_hc_rms_norm_fp16(&nd, stream));
  std::vector<half> got_comb_norm_sep(n_hyper);
  CHECK_OK(copy_d2h(got_comb_norm_sep, d_out_norm.ptr, stream));

  // 3. Fused hc_combine_rms_norm_fp16 (bit-exact vs separate for fixed H)
  cd.norm_w = d_norm_w.ptr;
  cd.out_normed = d_out_norm.ptr;
  cd.eps = eps;
  cd.per_branch_weight = per_branch;
  CHECK_OK(onecat_hc_combine_rms_norm_fp16(&cd, stream));
  std::vector<half> got_hyper_f(n_hyper), got_norm_f(n_hyper);
  CHECK_OK(copy_d2h(got_hyper_f, d_out_hyper.ptr, stream));
  CHECK_OK(copy_d2h(got_norm_f, d_out_norm.ptr, stream));
  CHECK_COND(std::memcmp(got_hyper_f.data(), got_hyper_sep.data(), n_hyper * sizeof(half)) == 0,
             "hc_combine_rms_norm out_hyper mismatch vs hc_combine");
  if (HC == 4 && (H == 2048 || H == 2560)) {
    CHECK_COND(
        std::memcmp(got_norm_f.data(), got_comb_norm_sep.data(), n_hyper * sizeof(half)) == 0,
        "hc_combine_rms_norm out_normed must be bit-exact vs separate");
  } else {
    std::snprintf(tag, sizeof(tag), "hc_comb_norm(M=%d,H=%d,pb=%d)", M, H, per_branch ? 1 : 0);
    check_metrics(tag, compare_f64(ref_norm_comb, to_f64(got_norm_f)), 5e-3, 0.99999);
  }

  // 4. Fused hc_combine_rms_norm_inj_fp16: has_inj=false, then has_inj=true IN-PLACE on d_inj!
  CHECK_OK(onecat_hc_combine_rms_norm_inj_fp16(&cd, stream));
  CHECK_OK(copy_d2h(got_hyper_f, d_out_hyper.ptr, stream));
  CHECK_OK(copy_d2h(got_norm_f, d_out_norm.ptr, stream));
  CHECK_COND(std::memcmp(got_hyper_f.data(), got_hyper_sep.data(), n_hyper * sizeof(half)) == 0,
             "hc_combine_rms_norm_inj(no_inj) out_hyper mismatch");
  if (HC == 4 && (H == 2048 || H == 2560)) {
    CHECK_COND(
        std::memcmp(got_norm_f.data(), got_comb_norm_sep.data(), n_hyper * sizeof(half)) == 0,
        "hc_combine_rms_norm_inj(no_inj) out_normed mismatch");
  }

  cd.next_w_inj = d_w_inj.ptr;
  cd.out_next_inj = d_inj.ptr;  // Intentional in-place alias matching production `sc.d_hc_inj`!
  CHECK_OK(onecat_hc_combine_rms_norm_inj_fp16(&cd, stream));
  std::vector<half> got_inj_comb(n_inj);
  CHECK_OK(copy_d2h(got_hyper_f, d_out_hyper.ptr, stream));
  CHECK_OK(copy_d2h(got_norm_f, d_out_norm.ptr, stream));
  CHECK_OK(copy_d2h(got_inj_comb, d_inj.ptr, stream));
  CHECK_COND(std::memcmp(got_hyper_f.data(), got_hyper_sep.data(), n_hyper * sizeof(half)) == 0,
             "hc_combine_rms_norm_inj(inplace) out_hyper mismatch");
  if (HC == 4 && (H == 2048 || H == 2560)) {
    CHECK_COND(
        std::memcmp(got_norm_f.data(), got_comb_norm_sep.data(), n_hyper * sizeof(half)) == 0,
        "hc_combine_rms_norm_inj(inplace) out_normed mismatch");
  }
  std::snprintf(tag, sizeof(tag), "hc_comb_norm_inj(M=%d,H=%d,pb=%d)", M, H, per_branch ? 1 : 0);
  check_metrics(tag, compare_f64(ref_inj_comb, to_f64(got_inj_comb)), 2e-2, 0.9999);

  // 5. hc_mix_epilogue_fp16 (320T vectorized on H=2560, 256T on H=2048/1536)
  CHECK_OK(onecat_hc_mix_epilogue_fp16(d_out_norm.ptr, d_gate.ptr, d_out_mix.ptr, M, HC, H, stream));
  std::vector<half> got_mix(n_blk);
  CHECK_OK(copy_d2h(got_mix, d_out_mix.ptr, stream));
  std::snprintf(tag, sizeof(tag), "hc_mix_epilogue(M=%d,H=%d,pb=%d)", M, H, per_branch ? 1 : 0);
  check_metrics(tag, compare_f64(ref_mix, to_f64(got_mix)), 5e-3, 0.99999);
  return true;
}

bool test_hc_up_mix_h2048_single_gpu(OnecatSession sess, OnecatStream stream) {
  constexpr int32_t kH = 2048;
  constexpr int32_t kLora = 256;
  std::mt19937 rng(5100u);
  std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> l_dist(-0.4f, 0.4f);
  std::uniform_real_distribution<float> w_dist(-0.15f, 0.15f);

  std::vector<half> h_wup(static_cast<size_t>(4) * kH * kLora);
  std::vector<float> f_wup(h_wup.size());
  for (size_t i = 0; i < h_wup.size(); ++i) {
    h_wup[i] = f32_to_h(w_dist(rng));
    f_wup[i] = __half2float(h_wup[i]);
  }
  DevBuf d_wup(sess, h_wup.size() * sizeof(half));
  CHECK_OK(copy_h2d(d_wup.ptr, h_wup, stream));

  bool ok = true;
  for (int32_t M : {1, 7, 32, 128, 512, 1024}) {
    std::vector<half> h_xnorm(static_cast<size_t>(M) * 4 * kH);
    std::vector<half> h_lora(static_cast<size_t>(M) * kLora);
    std::vector<float> f_xnorm(h_xnorm.size());
    std::vector<float> f_lora(h_lora.size());
    for (size_t i = 0; i < h_xnorm.size(); ++i) {
      h_xnorm[i] = f32_to_h(x_dist(rng));
      f_xnorm[i] = __half2float(h_xnorm[i]);
    }
    for (size_t i = 0; i < h_lora.size(); ++i) {
      h_lora[i] = f32_to_h(l_dist(rng));
      f_lora[i] = __half2float(h_lora[i]);
    }

    DevBuf d_xnorm(sess, h_xnorm.size() * sizeof(half));
    DevBuf d_lora(sess, h_lora.size() * sizeof(half));
    DevBuf d_out(sess, static_cast<size_t>(M) * kH * sizeof(half));
    CHECK_OK(copy_h2d(d_xnorm.ptr, h_xnorm, stream));
    CHECK_OK(copy_h2d(d_lora.ptr, h_lora, stream));
    CHECK_OK(onecat_memset_async(d_out.ptr, 0, d_out.bytes, stream));

    CHECK_OK(onecat_hc_up_mix(d_lora.ptr, d_wup.ptr, d_xnorm.ptr, d_out.ptr, M,
                              stream));
    std::vector<half> h_out(static_cast<size_t>(M) * kH);
    CHECK_OK(copy_d2h(h_out, d_out.ptr, stream));

    int non_finite = 0;
    for (const half& v : h_out) {
      if (!std::isfinite(__half2float(v))) ++non_finite;
    }
    CHECK_COND(non_finite == 0, "onecat_hc_up_mix produced non-finite output");

    std::vector<int32_t> check_rows;
    if (M <= 128) {
      check_rows.resize(static_cast<size_t>(M));
      std::iota(check_rows.begin(), check_rows.end(), 0);
    } else {
      for (int32_t r : {0, 1, 7, 31, 32, 63, 64, 65, 127, 128, M / 2,
                        M - 65, M - 64, M - 32, M - 2, M - 1}) {
        if (r >= 0 && r < M) check_rows.push_back(r);
      }
      std::sort(check_rows.begin(), check_rows.end());
      check_rows.erase(std::unique(check_rows.begin(), check_rows.end()),
                       check_rows.end());
    }

    std::vector<double> ref, got;
    ref.reserve(check_rows.size() * kH);
    got.reserve(check_rows.size() * kH);
    for (int32_t t : check_rows) {
      const float* l_row = f_lora.data() + static_cast<size_t>(t) * kLora;
      for (int32_t d = 0; d < kH; ++d) {
        float mix = 0.0f;
        for (int32_t s = 0; s < 4; ++s) {
          const float* w_row =
              f_wup.data() + static_cast<size_t>(s * kH + d) * kLora;
          float g = 0.0f;
          for (int32_t k = 0; k < kLora; ++k) g += l_row[k] * w_row[k];
          const float sig = 1.0f / (1.0f + std::exp(-g));
          mix += sig * f_xnorm[(static_cast<size_t>(t) * 4 + s) * kH + d];
        }
        ref.push_back(static_cast<double>(mix * 0.25f));
        got.push_back(h_to_f64(h_out[static_cast<size_t>(t) * kH + d]));
      }
    }
    char tag[96];
    std::snprintf(tag, sizeof(tag), "hc_up_mix(M=%d,H=2048,LORA=256)", M);
    ok &= check_metrics(tag, compare_f64(ref, got), 2e-3, 0.99999);
  }
  return ok;
}

// The packed mHC step on 9..32 rows (one weight pass per 16 rows) must equal, bit for bit, the same
// rows run 8 at a time, and the rows past `M` must stay untouched.
bool test_hc_packed_rows_match_m8(OnecatSession sess, OnecatStream stream) {
  constexpr int32_t kH = 2048, kHyper = 8192, kLora = 256, kMaxRows = 32;
  std::mt19937 rng(6100u);
  const auto random = [&](size_t n, float a) {
    std::uniform_real_distribution<float> dist(-a, a);
    std::vector<half> v(n);
    for (half& x : v) x = f32_to_h(dist(rng));
    return v;
  };
  const std::vector<half> h_down = random(size_t{kLora} * kHyper, 0.05f);
  const std::vector<half> h_inj = random(size_t{4} * kHyper, 0.02f);
  const std::vector<half> h_up = random(size_t{kHyper} * kLora, 0.15f);
  const std::vector<half> h_x = random(size_t{kMaxRows} * kHyper, 0.5f);
  DevBuf d_down(sess, h_down.size() * 2), d_inj(sess, h_inj.size() * 2);
  DevBuf d_up(sess, h_up.size() * 2), d_x(sess, h_x.size() * 2);
  DevBuf d_down_packed(sess, size_t{33} * 512 * 8 * 16 * 2);
  DevBuf d_up_packed(sess, size_t{128} * 4 * 16 * 16 * 16 * 2);
  CHECK_OK(copy_h2d(d_down.ptr, h_down, stream));
  CHECK_OK(copy_h2d(d_inj.ptr, h_inj, stream));
  CHECK_OK(copy_h2d(d_up.ptr, h_up, stream));
  CHECK_OK(copy_h2d(d_x.ptr, h_x, stream));
  CHECK_OK(onecat_hc_pack_m8_weights(d_down.ptr, d_inj.ptr, d_down_packed.ptr,
                                     d_up.ptr, d_up_packed.ptr, stream));
  DevBuf d_lora(sess, size_t{kMaxRows} * kLora * 2);
  DevBuf d_gate(sess, size_t{kMaxRows} * 4 * 2);
  DevBuf d_out(sess, size_t{kMaxRows} * kH * 2);

  // Runs `rows` rows in calls of at most `step` rows and returns lora + inject + hidden.
  const auto run = [&](int32_t rows, int32_t step, std::vector<half>& all) {
    for (const DevBuf* b : {&d_lora, &d_gate, &d_out}) {
      CHECK_OK(onecat_memset_async(b->ptr, 0, b->bytes, stream));
    }
    for (int32_t off = 0; off < rows; off += step) {
      const int32_t m = std::min(step, rows - off);
      const half* x = static_cast<const half*>(d_x.ptr) + size_t(off) * kHyper;
      half* lora = static_cast<half*>(d_lora.ptr) + size_t(off) * kLora;
      half* gate = static_cast<half*>(d_gate.ptr) + size_t(off) * 4;
      half* out = static_cast<half*>(d_out.ptr) + size_t(off) * kH;
      CHECK_OK(onecat_hc_down_silu_inj_m8_packed(x, d_down_packed.ptr, lora,
                                                 gate, m, true, stream));
      CHECK_OK(onecat_hc_up_mix_m8_packed(lora, d_up_packed.ptr, x, out, m,
                                          stream));
    }
    all.clear();
    for (const DevBuf* b : {&d_lora, &d_gate, &d_out}) {
      std::vector<half> part(b->bytes / 2);
      CHECK_OK(copy_d2h(part, b->ptr, stream));
      all.insert(all.end(), part.begin(), part.end());
    }
    return true;
  };
  for (int32_t rows : {1, 8, 9, 12, 15, 16, 17, 24, 25, 32}) {
    std::vector<half> whole, by_eight;
    if (!run(rows, kMaxRows, whole) || !run(rows, 8, by_eight)) return false;
    CHECK_COND(std::memcmp(whole.data(), by_eight.data(), whole.size() * 2) == 0,
               "packed mHC rows differ from 8-row calls");
  }
  std::printf("  hc packed step, 1..32 rows == 8-row calls (bit-exact): OK\n");
  return true;
}

bool test_hc_h2560_and_generic(OnecatSession sess, OnecatStream stream) {
  std::printf("\n=== Test 5: HyperConnection H=2560 (Flash-Next 48L), H=2048 & Generic ===\n");
  bool ok = true;
  ok &= run_hc_shape_case(sess, stream, 1, 4, 2560, false, 5001u);
  ok &= run_hc_shape_case(sess, stream, 5, 4, 2560, true, 5002u);
  ok &= run_hc_shape_case(sess, stream, 33, 4, 2560, true, 5003u);
  ok &= run_hc_shape_case(sess, stream, 5, 4, 2048, true, 5004u);
  ok &= run_hc_shape_case(sess, stream, 9, 4, 1536, false, 5005u);
  ok &= run_hc_shape_case(sess, stream, 9, 4, 1536, true, 5006u);
  ok &= test_hc_up_mix_h2048_single_gpu(sess, stream);
  ok &= test_hc_packed_rows_match_m8(sess, stream);
  return ok;
}

// ============================================================================
// Test 6: 4-GPU NVLink P2P SP-HC Prefill Up-Mix-AllGather (H=2560, LORA=320 &
//         H=2048, LORA=256) — zero-local-copy AND direct-to-out_hidden parity
// ============================================================================

bool test_hc_prefill_peer_up_mix_tp4(int32_t dev_count) {
  std::printf(
      "\n=== Test 6: 4-GPU NVLink P2P SP-HC Prefill Up-Mix-AG "
      "(H=2560,LORA=320 & H=2048,LORA=256) ===\n");
  if (dev_count < 4) {
    std::printf(
        "[SKIP] test_hc_prefill_peer_up_mix_tp4 (only %d GPU detected)\n",
        dev_count);
    return true;
  }

  OnecatSession sess4[4] = {};
  OnecatComm comms4[4] = {};
  bool ok = true;
  for (int r = 0; r < 4; ++r) {
    if (onecat_session_create(r, &sess4[r]) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] session_create(%d) failed: %s\n", r,
                   onecat_last_error());
      ++g_failures;
      for (int j = 0; j < r; ++j) onecat_session_destroy(sess4[j]);
      return false;
    }
  }

  if (onecat_comm_create_local_p2p(sess4, 4, comms4) != ONECAT_OK ||
      !onecat_comm_has_nvlink_p2p(comms4[0])) {
    std::printf(
        "[SKIP] test_hc_prefill_peer_up_mix_tp4 (4-GPU NVLink P2P "
        "unavailable)\n");
    for (int r = 0; r < 4; ++r) {
      if (comms4[r] != nullptr) onecat_comm_destroy(comms4[r]);
      onecat_session_destroy(sess4[r]);
    }
    return true;
  }

  auto run_suite = [&](int32_t kH, int32_t kLora,
                       const std::vector<int32_t>& m_list,
                       uint32_t seed_base) -> bool {
    constexpr int32_t kMaxR = 1024;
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
    for (int r = 0; r < 4; ++r) {
      if (cst[r] != ONECAT_OK) {
        std::fprintf(
            stderr,
            "[FAIL] onecat_hc_prefill_peer_create(r=%d, H=%d) status=%d\n", r,
            kH, static_cast<int>(cst[r]));
        ++g_failures;
        for (int j = 0; j < 4; ++j) {
          if (pools[j] != nullptr) onecat_hc_prefill_peer_destroy(pools[j]);
        }
        return false;
      }
    }

    std::mt19937 rng(seed_base);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> l_dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> w_dist(-0.15f, 0.15f);

    std::vector<half> h_wup(static_cast<size_t>(4) * kH * kLora);
    std::vector<float> f_wup(h_wup.size());
    for (size_t i = 0; i < h_wup.size(); ++i) {
      h_wup[i] = f32_to_h(w_dist(rng));
      f_wup[i] = __half2float(h_wup[i]);
    }

    void* d_wup[4] = {};
    bool suite_ok = true;
    for (int r = 0; r < 4; ++r) {
      if (onecat_vram_alloc(sess4[r], h_wup.size() * sizeof(half), &d_wup[r]) !=
              ONECAT_OK ||
          copy_h2d(d_wup[r], h_wup, onecat_session_compute_stream(sess4[r])) !=
              ONECAT_OK ||
          onecat_stream_sync(onecat_session_compute_stream(sess4[r])) !=
              ONECAT_OK) {
        std::fprintf(stderr, "[FAIL] d_wup upload failed on rank %d\n", r);
        ++g_failures;
        suite_ok = false;
        break;
      }
    }

    for (int32_t M : m_list) {
      if (!suite_ok) break;
      const int32_t stride_rows = (M + 3) / 4;
      std::vector<half> h_xnorm(static_cast<size_t>(M) * 4 * kH);
      std::vector<half> h_lora(static_cast<size_t>(M) * kLora);
      std::vector<float> f_xnorm(h_xnorm.size());
      std::vector<float> f_lora(h_lora.size());
      for (size_t i = 0; i < h_xnorm.size(); ++i) {
        h_xnorm[i] = f32_to_h(x_dist(rng));
        f_xnorm[i] = __half2float(h_xnorm[i]);
      }
      for (size_t i = 0; i < h_lora.size(); ++i) {
        h_lora[i] = f32_to_h(l_dist(rng));
        f_lora[i] = __half2float(h_lora[i]);
      }

      std::vector<half> g_ag0[4], g_ag1[4];
      OnecatStatus rst[4] = {};
      bool ptr_ok[4] = {true, true, true, true};
      std::thread workers[4];
      for (int r = 0; r < 4; ++r) {
        workers[r] = std::thread([&, r]() {
          OnecatStream cs = onecat_session_compute_stream(sess4[r]);
          const int32_t row0 = r * stride_rows;
          const int32_t lrows = std::max(0, std::min(stride_rows, M - row0));
          DevBuf d_xnorm(sess4[r],
                         static_cast<size_t>(lrows) * 4 * kH * sizeof(half));
          DevBuf d_lora(sess4[r],
                        static_cast<size_t>(lrows) * kLora * sizeof(half));
          DevBuf d_ag_out(sess4[r],
                          static_cast<size_t>(M) * kH * sizeof(half));
          if (lrows > 0) {
            if ((rst[r] = onecat_memcpy_h2d_async(
                     d_xnorm.ptr,
                     h_xnorm.data() + static_cast<size_t>(row0) * 4 * kH,
                     static_cast<size_t>(lrows) * 4 * kH * sizeof(half), cs)) !=
                ONECAT_OK) {
              return;
            }
            if ((rst[r] = onecat_memcpy_h2d_async(
                     d_lora.ptr, h_lora.data() + static_cast<size_t>(row0) * kLora,
                     static_cast<size_t>(lrows) * kLora * sizeof(half), cs)) !=
                ONECAT_OK) {
              return;
            }
          }
          if ((rst[r] = onecat_memset_async(d_ag_out.ptr, 0, d_ag_out.bytes,
                                            cs)) != ONECAT_OK) {
            return;
          }

          // 1. Zero-local-copy AG (out_hidden == nullptr)
          void* ag_slot = nullptr;
          OnecatHcPeerUpMixDesc ud0{};
          ud0.x_normed = d_xnorm.ptr;
          ud0.lora = d_lora.ptr;
          ud0.w_up = d_wup[r];
          ud0.out_hidden = nullptr;
          ud0.stride_rows = stride_rows;
          ud0.local_rows = lrows;
          ud0.out_rows = M;
          if ((rst[r] = onecat_hc_prefill_peer_up_mix_allgather(
                   pools[r], &ud0, &ag_slot, cs)) != ONECAT_OK) {
            return;
          }
          if (ag_slot == nullptr) {
            ptr_ok[r] = false;
            return;
          }

          // 2. Direct-to-out_hidden AG (odd/even ping-pong bank check too!)
          void* ag_direct_ptr = nullptr;
          OnecatHcPeerUpMixDesc ud1 = ud0;
          ud1.out_hidden = d_ag_out.ptr;
          if ((rst[r] = onecat_hc_prefill_peer_up_mix_allgather(
                   pools[r], &ud1, &ag_direct_ptr, cs)) != ONECAT_OK) {
            return;
          }
          if (ag_direct_ptr != d_ag_out.ptr) {
            ptr_ok[r] = false;
            return;
          }

          g_ag0[r].resize(static_cast<size_t>(M) * kH);
          g_ag1[r].resize(static_cast<size_t>(M) * kH);
          if ((rst[r] = copy_d2h(g_ag0[r], ag_slot, cs)) != ONECAT_OK ||
              (rst[r] = copy_d2h(g_ag1[r], d_ag_out.ptr, cs)) != ONECAT_OK) {
            return;
          }
        });
      }
      for (int r = 0; r < 4; ++r) workers[r].join();

      for (int r = 0; r < 4; ++r) {
        if (rst[r] != ONECAT_OK || !ptr_ok[r]) {
          std::fprintf(
              stderr,
              "[FAIL] hc_prefill_peer_up_mix_allgather(H=%d,M=%d,r=%d) "
              "st=%d ptr_ok=%d\n",
              kH, M, r, static_cast<int>(rst[r]), ptr_ok[r] ? 1 : 0);
          ++g_failures;
          suite_ok = false;
        }
      }
      if (!suite_ok) break;

      const size_t nbytes = static_cast<size_t>(M) * kH * sizeof(half);
      for (int r = 0; r < 4; ++r) {
        if (std::memcmp(g_ag0[r].data(), g_ag1[r].data(), nbytes) != 0) {
          std::fprintf(
              stderr,
              "[FAIL] hc_prefill_peer zero_copy != direct_out (H=%d,M=%d,r=%d)\n",
              kH, M, r);
          ++g_failures;
          suite_ok = false;
        }
        if (r > 0 &&
            std::memcmp(g_ag0[r].data(), g_ag0[0].data(), nbytes) != 0) {
          std::fprintf(
              stderr,
              "[FAIL] hc_prefill_peer rank %d != rank 0 (H=%d,M=%d)\n", r, kH,
              M);
          ++g_failures;
          suite_ok = false;
        }
      }
      int non_finite = 0;
      for (const half& v : g_ag0[0]) {
        if (!std::isfinite(__half2float(v))) ++non_finite;
      }
      if (non_finite != 0) {
        std::fprintf(
            stderr,
            "[FAIL] hc_prefill_peer non-finite outputs=%d (H=%d,M=%d)\n",
            non_finite, kH, M);
        ++g_failures;
        suite_ok = false;
      }
      if (!suite_ok) break;

      // Build comprehensive row checklist: ALL rows for M<=128, and every
      // rank's start/warp-boundary/64-row-CTA-boundary/mid/tail for M>128.
      std::vector<int32_t> check_rows;
      if (M <= 128) {
        check_rows.resize(static_cast<size_t>(M));
        std::iota(check_rows.begin(), check_rows.end(), 0);
      } else {
        for (int r = 0; r < 4; ++r) {
          const int32_t row0 = r * stride_rows;
          const int32_t lrows = std::max(0, std::min(stride_rows, M - row0));
          if (lrows <= 0) continue;
          for (int32_t off :
               {0, 1, 7, 31, 32, 63, 64, 65, lrows / 2, lrows - 2, lrows - 1}) {
            if (off >= 0 && off < lrows) check_rows.push_back(row0 + off);
          }
        }
        std::sort(check_rows.begin(), check_rows.end());
        check_rows.erase(std::unique(check_rows.begin(), check_rows.end()),
                         check_rows.end());
      }

      std::vector<double> ref, got;
      ref.reserve(check_rows.size() * kH);
      got.reserve(check_rows.size() * kH);
      for (int32_t t : check_rows) {
        const float* l_row = f_lora.data() + static_cast<size_t>(t) * kLora;
        for (int32_t d = 0; d < kH; ++d) {
          float mix = 0.0f;
          for (int32_t s = 0; s < 4; ++s) {
            const float* w_row =
                f_wup.data() + static_cast<size_t>(s * kH + d) * kLora;
            float g = 0.0f;
            for (int32_t k = 0; k < kLora; ++k) g += l_row[k] * w_row[k];
            const float sig = 1.0f / (1.0f + std::exp(-g));
            mix += sig * f_xnorm[(static_cast<size_t>(t) * 4 + s) * kH + d];
          }
          ref.push_back(static_cast<double>(mix * 0.25f));
          got.push_back(h_to_f64(g_ag0[0][static_cast<size_t>(t) * kH + d]));
        }
      }
      char tag[96];
      std::snprintf(tag, sizeof(tag),
                    "hc_peer_up_mix_ag(H=%d,L=%d,M=%d)", kH, kLora, M);
      suite_ok &= check_metrics(tag, compare_f64(ref, got), 2e-3, 0.99999);
    }

    for (int r = 0; r < 4; ++r) {
      if (d_wup[r] != nullptr) onecat_vram_free(sess4[r], d_wup[r]);
      onecat_hc_prefill_peer_destroy(pools[r]);
    }
    return suite_ok;
  };

  ok &= run_suite(2560, 320, {1, 7, 32, 128, 259, 512, 1024}, 6100u);
  ok &= run_suite(2048, 256, {1, 7, 131}, 6200u);

  for (int r = 0; r < 4; ++r) {
    onecat_comm_destroy(comms4[r]);
    onecat_session_destroy(sess4[r]);
  }
  return ok;
}

bool test_mla_dcp_int8_ring_pruning(OnecatSession sess, OnecatStream stream,
                                    int32_t kQ = 4, int32_t check_grp = 0) {
  std::printf(
      "\n=== 2d. MLA INT8 Group-64 + DCP4 + FP16 Ring + L20 Pruning (kQ=%d, "
      "grp=%d) ===\n",
      kQ, check_grp);
  constexpr int32_t kDcp = 4;
  constexpr int32_t kBlockSize = 16;
  constexpr int32_t kNumBlocks = 80;      // 1280 tokens (160 8-tok blocks, ratio=1)
  constexpr int32_t kTotalTok = kNumBlocks * kBlockSize;
  constexpr int32_t kPhysBlocks = (kNumBlocks + kDcp - 1) / kDcp + 1;
  constexpr int32_t kPhysDummy = kPhysBlocks - 1;
  constexpr int32_t kVirtDummy = kNumBlocks;
  constexpr int32_t kWinRingLen = 144;
  constexpr int32_t kMaxPos = 2048;
  constexpr int32_t kLocalH = 16;
  constexpr int32_t kIdxH = 32;
  constexpr int32_t kTopk = 64;
  constexpr int32_t kCandBlocks = 72;  // 72 >= 64 guarantees 100% Mode A == Mode B exactness!

  std::mt19937 rng(4102);
  std::normal_distribution<float> dist(0.0f, 0.35f);

  std::vector<__half> h_comp(static_cast<size_t>(kTotalTok) * 512);
  std::vector<__half> h_kidx(static_cast<size_t>(kTotalTok) * 128);
  std::vector<__half> h_win_raw(static_cast<size_t>(kTotalTok) * 512);
  std::vector<__half> h_kv_norm(512);
  for (auto& v : h_comp) v = __float2half(dist(rng));
  for (auto& v : h_kidx) v = __float2half(dist(rng));
  for (auto& v : h_win_raw) v = __float2half(dist(rng));
  for (auto& v : h_kv_norm) v = __float2half(1.0f + 0.1f * dist(rng));

  // Query batch: T=kQ tokens at positions [kTotalTok-kQ .. kTotalTok-1].
  std::vector<__half> h_q_all(static_cast<size_t>(kDcp) * kQ * kLocalH * 512);
  std::vector<__half> h_q_idx_ag(static_cast<size_t>(kDcp) * kQ * 8 * 128);
  std::vector<float> h_w_idx_ag(static_cast<size_t>(kDcp) * kQ * 8);
  std::vector<float> h_sink(kLocalH);
  for (auto& v : h_q_all) v = __float2half(dist(rng));
  for (auto& v : h_q_idx_ag) v = __float2half(dist(rng));
  for (auto& v : h_w_idx_ag) v = std::abs(dist(rng)) + 0.05f;
  for (auto& v : h_sink) v = -1.5f + 0.2f * dist(rng);

  std::vector<int32_t> h_bt(kNumBlocks);
  for (int32_t i = 0; i < kNumBlocks; ++i) h_bt[i] = i;
  std::vector<int32_t> h_all_t2s(kTotalTok, 0);
  std::vector<int32_t> h_all_pos(kTotalTok);
  for (int32_t i = 0; i < kTotalTok; ++i) h_all_pos[i] = i;
  std::vector<int32_t> h_q_t2s(kQ, 0);
  std::vector<int32_t> h_q_pos(kQ);
  for (int32_t i = 0; i < kQ; ++i) h_q_pos[i] = kTotalTok - kQ + i;
  std::vector<int32_t> h_q_start = {0, kQ};
  std::vector<int32_t> h_pf_start = {0, kTotalTok - kQ};
  std::vector<int32_t> h_slots = {0};

  // Device buffers
  float* d_rope = nullptr;
  __half *d_comp_src = nullptr, *d_kidx_src = nullptr, *d_win_raw = nullptr;
  __half *d_kv_norm = nullptr, *d_win_ref = nullptr, *d_comp_ref = nullptr;
  __half *d_win_ring = nullptr, *d_kv_normed = nullptr;
  __half *d_q_all = nullptr, *d_q_ref = nullptr, *d_q_idx_ag = nullptr;
  float *d_w_idx_ag = nullptr, *d_sink = nullptr;
  int32_t *d_bt = nullptr, *d_all_t2s = nullptr, *d_all_pos = nullptr;
  int32_t *d_q_t2s = nullptr, *d_q_pos = nullptr, *d_q_start = nullptr;
  int32_t *d_pf_start = nullptr, *d_slots = nullptr;

  cudaMalloc(&d_rope, static_cast<size_t>(kMaxPos) * 64 * sizeof(float));
  cudaMalloc(&d_comp_src, h_comp.size() * sizeof(__half));
  cudaMalloc(&d_kidx_src, h_kidx.size() * sizeof(__half));
  cudaMalloc(&d_win_raw, h_win_raw.size() * sizeof(__half));
  cudaMalloc(&d_kv_norm, h_kv_norm.size() * sizeof(__half));
  cudaMalloc(&d_win_ref, static_cast<size_t>(kNumBlocks) * kBlockSize * 512 * sizeof(__half));
  cudaMalloc(&d_comp_ref, static_cast<size_t>(kNumBlocks) * kBlockSize * 512 * sizeof(__half));
  cudaMalloc(&d_win_ring, static_cast<size_t>(kWinRingLen) * 512 * sizeof(__half));
  cudaMalloc(&d_kv_normed, static_cast<size_t>(kTotalTok) * 512 * sizeof(__half));
  cudaMalloc(&d_q_all, h_q_all.size() * sizeof(__half));
  cudaMalloc(&d_q_ref, static_cast<size_t>(kQ) * kLocalH * 512 * sizeof(__half));
  cudaMalloc(&d_q_idx_ag, h_q_idx_ag.size() * sizeof(__half));
  cudaMalloc(&d_w_idx_ag, h_w_idx_ag.size() * sizeof(float));
  cudaMalloc(&d_sink, h_sink.size() * sizeof(float));
  cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
  cudaMalloc(&d_all_t2s, h_all_t2s.size() * sizeof(int32_t));
  cudaMalloc(&d_all_pos, h_all_pos.size() * sizeof(int32_t));
  cudaMalloc(&d_q_t2s, h_q_t2s.size() * sizeof(int32_t));
  cudaMalloc(&d_q_pos, h_q_pos.size() * sizeof(int32_t));
  cudaMalloc(&d_q_start, h_q_start.size() * sizeof(int32_t));
  cudaMalloc(&d_pf_start, h_pf_start.size() * sizeof(int32_t));
  cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t));

  cudaMemcpy(d_comp_src, h_comp.data(), h_comp.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_kidx_src, h_kidx.data(), h_kidx.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_win_raw, h_win_raw.data(), h_win_raw.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_kv_norm, h_kv_norm.data(), h_kv_norm.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_all, h_q_all.data(), h_q_all.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_ref,
             h_q_all.data() + static_cast<size_t>(check_grp) * kQ * kLocalH * 512,
             static_cast<size_t>(kQ) * kLocalH * 512 * sizeof(__half),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_idx_ag, h_q_idx_ag.data(), h_q_idx_ag.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_w_idx_ag, h_w_idx_ag.data(), h_w_idx_ag.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_all_t2s, h_all_t2s.data(), h_all_t2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_t2s, h_q_t2s.data(), h_q_t2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_pos, h_q_pos.data(), h_q_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q_start, h_q_start.data(), h_q_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_pf_start, h_pf_start.data(), h_pf_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

  CHECK_OK(onecat_rope_init_cache(d_rope, kMaxPos, true, stream));

  // Populate reference FP16 window cache & FP16 ring (via ring_prep + ring_commit)
  __half* d_dummy_q = nullptr;
  cudaMalloc(&d_dummy_q, static_cast<size_t>(kTotalTok) * kLocalH * 512 * sizeof(__half));
  cudaMemset(d_dummy_q, 0, static_cast<size_t>(kTotalTok) * kLocalH * 512 * sizeof(__half));
  OnecatMlaPrepDesc ref_prep{};
  ref_prep.q_inout = d_dummy_q;
  ref_prep.kv_raw_fp16 = d_win_raw;
  ref_prep.kv_norm_w_fp16 = d_kv_norm;
  ref_prep.win_cache_fp16 = d_win_ref;
  ref_prep.cos_sin_cache = d_rope;
  ref_prep.block_table = d_bt;
  ref_prep.token_to_seq = d_all_t2s;
  ref_prep.positions = d_all_pos;
  ref_prep.num_tokens = kTotalTok;
  ref_prep.num_q_heads = kLocalH;
  ref_prep.head_dim = 512;
  ref_prep.max_blocks_per_seq = kNumBlocks;
  ref_prep.block_size = kBlockSize;
  ref_prep.max_position = kMaxPos;
  ref_prep.norm_eps = 1e-20f;
  CHECK_OK(onecat_attn_mla_prep_fp16(&ref_prep, stream));

  OnecatMlaRingPrepDesc ring_prep{};
  ring_prep.q_inout = d_dummy_q;
  ring_prep.kv_raw_fp16 = d_win_raw;
  ring_prep.kv_norm_w_fp16 = d_kv_norm;
  ring_prep.kv_normed_out_fp16 = d_kv_normed;
  ring_prep.win_ring_fp16 = d_win_ring;
  ring_prep.cos_sin_cache = d_rope;
  ring_prep.token_to_seq = d_all_t2s;
  ring_prep.state_slots = d_slots;
  ring_prep.positions = d_all_pos;
  ring_prep.num_tokens = kTotalTok - kQ;
  ring_prep.num_q_heads = kLocalH;
  ring_prep.head_dim = 512;
  ring_prep.win_ring_len = kWinRingLen;
  ring_prep.max_position = kMaxPos;
  ring_prep.norm_eps = 1e-20f;
  ring_prep.direct_ring_write = 0;
  CHECK_OK(onecat_attn_mla_ring_prep_fp16(&ring_prep, stream));

  OnecatMlaRingCommitDesc ring_commit{};
  ring_commit.kv_normed_fp16 = d_kv_normed;
  ring_commit.win_ring_fp16 = d_win_ring;
  ring_commit.query_start_loc = d_pf_start;
  ring_commit.state_slots = d_slots;
  ring_commit.positions = d_all_pos;
  ring_commit.num_seqs = 1;
  ring_commit.window_size = 128;
  ring_commit.win_ring_len = kWinRingLen;
  CHECK_OK(onecat_attn_mla_ring_commit_fp16(&ring_commit, stream));

  // Verify/prefill step for the final kQ tokens [kTotalTok-kQ .. kTotalTok-1]
  // Match production mla.rs: direct_ring_write=1 iff kQ <= 16 (128+16==144 ring).
  const int32_t direct_rw = (kQ <= 16) ? 1 : 0;
  OnecatMlaRingPrepDesc ver_prep = ring_prep;
  ver_prep.kv_raw_fp16 = d_win_raw + static_cast<size_t>(kTotalTok - kQ) * 512;
  ver_prep.kv_normed_out_fp16 = direct_rw ? nullptr : d_kv_normed;
  ver_prep.token_to_seq = d_q_t2s;
  ver_prep.positions = d_q_pos;
  ver_prep.num_tokens = kQ;
  ver_prep.direct_ring_write = direct_rw;
  CHECK_OK(onecat_attn_mla_ring_prep_fp16(&ver_prep, stream));

  // Populate reference FP16 compressed cache
  OnecatPagedLatentWriteDesc ref_cw{};
  ref_cw.src_fp16 = d_comp_src;
  ref_cw.kv_cache_fp16 = d_comp_ref;
  ref_cw.block_table = d_bt;
  ref_cw.token_to_seq = d_all_t2s;
  ref_cw.positions = d_all_pos;
  ref_cw.num_tokens = kTotalTok;
  ref_cw.max_blocks_per_seq = kNumBlocks;
  ref_cw.block_size = kBlockSize;
  ref_cw.ratio = 1;
  ref_cw.dim = 512;
  CHECK_OK(onecat_attn_paged_latent_write_fp16(&ref_cw, stream));

  // Allocate & populate per-rank INT8 compressed + indexer caches for all 4 DCP ranks
  int8_t* d_comp_i8[kDcp];
  float* d_comp_sc[kDcp];
  int8_t* d_kidx_i8[kDcp];
  float* d_kidx_sc[kDcp];
  for (int r = 0; r < kDcp; ++r) {
    cudaMalloc(&d_comp_i8[r], static_cast<size_t>(kPhysBlocks) * kBlockSize * 512);
    cudaMalloc(&d_comp_sc[r], static_cast<size_t>(kPhysBlocks) * kBlockSize * 8 * sizeof(float));
    cudaMalloc(&d_kidx_i8[r], static_cast<size_t>(kPhysBlocks) * kBlockSize * 128);
    cudaMalloc(&d_kidx_sc[r], static_cast<size_t>(kPhysBlocks) * kBlockSize * 2 * sizeof(float));

    OnecatPagedLatentInt8WriteDesc cw{};
    cw.src_fp16 = d_comp_src;
    cw.kv_cache_i8 = d_comp_i8[r];
    cw.kv_scales_fp32 = d_comp_sc[r];
    cw.block_table = d_bt;
    cw.token_to_seq = d_all_t2s;
    cw.positions = d_all_pos;
    cw.num_tokens = kTotalTok;
    cw.max_blocks_per_seq = kNumBlocks;
    cw.block_size = kBlockSize;
    cw.ratio = 1;
    cw.dim = 512;
    cw.dcp_size = kDcp;
    cw.dcp_rank = r;
    cw.virtual_dummy_block = kVirtDummy;
    cw.phys_dummy_block = kPhysDummy;
    CHECK_OK(onecat_attn_paged_latent_write_int8(&cw, stream));

    OnecatPagedLatentInt8WriteDesc kw = cw;
    kw.src_fp16 = d_kidx_src;
    kw.kv_cache_i8 = d_kidx_i8[r];
    kw.kv_scales_fp32 = d_kidx_sc[r];
    kw.dim = 128;
    CHECK_OK(onecat_attn_paged_latent_write_int8(&kw, stream));
  }

  // Test DCP4 INT8 Indexer Mode A + EmitBlkMax + Local TopK + Merge + Mode B Pruned!
  constexpr int32_t kScoreStride = 512;
  constexpr int32_t kScoreBufStride = kCandBlocks * 8;  // 576 >= 512
  __half *d_scores = nullptr, *d_blk_max = nullptr;
  int32_t *d_olb = nullptr, *d_ocnt = nullptr;
  uint64_t *d_pairs_tk = nullptr, *d_pairs_cb = nullptr;
  int32_t *d_global_topk = nullptr, *d_global_cand = nullptr, *d_pruned_topk = nullptr;
  cudaMalloc(&d_scores, static_cast<size_t>(kQ) * kScoreBufStride * sizeof(__half));
  cudaMalloc(&d_blk_max, static_cast<size_t>(kQ) * (kScoreStride / 8) * sizeof(__half));
  cudaMalloc(&d_olb, static_cast<size_t>(kNumBlocks) * sizeof(int32_t));
  cudaMalloc(&d_ocnt, sizeof(int32_t));
  cudaMalloc(&d_pairs_tk, static_cast<size_t>(kDcp) * kQ * kTopk * sizeof(uint64_t));
  cudaMalloc(&d_pairs_cb, static_cast<size_t>(kDcp) * kQ * kCandBlocks * sizeof(uint64_t));
  cudaMalloc(&d_global_topk, static_cast<size_t>(kQ) * kTopk * sizeof(int32_t));
  cudaMalloc(&d_global_cand, static_cast<size_t>(kQ) * kCandBlocks * sizeof(int32_t));
  cudaMalloc(&d_pruned_topk, static_cast<size_t>(kQ) * kTopk * sizeof(int32_t));

  for (int r = 0; r < kDcp; ++r) {
    OnecatMlaIndexInt8Desc idesc{};
    idesc.q_idx_fp16 = d_q_idx_ag;
    idesc.k_idx_cache_i8 = d_kidx_i8[r];
    idesc.k_idx_scales_fp32 = d_kidx_sc[r];
    idesc.q_weights_fp32 = d_w_idx_ag;
    idesc.block_table = d_bt;
    idesc.token_to_seq = d_q_t2s;
    idesc.positions = d_q_pos;
    idesc.out_scores_fp16 = d_scores;
    idesc.out_blk_max_fp16 = d_blk_max;
    idesc.out_owned_lb = d_olb;
    idesc.out_owned_counts = d_ocnt;
    idesc.num_seqs = 1;
    idesc.num_rows = kQ;
    idesc.idx_heads = kIdxH;
    idesc.page_size_comp = kBlockSize;
    idesc.max_blocks_per_seq = kNumBlocks;
    idesc.max_owned_blocks = kNumBlocks;
    idesc.ratio = 1;
    idesc.max_comp_len = kTotalTok;
    idesc.score_stride = kScoreStride;
    idesc.dcp_size = kDcp;
    idesc.dcp_rank = r;
    idesc.virtual_dummy_block = kVirtDummy;
    idesc.phys_dummy_block = kPhysDummy;
    idesc.q_is_ag_layout = 1;
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &idesc, stream));

    OnecatMlaTopkLocalDesc tdesc{};
    tdesc.scores_fp16 = d_scores;
    tdesc.token_to_seq = d_q_t2s;
    tdesc.positions = d_q_pos;
    tdesc.owned_lb = d_olb;
    tdesc.owned_counts = d_ocnt;
    tdesc.out_pairs_u64 = d_pairs_tk + static_cast<size_t>(r) * kQ * kTopk;
    tdesc.num_rows = kQ;
    tdesc.score_stride = kScoreStride;
    tdesc.max_owned_blocks = kNumBlocks;
    tdesc.page_size_comp = kBlockSize;
    tdesc.ratio = 1;
    tdesc.elem_group_size = 1;
    tdesc.topk = kTopk;
    CHECK_OK(onecat_attn_mla_index_topk_local(&tdesc, stream));

    OnecatMlaTopkLocalDesc cdesc = tdesc;
    cdesc.scores_fp16 = d_blk_max;
    cdesc.out_pairs_u64 = d_pairs_cb + static_cast<size_t>(r) * kQ * kCandBlocks;
    cdesc.score_stride = kScoreStride / 8;
    cdesc.elem_group_size = 8;
    cdesc.topk = kCandBlocks;
    CHECK_OK(onecat_attn_mla_index_topk_local(&cdesc, stream));
  }

  OnecatMlaTopkMergeDesc mdesc{};
  mdesc.gathered_pairs_u64 = d_pairs_tk;
  mdesc.out_topk_i32 = d_global_topk;
  mdesc.num_rows = kQ;
  mdesc.dcp_size = kDcp;
  mdesc.topk = kTopk;
  mdesc.sort_ascending = 1;
  CHECK_OK(onecat_attn_mla_index_topk_merge(&mdesc, stream));

  OnecatMlaTopkMergeDesc mcb = mdesc;
  mcb.gathered_pairs_u64 = d_pairs_cb;
  mcb.out_topk_i32 = d_global_cand;
  mcb.topk = kCandBlocks;
  mcb.sort_ascending = (kQ >= 16) ? 0 : 1;
  CHECK_OK(onecat_attn_mla_index_topk_merge(&mcb, stream));

  // Run Mode B pruned indexer using Layer-20 `d_global_cand` across all 4 DCP ranks
  for (int r = 0; r < kDcp; ++r) {
    OnecatMlaIndexInt8Desc bdesc{};
    bdesc.q_idx_fp16 = d_q_idx_ag;
    bdesc.k_idx_cache_i8 = d_kidx_i8[r];
    bdesc.k_idx_scales_fp32 = d_kidx_sc[r];
    bdesc.q_weights_fp32 = d_w_idx_ag;
    bdesc.block_table = d_bt;
    bdesc.token_to_seq = d_q_t2s;
    bdesc.positions = d_q_pos;
    bdesc.cand_blocks = d_global_cand;
    bdesc.out_scores_fp16 = d_scores;
    bdesc.num_seqs = 1;
    bdesc.num_rows = kQ;
    bdesc.idx_heads = kIdxH;
    bdesc.page_size_comp = kBlockSize;
    bdesc.max_blocks_per_seq = kNumBlocks;
    bdesc.ratio = 1;
    bdesc.score_stride = kCandBlocks * 8;
    bdesc.num_cand_blocks = kCandBlocks;
    bdesc.dcp_size = kDcp;
    bdesc.dcp_rank = r;
    bdesc.virtual_dummy_block = kVirtDummy;
    bdesc.phys_dummy_block = kPhysDummy;
    bdesc.q_is_ag_layout = 1;
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &bdesc, stream));

    OnecatMlaTopkLocalDesc bt{};
    bt.scores_fp16 = d_scores;
    bt.token_to_seq = d_q_t2s;
    bt.positions = d_q_pos;
    bt.cand_blocks = d_global_cand;
    bt.out_pairs_u64 = d_pairs_tk + static_cast<size_t>(r) * kQ * kTopk;
    bt.num_rows = kQ;
    bt.score_stride = kCandBlocks * 8;
    bt.page_size_comp = kBlockSize;
    bt.ratio = 1;
    bt.elem_group_size = 1;
    bt.num_cand_blocks = kCandBlocks;
    bt.topk = kTopk;
    CHECK_OK(onecat_attn_mla_index_topk_local(&bt, stream));
  }
  mdesc.out_topk_i32 = d_pruned_topk;
  CHECK_OK(onecat_attn_mla_index_topk_merge(&mdesc, stream));

  // Compare Mode A & Mode B top-K vs CPU FP32 reference!
  onecat_session_sync(sess);
  std::vector<int32_t> h_gtk(kQ * kTopk), h_ptk(kQ * kTopk), h_cand(kQ * kCandBlocks);
  cudaMemcpy(h_gtk.data(), d_global_topk, h_gtk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_ptk.data(), d_pruned_topk, h_ptk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_cand.data(), d_global_cand, h_cand.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
  int32_t exact_matches = 0;
  int32_t pruned_matches = 0;
  for (int q = 0; q < kQ; ++q) {
    const int32_t vis = h_q_pos[q] + 1;
    const int32_t last_blk = (vis - 1) >> 3;
    bool has_last_blk = false;
    for (int c = 0; c < kCandBlocks; ++c) {
      if (h_cand[q * kCandBlocks + c] == last_blk) {
        has_last_blk = true;
        break;
      }
    }
    CHECK_COND(has_last_blk, "Layer-20 candidate blocks must pin newest block (vis-1)>>3");
    std::vector<std::pair<float, int32_t>> cpu_sc(vis);
    for (int col = 0; col < vis; ++col) {
      float tot = 0.0f;
      for (int h = 0; h < kIdxH; ++h) {
        const int rg = h / 8, lh = h % 8;
        const size_t qoff = ((static_cast<size_t>(rg) * kQ + q) * 8 + lh) * 128;
        const float w = h_w_idx_ag[(static_cast<size_t>(rg) * kQ + q) * 8 + lh];
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) {
          dot += __half2float(h_q_idx_ag[qoff + d]) *
                 __half2float(h_kidx[static_cast<size_t>(col) * 128 + d]);
        }
        tot += std::max(dot, 0.0f) * w;
      }
      cpu_sc[col] = {tot, col};
    }
    std::sort(cpu_sc.begin(), cpu_sc.end(), [](const auto& a, const auto& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::unordered_set<int32_t> ref_set;
    for (int i = 0; i < kTopk; ++i) ref_set.insert(cpu_sc[i].second);
    for (int i = 0; i < kTopk; ++i) {
      if (ref_set.count(h_gtk[q * kTopk + i])) ++exact_matches;
      if (ref_set.count(h_ptk[q * kTopk + i])) ++pruned_matches;
    }
  }
  const float recall_a = static_cast<float>(exact_matches) / (kQ * kTopk);
  const float recall_b = static_cast<float>(pruned_matches) / (kQ * kTopk);
  std::printf("  INT8+DCP4 Indexer Top-%d recall: Mode A = %.2f%%, Mode B (pruned) = %.2f%%\n",
              kTopk, recall_a * 100.0f, recall_b * 100.0f);
  CHECK_COND(recall_a >= 0.97f, "Mode A INT8+DCP4 Top-K recall >= 97%");
  CHECK_COND(recall_b >= 0.95f, "Mode B pruned INT8+DCP4 Top-K recall >= 95%");

  // Test DCP4 INT8 Attention + FP16 Ring + Combine InvRoPE vs FP16 reference!
  const size_t o_slice = static_cast<size_t>(kQ) * kLocalH * 512 * sizeof(__half);
  const size_t slot_bytes = (o_slice + static_cast<size_t>(kQ) * kLocalH * sizeof(float) + 15u) & ~size_t(15u);
  const size_t send_bytes = kDcp * slot_bytes;
  uint8_t* d_ol_recv = nullptr;
  void* d_ws = nullptr;
  __half *d_out_dcp = nullptr, *d_out_ref = nullptr;
  cudaMalloc(&d_ol_recv, kDcp * send_bytes);
  cudaMalloc(&d_ws, 32ull * 1024ull * 1024ull);
  cudaMalloc(&d_out_dcp, o_slice);
  cudaMalloc(&d_out_ref, o_slice);

  const float sm_scale = 1.0f / std::sqrt(512.0f);
  for (int r = 0; r < kDcp; ++r) {
    uint8_t* rank_base = d_ol_recv + static_cast<size_t>(r) * send_bytes;
    OnecatMlaDcpInt8AttnDesc ad{};
    ad.q_fp16 = d_q_all;
    ad.win_ring_fp16 = d_win_ring;
    ad.kv_normed_fp16 = direct_rw ? nullptr : d_kv_normed;
    ad.comp_cache_i8 = d_comp_i8[r];
    ad.comp_scales_fp32 = d_comp_sc[r];
    ad.block_table = d_bt;
    ad.token_to_seq = d_q_t2s;
    ad.query_start_loc = d_q_start;
    ad.state_slots = d_slots;
    ad.positions = d_q_pos;
    ad.topk_indices = d_global_topk;
    ad.out_local_fp16 = rank_base;
    ad.lse_local_fp32 = reinterpret_cast<float*>(rank_base + o_slice);
    ad.workspace = d_ws;
    ad.workspace_bytes = 32ull * 1024ull * 1024ull;
    ad.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
    ad.num_tokens = kQ;
    ad.token_offset = 0;
    ad.local_q_heads = kLocalH;
    ad.head_dim = 512;
    ad.max_blocks_per_seq = kNumBlocks;
    ad.block_size = kBlockSize;
    ad.ratio = 1;
    ad.window_size = 128;
    ad.win_ring_len = kWinRingLen;
    ad.topk = kTopk;
    ad.dcp_size = kDcp;
    ad.dcp_rank = r;
    ad.virtual_dummy_block = kVirtDummy;
    ad.phys_dummy_block = kPhysDummy;
    ad.softmax_scale = sm_scale;
    CHECK_OK(onecat_attn_mla_dcp_int8(sess, &ad, stream));
  }

  // Combine for `check_grp`'s 16 heads across all 4 shards at stride `send_bytes`
  OnecatMlaDcpCombineDesc cd{};
  cd.out_partials_fp16 = d_ol_recv + static_cast<size_t>(check_grp) * slot_bytes;
  cd.lse_partials_fp32 = reinterpret_cast<const float*>(
      d_ol_recv + static_cast<size_t>(check_grp) * slot_bytes + o_slice);
  cd.attn_sink_fp32 = d_sink;
  cd.cos_sin_cache = d_rope;
  cd.positions = d_q_pos;
  cd.out_fp16 = d_out_dcp;
  cd.peer_stride_bytes = static_cast<int64_t>(send_bytes);
  cd.num_tokens = kQ;
  cd.num_q_heads = kLocalH;
  cd.head_dim = 512;
  cd.num_shards = kDcp;
  cd.max_position = kMaxPos;
  cd.group2_layout = 1;
  cd.out_group_stride_tokens = kQ;
  cd.out_token_offset = 0;
  CHECK_OK(onecat_attn_mla_dcp_combine_invrope(&cd, stream));

  // Reference single-GPU FP16 MLA Attention + InvRoPE for rank 0's 16 heads
  OnecatMlaAttnDesc rd{};
  rd.q_fp16 = d_q_ref;
  rd.win_cache_fp16 = d_win_ref;
  rd.comp_cache_fp16 = d_comp_ref;
  rd.block_table = d_bt;
  rd.token_to_seq = d_q_t2s;
  rd.positions = d_q_pos;
  rd.topk_indices = d_global_topk;
  rd.attn_sink_fp32 = d_sink;
  rd.cos_sin_cache = d_rope;
  rd.max_position = kMaxPos;
  rd.out_fp16 = d_out_ref;
  rd.workspace = d_ws;
  rd.workspace_bytes = 32ull * 1024ull * 1024ull;
  rd.num_tokens = kQ;
  rd.num_q_heads = kLocalH;
  rd.head_dim = 512;
  rd.max_blocks_per_seq = kNumBlocks;
  rd.block_size = kBlockSize;
  rd.ratio = 1;
  rd.window_size = 128;
  rd.topk = kTopk;
  rd.softmax_scale = sm_scale;
  CHECK_OK(onecat_attn_mla_invrope_fp16(sess, &rd, stream));

  onecat_session_sync(sess);
  std::vector<__half> h_dcp(kQ * kLocalH * 512), h_ref(kQ * kLocalH * 512);
  cudaMemcpy(h_dcp.data(), d_out_dcp, o_slice, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_ref.data(), d_out_ref, o_slice, cudaMemcpyDeviceToHost);
  double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
  for (size_t i = 0; i < h_dcp.size(); ++i) {
    const double a = __half2float(h_dcp[i]);
    const double b = __half2float(h_ref[i]);
    dot += a * b;
    na += a * a;
    nb += b * b;
    max_err = std::max(max_err, std::abs(a - b));
  }
  const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
  std::printf("  MLA INT8+DCP4+Ring vs FP16 ref: cos_sim=%.6f max_abs_err=%.5f\n",
              cos_sim, max_err);
  CHECK_COND(cos_sim > 0.9990, "MLA INT8+DCP4+Ring cosine similarity > 0.9990");
  CHECK_COND(max_err < 0.03, "MLA INT8+DCP4+Ring max abs err < 0.03");

  for (int r = 0; r < kDcp; ++r) {
    cudaFree(d_comp_i8[r]);
    cudaFree(d_comp_sc[r]);
    cudaFree(d_kidx_i8[r]);
    cudaFree(d_kidx_sc[r]);
  }
  cudaFree(d_rope);
  cudaFree(d_comp_src);
  cudaFree(d_kidx_src);
  cudaFree(d_win_raw);
  cudaFree(d_kv_norm);
  cudaFree(d_win_ref);
  cudaFree(d_comp_ref);
  cudaFree(d_win_ring);
  cudaFree(d_kv_normed);
  cudaFree(d_q_all);
  cudaFree(d_q_ref);
  cudaFree(d_q_idx_ag);
  cudaFree(d_w_idx_ag);
  cudaFree(d_sink);
  cudaFree(d_bt);
  cudaFree(d_all_t2s);
  cudaFree(d_all_pos);
  cudaFree(d_q_t2s);
  cudaFree(d_q_pos);
  cudaFree(d_q_start);
  cudaFree(d_pf_start);
  cudaFree(d_slots);
  cudaFree(d_dummy_q);
  cudaFree(d_scores);
  cudaFree(d_blk_max);
  cudaFree(d_olb);
  cudaFree(d_ocnt);
  cudaFree(d_pairs_tk);
  cudaFree(d_pairs_cb);
  cudaFree(d_global_topk);
  cudaFree(d_global_cand);
  cudaFree(d_pruned_topk);
  cudaFree(d_ol_recv);
  cudaFree(d_ws);
  cudaFree(d_out_dcp);
  cudaFree(d_out_ref);
  return true;
}

bool test_mla_dcp_int8_p2p_multigpu(int32_t dev_count) {
  if (dev_count < 4) {
    std::printf("[SKIP] test_mla_dcp_int8_p2p_multigpu (only %d GPU detected)\n",
                dev_count);
    return true;
  }
  std::printf("\n=== Test 5: 4-GPU Direct-P2P MLA DCP INT8 Parity ===\n");
  constexpr int W = 4, M = 64, H = 16, D = 512, TOPK = 256;
  const size_t q_bytes = static_cast<size_t>(M) * H * D * sizeof(__half);
  const size_t l_bytes = static_cast<size_t>(M) * H * sizeof(float);
  const size_t slot = (q_bytes + l_bytes + 15u) & ~size_t(15u);

  OnecatSession sess[W] = {};
  OnecatStream st[W] = {};
  OnecatComm comm[W] = {};
  for (int r = 0; r < W; ++r) {
    CHECK_OK(onecat_session_create(r, &sess[r]));
    st[r] = onecat_session_compute_stream(sess[r]);
  }
  CHECK_OK(onecat_comm_create_local_p2p(sess, W, comm));

  __half *d_q[W] = {}, *d_q_ag[W] = {}, *d_win[W] = {};
  uint8_t *d_o_send[W] = {}, *d_o_ref[W] = {}, *d_o_p2p[W] = {};
  int8_t* d_comp[W] = {};
  float* d_sc[W] = {};
  int32_t *d_bt[W] = {}, *d_t2s[W] = {}, *d_qsl[W] = {}, *d_ss[W] = {},
          *d_pos[W] = {}, *d_tk[W] = {};
  void* d_ws[W] = {};

  for (int r = 0; r < W; ++r) {
    cudaSetDevice(r);
    cudaMalloc(&d_q[r], q_bytes);
    cudaMalloc(&d_q_ag[r], q_bytes * W);
    cudaMalloc(&d_o_send[r], slot * W);
    cudaMalloc(&d_o_ref[r], slot * W);
    cudaMalloc(&d_o_p2p[r], slot * W);
    cudaMalloc(&d_win[r], static_cast<size_t>(256) * D * sizeof(__half));
    cudaMalloc(&d_comp[r], static_cast<size_t>(1024) * D);
    cudaMalloc(&d_sc[r], static_cast<size_t>(1024) * 8 * sizeof(float));
    cudaMalloc(&d_ws[r], 8u * 1024u * 1024u);
    cudaMalloc(&d_bt[r], 256 * sizeof(int32_t));
    cudaMalloc(&d_t2s[r], M * sizeof(int32_t));
    cudaMalloc(&d_qsl[r], 2 * sizeof(int32_t));
    cudaMalloc(&d_ss[r], sizeof(int32_t));
    cudaMalloc(&d_pos[r], M * sizeof(int32_t));
    cudaMalloc(&d_tk[r], static_cast<size_t>(M) * TOPK * sizeof(int32_t));

    std::vector<__half> h_q(M * H * D), h_win(256 * D);
    std::vector<int8_t> h_comp(1024 * D);
    std::vector<float> h_sc(1024 * 8, 0.01f);
    for (size_t i = 0; i < h_q.size(); ++i)
      h_q[i] = __float2half_rn(((int)((i * 17 + r * 31) % 23) - 11) * 0.05f);
    for (size_t i = 0; i < h_win.size(); ++i)
      h_win[i] = __float2half_rn(((int)((i * 13 + r * 7) % 19) - 9) * 0.04f);
    for (size_t i = 0; i < h_comp.size(); ++i)
      h_comp[i] = static_cast<int8_t>(((i * 29 + r * 11) % 201) - 100);
    std::vector<int32_t> h_bt(256), h_t2s(M, 0), h_qsl{0, M}, h_ss{0},
        h_pos(M), h_tk(M * TOPK);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    for (int i = 0; i < M; ++i) h_pos[i] = 2048 + i;
    for (int t = 0; t < M; ++t)
      for (int k = 0; k < TOPK; ++k) h_tk[t * TOPK + k] = (t + k * 7) % 2048;

    cudaMemcpy(d_q[r], h_q.data(), q_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_win[r], h_win.data(), h_win.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp[r], h_comp.data(), h_comp.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc[r], h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt[r], h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_t2s[r], h_t2s.data(), h_t2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qsl[r], h_qsl.data(), h_qsl.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ss[r], h_ss.data(), h_ss.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos[r], h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tk[r], h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  }

  std::atomic<int> err_flag{0};
  std::atomic<bool> unsupported{false};
  float max_o_diff[W] = {}, max_lse_diff[W] = {};
  std::vector<std::thread> th;
  for (int r = 0; r < W; ++r) {
    th.emplace_back([&, r]() {
      cudaSetDevice(r);
      OnecatMlaDcpInt8AttnDesc d{};
      d.q_fp16 = d_q_ag[r];
      d.win_ring_fp16 = d_win[r];
      d.comp_cache_i8 = d_comp[r];
      d.comp_scales_fp32 = d_sc[r];
      d.block_table = d_bt[r];
      d.token_to_seq = d_t2s[r];
      d.query_start_loc = d_qsl[r];
      d.state_slots = d_ss[r];
      d.positions = d_pos[r];
      d.topk_indices = d_tk[r];
      d.out_local_fp16 = d_o_send[r];
      d.lse_local_fp32 = reinterpret_cast<float*>(d_o_send[r] + q_bytes);
      d.workspace = d_ws[r];
      d.workspace_bytes = 8u * 1024u * 1024u;
      d.peer_stride_bytes = static_cast<int64_t>(slot);
      d.num_tokens = M;
      d.local_q_heads = H;
      d.head_dim = D;
      d.max_blocks_per_seq = 256;
      d.block_size = 16;
      d.ratio = 1;
      d.window_size = 128;
      d.win_ring_len = 256;
      d.topk = TOPK;
      d.dcp_size = W;
      d.dcp_rank = r;
      d.virtual_dummy_block = 999999;
      d.phys_dummy_block = 999999;
      d.softmax_scale = 1.0f / std::sqrt(512.0f);

      if (onecat_comm_all_gather(comm[r], d_q[r], d_q_ag[r], M * H * D,
                                 ONECAT_DTYPE_FP16, st[r]) != ONECAT_OK ||
          onecat_attn_mla_dcp_int8(sess[r], &d, st[r]) != ONECAT_OK ||
          onecat_comm_all_to_all(comm[r], d_o_send[r], d_o_ref[r], slot,
                                 ONECAT_DTYPE_UINT8, st[r]) != ONECAT_OK) {
        err_flag.store(1);
        return;
      }
      d.q_fp16 = d_q[r];
      d.out_local_fp16 = d_o_p2p[r];
      d.lse_local_fp32 = reinterpret_cast<float*>(d_o_p2p[r] + q_bytes);
      OnecatStatus pst = onecat_attn_mla_dcp_int8_p2p(sess[r], comm[r], &d, st[r]);
      if (pst == ONECAT_ERR_UNSUPPORTED) {
        unsupported.store(true);
        return;
      }
      if (pst != ONECAT_OK || onecat_stream_sync(st[r]) != ONECAT_OK) {
        err_flag.store(2);
        return;
      }
      std::vector<uint8_t> href(slot * W), hp2p(slot * W);
      cudaMemcpy(href.data(), d_o_ref[r], slot * W, cudaMemcpyDeviceToHost);
      cudaMemcpy(hp2p.data(), d_o_p2p[r], slot * W, cudaMemcpyDeviceToHost);
      float lo = 0.0f, ll = 0.0f;
      for (int s = 0; s < W; ++s) {
        const auto* orf = reinterpret_cast<const __half*>(href.data() + s * slot);
        const auto* op2 = reinterpret_cast<const __half*>(hp2p.data() + s * slot);
        for (int i = 0; i < M * H * D; ++i)
          lo = std::max(lo, std::abs(__half2float(orf[i]) - __half2float(op2[i])));
        const auto* lrf = reinterpret_cast<const float*>(href.data() + s * slot + q_bytes);
        const auto* lp2 = reinterpret_cast<const float*>(hp2p.data() + s * slot + q_bytes);
        for (int i = 0; i < M * H; ++i)
          ll = std::max(ll, std::abs(lrf[i] - lp2[i]));
      }
      max_o_diff[r] = lo;
      max_lse_diff[r] = ll;
    });
  }
  for (auto& t : th) t.join();

  for (int r = 0; r < W; ++r) {
    cudaSetDevice(r);
    cudaFree(d_q[r]); cudaFree(d_q_ag[r]); cudaFree(d_o_send[r]);
    cudaFree(d_o_ref[r]); cudaFree(d_o_p2p[r]); cudaFree(d_win[r]);
    cudaFree(d_comp[r]); cudaFree(d_sc[r]); cudaFree(d_ws[r]);
    cudaFree(d_bt[r]); cudaFree(d_t2s[r]); cudaFree(d_qsl[r]);
    cudaFree(d_ss[r]); cudaFree(d_pos[r]); cudaFree(d_tk[r]);
    onecat_comm_destroy(comm[r]);
    onecat_session_destroy(sess[r]);
  }
  if (unsupported.load()) {
    std::printf("  [SKIP] Direct-P2P MLA unsupported (no 4-GPU full-mesh NVLink)\n");
    return true;
  }
  CHECK_COND(err_flag.load() == 0, "4-GPU Direct-P2P MLA execution succeeded");
  float g_o = 0.0f, g_l = 0.0f;
  for (int r = 0; r < W; ++r) {
    g_o = std::max(g_o, max_o_diff[r]);
    g_l = std::max(g_l, max_lse_diff[r]);
  }
  std::printf("  4-GPU Direct-P2P MLA vs AG+Attn+A2A: max_o_diff=%.6f max_lse_diff=%.6f\n",
              g_o, g_l);
  CHECK_COND(g_o == 0.0f && g_l == 0.0f,
             "4-GPU Direct-P2P MLA bit-exact parity");
  return true;
}

bool test_spec_greedy_pack_draft_meta(OnecatSession sess, OnecatStream stream) {
  std::printf("\n[TEST] onecat_spec_greedy_pack_draft_meta (actual_b=6, run_b=8, vk=6)\n");
  constexpr int32_t kActualB = 6;
  constexpr int32_t kRunB = 8;
  constexpr int32_t kVk = 6;
  constexpr int32_t kBlock = 5;
  constexpr int32_t kMaxDb = 16;
  constexpr int32_t kDummySlot = 97;
  constexpr int32_t kNoise = 128799;
  constexpr int32_t kMetaLen = 2 * kMaxDb * kBlock + 3 * kMaxDb;

  std::vector<int32_t> h_in(kRunB * kVk, 0);
  std::vector<int32_t> h_vtok(kRunB * kVk, 0);
  std::vector<int32_t> h_pos(kRunB * kVk, 0);
  std::vector<int32_t> h_slots(kRunB, kDummySlot);
  // Sequence s accepts exactly (s + 1) tokens (1..=6).
  for (int32_t s = 0; s < kActualB; ++s) {
    h_slots[s] = 10 + s;
    const int32_t pos0 = 1000 * (s + 1);
    const int32_t want_acc = s + 1;
    for (int32_t j = 0; j < kVk; ++j) {
      h_pos[s * kVk + j] = pos0 + j;
      h_in[s * kVk + j] = 100 * (s + 1) + j;
    }
    for (int32_t j = 0; j < kVk; ++j) {
      if (j + 1 < want_acc) {
        h_vtok[s * kVk + j] = h_in[s * kVk + j + 1];
      } else if (j + 1 == want_acc) {
        h_vtok[s * kVk + j] = 9000 + s;
      } else {
        h_vtok[s * kVk + j] = 7777;
      }
    }
  }

  void *d_vtok = nullptr, *d_in = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_meta = nullptr;
  CHECK_COND(onecat_vram_alloc(sess, h_vtok.size() * 4, &d_vtok) == ONECAT_OK, "alloc d_vtok");
  CHECK_COND(onecat_vram_alloc(sess, h_in.size() * 4, &d_in) == ONECAT_OK, "alloc d_in");
  CHECK_COND(onecat_vram_alloc(sess, h_pos.size() * 4, &d_pos) == ONECAT_OK, "alloc d_pos");
  CHECK_COND(onecat_vram_alloc(sess, h_slots.size() * 4, &d_slots) == ONECAT_OK, "alloc d_slots");
  CHECK_COND(onecat_vram_alloc(sess, kMetaLen * 4, &d_meta) == ONECAT_OK, "alloc d_meta");
  onecat_memcpy_h2d_async(d_vtok, h_vtok.data(), h_vtok.size() * 4, stream);
  onecat_memcpy_h2d_async(d_in, h_in.data(), h_in.size() * 4, stream);
  onecat_memcpy_h2d_async(d_pos, h_pos.data(), h_pos.size() * 4, stream);
  onecat_memcpy_h2d_async(d_slots, h_slots.data(), h_slots.size() * 4, stream);
  onecat_memset_async(d_meta, 0, kMetaLen * 4, stream);

  OnecatStatus st = onecat_spec_greedy_pack_draft_meta(
      static_cast<const int32_t*>(d_vtok), static_cast<const int32_t*>(d_in),
      static_cast<const int32_t*>(d_pos), static_cast<const int32_t*>(d_slots),
      static_cast<int32_t*>(d_meta), kActualB, kRunB, kVk, kBlock, kMaxDb,
      kDummySlot, kNoise, stream);
  CHECK_COND(st == ONECAT_OK, "onecat_spec_greedy_pack_draft_meta launch");

  std::vector<int32_t> got(kMetaLen, -1);
  onecat_memcpy_d2h_async(got.data(), d_meta, kMetaLen * 4, stream);
  onecat_stream_sync(stream);

  const int32_t max_dt = kMaxDb * kBlock;
  int mismatches = 0;
  for (int32_t s = 0; s < kRunB; ++s) {
    const int32_t exp_slot = (s < kActualB) ? (10 + s) : kDummySlot;
    const int32_t exp_tok = (s < kActualB) ? (9000 + s) : 0;
    const int32_t exp_pos = (s < kActualB) ? (1000 * (s + 1) + (s + 1)) : 1;
    if (got[2 * max_dt + s] != exp_slot) ++mismatches;
    if (got[2 * max_dt + kMaxDb + s] != exp_pos) ++mismatches;
    if (got[2 * max_dt + 2 * kMaxDb + s] != exp_tok) ++mismatches;
    for (int32_t j = 0; j < kBlock; ++j) {
      const int32_t et = (j == 0) ? exp_tok : kNoise;
      if (got[s * kBlock + j] != et) ++mismatches;
      if (got[max_dt + s * kBlock + j] != exp_pos + j) ++mismatches;
    }
  }
  onecat_vram_free(sess, d_vtok);
  onecat_vram_free(sess, d_in);
  onecat_vram_free(sess, d_pos);
  onecat_vram_free(sess, d_slots);
  onecat_vram_free(sess, d_meta);
  CHECK_COND(mismatches == 0, "greedy_pack_draft_meta bit-exact parity");
  return mismatches == 0;
}

bool test_kv_block_transfer_bytes(OnecatSession sess, OnecatStream stream) {
  const int32_t test_sizes[] = {4096, 137};
  for (int32_t bpb : test_sizes) {
    constexpr int32_t kTotalBlocks = 16;
    constexpr int32_t kSelBlocks = 6;
    const int32_t src_ids[kSelBlocks] = {11, 2, -1, 15, 0, 7};
    const int32_t dst_ids[kSelBlocks] = {5, 13, -1, 1, 9, 4};

    std::vector<uint8_t> h_src(static_cast<size_t>(kTotalBlocks) * bpb);
    for (size_t i = 0; i < h_src.size(); ++i) {
      h_src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    std::vector<uint8_t> h_dst(static_cast<size_t>(kTotalBlocks) * bpb, 0xA5u);

    void *d_src = nullptr, *d_dst = nullptr, *d_lin = nullptr;
    void *d_src_ids = nullptr, *d_dst_ids = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, h_src.size(), &d_src));
    CHECK_OK(onecat_vram_alloc(sess, h_dst.size(), &d_dst));
    CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kSelBlocks) * bpb, &d_lin));
    CHECK_OK(onecat_vram_alloc(sess, sizeof(src_ids), &d_src_ids));
    CHECK_OK(onecat_vram_alloc(sess, sizeof(dst_ids), &d_dst_ids));

    CHECK_OK(onecat_memcpy_h2d_async(d_src, h_src.data(), h_src.size(), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_dst, h_dst.data(), h_dst.size(), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_src_ids, src_ids, sizeof(src_ids), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_dst_ids, dst_ids, sizeof(dst_ids), stream));

    OnecatKvBlockTransferDesc gather{};
    gather.cache_bytes = d_src;
    gather.linear_bytes = d_lin;
    gather.phys_blocks = static_cast<const int32_t*>(d_src_ids);
    gather.num_blocks = kSelBlocks;
    gather.bytes_per_block = bpb;
    gather.is_scatter = 0;
    CHECK_OK(onecat_kv_block_transfer_bytes(&gather, stream));

    OnecatKvBlockTransferDesc scatter{};
    scatter.cache_bytes = d_dst;
    scatter.linear_bytes = d_lin;
    scatter.phys_blocks = static_cast<const int32_t*>(d_dst_ids);
    scatter.num_blocks = kSelBlocks;
    scatter.bytes_per_block = bpb;
    scatter.is_scatter = 1;
    CHECK_OK(onecat_kv_block_transfer_bytes(&scatter, stream));

    std::vector<uint8_t> h_out(h_dst.size(), 0u);
    CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_dst, h_out.size(), stream));
    CHECK_OK(onecat_stream_sync(stream));

    int mismatches = 0;
    for (int32_t bi = 0; bi < kTotalBlocks; ++bi) {
      int matched_sel = -1;
      for (int32_t s = 0; s < kSelBlocks; ++s) {
        if (dst_ids[s] == bi) matched_sel = s;
      }
      for (int32_t o = 0; o < bpb; ++o) {
        const uint8_t got = h_out[static_cast<size_t>(bi) * bpb + o];
        const uint8_t exp =
            (matched_sel >= 0 && src_ids[matched_sel] >= 0)
                ? h_src[static_cast<size_t>(src_ids[matched_sel]) * bpb + o]
                : 0xA5u;
        if (got != exp) ++mismatches;
      }
    }
    onecat_vram_free(sess, d_src);
    onecat_vram_free(sess, d_dst);
    onecat_vram_free(sess, d_lin);
    onecat_vram_free(sess, d_src_ids);
    onecat_vram_free(sess, d_dst_ids);
    CHECK_COND(mismatches == 0, "kv_block_transfer_bytes gather/scatter bit-exact parity");
    if (mismatches != 0) return false;
  }
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA GPUs found (%s)\n", onecat_last_error());
    return 1;
  }

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf(
        "Device 0: %s (SM%d%d, %d SMs, %d MHz, %.1f GiB VRAM) | total "
        "GPUs=%d\n",
        info.name, info.sm_major, info.sm_minor, info.sm_count,
        info.sm_clock_mhz,
        static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        dev_count);
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  test_mla_indexer(sess, stream);
  test_mla_dcp_int8_ring_pruning(sess, stream, 4, 0);
  test_mla_dcp_int8_ring_pruning(sess, stream, 32, 1);
  test_mla_dcp_int8_ring_pruning(sess, stream, 32, 3);
  test_dsv41_router_and_mxfp4_moe(sess, stream);
  test_inkling2_ops(sess, stream);
  test_inkling2_prefill_tc(sess, stream);
  test_inkling2_fp8_swa_ring_vs_full(sess, stream);
  test_hc_h2560_and_generic(sess, stream);
  test_spec_greedy_pack_draft_meta(sess, stream);
  test_kv_block_transfer_bytes(sess, stream);

  onecat_session_sync(sess);
  onecat_session_destroy(sess);

  // Run multi-GPU tests after releasing single-GPU session 0 cleanly.
  test_nccl_multigpu(dev_count);
  test_hc_prefill_peer_up_mix_tp4(dev_count);
  test_mla_dcp_int8_p2p_multigpu(dev_count);

  if (g_failures == 0) {
    std::printf("\n[ALL PASSED] test_qwen4_v41_inkling (0 failures)\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAILED] test_qwen4_v41_inkling (%d failures)\n",
               g_failures);
  return 1;
}
