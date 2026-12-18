// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Standalone SM70 CTest:
//   - onecat_layernorm_fp16 (Vec8Reg, Half2Reg, GenericTwoPass, in-place)
//   - onecat_dsa_indexer_prep_int8 (DCP=1/4, LayerNorm + per-64 INT8 + weights)
//   - onecat_attn_mla_index_score_int8_dcp native idx_heads==4 (Mode A/B,
//     flat & AG layouts, EmitBlkMax) + idx_heads==8/32 regression check
//   - onecat_dcp_mqa_kv_write (FP16 / UE8M0 FP8 E4M3 / INT8, strided QKV)
//   - Full end-to-end DSA pipeline round-trip vs exact CPU FP64 reference:
//       layernorm -> dsa_indexer_prep_int8 -> mla_index_score_int8_dcp (H=4) ->
//       mla_index_topk_{local,merge} -> dcp_mqa_kv_write ->
//       dcp_token_sparse_mqa -> dcp_lse_combine
//   - V100 microbenchmark latency at 128K, M=4, top_k=2048, DCP=4.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 / CUDA.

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
#include <memory>
#include <numeric>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__, \
                   __LINE__, (msg), onecat_last_error());                    \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (last_error='%s')\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),           \
                   onecat_last_error());                                       \
      ++g_failures;                                                            \
      return false;                                                            \
    }                                                                          \
  } while (0)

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

double cosine_similarity(const std::vector<double>& a,
                         const std::vector<double>& b) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na <= 0.0 || nb <= 0.0) {
    return (na == nb) ? 1.0 : 0.0;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float host_fp8_e4m3fn_to_f32(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  if (e == 15u && m == 7u) return 0.0f;
  double val = 0.0;
  if (e == 0u) {
    val = static_cast<double>(m) * std::ldexp(1.0, -9);
  } else {
    val = (1.0 + static_cast<double>(m) / 8.0) *
          std::ldexp(1.0, static_cast<int>(e) - 7);
  }
  return static_cast<float>(s ? -val : val);
}

uint8_t host_fp32_to_fp8_e4m3fn(float x) {
  if (std::isnan(x)) return 0u;
  uint32_t raw_bits = 0u;
  std::memcpy(&raw_bits, &x, sizeof(raw_bits));
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = std::min(std::fabs(x), 448.0f);
  uint32_t bits = 0u;
  std::memcpy(&bits, &val, sizeof(bits));
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = std::max<int32_t>(8, std::min<int32_t>(126, normal));
  int32_t sub = static_cast<int32_t>(std::nearbyint(val * 512.0f));
  sub = std::max<int32_t>(0, std::min<int32_t>(8, sub));
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

float host_ue8m0_ceil_scale(float amax, float amax_floor) {
  const float a = std::max(amax, amax_floor);
  const float raw = a / 448.0f;
  uint32_t bits = 0u;
  std::memcpy(&bits, &raw, sizeof(bits));
  bits = (bits + 0x7FFFFFu) & 0x7F800000u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

template <typename Fn>
bool bench_us(OnecatSession sess, OnecatStream st, int warm, int iters, Fn&& fn,
              float* out_avg_us) {
  for (int i = 0; i < warm; ++i) {
    CHECK_OK(fn());
  }
  CHECK_OK(onecat_stream_sync(st));
  OnecatEvent ev0 = nullptr;
  OnecatEvent ev1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev0));
  CHECK_OK(onecat_event_create(sess, true, &ev1));
  CHECK_OK(onecat_event_record(ev0, st));
  for (int i = 0; i < iters; ++i) {
    CHECK_OK(fn());
  }
  CHECK_OK(onecat_event_record(ev1, st));
  CHECK_OK(onecat_event_sync(ev1));
  float total_us = 0.0f;
  CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &total_us));
  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  *out_avg_us = total_us / static_cast<float>(iters);
  return true;
}

// ============================================================================
// Test 1: onecat_layernorm_fp16 (Vec8Reg, Half2Reg, GenericTwoPass, in-place)
// ============================================================================

bool test_layernorm_fp16(OnecatSession sess, OnecatStream st) {
  std::printf("[RUN ] Test 1: onecat_layernorm_fp16 (FP64 parity + in-place)\n");
  std::mt19937 rng(20261201);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  struct Case {
    const char* name;
    int32_t m;
    int32_t h;
    bool has_bias;
    bool inplace;
    float mean_offset;
  };
  const Case cases[] = {
      {"M8_H3072_bias_oop", 8, 3072, true, false, 0.0f},
      {"M8_H3072_nobias_oop", 8, 3072, false, false, 0.0f},
      {"M8_H3072_bias_inplace", 8, 3072, true, true, 0.0f},
      {"M17_H128_bias_oop", 17, 128, true, false, 0.0f},
      {"M4_H4096_bias_oop", 4, 4096, true, false, 0.0f},
      {"M5_H3074_h2reg_inplace", 5, 3074, true, true, 0.0f},
      {"M3_H5120_generic_inplace", 3, 5120, true, true, 0.0f},
      {"M4_H131_odd_generic", 4, 131, true, false, 0.0f},
      {"M4_H3072_offset100", 4, 3072, true, false, 100.0f},
  };

  constexpr float kEps = 1e-6f;
  for (const auto& tc : cases) {
    std::vector<__half> h_in(static_cast<size_t>(tc.m) * tc.h);
    std::vector<__half> h_w(tc.h);
    std::vector<__half> h_b(tc.h);
    for (auto& v : h_in) v = __float2half_rn(tc.mean_offset + dist(rng));
    for (auto& v : h_w) v = __float2half_rn(0.5f + 0.5f * dist(rng));
    for (auto& v : h_b) v = __float2half_rn(0.25f * dist(rng));

    DevBuf<__half> d_in(sess, h_in.size());
    DevBuf<__half> d_w(sess, h_w.size());
    DevBuf<__half> d_b(sess, h_b.size());
    DevBuf<__half> d_out(sess, tc.inplace ? 1u : h_in.size());
    CHECK_TRUE(d_in.upload(h_in, st) && d_w.upload(h_w, st) &&
                   d_b.upload(h_b, st),
               "upload layernorm inputs");

    OnecatLayerNormDesc desc{};
    desc.input = d_in.ptr;
    desc.weight = d_w.ptr;
    desc.bias = tc.has_bias ? d_b.ptr : nullptr;
    desc.output = tc.inplace ? d_in.ptr : d_out.ptr;
    desc.num_tokens = tc.m;
    desc.hidden_size = tc.h;
    desc.eps = kEps;
    CHECK_OK(onecat_layernorm_fp16(&desc, st));

    std::vector<__half> h_got;
    CHECK_TRUE((tc.inplace ? d_in : d_out).download(h_got, st),
               "download layernorm output");

    std::vector<double> ref_all;
    std::vector<double> got_all;
    ref_all.reserve(h_in.size());
    got_all.reserve(h_in.size());
    double max_abs = 0.0;
    int32_t nans = 0;

    for (int32_t t = 0; t < tc.m; ++t) {
      double sum = 0.0;
      for (int32_t d = 0; d < tc.h; ++d) {
        sum += static_cast<double>(
            __half2float(h_in[static_cast<size_t>(t) * tc.h + d]));
      }
      const double mean = sum / static_cast<double>(tc.h);
      double var = 0.0;
      for (int32_t d = 0; d < tc.h; ++d) {
        const double diff =
            static_cast<double>(
                __half2float(h_in[static_cast<size_t>(t) * tc.h + d])) -
            mean;
        var += diff * diff;
      }
      const double rstd =
          1.0 / std::sqrt(var / static_cast<double>(tc.h) + double(kEps));
      for (int32_t d = 0; d < tc.h; ++d) {
        const size_t idx = static_cast<size_t>(t) * tc.h + d;
        const double x = static_cast<double>(__half2float(h_in[idx]));
        const double w = static_cast<double>(__half2float(h_w[d]));
        const double b =
            tc.has_bias ? static_cast<double>(__half2float(h_b[d])) : 0.0;
        const double ref = (x - mean) * rstd * w + b;
        const float gv = __half2float(h_got[idx]);
        if (!std::isfinite(gv)) ++nans;
        ref_all.push_back(ref);
        got_all.push_back(static_cast<double>(gv));
        max_abs = std::max(max_abs, std::abs(double(gv) - ref));
      }
    }
    const double cos = cosine_similarity(got_all, ref_all);
    std::printf("       %-26s max_abs=%.3e cos=%.7f nans=%d\n", tc.name,
                max_abs, cos, nans);
    CHECK_TRUE(nans == 0, "layernorm produced NaN/Inf");
    CHECK_TRUE(max_abs < 3.0e-3, "layernorm max_abs < 3e-3");
    CHECK_TRUE(cos > 0.99999, "layernorm cosine > 0.99999");
  }

  // Edge / negative checks
  OnecatLayerNormDesc empty_d{};
  empty_d.num_tokens = 0;
  CHECK_OK(onecat_layernorm_fp16(&empty_d, st));
  CHECK_TRUE(onecat_layernorm_fp16(nullptr, st) == ONECAT_ERR_INVALID_ARG,
             "null desc must fail closed");
  return true;
}

// ============================================================================
// Test 2: onecat_dsa_indexer_prep_int8 (DCP=1 & DCP=4, dummy block, bias/null)
// ============================================================================

bool test_dsa_indexer_prep_int8(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] Test 2: onecat_dsa_indexer_prep_int8 (DCP=1/4, FP64 parity)\n");
  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  struct Case {
    const char* name;
    int32_t dcp;
    int32_t bs;
    int32_t idx_heads;
    bool has_bias;
    bool has_weights;
  };
  const Case cases[] = {
      {"dcp1_bs16_h4_bias_w", 1, 16, 4, true, true},
      {"dcp4_bs16_h4_bias_w", 4, 16, 4, true, true},
      {"dcp4_bs64_h4_nobias_now", 4, 64, 4, false, false},
  };

  constexpr int32_t kDim = 128;
  constexpr float kEps = 1e-6f;
  for (const auto& tc : cases) {
    const int32_t num_seqs = 2;
    const int32_t seq_lens[2] = {tc.bs * 5 + 7, tc.bs * 3 + 3};
    const int32_t max_blks = (seq_lens[0] + tc.bs - 1) / tc.bs;
    const int32_t total_tok = seq_lens[0] + seq_lens[1] + 1;  // +1 dummy token

    int32_t total_vblks = 0;
    for (int32_t s = 0; s < num_seqs; ++s) {
      total_vblks += (seq_lens[s] + tc.bs - 1) / tc.bs;
    }
    const int32_t usable_vblks = std::max(total_vblks + 2, tc.dcp * 2);
    const int32_t v_dummy = usable_vblks;
    const int32_t phys_usable = (usable_vblks + tc.dcp - 1) / tc.dcp;
    const int32_t p_dummy = phys_usable;
    const int32_t phys_total = p_dummy + 1;

    std::vector<int32_t> perm(usable_vblks);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * (max_blks + 1),
                              -1);
    int32_t cursor = 0;
    for (int32_t s = 0; s < num_seqs; ++s) {
      const int32_t nb = (seq_lens[s] + tc.bs - 1) / tc.bs;
      for (int32_t lb = 0; lb < nb; ++lb) {
        h_bt[static_cast<size_t>(s) * (max_blks + 1) + lb] = perm[cursor++];
      }
      // Put virtual dummy block in slot `max_blks` for seq 0.
      if (s == 0) {
        h_bt[static_cast<size_t>(s) * (max_blks + 1) + max_blks] = v_dummy;
      }
    }

    std::vector<int32_t> h_t2s(total_tok);
    std::vector<int32_t> h_pos(total_tok);
    int32_t tcur = 0;
    for (int32_t s = 0; s < num_seqs; ++s) {
      for (int32_t p = 0; p < seq_lens[s]; ++p) {
        h_t2s[tcur] = s;
        h_pos[tcur] = p;
        ++tcur;
      }
    }
    // Final token targets virtual_dummy_block at offset 3 -> phys_dummy_block!
    h_t2s[tcur] = 0;
    h_pos[tcur] = max_blks * tc.bs + 3;

    std::vector<__half> h_kraw(static_cast<size_t>(total_tok) * kDim);
    std::vector<__half> h_kw(kDim), h_kb(kDim);
    std::vector<__half> h_wraw(static_cast<size_t>(total_tok) * tc.idx_heads);
    for (auto& x : h_kraw) x = __float2half_rn(dist(rng));
    for (auto& x : h_kw) x = __float2half_rn(0.8f + 0.3f * dist(rng));
    for (auto& x : h_kb) x = __float2half_rn(0.2f * dist(rng));
    for (auto& x : h_wraw) x = __float2half_rn(dist(rng));

    const float w_scale =
        1.0f / std::sqrt(static_cast<float>(kDim * tc.idx_heads));

    DevBuf<__half> d_kraw(sess, h_kraw.size());
    DevBuf<__half> d_kw(sess, h_kw.size());
    DevBuf<__half> d_kb(sess, h_kb.size());
    DevBuf<__half> d_wraw(sess, h_wraw.size());
    DevBuf<int32_t> d_bt(sess, h_bt.size());
    DevBuf<int32_t> d_t2s(sess, h_t2s.size());
    DevBuf<int32_t> d_pos(sess, h_pos.size());
    CHECK_TRUE(d_kraw.upload(h_kraw, st) && d_kw.upload(h_kw, st) &&
                   d_kb.upload(h_kb, st) && d_wraw.upload(h_wraw, st) &&
                   d_bt.upload(h_bt, st) && d_t2s.upload(h_t2s, st) &&
                   d_pos.upload(h_pos, st),
               "upload indexer prep inputs");

    // Precompute CPU FP64 reference per token.
    std::vector<double> ref_normed(static_cast<size_t>(total_tok) * kDim);
    std::vector<float> ref_sc(static_cast<size_t>(total_tok) * 2);
    for (int32_t t = 0; t < total_tok; ++t) {
      double sum = 0.0;
      for (int32_t d = 0; d < kDim; ++d) {
        sum += static_cast<double>(
            __half2float(h_kraw[static_cast<size_t>(t) * kDim + d]));
      }
      const double mean = sum / double(kDim);
      double var = 0.0;
      for (int32_t d = 0; d < kDim; ++d) {
        const double diff =
            static_cast<double>(
                __half2float(h_kraw[static_cast<size_t>(t) * kDim + d])) -
            mean;
        var += diff * diff;
      }
      const double rstd = 1.0 / std::sqrt(var / double(kDim) + double(kEps));
      for (int32_t d = 0; d < kDim; ++d) {
        const double x = static_cast<double>(
            __half2float(h_kraw[static_cast<size_t>(t) * kDim + d]));
        const double w = static_cast<double>(__half2float(h_kw[d]));
        const double b =
            tc.has_bias ? static_cast<double>(__half2float(h_kb[d])) : 0.0;
        const __half nh = __float2half_rn(static_cast<float>((x - mean) * rstd * w + b));
        ref_normed[static_cast<size_t>(t) * kDim + d] =
            static_cast<double>(__half2float(nh));
      }
      for (int32_t g = 0; g < 2; ++g) {
        double amax = 0.0;
        for (int32_t i = 0; i < 64; ++i) {
          amax = std::max(
              amax,
              std::abs(ref_normed[static_cast<size_t>(t) * kDim + g * 64 + i]));
        }
        ref_sc[static_cast<size_t>(t) * 2 + g] =
            std::max(static_cast<float>(amax / 127.0), 1e-12f);
      }
    }

    double worst_w_err = 0.0;
    double worst_sc_rel = 0.0;
    double worst_deq_abs = 0.0;
    std::vector<double> all_ref, all_got;
    int32_t sentinel_corrupt = 0;

    for (int32_t dr = 0; dr < tc.dcp; ++dr) {
      const size_t cache_elems = static_cast<size_t>(phys_total) * tc.bs * kDim;
      const size_t sc_elems = static_cast<size_t>(phys_total) * tc.bs * 2;
      std::vector<int8_t> init_i8(cache_elems, static_cast<int8_t>(0x5A));
      std::vector<float> init_sc(sc_elems, -999.0f);

      DevBuf<int8_t> d_ki8(sess, cache_elems);
      DevBuf<float> d_ksc(sess, sc_elems);
      DevBuf<float> d_qw(sess, static_cast<size_t>(total_tok) * tc.idx_heads);
      CHECK_TRUE(d_ki8.upload(init_i8, st) && d_ksc.upload(init_sc, st),
                 "init indexer cache sentinels");

      OnecatDsaIndexerPrepDesc pd{};
      pd.k_raw_fp16 = d_kraw.ptr;
      pd.k_norm_weight_fp16 = d_kw.ptr;
      pd.k_norm_bias_fp16 = tc.has_bias ? d_kb.ptr : nullptr;
      pd.weights_raw_fp16 = tc.has_weights ? d_wraw.ptr : nullptr;
      pd.k_cache_i8 = d_ki8.ptr;
      pd.k_scales_fp32 = d_ksc.ptr;
      pd.q_weights_out_fp32 = tc.has_weights ? d_qw.ptr : nullptr;
      pd.block_table = d_bt.ptr;
      pd.token_to_seq = d_t2s.ptr;
      pd.positions = d_pos.ptr;
      pd.num_tokens = total_tok;
      pd.idx_heads = tc.idx_heads;
      pd.max_blocks_per_seq = max_blks + 1;
      pd.block_size = tc.bs;
      pd.dcp_size = tc.dcp;
      pd.dcp_rank = dr;
      pd.virtual_dummy_block = v_dummy;
      pd.phys_dummy_block = p_dummy;
      pd.norm_eps = kEps;
      pd.weights_scale = w_scale;
      CHECK_OK(onecat_dsa_indexer_prep_int8(&pd, st));

      std::vector<int8_t> h_ki8;
      std::vector<float> h_ksc;
      std::vector<float> h_qw;
      CHECK_TRUE(d_ki8.download(h_ki8, st) && d_ksc.download(h_ksc, st),
                 "dl indexer cache");
      if (tc.has_weights) {
        CHECK_TRUE(d_qw.download(h_qw, st), "dl scaled q_weights");
        for (int32_t t = 0; t < total_tok; ++t) {
          for (int32_t h = 0; h < tc.idx_heads; ++h) {
            const size_t idx = static_cast<size_t>(t) * tc.idx_heads + h;
            const double ref =
                static_cast<double>(__half2float(h_wraw[idx])) * double(w_scale);
            worst_w_err = std::max(worst_w_err, std::abs(double(h_qw[idx]) - ref));
          }
        }
      }

      std::vector<uint8_t> written(static_cast<size_t>(phys_total) * tc.bs, 0u);
      for (int32_t t = 0; t < total_tok; ++t) {
        const int32_t s = h_t2s[t];
        const int32_t pos = h_pos[t];
        const int32_t lb = pos / tc.bs;
        const int32_t off = pos % tc.bs;
        const int32_t vb = h_bt[static_cast<size_t>(s) * (max_blks + 1) + lb];
        int32_t pb = -1;
        if (vb == v_dummy) pb = p_dummy;
        else if (tc.dcp == 1) pb = vb;
        else if ((vb % tc.dcp) == dr) pb = vb / tc.dcp;
        if (pb < 0) continue;

        const size_t row = static_cast<size_t>(pb) * tc.bs + off;
        written[row] = 1u;
        for (int32_t g = 0; g < 2; ++g) {
          const float gsc = h_ksc[row * 2 + g];
          const float rsc = ref_sc[static_cast<size_t>(t) * 2 + g];
          worst_sc_rel = std::max(
              worst_sc_rel,
              std::abs(double(gsc) - double(rsc)) / std::max(double(rsc), 1e-12));
          for (int32_t i = 0; i < 64; ++i) {
            const double gv =
                static_cast<double>(h_ki8[row * kDim + g * 64 + i]) *
                static_cast<double>(gsc);
            const double rv =
                ref_normed[static_cast<size_t>(t) * kDim + g * 64 + i];
            all_got.push_back(gv);
            all_ref.push_back(rv);
            worst_deq_abs = std::max(worst_deq_abs, std::abs(gv - rv));
          }
        }
      }
      for (size_t row = 0; row < written.size(); ++row) {
        if (!written[row]) {
          if (h_ksc[row * 2] != -999.0f || h_ksc[row * 2 + 1] != -999.0f ||
              h_ki8[row * kDim] != static_cast<int8_t>(0x5A)) {
            ++sentinel_corrupt;
          }
        }
      }
    }

    const double cos = cosine_similarity(all_got, all_ref);
    std::printf(
        "       %-26s w_err=%.2e sc_rel=%.2e deq_abs=%.3e cos=%.6f corrupt=%d\n",
        tc.name, worst_w_err, worst_sc_rel, worst_deq_abs, cos,
        sentinel_corrupt);
    CHECK_TRUE(sentinel_corrupt == 0, "non-owned DCP slots were overwritten");
    CHECK_TRUE(worst_w_err < 1e-6, "q_weights scale error < 1e-6");
    CHECK_TRUE(worst_sc_rel < 5e-4, "k_scales relative error < 5e-4");
    CHECK_TRUE(worst_deq_abs < 4e-2, "dequantized K max_abs < 4e-2");
    CHECK_TRUE(cos > 0.9998, "dequantized K cosine > 0.9998");
  }
  return true;
}

// ============================================================================
// Test 3: Native idx_heads == 4 in mla_indexer_v4 (Mode A/B, flat/AG/packed)
//         + idx_heads == 8 / 32 regression check + validation checks
// ============================================================================

bool run_indexer_score_case(OnecatSession sess, OnecatStream st,
                            const char* label, int32_t idx_heads,
                            int32_t num_seqs, int32_t num_rows, int32_t dcp,
                            int32_t q_layout, bool test_mode_b,
                            std::mt19937& rng) {
  constexpr int32_t kDim = 128;
  constexpr int32_t kBs = 16;
  const int32_t seq_len = 384;
  const int32_t blks_per_seq = (seq_len + kBs - 1) / kBs;
  const int32_t total_kv = num_seqs * seq_len;
  const int32_t total_vblks = num_seqs * blks_per_seq;
  const int32_t usable_vblks = std::max(total_vblks, dcp);
  const int32_t v_dummy = usable_vblks;
  const int32_t p_dummy = (usable_vblks + dcp - 1) / dcp;
  const int32_t phys_total = p_dummy + 1;
  const int32_t topk = 64;
  const int32_t cand_blocks = 24;

  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  std::uniform_real_distribution<float> wdist(0.05f, 0.5f);

  std::vector<int32_t> perm(usable_vblks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);

  std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * blks_per_seq, -1);
  std::vector<int32_t> h_kv_t2s(total_kv), h_kv_pos(total_kv);
  int32_t vc = 0, tc = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    for (int32_t lb = 0; lb < blks_per_seq; ++lb) {
      h_bt[static_cast<size_t>(s) * blks_per_seq + lb] = perm[vc++];
    }
    for (int32_t p = 0; p < seq_len; ++p) {
      h_kv_t2s[tc] = s;
      h_kv_pos[tc] = p;
      ++tc;
    }
  }

  std::vector<__half> h_kraw(static_cast<size_t>(total_kv) * kDim);
  std::vector<__half> h_kw(kDim), h_kb(kDim);
  for (auto& x : h_kraw) x = __float2half_rn(dist(rng));
  for (auto& x : h_kw) x = __float2half_rn(1.0f);
  for (auto& x : h_kb) x = __float2half_rn(0.0f);

  // Logical flat Q [num_rows, idx_heads, 128] and W [num_rows, idx_heads].
  std::vector<__half> h_q_flat(static_cast<size_t>(num_rows) * idx_heads * kDim);
  std::vector<float> h_w_flat(static_cast<size_t>(num_rows) * idx_heads);
  for (auto& x : h_q_flat) x = __float2half_rn(dist(rng));
  for (auto& x : h_w_flat) x = wdist(rng);

  // Build layout-specific Q / W buffers matching q_layout (0=flat, 1=AG, 2=packed AG).
  const bool is_ag = (q_layout != 0 && dcp > 1);
  const int32_t local_h = is_ag ? (idx_heads / dcp) : idx_heads;
  std::vector<__half> h_q_dev;
  std::vector<float> h_w_dev;
  if (!is_ag) {
    h_q_dev = h_q_flat;
    h_w_dev = h_w_flat;
  } else if (q_layout == 1) {
    h_q_dev.resize(h_q_flat.size());
    h_w_dev.resize(h_w_flat.size());
    for (int32_t r = 0; r < dcp; ++r) {
      for (int32_t row = 0; row < num_rows; ++row) {
        for (int32_t lh = 0; lh < local_h; ++lh) {
          const int32_t gh = r * local_h + lh;
          const size_t dst_row = (static_cast<size_t>(r) * num_rows + row) * local_h + lh;
          const size_t src_row = static_cast<size_t>(row) * idx_heads + gh;
          h_w_dev[dst_row] = h_w_flat[src_row];
          std::copy_n(h_q_flat.data() + src_row * kDim, kDim,
                      h_q_dev.data() + dst_row * kDim);
        }
      }
    }
  } else {
    // q_layout == 2: packed [dcp, num_rows*local_h*128 halfs | num_rows*local_h floats]
    const size_t rank_halfs =
        static_cast<size_t>(num_rows) * local_h * (kDim + 2);
    h_q_dev.resize(static_cast<size_t>(dcp) * rank_halfs);
    for (int32_t r = 0; r < dcp; ++r) {
      __half* rank_q = h_q_dev.data() + static_cast<size_t>(r) * rank_halfs;
      float* rank_w = reinterpret_cast<float*>(
          rank_q + static_cast<size_t>(num_rows) * local_h * kDim);
      for (int32_t row = 0; row < num_rows; ++row) {
        for (int32_t lh = 0; lh < local_h; ++lh) {
          const int32_t gh = r * local_h + lh;
          const size_t lrow = static_cast<size_t>(row) * local_h + lh;
          const size_t src_row = static_cast<size_t>(row) * idx_heads + gh;
          std::copy_n(h_q_flat.data() + src_row * kDim, kDim,
                      rank_q + lrow * kDim);
          rank_w[lrow] = h_w_flat[src_row];
        }
      }
    }
  }

  std::vector<int32_t> h_q_t2s(num_rows), h_q_pos(num_rows);
  for (int32_t q = 0; q < num_rows; ++q) {
    h_q_t2s[q] = q % num_seqs;
    h_q_pos[q] = seq_len - 1 - (num_rows - 1 - q) * 7;
  }

  DevBuf<__half> d_kraw(sess, h_kraw.size()), d_kw(sess, kDim), d_kb(sess, kDim);
  DevBuf<int32_t> d_bt(sess, h_bt.size()), d_kv_t2s(sess, total_kv),
      d_kv_pos(sess, total_kv);
  DevBuf<__half> d_q(sess, h_q_dev.size());
  DevBuf<float> d_w(sess, h_w_dev.empty() ? 1u : h_w_dev.size());
  DevBuf<int32_t> d_q_t2s(sess, num_rows), d_q_pos(sess, num_rows);
  CHECK_TRUE(d_kraw.upload(h_kraw, st) && d_kw.upload(h_kw, st) &&
                 d_kb.upload(h_kb, st) && d_bt.upload(h_bt, st) &&
                 d_kv_t2s.upload(h_kv_t2s, st) &&
                 d_kv_pos.upload(h_kv_pos, st) && d_q.upload(h_q_dev, st) &&
                 (h_w_dev.empty() || d_w.upload(h_w_dev, st)) &&
                 d_q_t2s.upload(h_q_t2s, st) && d_q_pos.upload(h_q_pos, st),
             "upload indexer test tensors");

  const int32_t score_stride = ((seq_len + 127) / 128) * 128;
  const int32_t mode_b_stride = cand_blocks * 8;
  const int32_t score_buf_stride = std::max(score_stride, mode_b_stride);
  DevBuf<__half> d_scores(sess, static_cast<size_t>(num_rows) * score_buf_stride);
  DevBuf<__half> d_blk_max(sess,
                           static_cast<size_t>(num_rows) * (score_stride / 8));
  DevBuf<int32_t> d_olb(sess, static_cast<size_t>(num_seqs) * blks_per_seq);
  DevBuf<int32_t> d_ocnt(sess, num_seqs);
  DevBuf<uint64_t> d_pairs_tk(sess, static_cast<size_t>(dcp) * num_rows * topk);
  DevBuf<uint64_t> d_pairs_cb(sess,
                              static_cast<size_t>(dcp) * num_rows * cand_blocks);
  DevBuf<int32_t> d_global_tk(sess, static_cast<size_t>(num_rows) * topk);
  DevBuf<int32_t> d_global_cb(sess,
                              static_cast<size_t>(num_rows) * cand_blocks);
  DevBuf<int32_t> d_pruned_tk(sess, static_cast<size_t>(num_rows) * topk);

  // Per-rank sharded INT8 K caches populated via onecat_dsa_indexer_prep_int8.
  std::vector<std::vector<int8_t>> h_ki8_r(dcp);
  std::vector<std::vector<float>> h_ksc_r(dcp);
  std::vector<std::vector<__half>> h_scores_r(dcp);
  std::vector<std::vector<int32_t>> h_olb_r(dcp), h_ocnt_r(dcp);

  const float* w_dev_ptr =
      (is_ag && q_layout == 2) ? reinterpret_cast<const float*>(d_q.ptr)
                               : d_w.ptr;

  // Keep per-rank device caches alive across Mode A and Mode B (RAII).
  std::vector<std::unique_ptr<DevBuf<int8_t>>> d_ki8_list;
  std::vector<std::unique_ptr<DevBuf<float>>> d_ksc_list;
  for (int32_t dr = 0; dr < dcp; ++dr) {
    d_ki8_list.push_back(std::make_unique<DevBuf<int8_t>>(
        sess, static_cast<size_t>(phys_total) * kBs * kDim));
    d_ksc_list.push_back(std::make_unique<DevBuf<float>>(
        sess, static_cast<size_t>(phys_total) * kBs * 2));
    auto* ki8 = d_ki8_list.back().get();
    auto* ksc = d_ksc_list.back().get();
    CHECK_OK(onecat_memset_async(ki8->ptr, 0, ki8->count, st));
    CHECK_OK(onecat_memset_async(ksc->ptr, 0, ksc->count * sizeof(float), st));

    OnecatDsaIndexerPrepDesc pd{};
    pd.k_raw_fp16 = d_kraw.ptr;
    pd.k_norm_weight_fp16 = d_kw.ptr;
    pd.k_norm_bias_fp16 = d_kb.ptr;
    pd.k_cache_i8 = ki8->ptr;
    pd.k_scales_fp32 = ksc->ptr;
    pd.block_table = d_bt.ptr;
    pd.token_to_seq = d_kv_t2s.ptr;
    pd.positions = d_kv_pos.ptr;
    pd.num_tokens = total_kv;
    pd.idx_heads = idx_heads;
    pd.max_blocks_per_seq = blks_per_seq;
    pd.block_size = kBs;
    pd.dcp_size = dcp;
    pd.dcp_rank = dr;
    pd.virtual_dummy_block = v_dummy;
    pd.phys_dummy_block = p_dummy;
    pd.norm_eps = 1e-6f;
    CHECK_OK(onecat_dsa_indexer_prep_int8(&pd, st));
    CHECK_TRUE(ki8->download(h_ki8_r[dr], st) && ksc->download(h_ksc_r[dr], st),
               "dl rank int8 K cache");

    OnecatMlaIndexInt8Desc id{};
    id.q_idx_fp16 = d_q.ptr;
    id.k_idx_cache_i8 = ki8->ptr;
    id.k_idx_scales_fp32 = ksc->ptr;
    id.q_weights_fp32 = w_dev_ptr;
    id.block_table = d_bt.ptr;
    id.token_to_seq = d_q_t2s.ptr;
    id.positions = d_q_pos.ptr;
    id.out_scores_fp16 = d_scores.ptr;
    id.out_blk_max_fp16 = test_mode_b ? d_blk_max.ptr : nullptr;
    id.out_owned_lb = d_olb.ptr;
    id.out_owned_counts = d_ocnt.ptr;
    id.num_seqs = num_seqs;
    id.num_rows = num_rows;
    id.idx_heads = idx_heads;
    id.page_size_comp = kBs;
    id.max_blocks_per_seq = blks_per_seq;
    id.max_owned_blocks = blks_per_seq;
    id.ratio = 1;
    id.max_comp_len = seq_len;
    id.score_stride = score_stride;
    id.dcp_size = dcp;
    id.dcp_rank = dr;
    id.virtual_dummy_block = v_dummy;
    id.phys_dummy_block = p_dummy;
    id.q_is_ag_layout = q_layout;
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &id, st));
    CHECK_TRUE(d_scores.download(h_scores_r[dr], st) &&
                   d_olb.download(h_olb_r[dr], st) &&
                   d_ocnt.download(h_ocnt_r[dr], st),
               "dl Mode A scores");

    OnecatMlaTopkLocalDesc tld{};
    tld.scores_fp16 = d_scores.ptr;
    tld.token_to_seq = d_q_t2s.ptr;
    tld.positions = d_q_pos.ptr;
    tld.owned_lb = d_olb.ptr;
    tld.owned_counts = d_ocnt.ptr;
    tld.out_topk_i32 = (dcp == 1) ? d_global_tk.ptr : nullptr;
    tld.out_pairs_u64 =
        d_pairs_tk.ptr + static_cast<size_t>(dr) * num_rows * topk;
    tld.num_rows = num_rows;
    tld.score_stride = score_stride;
    tld.max_owned_blocks = blks_per_seq;
    tld.page_size_comp = kBs;
    tld.ratio = 1;
    tld.elem_group_size = 1;
    tld.topk = topk;
    CHECK_OK(onecat_attn_mla_index_topk_local(&tld, st));

    if (test_mode_b) {
      OnecatMlaTopkLocalDesc cbd = tld;
      cbd.scores_fp16 = d_blk_max.ptr;
      cbd.out_topk_i32 = (dcp == 1) ? d_global_cb.ptr : nullptr;
      cbd.out_pairs_u64 =
          d_pairs_cb.ptr + static_cast<size_t>(dr) * num_rows * cand_blocks;
      cbd.score_stride = score_stride / 8;
      cbd.elem_group_size = 8;
      cbd.topk = cand_blocks;
      CHECK_OK(onecat_attn_mla_index_topk_local(&cbd, st));
    }
  }

  if (dcp > 1) {
    OnecatMlaTopkMergeDesc md{};
    md.gathered_pairs_u64 = d_pairs_tk.ptr;
    md.out_topk_i32 = d_global_tk.ptr;
    md.num_rows = num_rows;
    md.dcp_size = dcp;
    md.topk = topk;
    md.sort_ascending = 1;
    CHECK_OK(onecat_attn_mla_index_topk_merge(&md, st));
    if (test_mode_b) {
      OnecatMlaTopkMergeDesc mcb = md;
      mcb.gathered_pairs_u64 = d_pairs_cb.ptr;
      mcb.out_topk_i32 = d_global_cb.ptr;
      mcb.topk = cand_blocks;
      CHECK_OK(onecat_attn_mla_index_topk_merge(&mcb, st));
    }
  }

  // Optional Mode B pruned scorer + Top-K verify.
  std::vector<int32_t> h_global_cb;
  std::vector<std::vector<__half>> h_modeb_scores(dcp);
  if (test_mode_b) {
    CHECK_TRUE(d_global_cb.download(h_global_cb, st), "dl cand_blocks");
    for (int32_t dr = 0; dr < dcp; ++dr) {
      OnecatMlaIndexInt8Desc bd{};
      bd.q_idx_fp16 = d_q.ptr;
      bd.k_idx_cache_i8 = d_ki8_list[dr]->ptr;
      bd.k_idx_scales_fp32 = d_ksc_list[dr]->ptr;
      bd.q_weights_fp32 = w_dev_ptr;
      bd.block_table = d_bt.ptr;
      bd.token_to_seq = d_q_t2s.ptr;
      bd.positions = d_q_pos.ptr;
      bd.cand_blocks = d_global_cb.ptr;
      bd.out_scores_fp16 = d_scores.ptr;
      bd.num_seqs = num_seqs;
      bd.num_rows = num_rows;
      bd.idx_heads = idx_heads;
      bd.page_size_comp = kBs;
      bd.max_blocks_per_seq = blks_per_seq;
      bd.ratio = 1;
      bd.score_stride = mode_b_stride;
      bd.num_cand_blocks = cand_blocks;
      bd.dcp_size = dcp;
      bd.dcp_rank = dr;
      bd.virtual_dummy_block = v_dummy;
      bd.phys_dummy_block = p_dummy;
      bd.q_is_ag_layout = q_layout;
      CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &bd, st));
      CHECK_TRUE(d_scores.download(h_modeb_scores[dr], st), "dl Mode B scores");

      OnecatMlaTopkLocalDesc btl{};
      btl.scores_fp16 = d_scores.ptr;
      btl.token_to_seq = d_q_t2s.ptr;
      btl.positions = d_q_pos.ptr;
      btl.cand_blocks = d_global_cb.ptr;
      btl.out_topk_i32 = (dcp == 1) ? d_pruned_tk.ptr : nullptr;
      btl.out_pairs_u64 =
          d_pairs_tk.ptr + static_cast<size_t>(dr) * num_rows * topk;
      btl.num_rows = num_rows;
      btl.score_stride = mode_b_stride;
      btl.page_size_comp = kBs;
      btl.ratio = 1;
      btl.elem_group_size = 1;
      btl.num_cand_blocks = cand_blocks;
      btl.topk = topk;
      CHECK_OK(onecat_attn_mla_index_topk_local(&btl, st));
    }
    if (dcp > 1) {
      OnecatMlaTopkMergeDesc md{};
      md.gathered_pairs_u64 = d_pairs_tk.ptr;
      md.out_topk_i32 = d_pruned_tk.ptr;
      md.num_rows = num_rows;
      md.dcp_size = dcp;
      md.topk = topk;
      md.sort_ascending = 1;
      CHECK_OK(onecat_attn_mla_index_topk_merge(&md, st));
    }
  }

  std::vector<int32_t> h_global_tk, h_pruned_tk;
  CHECK_TRUE(d_global_tk.download(h_global_tk, st), "dl Mode A global topk");
  if (test_mode_b) {
    CHECK_TRUE(d_pruned_tk.download(h_pruned_tk, st), "dl Mode B pruned topk");
  }

  // CPU FP64 exact reference over the dequantized INT8 K caches.
  auto cpu_score = [&](int32_t q, int32_t seq, int32_t gcol) -> double {
    const int32_t lb = gcol / kBs;
    const int32_t off = gcol % kBs;
    const int32_t vb = h_bt[static_cast<size_t>(seq) * blks_per_seq + lb];
    const int32_t dr = (dcp == 1) ? 0 : (vb % dcp);
    const int32_t pb = (dcp == 1) ? vb : (vb / dcp);
    const size_t krow = static_cast<size_t>(pb) * kBs + off;
    double tot = 0.0;
    for (int32_t h = 0; h < idx_heads; ++h) {
      double dot = 0.0;
      const size_t qbase =
          (static_cast<size_t>(q) * idx_heads + h) * kDim;
      for (int32_t d = 0; d < kDim; ++d) {
        const double qv = static_cast<double>(__half2float(h_q_flat[qbase + d]));
        const double kv =
            static_cast<double>(h_ki8_r[dr][krow * kDim + d]) *
            static_cast<double>(h_ksc_r[dr][krow * 2 + (d >> 6)]);
        dot += qv * kv;
      }
      tot += std::max(dot, 0.0) *
             static_cast<double>(h_w_flat[static_cast<size_t>(q) * idx_heads + h]);
    }
    return tot;
  };

  std::vector<double> got_a, ref_a, got_b, ref_b;
  double max_abs_a = 0.0;
  double max_abs_b = 0.0;
  int32_t causal_violations = 0;
  int32_t topk_overlap_sum = 0;
  int32_t topk_total = 0;

  for (int32_t q = 0; q < num_rows; ++q) {
    const int32_t seq = h_q_t2s[q];
    const int32_t vis = h_q_pos[q] + 1;
    for (int32_t dr = 0; dr < dcp; ++dr) {
      const int32_t ocnt = h_ocnt_r[dr][seq];
      const int32_t total_local = std::min(ocnt * kBs, score_stride);
      for (int32_t lc = 0; lc < total_local; ++lc) {
        const int32_t lb =
            h_olb_r[dr][static_cast<size_t>(seq) * blks_per_seq + (lc / kBs)];
        const int32_t gcol = lb * kBs + (lc % kBs);
        const float gs = __half2float(
            h_scores_r[dr][static_cast<size_t>(q) * score_stride + lc]);
        if (gcol < vis) {
          const double rs = cpu_score(q, seq, gcol);
          got_a.push_back(static_cast<double>(gs));
          ref_a.push_back(rs);
          max_abs_a = std::max(max_abs_a, std::abs(double(gs) - rs));
        } else {
          if (!(std::isinf(gs) && gs < 0.0f)) ++causal_violations;
        }
      }
    }

    // Compare Mode A Top-K set against CPU FP64 Top-K.
    std::vector<std::pair<double, int32_t>> cpu_all(vis);
    for (int32_t gcol = 0; gcol < vis; ++gcol) {
      cpu_all[gcol] = {cpu_score(q, seq, gcol), gcol};
    }
    std::sort(cpu_all.begin(), cpu_all.end(),
              [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first)
                                            : (a.second < b.second);
              });
    const int32_t k_eff = std::min(topk, vis);
    std::unordered_set<int32_t> ref_set;
    for (int32_t i = 0; i < k_eff; ++i) ref_set.insert(cpu_all[i].second);
    for (int32_t i = 0; i < k_eff; ++i) {
      const int32_t gid = h_global_tk[static_cast<size_t>(q) * topk + i];
      if (ref_set.count(gid)) ++topk_overlap_sum;
    }
    topk_total += k_eff;

    // Verify Mode B score parity and pinned newest block.
    if (test_mode_b) {
      const int32_t last_blk = (vis - 1) >> 3;
      bool pinned = false;
      for (int32_t bi = 0; bi < cand_blocks; ++bi) {
        const int32_t cb = h_global_cb[static_cast<size_t>(q) * cand_blocks + bi];
        if (cb == last_blk) pinned = true;
        if (cb < 0) continue;
        const int32_t lb = (cb * 8) / kBs;
        const int32_t vb = h_bt[static_cast<size_t>(seq) * blks_per_seq + lb];
        const int32_t owner_r = (dcp == 1) ? 0 : (vb % dcp);
        for (int32_t off = 0; off < 8; ++off) {
          const int32_t gcol = cb * 8 + off;
          const float gs = __half2float(
              h_modeb_scores[owner_r][static_cast<size_t>(q) * mode_b_stride +
                                      bi * 8 + off]);
          if (gcol < vis) {
            const double rs = cpu_score(q, seq, gcol);
            got_b.push_back(static_cast<double>(gs));
            ref_b.push_back(rs);
            max_abs_b = std::max(max_abs_b, std::abs(double(gs) - rs));
          } else {
            if (!(std::isinf(gs) && gs < 0.0f)) ++causal_violations;
          }
        }
      }
      CHECK_TRUE(pinned, "EmitBlkMax must pin newest 8-tok block (vis-1)>>3");
    }
  }

  const double cos_a = cosine_similarity(got_a, ref_a);
  const double cos_b = test_mode_b ? cosine_similarity(got_b, ref_b) : 1.0;
  const double recall =
      static_cast<double>(topk_overlap_sum) / std::max(1, topk_total);
  std::printf(
      "       %-28s A(abs=%.3e cos=%.6f) B(abs=%.3e cos=%.6f) topk=%.1f%% "
      "causal_err=%d\n",
      label, max_abs_a, cos_a, max_abs_b, cos_b, recall * 100.0,
      causal_violations);
  CHECK_TRUE(causal_violations == 0, "indexer causal mask violation");
  CHECK_TRUE(max_abs_a < 8e-2 && cos_a > 0.9998,
             "Mode A score parity vs CPU FP64");
  if (test_mode_b) {
    CHECK_TRUE(max_abs_b < 8e-2 && cos_b > 0.9998,
               "Mode B score parity vs CPU FP64");
  }
  CHECK_TRUE(recall >= 0.95, "Top-K overlap vs CPU FP64 >= 95%");
  return true;
}

bool test_mla_indexer_v4_h4_and_regression(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] Test 3: mla_indexer_v4 native idx_heads==4 + H=8/32 regression\n");
  std::mt19937 rng(20261203);

  if (!run_indexer_score_case(sess, st, "H4_M1_dcp1_flat", 4, 1, 1, 1, 0, true,
                              rng))
    return false;
  if (!run_indexer_score_case(sess, st, "H4_M3_dcp1_flat_oddM", 4, 1, 3, 1, 0,
                              true, rng))
    return false;
  if (!run_indexer_score_case(sess, st, "H4_M4_2seq_dcp4_flat", 4, 2, 4, 4, 0,
                              true, rng))
    return false;
  if (!run_indexer_score_case(sess, st, "H4_M4_dcp4_ag1", 4, 1, 4, 4, 1, true,
                              rng))
    return false;
  if (!run_indexer_score_case(sess, st, "H4_M4_dcp4_packed_ag2", 4, 1, 4, 4, 2,
                              true, rng))
    return false;
  // Regression checks on existing idx_heads == 8 and idx_heads == 32.
  if (!run_indexer_score_case(sess, st, "H8_M4_dcp4_ag1_reg", 8, 1, 4, 4, 1,
                              true, rng))
    return false;
  if (!run_indexer_score_case(sess, st, "H32_M4_dcp4_ag1_reg", 32, 1, 4, 4, 1,
                              true, rng))
    return false;

  // Negative validation checks.
  DevBuf<uint8_t> d_tiny(sess, 256);
  OnecatMlaIndexInt8Desc bad{};
  bad.q_idx_fp16 = d_tiny.ptr;
  bad.k_idx_cache_i8 = d_tiny.ptr;
  bad.k_idx_scales_fp32 = reinterpret_cast<const float*>(d_tiny.ptr);
  bad.q_weights_fp32 = reinterpret_cast<const float*>(d_tiny.ptr);
  bad.block_table = reinterpret_cast<const int32_t*>(d_tiny.ptr);
  bad.token_to_seq = reinterpret_cast<const int32_t*>(d_tiny.ptr);
  bad.positions = reinterpret_cast<const int32_t*>(d_tiny.ptr);
  bad.out_scores_fp16 = d_tiny.ptr;
  bad.out_owned_lb = reinterpret_cast<int32_t*>(d_tiny.ptr);
  bad.out_owned_counts = reinterpret_cast<int32_t*>(d_tiny.ptr);
  bad.num_seqs = 1;
  bad.num_rows = 1;
  bad.idx_heads = 6;
  bad.page_size_comp = 16;
  bad.max_blocks_per_seq = 1;
  bad.max_owned_blocks = 1;
  bad.ratio = 1;
  bad.max_comp_len = 16;
  bad.score_stride = 16;
  bad.dcp_size = 1;
  bad.dcp_rank = 0;
  CHECK_TRUE(onecat_attn_mla_index_score_int8_dcp(sess, &bad, st) ==
                 ONECAT_ERR_INVALID_ARG,
             "idx_heads=6 must fail closed");
  bad.idx_heads = 4;
  bad.dcp_size = 8;
  bad.q_is_ag_layout = 1;
  CHECK_TRUE(onecat_attn_mla_index_score_int8_dcp(sess, &bad, st) ==
                 ONECAT_ERR_INVALID_ARG,
             "idx_heads=4 with dcp_size=8 and AG layout must fail closed");
  return true;
}

// ============================================================================
// Test 4: onecat_dcp_mqa_kv_write (FP16 / UE8M0 FP8 / INT8, strided QKV) +
//         Full End-to-End DSA Pipeline Round-Trip across DCP=4 vs CPU FP64
// ============================================================================

bool test_dcp_mqa_kv_write_and_e2e_pipeline(OnecatSession sess,
                                            OnecatStream st) {
  std::printf(
      "[RUN ] Test 4: dcp_mqa_kv_write + full E2E DSA pipeline (DCP=4, "
      "FP16/FP8/INT8)\n");
  std::mt19937 rng(20261204);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

  constexpr int32_t kD = 256;
  constexpr int32_t kIdxD = 128;
  constexpr int32_t kIdxH = 4;
  constexpr int32_t kBs = 16;
  constexpr int32_t kDcp = 4;
  constexpr int32_t kHq = 4;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kSeqLen = 512;
  constexpr int32_t kM = 4;
  constexpr int32_t kTopK = 64;
  constexpr int32_t kHidden = 3072;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kD));

  // Verify generic D=128 fallback and Hkv=2 GQA + all-zero FP8 UE8M0 edge case.
  {
    constexpr int32_t kGenD = 128;
    constexpr int32_t kGenHkv = 2;
    constexpr int32_t kGenTok = 10;
    std::vector<int32_t> h_bt = {0, 1};
    std::vector<int32_t> h_t2s(kGenTok, 0), h_pos(kGenTok);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    std::vector<__half> h_k(kGenTok * kGenHkv * kGenD);
    std::vector<__half> h_v(kGenTok * kGenHkv * kGenD);
    for (auto& x : h_k) x = __float2half_rn(dist(rng));
    for (auto& x : h_v) x = __float2half_rn(dist(rng));
    // Token 0 = exact zeros to verify scale == 0.0f when fp8_amax_floor == 0.0f
    std::fill_n(h_k.begin(), kGenHkv * kGenD, __float2half_rn(0.0f));
    std::fill_n(h_v.begin(), kGenHkv * kGenD, __float2half_rn(0.0f));

    DevBuf<__half> d_k(sess, h_k.size()), d_v(sess, h_v.size());
    DevBuf<uint8_t> d_kc(sess, 2u * kBs * kGenHkv * kGenD);
    DevBuf<uint8_t> d_vc(sess, 2u * kBs * kGenHkv * kGenD);
    DevBuf<float> d_ks(sess, 2u * kBs * kGenHkv);
    DevBuf<float> d_vs(sess, 2u * kBs * kGenHkv);
    DevBuf<int32_t> d_bt(sess, h_bt.size()), d_t2s(sess, kGenTok),
        d_pos(sess, kGenTok);
    CHECK_TRUE(d_k.upload(h_k, st) && d_v.upload(h_v, st) &&
                   d_bt.upload(h_bt, st) && d_t2s.upload(h_t2s, st) &&
                   d_pos.upload(h_pos, st),
               "upload generic kv write test");

    OnecatDcpMqaKvWriteDesc wd{};
    wd.k_src_fp16 = d_k.ptr;
    wd.v_src_fp16 = d_v.ptr;
    wd.k_cache = d_kc.ptr;
    wd.v_cache = d_vc.ptr;
    wd.k_scales = d_ks.ptr;
    wd.v_scales = d_vs.ptr;
    wd.block_table = d_bt.ptr;
    wd.token_to_seq = d_t2s.ptr;
    wd.positions = d_pos.ptr;
    wd.num_tokens = kGenTok;
    wd.num_kv_heads = kGenHkv;
    wd.head_dim = kGenD;
    wd.max_blocks_per_seq = 2;
    wd.block_size = kBs;
    wd.dcp_size = 1;
    wd.dcp_rank = 0;
    wd.kv_codec = ONECAT_KV_FP8_E4M3;
    wd.fp8_amax_floor = 0.0f;
    CHECK_OK(onecat_dcp_mqa_kv_write(&wd, st));

    std::vector<uint8_t> h_kc, h_vc;
    std::vector<float> h_ks, h_vs;
    CHECK_TRUE(d_kc.download(h_kc, st) && d_vc.download(h_vc, st) &&
                   d_ks.download(h_ks, st) && d_vs.download(h_vs, st),
               "dl generic kv write");
    CHECK_TRUE(h_ks[0] == 0.0f && h_vs[0] == 0.0f,
               "all-zero FP8 vector with floor=0 must write scale=0.0");
    for (int32_t t = 0; t < kGenTok; ++t) {
      for (int32_t kh = 0; kh < kGenHkv; ++kh) {
        const size_t sh = static_cast<size_t>(t) * kGenHkv + kh;
        float amax = 0.0f;
        for (int32_t d = 0; d < kGenD; ++d) {
          amax = std::max(amax, std::fabs(__half2float(h_k[sh * kGenD + d])));
        }
        const float rsc = host_ue8m0_ceil_scale(amax, 0.0f);
        CHECK_TRUE(h_ks[sh] == rsc,
                   "generic D=128 FP8 UE8M0 scale must match bit-exact");
      }
    }
  }

  // Full End-to-End DSA Pipeline for all 3 KV codecs across DCP=4!
  const OnecatKvCodec codecs[] = {
      ONECAT_KV_FP16,
      ONECAT_KV_FP8_E4M3,
      ONECAT_KV_INT8_PER_TOKEN_HEAD,
  };
  const char* codec_names[] = {"FP16", "FP8_E4M3_UE8M0", "INT8"};

  const int32_t num_blks = kSeqLen / kBs;
  const int32_t v_dummy = num_blks;
  const int32_t p_dummy = (num_blks + kDcp - 1) / kDcp;
  const int32_t phys_total = p_dummy + 1;

  std::vector<int32_t> h_bt(num_blks);
  std::iota(h_bt.begin(), h_bt.end(), 0);
  std::shuffle(h_bt.begin(), h_bt.end(), rng);

  std::vector<int32_t> h_all_t2s(kSeqLen, 0), h_all_pos(kSeqLen);
  std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
  std::vector<int32_t> h_q_t2s(kM, 0);
  std::vector<int32_t> h_q_pos = {kSeqLen - 4, kSeqLen - 3, kSeqLen - 2,
                                  kSeqLen - 1};
  std::vector<int32_t> h_sl = {kSeqLen};

  // Step 1: LayerNorm on hidden_states [kM, 3072] (q_input_norm).
  std::vector<__half> h_hidden(static_cast<size_t>(kM) * kHidden);
  std::vector<__half> h_ln_w(kHidden), h_ln_b(kHidden);
  for (auto& x : h_hidden) x = __float2half_rn(dist(rng));
  for (auto& x : h_ln_w) x = __float2half_rn(1.0f);
  for (auto& x : h_ln_b) x = __float2half_rn(0.05f * dist(rng));

  // Step 2: Indexer K raw, Q idx [kM, 4, 128], raw weights [kM, 4].
  std::vector<__half> h_kidx_raw(static_cast<size_t>(kSeqLen) * kIdxD);
  std::vector<__half> h_knw(kIdxD), h_knb(kIdxD);
  std::vector<__half> h_qidx(static_cast<size_t>(kM) * kIdxH * kIdxD);
  std::vector<__half> h_wraw(static_cast<size_t>(kM) * kIdxH);
  for (auto& x : h_kidx_raw) x = __float2half_rn(dist(rng));
  for (auto& x : h_knw) x = __float2half_rn(0.9f + 0.2f * dist(rng));
  for (auto& x : h_knb) x = __float2half_rn(0.1f * dist(rng));
  for (auto& x : h_qidx) x = __float2half_rn(dist(rng));
  for (auto& x : h_wraw) x = __float2half_rn(0.5f + 0.5f * std::fabs(dist(rng)));

  // Step 3: Fused strided QKV buffer [kSeqLen, (kHq + 2 * kHkv) * kD] FP16!
  const int32_t qkv_stride = (kHq + 2 * kHkv) * kD;  // 1536
  std::vector<__half> h_qkv(static_cast<size_t>(kSeqLen) * qkv_stride);
  for (auto& x : h_qkv) x = __float2half_rn(dist(rng));
  std::vector<__half> h_q_attn(static_cast<size_t>(kM) * kHq * kD);
  for (int32_t m = 0; m < kM; ++m) {
    const int32_t p = h_q_pos[m];
    std::copy_n(h_qkv.data() + static_cast<size_t>(p) * qkv_stride, kHq * kD,
                h_q_attn.data() + static_cast<size_t>(m) * kHq * kD);
  }

  DevBuf<__half> d_hidden(sess, h_hidden.size()), d_hidden_ln(sess, h_hidden.size());
  DevBuf<__half> d_ln_w(sess, kHidden), d_ln_b(sess, kHidden);
  DevBuf<__half> d_kidx_raw(sess, h_kidx_raw.size()), d_knw(sess, kIdxD),
      d_knb(sess, kIdxD);
  DevBuf<__half> d_qidx(sess, h_qidx.size()), d_wraw(sess, h_wraw.size());
  DevBuf<float> d_qw_scaled(sess, static_cast<size_t>(kM) * kIdxH);
  DevBuf<__half> d_qkv(sess, h_qkv.size()), d_q_attn(sess, h_q_attn.size());
  DevBuf<int32_t> d_bt(sess, h_bt.size()), d_all_t2s(sess, kSeqLen),
      d_all_pos(sess, kSeqLen);
  DevBuf<int32_t> d_q_t2s(sess, kM), d_q_pos(sess, kM), d_sl(sess, 1);
  DevBuf<uint8_t> d_ws(sess, 4 * 1024 * 1024);

  CHECK_TRUE(d_hidden.upload(h_hidden, st) && d_ln_w.upload(h_ln_w, st) &&
                 d_ln_b.upload(h_ln_b, st) &&
                 d_kidx_raw.upload(h_kidx_raw, st) && d_knw.upload(h_knw, st) &&
                 d_knb.upload(h_knb, st) && d_qidx.upload(h_qidx, st) &&
                 d_wraw.upload(h_wraw, st) && d_qkv.upload(h_qkv, st) &&
                 d_q_attn.upload(h_q_attn, st) && d_bt.upload(h_bt, st) &&
                 d_all_t2s.upload(h_all_t2s, st) &&
                 d_all_pos.upload(h_all_pos, st) &&
                 d_q_t2s.upload(h_q_t2s, st) && d_q_pos.upload(h_q_pos, st) &&
                 d_sl.upload(h_sl, st),
             "upload E2E inputs");

  // Run LayerNorm (step 1).
  {
    OnecatLayerNormDesc lnd{};
    lnd.input = d_hidden.ptr;
    lnd.weight = d_ln_w.ptr;
    lnd.bias = d_ln_b.ptr;
    lnd.output = d_hidden_ln.ptr;
    lnd.num_tokens = kM;
    lnd.hidden_size = kHidden;
    lnd.eps = 1e-6f;
    CHECK_OK(onecat_layernorm_fp16(&lnd, st));
  }

  // Run DSA Indexer Prep + 4-Head Scorer + Local Top-K + Merge across DCP=4!
  const int32_t score_stride = kSeqLen;
  DevBuf<__half> d_scores(sess, static_cast<size_t>(kM) * score_stride);
  DevBuf<int32_t> d_olb(sess, num_blks), d_ocnt(sess, 1);
  DevBuf<uint64_t> d_pairs(sess, static_cast<size_t>(kDcp) * kM * kTopK);
  DevBuf<int32_t> d_topk(sess, static_cast<size_t>(kM) * kTopK);
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(kIdxD * kIdxH));

  for (int32_t dr = 0; dr < kDcp; ++dr) {
    DevBuf<int8_t> d_ki8(sess, static_cast<size_t>(phys_total) * kBs * kIdxD);
    DevBuf<float> d_ksc(sess, static_cast<size_t>(phys_total) * kBs * 2);
    CHECK_OK(onecat_memset_async(d_ki8.ptr, 0, d_ki8.count, st));
    CHECK_OK(onecat_memset_async(d_ksc.ptr, 0, d_ksc.count * sizeof(float), st));

    // Populate all seq_len keys via dsa_indexer_prep_int8.
    OnecatDsaIndexerPrepDesc pd{};
    pd.k_raw_fp16 = d_kidx_raw.ptr;
    pd.k_norm_weight_fp16 = d_knw.ptr;
    pd.k_norm_bias_fp16 = d_knb.ptr;
    pd.k_cache_i8 = d_ki8.ptr;
    pd.k_scales_fp32 = d_ksc.ptr;
    pd.block_table = d_bt.ptr;
    pd.token_to_seq = d_all_t2s.ptr;
    pd.positions = d_all_pos.ptr;
    pd.num_tokens = kSeqLen;
    pd.idx_heads = kIdxH;
    pd.max_blocks_per_seq = num_blks;
    pd.block_size = kBs;
    pd.dcp_size = kDcp;
    pd.dcp_rank = dr;
    pd.virtual_dummy_block = v_dummy;
    pd.phys_dummy_block = p_dummy;
    pd.norm_eps = 1e-6f;
    CHECK_OK(onecat_dsa_indexer_prep_int8(&pd, st));

    // Also run the M-token step with weights_raw -> q_weights_out_fp32!
    OnecatDsaIndexerPrepDesc qpd = pd;
    qpd.k_raw_fp16 = d_kidx_raw.ptr + static_cast<size_t>(kSeqLen - kM) * kIdxD;
    qpd.weights_raw_fp16 = d_wraw.ptr;
    qpd.q_weights_out_fp32 = d_qw_scaled.ptr;
    qpd.token_to_seq = d_q_t2s.ptr;
    qpd.positions = d_q_pos.ptr;
    qpd.num_tokens = kM;
    qpd.weights_scale = w_scale;
    CHECK_OK(onecat_dsa_indexer_prep_int8(&qpd, st));

    OnecatMlaIndexInt8Desc id{};
    id.q_idx_fp16 = d_qidx.ptr;
    id.k_idx_cache_i8 = d_ki8.ptr;
    id.k_idx_scales_fp32 = d_ksc.ptr;
    id.q_weights_fp32 = d_qw_scaled.ptr;
    id.block_table = d_bt.ptr;
    id.token_to_seq = d_q_t2s.ptr;
    id.positions = d_q_pos.ptr;
    id.out_scores_fp16 = d_scores.ptr;
    id.out_owned_lb = d_olb.ptr;
    id.out_owned_counts = d_ocnt.ptr;
    id.num_seqs = 1;
    id.num_rows = kM;
    id.idx_heads = kIdxH;
    id.page_size_comp = kBs;
    id.max_blocks_per_seq = num_blks;
    id.max_owned_blocks = num_blks;
    id.ratio = 1;
    id.max_comp_len = kSeqLen;
    id.score_stride = score_stride;
    id.dcp_size = kDcp;
    id.dcp_rank = dr;
    id.virtual_dummy_block = v_dummy;
    id.phys_dummy_block = p_dummy;
    id.q_is_ag_layout = 0;
    CHECK_OK(onecat_attn_mla_index_score_int8_dcp(sess, &id, st));

    OnecatMlaTopkLocalDesc tld{};
    tld.scores_fp16 = d_scores.ptr;
    tld.token_to_seq = d_q_t2s.ptr;
    tld.positions = d_q_pos.ptr;
    tld.owned_lb = d_olb.ptr;
    tld.owned_counts = d_ocnt.ptr;
    tld.out_pairs_u64 = d_pairs.ptr + static_cast<size_t>(dr) * kM * kTopK;
    tld.num_rows = kM;
    tld.score_stride = score_stride;
    tld.max_owned_blocks = num_blks;
    tld.page_size_comp = kBs;
    tld.ratio = 1;
    tld.elem_group_size = 1;
    tld.topk = kTopK;
    CHECK_OK(onecat_attn_mla_index_topk_local(&tld, st));
  }
  {
    OnecatMlaTopkMergeDesc md{};
    md.gathered_pairs_u64 = d_pairs.ptr;
    md.out_topk_i32 = d_topk.ptr;
    md.num_rows = kM;
    md.dcp_size = kDcp;
    md.topk = kTopK;
    md.sort_ascending = 1;
    CHECK_OK(onecat_attn_mla_index_topk_merge(&md, st));
  }
  std::vector<int32_t> h_topk;
  CHECK_TRUE(d_topk.download(h_topk, st), "dl E2E topk indices");

  // Run MQA KV Write + Token-Sparse MQA + LSE Combine for all 3 KV codecs!
  for (int ci = 0; ci < 3; ++ci) {
    const OnecatKvCodec codec = codecs[ci];
    const bool has_scales = (codec != ONECAT_KV_FP16);
    const size_t elem_bytes = (codec == ONECAT_KV_FP16) ? 2u : 1u;
    const size_t cache_bytes =
        static_cast<size_t>(phys_total) * kBs * kHkv * kD * elem_bytes;
    const size_t sc_elems = static_cast<size_t>(phys_total) * kBs * kHkv;

    DevBuf<__half> d_out_all(sess, static_cast<size_t>(kDcp) * kM * kHq * kD);
    DevBuf<float> d_lse_all(sess, static_cast<size_t>(kDcp) * kM * kHq);
    DevBuf<__half> d_comb(sess, static_cast<size_t>(kM) * kHq * kD);

    std::vector<std::vector<uint8_t>> h_kc(kDcp), h_vc(kDcp);
    std::vector<std::vector<float>> h_ks(kDcp), h_vs(kDcp);
    int32_t fp8_bit_mismatches = 0;

    for (int32_t dr = 0; dr < kDcp; ++dr) {
      DevBuf<uint8_t> d_kc(sess, cache_bytes);
      DevBuf<uint8_t> d_vc(sess, cache_bytes);
      DevBuf<float> d_ks(sess, has_scales ? sc_elems : 1u);
      DevBuf<float> d_vs(sess, has_scales ? sc_elems : 1u);
      CHECK_OK(onecat_memset_async(d_kc.ptr, 0, cache_bytes, st));
      CHECK_OK(onecat_memset_async(d_vc.ptr, 0, cache_bytes, st));
      if (has_scales) {
        CHECK_OK(
            onecat_memset_async(d_ks.ptr, 0, sc_elems * sizeof(float), st));
        CHECK_OK(
            onecat_memset_async(d_vs.ptr, 0, sc_elems * sizeof(float), st));
      }

      // Write K and V directly from strided fused QKV buffer!
      OnecatDcpMqaKvWriteDesc wd{};
      wd.k_src_fp16 = d_qkv.ptr + kHq * kD;
      wd.v_src_fp16 = d_qkv.ptr + (kHq + kHkv) * kD;
      wd.k_cache = d_kc.ptr;
      wd.v_cache = d_vc.ptr;
      wd.k_scales = has_scales ? d_ks.ptr : nullptr;
      wd.v_scales = has_scales ? d_vs.ptr : nullptr;
      wd.block_table = d_bt.ptr;
      wd.token_to_seq = d_all_t2s.ptr;
      wd.positions = d_all_pos.ptr;
      wd.num_tokens = kSeqLen;
      wd.k_row_stride = qkv_stride;
      wd.v_row_stride = qkv_stride;
      wd.num_kv_heads = kHkv;
      wd.head_dim = kD;
      wd.max_blocks_per_seq = num_blks;
      wd.block_size = kBs;
      wd.dcp_size = kDcp;
      wd.dcp_rank = dr;
      wd.virtual_dummy_block = v_dummy;
      wd.phys_dummy_block = p_dummy;
      wd.kv_codec = static_cast<int32_t>(codec);
      wd.fp8_amax_floor = 1e-10f;
      CHECK_OK(onecat_dcp_mqa_kv_write(&wd, st));

      CHECK_TRUE(d_kc.download(h_kc[dr], st) && d_vc.download(h_vc[dr], st),
                 "dl E2E kv cache");
      if (has_scales) {
        CHECK_TRUE(d_ks.download(h_ks[dr], st) && d_vs.download(h_vs[dr], st),
                   "dl E2E kv scales");
      }

      // Verify BIT-EXACT FP8 UE8M0 scales & E4M3FN bytes!
      if (codec == ONECAT_KV_FP8_E4M3) {
        for (int32_t p = 0; p < kSeqLen; ++p) {
          const int32_t vb = h_bt[p / kBs];
          if ((vb % kDcp) != dr) continue;
          const int32_t pb = vb / kDcp;
          const size_t sh = static_cast<size_t>(pb) * kBs + (p % kBs);
          for (int is_v = 0; is_v < 2; ++is_v) {
            const __half* src = h_qkv.data() + static_cast<size_t>(p) * qkv_stride +
                                (kHq + is_v * kHkv) * kD;
            float amax = 0.0f;
            for (int32_t d = 0; d < kD; ++d) {
              amax = std::max(amax, std::fabs(__half2float(src[d])));
            }
            const float rsc = host_ue8m0_ceil_scale(amax, 1e-10f);
            const float gsc = is_v ? h_vs[dr][sh] : h_ks[dr][sh];
            uint32_t gbits = 0u;
            std::memcpy(&gbits, &gsc, sizeof(gbits));
            if (gsc != rsc || (gbits & 0x007FFFFFu) != 0u) {
              ++fp8_bit_mismatches;
            }
            const float qs = (rsc == 0.0f) ? 0.0f : (1.0f / rsc);
            const auto& buf = is_v ? h_vc[dr] : h_kc[dr];
            for (int32_t d = 0; d < kD; ++d) {
              const float v = std::max(-448.0f,
                                       std::min(448.0f, __half2float(src[d]) * qs));
              const uint8_t rb = host_fp32_to_fp8_e4m3fn(v);
              if (buf[sh * kD + d] != rb) ++fp8_bit_mismatches;
            }
          }
        }
      }

      OnecatDcpTokenSparseMqaDesc td{};
      td.q = d_q_attn.ptr;
      td.k_cache = d_kc.ptr;
      td.v_cache = d_vc.ptr;
      td.k_scales = has_scales ? d_ks.ptr : nullptr;
      td.v_scales = has_scales ? d_vs.ptr : nullptr;
      td.block_table = d_bt.ptr;
      td.topk_tokens = d_topk.ptr;
      td.token_to_seq = d_q_t2s.ptr;
      td.seq_lens = d_sl.ptr;
      td.query_positions = d_q_pos.ptr;
      td.out_local =
          d_out_all.ptr + static_cast<size_t>(dr) * kM * kHq * kD;
      td.lse_local = d_lse_all.ptr + static_cast<size_t>(dr) * kM * kHq;
      td.workspace = d_ws.ptr;
      td.workspace_bytes = d_ws.count;
      td.num_seqs = 1;
      td.num_tokens = kM;
      td.max_q_len = kM;
      td.top_k = kTopK;
      td.topk_stride = kTopK;
      td.max_blocks_per_seq = num_blks;
      td.num_q_heads = kHq;
      td.num_kv_heads = kHkv;
      td.head_dim = kD;
      td.block_size = kBs;
      td.dcp_size = kDcp;
      td.dcp_rank = dr;
      td.virtual_dummy_block = v_dummy;
      td.phys_dummy_block = p_dummy;
      td.q_is_ag_layout = 0;
      td.softmax_scale = attn_scale;
      td.kv_codec = codec;
      CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&td, st));
    }

    OnecatDcpLseCombineDesc cd{};
    cd.out_partials = d_out_all.ptr;
    cd.lse_partials = d_lse_all.ptr;
    cd.output = d_comb.ptr;
    cd.num_tokens = kM;
    cd.num_q_heads = kHq;
    cd.head_dim = kD;
    cd.num_shards = kDcp;
    CHECK_OK(onecat_attn_dcp_lse_combine(&cd, st));

    std::vector<__half> h_got;
    CHECK_TRUE(d_comb.download(h_got, st), "dl E2E combined attention output");

    auto dequant_kv = [&](int32_t owner_r, size_t slot_h, int32_t d,
                          bool is_v) -> double {
      const auto& buf = is_v ? h_vc[owner_r] : h_kc[owner_r];
      const size_t eidx = slot_h * kD + d;
      if (codec == ONECAT_KV_FP16) {
        __half hv;
        std::memcpy(&hv, &buf[eidx * 2], 2);
        return static_cast<double>(__half2float(hv));
      }
      const float sc = is_v ? h_vs[owner_r][slot_h] : h_ks[owner_r][slot_h];
      if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        return static_cast<double>(static_cast<int8_t>(buf[eidx])) *
               static_cast<double>(sc);
      }
      return static_cast<double>(host_fp8_e4m3fn_to_f32(buf[eidx])) *
             static_cast<double>(sc);
    };

    std::vector<double> got_all, ref_all;
    double worst_abs = 0.0;
    int32_t nans = 0;
    for (int32_t t = 0; t < kM; ++t) {
      const int32_t kv_lim = h_q_pos[t] + 1;
      for (int32_t h = 0; h < kHq; ++h) {
        const size_t row = static_cast<size_t>(t) * kHq + h;
        std::vector<double> scores;
        std::vector<std::pair<int32_t, size_t>> locs;
        double m = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < kTopK; ++j) {
          const int32_t pos = h_topk[static_cast<size_t>(t) * kTopK + j];
          if (pos < 0 || pos >= kv_lim) continue;
          const int32_t vb = h_bt[pos / kBs];
          const int32_t dr = vb % kDcp;
          const int32_t pb = vb / kDcp;
          const size_t sh = static_cast<size_t>(pb) * kBs + (pos % kBs);
          double dot = 0.0;
          for (int32_t d = 0; d < kD; ++d) {
            dot += static_cast<double>(__half2float(h_q_attn[row * kD + d])) *
                   dequant_kv(dr, sh, d, false);
          }
          const double sc = dot * double(attn_scale);
          m = std::max(m, sc);
          scores.push_back(sc);
          locs.push_back({dr, sh});
        }
        std::vector<double> ref(kD, 0.0);
        if (!scores.empty()) {
          double l = 0.0;
          for (size_t idx = 0; idx < scores.size(); ++idx) {
            const double w = std::exp(scores[idx] - m);
            l += w;
            for (int32_t d = 0; d < kD; ++d) {
              ref[d] += w * dequant_kv(locs[idx].first, locs[idx].second, d, true);
            }
          }
          for (int32_t d = 0; d < kD; ++d) ref[d] /= l;
        }
        for (int32_t d = 0; d < kD; ++d) {
          const float gv = __half2float(h_got[row * kD + d]);
          if (!std::isfinite(gv)) ++nans;
          got_all.push_back(static_cast<double>(gv));
          ref_all.push_back(ref[d]);
          worst_abs = std::max(worst_abs, std::abs(double(gv) - ref[d]));
        }
      }
    }
    const double cos = cosine_similarity(got_all, ref_all);
    std::printf(
        "       E2E %-16s max_abs=%.3e cos=%.6f fp8_bit_err=%d nans=%d\n",
        codec_names[ci], worst_abs, cos, fp8_bit_mismatches, nans);
    CHECK_TRUE(fp8_bit_mismatches == 0,
               "FP8 UE8M0 scale/byte mismatch vs reference");
    CHECK_TRUE(nans == 0, "E2E pipeline produced NaN/Inf");
    CHECK_TRUE(worst_abs < 2.0e-3, "E2E max_abs vs CPU FP64 < 2e-3");
    CHECK_TRUE(cos > 0.99998, "E2E cosine vs CPU FP64 > 0.99998");
  }
  return true;
}

// ============================================================================
// Test 5: Multi-CTA Local Top-K (32K, K=2048) & Unsorted/Sorted Merge Parity
// ============================================================================

uint32_t host_fp16_to_ord_key(__half h) {
  uint16_t raw = 0u;
  std::memcpy(&raw, &h, sizeof(raw));
  if (raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u) return 0u;
  return (static_cast<uint32_t>(raw) ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) &
         0xFFFFu;
}

bool test_mcta_topk_local_and_unsorted_merge(OnecatSession sess,
                                             OnecatStream st) {
  std::printf(
      "[RUN ] Test 5: Multi-CTA mla_index_topk_local (32K, K=2048) + "
      "mla_index_topk_merge (sort_asc=0/1)\n");
  std::mt19937 rng(20261206);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

  constexpr int32_t kStride = 32768;
  constexpr int32_t kTopK = 2048;
  constexpr int32_t kPageComp = 16;
  constexpr int32_t kDcp = 4;
  constexpr int32_t kMaxOwnedBlks = kStride / kPageComp;  // 2048
  constexpr int32_t kMaxGlobalTokens = kMaxOwnedBlks * kDcp * kPageComp;

  // --- Part A: Multi-CTA mla_index_topk_local (num_rows = 1, 4, plus empty) ---
  auto verify_local_case = [&](const char* label, int32_t num_rows,
                               const std::vector<int32_t>& row_vis,
                               const std::vector<int32_t>& row_mode) -> bool {
    const int32_t num_seqs = num_rows;
    std::vector<int32_t> h_t2s(num_rows);
    std::vector<int32_t> h_pos(num_rows);
    std::vector<int32_t> h_ocnt(num_seqs, kMaxOwnedBlks);
    std::vector<int32_t> h_olb(static_cast<size_t>(num_seqs) * kMaxOwnedBlks);
    std::vector<__half> h_scores(static_cast<size_t>(num_rows) * kStride);

    for (int32_t r = 0; r < num_rows; ++r) {
      h_t2s[r] = r;
      h_pos[r] = row_vis[r] - 1;  // vis_limit = (pos + 1) / 1 = row_vis[r]
      // Assign non-contiguous strictly increasing owned logical block IDs (every 4th + r).
      for (int32_t b = 0; b < kMaxOwnedBlks; ++b) {
        h_olb[static_cast<size_t>(r) * kMaxOwnedBlks + b] = b * kDcp + (r % kDcp);
      }
      __half* s_row = h_scores.data() + static_cast<size_t>(r) * kStride;
      if (row_mode[r] == 1) {
        // All identical scores: worst-case tie stress (gt_total == 0, eq_need == topk).
        const __half c = __float2half_rn(1.25f);
        std::fill_n(s_row, kStride, c);
      } else {
        for (int32_t c = 0; c < kStride; ++c) {
          if (c % 257 == 0) {
            uint16_t neginf = 0xFC00u;
            std::memcpy(&s_row[c], &neginf, sizeof(neginf));
          } else if (c % 17 == 0) {
            // Deliberate ties scattered across the row.
            s_row[c] = __float2half_rn(2.5f);
          } else {
            s_row[c] = __float2half_rn(dist(rng));
          }
        }
      }
    }

    DevBuf<__half> d_scores(sess, h_scores.size());
    DevBuf<int32_t> d_t2s(sess, num_rows), d_pos(sess, num_rows);
    DevBuf<int32_t> d_olb(sess, h_olb.size()), d_ocnt(sess, num_seqs);
    DevBuf<int32_t> d_out_id(sess, static_cast<size_t>(num_rows) * kTopK);
    DevBuf<uint64_t> d_out_pair(sess, static_cast<size_t>(num_rows) * kTopK);
    CHECK_TRUE(d_scores.upload(h_scores, st) && d_t2s.upload(h_t2s, st) &&
                   d_pos.upload(h_pos, st) && d_olb.upload(h_olb, st) &&
                   d_ocnt.upload(h_ocnt, st),
               "upload mcta topk_local inputs");
    // Pre-fill outputs with sentinels to verify every output slot is written.
    CHECK_OK(onecat_memset_async(d_out_id.ptr, 0x5A,
                                 d_out_id.count * sizeof(int32_t), st));
    CHECK_OK(onecat_memset_async(d_out_pair.ptr, 0x5A,
                                 d_out_pair.count * sizeof(uint64_t), st));

    OnecatMlaTopkLocalDesc tld{};
    tld.scores_fp16 = d_scores.ptr;
    tld.token_to_seq = d_t2s.ptr;
    tld.positions = d_pos.ptr;
    tld.owned_lb = d_olb.ptr;
    tld.owned_counts = d_ocnt.ptr;
    tld.out_topk_i32 = d_out_id.ptr;
    tld.out_pairs_u64 = d_out_pair.ptr;
    tld.num_rows = num_rows;
    tld.score_stride = kStride;
    tld.max_owned_blocks = kMaxOwnedBlks;
    tld.page_size_comp = kPageComp;
    tld.ratio = 1;
    tld.elem_group_size = 1;
    tld.topk = kTopK;
    CHECK_OK(onecat_attn_mla_index_topk_local(&tld, st));

    std::vector<int32_t> h_id;
    std::vector<uint64_t> h_pair;
    CHECK_TRUE(d_out_id.download(h_id, st) && d_out_pair.download(h_pair, st),
               "dl mcta topk_local outputs");

    std::vector<uint32_t> gid_key(kMaxGlobalTokens, 0u);
    std::vector<uint8_t> gid_owned(kMaxGlobalTokens, 0u);
    for (int32_t r = 0; r < num_rows; ++r) {
      const int32_t vis = std::max(0, row_vis[r]);
      std::vector<std::pair<uint32_t, int32_t>> valid;
      valid.reserve(kStride);
      std::vector<int32_t> touched;
      touched.reserve(kStride);
      for (int32_t lc = 0; lc < kStride; ++lc) {
        const int32_t lb =
            h_olb[static_cast<size_t>(r) * kMaxOwnedBlks + (lc / kPageComp)];
        const int32_t gid = lb * kPageComp + (lc % kPageComp);
        if (gid >= vis) break;
        const uint32_t key =
            host_fp16_to_ord_key(h_scores[static_cast<size_t>(r) * kStride + lc]);
        if (key != 0u) {
          valid.push_back({key, gid});
          gid_key[gid] = key;
          gid_owned[gid] = 1u;
          touched.push_back(gid);
        }
      }
      std::sort(valid.begin(), valid.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      const int32_t k_valid =
          std::min<int32_t>(kTopK, static_cast<int32_t>(valid.size()));
      const uint32_t pivot = (k_valid > 0) ? valid[k_valid - 1].first : 0u;
      int32_t ref_gt = 0;
      for (int32_t i = 0; i < k_valid; ++i) {
        if (valid[i].first > pivot) ++ref_gt;
      }
      const int32_t ref_eq = k_valid - ref_gt;

      std::unordered_set<int32_t> seen;
      seen.reserve(static_cast<size_t>(k_valid) * 2 + 16);
      int32_t got_gt = 0, got_eq = 0;
      for (int32_t i = 0; i < kTopK; ++i) {
        const int32_t gid = h_id[static_cast<size_t>(r) * kTopK + i];
        const uint64_t pair = h_pair[static_cast<size_t>(r) * kTopK + i];
        if (i < k_valid) {
          CHECK_TRUE(gid >= 0 && gid < vis && gid < kMaxGlobalTokens &&
                         gid_owned[gid] == 1u,
                     "mcta topk_local emitted invalid/unowned gid");
          CHECK_TRUE(seen.insert(gid).second,
                     "mcta topk_local emitted duplicate gid");
          const uint32_t pkey = static_cast<uint32_t>(pair >> 32);
          const int32_t pgid = static_cast<int32_t>(pair & 0xFFFFFFFFu);
          CHECK_TRUE(pgid == gid && pkey == gid_key[gid],
                     "mcta topk_local pair mismatch vs score table");
          CHECK_TRUE(pkey >= pivot,
                     "mcta topk_local emitted key strictly below pivot");
          if (pkey > pivot) ++got_gt;
          else ++got_eq;
        } else {
          CHECK_TRUE(gid == -1 && pair == 0ull,
                     "mcta topk_local tail must be padded with (-1, 0ull)");
        }
      }
      CHECK_TRUE(got_gt == ref_gt && got_eq == ref_eq,
                 "mcta topk_local exact gt/eq count mismatch vs CPU reference");
      for (int32_t g : touched) {
        gid_key[g] = 0u;
        gid_owned[g] = 0u;
      }
    }
    std::printf("       [PASS] local %-24s rows=%d topk=%d exact=100%%\n", label,
                num_rows, kTopK);
    return true;
  };

  if (!verify_local_case("M1_32K_ties", 1, {kMaxGlobalTokens}, {0})) return false;
  if (!verify_local_case("M1_empty_vis0", 1, {0}, {0})) return false;
  if (!verify_local_case("M4_32K_tail_takeall_ties", 4,
                         {kMaxGlobalTokens, 27139 * kDcp + 11,
                          1357 * kDcp + 3, kMaxGlobalTokens},
                         {0, 0, 0, 1}))
    return false;

  // --- Part B: mla_index_topk_merge (num_rows = 1, 4; sort_asc = 0 and 1) ---
  auto verify_merge_case = [&](int32_t num_rows, int32_t sort_asc) -> bool {
    std::vector<uint64_t> h_pairs(static_cast<size_t>(kDcp) * num_rows * kTopK,
                                  0ull);
    std::vector<std::vector<std::pair<uint32_t, int32_t>>> cpu_rows(num_rows);

    for (int32_t row = 0; row < num_rows; ++row) {
      std::vector<uint32_t> gid_pool;
      gid_pool.reserve(kDcp * kTopK);
      for (int32_t i = 0; i < kDcp * kTopK; ++i) {
        gid_pool.push_back(static_cast<uint32_t>(i * 7 + row * 3 + 1));
      }
      std::shuffle(gid_pool.begin(), gid_pool.end(), rng);
      int32_t gcur = 0;
      for (int32_t dr = 0; dr < kDcp; ++dr) {
        for (int32_t j = 0; j < kTopK; ++j) {
          const size_t idx =
              (static_cast<size_t>(dr) * num_rows + row) * kTopK + j;
          if (row == 3) {
            h_pairs[idx] = 0ull;  // All empty row -> all -1 output
            continue;
          }
          if (row == 2 && (dr * kTopK + j) >= 1234) {
            h_pairs[idx] = 0ull;  // Sparse take_all row (< topk valid)
            continue;
          }
          uint32_t key = 0u;
          if (row == 1) {
            // Heavy ties directly at the pivot bucket across all 4 ranks.
            key = (j < 256) ? 0xB420u : ((j < 1200) ? 0xA810u : 0x9005u);
          } else {
            const __half hs = __float2half_rn(dist(rng));
            key = host_fp16_to_ord_key(hs);
            if (key == 0u) key = 0x8001u;
          }
          const int32_t gid = static_cast<int32_t>(gid_pool[gcur++]);
          h_pairs[idx] = (static_cast<uint64_t>(key) << 32) |
                         static_cast<uint32_t>(gid);
          cpu_rows[row].push_back({key, gid});
        }
      }
    }

    DevBuf<uint64_t> d_pairs(sess, h_pairs.size());
    DevBuf<int32_t> d_out(sess, static_cast<size_t>(num_rows) * kTopK);
    CHECK_TRUE(d_pairs.upload(h_pairs, st), "upload merge pairs");
    CHECK_OK(onecat_memset_async(d_out.ptr, 0x5A, d_out.count * sizeof(int32_t),
                                 st));

    OnecatMlaTopkMergeDesc md{};
    md.gathered_pairs_u64 = d_pairs.ptr;
    md.out_topk_i32 = d_out.ptr;
    md.num_rows = num_rows;
    md.dcp_size = kDcp;
    md.topk = kTopK;
    md.sort_ascending = sort_asc;
    CHECK_OK(onecat_attn_mla_index_topk_merge(&md, st));

    std::vector<int32_t> h_out;
    CHECK_TRUE(d_out.download(h_out, st), "dl merge output");

    for (int32_t row = 0; row < num_rows; ++row) {
      auto& ref = cpu_rows[row];
      std::vector<uint32_t> gid_to_key(kDcp * kTopK * 8 + 64, 0u);
      for (const auto& kv : ref) gid_to_key[kv.second] = kv.first;
      std::sort(ref.begin(), ref.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      const int32_t k_valid =
          std::min<int32_t>(kTopK, static_cast<int32_t>(ref.size()));
      const uint32_t pivot = (k_valid > 0) ? ref[k_valid - 1].first : 0u;
      int32_t ref_gt = 0;
      for (int32_t i = 0; i < k_valid; ++i) {
        if (ref[i].first > pivot) ++ref_gt;
      }
      const int32_t ref_eq = k_valid - ref_gt;

      std::unordered_set<int32_t> seen;
      seen.reserve(static_cast<size_t>(k_valid) * 2 + 16);
      int32_t got_gt = 0, got_eq = 0;
      int32_t prev_gid = -1;
      for (int32_t i = 0; i < kTopK; ++i) {
        const int32_t gid = h_out[static_cast<size_t>(row) * kTopK + i];
        if (i < k_valid) {
          CHECK_TRUE(gid >= 0 &&
                         static_cast<size_t>(gid) < gid_to_key.size() &&
                         gid_to_key[gid] != 0u,
                     "topk_merge emitted invalid gid");
          CHECK_TRUE(seen.insert(gid).second,
                     "topk_merge emitted duplicate gid");
          const uint32_t key = gid_to_key[gid];
          CHECK_TRUE(key >= pivot, "topk_merge emitted key below pivot");
          if (key > pivot) ++got_gt;
          else ++got_eq;
          if (sort_asc != 0 && i > 0) {
            CHECK_TRUE(gid > prev_gid,
                       "topk_merge sort_ascending=1 must be strictly ascending");
          }
          prev_gid = gid;
        } else {
          CHECK_TRUE(gid == -1, "topk_merge tail must be padded with -1");
        }
      }
      CHECK_TRUE(got_gt == ref_gt && got_eq == ref_eq,
                 "topk_merge exact gt/eq count mismatch vs CPU reference");
    }
    std::printf(
        "       [PASS] merge M=%d dcp=%d topk=%d sort_asc=%d exact=100%%\n",
        num_rows, kDcp, kTopK, sort_asc);
    return true;
  };

  for (int32_t m : {1, 4}) {
    for (int32_t sa : {0, 1}) {
      if (!verify_merge_case(m, sa)) return false;
    }
  }

  // --- Part C: Multi-stream concurrent MCTA Top-K (zero BSS race) +
  //             100% deterministic heavy-0.0 tie-breaking (local & merge) ---
  {
    OnecatStream st2 = nullptr;
    CHECK_OK(onecat_stream_create(sess, 0, &st2));

    constexpr int32_t kConcStride = 16384;
    constexpr int32_t kConcBlks = kConcStride / kPageComp;
    constexpr int32_t kRowsA = 4, kRowsB = 8;

    auto build_case = [&](int32_t nrows, int32_t blk_parity, uint32_t seed,
                          std::vector<int32_t>& t2s, std::vector<int32_t>& pos,
                          std::vector<int32_t>& ocnt, std::vector<int32_t>& olb,
                          std::vector<__half>& sc) {
      std::mt19937 lrng(seed);
      std::uniform_real_distribution<float> ldist(-2.0f, 2.0f);
      t2s.resize(nrows);
      pos.resize(nrows);
      ocnt.assign(nrows, kConcBlks);
      olb.resize(static_cast<size_t>(nrows) * kConcBlks);
      sc.resize(static_cast<size_t>(nrows) * kConcStride);
      for (int32_t r = 0; r < nrows; ++r) {
        t2s[r] = r;
        pos[r] = kConcBlks * 2 * kPageComp;
        for (int32_t b = 0; b < kConcBlks; ++b) {
          olb[static_cast<size_t>(r) * kConcBlks + b] = b * 2 + blk_parity;
        }
        __half* row_p = sc.data() + static_cast<size_t>(r) * kConcStride;
        for (int32_t c = 0; c < kConcStride; ++c) {
          if (r % 2 == 0) {
            // Heavy 0.0 ties right across the top-2048 boundary.
            row_p[c] = (c < 400) ? __float2half_rn(2.5f) : __float2half_rn(0.0f);
          } else {
            row_p[c] = (c % 5 == 0) ? __float2half_rn(0.0f)
                                    : __float2half_rn(ldist(lrng));
          }
        }
      }
    };

    std::vector<int32_t> t2s_a, pos_a, ocnt_a, olb_a;
    std::vector<int32_t> t2s_b, pos_b, ocnt_b, olb_b;
    std::vector<__half> sc_a, sc_b;
    build_case(kRowsA, 0, 0x1111u, t2s_a, pos_a, ocnt_a, olb_a, sc_a);
    build_case(kRowsB, 1, 0x2222u, t2s_b, pos_b, ocnt_b, olb_b, sc_b);

    DevBuf<__half> d_sc_a(sess, sc_a.size()), d_sc_b(sess, sc_b.size());
    DevBuf<int32_t> d_t2s_a(sess, t2s_a.size()), d_t2s_b(sess, t2s_b.size());
    DevBuf<int32_t> d_pos_a(sess, pos_a.size()), d_pos_b(sess, pos_b.size());
    DevBuf<int32_t> d_ocnt_a(sess, ocnt_a.size()), d_ocnt_b(sess, ocnt_b.size());
    DevBuf<int32_t> d_olb_a(sess, olb_a.size()), d_olb_b(sess, olb_b.size());
    DevBuf<int32_t> d_id_a(sess, static_cast<size_t>(kRowsA) * kTopK);
    DevBuf<int32_t> d_id_b(sess, static_cast<size_t>(kRowsB) * kTopK);
    DevBuf<uint64_t> d_pr_a(sess, static_cast<size_t>(kRowsA) * kTopK);
    DevBuf<uint64_t> d_pr_b(sess, static_cast<size_t>(kRowsB) * kTopK);
    CHECK_TRUE(d_sc_a.upload(sc_a, st) && d_t2s_a.upload(t2s_a, st) &&
                   d_pos_a.upload(pos_a, st) && d_ocnt_a.upload(ocnt_a, st) &&
                   d_olb_a.upload(olb_a, st) && d_sc_b.upload(sc_b, st2) &&
                   d_t2s_b.upload(t2s_b, st2) && d_pos_b.upload(pos_b, st2) &&
                   d_ocnt_b.upload(ocnt_b, st2) && d_olb_b.upload(olb_b, st2),
               "upload concurrent MCTA inputs");

    OnecatMlaTopkLocalDesc da{};
    da.scores_fp16 = d_sc_a.ptr;
    da.token_to_seq = d_t2s_a.ptr;
    da.positions = d_pos_a.ptr;
    da.owned_lb = d_olb_a.ptr;
    da.owned_counts = d_ocnt_a.ptr;
    da.out_topk_i32 = d_id_a.ptr;
    da.out_pairs_u64 = d_pr_a.ptr;
    da.num_rows = kRowsA;
    da.score_stride = kConcStride;
    da.max_owned_blocks = kConcBlks;
    da.page_size_comp = kPageComp;
    da.ratio = 1;
    da.elem_group_size = 1;
    da.topk = kTopK;

    OnecatMlaTopkLocalDesc db = da;
    db.scores_fp16 = d_sc_b.ptr;
    db.token_to_seq = d_t2s_b.ptr;
    db.positions = d_pos_b.ptr;
    db.owned_lb = d_olb_b.ptr;
    db.owned_counts = d_ocnt_b.ptr;
    db.out_topk_i32 = d_id_b.ptr;
    db.out_pairs_u64 = d_pr_b.ptr;
    db.num_rows = kRowsB;

    // Golden sequential outputs.
    CHECK_OK(onecat_attn_mla_index_topk_local(&da, st));
    CHECK_OK(onecat_stream_sync(st));
    std::vector<int32_t> ref_id_a, ref_id_b;
    std::vector<uint64_t> ref_pr_a, ref_pr_b;
    CHECK_TRUE(d_id_a.download(ref_id_a, st) && d_pr_a.download(ref_pr_a, st),
               "dl sequential MCTA A");
    CHECK_OK(onecat_attn_mla_index_topk_local(&db, st2));
    CHECK_OK(onecat_stream_sync(st2));
    CHECK_TRUE(d_id_b.download(ref_id_b, st2) && d_pr_b.download(ref_pr_b, st2),
               "dl sequential MCTA B");

    // Verify deterministic ascending-column tie-break on heavy-0.0 row 0 of A:
    // cols [0..399] have 2.5f (gt set, permutation-invariant), cols [400..2047]
    // are exact ascending first 1648 0.0f ties.
    std::vector<int32_t> gt_sorted(ref_id_a.begin(), ref_id_a.begin() + 400);
    std::sort(gt_sorted.begin(), gt_sorted.end());
    for (int32_t i = 0; i < 400; ++i) {
      const int32_t exp_lb = olb_a[i / kPageComp];
      const int32_t exp_gid = exp_lb * kPageComp + (i % kPageComp);
      CHECK_TRUE(gt_sorted[i] == exp_gid,
                 "MCTA local gt set must contain all 400 strict >pivot cols");
    }
    for (int32_t i = 400; i < kTopK; ++i) {
      const int32_t exp_lb = olb_a[i / kPageComp];
      const int32_t exp_gid = exp_lb * kPageComp + (i % kPageComp);
      CHECK_TRUE(ref_id_a[i] == exp_gid,
                 "MCTA local heavy-0.0 tie-break must pick exact ascending cols");
    }

    // Launch 32 overlapping iterations simultaneously on st and st2.
    for (int iter = 0; iter < 32; ++iter) {
      CHECK_OK(onecat_attn_mla_index_topk_local(&da, st));
      CHECK_OK(onecat_attn_mla_index_topk_local(&db, st2));
    }
    CHECK_OK(onecat_stream_sync(st));
    CHECK_OK(onecat_stream_sync(st2));

    std::vector<int32_t> got_id_a, got_id_b;
    std::vector<uint64_t> got_pr_a, got_pr_b;
    CHECK_TRUE(d_id_a.download(got_id_a, st) && d_pr_a.download(got_pr_a, st) &&
                   d_id_b.download(got_id_b, st2) &&
                   d_pr_b.download(got_pr_b, st2),
               "dl concurrent MCTA outputs");
    auto sort_rows_i32 = [](std::vector<int32_t>& v, int32_t rows) {
      for (int32_t r = 0; r < rows; ++r) {
        std::sort(v.begin() + r * kTopK, v.begin() + (r + 1) * kTopK);
      }
    };
    auto sort_rows_u64 = [](std::vector<uint64_t>& v, int32_t rows) {
      for (int32_t r = 0; r < rows; ++r) {
        std::sort(v.begin() + r * kTopK, v.begin() + (r + 1) * kTopK);
      }
    };
    sort_rows_i32(ref_id_a, kRowsA);
    sort_rows_i32(got_id_a, kRowsA);
    sort_rows_u64(ref_pr_a, kRowsA);
    sort_rows_u64(got_pr_a, kRowsA);
    sort_rows_i32(ref_id_b, kRowsB);
    sort_rows_i32(got_id_b, kRowsB);
    sort_rows_u64(ref_pr_b, kRowsB);
    sort_rows_u64(got_pr_b, kRowsB);
    CHECK_TRUE(got_id_a == ref_id_a && got_pr_a == ref_pr_a &&
                   got_id_b == ref_id_b && got_pr_b == ref_pr_b,
               "concurrent 2-stream MCTA Top-K must be 100% bit-exact");
    onecat_stream_destroy(st2);

    // Deterministic heavy-0.0 tie-breaking in Global DCP Merge (unsorted vs sorted).
    constexpr int32_t kMRows = 4;
    std::vector<uint64_t> h_mpairs(static_cast<size_t>(kDcp) * kMRows * kTopK);
    std::vector<int32_t> exp_merge_r0;
    exp_merge_r0.reserve(kTopK);
    std::vector<int32_t> exp_gt_r0, exp_eq_r0;
    for (int32_t dr = 0; dr < kDcp; ++dr) {
      for (int32_t r = 0; r < kMRows; ++r) {
        for (int32_t j = 0; j < kTopK; ++j) {
          const int32_t gid = dr * 100000 + r * 4000 + j + 1;
          const uint32_t key = (j < 300) ? 0x9000u : 0x8000u;  // 2.0f vs +0.0f ties
          h_mpairs[(static_cast<size_t>(dr) * kMRows + r) * kTopK + j] =
              (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(gid);
          if (r == 0) {
            if (j < 300) exp_gt_r0.push_back(gid);
            else if (static_cast<int32_t>(exp_eq_r0.size()) < kTopK - kDcp * 300)
              exp_eq_r0.push_back(gid);
          }
        }
      }
    }
    exp_merge_r0.insert(exp_merge_r0.end(), exp_gt_r0.begin(), exp_gt_r0.end());
    exp_merge_r0.insert(exp_merge_r0.end(), exp_eq_r0.begin(), exp_eq_r0.end());

    DevBuf<uint64_t> d_mp(sess, h_mpairs.size());
    DevBuf<int32_t> d_mo0(sess, static_cast<size_t>(kMRows) * kTopK);
    DevBuf<int32_t> d_mo1(sess, static_cast<size_t>(kMRows) * kTopK);
    CHECK_TRUE(d_mp.upload(h_mpairs, st), "ul det merge pairs");
    OnecatMlaTopkMergeDesc md0{};
    md0.gathered_pairs_u64 = d_mp.ptr;
    md0.out_topk_i32 = d_mo0.ptr;
    md0.num_rows = kMRows;
    md0.dcp_size = kDcp;
    md0.topk = kTopK;
    md0.sort_ascending = 0;
    CHECK_OK(onecat_attn_mla_index_topk_merge(&md0, st));
    std::vector<int32_t> first_u;
    CHECK_TRUE(d_mo0.download(first_u, st), "dl det merge first");
    const size_t n_gt_r0 = exp_gt_r0.size();
    std::vector<int32_t> got_gt_r0(first_u.begin(), first_u.begin() + n_gt_r0);
    std::vector<int32_t> exp_gt_sorted = exp_gt_r0;
    std::sort(got_gt_r0.begin(), got_gt_r0.end());
    std::sort(exp_gt_sorted.begin(), exp_gt_sorted.end());
    CHECK_TRUE(got_gt_r0 == exp_gt_sorted,
               "DCP merge reg1024 gt set must match exact strict >pivot items");
    for (size_t i = n_gt_r0; i < static_cast<size_t>(kTopK); ++i) {
      CHECK_TRUE(first_u[i] == exp_merge_r0[i],
                 "DCP merge reg1024 heavy-0.0 ties must match exact (rank,slot) order");
    }
    auto sort_m_rows = [&](std::vector<int32_t> v) {
      for (int32_t r = 0; r < kMRows; ++r) {
        std::sort(v.begin() + r * kTopK, v.begin() + (r + 1) * kTopK);
      }
      return v;
    };
    const std::vector<int32_t> first_u_sorted = sort_m_rows(first_u);
    for (int rep = 0; rep < 6; ++rep) {
      CHECK_OK(onecat_attn_mla_index_topk_merge(&md0, st));
      std::vector<int32_t> again;
      CHECK_TRUE(d_mo0.download(again, st), "dl det merge repeat");
      CHECK_TRUE(sort_m_rows(again) == first_u_sorted,
                 "DCP merge reg1024 must be 100% set-identical across repeats");
    }
    OnecatMlaTopkMergeDesc md1 = md0;
    md1.out_topk_i32 = d_mo1.ptr;
    md1.sort_ascending = 1;
    CHECK_OK(onecat_attn_mla_index_topk_merge(&md1, st));
    std::vector<int32_t> sorted_m;
    CHECK_TRUE(d_mo1.download(sorted_m, st), "dl det merge sorted");
    std::vector<int32_t> exp_sorted = exp_merge_r0;
    std::sort(exp_sorted.begin(), exp_sorted.end());
    for (int32_t i = 0; i < kTopK; ++i) {
      CHECK_TRUE(sorted_m[i] == exp_sorted[i],
                 "DCP merge sort_asc=1 must select exact same tie-broken set as reg1024");
    }
    std::printf(
        "       [PASS] concurrent 2-stream MCTA + deterministic 0.0-tie local/merge exact=100%%\n");
  }
  return true;
}

// ============================================================================
// Test 6: dcp_token_sparse_mqa Q16 Specialization (q_is_ag_layout=1, group_q=16,
//         num_kv_heads=1, D=256, top_k=2048) FP16 & FP8_E4M3 vs CPU FP64 Ref
// ============================================================================

bool test_dcp_token_sparse_mqa_q16(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] Test 6: dcp_token_sparse_mqa Q16 AG (DCP=4, group_q=16, D=256, "
      "K=2048, FP16/FP8)\n");
  std::mt19937 rng(20261207);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  constexpr int32_t kD = 256;
  constexpr int32_t kBs = 16;
  constexpr int32_t kDcp = 4;
  constexpr int32_t kHqLocal = 4;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kSeqLen = 8192;
  constexpr int32_t kTopK = 2048;
  constexpr int32_t kNumBlks = kSeqLen / kBs;  // 512
  constexpr int32_t kVDummy = kNumBlks;
  constexpr int32_t kPDummy = (kNumBlks + kDcp - 1) / kDcp;
  constexpr int32_t kPhysTotal = kPDummy + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  std::vector<int32_t> h_bt(kNumBlks);
  std::iota(h_bt.begin(), h_bt.end(), 0);
  std::shuffle(h_bt.begin(), h_bt.end(), rng);
  std::vector<int32_t> h_all_t2s(kSeqLen, 0), h_all_pos(kSeqLen);
  std::iota(h_all_pos.begin(), h_all_pos.end(), 0);
  std::vector<int32_t> h_sl = {kSeqLen};

  std::vector<__half> h_k_src(static_cast<size_t>(kSeqLen) * kD);
  std::vector<__half> h_v_src(static_cast<size_t>(kSeqLen) * kD);
  for (auto& x : h_k_src) x = __float2half_rn(dist(rng));
  for (auto& x : h_v_src) x = __float2half_rn(dist(rng));

  DevBuf<int32_t> d_bt(sess, kNumBlks), d_all_t2s(sess, kSeqLen),
      d_all_pos(sess, kSeqLen), d_sl(sess, 1);
  DevBuf<__half> d_k_src(sess, h_k_src.size()), d_v_src(sess, h_v_src.size());
  DevBuf<uint8_t> d_ws(sess, 8 * 1024 * 1024);
  CHECK_TRUE(d_bt.upload(h_bt, st) && d_all_t2s.upload(h_all_t2s, st) &&
                 d_all_pos.upload(h_all_pos, st) && d_sl.upload(h_sl, st) &&
                 d_k_src.upload(h_k_src, st) && d_v_src.upload(h_v_src, st),
             "upload Q16 MQA base inputs");

  struct Case {
    const char* name;
    OnecatKvCodec codec;
    int32_t num_tokens;
    bool use_splitk;
    double min_cos_deq;
    double min_cos_raw;
  };
  const Case cases[] = {
      {"FP16_M4_splitk", ONECAT_KV_FP16, 4, true, 0.99999, 0.99999},
      {"FP16_M4_nosplit", ONECAT_KV_FP16, 4, false, 0.99999, 0.99999},
      {"FP8_M4_splitk", ONECAT_KV_FP8_E4M3, 4, true, 0.99995, 0.999},
      {"FP8_M4_nosplit", ONECAT_KV_FP8_E4M3, 4, false, 0.99995, 0.999},
      {"FP8_M1_splitk", ONECAT_KV_FP8_E4M3, 1, true, 0.99995, 0.999},
  };

  for (const auto& tc : cases) {
    const int32_t m = tc.num_tokens;
    const bool has_scales = (tc.codec != ONECAT_KV_FP16);
    const size_t elem_bytes = (tc.codec == ONECAT_KV_FP16) ? 2u : 1u;
    const size_t cache_bytes =
        static_cast<size_t>(kPhysTotal) * kBs * kHkv * kD * elem_bytes;
    const size_t sc_elems = static_cast<size_t>(kPhysTotal) * kBs * kHkv;

    // Q in AllGathered layout [dcp_size=4, m, num_q_heads=4, D=256].
    std::vector<__half> h_q(static_cast<size_t>(kDcp) * m * kHqLocal * kD);
    for (auto& x : h_q) x = __float2half_rn(dist(rng));
    std::vector<int32_t> h_t2s(m, 0), h_qpos(m);
    for (int32_t t = 0; t < m; ++t) h_qpos[t] = kSeqLen - (m - t) * 13;

    // Build top_k=2048 positions including causal-masked tail & -1 entries so
    // per-split owned counts hit non-multiple-of-4 mini-batch tails!
    std::vector<int32_t> h_tk(static_cast<size_t>(m) * kTopK, -1);
    for (int32_t t = 0; t < m; ++t) {
      std::vector<int32_t> perm(kSeqLen);
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int32_t j = 0; j < kTopK; ++j) {
        h_tk[static_cast<size_t>(t) * kTopK + j] =
            (j < kTopK - 19) ? perm[j] : -1;
      }
    }

    DevBuf<__half> d_q(sess, h_q.size());
    DevBuf<int32_t> d_t2s(sess, m), d_qpos(sess, m), d_tk(sess, h_tk.size());
    CHECK_TRUE(d_q.upload(h_q, st) && d_t2s.upload(h_t2s, st) &&
                   d_qpos.upload(h_qpos, st) && d_tk.upload(h_tk, st),
               "upload Q16 MQA case inputs");

    // Store each rank's [dcp_size_sub, m, kHqLocal, kD] partials in contiguous
    // buffers so we can combine across dr=0..3 for every sub_r=0..3.
    const size_t sub_o_elems = static_cast<size_t>(m) * kHqLocal * kD;
    const size_t sub_l_elems = static_cast<size_t>(m) * kHqLocal;
    DevBuf<__half> d_o_by_rank(sess, static_cast<size_t>(kDcp) * kDcp * sub_o_elems);
    DevBuf<float> d_l_by_rank(sess, static_cast<size_t>(kDcp) * kDcp * sub_l_elems);

    std::vector<std::vector<uint8_t>> h_kc(kDcp), h_vc(kDcp);
    std::vector<std::vector<float>> h_ks(kDcp), h_vs(kDcp);

    for (int32_t dr = 0; dr < kDcp; ++dr) {
      DevBuf<uint8_t> d_kc(sess, cache_bytes), d_vc(sess, cache_bytes);
      DevBuf<float> d_ks(sess, has_scales ? sc_elems : 1u);
      DevBuf<float> d_vs(sess, has_scales ? sc_elems : 1u);
      CHECK_OK(onecat_memset_async(d_kc.ptr, 0, cache_bytes, st));
      CHECK_OK(onecat_memset_async(d_vc.ptr, 0, cache_bytes, st));
      if (has_scales) {
        CHECK_OK(onecat_memset_async(d_ks.ptr, 0, sc_elems * sizeof(float), st));
        CHECK_OK(onecat_memset_async(d_vs.ptr, 0, sc_elems * sizeof(float), st));
      }

      OnecatDcpMqaKvWriteDesc wd{};
      wd.k_src_fp16 = d_k_src.ptr;
      wd.v_src_fp16 = d_v_src.ptr;
      wd.k_cache = d_kc.ptr;
      wd.v_cache = d_vc.ptr;
      wd.k_scales = has_scales ? d_ks.ptr : nullptr;
      wd.v_scales = has_scales ? d_vs.ptr : nullptr;
      wd.block_table = d_bt.ptr;
      wd.token_to_seq = d_all_t2s.ptr;
      wd.positions = d_all_pos.ptr;
      wd.num_tokens = kSeqLen;
      wd.num_kv_heads = kHkv;
      wd.head_dim = kD;
      wd.max_blocks_per_seq = kNumBlks;
      wd.block_size = kBs;
      wd.dcp_size = kDcp;
      wd.dcp_rank = dr;
      wd.virtual_dummy_block = kVDummy;
      wd.phys_dummy_block = kPDummy;
      wd.kv_codec = static_cast<int32_t>(tc.codec);
      wd.fp8_amax_floor = 1e-10f;
      CHECK_OK(onecat_dcp_mqa_kv_write(&wd, st));
      CHECK_TRUE(d_kc.download(h_kc[dr], st) && d_vc.download(h_vc[dr], st),
                 "dl Q16 kv cache");
      if (has_scales) {
        CHECK_TRUE(d_ks.download(h_ks[dr], st) && d_vs.download(h_vs[dr], st),
                   "dl Q16 kv scales");
      }

      OnecatDcpTokenSparseMqaDesc td{};
      td.q = d_q.ptr;
      td.k_cache = d_kc.ptr;
      td.v_cache = d_vc.ptr;
      td.k_scales = has_scales ? d_ks.ptr : nullptr;
      td.v_scales = has_scales ? d_vs.ptr : nullptr;
      td.block_table = d_bt.ptr;
      td.topk_tokens = d_tk.ptr;
      td.token_to_seq = d_t2s.ptr;
      td.seq_lens = d_sl.ptr;
      td.query_positions = d_qpos.ptr;
      td.out_local = d_o_by_rank.ptr + static_cast<size_t>(dr) * kDcp * sub_o_elems;
      td.lse_local = d_l_by_rank.ptr + static_cast<size_t>(dr) * kDcp * sub_l_elems;
      td.workspace = tc.use_splitk ? d_ws.ptr : nullptr;
      td.workspace_bytes = tc.use_splitk ? d_ws.count : 0u;
      td.peer_stride_bytes = 0;
      td.num_seqs = 1;
      td.num_tokens = m;
      td.max_q_len = m;
      td.top_k = kTopK;
      td.topk_stride = kTopK;
      td.max_blocks_per_seq = kNumBlks;
      td.num_q_heads = kHqLocal;
      td.num_kv_heads = kHkv;
      td.head_dim = kD;
      td.block_size = kBs;
      td.dcp_size = kDcp;
      td.dcp_rank = dr;
      td.virtual_dummy_block = kVDummy;
      td.phys_dummy_block = kPDummy;
      td.q_is_ag_layout = 1;
      td.softmax_scale = scale;
      td.kv_codec = tc.codec;
      CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&td, st));
    }

    // Combine across all 4 DCP ranks for each sub-rank sr in 0..3.
    std::vector<__half> h_got(static_cast<size_t>(kDcp) * sub_o_elems);
    DevBuf<__half> d_comb(sess, sub_o_elems);
    DevBuf<__half> d_sr_o(sess, static_cast<size_t>(kDcp) * sub_o_elems);
    DevBuf<float> d_sr_l(sess, static_cast<size_t>(kDcp) * sub_l_elems);
    for (int32_t sr = 0; sr < kDcp; ++sr) {
      for (int32_t dr = 0; dr < kDcp; ++dr) {
        CHECK_OK(onecat_memcpy_d2d_async(
            d_sr_o.ptr + static_cast<size_t>(dr) * sub_o_elems,
            d_o_by_rank.ptr +
                (static_cast<size_t>(dr) * kDcp + sr) * sub_o_elems,
            sub_o_elems * sizeof(__half), st));
        CHECK_OK(onecat_memcpy_d2d_async(
            d_sr_l.ptr + static_cast<size_t>(dr) * sub_l_elems,
            d_l_by_rank.ptr +
                (static_cast<size_t>(dr) * kDcp + sr) * sub_l_elems,
            sub_l_elems * sizeof(float), st));
      }
      OnecatDcpLseCombineDesc cd{};
      cd.out_partials = d_sr_o.ptr;
      cd.lse_partials = d_sr_l.ptr;
      cd.output = d_comb.ptr;
      cd.peer_stride_bytes = 0;
      cd.num_tokens = m;
      cd.num_q_heads = kHqLocal;
      cd.head_dim = kD;
      cd.num_shards = kDcp;
      CHECK_OK(onecat_attn_dcp_lse_combine(&cd, st));
      std::vector<__half> h_sr;
      CHECK_TRUE(d_comb.download(h_sr, st), "dl Q16 combined output");
      std::copy(h_sr.begin(), h_sr.end(),
                h_got.begin() + static_cast<size_t>(sr) * sub_o_elems);
    }

    auto deq_kv = [&](int32_t owner_r, size_t sh, int32_t d,
                      bool is_v) -> double {
      const auto& buf = is_v ? h_vc[owner_r] : h_kc[owner_r];
      const size_t eidx = sh * kD + d;
      if (tc.codec == ONECAT_KV_FP16) {
        __half hv;
        std::memcpy(&hv, &buf[eidx * 2], 2);
        return static_cast<double>(__half2float(hv));
      }
      const float sc = is_v ? h_vs[owner_r][sh] : h_ks[owner_r][sh];
      return static_cast<double>(host_fp8_e4m3fn_to_f32(buf[eidx])) *
             static_cast<double>(sc);
    };

    std::vector<double> got_all, ref_deq_all, ref_raw_all;
    got_all.reserve(h_got.size());
    ref_deq_all.reserve(h_got.size());
    ref_raw_all.reserve(h_got.size());
    double max_abs_deq = 0.0;
    int32_t nans = 0;

    for (int32_t t = 0; t < m; ++t) {
      const int32_t kv_lim = h_qpos[t] + 1;
      std::vector<int32_t> valid_pos;
      std::vector<std::pair<int32_t, size_t>> valid_locs;
      valid_pos.reserve(kTopK);
      valid_locs.reserve(kTopK);
      for (int32_t j = 0; j < kTopK; ++j) {
        const int32_t pos = h_tk[static_cast<size_t>(t) * kTopK + j];
        if (pos < 0 || pos >= kv_lim) continue;
        const int32_t vb = h_bt[pos / kBs];
        valid_pos.push_back(pos);
        valid_locs.push_back(
            {vb % kDcp, static_cast<size_t>(vb / kDcp) * kBs + (pos % kBs)});
      }
      for (int32_t sr = 0; sr < kDcp; ++sr) {
        for (int32_t lh = 0; lh < kHqLocal; ++lh) {
          const size_t q_off =
              ((static_cast<size_t>(sr) * m + t) * kHqLocal + lh) * kD;
          std::vector<double> sc_deq(valid_pos.size()), sc_raw(valid_pos.size());
          double m_deq = -std::numeric_limits<double>::infinity();
          double m_raw = -std::numeric_limits<double>::infinity();
          for (size_t idx = 0; idx < valid_pos.size(); ++idx) {
            const int32_t dr = valid_locs[idx].first;
            const size_t sh = valid_locs[idx].second;
            const size_t raw_off = static_cast<size_t>(valid_pos[idx]) * kD;
            double dd = 0.0, drw = 0.0;
            for (int32_t d = 0; d < kD; ++d) {
              const double qv = static_cast<double>(__half2float(h_q[q_off + d]));
              dd += qv * deq_kv(dr, sh, d, false);
              drw += qv * static_cast<double>(__half2float(h_k_src[raw_off + d]));
            }
            sc_deq[idx] = dd * double(scale);
            sc_raw[idx] = drw * double(scale);
            m_deq = std::max(m_deq, sc_deq[idx]);
            m_raw = std::max(m_raw, sc_raw[idx]);
          }
          std::vector<double> o_deq(kD, 0.0), o_raw(kD, 0.0);
          if (!valid_pos.empty()) {
            double ld = 0.0, lr = 0.0;
            for (size_t idx = 0; idx < valid_pos.size(); ++idx) {
              const double wd = std::exp(sc_deq[idx] - m_deq);
              const double wr = std::exp(sc_raw[idx] - m_raw);
              ld += wd;
              lr += wr;
              const int32_t dr = valid_locs[idx].first;
              const size_t sh = valid_locs[idx].second;
              const size_t raw_off = static_cast<size_t>(valid_pos[idx]) * kD;
              for (int32_t d = 0; d < kD; ++d) {
                o_deq[d] += wd * deq_kv(dr, sh, d, true);
                o_raw[d] +=
                    wr * static_cast<double>(__half2float(h_v_src[raw_off + d]));
              }
            }
            for (int32_t d = 0; d < kD; ++d) {
              o_deq[d] /= ld;
              o_raw[d] /= lr;
            }
          }
          for (int32_t d = 0; d < kD; ++d) {
            const float gv = __half2float(h_got[q_off + d]);
            if (!std::isfinite(gv)) ++nans;
            got_all.push_back(static_cast<double>(gv));
            ref_deq_all.push_back(o_deq[d]);
            ref_raw_all.push_back(o_raw[d]);
            max_abs_deq = std::max(max_abs_deq, std::abs(double(gv) - o_deq[d]));
          }
        }
      }
    }

    const double cos_deq = cosine_similarity(got_all, ref_deq_all);
    const double cos_raw = cosine_similarity(got_all, ref_raw_all);
    std::printf(
        "       %-18s max_abs_deq=%.3e cos_deq=%.6f cos_raw=%.6f nans=%d\n",
        tc.name, max_abs_deq, cos_deq, cos_raw, nans);
    CHECK_TRUE(nans == 0, "Q16 MQA produced NaN/Inf");
    CHECK_TRUE(cos_deq >= tc.min_cos_deq,
               "Q16 MQA cosine vs dequantized CPU FP64 below threshold");
    CHECK_TRUE(cos_raw >= tc.min_cos_raw,
               "Q16 MQA cosine vs raw FP16 CPU FP64 below threshold");
  }
  return true;
}

// ============================================================================
// Test 7: V100 Microbenchmark Latency at 128K, M=4, top_k=2048, DCP=4
// ============================================================================

bool test_bench_128k_m4_dcp4(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] Test 7: V100 Microbenchmark (128K, M=4, top_k=2048, DCP=4)\n");
  constexpr int32_t kSeqLen = 131072;
  constexpr int32_t kM = 4;
  constexpr int32_t kTopK = 2048;
  constexpr int32_t kDcp = 4;
  constexpr int32_t kBs = 16;
  constexpr int32_t kIdxH = 4;
  constexpr int32_t kIdxD = 128;
  constexpr int32_t kHq = 4;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kD = 256;
  constexpr int32_t kHidden = 3072;
  constexpr int32_t kVBlks = kSeqLen / kBs;               // 8192
  constexpr int32_t kPBlks = kVBlks / kDcp + 1;           // 2049
  constexpr int32_t kLocalTokens = (kVBlks / kDcp) * kBs; // 32768

  std::vector<int32_t> h_bt(kVBlks);
  std::iota(h_bt.begin(), h_bt.end(), 0);
  // Ensure the final logical block (holding the M=4 decode tokens) is owned by
  // dcp_rank=0 so prep & KV write benchmarks measure active worst-case writes!
  std::swap(h_bt[kVBlks - 1], h_bt[kVBlks - 4]);
  std::vector<int32_t> h_sl = {kSeqLen};
  std::vector<int32_t> h_t2s(kM, 0);
  std::vector<int32_t> h_pos = {kSeqLen - 4, kSeqLen - 3, kSeqLen - 2,
                                kSeqLen - 1};
  std::vector<int32_t> h_tk(kM * kTopK);
  for (int32_t j = 0; j < kTopK; ++j) {
    const int32_t base_pos = (j * 63) % (kSeqLen - 16);
    for (int32_t t = 0; t < kM; ++t) {
      h_tk[t * kTopK + j] =
          (j < 1850) ? base_pos : ((base_pos + t * 37) % kSeqLen);
    }
  }

  // Populate realistic non-zero inputs so PRMT fast dequant (scale in [1e-4, 32768])
  // and 2-pass radix topk/merge hit their true production hot paths.
  std::mt19937 rng(20261205);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<__half> h_qidx(kM * kIdxH * kIdxD);
  for (auto& x : h_qidx) x = __float2half_rn(dist(rng));
  std::vector<__half> h_kraw(kM * kIdxD), h_knw(kIdxD, __float2half_rn(1.0f)),
      h_wraw(kM * kIdxH, __float2half_rn(1.0f));
  for (auto& x : h_kraw) x = __float2half_rn(dist(rng));
  std::vector<float> h_qw(kM * kIdxH, 0.0441941738f);
  std::vector<int8_t> h_ki8(static_cast<size_t>(kPBlks) * kBs * kIdxD);
  for (size_t i = 0; i < h_ki8.size(); ++i) {
    h_ki8[i] = static_cast<int8_t>((static_cast<int32_t>(i * 37u + 13u) % 241) - 120);
  }
  std::vector<float> h_ksc(static_cast<size_t>(kPBlks) * kBs * 2, 0.015f);
  std::vector<float> h_kvsc(static_cast<size_t>(kPBlks) * kBs, 0.015625f);
  std::vector<__half> h_qkv(kM * (kHq + 2 * kHkv) * kD);
  for (auto& x : h_qkv) x = __float2half_rn(dist(rng));
  std::vector<uint64_t> h_pairs(static_cast<size_t>(kDcp) * kM * kTopK);
  for (int32_t r = 0; r < kDcp; ++r) {
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t j = 0; j < kTopK; ++j) {
        const uint32_t ord_key = 0x8000u + static_cast<uint32_t>((j * 17 + r * 5 + m * 3) & 0x3FFFu);
        const uint32_t gid = static_cast<uint32_t>(j * kDcp + r);
        h_pairs[(static_cast<size_t>(r) * kM + m) * kTopK + j] =
            (static_cast<uint64_t>(ord_key) << 32) | gid;
      }
    }
  }

  DevBuf<__half> d_hid(sess, kM * kHidden), d_hid_out(sess, kM * kHidden);
  DevBuf<__half> d_lnw(sess, kHidden), d_lnb(sess, kHidden);
  DevBuf<__half> d_kraw(sess, kM * kIdxD), d_knw(sess, kIdxD), d_knb(sess, kIdxD);
  DevBuf<__half> d_wraw(sess, kM * kIdxH), d_qidx(sess, kM * kIdxH * kIdxD);
  DevBuf<float> d_qw(sess, kM * kIdxH);
  DevBuf<int8_t> d_ki8(sess, static_cast<size_t>(kPBlks) * kBs * kIdxD);
  DevBuf<float> d_ksc(sess, static_cast<size_t>(kPBlks) * kBs * 2);
  DevBuf<__half> d_scores(sess, static_cast<size_t>(kM) * kLocalTokens);
  DevBuf<int32_t> d_olb(sess, kPBlks), d_ocnt(sess, 1);
  DevBuf<uint64_t> d_pairs(sess, static_cast<size_t>(kDcp) * kM * kTopK);
  DevBuf<int32_t> d_tk_out(sess, kM * kTopK);
  DevBuf<__half> d_qkv(sess, kM * (kHq + 2 * kHkv) * kD);
  DevBuf<__half> d_qattn(sess, kM * kHq * kD);
  DevBuf<__half> d_qattn_ag(sess, kDcp * kM * kHq * kD);
  DevBuf<uint8_t> d_kc(sess, static_cast<size_t>(kPBlks) * kBs * kD * 2);
  DevBuf<uint8_t> d_vc(sess, static_cast<size_t>(kPBlks) * kBs * kD * 2);
  DevBuf<float> d_ks(sess, static_cast<size_t>(kPBlks) * kBs);
  DevBuf<float> d_vs(sess, static_cast<size_t>(kPBlks) * kBs);
  DevBuf<__half> d_o_local(sess, kM * kHq * kD);
  DevBuf<float> d_lse_local(sess, kM * kHq);
  DevBuf<__half> d_o_local_ag(sess, kDcp * kM * kHq * kD);
  DevBuf<float> d_lse_local_ag(sess, kDcp * kM * kHq);
  DevBuf<uint8_t> d_ws(sess, 16 * 1024 * 1024);
  DevBuf<int32_t> d_bt(sess, kVBlks), d_sl(sess, 1), d_t2s(sess, kM),
      d_pos(sess, kM), d_tk_in(sess, h_tk.size());

  CHECK_OK(onecat_memset_async(d_hid.ptr, 0, d_hid.count * 2, st));
  CHECK_OK(onecat_memset_async(d_lnw.ptr, 0, d_lnw.count * 2, st));
  CHECK_OK(onecat_memset_async(d_lnb.ptr, 0, d_lnb.count * 2, st));
  CHECK_OK(onecat_memset_async(d_knb.ptr, 0, d_knb.count * 2, st));
  CHECK_OK(onecat_memset_async(d_qattn.ptr, 0, d_qattn.count * 2, st));
  CHECK_OK(onecat_memset_async(d_qattn_ag.ptr, 0, d_qattn_ag.count * 2, st));
  CHECK_OK(onecat_memset_async(d_kc.ptr, 0, d_kc.count, st));
  CHECK_OK(onecat_memset_async(d_vc.ptr, 0, d_vc.count, st));
  CHECK_TRUE(d_kraw.upload(h_kraw, st) && d_knw.upload(h_knw, st) &&
                 d_wraw.upload(h_wraw, st) && d_qidx.upload(h_qidx, st) &&
                 d_qw.upload(h_qw, st) && d_ki8.upload(h_ki8, st) &&
                 d_ksc.upload(h_ksc, st) && d_qkv.upload(h_qkv, st) &&
                 d_ks.upload(h_kvsc, st) && d_vs.upload(h_kvsc, st) &&
                 d_pairs.upload(h_pairs, st) && d_bt.upload(h_bt, st) &&
                 d_sl.upload(h_sl, st) && d_t2s.upload(h_t2s, st) &&
                 d_pos.upload(h_pos, st) && d_tk_in.upload(h_tk, st),
             "upload 128K bench tensors");

  constexpr int kWarm = 20;
  constexpr int kIters = 200;
  float us_ln = 0.0f, us_prep = 0.0f, us_score = 0.0f, us_tkl = 0.0f,
        us_tkm = 0.0f, us_tkm_unsorted = 0.0f, us_kv_fp16 = 0.0f,
        us_kv_fp8 = 0.0f, us_mqa = 0.0f, us_mqa_q16 = 0.0f;

  OnecatLayerNormDesc lnd{};
  lnd.input = d_hid.ptr;
  lnd.weight = d_lnw.ptr;
  lnd.bias = d_lnb.ptr;
  lnd.output = d_hid_out.ptr;
  lnd.num_tokens = kM;
  lnd.hidden_size = kHidden;
  lnd.eps = 1e-6f;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_layernorm_fp16(&lnd, st); }, &us_ln))
    return false;

  OnecatDsaIndexerPrepDesc pd{};
  pd.k_raw_fp16 = d_kraw.ptr;
  pd.k_norm_weight_fp16 = d_knw.ptr;
  pd.k_norm_bias_fp16 = d_knb.ptr;
  pd.weights_raw_fp16 = d_wraw.ptr;
  pd.k_cache_i8 = d_ki8.ptr;
  pd.k_scales_fp32 = d_ksc.ptr;
  pd.q_weights_out_fp32 = d_qw.ptr;
  pd.block_table = d_bt.ptr;
  pd.token_to_seq = d_t2s.ptr;
  pd.positions = d_pos.ptr;
  pd.num_tokens = kM;
  pd.idx_heads = kIdxH;
  pd.max_blocks_per_seq = kVBlks;
  pd.block_size = kBs;
  pd.dcp_size = kDcp;
  pd.dcp_rank = 0;
  pd.virtual_dummy_block = kVBlks;
  pd.phys_dummy_block = kPBlks - 1;
  pd.norm_eps = 1e-6f;
  pd.weights_scale = 1.0f / std::sqrt(static_cast<float>(kIdxD * kIdxH));
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_dsa_indexer_prep_int8(&pd, st); },
                &us_prep))
    return false;

  OnecatMlaIndexInt8Desc id{};
  id.q_idx_fp16 = d_qidx.ptr;
  id.k_idx_cache_i8 = d_ki8.ptr;
  id.k_idx_scales_fp32 = d_ksc.ptr;
  id.q_weights_fp32 = d_qw.ptr;
  id.block_table = d_bt.ptr;
  id.token_to_seq = d_t2s.ptr;
  id.positions = d_pos.ptr;
  id.out_scores_fp16 = d_scores.ptr;
  id.out_owned_lb = d_olb.ptr;
  id.out_owned_counts = d_ocnt.ptr;
  id.num_seqs = 1;
  id.num_rows = kM;
  id.idx_heads = kIdxH;
  id.page_size_comp = kBs;
  id.max_blocks_per_seq = kVBlks;
  id.max_owned_blocks = kPBlks;
  id.ratio = 1;
  id.max_comp_len = kSeqLen;
  id.score_stride = kLocalTokens;
  id.dcp_size = kDcp;
  id.dcp_rank = 0;
  id.virtual_dummy_block = kVBlks;
  id.phys_dummy_block = kPBlks - 1;
  id.q_is_ag_layout = 0;
  if (!bench_us(
          sess, st, kWarm, kIters,
          [&]() { return onecat_attn_mla_index_score_int8_dcp(sess, &id, st); },
          &us_score))
    return false;

  OnecatMlaTopkLocalDesc tld{};
  tld.scores_fp16 = d_scores.ptr;
  tld.token_to_seq = d_t2s.ptr;
  tld.positions = d_pos.ptr;
  tld.owned_lb = d_olb.ptr;
  tld.owned_counts = d_ocnt.ptr;
  tld.out_pairs_u64 = d_pairs.ptr;
  tld.num_rows = kM;
  tld.score_stride = kLocalTokens;
  tld.max_owned_blocks = kPBlks;
  tld.page_size_comp = kBs;
  tld.ratio = 1;
  tld.elem_group_size = 1;
  tld.topk = kTopK;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_attn_mla_index_topk_local(&tld, st); },
                &us_tkl))
    return false;

  OnecatMlaTopkMergeDesc md{};
  md.gathered_pairs_u64 = d_pairs.ptr;
  md.out_topk_i32 = d_tk_out.ptr;
  md.num_rows = kM;
  md.dcp_size = kDcp;
  md.topk = kTopK;
  md.sort_ascending = 1;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_attn_mla_index_topk_merge(&md, st); },
                &us_tkm))
    return false;
  md.sort_ascending = 0;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_attn_mla_index_topk_merge(&md, st); },
                &us_tkm_unsorted))
    return false;

  OnecatDcpMqaKvWriteDesc wd{};
  wd.k_src_fp16 = d_qkv.ptr + kHq * kD;
  wd.v_src_fp16 = d_qkv.ptr + (kHq + kHkv) * kD;
  wd.k_cache = d_kc.ptr;
  wd.v_cache = d_vc.ptr;
  wd.k_scales = d_ks.ptr;
  wd.v_scales = d_vs.ptr;
  wd.block_table = d_bt.ptr;
  wd.token_to_seq = d_t2s.ptr;
  wd.positions = d_pos.ptr;
  wd.num_tokens = kM;
  wd.k_row_stride = (kHq + 2 * kHkv) * kD;
  wd.v_row_stride = (kHq + 2 * kHkv) * kD;
  wd.num_kv_heads = kHkv;
  wd.head_dim = kD;
  wd.max_blocks_per_seq = kVBlks;
  wd.block_size = kBs;
  wd.dcp_size = kDcp;
  wd.dcp_rank = 0;
  wd.virtual_dummy_block = kVBlks;
  wd.phys_dummy_block = kPBlks - 1;
  wd.kv_codec = ONECAT_KV_FP16;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_dcp_mqa_kv_write(&wd, st); },
                &us_kv_fp16))
    return false;

  wd.kv_codec = ONECAT_KV_FP8_E4M3;
  wd.fp8_amax_floor = 1e-10f;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_dcp_mqa_kv_write(&wd, st); },
                &us_kv_fp8))
    return false;

  OnecatDcpTokenSparseMqaDesc td{};
  td.q = d_qattn.ptr;
  td.k_cache = d_kc.ptr;
  td.v_cache = d_vc.ptr;
  td.k_scales = d_ks.ptr;
  td.v_scales = d_vs.ptr;
  td.block_table = d_bt.ptr;
  td.topk_tokens = d_tk_in.ptr;
  td.token_to_seq = d_t2s.ptr;
  td.seq_lens = d_sl.ptr;
  td.query_positions = d_pos.ptr;
  td.out_local = d_o_local.ptr;
  td.lse_local = d_lse_local.ptr;
  td.workspace = d_ws.ptr;
  td.workspace_bytes = d_ws.count;
  td.num_seqs = 1;
  td.num_tokens = kM;
  td.max_q_len = kM;
  td.top_k = kTopK;
  td.topk_stride = kTopK;
  td.max_blocks_per_seq = kVBlks;
  td.num_q_heads = kHq;
  td.num_kv_heads = kHkv;
  td.head_dim = kD;
  td.block_size = kBs;
  td.dcp_size = kDcp;
  td.dcp_rank = 0;
  td.virtual_dummy_block = kVBlks;
  td.phys_dummy_block = kPBlks - 1;
  td.q_is_ag_layout = 0;
  td.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kD));
  td.kv_codec = ONECAT_KV_FP8_E4M3;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_attn_dcp_token_sparse_mqa(&td, st); },
                &us_mqa))
    return false;

  OnecatDcpTokenSparseMqaDesc td_q16 = td;
  td_q16.q = d_qattn_ag.ptr;
  td_q16.out_local = d_o_local_ag.ptr;
  td_q16.lse_local = d_lse_local_ag.ptr;
  td_q16.q_is_ag_layout = 1;
  if (!bench_us(sess, st, kWarm, kIters,
                [&]() { return onecat_attn_dcp_token_sparse_mqa(&td_q16, st); },
                &us_mqa_q16))
    return false;

  const float total_layer_us = us_ln + us_prep + us_score + us_tkl +
                               us_tkm_unsorted + us_kv_fp8 + us_mqa_q16;
  std::printf("       [BENCH] layernorm_fp16         (M=4, H=3072)        %.2f us\n",
              us_ln);
  std::printf("       [BENCH] dsa_indexer_prep_int8  (M=4, H=4, DCP=4)    %.2f us\n",
              us_prep);
  std::printf("       [BENCH] mla_index_score_int8   (128K, M=4, H=4)     %.2f us\n",
              us_score);
  std::printf("       [BENCH] mla_index_topk_local   (32K, M=4, K=2048)   %.2f us\n",
              us_tkl);
  std::printf("       [BENCH] mla_index_topk_merge   (sort=1, DCP=4, M=4) %.2f us\n",
              us_tkm);
  std::printf("       [BENCH] mla_index_topk_merge   (sort=0, DCP=4, M=4) %.2f us\n",
              us_tkm_unsorted);
  std::printf("       [BENCH] dcp_mqa_kv_write FP16  (M=4, D=256, DCP=4)  %.2f us\n",
              us_kv_fp16);
  std::printf("       [BENCH] dcp_mqa_kv_write FP8   (M=4, D=256, DCP=4)  %.2f us\n",
              us_kv_fp8);
  std::printf("       [BENCH] dcp_token_sparse_mqa   (Q4 flat, K=2048)    %.2f us\n",
              us_mqa);
  std::printf("       [BENCH] dcp_token_sparse_mqa   (Q16 AG, K=2048,FP8) %.2f us\n",
              us_mqa_q16);
  std::printf(
      "       [BENCH] TOTAL DSA PIPELINE     %.2f us/layer (8 layers = %.3f ms)\n",
      total_layer_us, total_layer_us * 8.0f * 1e-3f);
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf(
        "[SKIP] No CUDA GPU detected; skipping test_dsa_indexer_prep.\n");
    return 0;
  }

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK) {
    std::printf(
        "=== 1Cat v2 SM70 DSA 4-Head Indexer & DCP MQA KV Write Suite on %s "
        "(SM %d.%d) ===\n",
        info.name, info.sm_major, info.sm_minor);
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  bool ok = true;
  ok &= test_layernorm_fp16(sess, st);
  ok &= test_dsa_indexer_prep_int8(sess, st);
  ok &= test_mla_indexer_v4_h4_and_regression(sess, st);
  ok &= test_dcp_mqa_kv_write_and_e2e_pipeline(sess, st);
  ok &= test_mcta_topk_local_and_unsorted_merge(sess, st);
  ok &= test_dcp_token_sparse_mqa_q16(sess, st);
  ok &= test_bench_128k_m4_dcp4(sess, st);

  onecat_session_destroy(sess);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr,
                 "[SUMMARY] test_dsa_indexer_prep FAILED (%d failures)\n",
                 g_failures);
    return 1;
  }
  std::printf("[SUMMARY] test_dsa_indexer_prep: ALL TESTS PASSED!\n");
  return 0;
}
