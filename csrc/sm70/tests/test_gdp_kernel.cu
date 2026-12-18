// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Standalone SM70 Gated DeltaProduct (GDP) CTest & Benchmark.
// Verifies exact mathematical parity against an independent CPU FP64 reference
// across decode, speculative verify (out_state_slots + aliasing + -1 skip),
// long & multi-sequence prefill, bit-exact prefix-cache splits, GQA, rank 1..5,
// both norm_before_gate modes, per-channel vs shared norm weights, strided
// views, general fallback shapes, and V100 latency benchmarks.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

namespace {

int g_failures = 0;

#define EXPECT_OK(expr)                                                \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d (%s)\n",     \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define EXPECT_CUDA(expr)                                              \
  do {                                                                 \
    cudaError_t _ce = (expr);                                          \
    if (_ce != cudaSuccess) {                                          \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__,       \
                   __LINE__, #expr, cudaGetErrorString(_ce));          \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define EXPECT_TRUE(cond, msg)                                         \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,   \
                   (msg));                                             \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

struct DiffStats {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double cos_sim = 1.0;
  size_t diff_elems = 0;
  size_t non_finite = 0;
};

uint16_t half_to_bits(__half h) {
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

__half bits_to_half(uint16_t bits) {
  __half h{};
  std::memcpy(&h, &bits, sizeof(h));
  return h;
}

DiffStats compare_fp16_strided_vs_f64(const std::vector<__half>& gpu,
                                      int32_t gpu_row_stride,
                                      const std::vector<double>& ref,
                                      int32_t rows, int32_t cols) {
  DiffStats s{};
  double d2 = 0.0;
  double r2 = 0.0;
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t c = 0; c < cols; ++c) {
      const float gv =
          __half2float(gpu[static_cast<size_t>(r) * gpu_row_stride + c]);
      const double rv = ref[static_cast<size_t>(r) * cols + c];
      if (!std::isfinite(gv) || !std::isfinite(rv)) {
        ++s.non_finite;
        continue;
      }
      const double d = std::fabs(static_cast<double>(gv) - rv);
      if (d > 0.0) ++s.diff_elems;
      if (d > s.max_abs) s.max_abs = d;
      d2 += d * d;
      r2 += rv * rv;
    }
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  return s;
}

DiffStats compare_f32_vs_f64(const std::vector<float>& gpu,
                             const std::vector<double>& ref) {
  DiffStats s{};
  double d2 = 0.0;
  double r2 = 0.0;
  const size_t n = std::min(gpu.size(), ref.size());
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(gpu[i]) || !std::isfinite(ref[i])) {
      ++s.non_finite;
      continue;
    }
    const double d = std::fabs(static_cast<double>(gpu[i]) - ref[i]);
    if (d > 0.0) ++s.diff_elems;
    if (d > s.max_abs) s.max_abs = d;
    d2 += d * d;
    r2 += ref[i] * ref[i];
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  return s;
}

DiffStats compare_fp16_exact(const std::vector<__half>& a,
                             const std::vector<__half>& b) {
  DiffStats s{};
  double d2 = 0.0;
  double a2 = 0.0;
  double r2 = 0.0;
  double dot = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const uint16_t ba = half_to_bits(a[i]);
    const uint16_t bb = half_to_bits(b[i]);
    const float fa = __half2float(a[i]);
    const float fb = __half2float(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
      ++s.non_finite;
      continue;
    }
    const double da = static_cast<double>(fa);
    const double db = static_cast<double>(fb);
    const double d = std::fabs(da - db);
    if (ba != bb) ++s.diff_elems;
    if (d > s.max_abs) s.max_abs = d;
    d2 += d * d;
    a2 += da * da;
    r2 += db * db;
    dot += da * db;
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  const double denom = std::sqrt(a2 * r2);
  s.cos_sim = (denom > 1e-18) ? (dot / denom) : ((d2 <= 1e-18) ? 1.0 : 0.0);
  return s;
}

DiffStats compare_f32_exact(const std::vector<float>& a,
                            const std::vector<float>& b) {
  DiffStats s{};
  double d2 = 0.0;
  double a2 = 0.0;
  double r2 = 0.0;
  double dot = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    uint32_t ba = 0;
    uint32_t bb = 0;
    std::memcpy(&ba, &a[i], sizeof(ba));
    std::memcpy(&bb, &b[i], sizeof(bb));
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      ++s.non_finite;
      continue;
    }
    const double da = static_cast<double>(a[i]);
    const double db = static_cast<double>(b[i]);
    const double d = std::fabs(da - db);
    if (ba != bb) ++s.diff_elems;
    if (d > s.max_abs) s.max_abs = d;
    d2 += d * d;
    a2 += da * da;
    r2 += db * db;
    dot += da * db;
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  const double denom = std::sqrt(a2 * r2);
  s.cos_sim = (denom > 1e-18) ? (dot / denom) : ((d2 <= 1e-18) ? 1.0 : 0.0);
  return s;
}

bool check_bound(const char* name, const DiffStats& s, double max_rel_l2,
                 double max_abs_lim) {
  const bool ok = (s.non_finite == 0) && (s.rel_l2 <= max_rel_l2) &&
                  (s.max_abs <= max_abs_lim);
  std::printf(
      "  [%s] %-42s relL2=%.6f (<=%.6f) maxAbs=%.6f (<=%.6f) diff=%zu nan=%zu\n",
      ok ? "PASS" : "FAIL", name, s.rel_l2, max_rel_l2, s.max_abs, max_abs_lim,
      s.diff_elems, s.non_finite);
  if (!ok) ++g_failures;
  return ok;
}

bool check_wy_parity(const char* name, const DiffStats& s, double max_abs_lim,
                     double min_cos) {
  const bool ok = (s.non_finite == 0) && (s.max_abs <= max_abs_lim) &&
                  (s.cos_sim >= min_cos);
  std::printf(
      "  [%s] %-42s maxAbs=%.6f (<=%.6f) cos=%.7f (>=%.7f) relL2=%.6f nan=%zu\n",
      ok ? "PASS" : "FAIL", name, s.max_abs, max_abs_lim, s.cos_sim, min_cos,
      s.rel_l2, s.non_finite);
  if (!ok) ++g_failures;
  return ok;
}

bool check_bit_exact(const char* name, const DiffStats& s) {
  const bool ok = (s.non_finite == 0) && (s.diff_elems == 0);
  std::printf("  [%s] %-42s diff=%zu maxAbs=%.6f nan=%zu (bit-exact)\n",
              ok ? "PASS" : "FAIL", name, s.diff_elems, s.max_abs,
              s.non_finite);
  if (!ok) ++g_failures;
  return ok;
}

// ============================================================================
// Independent CPU FP64 Reference for Gated DeltaProduct (GDP)
// ============================================================================

struct GdpCaseConfig {
  const char* name = "";
  int32_t num_seqs = 1;
  int32_t num_tokens = 1;
  int32_t max_slots = 4;
  int32_t num_k_heads = 6;
  int32_t num_v_heads = 6;
  int32_t k_head_dim = 128;
  int32_t v_head_dim = 64;
  int32_t householder_rank = 3;
  int32_t conv_kernel = 4;
  int32_t qkv_extra_stride = 0;
  int32_t z_extra_stride = 0;
  int32_t decay_extra_stride = 0;
  int32_t beta_extra_stride = 0;
  int32_t out_extra_stride = 0;
  float rms_eps = 1e-5f;
  float qk_l2_eps = 1e-6f;
  float decay_lower_bound = -10.0f;
  bool dt_bias_fp32 = true;
  bool use_dt_bias = true;
  bool use_conv_bias = false;
  bool norm_before_gate = false;
  bool per_channel_norm_weight = true;
  bool use_o_f32_scratch = false;
  bool nonzero_init_state = true;
  bool poison_pad_gate_z = false;
  std::vector<int32_t> query_start_loc;
  std::vector<int32_t> state_slots;
  std::vector<int32_t> out_state_slots;  // empty => nullptr (in-place)
  uint32_t seed = 42;
};

void gdp_cpu_ref_fp64(
    const GdpCaseConfig& cfg, const std::vector<__half>& qkv_raw,
    int32_t qkv_stride, const std::vector<__half>& gate_z, int32_t z_stride,
    const std::vector<__half>& decay_raw, int32_t decay_stride,
    const std::vector<__half>& beta_raw, int32_t beta_stride,
    const std::vector<__half>& conv_weight,
    const std::vector<__half>& conv_bias, const std::vector<float>& a_log,
    const std::vector<float>& dt_bias_f32,
    const std::vector<__half>& dt_bias_f16,
    const std::vector<__half>& o_norm_weight,
    std::vector<__half>& conv_state_ref, std::vector<double>& ssm_state_ref,
    std::vector<double>& out_ref) {
  const int32_t Dk = cfg.k_head_dim;
  const int32_t Dv = cfg.v_head_dim;
  const int32_t Hk = cfg.num_k_heads;
  const int32_t Hv = cfg.num_v_heads;
  const int32_t R = cfg.householder_rank;
  const int32_t K = cfg.conv_kernel;
  const int32_t state_len = K - 1;
  const int32_t q_dim = Hk * Dk;
  const int32_t k_dim = Hk * R * Dk;
  const int32_t v_dim = Hv * R * Dv;
  const int32_t conv_dim = q_dim + k_dim + v_dim;
  const int32_t out_dim = Hv * Dv;
  const int32_t gqa_ratio = Hv / Hk;
  const double eps_qk = (cfg.qk_l2_eps > 0.0f) ? cfg.qk_l2_eps : 1e-6;
  const double eps_rms = (cfg.rms_eps > 0.0f) ? cfg.rms_eps : 1e-5;
  const bool clamp_decay =
      std::isfinite(cfg.decay_lower_bound) && (cfg.decay_lower_bound < 0.0f);
  const bool has_out_slots = !cfg.out_state_slots.empty();

  out_ref.assign(static_cast<size_t>(cfg.num_tokens) * out_dim, 0.0);

  // Snapshot initial conv_state and ssm_state so cross-seq reads never alias.
  const std::vector<__half> init_conv = conv_state_ref;
  const std::vector<double> init_ssm = ssm_state_ref;

  std::vector<double> qkv_conv(conv_dim, 0.0);
  std::vector<double> q_norm(Dk, 0.0);
  std::vector<double> k_norm(Dk, 0.0);
  std::vector<double> o_head(Dv, 0.0);

  for (int32_t seq = 0; seq < cfg.num_seqs; ++seq) {
    const int32_t bos = cfg.query_start_loc[seq];
    const int32_t eos = cfg.query_start_loc[seq + 1];
    const int32_t slot = cfg.state_slots[seq];
    if (eos <= bos || slot < 0) {
      continue;
    }

    // Per-sequence working conv history (exact FP16 taps) and FP64 SSM state.
    std::vector<__half> cur_conv(
        static_cast<size_t>(conv_dim) * std::max(state_len, 1),
        __float2half_rn(0.0f));
    if (state_len > 0) {
      const size_t slot_off =
          static_cast<size_t>(slot) * conv_dim * state_len;
      std::copy(init_conv.begin() + slot_off,
                init_conv.begin() + slot_off +
                    static_cast<size_t>(conv_dim) * state_len,
                cur_conv.begin());
    }

    const size_t ssm_slot_elems = static_cast<size_t>(Hv) * Dv * Dk;
    std::vector<double> cur_ssm(
        init_ssm.begin() + static_cast<size_t>(slot) * ssm_slot_elems,
        init_ssm.begin() + static_cast<size_t>(slot + 1) * ssm_slot_elems);

    for (int32_t t = bos; t < eos; ++t) {
      // 1. Causal Conv1D + SiLU.
      for (int32_t c = 0; c < conv_dim; ++c) {
        const __half xh = qkv_raw[static_cast<size_t>(t) * qkv_stride + c];
        double acc = cfg.use_conv_bias
                         ? static_cast<double>(__half2float(conv_bias[c]))
                         : 0.0;
        for (int32_t j = 0; j < state_len; ++j) {
          const double h = static_cast<double>(
              __half2float(cur_conv[static_cast<size_t>(c) * state_len + j]));
          const double w = static_cast<double>(
              __half2float(conv_weight[static_cast<size_t>(c) * K + j]));
          acc += h * w;
        }
        acc += static_cast<double>(__half2float(xh)) *
               static_cast<double>(
                   __half2float(conv_weight[static_cast<size_t>(c) * K +
                                            state_len]));
        const double y = acc / (1.0 + std::exp(-acc));
        qkv_conv[c] = y;

        if (state_len > 0) {
          for (int32_t j = 0; j + 1 < state_len; ++j) {
            cur_conv[static_cast<size_t>(c) * state_len + j] =
                cur_conv[static_cast<size_t>(c) * state_len + j + 1];
          }
          cur_conv[static_cast<size_t>(c) * state_len + (state_len - 1)] = xh;
        }
      }

      if (has_out_slots && state_len > 0) {
        const int32_t oslot = cfg.out_state_slots[t];
        if (oslot >= 0) {
          const size_t dst_off =
              static_cast<size_t>(oslot) * conv_dim * state_len;
          std::copy(cur_conv.begin(),
                    cur_conv.begin() +
                        static_cast<size_t>(conv_dim) * state_len,
                    conv_state_ref.begin() + dst_off);
        }
      }

      // 2. GDP Rank-R Householder Recurrence + 3. Gated RMSNorm per head.
      for (int32_t vh = 0; vh < Hv; ++vh) {
        const int32_t kh = vh / gqa_ratio;
        const double d_raw = static_cast<double>(
            __half2float(decay_raw[static_cast<size_t>(t) * decay_stride + vh]));
        const double dt_b =
            !cfg.use_dt_bias
                ? 0.0
                : (cfg.dt_bias_fp32
                       ? static_cast<double>(dt_bias_f32[vh])
                       : static_cast<double>(__half2float(dt_bias_f16[vh])));
        const double x = d_raw + dt_b;
        const double sp = (x <= 20.0) ? std::log1p(std::exp(x)) : x;
        double g = -std::exp(static_cast<double>(a_log[vh])) * sp;
        if (clamp_decay) {
          g = std::max(g, static_cast<double>(cfg.decay_lower_bound));
        }
        const double decay_mul = std::exp(g);

        double* S = cur_ssm.data() + static_cast<size_t>(vh) * Dv * Dk;
        // Apply decay ONCE before r = 0.
        for (int32_t i = 0; i < Dv * Dk; ++i) {
          S[i] *= decay_mul;
        }

        // Rank-R Householder updates with ZERO decay on r >= 1.
        for (int32_t r = 0; r < R; ++r) {
          const int32_t k_off = q_dim + (kh * R + r) * Dk;
          const int32_t v_off = q_dim + k_dim + (vh * R + r) * Dv;
          double k_sq = 0.0;
          for (int32_t d = 0; d < Dk; ++d) {
            k_sq += qkv_conv[k_off + d] * qkv_conv[k_off + d];
          }
          const double k_inv = 1.0 / std::sqrt(k_sq + eps_qk);
          for (int32_t d = 0; d < Dk; ++d) {
            k_norm[d] = qkv_conv[k_off + d] * k_inv;
          }
          const double b_raw = static_cast<double>(__half2float(
              beta_raw[static_cast<size_t>(t) * beta_stride + vh * R + r]));
          const double beta_r = 1.0 / (1.0 + std::exp(-b_raw));
          for (int32_t vd = 0; vd < Dv; ++vd) {
            double* s_row = S + static_cast<size_t>(vd) * Dk;
            double dot_sk = 0.0;
            for (int32_t d = 0; d < Dk; ++d) {
              dot_sk += s_row[d] * k_norm[d];
            }
            const double delta = beta_r * (qkv_conv[v_off + vd] - dot_sk);
            for (int32_t d = 0; d < Dk; ++d) {
              s_row[d] += delta * k_norm[d];
            }
          }
        }

        // Readout ONCE after r = R - 1.
        const int32_t q_off = kh * Dk;
        double q_sq = 0.0;
        for (int32_t d = 0; d < Dk; ++d) {
          q_sq += qkv_conv[q_off + d] * qkv_conv[q_off + d];
        }
        const double q_inv =
            1.0 / (std::sqrt(q_sq + eps_qk) * std::sqrt(static_cast<double>(Dk)));
        for (int32_t d = 0; d < Dk; ++d) {
          q_norm[d] = qkv_conv[q_off + d] * q_inv;
        }
        for (int32_t vd = 0; vd < Dv; ++vd) {
          const double* s_row = S + static_cast<size_t>(vd) * Dk;
          double acc = 0.0;
          for (int32_t d = 0; d < Dk; ++d) {
            acc += s_row[d] * q_norm[d];
          }
          o_head[vd] = acc;
        }

        // Gated RMSNorm.
        double sq = 0.0;
        for (int32_t vd = 0; vd < Dv; ++vd) {
          const double z = static_cast<double>(__half2float(
              gate_z[static_cast<size_t>(t) * z_stride + vh * Dv + vd]));
          const double gz = z / (1.0 + std::exp(-z));
          const double val = cfg.norm_before_gate ? o_head[vd] : (o_head[vd] * gz);
          sq += val * val;
        }
        const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(Dv) + eps_rms);
        for (int32_t vd = 0; vd < Dv; ++vd) {
          const double z = static_cast<double>(__half2float(
              gate_z[static_cast<size_t>(t) * z_stride + vh * Dv + vd]));
          const double gz = z / (1.0 + std::exp(-z));
          const int32_t w_idx =
              cfg.per_channel_norm_weight ? (vh * Dv + vd) : vd;
          const double w =
              static_cast<double>(__half2float(o_norm_weight[w_idx]));
          const double y = cfg.norm_before_gate
                               ? ((o_head[vd] * rstd) * w * gz)
                               : ((o_head[vd] * gz) * rstd * w);
          out_ref[static_cast<size_t>(t) * out_dim + vh * Dv + vd] = y;
        }
      }

      if (has_out_slots) {
        const int32_t oslot = cfg.out_state_slots[t];
        if (oslot >= 0) {
          const size_t dst_off = static_cast<size_t>(oslot) * ssm_slot_elems;
          std::copy(cur_ssm.begin(), cur_ssm.end(),
                    ssm_state_ref.begin() + dst_off);
        }
      }
    }

    if (!has_out_slots) {
      if (state_len > 0) {
        const size_t dst_off =
            static_cast<size_t>(slot) * conv_dim * state_len;
        std::copy(cur_conv.begin(),
                  cur_conv.begin() +
                      static_cast<size_t>(conv_dim) * state_len,
                  conv_state_ref.begin() + dst_off);
      }
      const size_t dst_off = static_cast<size_t>(slot) * ssm_slot_elems;
      std::copy(cur_ssm.begin(), cur_ssm.end(),
                ssm_state_ref.begin() + dst_off);
    }
  }
}

// ============================================================================
// Reusable GPU Runner for a GdpCaseConfig
// ============================================================================

struct GdpRunOutputs {
  std::vector<__half> output;
  std::vector<__half> conv_state;
  std::vector<float> ssm_state;
  int32_t out_stride = 0;
};

bool run_gdp_case(OnecatSession sess, OnecatStream stream,
                  const GdpCaseConfig& cfg, double out_rel_tol,
                  double out_abs_tol, double state_rel_tol,
                  double state_abs_tol, GdpRunOutputs* saved_out = nullptr) {
  const int32_t Dk = cfg.k_head_dim;
  const int32_t Dv = cfg.v_head_dim;
  const int32_t Hk = cfg.num_k_heads;
  const int32_t Hv = cfg.num_v_heads;
  const int32_t R = cfg.householder_rank;
  const int32_t K = cfg.conv_kernel;
  const int32_t state_len = K - 1;
  const int32_t q_dim = Hk * Dk;
  const int32_t k_dim = Hk * R * Dk;
  const int32_t v_dim = Hv * R * Dv;
  const int32_t conv_dim = q_dim + k_dim + v_dim;
  const int32_t out_dim = Hv * Dv;
  const int32_t beta_dim = Hv * R;

  const int32_t qkv_stride = conv_dim + cfg.qkv_extra_stride;
  const int32_t z_stride = out_dim + cfg.z_extra_stride;
  const int32_t decay_stride = Hv + cfg.decay_extra_stride;
  const int32_t beta_stride = beta_dim + cfg.beta_extra_stride;
  const int32_t out_stride = out_dim + cfg.out_extra_stride;

  std::mt19937 rng(cfg.seed);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> alog_dist(-1.0f, 0.6f);
  std::uniform_real_distribution<float> dt_dist(-1.5f, 0.5f);
  std::uniform_real_distribution<float> nw_dist(0.5f, 1.5f);

  std::vector<__half> h_qkv(static_cast<size_t>(cfg.num_tokens) * qkv_stride);
  std::vector<__half> h_z(static_cast<size_t>(cfg.num_tokens) * z_stride);
  std::vector<__half> h_decay(
      static_cast<size_t>(cfg.num_tokens) * decay_stride);
  std::vector<__half> h_beta(
      static_cast<size_t>(cfg.num_tokens) * beta_stride);
  std::vector<__half> h_cw(static_cast<size_t>(conv_dim) * K);
  std::vector<__half> h_cb(conv_dim);
  std::vector<float> h_alog(Hv);
  std::vector<float> h_dt32(Hv);
  std::vector<__half> h_dt16(Hv);
  const int32_t nw_len = cfg.per_channel_norm_weight ? out_dim : Dv;
  std::vector<__half> h_nw(nw_len);

  for (auto& x : h_qkv) x = __float2half_rn(dist(rng));
  for (auto& x : h_z) x = __float2half_rn(dist(rng));
  for (auto& x : h_decay) x = __float2half_rn(dist(rng) * 2.0f);
  for (auto& x : h_beta) x = __float2half_rn(dist(rng) * 2.0f);
  for (auto& x : h_cw) x = __float2half_rn(wdist(rng));
  for (auto& x : h_cb) x = __float2half_rn(wdist(rng) * 0.25f);
  for (auto& x : h_alog) x = alog_dist(rng);
  for (int32_t h = 0; h < Hv; ++h) {
    h_dt32[h] = dt_dist(rng);
    h_dt16[h] = __float2half_rn(h_dt32[h]);
  }
  for (auto& x : h_nw) x = __float2half_rn(nw_dist(rng));

  if (cfg.poison_pad_gate_z) {
    const __half qnan = bits_to_half(0x7E00u);
    for (int32_t s = 0; s < cfg.num_seqs; ++s) {
      if (cfg.state_slots[s] < 0) {
        for (int32_t t = cfg.query_start_loc[s]; t < cfg.query_start_loc[s + 1];
             ++t) {
          for (int32_t c = 0; c < out_dim; ++c) {
            h_z[static_cast<size_t>(t) * z_stride + c] = qnan;
          }
        }
      }
    }
    const int32_t active_end = cfg.query_start_loc[cfg.num_seqs];
    for (int32_t t = active_end; t < cfg.num_tokens; ++t) {
      for (int32_t c = 0; c < out_dim; ++c) {
        h_z[static_cast<size_t>(t) * z_stride + c] = qnan;
      }
    }
  }

  const size_t conv_state_elems =
      static_cast<size_t>(cfg.max_slots) * conv_dim * std::max(state_len, 1);
  const size_t ssm_state_elems =
      static_cast<size_t>(cfg.max_slots) * Hv * Dv * Dk;

  std::vector<__half> h_conv_st(conv_state_elems, __float2half_rn(0.0f));
  std::vector<float> h_ssm_st(ssm_state_elems, 0.0f);
  if (cfg.nonzero_init_state) {
    if (state_len > 0) {
      for (auto& x : h_conv_st) x = __float2half_rn(dist(rng) * 0.5f);
    }
    for (auto& x : h_ssm_st) x = dist(rng) * 0.25f;
  }

  // CPU FP64 Reference.
  std::vector<__half> ref_conv_st = h_conv_st;
  std::vector<double> ref_ssm_st(ssm_state_elems);
  for (size_t i = 0; i < ssm_state_elems; ++i) {
    ref_ssm_st[i] = static_cast<double>(h_ssm_st[i]);
  }
  std::vector<double> ref_out;
  gdp_cpu_ref_fp64(cfg, h_qkv, qkv_stride, h_z, z_stride, h_decay, decay_stride,
                   h_beta, beta_stride, h_cw, h_cb, h_alog, h_dt32, h_dt16,
                   h_nw, ref_conv_st, ref_ssm_st, ref_out);

  // Device allocations & uploads.
  __half *d_qkv = nullptr, *d_z = nullptr, *d_decay = nullptr,
         *d_beta = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_dt16 = nullptr,
         *d_nw = nullptr, *d_conv_st = nullptr, *d_scratch = nullptr,
         *d_out = nullptr;
  float *d_alog = nullptr, *d_dt32 = nullptr, *d_ssm = nullptr,
        *d_of32 = nullptr;
  int32_t *d_slots = nullptr, *d_out_slots = nullptr, *d_qsl = nullptr;

  auto cleanup = [&]() {
    cudaFree(d_qkv);
    cudaFree(d_z);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_cw);
    cudaFree(d_cb);
    cudaFree(d_dt16);
    cudaFree(d_nw);
    cudaFree(d_conv_st);
    cudaFree(d_scratch);
    cudaFree(d_out);
    cudaFree(d_alog);
    cudaFree(d_dt32);
    cudaFree(d_ssm);
    cudaFree(d_of32);
    cudaFree(d_slots);
    cudaFree(d_out_slots);
    cudaFree(d_qsl);
  };

  EXPECT_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_z, h_z.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_decay, h_decay.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_beta, h_beta.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_cw, h_cw.size() * sizeof(__half)));
  if (cfg.use_conv_bias) {
    EXPECT_CUDA(cudaMalloc(&d_cb, h_cb.size() * sizeof(__half)));
  }
  EXPECT_CUDA(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
  if (cfg.use_dt_bias) {
    if (cfg.dt_bias_fp32) {
      EXPECT_CUDA(cudaMalloc(&d_dt32, h_dt32.size() * sizeof(float)));
    } else {
      EXPECT_CUDA(cudaMalloc(&d_dt16, h_dt16.size() * sizeof(__half)));
    }
  }
  EXPECT_CUDA(cudaMalloc(&d_nw, h_nw.size() * sizeof(__half)));
  if (state_len > 0) {
    EXPECT_CUDA(cudaMalloc(&d_conv_st, h_conv_st.size() * sizeof(__half)));
  }
  EXPECT_CUDA(cudaMalloc(&d_ssm, h_ssm_st.size() * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(&d_slots, cfg.state_slots.size() * sizeof(int32_t)));
  if (!cfg.out_state_slots.empty()) {
    EXPECT_CUDA(
        cudaMalloc(&d_out_slots, cfg.out_state_slots.size() * sizeof(int32_t)));
  }
  EXPECT_CUDA(cudaMalloc(&d_qsl, cfg.query_start_loc.size() * sizeof(int32_t)));
  EXPECT_CUDA(cudaMalloc(
      &d_scratch,
      static_cast<size_t>(cfg.num_tokens) * conv_dim * sizeof(__half)));
  if (cfg.use_o_f32_scratch) {
    EXPECT_CUDA(cudaMalloc(
        &d_of32, static_cast<size_t>(cfg.num_tokens) * out_dim * sizeof(float)));
  }
  const size_t out_elems = static_cast<size_t>(cfg.num_tokens) * out_stride;
  EXPECT_CUDA(cudaMalloc(&d_out, out_elems * sizeof(__half)));

  EXPECT_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_decay, h_decay.data(),
                         h_decay.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  if (cfg.use_conv_bias) {
    EXPECT_CUDA(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(__half),
                           cudaMemcpyHostToDevice));
  }
  EXPECT_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
  if (cfg.use_dt_bias) {
    if (cfg.dt_bias_fp32) {
      EXPECT_CUDA(cudaMemcpy(d_dt32, h_dt32.data(),
                             h_dt32.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
    } else {
      EXPECT_CUDA(cudaMemcpy(d_dt16, h_dt16.data(),
                             h_dt16.size() * sizeof(__half),
                             cudaMemcpyHostToDevice));
    }
  }
  EXPECT_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  if (state_len > 0) {
    EXPECT_CUDA(cudaMemcpy(d_conv_st, h_conv_st.data(),
                           h_conv_st.size() * sizeof(__half),
                           cudaMemcpyHostToDevice));
  }
  EXPECT_CUDA(cudaMemcpy(d_ssm, h_ssm_st.data(),
                         h_ssm_st.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_slots, cfg.state_slots.data(),
                         cfg.state_slots.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
  if (!cfg.out_state_slots.empty()) {
    EXPECT_CUDA(cudaMemcpy(d_out_slots, cfg.out_state_slots.data(),
                           cfg.out_state_slots.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice));
  }
  EXPECT_CUDA(cudaMemcpy(d_qsl, cfg.query_start_loc.data(),
                         cfg.query_start_loc.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemset(d_out, 0x5A, out_elems * sizeof(__half)));

  OnecatGdpStepDesc desc{};
  desc.qkv_raw = d_qkv;
  desc.gate_z = d_z;
  desc.decay_raw = d_decay;
  desc.beta_raw = d_beta;
  desc.conv_weight = d_cw;
  desc.conv_bias = d_cb;
  desc.a_log = d_alog;
  desc.dt_bias = cfg.use_dt_bias
                     ? (cfg.dt_bias_fp32 ? static_cast<const void*>(d_dt32)
                                         : static_cast<const void*>(d_dt16))
                     : nullptr;
  desc.o_norm_weight = d_nw;
  desc.conv_state = d_conv_st;
  desc.ssm_state = d_ssm;
  desc.state_slots = d_slots;
  desc.out_state_slots = d_out_slots;
  desc.query_start_loc = d_qsl;
  desc.qkv_conv_scratch = d_scratch;
  desc.o_f32_scratch = d_of32;
  desc.output = d_out;
  desc.num_seqs = cfg.num_seqs;
  desc.num_tokens = cfg.num_tokens;
  desc.num_k_heads = Hk;
  desc.num_v_heads = Hv;
  desc.k_head_dim = Dk;
  desc.v_head_dim = Dv;
  desc.householder_rank = R;
  desc.conv_kernel = K;
  desc.qkv_row_stride = (cfg.qkv_extra_stride > 0) ? qkv_stride : 0;
  desc.z_row_stride = (cfg.z_extra_stride > 0) ? z_stride : 0;
  desc.decay_row_stride = (cfg.decay_extra_stride > 0) ? decay_stride : 0;
  desc.beta_row_stride = (cfg.beta_extra_stride > 0) ? beta_stride : 0;
  desc.out_row_stride = (cfg.out_extra_stride > 0) ? out_stride : 0;
  desc.rms_eps = cfg.rms_eps;
  desc.qk_l2_eps = cfg.qk_l2_eps;
  desc.decay_lower_bound = cfg.decay_lower_bound;
  desc.dt_bias_fp32 = cfg.dt_bias_fp32;
  desc.norm_before_gate = cfg.norm_before_gate;
  desc.per_channel_norm_weight = cfg.per_channel_norm_weight;

  EXPECT_OK(onecat_gdp_forward(sess, &desc, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  std::vector<__half> gpu_out(out_elems);
  std::vector<__half> gpu_conv_st(h_conv_st.size(), __float2half_rn(0.0f));
  std::vector<float> gpu_ssm_st(h_ssm_st.size());
  EXPECT_CUDA(cudaMemcpy(gpu_out.data(), d_out, out_elems * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  if (state_len > 0) {
    EXPECT_CUDA(cudaMemcpy(gpu_conv_st.data(), d_conv_st,
                           h_conv_st.size() * sizeof(__half),
                           cudaMemcpyDeviceToHost));
  }
  EXPECT_CUDA(cudaMemcpy(gpu_ssm_st.data(), d_ssm,
                         h_ssm_st.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));

  cleanup();

  char label[96];
  std::snprintf(label, sizeof(label), "%s [output]", cfg.name);
  bool ok = check_bound(
      label,
      compare_fp16_strided_vs_f64(gpu_out, out_stride, ref_out, cfg.num_tokens,
                                  out_dim),
      out_rel_tol, out_abs_tol);

  std::snprintf(label, sizeof(label), "%s [ssm_state]", cfg.name);
  ok = check_bound(label, compare_f32_vs_f64(gpu_ssm_st, ref_ssm_st),
                   state_rel_tol, state_abs_tol) &&
       ok;

  if (state_len > 0) {
    std::snprintf(label, sizeof(label), "%s [conv_state]", cfg.name);
    ok = check_bit_exact(label, compare_fp16_exact(gpu_conv_st, ref_conv_st)) &&
         ok;
  }

  if (saved_out != nullptr) {
    saved_out->output = std::move(gpu_out);
    saved_out->conv_state = std::move(gpu_conv_st);
    saved_out->ssm_state = std::move(gpu_ssm_st);
    saved_out->out_stride = out_stride;
  }
  return ok;
}

// ============================================================================
// Bit-Exact Prefix-Cache Split & Spec-Verify vs Sequential Decode Parity
// ============================================================================

bool test_bit_exact_prefix_and_spec_parity(OnecatSession sess,
                                           OnecatStream stream) {
  std::printf("\n=== Test: Bit-Exact Prefix Split (512 == 300+212) & Spec Verify (4 == 4x1) ===\n");
  constexpr int32_t Hk = 6, Hv = 6, Dk = 128, Dv = 64, R = 3, K = 4;
  constexpr int32_t q_dim = Hk * Dk;
  constexpr int32_t k_dim = Hk * R * Dk;
  constexpr int32_t v_dim = Hv * R * Dv;
  constexpr int32_t conv_dim = q_dim + k_dim + v_dim;
  constexpr int32_t out_dim = Hv * Dv;
  constexpr int32_t beta_dim = Hv * R;
  constexpr int32_t T = 512;
  constexpr int32_t T1 = 300;
  constexpr int32_t T2 = T - T1;

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
  std::uniform_real_distribution<float> nw_dist(0.5f, 1.5f);

  std::vector<__half> h_qkv(static_cast<size_t>(T) * conv_dim);
  std::vector<__half> h_z(static_cast<size_t>(T) * out_dim);
  std::vector<__half> h_decay(static_cast<size_t>(T) * Hv);
  std::vector<__half> h_beta(static_cast<size_t>(T) * beta_dim);
  std::vector<__half> h_cw(static_cast<size_t>(conv_dim) * K);
  std::vector<float> h_alog(Hv);
  std::vector<float> h_dt(Hv);
  std::vector<__half> h_nw(out_dim);
  std::vector<__half> h_init_conv(static_cast<size_t>(conv_dim) * 3);
  std::vector<float> h_init_ssm(static_cast<size_t>(Hv) * Dv * Dk);

  for (auto& x : h_qkv) x = __float2half_rn(dist(rng));
  for (auto& x : h_z) x = __float2half_rn(dist(rng));
  for (auto& x : h_decay) x = __float2half_rn(dist(rng));
  for (auto& x : h_beta) x = __float2half_rn(dist(rng));
  for (auto& x : h_cw) x = __float2half_rn(dist(rng) * 0.5f);
  for (auto& x : h_alog) x = dist(rng);
  for (auto& x : h_dt) x = dist(rng) - 0.5f;
  for (auto& x : h_nw) x = __float2half_rn(nw_dist(rng));
  for (auto& x : h_init_conv) x = __float2half_rn(dist(rng) * 0.3f);
  for (auto& x : h_init_ssm) x = dist(rng) * 0.2f;

  // Device buffers for shared weights/inputs.
  __half *d_qkv = nullptr, *d_z = nullptr, *d_decay = nullptr,
         *d_beta = nullptr, *d_cw = nullptr, *d_nw = nullptr,
         *d_scratch = nullptr;
  float *d_alog = nullptr, *d_dt = nullptr;
  EXPECT_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_z, h_z.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_decay, h_decay.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_beta, h_beta.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_cw, h_cw.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_nw, h_nw.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_scratch, h_qkv.size() * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));

  EXPECT_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_decay, h_decay.data(),
                         h_decay.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float),
                         cudaMemcpyHostToDevice));

  // Allocate state pools (6 slots) and outputs for A (full 512) & B (300+212).
  __half *d_conv_a = nullptr, *d_conv_b = nullptr, *d_out_a = nullptr,
         *d_out_b = nullptr;
  float *d_ssm_a = nullptr, *d_ssm_b = nullptr;
  int32_t *d_slots = nullptr, *d_out_slots = nullptr, *d_qsl = nullptr;

  const size_t conv_slot_sz = static_cast<size_t>(conv_dim) * 3;
  const size_t ssm_slot_sz = static_cast<size_t>(Hv) * Dv * Dk;

  EXPECT_CUDA(cudaMalloc(&d_conv_a, 6 * conv_slot_sz * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_conv_b, 6 * conv_slot_sz * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_ssm_a, 6 * ssm_slot_sz * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(&d_ssm_b, 6 * ssm_slot_sz * sizeof(float)));
  EXPECT_CUDA(
      cudaMalloc(&d_out_a, static_cast<size_t>(T) * out_dim * sizeof(__half)));
  EXPECT_CUDA(
      cudaMalloc(&d_out_b, static_cast<size_t>(T) * out_dim * sizeof(__half)));
  EXPECT_CUDA(cudaMalloc(&d_slots, 4 * sizeof(int32_t)));
  EXPECT_CUDA(cudaMalloc(&d_out_slots, 4 * sizeof(int32_t)));
  EXPECT_CUDA(cudaMalloc(&d_qsl, 4 * sizeof(int32_t)));

  auto make_base_desc = [&](int32_t tok_off, int32_t n_tok, __half* c_st,
                            float* s_st, __half* out_p,
                            const int32_t* out_slots_p) {
    OnecatGdpStepDesc d{};
    d.qkv_raw = d_qkv + static_cast<size_t>(tok_off) * conv_dim;
    d.gate_z = d_z + static_cast<size_t>(tok_off) * out_dim;
    d.decay_raw = d_decay + static_cast<size_t>(tok_off) * Hv;
    d.beta_raw = d_beta + static_cast<size_t>(tok_off) * beta_dim;
    d.conv_weight = d_cw;
    d.conv_bias = nullptr;
    d.a_log = d_alog;
    d.dt_bias = d_dt;
    d.o_norm_weight = d_nw;
    d.conv_state = c_st;
    d.ssm_state = s_st;
    d.state_slots = d_slots;
    d.out_state_slots = out_slots_p;
    d.query_start_loc = d_qsl;
    d.qkv_conv_scratch = d_scratch;
    d.o_f32_scratch = nullptr;
    d.output = out_p;
    d.num_seqs = 1;
    d.num_tokens = n_tok;
    d.num_k_heads = Hk;
    d.num_v_heads = Hv;
    d.k_head_dim = Dk;
    d.v_head_dim = Dv;
    d.householder_rank = R;
    d.conv_kernel = K;
    d.rms_eps = 1e-5f;
    d.qk_l2_eps = 1e-6f;
    d.decay_lower_bound = -8.0f;
    d.dt_bias_fp32 = true;
    d.norm_before_gate = false;
    d.per_channel_norm_weight = true;
    return d;
  };

  // --- Part A1: Chunk-aligned 512 vs 304 + 208 prefix split (bit-exact) ---
  constexpr int32_t T1_aligned = 304;  // 19 * 16 (aligned to WY chunk C=16)
  constexpr int32_t T2_aligned = T - T1_aligned;
  EXPECT_CUDA(cudaMemcpy(d_conv_a, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv_b, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_a, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_b, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));

  int32_t slot0 = 0;
  int32_t qsl_full[2] = {0, T};
  EXPECT_CUDA(
      cudaMemcpy(d_slots, &slot0, sizeof(int32_t), cudaMemcpyHostToDevice));
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_full, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_full = make_base_desc(0, T, d_conv_a, d_ssm_a, d_out_a, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_full, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  int32_t qsl_a1[2] = {0, T1_aligned};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_a1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_a1 =
      make_base_desc(0, T1_aligned, d_conv_b, d_ssm_b, d_out_b, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_a1, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  int32_t qsl_a2[2] = {0, T2_aligned};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_a2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_a2 = make_base_desc(
      T1_aligned, T2_aligned, d_conv_b, d_ssm_b,
      d_out_b + static_cast<size_t>(T1_aligned) * out_dim, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_a2, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  std::vector<__half> out_a(static_cast<size_t>(T) * out_dim);
  std::vector<__half> out_b(static_cast<size_t>(T) * out_dim);
  std::vector<__half> conv_a(conv_slot_sz), conv_b(conv_slot_sz);
  std::vector<float> ssm_a(ssm_slot_sz), ssm_b(ssm_slot_sz);
  EXPECT_CUDA(cudaMemcpy(out_a.data(), d_out_a, out_a.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(out_b.data(), d_out_b, out_b.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_a.data(), d_conv_a, conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_b.data(), d_conv_b, conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_a.data(), d_ssm_a, ssm_slot_sz * sizeof(float),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_b.data(), d_ssm_b, ssm_slot_sz * sizeof(float),
                         cudaMemcpyDeviceToHost));

  bool ok = true;
  ok = check_bit_exact("PrefixSplit 512 vs 304+208 [output]",
                       compare_fp16_exact(out_a, out_b)) &&
       ok;
  ok = check_bit_exact("PrefixSplit 512 vs 304+208 [conv_state]",
                       compare_fp16_exact(conv_a, conv_b)) &&
       ok;
  ok = check_bit_exact("PrefixSplit 512 vs 304+208 [ssm_state]",
                       compare_f32_exact(ssm_a, ssm_b)) &&
       ok;

  // --- Part A2: Unaligned 512 vs 300 + 212 prefix split (WY HMMA parity) ---
  EXPECT_CUDA(cudaMemcpy(d_conv_b, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_b, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));
  int32_t qsl_p1[2] = {0, T1};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_p1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_p1 = make_base_desc(0, T1, d_conv_b, d_ssm_b, d_out_b, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_p1, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  int32_t qsl_p2[2] = {0, T2};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_p2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_p2 = make_base_desc(
      T1, T2, d_conv_b, d_ssm_b,
      d_out_b + static_cast<size_t>(T1) * out_dim, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_p2, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  EXPECT_CUDA(cudaMemcpy(out_b.data(), d_out_b, out_b.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_b.data(), d_conv_b, conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_b.data(), d_ssm_b, ssm_slot_sz * sizeof(float),
                         cudaMemcpyDeviceToHost));

  ok = check_wy_parity("PrefixSplit 512 vs 300+212 [output]",
                       compare_fp16_exact(out_a, out_b), 3e-3, 0.99999) &&
       ok;
  ok = check_bit_exact("PrefixSplit 512 vs 300+212 [conv_state]",
                       compare_fp16_exact(conv_a, conv_b)) &&
       ok;
  ok = check_wy_parity("PrefixSplit 512 vs 300+212 [ssm_state]",
                       compare_f32_exact(ssm_a, ssm_b), 3e-3, 0.99999) &&
       ok;

  // --- Part A3: Sub-64 sequential 48 vs 20 + 28 prefix split (bit-exact) ---
  constexpr int32_t TS = 48, TS1 = 20, TS2 = 28;
  EXPECT_CUDA(cudaMemcpy(d_conv_a, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv_b, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_a, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_b, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));
  int32_t qsl_s[2] = {0, TS}, qsl_s1[2] = {0, TS1}, qsl_s2[2] = {0, TS2};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_s, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_sfull =
      make_base_desc(0, TS, d_conv_a, d_ssm_a, d_out_a, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_sfull, stream));
  EXPECT_OK(onecat_stream_sync(stream));
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_s1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_sp1 =
      make_base_desc(0, TS1, d_conv_b, d_ssm_b, d_out_b, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_sp1, stream));
  EXPECT_OK(onecat_stream_sync(stream));
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_s2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_sp2 = make_base_desc(
      TS1, TS2, d_conv_b, d_ssm_b,
      d_out_b + static_cast<size_t>(TS1) * out_dim, nullptr);
  EXPECT_OK(onecat_gdp_forward(sess, &d_sp2, stream));
  EXPECT_OK(onecat_stream_sync(stream));
  std::vector<__half> sout_a(static_cast<size_t>(TS) * out_dim);
  std::vector<__half> sout_b(static_cast<size_t>(TS) * out_dim);
  EXPECT_CUDA(cudaMemcpy(sout_a.data(), d_out_a, sout_a.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(sout_b.data(), d_out_b, sout_b.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_a.data(), d_conv_a, conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_b.data(), d_conv_b, conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_a.data(), d_ssm_a, ssm_slot_sz * sizeof(float),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_b.data(), d_ssm_b, ssm_slot_sz * sizeof(float),
                         cudaMemcpyDeviceToHost));
  ok = check_bit_exact("PrefixSplit 48 vs 20+28 [output]",
                       compare_fp16_exact(sout_a, sout_b)) &&
       ok;
  ok = check_bit_exact("PrefixSplit 48 vs 20+28 [conv_state]",
                       compare_fp16_exact(conv_a, conv_b)) &&
       ok;
  ok = check_bit_exact("PrefixSplit 48 vs 20+28 [ssm_state]",
                       compare_f32_exact(ssm_a, ssm_b)) &&
       ok;

  // --- Part B: SpecVerify (M=4 with out_state_slots=[1,2,3,4], in=0) vs 4x1 Decode ---
  EXPECT_CUDA(cudaMemcpy(d_conv_a, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv_b, h_init_conv.data(),
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_a, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_b, h_init_ssm.data(),
                         ssm_slot_sz * sizeof(float), cudaMemcpyHostToDevice));

  int32_t qsl_v4[2] = {0, 4};
  int32_t oslots_v4[4] = {1, 2, 3, 4};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_v4, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_out_slots, oslots_v4, 4 * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
  OnecatGdpStepDesc d_v4 =
      make_base_desc(0, 4, d_conv_a, d_ssm_a, d_out_a, d_out_slots);
  EXPECT_OK(onecat_gdp_forward(sess, &d_v4, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  // Verify slot 0 was NOT modified by non-aliasing SpecVerify.
  std::vector<__half> slot0_conv_after(conv_slot_sz);
  std::vector<float> slot0_ssm_after(ssm_slot_sz);
  EXPECT_CUDA(cudaMemcpy(slot0_conv_after.data(), d_conv_a,
                         conv_slot_sz * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(slot0_ssm_after.data(), d_ssm_a,
                         ssm_slot_sz * sizeof(float), cudaMemcpyDeviceToHost));
  ok = check_bit_exact("SpecVerify non-alias slot0 untouched [conv]",
                       compare_fp16_exact(slot0_conv_after, h_init_conv)) &&
       ok;
  ok = check_bit_exact("SpecVerify non-alias slot0 untouched [ssm]",
                       compare_f32_exact(slot0_ssm_after, h_init_ssm)) &&
       ok;

  // Run 4 sequential M=1 decodes and compare EVERY step's output + snapshot!
  int32_t qsl_d1[2] = {0, 1};
  EXPECT_CUDA(
      cudaMemcpy(d_qsl, qsl_d1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
  std::vector<__half> v4_out(4 * out_dim);
  EXPECT_CUDA(cudaMemcpy(v4_out.data(), d_out_a, v4_out.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));

  for (int32_t step = 0; step < 4; ++step) {
    OnecatGdpStepDesc d_d1 = make_base_desc(
        step, 1, d_conv_b, d_ssm_b,
        d_out_b + static_cast<size_t>(step) * out_dim, nullptr);
    EXPECT_OK(onecat_gdp_forward(sess, &d_d1, stream));
    EXPECT_OK(onecat_stream_sync(stream));

    std::vector<__half> snap_conv(conv_slot_sz), dec_conv(conv_slot_sz);
    std::vector<float> snap_ssm(ssm_slot_sz), dec_ssm(ssm_slot_sz);
    EXPECT_CUDA(cudaMemcpy(snap_conv.data(),
                           d_conv_a + static_cast<size_t>(step + 1) * conv_slot_sz,
                           conv_slot_sz * sizeof(__half),
                           cudaMemcpyDeviceToHost));
    EXPECT_CUDA(cudaMemcpy(dec_conv.data(), d_conv_b,
                           conv_slot_sz * sizeof(__half),
                           cudaMemcpyDeviceToHost));
    EXPECT_CUDA(cudaMemcpy(snap_ssm.data(),
                           d_ssm_a + static_cast<size_t>(step + 1) * ssm_slot_sz,
                           ssm_slot_sz * sizeof(float),
                           cudaMemcpyDeviceToHost));
    EXPECT_CUDA(cudaMemcpy(dec_ssm.data(), d_ssm_b,
                           ssm_slot_sz * sizeof(float),
                           cudaMemcpyDeviceToHost));

    char lbl[96];
    std::snprintf(lbl, sizeof(lbl), "SpecVerify step %d vs 4xDecode [conv]", step);
    ok = check_bit_exact(lbl, compare_fp16_exact(snap_conv, dec_conv)) && ok;
    std::snprintf(lbl, sizeof(lbl), "SpecVerify step %d vs 4xDecode [ssm]", step);
    ok = check_bit_exact(lbl, compare_f32_exact(snap_ssm, dec_ssm)) && ok;
  }

  std::vector<__half> d4_out(4 * out_dim);
  EXPECT_CUDA(cudaMemcpy(d4_out.data(), d_out_b, d4_out.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost));
  ok = check_bit_exact("SpecVerify M=4 vs 4xDecode [output]",
                       compare_fp16_exact(v4_out, d4_out)) &&
       ok;

  cudaFree(d_qkv);
  cudaFree(d_z);
  cudaFree(d_decay);
  cudaFree(d_beta);
  cudaFree(d_cw);
  cudaFree(d_nw);
  cudaFree(d_scratch);
  cudaFree(d_alog);
  cudaFree(d_dt);
  cudaFree(d_conv_a);
  cudaFree(d_conv_b);
  cudaFree(d_ssm_a);
  cudaFree(d_ssm_b);
  cudaFree(d_out_a);
  cudaFree(d_out_b);
  cudaFree(d_slots);
  cudaFree(d_out_slots);
  cudaFree(d_qsl);
  return ok;
}

// ============================================================================
// Edge Cases & Error Validation
// ============================================================================

bool test_edge_cases(OnecatSession sess, OnecatStream stream) {
  std::printf("\n=== Test: Edge Cases & Argument Validation ===\n");
  EXPECT_TRUE(onecat_gdp_forward(sess, nullptr, stream) ==
                  ONECAT_ERR_INVALID_ARG,
              "null desc must return ONECAT_ERR_INVALID_ARG");

  OnecatGdpStepDesc empty{};
  empty.num_seqs = 0;
  empty.num_tokens = 0;
  empty.num_k_heads = 6;
  empty.num_v_heads = 6;
  empty.k_head_dim = 128;
  empty.v_head_dim = 64;
  empty.householder_rank = 3;
  empty.conv_kernel = 4;
  EXPECT_TRUE(onecat_gdp_forward(sess, &empty, stream) == ONECAT_OK,
              "zero tokens/seqs must return ONECAT_OK");

  OnecatGdpStepDesc bad_gqa = empty;
  bad_gqa.num_seqs = 1;
  bad_gqa.num_tokens = 1;
  bad_gqa.num_k_heads = 4;
  bad_gqa.num_v_heads = 6;
  EXPECT_TRUE(onecat_gdp_forward(sess, &bad_gqa, stream) ==
                  ONECAT_ERR_INVALID_ARG,
              "non-divisible GQA heads must return ONECAT_ERR_INVALID_ARG");

  std::printf("  [PASS] Edge cases & argument validation clean\n");
  return true;
}

// ============================================================================
// V100 Latency Benchmark (Target Hk=Hv=6, Dk=128, Dv=64, R=3, K=4)
// ============================================================================

bool benchmark_gdp_point(OnecatSession sess, OnecatStream stream,
                         const char* label, int32_t num_seqs,
                         int32_t seq_len, bool with_snapshots,
                         int32_t warmup_iters, int32_t timed_iters) {
  constexpr int32_t Hk = 6, Hv = 6, Dk = 128, Dv = 64, R = 3, K = 4;
  constexpr int32_t conv_dim = Hk * Dk + Hk * R * Dk + Hv * R * Dv;  // 4224
  constexpr int32_t out_dim = Hv * Dv;                               // 384
  constexpr int32_t beta_dim = Hv * R;                               // 18
  constexpr int32_t fused_qkvz_stride = conv_dim + out_dim;          // 4608
  constexpr int32_t fused_db_stride = Hv + beta_dim;                 // 24
  const int32_t num_tokens = num_seqs * seq_len;
  const int32_t max_slots =
      with_snapshots ? (num_seqs * (seq_len + 1)) : num_seqs;

  std::vector<int32_t> h_qsl(num_seqs + 1);
  std::vector<int32_t> h_slots(num_seqs);
  std::vector<int32_t> h_oslots(num_tokens);
  for (int32_t s = 0; s < num_seqs; ++s) {
    h_qsl[s] = s * seq_len;
    h_slots[s] = with_snapshots ? (s * (seq_len + 1)) : s;
    for (int32_t t = 0; t < seq_len; ++t) {
      h_oslots[s * seq_len + t] = h_slots[s] + 1 + t;
    }
  }
  h_qsl[num_seqs] = num_tokens;

  __half *d_qkvz = nullptr, *d_db = nullptr, *d_cw = nullptr, *d_nw = nullptr,
         *d_conv_st = nullptr, *d_scratch = nullptr, *d_out = nullptr;
  float *d_alog = nullptr, *d_dt = nullptr, *d_ssm = nullptr;
  int32_t *d_slots = nullptr, *d_oslots = nullptr, *d_qsl = nullptr;

  EXPECT_CUDA(cudaMalloc(
      &d_qkvz, static_cast<size_t>(num_tokens) * fused_qkvz_stride * 2));
  EXPECT_CUDA(cudaMalloc(
      &d_db, static_cast<size_t>(num_tokens) * fused_db_stride * 2));
  EXPECT_CUDA(cudaMalloc(&d_cw, static_cast<size_t>(conv_dim) * K * 2));
  EXPECT_CUDA(cudaMalloc(&d_nw, static_cast<size_t>(out_dim) * 2));
  EXPECT_CUDA(cudaMalloc(
      &d_conv_st, static_cast<size_t>(max_slots) * conv_dim * 3 * 2));
  EXPECT_CUDA(cudaMalloc(
      &d_scratch, static_cast<size_t>(num_tokens) * conv_dim * 2));
  EXPECT_CUDA(
      cudaMalloc(&d_out, static_cast<size_t>(num_tokens) * out_dim * 2));
  EXPECT_CUDA(cudaMalloc(&d_alog, Hv * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(&d_dt, Hv * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(
      &d_ssm, static_cast<size_t>(max_slots) * Hv * Dv * Dk * sizeof(float)));
  EXPECT_CUDA(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
  EXPECT_CUDA(cudaMalloc(&d_qsl, h_qsl.size() * sizeof(int32_t)));
  if (with_snapshots) {
    EXPECT_CUDA(cudaMalloc(&d_oslots, h_oslots.size() * sizeof(int32_t)));
    EXPECT_CUDA(cudaMemcpy(d_oslots, h_oslots.data(),
                           h_oslots.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice));
  }

  EXPECT_CUDA(cudaMemset(
      d_qkvz, 0, static_cast<size_t>(num_tokens) * fused_qkvz_stride * 2));
  EXPECT_CUDA(cudaMemset(
      d_db, 0, static_cast<size_t>(num_tokens) * fused_db_stride * 2));
  EXPECT_CUDA(cudaMemset(d_cw, 0, static_cast<size_t>(conv_dim) * K * 2));
  EXPECT_CUDA(cudaMemset(d_nw, 0, static_cast<size_t>(out_dim) * 2));
  EXPECT_CUDA(cudaMemset(
      d_conv_st, 0, static_cast<size_t>(max_slots) * conv_dim * 3 * 2));
  EXPECT_CUDA(cudaMemset(d_alog, 0, Hv * sizeof(float)));
  EXPECT_CUDA(cudaMemset(d_dt, 0, Hv * sizeof(float)));
  EXPECT_CUDA(cudaMemset(
      d_ssm, 0, static_cast<size_t>(max_slots) * Hv * Dv * Dk * sizeof(float)));
  EXPECT_CUDA(cudaMemcpy(d_slots, h_slots.data(),
                         h_slots.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_qsl, h_qsl.data(), h_qsl.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice));

  OnecatGdpStepDesc desc{};
  desc.qkv_raw = d_qkvz;
  desc.gate_z = d_qkvz + conv_dim;
  desc.decay_raw = d_db;
  desc.beta_raw = d_db + Hv;
  desc.conv_weight = d_cw;
  desc.conv_bias = nullptr;
  desc.a_log = d_alog;
  desc.dt_bias = d_dt;
  desc.o_norm_weight = d_nw;
  desc.conv_state = d_conv_st;
  desc.ssm_state = d_ssm;
  desc.state_slots = d_slots;
  desc.out_state_slots = d_oslots;
  desc.query_start_loc = d_qsl;
  desc.qkv_conv_scratch = d_scratch;
  desc.o_f32_scratch = nullptr;
  desc.output = d_out;
  desc.num_seqs = num_seqs;
  desc.num_tokens = num_tokens;
  desc.num_k_heads = Hk;
  desc.num_v_heads = Hv;
  desc.k_head_dim = Dk;
  desc.v_head_dim = Dv;
  desc.householder_rank = R;
  desc.conv_kernel = K;
  desc.qkv_row_stride = fused_qkvz_stride;
  desc.z_row_stride = fused_qkvz_stride;
  desc.decay_row_stride = fused_db_stride;
  desc.beta_row_stride = fused_db_stride;
  desc.out_row_stride = out_dim;
  desc.rms_eps = 1e-5f;
  desc.qk_l2_eps = 1e-6f;
  desc.decay_lower_bound = -10.0f;
  desc.dt_bias_fp32 = true;
  desc.norm_before_gate = false;
  desc.per_channel_norm_weight = true;

  for (int32_t i = 0; i < warmup_iters; ++i) {
    EXPECT_OK(onecat_gdp_forward(sess, &desc, stream));
  }
  EXPECT_OK(onecat_stream_sync(stream));

  OnecatEvent ev_start = nullptr, ev_stop = nullptr;
  EXPECT_OK(onecat_event_create(sess, true, &ev_start));
  EXPECT_OK(onecat_event_create(sess, true, &ev_stop));
  EXPECT_OK(onecat_event_record(ev_start, stream));
  for (int32_t i = 0; i < timed_iters; ++i) {
    EXPECT_OK(onecat_gdp_forward(sess, &desc, stream));
  }
  EXPECT_OK(onecat_event_record(ev_stop, stream));
  EXPECT_OK(onecat_event_sync(ev_stop));

  float elapsed_us = 0.0f;
  EXPECT_OK(onecat_event_elapsed_us(ev_start, ev_stop, &elapsed_us));
  const double avg_us = static_cast<double>(elapsed_us) / timed_iters;
  std::printf("  [BENCH] %-36s  avg = %8.2f us  (%d iters)\n", label, avg_us,
              timed_iters);

  onecat_event_destroy(ev_start);
  onecat_event_destroy(ev_stop);
  cudaFree(d_qkvz);
  cudaFree(d_db);
  cudaFree(d_cw);
  cudaFree(d_nw);
  cudaFree(d_conv_st);
  cudaFree(d_scratch);
  cudaFree(d_out);
  cudaFree(d_alog);
  cudaFree(d_dt);
  cudaFree(d_ssm);
  cudaFree(d_slots);
  cudaFree(d_oslots);
  cudaFree(d_qsl);
  return true;
}

// ============================================================================
// Chunkwise Parallel WY HMMA884 GDP Prefill vs Sequential GPU Recurrence
// ============================================================================

bool run_wy_vs_seq_case(OnecatSession sess, OnecatStream stream,
                        const char* name, const std::vector<int32_t>& seq_lens,
                        float decay_lower_bound, bool use_o_f32_scratch,
                        bool dt_bias_fp32, bool strided, uint32_t seed) {
  constexpr int32_t Hk = 6, Hv = 6, Dk = 128, Dv = 64, R = 3, K = 4;
  constexpr int32_t conv_dim = Hk * Dk + Hk * R * Dk + Hv * R * Dv;
  constexpr int32_t out_dim = Hv * Dv;
  constexpr int32_t beta_dim = Hv * R;

  const int32_t num_seqs = static_cast<int32_t>(seq_lens.size());
  std::vector<int32_t> h_qsl(num_seqs + 1, 0);
  std::vector<int32_t> h_slots(num_seqs);
  for (int32_t s = 0; s < num_seqs; ++s) {
    h_qsl[s + 1] = h_qsl[s] + seq_lens[s];
    h_slots[s] = s;
  }
  const int32_t T = h_qsl[num_seqs];
  const int32_t qkv_stride = strided ? (conv_dim + out_dim) : conv_dim;
  const int32_t z_stride = strided ? (conv_dim + out_dim) : out_dim;
  const int32_t decay_stride = strided ? (Hv + beta_dim) : Hv;
  const int32_t beta_stride = strided ? (Hv + beta_dim) : beta_dim;
  const int32_t out_stride = strided ? (out_dim + 16) : out_dim;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
  std::uniform_real_distribution<float> nw_dist(0.5f, 1.5f);

  std::vector<__half> h_qkv(static_cast<size_t>(T) * qkv_stride);
  std::vector<__half> h_z(static_cast<size_t>(T) * z_stride);
  std::vector<__half> h_decay(static_cast<size_t>(T) * decay_stride);
  std::vector<__half> h_beta(static_cast<size_t>(T) * beta_stride);
  std::vector<__half> h_cw(static_cast<size_t>(conv_dim) * K);
  std::vector<float> h_alog(Hv), h_dt_f32(Hv);
  std::vector<__half> h_dt_f16(Hv), h_nw(out_dim);
  const size_t conv_slot_sz = static_cast<size_t>(conv_dim) * 3;
  const size_t ssm_slot_sz = static_cast<size_t>(Hv) * Dv * Dk;
  std::vector<__half> h_init_conv(static_cast<size_t>(num_seqs) * conv_slot_sz);
  std::vector<float> h_init_ssm(static_cast<size_t>(num_seqs) * ssm_slot_sz);

  for (auto& x : h_qkv) x = __float2half_rn(dist(rng));
  for (auto& x : h_z) x = __float2half_rn(dist(rng));
  for (auto& x : h_decay) x = __float2half_rn(dist(rng));
  for (auto& x : h_beta) x = __float2half_rn(dist(rng));
  for (auto& x : h_cw) x = __float2half_rn(dist(rng) * 0.5f);
  for (auto& x : h_alog) x = dist(rng);
  for (int32_t i = 0; i < Hv; ++i) {
    h_dt_f32[i] = dist(rng) - 0.5f;
    h_dt_f16[i] = __float2half_rn(h_dt_f32[i]);
  }
  for (auto& x : h_nw) x = __float2half_rn(nw_dist(rng));
  for (auto& x : h_init_conv) x = __float2half_rn(dist(rng) * 0.3f);
  for (auto& x : h_init_ssm) x = dist(rng) * 0.25f;

  __half *d_qkv = nullptr, *d_z = nullptr, *d_decay = nullptr,
         *d_beta = nullptr, *d_cw = nullptr, *d_nw = nullptr,
         *d_dt_f16 = nullptr, *d_scratch = nullptr, *d_conv_wy = nullptr,
         *d_conv_seq = nullptr, *d_out_wy = nullptr, *d_out_seq = nullptr;
  float *d_alog = nullptr, *d_dt_f32 = nullptr, *d_ssm_wy = nullptr,
        *d_ssm_seq = nullptr, *d_of32 = nullptr;
  int32_t *d_slots = nullptr, *d_qsl = nullptr;

  EXPECT_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_z, h_z.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_decay, h_decay.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_beta, h_beta.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_cw, h_cw.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_nw, h_nw.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_alog, h_alog.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_dt_f32, h_dt_f32.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_dt_f16, h_dt_f16.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_scratch, static_cast<size_t>(T) * conv_dim * 2));
  EXPECT_CUDA(cudaMalloc(&d_conv_wy, h_init_conv.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_conv_seq, h_init_conv.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_ssm_wy, h_init_ssm.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_ssm_seq, h_init_ssm.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_out_wy, static_cast<size_t>(T) * out_stride * 2));
  EXPECT_CUDA(cudaMalloc(&d_out_seq, static_cast<size_t>(T) * out_stride * 2));
  if (use_o_f32_scratch) {
    EXPECT_CUDA(cudaMalloc(&d_of32, static_cast<size_t>(T) * out_dim * 4));
  }
  EXPECT_CUDA(cudaMalloc(&d_slots, h_slots.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_qsl, h_qsl.size() * 4));

  EXPECT_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_decay, h_decay.data(), h_decay.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_dt_f32, h_dt_f32.data(), h_dt_f32.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_dt_f16, h_dt_f16.data(), h_dt_f16.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv_wy, h_init_conv.data(), h_init_conv.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv_seq, h_init_conv.data(), h_init_conv.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_wy, h_init_ssm.data(), h_init_ssm.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm_seq, h_init_ssm.data(), h_init_ssm.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_qsl, h_qsl.data(), h_qsl.size() * 4, cudaMemcpyHostToDevice));

  OnecatGdpStepDesc desc{};
  desc.qkv_raw = d_qkv;
  desc.gate_z = d_z;
  desc.decay_raw = d_decay;
  desc.beta_raw = d_beta;
  desc.conv_weight = d_cw;
  desc.conv_bias = nullptr;
  desc.a_log = d_alog;
  desc.dt_bias = dt_bias_fp32 ? static_cast<const void*>(d_dt_f32)
                              : static_cast<const void*>(d_dt_f16);
  desc.o_norm_weight = d_nw;
  desc.conv_state = d_conv_wy;
  desc.ssm_state = d_ssm_wy;
  desc.state_slots = d_slots;
  desc.out_state_slots = nullptr;
  desc.query_start_loc = d_qsl;
  desc.qkv_conv_scratch = d_scratch;
  desc.o_f32_scratch = d_of32;
  desc.output = d_out_wy;
  desc.num_seqs = num_seqs;
  desc.num_tokens = T;
  desc.num_k_heads = Hk;
  desc.num_v_heads = Hv;
  desc.k_head_dim = Dk;
  desc.v_head_dim = Dv;
  desc.householder_rank = R;
  desc.conv_kernel = K;
  desc.qkv_row_stride = qkv_stride;
  desc.z_row_stride = z_stride;
  desc.decay_row_stride = decay_stride;
  desc.beta_row_stride = beta_stride;
  desc.out_row_stride = out_stride;
  desc.rms_eps = 1e-5f;
  desc.qk_l2_eps = 1e-6f;
  desc.decay_lower_bound = decay_lower_bound;
  desc.dt_bias_fp32 = dt_bias_fp32;
  desc.norm_before_gate = false;
  desc.per_channel_norm_weight = true;

  // Chunkwise Parallel WY HMMA884 Prefill (with session workspace).
  EXPECT_OK(onecat_gdp_forward(sess, &desc, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  // Sequential GPU Reference (sess == nullptr forces gdp_recurrence_vec_kernel).
  OnecatGdpStepDesc desc_seq = desc;
  desc_seq.conv_state = d_conv_seq;
  desc_seq.ssm_state = d_ssm_seq;
  desc_seq.output = d_out_seq;
  EXPECT_OK(onecat_gdp_forward(nullptr, &desc_seq, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  std::vector<__half> out_wy_raw(static_cast<size_t>(T) * out_stride);
  std::vector<__half> out_seq_raw(static_cast<size_t>(T) * out_stride);
  std::vector<__half> out_wy(static_cast<size_t>(T) * out_dim);
  std::vector<__half> out_seq(static_cast<size_t>(T) * out_dim);
  std::vector<__half> conv_wy(h_init_conv.size()), conv_seq(h_init_conv.size());
  std::vector<float> ssm_wy(h_init_ssm.size()), ssm_seq(h_init_ssm.size());
  EXPECT_CUDA(cudaMemcpy(out_wy_raw.data(), d_out_wy, out_wy_raw.size() * 2, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(out_seq_raw.data(), d_out_seq, out_seq_raw.size() * 2, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_wy.data(), d_conv_wy, conv_wy.size() * 2, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(conv_seq.data(), d_conv_seq, conv_seq.size() * 2, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_wy.data(), d_ssm_wy, ssm_wy.size() * 4, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(ssm_seq.data(), d_ssm_seq, ssm_seq.size() * 4, cudaMemcpyDeviceToHost));
  for (int32_t t = 0; t < T; ++t) {
    std::memcpy(&out_wy[static_cast<size_t>(t) * out_dim],
                &out_wy_raw[static_cast<size_t>(t) * out_stride],
                static_cast<size_t>(out_dim) * sizeof(__half));
    std::memcpy(&out_seq[static_cast<size_t>(t) * out_dim],
                &out_seq_raw[static_cast<size_t>(t) * out_stride],
                static_cast<size_t>(out_dim) * sizeof(__half));
  }

  char lbl[96];
  bool ok = true;
  std::snprintf(lbl, sizeof(lbl), "%s [output]", name);
  ok = check_wy_parity(lbl, compare_fp16_exact(out_wy, out_seq), 3e-3, 0.99999) && ok;
  std::snprintf(lbl, sizeof(lbl), "%s [ssm_state]", name);
  ok = check_wy_parity(lbl, compare_f32_exact(ssm_wy, ssm_seq), 3e-3, 0.99999) && ok;
  std::snprintf(lbl, sizeof(lbl), "%s [conv_state]", name);
  ok = check_bit_exact(lbl, compare_fp16_exact(conv_wy, conv_seq)) && ok;

  cudaFree(d_qkv);
  cudaFree(d_z);
  cudaFree(d_decay);
  cudaFree(d_beta);
  cudaFree(d_cw);
  cudaFree(d_nw);
  cudaFree(d_alog);
  cudaFree(d_dt_f32);
  cudaFree(d_dt_f16);
  cudaFree(d_scratch);
  cudaFree(d_conv_wy);
  cudaFree(d_conv_seq);
  cudaFree(d_ssm_wy);
  cudaFree(d_ssm_seq);
  cudaFree(d_out_wy);
  cudaFree(d_out_seq);
  if (d_of32 != nullptr) cudaFree(d_of32);
  cudaFree(d_slots);
  cudaFree(d_qsl);
  return ok;
}

bool test_gdp_chunk_wy_vs_sequential(OnecatSession sess, OnecatStream stream) {
  std::printf(
      "\n=== Test: Chunkwise Parallel WY HMMA884 GDP vs Sequential GPU ===\n");
  bool ok = true;
  ok = run_wy_vs_seq_case(sess, stream, "WY T=64 clamp=-10", {64}, -10.0f,
                          false, true, false, 8101) &&
       ok;
  ok = run_wy_vs_seq_case(sess, stream, "WY T=128 clamp=off oF32", {128}, 0.0f,
                          true, true, false, 8102) &&
       ok;
  ok = run_wy_vs_seq_case(sess, stream, "WY T=512 clamp=-8", {512}, -8.0f,
                          false, true, false, 8103) &&
       ok;
  ok = run_wy_vs_seq_case(sess, stream, "WY T=4096 tiled clamp=-10", {4096},
                          -10.0f, false, true, false, 8104) &&
       ok;
  ok = run_wy_vs_seq_case(sess, stream, "WY MultiSeq [137,29,300] strided",
                          {137, 29, 300}, -6.0f, false, false, true, 8105) &&
       ok;
  return ok;
}

bool benchmark_gdp_wy_vs_seq(OnecatSession sess, OnecatStream stream,
                             int32_t seq_len, int32_t warmup_iters,
                             int32_t timed_iters) {
  constexpr int32_t Hk = 6, Hv = 6, Dk = 128, Dv = 64, R = 3, K = 4;
  constexpr int32_t conv_dim = Hk * Dk + Hk * R * Dk + Hv * R * Dv;
  constexpr int32_t out_dim = Hv * Dv;
  constexpr int32_t beta_dim = Hv * R;
  const int32_t qkvz_stride = conv_dim + out_dim;
  const int32_t db_stride = Hv + beta_dim;

  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<__half> h_qkvz(static_cast<size_t>(seq_len) * qkvz_stride);
  std::vector<__half> h_db(static_cast<size_t>(seq_len) * db_stride);
  std::vector<__half> h_cw(static_cast<size_t>(conv_dim) * K);
  std::vector<__half> h_nw(out_dim);
  std::vector<__half> h_conv(static_cast<size_t>(conv_dim) * 3);
  std::vector<float> h_alog(Hv), h_dt(Hv), h_ssm(static_cast<size_t>(Hv) * Dv * Dk);
  for (auto& x : h_qkvz) x = __float2half_rn(dist(rng));
  for (auto& x : h_db) x = __float2half_rn(dist(rng));
  for (auto& x : h_cw) x = __float2half_rn(dist(rng) * 0.5f);
  for (auto& x : h_nw) x = __float2half_rn(1.0f);
  for (auto& x : h_conv) x = __float2half_rn(dist(rng) * 0.3f);
  for (auto& x : h_alog) x = -0.5f;
  for (auto& x : h_dt) x = -0.5f;
  for (auto& x : h_ssm) x = dist(rng) * 0.25f;

  int32_t h_slots[1] = {0};
  int32_t h_qsl[2] = {0, seq_len};
  __half *d_qkvz = nullptr, *d_db = nullptr, *d_cw = nullptr, *d_nw = nullptr,
         *d_conv = nullptr, *d_scratch = nullptr, *d_out = nullptr;
  float *d_alog = nullptr, *d_dt = nullptr, *d_ssm = nullptr;
  int32_t *d_slots = nullptr, *d_qsl = nullptr;

  EXPECT_CUDA(cudaMalloc(&d_qkvz, h_qkvz.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_db, h_db.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_cw, h_cw.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_nw, h_nw.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_conv, h_conv.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_scratch, static_cast<size_t>(seq_len) * conv_dim * 2));
  EXPECT_CUDA(cudaMalloc(&d_out, static_cast<size_t>(seq_len) * out_dim * 2));
  EXPECT_CUDA(cudaMalloc(&d_alog, h_alog.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_dt, h_dt.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_ssm, h_ssm.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_slots, sizeof(h_slots)));
  EXPECT_CUDA(cudaMalloc(&d_qsl, sizeof(h_qsl)));

  EXPECT_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ssm, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_qsl, h_qsl, sizeof(h_qsl), cudaMemcpyHostToDevice));

  OnecatGdpStepDesc desc{};
  desc.qkv_raw = d_qkvz;
  desc.gate_z = d_qkvz + conv_dim;
  desc.decay_raw = d_db;
  desc.beta_raw = d_db + Hv;
  desc.conv_weight = d_cw;
  desc.conv_bias = nullptr;
  desc.a_log = d_alog;
  desc.dt_bias = d_dt;
  desc.o_norm_weight = d_nw;
  desc.conv_state = d_conv;
  desc.ssm_state = d_ssm;
  desc.state_slots = d_slots;
  desc.out_state_slots = nullptr;
  desc.query_start_loc = d_qsl;
  desc.qkv_conv_scratch = d_scratch;
  desc.o_f32_scratch = nullptr;
  desc.output = d_out;
  desc.num_seqs = 1;
  desc.num_tokens = seq_len;
  desc.num_k_heads = Hk;
  desc.num_v_heads = Hv;
  desc.k_head_dim = Dk;
  desc.v_head_dim = Dv;
  desc.householder_rank = R;
  desc.conv_kernel = K;
  desc.qkv_row_stride = qkvz_stride;
  desc.z_row_stride = qkvz_stride;
  desc.decay_row_stride = db_stride;
  desc.beta_row_stride = db_stride;
  desc.out_row_stride = out_dim;
  desc.rms_eps = 1e-5f;
  desc.qk_l2_eps = 1e-6f;
  desc.decay_lower_bound = -10.0f;
  desc.dt_bias_fp32 = true;
  desc.norm_before_gate = false;
  desc.per_channel_norm_weight = true;

  auto time_path = [&](OnecatSession run_sess, double* out_ms) -> bool {
    for (int32_t i = 0; i < warmup_iters; ++i) {
      EXPECT_OK(onecat_gdp_forward(run_sess, &desc, stream));
    }
    EXPECT_OK(onecat_stream_sync(stream));
    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    EXPECT_OK(onecat_event_create(sess, true, &ev0));
    EXPECT_OK(onecat_event_create(sess, true, &ev1));
    EXPECT_OK(onecat_event_record(ev0, stream));
    for (int32_t i = 0; i < timed_iters; ++i) {
      EXPECT_OK(onecat_gdp_forward(run_sess, &desc, stream));
    }
    EXPECT_OK(onecat_event_record(ev1, stream));
    EXPECT_OK(onecat_event_sync(ev1));
    float us = 0.0f;
    EXPECT_OK(onecat_event_elapsed_us(ev0, ev1, &us));
    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
    *out_ms = static_cast<double>(us) / (1000.0 * timed_iters);
    return true;
  };

  double wy_ms = 0.0, seq_ms = 0.0;
  bool ok = time_path(sess, &wy_ms) && time_path(nullptr, &seq_ms);
  if (ok) {
    std::printf(
        "  [BENCH] Prefill T=%d (Hv=6 R=3 non-zero): WY=%.3f ms vs Seq=%.3f ms "
        "(speedup=%.2fx, %d iters)\n",
        seq_len, wy_ms, seq_ms, (wy_ms > 0.0) ? (seq_ms / wy_ms) : 0.0,
        timed_iters);
  }

  cudaFree(d_qkvz);
  cudaFree(d_db);
  cudaFree(d_cw);
  cudaFree(d_nw);
  cudaFree(d_conv);
  cudaFree(d_scratch);
  cudaFree(d_out);
  cudaFree(d_alog);
  cudaFree(d_dt);
  cudaFree(d_ssm);
  cudaFree(d_slots);
  cudaFree(d_qsl);
  return ok;
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA device available for test_gdp_kernel\n");
    return 1;
  }

  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK ||
      onecat_stream_create(sess, 0, &stream) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to initialize OnecatSession/Stream: %s\n",
                 onecat_last_error());
    return 1;
  }

  std::printf("=== SM70 Gated DeltaProduct (GDP) Correctness Suite ===\n");

  // 1. Target TP4 Decode (M=1) with fused strided views & decay lower bound.
  {
    GdpCaseConfig cfg;
    cfg.name = "Decode M=1 strided H6 Dk128 Dv64 R3";
    cfg.num_seqs = 1;
    cfg.num_tokens = 1;
    cfg.max_slots = 4;
    cfg.qkv_extra_stride = 384;   // Fused wqkv_gate stride = 4608
    cfg.z_extra_stride = 4224;    // Fused wqkv_gate stride = 4608
    cfg.decay_extra_stride = 18;  // Fused w_decay_beta stride = 24
    cfg.beta_extra_stride = 6;    // Fused w_decay_beta stride = 24
    cfg.out_extra_stride = 16;    // Non-packed output stride
    cfg.decay_lower_bound = -6.0f;
    cfg.query_start_loc = {0, 1};
    cfg.state_slots = {2};
    cfg.seed = 101;
    run_gdp_case(sess, stream, cfg, 5e-3, 1.5e-2, 5e-3, 1.5e-2);
  }

  // 2. Speculative Verify (M=4) with in-place alias, distinct slots, -1 skip,
  //    and padding sequence with NaN-poisoned gate_z.
  {
    GdpCaseConfig cfg;
    cfg.name = "SpecVerify M=4 alias+skip+NaNpad";
    cfg.num_seqs = 3;
    cfg.num_tokens = 10;
    cfg.max_slots = 12;
    cfg.query_start_loc = {0, 4, 8, 10};
    cfg.state_slots = {2, 6, -1};
    cfg.out_state_slots = {2, 3, 4, 5, 7, -1, 8, 9, -1, -1};
    cfg.poison_pad_gate_z = true;
    cfg.decay_lower_bound = -5.0f;
    cfg.seed = 202;
    run_gdp_case(sess, stream, cfg, 5e-3, 1.5e-2, 5e-3, 1.5e-2);
  }

  // 3. Long Prefill (T=512, parallel conv1d + register-resident recurrence).
  {
    GdpCaseConfig cfg;
    cfg.name = "Prefill T=512 H6 Dk128 Dv64 R3";
    cfg.num_seqs = 1;
    cfg.num_tokens = 512;
    cfg.max_slots = 2;
    cfg.query_start_loc = {0, 512};
    cfg.state_slots = {1};
    cfg.decay_lower_bound = -10.0f;
    cfg.seed = 303;
    run_gdp_case(sess, stream, cfg, 6e-3, 2.0e-2, 6e-3, 2.0e-2);
  }

  // 4. Packed Multi-Sequence Prefill crossing K=4 tile boundaries + empty seq
  //    + trailing CUDA-graph padding tokens (256..263).
  {
    GdpCaseConfig cfg;
    cfg.name = "PackedPrefill 4seq [73,0,145,38]+tail";
    cfg.num_seqs = 4;
    cfg.num_tokens = 264;
    cfg.max_slots = 6;
    cfg.query_start_loc = {0, 73, 73, 218, 256};
    cfg.state_slots = {0, 1, -1, 4};
    cfg.poison_pad_gate_z = true;
    cfg.seed = 404;
    run_gdp_case(sess, stream, cfg, 6e-3, 2.0e-2, 6e-3, 2.0e-2);
  }

  // 5. GQA (Hk=2, Hv=6) + R in {1, 2, 4} + Dk=64 + alternate flags.
  for (int32_t rank : {1, 2, 4}) {
    GdpCaseConfig cfg;
    char nm[64];
    std::snprintf(nm, sizeof(nm), "GQA Hk2 Hv6 Dk64 Dv64 R%d normBefore",
                  rank);
    cfg.name = nm;
    cfg.num_seqs = 2;
    cfg.num_tokens = 7;
    cfg.max_slots = 6;
    cfg.num_k_heads = 2;
    cfg.num_v_heads = 6;
    cfg.k_head_dim = 64;
    cfg.v_head_dim = 64;
    cfg.householder_rank = rank;
    cfg.norm_before_gate = true;
    cfg.per_channel_norm_weight = false;
    cfg.dt_bias_fp32 = false;
    cfg.use_conv_bias = true;
    cfg.use_o_f32_scratch = true;
    cfg.decay_lower_bound = 0.0f;  // Disabled
    cfg.query_start_loc = {0, 3, 7};
    cfg.state_slots = {1, 4};
    cfg.seed = 500 + static_cast<uint32_t>(rank);
    run_gdp_case(sess, stream, cfg, 5e-3, 1.5e-2, 5e-3, 1.5e-2);
  }

  // 6. General Fallback: non-{64,128} Dk/Dv, R=5, K=3 with aliasing snapshots.
  {
    GdpCaseConfig cfg;
    cfg.name = "General Dk96 Dv48 R5 K3 aliasSnap";
    cfg.num_seqs = 2;
    cfg.num_tokens = 6;
    cfg.max_slots = 10;
    cfg.num_k_heads = 2;
    cfg.num_v_heads = 4;
    cfg.k_head_dim = 96;
    cfg.v_head_dim = 48;
    cfg.householder_rank = 5;
    cfg.conv_kernel = 3;
    cfg.use_conv_bias = true;
    cfg.use_dt_bias = false;
    cfg.query_start_loc = {0, 4, 6};
    cfg.state_slots = {1, 5};
    cfg.out_state_slots = {2, 1, -1, 3, 6, 7};
    cfg.seed = 606;
    run_gdp_case(sess, stream, cfg, 5e-3, 1.5e-2, 5e-3, 1.5e-2);
  }

  // 7. General Fallback: K=1 (no conv_state) + Dv=128 fast norm path.
  {
    GdpCaseConfig cfg;
    cfg.name = "General Dk128 Dv128 R3 K1 noConvSt";
    cfg.num_seqs = 1;
    cfg.num_tokens = 5;
    cfg.max_slots = 2;
    cfg.num_k_heads = 2;
    cfg.num_v_heads = 2;
    cfg.k_head_dim = 128;
    cfg.v_head_dim = 128;
    cfg.householder_rank = 3;
    cfg.conv_kernel = 1;
    cfg.query_start_loc = {0, 5};
    cfg.state_slots = {0};
    cfg.seed = 707;
    run_gdp_case(sess, stream, cfg, 5e-3, 1.5e-2, 5e-3, 1.5e-2);
  }

  // 8. Bit-exact prefix-split & spec-verify parity tests.
  test_bit_exact_prefix_and_spec_parity(sess, stream);

  // 8b. Chunkwise Parallel WY HMMA884 GDP vs Sequential GPU parity tests.
  test_gdp_chunk_wy_vs_sequential(sess, stream);

  // 9. Edge cases & argument validation.
  test_edge_cases(sess, stream);

  // 10. V100 Latency Benchmarks.
  std::printf("\n=== SM70 GDP Latency Benchmarks (H=6, Dk=128, Dv=64, R=3, K=4) ===\n");
  benchmark_gdp_point(sess, stream, "Decode M=1 (1 seq x 1 tok)", 1, 1, false,
                      20, 200);
  benchmark_gdp_point(sess, stream, "SpecVerify M=4 (1 seq x 4 tok)", 1, 4,
                      true, 20, 200);
  benchmark_gdp_point(sess, stream, "Batched Decode C=8 (8 seq x 1 tok)", 8, 1,
                      false, 20, 200);
  benchmark_gdp_point(sess, stream, "Prefill T=512 (1 seq x 512 tok)", 1, 512,
                      false, 10, 50);
  benchmark_gdp_wy_vs_seq(sess, stream, 4096, 5, 20);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);

  if (g_failures > 0) {
    std::fprintf(stderr, "\n[test_gdp_kernel] FAILED with %d failure(s).\n",
                 g_failures);
    return 1;
  }
  std::printf("\n[test_gdp_kernel] ALL TESTS PASSED.\n");
  return 0;
}
