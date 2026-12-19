// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention, SSM/GDN & SpecDecode Unit + FP64 Parity
// Suite. STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Pure C++20 /
// CUDA.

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
#include <numeric>
#include <random>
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

double max_abs_diff(const std::vector<double>& a,
                    const std::vector<double>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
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

// ============================================================================
// Test 1: FP64 RoPE Cache (#1800 Zero 1M-Context Drift + YaRN)
// ============================================================================

bool test_rope_init_fp64_cache(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_rope_init_fp64_cache (pos up to 1,000,000 + YaRN)\n");

  const int32_t max_pos = 1000001;
  const int32_t rot_dim = 64;
  const int32_t half_dim = rot_dim / 2;
  const double theta = 1000000.0;

  DevBuf<float> d_cache(sess, static_cast<size_t>(max_pos) * rot_dim);
  CHECK_TRUE(d_cache.ptr != nullptr, "alloc rope cache");

  CHECK_OK(onecat_rope_init_fp64_cache(d_cache.ptr, max_pos, rot_dim, theta,
                                       1.0, st));
  CHECK_OK(onecat_stream_sync(st));

  const int32_t check_positions[] = {0, 1, 17, 4096, 65536, 500000, 1000000};
  double worst = 0.0;
  for (int32_t pos : check_positions) {
    std::vector<float> row(rot_dim);
    CHECK_OK(onecat_memcpy_d2h_async(
        row.data(), d_cache.ptr + static_cast<size_t>(pos) * rot_dim,
        rot_dim * sizeof(float), st));
    CHECK_OK(onecat_stream_sync(st));
    for (int32_t i = 0; i < half_dim; ++i) {
      const double inv_freq =
          1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / rot_dim);
      const double ang = static_cast<double>(pos) * inv_freq;
      const double ref_c = std::cos(ang);
      const double ref_s = std::sin(ang);
      worst = std::max(worst, std::abs(static_cast<double>(row[i]) - ref_c));
      worst = std::max(
          worst, std::abs(static_cast<double>(row[half_dim + i]) - ref_s));
    }
  }
  std::printf("       1M-pos max abs error = %.3e\n", worst);
  CHECK_TRUE(worst < 1e-6, "FP64 RoPE cache 1M-pos error < 1e-6");

  // YaRN scaling test (yarn_factor = 4.0)
  const int32_t yarn_max_pos = 8192;
  const double yarn_factor = 4.0;
  DevBuf<float> d_yarn(sess, static_cast<size_t>(yarn_max_pos) * rot_dim);
  CHECK_TRUE(d_yarn.ptr != nullptr, "alloc yarn cache");
  CHECK_OK(onecat_rope_init_fp64_cache(d_yarn.ptr, yarn_max_pos, rot_dim,
                                       10000.0, yarn_factor, st));
  std::vector<float> h_yarn;
  CHECK_TRUE(d_yarn.download(h_yarn, st), "download yarn cache");

  constexpr double kPi = 3.141592653589793238462643383279502884;
  const double orig_max = static_cast<double>(yarn_max_pos) / yarn_factor;
  const double log_t = std::log(10000.0);
  double low =
      std::fmax(std::floor((rot_dim * std::log(orig_max / (32.0 * 2.0 * kPi))) /
                           (2.0 * log_t)),
                0.0);
  double high =
      std::fmin(std::ceil((rot_dim * std::log(orig_max / (1.0 * 2.0 * kPi))) /
                          (2.0 * log_t)),
                static_cast<double>(rot_dim - 1));
  if (high <= low) high = low + 0.001;
  const double mscale = 0.1 * std::log(yarn_factor) + 1.0;

  double yarn_worst = 0.0;
  for (int32_t pos : {0, 123, 4095, 8191}) {
    for (int32_t i = 0; i < half_dim; ++i) {
      double inv_f = 1.0 / std::pow(10000.0, (2.0 * i) / rot_dim);
      double ramp =
          std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
      double mask = 1.0 - ramp;
      inv_f = (inv_f / yarn_factor) * (1.0 - mask) + inv_f * mask;
      const double ang = static_cast<double>(pos) * inv_f;
      yarn_worst = std::max(
          yarn_worst, std::abs(static_cast<double>(h_yarn[pos * rot_dim + i]) -
                               std::cos(ang) * mscale));
      yarn_worst = std::max(
          yarn_worst,
          std::abs(static_cast<double>(h_yarn[pos * rot_dim + half_dim + i]) -
                   std::sin(ang) * mscale));
    }
  }
  std::printf("       YaRN max abs error = %.3e\n", yarn_worst);
  CHECK_TRUE(yarn_worst < 1e-6, "YaRN RoPE cache error < 1e-6");
  return true;
}

// ============================================================================
// Test 2: Fused QK-Norm + Partial RoPE (64/256) + KV Write (FP16, INT8, FP8)
// ============================================================================

bool test_qk_norm_rope_kv_write(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_qk_norm_rope_kv_write (head_dim=256, rot=64, "
      "FP16/INT8/FP8)\n");

  const int32_t num_tokens = 5;
  const int32_t num_q_heads = 4;
  const int32_t num_kv_heads = 2;
  const int32_t head_dim = 256;
  const int32_t rot_dim = 64;
  const int32_t block_size = 16;
  const int32_t num_blocks = 4;
  const int32_t max_pos = 1024;
  const float eps = 1e-6f;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  DevBuf<float> d_cos_sin(sess, static_cast<size_t>(max_pos) * rot_dim);
  CHECK_OK(onecat_rope_init_fp64_cache(d_cos_sin.ptr, max_pos, rot_dim,
                                       1000000.0, 1.0, st));
  std::vector<float> h_cos_sin;
  CHECK_TRUE(d_cos_sin.download(h_cos_sin, st), "download cos_sin");

  std::vector<__half> h_q_orig(num_tokens * num_q_heads * head_dim);
  std::vector<__half> h_k_orig(num_tokens * num_kv_heads * head_dim);
  std::vector<__half> h_v_orig(num_tokens * num_kv_heads * head_dim);
  std::vector<__half> h_qw(head_dim), h_kw(head_dim);
  for (auto& x : h_q_orig) x = __float2half(dist(rng));
  for (auto& x : h_k_orig) x = __float2half(dist(rng));
  for (auto& x : h_v_orig) x = __float2half(dist(rng));
  for (auto& x : h_qw) x = __float2half(0.2f * dist(rng));
  for (auto& x : h_kw) x = __float2half(0.2f * dist(rng));

  const std::vector<int32_t> h_pos = {0, 7, 133, 511, 900};
  const std::vector<int32_t> h_slots = {3, 18, -1, 47, 50};  // -1 skipped!

  for (int codec_i = 0; codec_i < 3; ++codec_i) {
    const OnecatKvCodec codec =
        (codec_i == 0) ? ONECAT_KV_FP16
                       : ((codec_i == 1) ? ONECAT_KV_INT8_PER_TOKEN_HEAD
                                         : ONECAT_KV_FP8_E4M3);
    const bool neox = (codec_i != 1);  // exercise both NeoX and interleaved!
    const bool gemma = (codec_i != 2);

    DevBuf<__half> d_q(sess, h_q_orig.size());
    DevBuf<__half> d_k(sess, h_k_orig.size());
    DevBuf<__half> d_v(sess, h_v_orig.size());
    DevBuf<__half> d_qw(sess, head_dim);
    DevBuf<__half> d_kw(sess, head_dim);
    DevBuf<int32_t> d_pos(sess, num_tokens);
    DevBuf<int32_t> d_slots(sess, num_tokens);

    CHECK_TRUE(d_q.upload(h_q_orig, st), "upload q");
    CHECK_TRUE(d_k.upload(h_k_orig, st), "upload k");
    CHECK_TRUE(d_v.upload(h_v_orig, st), "upload v");
    CHECK_TRUE(d_qw.upload(h_qw, st), "upload qw");
    CHECK_TRUE(d_kw.upload(h_kw, st), "upload kw");
    CHECK_TRUE(d_pos.upload(h_pos, st), "upload pos");
    CHECK_TRUE(d_slots.upload(h_slots, st), "upload slots");

    const size_t kv_elems =
        static_cast<size_t>(num_blocks) * block_size * num_kv_heads * head_dim;
    const size_t elem_bytes = (codec == ONECAT_KV_FP16) ? 2u : 1u;
    DevBuf<uint8_t> d_kc(sess, kv_elems * elem_bytes);
    DevBuf<uint8_t> d_vc(sess, kv_elems * elem_bytes);
    const size_t scale_elems =
        static_cast<size_t>(num_blocks) * block_size * num_kv_heads;
    DevBuf<float> d_ks(sess, scale_elems);
    DevBuf<float> d_vs(sess, scale_elems);
    CHECK_OK(onecat_memset_async(d_kc.ptr, 0, kv_elems * elem_bytes, st));
    CHECK_OK(onecat_memset_async(d_vc.ptr, 0, kv_elems * elem_bytes, st));
    CHECK_OK(onecat_memset_async(d_ks.ptr, 0, scale_elems * sizeof(float), st));
    CHECK_OK(onecat_memset_async(d_vs.ptr, 0, scale_elems * sizeof(float), st));

    OnecatQkNormRopeKvDesc desc{};
    desc.q = d_q.ptr;
    desc.k = d_k.ptr;
    desc.v = d_v.ptr;
    desc.q_norm_w = d_qw.ptr;
    desc.k_norm_w = d_kw.ptr;
    desc.cos_sin_cache = d_cos_sin.ptr;
    desc.positions = d_pos.ptr;
    desc.slot_mapping = d_slots.ptr;
    desc.k_cache = d_kc.ptr;
    desc.v_cache = d_vc.ptr;
    desc.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks.ptr;
    desc.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs.ptr;
    desc.num_tokens = num_tokens;
    desc.num_q_heads = num_q_heads;
    desc.num_kv_heads = num_kv_heads;
    desc.head_dim = head_dim;
    desc.rotary_dim = rot_dim;
    desc.block_size = block_size;
    desc.rms_eps = eps;
    desc.gemma_norm = gemma;
    desc.neox_style = neox;
    desc.kv_codec = codec;

    CHECK_OK(onecat_qk_norm_rope_kv_write(&desc, st));

    std::vector<__half> h_q_out, h_k_out;
    std::vector<uint8_t> h_kc, h_vc;
    std::vector<float> h_ks, h_vs;
    CHECK_TRUE(d_q.download(h_q_out, st), "dl q");
    CHECK_TRUE(d_k.download(h_k_out, st), "dl k");
    CHECK_TRUE(d_kc.download(h_kc, st), "dl kc");
    CHECK_TRUE(d_vc.download(h_vc, st), "dl vc");
    CHECK_TRUE(d_ks.download(h_ks, st), "dl ks");
    CHECK_TRUE(d_vs.download(h_vs, st), "dl vs");

    // Verify Q & K vs CPU FP64 reference.
    auto check_head = [&](const std::vector<__half>& orig,
                          const std::vector<__half>& actual,
                          const std::vector<__half>& nw, int32_t heads,
                          bool verify_kv) -> bool {
      double worst_qk = 0.0;
      double worst_kv = 0.0;
      for (int32_t t = 0; t < num_tokens; ++t) {
        const int32_t pos = h_pos[t];
        const int32_t half_r = rot_dim / 2;
        for (int32_t h = 0; h < heads; ++h) {
          std::vector<double> ref(head_dim);
          double sq = 0.0;
          const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
          for (int32_t d = 0; d < head_dim; ++d) {
            double x = static_cast<double>(__half2float(orig[base + d]));
            ref[d] = x;
            sq += x * x;
          }
          double rstd = 1.0 / std::sqrt(sq / head_dim + eps);
          for (int32_t d = 0; d < head_dim; ++d) {
            double w =
                static_cast<double>(__half2float(nw[d])) + (gemma ? 1.0 : 0.0);
            ref[d] = ref[d] * rstd * w;
          }
          for (int32_t i = 0; i < half_r; ++i) {
            double c = h_cos_sin[pos * rot_dim + i];
            double s = h_cos_sin[pos * rot_dim + half_r + i];
            if (neox) {
              double x1 = ref[i], x2 = ref[i + half_r];
              ref[i] = x1 * c - x2 * s;
              ref[i + half_r] = x2 * c + x1 * s;
            } else {
              double x1 = ref[2 * i], x2 = ref[2 * i + 1];
              ref[2 * i] = x1 * c - x2 * s;
              ref[2 * i + 1] = x2 * c + x1 * s;
            }
          }
          for (int32_t d = 0; d < head_dim; ++d) {
            worst_qk = std::max(
                worst_qk,
                std::abs(static_cast<double>(__half2float(actual[base + d])) -
                         ref[d]));
          }

          if (verify_kv && h_slots[t] >= 0) {
            const int32_t slot = h_slots[t];
            const size_t sh = static_cast<size_t>(slot) * heads + h;
            const size_t kv_base = sh * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) {
              double k_deq = 0.0;
              double v_deq = 0.0;
              if (codec == ONECAT_KV_FP16) {
                __half kh, vh;
                std::memcpy(&kh, &h_kc[(kv_base + d) * 2], 2);
                std::memcpy(&vh, &h_vc[(kv_base + d) * 2], 2);
                k_deq = __half2float(kh);
                v_deq = __half2float(vh);
              } else if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
                k_deq = static_cast<double>(
                            static_cast<int8_t>(h_kc[kv_base + d])) *
                        h_ks[sh];
                v_deq = static_cast<double>(
                            static_cast<int8_t>(h_vc[kv_base + d])) *
                        h_vs[sh];
              } else {
                k_deq = static_cast<double>(
                            host_fp8_e4m3fn_to_f32(h_kc[kv_base + d])) *
                        h_ks[sh];
                v_deq = static_cast<double>(
                            host_fp8_e4m3fn_to_f32(h_vc[kv_base + d])) *
                        h_vs[sh];
              }
              const double v_ref = __half2float(h_v_orig[base + d]);
              worst_kv = std::max(worst_kv, std::abs(k_deq - ref[d]));
              worst_kv = std::max(worst_kv, std::abs(v_deq - v_ref));
            }
          }
        }
      }
      const double kv_tol =
          (codec == ONECAT_KV_FP16)
              ? 3e-3
              : ((codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 0.04 : 0.25);
      CHECK_TRUE(worst_qk < 3e-3, "QK norm+rope max error < 3e-3");
      if (verify_kv) {
        CHECK_TRUE(worst_kv < kv_tol, "KV cache write/dequant within tol");
      }
      return true;
    };

    if (!check_head(h_q_orig, h_q_out, h_qw, num_q_heads, false)) return false;
    if (!check_head(h_k_orig, h_k_out, h_kw, num_kv_heads, true)) return false;
  }
  return true;
}

// ============================================================================
// Test 2b: Fused QK-Norm + 3D M-RoPE ([T, H, W]) + KV Write
//   1. T==H==W==pos matches standard 1D onecat_qk_norm_rope_kv_write (< 1e-3)
//   2. Distinct (T,H,W) cells match FP64 CPU ref (< 1e-3) for both contiguous
//      and Qwen3.5/Qwen4 interleaved layouts, with & without cos_sin_cache.
// ============================================================================

bool test_qk_norm_mrope_kv_write(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_qk_norm_mrope_kv_write (1D parity + contiguous/interleaved "
      "3D M-RoPE)\n");

  const int32_t num_tokens = 8;
  const int32_t num_q_heads = 4;
  const int32_t num_kv_heads = 2;
  const int32_t head_dim = 256;
  const int32_t rot_dim = 64;
  const int32_t half_r = rot_dim / 2;
  const int32_t block_size = 16;
  const int32_t num_blocks = 4;
  const int32_t max_pos = 1024;
  const float eps = 1e-6f;
  const double theta = 1000000.0;

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  DevBuf<float> d_cos_sin(sess, static_cast<size_t>(max_pos) * rot_dim);
  CHECK_OK(onecat_rope_init_fp64_cache(d_cos_sin.ptr, max_pos, rot_dim, theta,
                                       1.0, st));
  CHECK_OK(onecat_stream_sync(st));

  std::vector<__half> h_q_orig(num_tokens * num_q_heads * head_dim);
  std::vector<__half> h_k_orig(num_tokens * num_kv_heads * head_dim);
  std::vector<__half> h_v_orig(num_tokens * num_kv_heads * head_dim);
  std::vector<__half> h_qw(head_dim), h_kw(head_dim);
  for (auto& x : h_q_orig) x = __float2half(dist(rng));
  for (auto& x : h_k_orig) x = __float2half(dist(rng));
  for (auto& x : h_v_orig) x = __float2half(dist(rng));
  for (auto& x : h_qw) x = __float2half(0.25f * dist(rng));
  for (auto& x : h_kw) x = __float2half(0.25f * dist(rng));

  const std::vector<int32_t> h_slots = {2, 5, 17, -1, 20, 33, 40, 55};
  const std::vector<int32_t> h_pos_1d = {0, 1, 14, 15, 32, 99, 250, 777};
  std::vector<int32_t> h_mrope_diag(num_tokens * 3);
  for (int32_t t = 0; t < num_tokens; ++t) {
    h_mrope_diag[t * 3 + 0] = h_pos_1d[t];
    h_mrope_diag[t * 3 + 1] = h_pos_1d[t];
    h_mrope_diag[t * 3 + 2] = h_pos_1d[t];
  }

  // Case 1: T == H == W == pos must match standard 1D onecat_qk_norm_rope_kv_write.
  {
    DevBuf<__half> d_q1(sess, h_q_orig.size()), d_k1(sess, h_k_orig.size());
    DevBuf<__half> d_q2(sess, h_q_orig.size()), d_k2(sess, h_k_orig.size());
    DevBuf<__half> d_v(sess, h_v_orig.size()), d_qw(sess, head_dim),
        d_kw(sess, head_dim);
    DevBuf<int32_t> d_p1(sess, num_tokens), d_p3(sess, num_tokens * 3),
        d_slots(sess, num_tokens);
    const size_t kv_elems =
        static_cast<size_t>(num_blocks) * block_size * num_kv_heads * head_dim;
    DevBuf<__half> d_kc1(sess, kv_elems), d_vc1(sess, kv_elems);
    DevBuf<__half> d_kc2(sess, kv_elems), d_vc2(sess, kv_elems);

    CHECK_TRUE(d_q1.upload(h_q_orig, st) && d_k1.upload(h_k_orig, st) &&
                   d_q2.upload(h_q_orig, st) && d_k2.upload(h_k_orig, st) &&
                   d_v.upload(h_v_orig, st) && d_qw.upload(h_qw, st) &&
                   d_kw.upload(h_kw, st) && d_p1.upload(h_pos_1d, st) &&
                   d_p3.upload(h_mrope_diag, st) && d_slots.upload(h_slots, st),
               "upload mrope 1D parity inputs");
    CHECK_OK(onecat_memset_async(d_kc1.ptr, 0, kv_elems * 2, st));
    CHECK_OK(onecat_memset_async(d_vc1.ptr, 0, kv_elems * 2, st));
    CHECK_OK(onecat_memset_async(d_kc2.ptr, 0, kv_elems * 2, st));
    CHECK_OK(onecat_memset_async(d_vc2.ptr, 0, kv_elems * 2, st));

    OnecatQkNormRopeKvDesc d1{};
    d1.q = d_q1.ptr;
    d1.k = d_k1.ptr;
    d1.v = d_v.ptr;
    d1.q_norm_w = d_qw.ptr;
    d1.k_norm_w = d_kw.ptr;
    d1.cos_sin_cache = d_cos_sin.ptr;
    d1.positions = d_p1.ptr;
    d1.slot_mapping = d_slots.ptr;
    d1.k_cache = d_kc1.ptr;
    d1.v_cache = d_vc1.ptr;
    d1.num_tokens = num_tokens;
    d1.num_q_heads = num_q_heads;
    d1.num_kv_heads = num_kv_heads;
    d1.head_dim = head_dim;
    d1.rotary_dim = rot_dim;
    d1.block_size = block_size;
    d1.rms_eps = eps;
    d1.gemma_norm = true;
    d1.neox_style = true;
    d1.kv_codec = ONECAT_KV_FP16;
    CHECK_OK(onecat_qk_norm_rope_kv_write(&d1, st));

    // Verify both cached and on-the-fly FP64 modes match 1D RoPE to < 1e-3.
    for (int mode = 0; mode < 2; ++mode) {
      CHECK_TRUE(d_q2.upload(h_q_orig, st) && d_k2.upload(h_k_orig, st),
                 "reset q2/k2");
      CHECK_OK(onecat_memset_async(d_kc2.ptr, 0, kv_elems * 2, st));
      CHECK_OK(onecat_memset_async(d_vc2.ptr, 0, kv_elems * 2, st));

      OnecatQkNormMropeKvDesc dm{};
      dm.q = d_q2.ptr;
      dm.k = d_k2.ptr;
      dm.v = d_v.ptr;
      dm.q_norm_w = d_qw.ptr;
      dm.k_norm_w = d_kw.ptr;
      dm.cos_sin_cache = (mode == 0) ? d_cos_sin.ptr : nullptr;
      dm.mrope_positions = d_p3.ptr;
      dm.slot_mapping = d_slots.ptr;
      dm.k_cache = d_kc2.ptr;
      dm.v_cache = d_vc2.ptr;
      dm.rope_theta = theta;
      dm.mrope_section[0] = 11;
      dm.mrope_section[1] = 11;
      dm.mrope_section[2] = 10;
      dm.num_tokens = num_tokens;
      dm.num_q_heads = num_q_heads;
      dm.num_kv_heads = num_kv_heads;
      dm.head_dim = head_dim;
      dm.rotary_dim = rot_dim;
      dm.qkv_stride = 0;
      dm.kv_block_size = block_size;
      dm.eps = eps;
      dm.kv_codec = ONECAT_KV_FP16;
      dm.gemma_norm = true;
      dm.neox_style = true;
      dm.interleaved_mrope = (mode == 1);
      CHECK_OK(onecat_attn_qk_norm_mrope_kv_write(&dm, st));

      std::vector<__half> q1, k1, q2, k2, kc1, kc2;
      CHECK_TRUE(d_q1.download(q1, st) && d_k1.download(k1, st) &&
                     d_q2.download(q2, st) && d_k2.download(k2, st) &&
                     d_kc1.download(kc1, st) && d_kc2.download(kc2, st),
                 "dl 1D parity outputs");
      double max_diff = 0.0;
      for (size_t i = 0; i < q1.size(); ++i) {
        max_diff = std::max(
            max_diff, std::abs(static_cast<double>(__half2float(q1[i])) -
                               static_cast<double>(__half2float(q2[i]))));
      }
      for (size_t i = 0; i < k1.size(); ++i) {
        max_diff = std::max(
            max_diff, std::abs(static_cast<double>(__half2float(k1[i])) -
                               static_cast<double>(__half2float(k2[i]))));
      }
      for (size_t i = 0; i < kc1.size(); ++i) {
        max_diff = std::max(
            max_diff, std::abs(static_cast<double>(__half2float(kc1[i])) -
                               static_cast<double>(__half2float(kc2[i]))));
      }
      std::printf("       1D-diag parity (mode=%d) max_diff = %.3e\n", mode,
                  max_diff);
      CHECK_TRUE(max_diff < 1e-3,
                 "M-RoPE with T==H==W matches 1D RoPE to < 1e-3");
    }
  }

  // Case 2: Distinct (T, H, W) image/video grid cells, contiguous & interleaved.
  const std::vector<int32_t> h_mrope_3d = {
      0, 0, 0,  // text tok 0
      1, 1, 1,  // text tok 1
      2, 2, 2,  // media (t=0,h=0,w=0)
      2, 2, 3,  // media (t=0,h=0,w=1)
      2, 3, 2,  // media (t=0,h=1,w=0)
      3, 2, 3,  // media (t=1,h=0,w=1)
      3, 3, 4,  // media (t=1,h=1,w=2)
      5, 5, 5,  // trailing text tok
  };

  for (int interleaved_i = 0; interleaved_i < 2; ++interleaved_i) {
    const bool interleaved = (interleaved_i == 1);
    const bool use_cache = (interleaved_i == 0);
    const OnecatKvCodec codec =
        interleaved ? ONECAT_KV_INT8_PER_TOKEN_HEAD : ONECAT_KV_FP16;

    DevBuf<__half> d_q(sess, h_q_orig.size()), d_k(sess, h_k_orig.size()),
        d_v(sess, h_v_orig.size());
    DevBuf<__half> d_qw(sess, head_dim), d_kw(sess, head_dim);
    DevBuf<int32_t> d_p3(sess, h_mrope_3d.size()), d_slots(sess, num_tokens);
    const size_t kv_elems =
        static_cast<size_t>(num_blocks) * block_size * num_kv_heads * head_dim;
    const size_t elem_bytes = (codec == ONECAT_KV_FP16) ? 2u : 1u;
    const size_t scale_elems =
        static_cast<size_t>(num_blocks) * block_size * num_kv_heads;
    DevBuf<uint8_t> d_kc(sess, kv_elems * elem_bytes),
        d_vc(sess, kv_elems * elem_bytes);
    DevBuf<float> d_ks(sess, scale_elems), d_vs(sess, scale_elems);

    CHECK_TRUE(d_q.upload(h_q_orig, st) && d_k.upload(h_k_orig, st) &&
                   d_v.upload(h_v_orig, st) && d_qw.upload(h_qw, st) &&
                   d_kw.upload(h_kw, st) && d_p3.upload(h_mrope_3d, st) &&
                   d_slots.upload(h_slots, st),
               "upload 3D M-RoPE inputs");
    CHECK_OK(onecat_memset_async(d_kc.ptr, 0, kv_elems * elem_bytes, st));
    CHECK_OK(onecat_memset_async(d_vc.ptr, 0, kv_elems * elem_bytes, st));
    CHECK_OK(onecat_memset_async(d_ks.ptr, 0, scale_elems * sizeof(float), st));
    CHECK_OK(onecat_memset_async(d_vs.ptr, 0, scale_elems * sizeof(float), st));

    const int32_t sec[3] = {11, 11, 10};
    OnecatQkNormMropeKvDesc dm{};
    dm.q = d_q.ptr;
    dm.k = d_k.ptr;
    dm.v = d_v.ptr;
    dm.q_norm_w = d_qw.ptr;
    dm.k_norm_w = d_kw.ptr;
    dm.cos_sin_cache = use_cache ? d_cos_sin.ptr : nullptr;
    dm.mrope_positions = d_p3.ptr;
    dm.slot_mapping = d_slots.ptr;
    dm.k_cache = d_kc.ptr;
    dm.v_cache = d_vc.ptr;
    dm.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks.ptr;
    dm.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs.ptr;
    dm.rope_theta = theta;
    dm.mrope_section[0] = sec[0];
    dm.mrope_section[1] = sec[1];
    dm.mrope_section[2] = sec[2];
    dm.num_tokens = num_tokens;
    dm.num_q_heads = num_q_heads;
    dm.num_kv_heads = num_kv_heads;
    dm.head_dim = head_dim;
    dm.rotary_dim = rot_dim;
    dm.qkv_stride = 0;
    dm.kv_block_size = block_size;
    dm.eps = eps;
    dm.kv_codec = codec;
    dm.gemma_norm = true;
    dm.neox_style = true;
    dm.interleaved_mrope = interleaved;
    CHECK_OK(onecat_attn_qk_norm_mrope_kv_write(&dm, st));

    std::vector<__half> h_q_out, h_k_out;
    std::vector<uint8_t> h_kc, h_vc;
    std::vector<float> h_ks, h_vs;
    CHECK_TRUE(d_q.download(h_q_out, st) && d_k.download(h_k_out, st) &&
                   d_kc.download(h_kc, st) && d_vc.download(h_vc, st) &&
                   d_ks.download(h_ks, st) && d_vs.download(h_vs, st),
               "dl 3D M-RoPE outputs");

    auto verify_3d = [&](const std::vector<__half>& orig,
                         const std::vector<__half>& actual,
                         const std::vector<__half>& nw, int32_t heads,
                         bool verify_kv) -> bool {
      double worst_qk = 0.0;
      double worst_kv = 0.0;
      for (int32_t t = 0; t < num_tokens; ++t) {
        const int32_t pt = h_mrope_3d[t * 3 + 0];
        const int32_t ph = h_mrope_3d[t * 3 + 1];
        const int32_t pw = h_mrope_3d[t * 3 + 2];
        for (int32_t h = 0; h < heads; ++h) {
          std::vector<double> ref(head_dim);
          double sq = 0.0;
          const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
          for (int32_t d = 0; d < head_dim; ++d) {
            double x = static_cast<double>(__half2float(orig[base + d]));
            ref[d] = x;
            sq += x * x;
          }
          const double rstd = 1.0 / std::sqrt(sq / head_dim + eps);
          for (int32_t d = 0; d < head_dim; ++d) {
            double w = static_cast<double>(__half2float(nw[d])) + 1.0;
            ref[d] = ref[d] * rstd * w;
          }
          for (int32_t i = 0; i < half_r; ++i) {
            int32_t pos = pt;
            if (interleaved) {
              if ((i % 3) == 1 && i < sec[1] * 3) pos = ph;
              else if ((i % 3) == 2 && i < sec[2] * 3) pos = pw;
            } else {
              if (i >= sec[0] + sec[1]) pos = pw;
              else if (i >= sec[0]) pos = ph;
            }
            const double inv_f =
                1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / rot_dim);
            const double ang = static_cast<double>(pos) * inv_f;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double x1 = ref[i], x2 = ref[i + half_r];
            ref[i] = x1 * c - x2 * s;
            ref[i + half_r] = x2 * c + x1 * s;
          }
          for (int32_t d = 0; d < head_dim; ++d) {
            worst_qk = std::max(
                worst_qk,
                std::abs(static_cast<double>(__half2float(actual[base + d])) -
                         ref[d]));
          }
          if (verify_kv && h_slots[t] >= 0) {
            const size_t sh = static_cast<size_t>(h_slots[t]) * heads + h;
            const size_t kv_base = sh * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) {
              double k_deq = 0.0;
              if (codec == ONECAT_KV_FP16) {
                __half kh;
                std::memcpy(&kh, &h_kc[(kv_base + d) * 2], 2);
                k_deq = __half2float(kh);
              } else {
                k_deq = static_cast<double>(
                            static_cast<int8_t>(h_kc[kv_base + d])) *
                        h_ks[sh];
              }
              worst_kv = std::max(worst_kv, std::abs(k_deq - ref[d]));
            }
          }
        }
      }
      std::printf(
          "       3D M-RoPE (interleaved=%d, heads=%d) qk_err=%.3e kv_err=%.3e\n",
          interleaved ? 1 : 0, heads, worst_qk, worst_kv);
      CHECK_TRUE(worst_qk < 1e-3, "3D M-RoPE FP64 CPU parity < 1e-3");
      if (verify_kv) {
        const double kv_tol = (codec == ONECAT_KV_FP16) ? 1e-3 : 0.04;
        CHECK_TRUE(worst_kv < kv_tol, "3D M-RoPE KV write parity");
      }
      return true;
    };

    if (!verify_3d(h_q_orig, h_q_out, h_qw, num_q_heads, false)) return false;
    if (!verify_3d(h_k_orig, h_k_out, h_kw, num_kv_heads, true)) return false;
  }

  return true;
}

// ============================================================================
// Helper: CPU FP64 Paged Attention Reference
// ============================================================================

std::vector<double> cpu_paged_attention_ref(
    const std::vector<__half>& q, const std::vector<double>& k_deq,
    const std::vector<double>& v_deq, const std::vector<int32_t>& block_table,
    const std::vector<int32_t>& seq_lens,
    const std::vector<int32_t>& query_start_loc, int32_t num_seqs,
    int32_t max_blocks, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  const int32_t num_tokens = query_start_loc[num_seqs];
  const int32_t gqa = num_q_heads / num_kv_heads;
  std::vector<double> out(
      static_cast<size_t>(num_tokens) * num_q_heads * head_dim, 0.0);

  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t qs = query_start_loc[s];
    const int32_t qlen = query_start_loc[s + 1] - qs;
    const int32_t kvlen = seq_lens[s];
    const int32_t prefix = kvlen - qlen;
    for (int32_t qi = 0; qi < qlen; ++qi) {
      const int32_t tok = qs + qi;
      const int32_t qpos = prefix + qi;
      const int32_t kv_lo =
          (sliding_window > 0) ? std::max(0, qpos - sliding_window + 1) : 0;
      int32_t kv_hi = kvlen;
      if (is_causal) {
        kv_hi = std::min(kvlen, qpos + 1);
      } else if (sliding_window > 0) {
        kv_hi = std::min(kvlen, qpos + sliding_window);
      }
      for (int32_t qh = 0; qh < num_q_heads; ++qh) {
        const int32_t kvh = qh / gqa;
        const size_t q_off =
            (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim;
        std::vector<double> scores;
        std::vector<int64_t> kv_offs;
        double m = -std::numeric_limits<double>::infinity();
        for (int32_t t = kv_lo; t < kv_hi; ++t) {
          const int32_t lb = t / block_size;
          const int32_t bo = t % block_size;
          const int32_t pb = block_table[s * max_blocks + lb];
          if (pb < 0) continue;
          const int64_t kv_off =
              ((static_cast<int64_t>(pb) * block_size + bo) * num_kv_heads +
               kvh) *
              head_dim;
          double dot = 0.0;
          for (int32_t d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(__half2float(q[q_off + d])) *
                   k_deq[kv_off + d];
          }
          double sc = dot * static_cast<double>(softmax_scale);
          m = std::max(m, sc);
          scores.push_back(sc);
          kv_offs.push_back(kv_off);
        }
        double denom = 0.0;
        for (double& sc : scores) {
          sc = std::exp(sc - m);
          denom += sc;
        }
        if (denom > 0.0) {
          for (size_t idx = 0; idx < scores.size(); ++idx) {
            const double w = scores[idx] / denom;
            const int64_t kv_off = kv_offs[idx];
            for (int32_t d = 0; d < head_dim; ++d) {
              out[q_off + d] += w * v_deq[kv_off + d];
            }
          }
        }
      }
    }
  }
  return out;
}

// ============================================================================
// Test 3 & 4: Paged Attention Prefill + Split-K Decode (D=128/256,
// FP16/INT8/FP8)
// ============================================================================

bool run_paged_attn_case(OnecatSession sess, OnecatStream st, const char* label,
                         int32_t head_dim, int32_t block_size,
                         const std::vector<int32_t>& q_lens,
                         const std::vector<int32_t>& kv_lens,
                         int32_t sliding_window, OnecatKvCodec codec,
                         bool with_workspace) {
  const int32_t num_seqs = static_cast<int32_t>(q_lens.size());
  const int32_t num_q_heads = 8;
  const int32_t num_kv_heads = 2;
  std::vector<int32_t> q_start(num_seqs + 1, 0);
  int32_t max_q_len = 0;
  int32_t max_kv_len = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    q_start[s + 1] = q_start[s] + q_lens[s];
    max_q_len = std::max(max_q_len, q_lens[s]);
    max_kv_len = std::max(max_kv_len, kv_lens[s]);
  }
  const int32_t num_tokens = q_start[num_seqs];
  const int32_t max_blocks = (max_kv_len + block_size - 1) / block_size;
  const int32_t total_blocks = num_seqs * max_blocks + 3;

  std::mt19937 rng(100 + head_dim + static_cast<int>(codec) * 17);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  std::vector<int32_t> perm(total_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int32_t> h_bt(num_seqs * max_blocks, -1);
  int32_t p_idx = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t nb = (kv_lens[s] + block_size - 1) / block_size;
    for (int32_t b = 0; b < nb; ++b) {
      h_bt[s * max_blocks + b] = perm[p_idx++];
    }
  }

  std::vector<__half> h_q(static_cast<size_t>(num_tokens) * num_q_heads *
                          head_dim);
  for (auto& x : h_q) x = __float2half(dist(rng));

  const size_t kv_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads * head_dim;
  const size_t sh_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads;
  std::vector<double> h_k_deq(kv_elems), h_v_deq(kv_elems);
  std::vector<uint8_t> h_kc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<uint8_t> h_vc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<float> h_ks(sh_elems, 1.0f), h_vs(sh_elems, 1.0f);

  if (codec == ONECAT_KV_FP16) {
    for (size_t i = 0; i < kv_elems; ++i) {
      __half kh = __float2half(dist(rng));
      __half vh = __float2half(dist(rng));
      std::memcpy(&h_kc_bytes[i * 2], &kh, 2);
      std::memcpy(&h_vc_bytes[i * 2], &vh, 2);
      h_k_deq[i] = __half2float(kh);
      h_v_deq[i] = __half2float(vh);
    }
  } else if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    std::uniform_int_distribution<int> idist(-120, 120);
    std::uniform_real_distribution<float> sdist(0.005f, 0.02f);
    for (size_t sh = 0; sh < sh_elems; ++sh) {
      h_ks[sh] = sdist(rng);
      h_vs[sh] = sdist(rng);
      for (int32_t d = 0; d < head_dim; ++d) {
        const size_t idx = sh * head_dim + d;
        int8_t ki = static_cast<int8_t>(idist(rng));
        int8_t vi = static_cast<int8_t>(idist(rng));
        h_kc_bytes[idx] = static_cast<uint8_t>(ki);
        h_vc_bytes[idx] = static_cast<uint8_t>(vi);
        h_k_deq[idx] = static_cast<double>(ki) * h_ks[sh];
        h_v_deq[idx] = static_cast<double>(vi) * h_vs[sh];
      }
    }
  } else {
    // Valid finite E4M3FN byte codes (avoid 0x7F/0xFF NaN).
    std::uniform_int_distribution<int> bdist(0, 125);
    std::uniform_real_distribution<float> sdist(0.002f, 0.01f);
    for (size_t sh = 0; sh < sh_elems; ++sh) {
      h_ks[sh] = sdist(rng);
      h_vs[sh] = sdist(rng);
      for (int32_t d = 0; d < head_dim; ++d) {
        const size_t idx = sh * head_dim + d;
        uint8_t kb = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
        uint8_t vb = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
        h_kc_bytes[idx] = kb;
        h_vc_bytes[idx] = vb;
        h_k_deq[idx] =
            static_cast<double>(host_fp8_e4m3fn_to_f32(kb)) * h_ks[sh];
        h_v_deq[idx] =
            static_cast<double>(host_fp8_e4m3fn_to_f32(vb)) * h_vs[sh];
      }
    }
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto ref = cpu_paged_attention_ref(
      h_q, h_k_deq, h_v_deq, h_bt, kv_lens, q_start, num_seqs, max_blocks,
      num_q_heads, num_kv_heads, head_dim, block_size, sliding_window, scale,
      true);

  DevBuf<__half> d_q(sess, h_q.size());
  DevBuf<uint8_t> d_kc(sess, h_kc_bytes.size());
  DevBuf<uint8_t> d_vc(sess, h_vc_bytes.size());
  DevBuf<float> d_ks(sess, h_ks.size());
  DevBuf<float> d_vs(sess, h_vs.size());
  DevBuf<int32_t> d_bt(sess, h_bt.size());
  DevBuf<int32_t> d_sl(sess, kv_lens.size());
  DevBuf<int32_t> d_qs(sess, q_start.size());
  DevBuf<__half> d_out(sess, h_q.size());
  const size_t ws_bytes = with_workspace ? (4u * 1024u * 1024u) : 0u;
  DevBuf<uint8_t> d_ws(sess, ws_bytes);

  CHECK_TRUE(d_q.upload(h_q, st), "upload q");
  CHECK_TRUE(d_kc.upload(h_kc_bytes, st), "upload kc");
  CHECK_TRUE(d_vc.upload(h_vc_bytes, st), "upload vc");
  CHECK_TRUE(d_ks.upload(h_ks, st), "upload ks");
  CHECK_TRUE(d_vs.upload(h_vs, st), "upload vs");
  CHECK_TRUE(d_bt.upload(h_bt, st), "upload bt");
  CHECK_TRUE(d_sl.upload(kv_lens, st), "upload sl");
  CHECK_TRUE(d_qs.upload(q_start, st), "upload qs");

  OnecatPagedAttnDesc desc{};
  desc.q = d_q.ptr;
  desc.k_cache = d_kc.ptr;
  desc.v_cache = d_vc.ptr;
  desc.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks.ptr;
  desc.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs.ptr;
  desc.block_table = d_bt.ptr;
  desc.seq_lens = d_sl.ptr;
  desc.query_start_loc = d_qs.ptr;
  desc.output = d_out.ptr;
  desc.workspace = with_workspace ? d_ws.ptr : nullptr;
  desc.workspace_bytes = ws_bytes;
  desc.num_seqs = num_seqs;
  desc.num_tokens = num_tokens;
  desc.max_q_len = max_q_len;
  desc.max_kv_len = max_kv_len;
  desc.max_blocks_per_seq = max_blocks;
  desc.num_q_heads = num_q_heads;
  desc.num_kv_heads = num_kv_heads;
  desc.head_dim = head_dim;
  desc.block_size = block_size;
  desc.sliding_window = sliding_window;
  desc.softmax_scale = scale;
  desc.kv_codec = codec;
  desc.is_causal = true;

  CHECK_OK(onecat_paged_attention(sess, &desc, st));

  std::vector<__half> h_out;
  CHECK_TRUE(d_out.download(h_out, st), "download paged_attn out");
  std::vector<double> got(h_out.size());
  for (size_t i = 0; i < h_out.size(); ++i) got[i] = __half2float(h_out[i]);

  const double cos_sim = cosine_similarity(got, ref);
  const double mad = max_abs_diff(got, ref);
  std::printf("       %-38s cos=%.6f max_err=%.3e\n", label, cos_sim, mad);
  CHECK_TRUE(cos_sim >= 0.9999, "paged_attention cosine >= 0.9999");
  CHECK_TRUE(mad < 5e-3, "paged_attention max abs diff < 5e-3");
  return true;
}

bool run_flash_hmma_prefill_bench(OnecatSession sess, OnecatStream st,
                                  const char* label, int32_t q_len,
                                  int32_t kv_len, int32_t num_q_heads,
                                  int32_t num_kv_heads, int32_t head_dim,
                                  int32_t block_size, OnecatKvCodec codec,
                                  bool verify_fp64) {
  const int32_t num_seqs = 1;
  const int32_t max_blocks = (kv_len + block_size - 1) / block_size;
  const int32_t total_blocks = max_blocks + 2;
  const std::vector<int32_t> q_start = {0, q_len};
  const std::vector<int32_t> kv_lens = {kv_len};

  std::mt19937 rng(31337 + q_len + static_cast<int>(codec) * 31);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<int32_t> perm(total_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int32_t> h_bt(max_blocks);
  for (int32_t b = 0; b < max_blocks; ++b) h_bt[b] = perm[b];

  std::vector<__half> h_q(static_cast<size_t>(q_len) * num_q_heads * head_dim);
  for (auto& x : h_q) x = __float2half(dist(rng));

  const size_t kv_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads * head_dim;
  const size_t sh_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads;
  std::vector<double> h_k_deq(verify_fp64 ? kv_elems : 0u);
  std::vector<double> h_v_deq(verify_fp64 ? kv_elems : 0u);
  std::vector<uint8_t> h_kc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<uint8_t> h_vc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<float> h_ks(sh_elems, 1.0f), h_vs(sh_elems, 1.0f);

  if (codec == ONECAT_KV_FP16) {
    for (size_t i = 0; i < kv_elems; ++i) {
      __half kh = __float2half(dist(rng));
      __half vh = __float2half(dist(rng));
      std::memcpy(&h_kc_bytes[i * 2], &kh, 2);
      std::memcpy(&h_vc_bytes[i * 2], &vh, 2);
      if (verify_fp64) {
        h_k_deq[i] = __half2float(kh);
        h_v_deq[i] = __half2float(vh);
      }
    }
  } else {
    std::uniform_int_distribution<int> idist(-120, 120);
    std::uniform_real_distribution<float> sdist(0.005f, 0.015f);
    for (size_t sh = 0; sh < sh_elems; ++sh) {
      h_ks[sh] = sdist(rng);
      h_vs[sh] = sdist(rng);
      for (int32_t d = 0; d < head_dim; ++d) {
        const size_t idx = sh * head_dim + d;
        int8_t ki = static_cast<int8_t>(idist(rng));
        int8_t vi = static_cast<int8_t>(idist(rng));
        h_kc_bytes[idx] = static_cast<uint8_t>(ki);
        h_vc_bytes[idx] = static_cast<uint8_t>(vi);
        if (verify_fp64) {
          h_k_deq[idx] = static_cast<double>(ki) * h_ks[sh];
          h_v_deq[idx] = static_cast<double>(vi) * h_vs[sh];
        }
      }
    }
  }

  DevBuf<__half> d_q(sess, h_q.size()), d_out(sess, h_q.size());
  DevBuf<uint8_t> d_kc(sess, h_kc_bytes.size()), d_vc(sess, h_vc_bytes.size());
  DevBuf<float> d_ks(sess, h_ks.size()), d_vs(sess, h_vs.size());
  DevBuf<int32_t> d_bt(sess, h_bt.size()), d_sl(sess, kv_lens.size()),
      d_qs(sess, q_start.size());
  CHECK_TRUE(d_q.upload(h_q, st), "ul q");
  CHECK_TRUE(d_kc.upload(h_kc_bytes, st), "ul kc");
  CHECK_TRUE(d_vc.upload(h_vc_bytes, st), "ul vc");
  CHECK_TRUE(d_ks.upload(h_ks, st), "ul ks");
  CHECK_TRUE(d_vs.upload(h_vs, st), "ul vs");
  CHECK_TRUE(d_bt.upload(h_bt, st), "ul bt");
  CHECK_TRUE(d_sl.upload(kv_lens, st), "ul sl");
  CHECK_TRUE(d_qs.upload(q_start, st), "ul qs");

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  OnecatPagedAttnDesc desc{};
  desc.q = d_q.ptr;
  desc.k_cache = d_kc.ptr;
  desc.v_cache = d_vc.ptr;
  desc.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks.ptr;
  desc.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs.ptr;
  desc.block_table = d_bt.ptr;
  desc.seq_lens = d_sl.ptr;
  desc.query_start_loc = d_qs.ptr;
  desc.output = d_out.ptr;
  desc.workspace = nullptr;
  desc.workspace_bytes = 0;
  desc.num_seqs = num_seqs;
  desc.num_tokens = q_len;
  desc.max_q_len = q_len;
  desc.max_kv_len = kv_len;
  desc.max_blocks_per_seq = max_blocks;
  desc.num_q_heads = num_q_heads;
  desc.num_kv_heads = num_kv_heads;
  desc.head_dim = head_dim;
  desc.block_size = block_size;
  desc.sliding_window = 0;
  desc.softmax_scale = scale;
  desc.kv_codec = codec;
  desc.is_causal = true;

  // Warmup + GPU event timing (10 iterations).
  for (int i = 0; i < 2; ++i) CHECK_OK(onecat_paged_attention(sess, &desc, st));
  CHECK_OK(onecat_stream_sync(st));

  OnecatEvent ev0 = nullptr, ev1 = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev0));
  CHECK_OK(onecat_event_create(sess, true, &ev1));
  constexpr int kIters = 10;
  CHECK_OK(onecat_event_record(ev0, st));
  for (int i = 0; i < kIters; ++i) {
    CHECK_OK(onecat_paged_attention(sess, &desc, st));
  }
  CHECK_OK(onecat_event_record(ev1, st));
  CHECK_OK(onecat_event_sync(ev1));
  float total_us = 0.0f;
  CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &total_us));
  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  const float avg_ms = (total_us / kIters) * 1e-3f;

  if (!verify_fp64) {
    std::printf("       %-42s time=%.3f ms\n", label, avg_ms);
    return true;
  }

  std::vector<__half> h_out;
  CHECK_TRUE(d_out.download(h_out, st), "dl flash out");

  // Verify comprehensive strided + tile-boundary query rows across ALL Q-heads
  // vs FP64.
  const int32_t prefix = kv_len - q_len;
  const int32_t gqa = num_q_heads / num_kv_heads;
  std::vector<int32_t> sample_rows;
  for (int32_t r = 0; r < q_len; r += 16) sample_rows.push_back(r);
  for (int32_t r : {1, 2, 3, 62, 63, 64, 65, q_len - 2, q_len - 1}) {
    if (r >= 0 && r < q_len) sample_rows.push_back(r);
  }
  std::sort(sample_rows.begin(), sample_rows.end());
  sample_rows.erase(std::unique(sample_rows.begin(), sample_rows.end()),
                    sample_rows.end());

  std::vector<double> got_vec, ref_vec;
  got_vec.reserve(sample_rows.size() * num_q_heads * head_dim);
  ref_vec.reserve(sample_rows.size() * num_q_heads * head_dim);

  for (int32_t qi : sample_rows) {
    const int32_t kv_hi = std::min(kv_len, prefix + qi + 1);
    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
      const int32_t kvh = qh / gqa;
      const size_t q_off =
          (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
      std::vector<double> scores(kv_hi);
      std::vector<int64_t> kv_offs(kv_hi);
      double m = -std::numeric_limits<double>::infinity();
      for (int32_t t = 0; t < kv_hi; ++t) {
        const int32_t pb = h_bt[t / block_size];
        const int64_t kv_off =
            ((static_cast<int64_t>(pb) * block_size + (t % block_size)) *
                 num_kv_heads +
             kvh) *
            head_dim;
        double dot = 0.0;
        for (int32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(__half2float(h_q[q_off + d])) *
                 h_k_deq[kv_off + d];
        }
        const double sc = dot * static_cast<double>(scale);
        m = std::max(m, sc);
        scores[t] = sc;
        kv_offs[t] = kv_off;
      }
      double denom = 0.0;
      for (int32_t t = 0; t < kv_hi; ++t) {
        scores[t] = std::exp(scores[t] - m);
        denom += scores[t];
      }
      std::vector<double> acc(head_dim, 0.0);
      const double inv_d = 1.0 / denom;
      for (int32_t t = 0; t < kv_hi; ++t) {
        const double w = scores[t] * inv_d;
        const int64_t kv_off = kv_offs[t];
        for (int32_t d = 0; d < head_dim; ++d) {
          acc[d] += w * h_v_deq[kv_off + d];
        }
      }
      for (int32_t d = 0; d < head_dim; ++d) {
        got_vec.push_back(static_cast<double>(__half2float(h_out[q_off + d])));
        ref_vec.push_back(acc[d]);
      }
    }
  }

  const double cos_sim = cosine_similarity(got_vec, ref_vec);
  const double mad = max_abs_diff(got_vec, ref_vec);
  std::printf("       %-42s cos=%.7f max_err=%.3e time=%.3f ms\n", label,
              cos_sim, mad, avg_ms);
  CHECK_TRUE(cos_sim >= 0.99999, "Flash-V100 HMMA884 prefill cos >= 0.99999");
  CHECK_TRUE(mad < 1e-3, "Flash-V100 HMMA884 prefill max_err < 1e-3");
  return true;
}

bool run_paged_attn_gqa_verify_case(
    OnecatSession sess, OnecatStream st, const char* label,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t block_size, const std::vector<int32_t>& q_lens,
    const std::vector<int32_t>& kv_lens, int32_t sliding_window,
    OnecatKvCodec codec, bool with_workspace, bool with_gate) {
  const int32_t num_seqs = static_cast<int32_t>(q_lens.size());
  std::vector<int32_t> q_start(num_seqs + 1, 0);
  int32_t max_q_len = 0;
  int32_t max_kv_len = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    q_start[s + 1] = q_start[s] + q_lens[s];
    max_q_len = std::max(max_q_len, q_lens[s]);
    max_kv_len = std::max(max_kv_len, kv_lens[s]);
  }
  const int32_t num_tokens = q_start[num_seqs];
  const int32_t max_blocks = (max_kv_len + block_size - 1) / block_size;
  const int32_t total_blocks = num_seqs * max_blocks + 3;

  std::mt19937 rng(4242 + max_q_len * 37 + max_kv_len +
                   static_cast<int>(codec) * 97 + (with_gate ? 13 : 0));
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);

  std::vector<int32_t> perm(total_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int32_t> h_bt(num_seqs * max_blocks, -1);
  int32_t p_idx = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t nb = (kv_lens[s] + block_size - 1) / block_size;
    for (int32_t b = 0; b < nb; ++b) {
      h_bt[s * max_blocks + b] = perm[p_idx++];
    }
  }

  std::vector<__half> h_q(static_cast<size_t>(num_tokens) * num_q_heads *
                          head_dim);
  std::vector<__half> h_gate(with_gate ? h_q.size() : 0u);
  for (auto& x : h_q) x = __float2half(dist(rng));
  for (auto& x : h_gate) x = __float2half(dist(rng) * 2.0f);

  const size_t kv_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads * head_dim;
  const size_t sh_elems =
      static_cast<size_t>(total_blocks) * block_size * num_kv_heads;
  std::vector<double> h_k_deq(kv_elems), h_v_deq(kv_elems);
  std::vector<uint8_t> h_kc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<uint8_t> h_vc_bytes(kv_elems *
                                  (codec == ONECAT_KV_FP16 ? 2u : 1u));
  std::vector<float> h_ks(sh_elems, 1.0f), h_vs(sh_elems, 1.0f);

  if (codec == ONECAT_KV_FP16) {
    for (size_t i = 0; i < kv_elems; ++i) {
      __half kh = __float2half(dist(rng));
      __half vh = __float2half(dist(rng));
      std::memcpy(&h_kc_bytes[i * 2], &kh, 2);
      std::memcpy(&h_vc_bytes[i * 2], &vh, 2);
      h_k_deq[i] = __half2float(kh);
      h_v_deq[i] = __half2float(vh);
    }
  } else if (codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    // Full [-128, 127] signed int8 range exercises exact biased-u8 boundaries.
    std::uniform_int_distribution<int> idist(-128, 127);
    std::uniform_real_distribution<float> sdist(0.004f, 0.016f);
    for (size_t sh = 0; sh < sh_elems; ++sh) {
      h_ks[sh] = sdist(rng);
      h_vs[sh] = sdist(rng);
      for (int32_t d = 0; d < head_dim; ++d) {
        const size_t idx = sh * head_dim + d;
        int8_t ki = static_cast<int8_t>(idist(rng));
        int8_t vi = static_cast<int8_t>(idist(rng));
        h_kc_bytes[idx] = static_cast<uint8_t>(ki);
        h_vc_bytes[idx] = static_cast<uint8_t>(vi);
        h_k_deq[idx] = static_cast<double>(ki) * h_ks[sh];
        h_v_deq[idx] = static_cast<double>(vi) * h_vs[sh];
      }
    }
  } else {
    std::uniform_int_distribution<int> bdist(0, 125);
    std::uniform_real_distribution<float> sdist(0.002f, 0.01f);
    for (size_t sh = 0; sh < sh_elems; ++sh) {
      h_ks[sh] = sdist(rng);
      h_vs[sh] = sdist(rng);
      for (int32_t d = 0; d < head_dim; ++d) {
        const size_t idx = sh * head_dim + d;
        uint8_t kb = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
        uint8_t vb = static_cast<uint8_t>(bdist(rng) | ((rng() & 1u) << 7));
        h_kc_bytes[idx] = kb;
        h_vc_bytes[idx] = vb;
        h_k_deq[idx] =
            static_cast<double>(host_fp8_e4m3fn_to_f32(kb)) * h_ks[sh];
        h_v_deq[idx] =
            static_cast<double>(host_fp8_e4m3fn_to_f32(vb)) * h_vs[sh];
      }
    }
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  auto ref = cpu_paged_attention_ref(
      h_q, h_k_deq, h_v_deq, h_bt, kv_lens, q_start, num_seqs, max_blocks,
      num_q_heads, num_kv_heads, head_dim, block_size, sliding_window, scale,
      true);
  if (with_gate) {
    for (size_t i = 0; i < ref.size(); ++i) {
      const double g = static_cast<double>(__half2float(h_gate[i]));
      ref[i] *= 1.0 / (1.0 + std::exp(-g));
    }
  }

  DevBuf<__half> d_q(sess, h_q.size());
  DevBuf<__half> d_gate(sess, h_gate.size());
  DevBuf<uint8_t> d_kc(sess, h_kc_bytes.size());
  DevBuf<uint8_t> d_vc(sess, h_vc_bytes.size());
  DevBuf<float> d_ks(sess, h_ks.size());
  DevBuf<float> d_vs(sess, h_vs.size());
  DevBuf<int32_t> d_bt(sess, h_bt.size());
  DevBuf<int32_t> d_sl(sess, kv_lens.size());
  DevBuf<int32_t> d_qs(sess, q_start.size());
  DevBuf<__half> d_out(sess, h_q.size());
  const size_t ws_bytes = with_workspace ? (8u * 1024u * 1024u) : 0u;
  DevBuf<uint8_t> d_ws(sess, ws_bytes);

  CHECK_TRUE(d_q.upload(h_q, st), "upload q");
  if (with_gate) CHECK_TRUE(d_gate.upload(h_gate, st), "upload gate");
  CHECK_TRUE(d_kc.upload(h_kc_bytes, st), "upload kc");
  CHECK_TRUE(d_vc.upload(h_vc_bytes, st), "upload vc");
  CHECK_TRUE(d_ks.upload(h_ks, st), "upload ks");
  CHECK_TRUE(d_vs.upload(h_vs, st), "upload vs");
  CHECK_TRUE(d_bt.upload(h_bt, st), "upload bt");
  CHECK_TRUE(d_sl.upload(kv_lens, st), "upload sl");
  CHECK_TRUE(d_qs.upload(q_start, st), "upload qs");

  OnecatPagedAttnDesc desc{};
  desc.q = d_q.ptr;
  desc.k_cache = d_kc.ptr;
  desc.v_cache = d_vc.ptr;
  desc.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks.ptr;
  desc.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs.ptr;
  desc.block_table = d_bt.ptr;
  desc.seq_lens = d_sl.ptr;
  desc.query_start_loc = d_qs.ptr;
  desc.output = d_out.ptr;
  desc.workspace = with_workspace ? d_ws.ptr : nullptr;
  desc.workspace_bytes = ws_bytes;
  desc.num_seqs = num_seqs;
  desc.num_tokens = num_tokens;
  desc.max_q_len = max_q_len;
  desc.max_kv_len = max_kv_len;
  desc.max_blocks_per_seq = max_blocks;
  desc.num_q_heads = num_q_heads;
  desc.num_kv_heads = num_kv_heads;
  desc.head_dim = head_dim;
  desc.block_size = block_size;
  desc.sliding_window = sliding_window;
  desc.softmax_scale = scale;
  desc.kv_codec = codec;
  desc.is_causal = true;

  if (with_gate) {
    CHECK_OK(onecat_paged_attention_gated_fp16(sess, &desc, d_gate.ptr, st));
  } else {
    CHECK_OK(onecat_paged_attention(sess, &desc, st));
  }

  std::vector<__half> h_out;
  CHECK_TRUE(d_out.download(h_out, st), "download gqa_verify out");
  std::vector<double> got(h_out.size());
  for (size_t i = 0; i < h_out.size(); ++i) got[i] = __half2float(h_out[i]);

  const double cos_sim = cosine_similarity(got, ref);
  const double mad = max_abs_diff(got, ref);
  std::printf("       %-42s cos=%.6f max_err=%.3e\n", label, cos_sim, mad);
  CHECK_TRUE(cos_sim >= 0.9999, "gqa_verify cosine >= 0.9999");
  CHECK_TRUE(mad < 5e-3, "gqa_verify max abs diff < 5e-3");
  return true;
}

bool test_paged_attention_all(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_paged_attention (HMMA884 Prefill + Split-K Decode, "
      "D=64/128/256)\n");
  if (!run_paged_attn_case(sess, st, "prefill D=64 FP16 bs=16", 64, 16,
                           {71, 33}, {95, 50}, 0, ONECAT_KV_FP16, false))
    return false;
  if (!run_paged_attn_case(sess, st, "prefill D=128 FP16 bs=16", 128, 16,
                           {37, 21}, {37, 21}, 0, ONECAT_KV_FP16, false))
    return false;
  if (!run_paged_attn_case(sess, st, "prefill D=128 FP8 bs=16", 128, 16,
                           {69, 17}, {100, 40}, 0, ONECAT_KV_FP8_E4M3, false))
    return false;
  if (!run_paged_attn_case(sess, st, "prefill D=256 INT8 bs=64 (#1740)", 256,
                           64, {35, 19}, {80, 50}, 0,
                           ONECAT_KV_INT8_PER_TOKEN_HEAD, false))
    return false;
  if (!run_paged_attn_case(sess, st, "prefill D=128 FP16 sliding=12", 128, 16,
                           {29}, {45}, 12, ONECAT_KV_FP16, false))
    return false;
  if (!run_paged_attn_case(sess, st, "decode Split-K D=128 FP16 kv=520", 128,
                           32, {1, 1}, {520, 310}, 0, ONECAT_KV_FP16, true))
    return false;
  if (!run_paged_attn_case(sess, st, "decode Split-K D=256 INT8 kv=520", 256,
                           64, {1, 4}, {520, 290}, 0,
                           ONECAT_KV_INT8_PER_TOKEN_HEAD, true))
    return false;
  if (!run_paged_attn_case(sess, st, "decode Split-K D=128 FP8 kv=300", 128, 16,
                           {1}, {300}, 0, ONECAT_KV_FP8_E4M3, true))
    return false;

  // RT=4 (BM=32, Q-in-Regs) & RT=8 (BM=64, 512t Shared-KV) D=256 GQA verify
  // regression tests (covers q_len=5x6=30, q_len=8x6=48, boundary kv_lens,
  // sliding window, multi-seq variable q_len, FP16/INT8/FP8 + gated).
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT4 Q=5 H=6/1 (30) D=256 FP16 kv=4096+g",
                                      6, 1, 256, 16, {5}, {4096}, 0,
                                      ONECAT_KV_FP16, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT4 Q=5 H=6/1 (30) D=256 INT8 kv=4096+g",
                                      6, 1, 256, 16, {5}, {4096}, 0,
                                      ONECAT_KV_INT8_PER_TOKEN_HEAD, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT4 Q=5 H=6/1 (30) D=256 FP8 kv=4096",
                                      6, 1, 256, 16, {5}, {4096}, 0,
                                      ONECAT_KV_FP8_E4M3, true, false))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=8 H=6/1 (48) D=256 FP16 kv=4096+g",
                                      6, 1, 256, 16, {8}, {4096}, 0,
                                      ONECAT_KV_FP16, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=8 H=6/1 (48) D=256 INT8 kv=4096+g",
                                      6, 1, 256, 16, {8}, {4096}, 0,
                                      ONECAT_KV_INT8_PER_TOKEN_HEAD, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=8 H=6/1 (48) D=256 INT8 kv=8192",
                                      6, 1, 256, 16, {8}, {8192}, 0,
                                      ONECAT_KV_INT8_PER_TOKEN_HEAD, true,
                                      false))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=8 H=6/1 (48) D=256 FP8 kv=4096+g",
                                      6, 1, 256, 16, {8}, {4096}, 0,
                                      ONECAT_KV_FP8_E4M3, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=6 H=6/1 (36) D=256 INT8 kv=258",
                                      6, 1, 256, 16, {6}, {258}, 0,
                                      ONECAT_KV_INT8_PER_TOKEN_HEAD, true,
                                      false))
    return false;
  if (!run_paged_attn_gqa_verify_case(sess, st,
                                      "RT8 Q=7 H=6/1 (42) D=256 FP16 kv=321",
                                      6, 1, 256, 16, {7}, {321}, 0,
                                      ONECAT_KV_FP16, true, false))
    return false;
  if (!run_paged_attn_gqa_verify_case(
          sess, st, "RT8 Q=8 H=8/1 (64) D=256 INT8 sw=512+g", 8, 1, 256, 64,
          {8}, {1024}, 512, ONECAT_KV_INT8_PER_TOKEN_HEAD, true, true))
    return false;
  if (!run_paged_attn_gqa_verify_case(
          sess, st, "RT8 Q={8,1} H=6/1 D=256 INT8 multi-seq", 6, 1, 256, 16,
          {8, 1}, {1024, 513}, 0, ONECAT_KV_INT8_PER_TOKEN_HEAD, true, true))
    return false;

  // Real Qwen3.5/3.8 HMMA884 Flash-V100 Prefill precision + timing benchmarks.
  if (!run_flash_hmma_prefill_bench(
          sess, st, "HMMA884 Q=1024 KV=2048 H=6/1 D=256 FP16", 1024, 2048, 6, 1,
          256, 64, ONECAT_KV_FP16, true))
    return false;
  if (!run_flash_hmma_prefill_bench(
          sess, st, "HMMA884 Q=1024 KV=2048 H=6/1 D=256 INT8", 1024, 2048, 6, 1,
          256, 64, ONECAT_KV_INT8_PER_TOKEN_HEAD, true))
    return false;
  if (!run_flash_hmma_prefill_bench(
          sess, st, "HMMA884 Q=2048 KV=4096 H=6/1 D=256 FP16", 2048, 4096, 6, 1,
          256, 64, ONECAT_KV_FP16, false))
    return false;
  if (!run_flash_hmma_prefill_bench(
          sess, st, "HMMA884 Q=2048 KV=4096 H=6/1 D=256 INT8", 2048, 4096, 6, 1,
          256, 64, ONECAT_KV_INT8_PER_TOKEN_HEAD, false))
    return false;
  return true;
}

// ============================================================================
// Test 5: QSA Paged Indexer Scorer (#1789 4-Warp Zero-Spill + Top-K)
// ============================================================================

bool test_qsa_index_score(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_qsa_index_score (4-warp #1789 + lexicographic top-K)\n");

  const int32_t num_seqs = 2;
  const int32_t num_rows = 35;
  const int32_t idx_heads = 4;
  const int32_t idx_dim = 128;
  const int32_t page_size = 4;
  const int32_t max_pages = 24;
  const int32_t total_cols = max_pages * page_size;
  const int32_t num_blocks = 56;
  const int32_t topk = 16;

  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<__half> h_q(static_cast<size_t>(num_rows) * idx_heads * idx_dim);
  std::vector<__half> h_k(static_cast<size_t>(num_blocks) * page_size *
                          idx_dim);
  for (auto& x : h_q) x = __float2half(dist(rng));
  for (auto& x : h_k) x = __float2half(dist(rng));

  // Force identical keys on two blocks to test lexicographic tie-breaking.
  for (int32_t d = 0; d < page_size * idx_dim; ++d) {
    h_k[static_cast<size_t>(5) * page_size * idx_dim + d] =
        h_k[static_cast<size_t>(2) * page_size * idx_dim + d];
  }

  std::vector<int32_t> h_bt(num_seqs * max_pages, -1);
  for (int32_t s = 0; s < num_seqs; ++s) {
    for (int32_t p = 0; p < max_pages; ++p) {
      h_bt[s * max_pages + p] = (s * 24 + p) % num_blocks;
    }
  }
  h_bt[0 * max_pages + 1] = 2;
  h_bt[0 * max_pages + 3] = 5;
  h_bt[1 * max_pages + 7] = -1;  // invalid block -> -inf

  std::vector<int32_t> h_t2s(num_rows);
  for (int32_t r = 0; r < num_rows; ++r) h_t2s[r] = r % num_seqs;
  const std::vector<int32_t> h_lens = {83, 62};

  DevBuf<__half> d_q(sess, h_q.size());
  DevBuf<__half> d_k(sess, h_k.size());
  DevBuf<int32_t> d_bt(sess, h_bt.size());
  DevBuf<int32_t> d_t2s(sess, h_t2s.size());
  DevBuf<int32_t> d_lens(sess, h_lens.size());
  DevBuf<float> d_scores(sess, static_cast<size_t>(num_rows) * total_cols);
  DevBuf<int32_t> d_topk(sess, static_cast<size_t>(num_rows) * topk);

  CHECK_TRUE(d_q.upload(h_q, st), "ul q");
  CHECK_TRUE(d_k.upload(h_k, st), "ul k");
  CHECK_TRUE(d_bt.upload(h_bt, st), "ul bt");
  CHECK_TRUE(d_t2s.upload(h_t2s, st), "ul t2s");
  CHECK_TRUE(d_lens.upload(h_lens, st), "ul lens");

  OnecatQsaScorerDesc desc{};
  desc.q_idx = d_q.ptr;
  desc.k_idx_cache = d_k.ptr;
  desc.block_table = d_bt.ptr;
  desc.token_to_seq = d_t2s.ptr;
  desc.seq_lens = d_lens.ptr;
  desc.out_scores = d_scores.ptr;
  desc.out_topk_indices = d_topk.ptr;
  desc.num_rows = num_rows;
  desc.idx_heads = idx_heads;
  desc.idx_dim = idx_dim;
  desc.page_size = page_size;
  desc.max_pages = max_pages;
  desc.topk = topk;

  CHECK_OK(onecat_qsa_index_score(sess, &desc, st));

  std::vector<float> h_scores;
  std::vector<int32_t> h_topk;
  CHECK_TRUE(d_scores.download(h_scores, st), "dl scores");
  CHECK_TRUE(d_topk.download(h_topk, st), "dl topk");

  double worst = 0.0;
  for (int32_t r = 0; r < num_rows; ++r) {
    const int32_t seq = h_t2s[r];
    const int32_t vis = std::min(h_lens[seq], total_cols);
    std::vector<std::pair<float, int32_t>> ref_cols;
    for (int32_t col = 0; col < total_cols; ++col) {
      const float got = h_scores[r * total_cols + col];
      const int32_t pb = h_bt[seq * max_pages + (col / page_size)];
      if (col >= vis || pb < 0) {
        CHECK_TRUE(std::isinf(got) && got < 0.0f, "masked QSA score is -inf");
        if (col < vis) ref_cols.push_back({-INFINITY, col});
        continue;
      }
      float head_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int32_t h = 0; h < 4; ++h) {
        double dot = 0.0;
        for (int32_t d = 0; d < idx_dim; ++d) {
          const float qv = __half2float(h_q[(r * 4 + h) * idx_dim + d]);
          const float kv = __half2float(
              h_k[(pb * page_size + (col % page_size)) * idx_dim + d]);
          dot += static_cast<double>(qv) * static_cast<double>(kv);
        }
        head_vals[h] = std::max(static_cast<float>(dot), 0.0f);
      }
      const float ref =
          ((head_vals[0] + head_vals[1]) + head_vals[2]) + head_vals[3];
      worst = std::max(worst, std::abs(static_cast<double>(got - ref)));
      ref_cols.push_back({got, col});
    }
    std::sort(ref_cols.begin(), ref_cols.end(),
              [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
              });
    for (int32_t k = 0; k < topk; ++k) {
      CHECK_TRUE(h_topk[r * topk + k] == ref_cols[k].second,
                 "QSA top-K exact lexicographic match");
    }
  }
  std::printf("       QSA score max abs diff = %.3e, top-%d 100%% exact!\n",
              worst, topk);
  CHECK_TRUE(worst < 2e-3, "QSA score error < 2e-3");
  return true;
}

// ============================================================================
// Test 6 & 7: GDN Split + Fused Forward (FP64 Ref + Prefill == Incremental
// Decode)
// ============================================================================

struct GdnCpuRefResult {
  std::vector<double> output;
  std::vector<double> ssm_state;
  std::vector<__half> conv_state;
};

GdnCpuRefResult cpu_gdn_ref_fp64(
    const std::vector<__half>& qkv, const std::vector<__half>& z,
    const std::vector<__half>& b, const std::vector<__half>& a,
    const std::vector<__half>& conv_w, const std::vector<__half>& conv_b,
    const std::vector<float>& a_log, const std::vector<float>& dt_bias,
    const std::vector<__half>& norm_w, std::vector<__half> conv_state,
    std::vector<double> ssm_state, const std::vector<int32_t>& state_slots,
    const std::vector<int32_t>& q_start, int32_t num_seqs, int32_t num_k_heads,
    int32_t num_v_heads, int32_t k_dim, int32_t v_dim, int32_t conv_k,
    float rms_eps, bool gemma_norm) {
  const int32_t num_tokens = q_start[num_seqs];
  const int32_t total_v = num_v_heads * v_dim;
  const int32_t total_k = num_k_heads * k_dim;
  const int32_t qkv_dim = 2 * total_k + total_v;
  const int32_t state_len = conv_k - 1;
  const int32_t gqa = num_v_heads / num_k_heads;

  std::vector<double> out(static_cast<size_t>(num_tokens) * total_v, 0.0);

  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t bos = q_start[s];
    const int32_t eos = q_start[s + 1];
    const int32_t seq_len = eos - bos;
    const int32_t slot = state_slots[s];
    if (slot < 0 || seq_len <= 0) continue;

    // 1. CausalConv1D + SiLU over all qkv_dim channels.
    std::vector<double> act_qkv(static_cast<size_t>(seq_len) * qkv_dim, 0.0);
    for (int32_t c = 0; c < qkv_dim; ++c) {
      std::vector<double> hist(state_len + seq_len);
      for (int32_t j = 0; j < state_len; ++j) {
        hist[j] = __half2float(
            conv_state[(static_cast<size_t>(slot) * qkv_dim + c) * state_len +
                       j]);
      }
      for (int32_t t = 0; t < seq_len; ++t) {
        hist[state_len + t] =
            __half2float(qkv[static_cast<size_t>(bos + t) * qkv_dim + c]);
      }
      for (int32_t t = 0; t < seq_len; ++t) {
        double acc =
            conv_b.empty() ? 0.0 : static_cast<double>(__half2float(conv_b[c]));
        for (int32_t j = 0; j < conv_k; ++j) {
          acc += hist[t + j] *
                 static_cast<double>(__half2float(conv_w[c * conv_k + j]));
        }
        act_qkv[t * qkv_dim + c] = acc / (1.0 + std::exp(-acc));
      }
      for (int32_t j = 0; j < state_len; ++j) {
        const int32_t idx = seq_len + j;
        if (idx < state_len) {
          conv_state[(static_cast<size_t>(slot) * qkv_dim + c) * state_len +
                     j] =
              conv_state[(static_cast<size_t>(slot) * qkv_dim + c) * state_len +
                         idx];
        } else {
          conv_state[(static_cast<size_t>(slot) * qkv_dim + c) * state_len +
                     j] =
              qkv[static_cast<size_t>(bos + idx - state_len) * qkv_dim + c];
        }
      }
    }

    // 2. Recurrent DeltaRule per v_head + Gated RMSNorm.
    for (int32_t vh = 0; vh < num_v_heads; ++vh) {
      const int32_t kh = vh / gqa;
      const size_t st_base =
          (static_cast<size_t>(slot) * num_v_heads + vh) * k_dim * v_dim;

      for (int32_t t = 0; t < seq_len; ++t) {
        const int32_t tok = bos + t;
        std::vector<double> qv(k_dim), kv(k_dim), vv(v_dim);
        double qsq = 0.0, ksq = 0.0;
        for (int32_t kd = 0; kd < k_dim; ++kd) {
          qv[kd] = act_qkv[t * qkv_dim + kh * k_dim + kd];
          kv[kd] = act_qkv[t * qkv_dim + total_k + kh * k_dim + kd];
          qsq += qv[kd] * qv[kd];
          ksq += kv[kd] * kv[kd];
        }
        const double q_scale = (1.0 / std::sqrt(qsq + 1e-6)) /
                               std::sqrt(static_cast<double>(k_dim));
        const double k_scale = 1.0 / std::sqrt(ksq + 1e-6);
        for (int32_t kd = 0; kd < k_dim; ++kd) {
          qv[kd] *= q_scale;
          kv[kd] *= k_scale;
        }
        for (int32_t vd = 0; vd < v_dim; ++vd) {
          vv[vd] = act_qkv[t * qkv_dim + 2 * total_k + vh * v_dim + vd];
        }

        const double av = __half2float(a[tok * num_v_heads + vh]);
        const double bv = __half2float(b[tok * num_v_heads + vh]);
        const double x = av + static_cast<double>(dt_bias[vh]);
        const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
        const double g = -std::exp(static_cast<double>(a_log[vh])) * sp;
        const double decay = std::exp(g);
        const double beta = 1.0 / (1.0 + std::exp(-bv));

        // S *= decay
        for (int32_t i = 0; i < k_dim * v_dim; ++i) {
          ssm_state[st_base + i] *= decay;
        }
        std::vector<double> ov(v_dim, 0.0);
        for (int32_t vd = 0; vd < v_dim; ++vd) {
          double kv_mem = 0.0;
          for (int32_t kd = 0; kd < k_dim; ++kd) {
            kv_mem += ssm_state[st_base + kd * v_dim + vd] * kv[kd];
          }
          const double delta = (vv[vd] - kv_mem) * beta;
          double o_acc = 0.0;
          for (int32_t kd = 0; kd < k_dim; ++kd) {
            ssm_state[st_base + kd * v_dim + vd] += kv[kd] * delta;
            o_acc += ssm_state[st_base + kd * v_dim + vd] * qv[kd];
          }
          ov[vd] = o_acc;
        }

        // Gated RMSNorm (norm_before_gate = True, SiLU)
        double osq = 0.0;
        for (int32_t vd = 0; vd < v_dim; ++vd) osq += ov[vd] * ov[vd];
        const double rstd = 1.0 / std::sqrt(osq / v_dim + rms_eps);
        for (int32_t vd = 0; vd < v_dim; ++vd) {
          double nw = static_cast<double>(__half2float(norm_w[vd])) +
                      (gemma_norm ? 1.0 : 0.0);
          double zv = __half2float(z[tok * total_v + vh * v_dim + vd]);
          double silu_z = zv / (1.0 + std::exp(-zv));
          out[tok * total_v + vh * v_dim + vd] = (ov[vd] * rstd) * nw * silu_z;
        }
      }
    }
  }
  return {out, ssm_state, conv_state};
}

bool test_gdn_split_and_forward(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_split_qkvz_ba & test_gdn_forward (128x128 FP64 + "
      "prefill==decode)\n");

  // 1. Test onecat_gdn_split_qkvz_ba (exact bitwise equality)
  {
    const int32_t ntok = 19, qkv_d = 1024, z_d = 512, ba_d = 6;
    std::vector<uint16_t> h_mqkvz(ntok * (qkv_d + z_d));
    std::vector<uint16_t> h_mba(ntok * 2 * ba_d);
    for (size_t i = 0; i < h_mqkvz.size(); ++i)
      h_mqkvz[i] = static_cast<uint16_t>((i * 2654435761u) & 0xFFFFu);
    for (size_t i = 0; i < h_mba.size(); ++i)
      h_mba[i] = static_cast<uint16_t>((i * 40503u + 17u) & 0xFFFFu);

    DevBuf<uint16_t> d_mq(sess, h_mqkvz.size()), d_mb(sess, h_mba.size());
    DevBuf<uint16_t> d_qkv(sess, ntok * qkv_d), d_z(sess, ntok * z_d);
    DevBuf<uint16_t> d_b(sess, ntok * ba_d), d_a(sess, ntok * ba_d);
    CHECK_TRUE(d_mq.upload(h_mqkvz, st), "ul mqkvz");
    CHECK_TRUE(d_mb.upload(h_mba, st), "ul mba");

    OnecatGdnSplitDesc split_desc{};
    split_desc.mixed_qkvz = d_mq.ptr;
    split_desc.mixed_ba = d_mb.ptr;
    split_desc.out_qkv = d_qkv.ptr;
    split_desc.out_z = d_z.ptr;
    split_desc.out_b = d_b.ptr;
    split_desc.out_a = d_a.ptr;
    split_desc.num_tokens = ntok;
    split_desc.qkv_dim = qkv_d;
    split_desc.z_dim = z_d;
    split_desc.ba_dim = ba_d;
    CHECK_OK(onecat_gdn_split_qkvz_ba(&split_desc, st));
    std::vector<uint16_t> o_qkv, o_z, o_b, o_a;
    CHECK_TRUE(d_qkv.download(o_qkv, st), "dl qkv");
    CHECK_TRUE(d_z.download(o_z, st), "dl z");
    CHECK_TRUE(d_b.download(o_b, st), "dl b");
    CHECK_TRUE(d_a.download(o_a, st), "dl a");

    for (int32_t r = 0; r < ntok; ++r) {
      for (int32_t c = 0; c < qkv_d; ++c)
        CHECK_TRUE(o_qkv[r * qkv_d + c] == h_mqkvz[r * (qkv_d + z_d) + c],
                   "split qkv bitwise exact");
      for (int32_t c = 0; c < z_d; ++c)
        CHECK_TRUE(o_z[r * z_d + c] == h_mqkvz[r * (qkv_d + z_d) + qkv_d + c],
                   "split z bitwise exact");
      for (int32_t c = 0; c < ba_d; ++c) {
        CHECK_TRUE(o_b[r * ba_d + c] == h_mba[r * 2 * ba_d + c],
                   "split b bitwise exact");
        CHECK_TRUE(o_a[r * ba_d + c] == h_mba[r * 2 * ba_d + ba_d + c],
                   "split a bitwise exact");
      }
    }
  }

  // 2. Test onecat_gdn_forward (K=128, V=128, H=2, HV=6 GQA=3, conv_k=4)
  const int32_t num_k_heads = 2;
  const int32_t num_v_heads = 6;
  const int32_t k_dim = 128;
  const int32_t v_dim = 128;
  const int32_t conv_k = 4;
  const int32_t state_len = conv_k - 1;
  const int32_t qkv_dim = 2 * num_k_heads * k_dim + num_v_heads * v_dim;
  const int32_t total_v = num_v_heads * v_dim;
  const int32_t max_slots = 4;
  const float eps = 1e-6f;

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  const int32_t num_seqs = 2;
  const std::vector<int32_t> h_q_start = {0, 9, 15};
  const int32_t num_tokens = h_q_start[num_seqs];
  const std::vector<int32_t> h_slots = {2, 0};

  std::vector<__half> h_qkv(num_tokens * qkv_dim), h_z(num_tokens * total_v);
  std::vector<__half> h_b(num_tokens * num_v_heads),
      h_a(num_tokens * num_v_heads);
  std::vector<__half> h_cw(qkv_dim * conv_k), h_cb(qkv_dim), h_nw(v_dim);
  std::vector<float> h_alog(num_v_heads), h_dtb(num_v_heads);
  std::vector<__half> h_cstate(max_slots * qkv_dim * state_len);
  std::vector<float> h_sstate(max_slots * num_v_heads * k_dim * v_dim);

  for (auto& x : h_qkv) x = __float2half(dist(rng));
  for (auto& x : h_z) x = __float2half(dist(rng));
  for (auto& x : h_b) x = __float2half(dist(rng));
  for (auto& x : h_a) x = __float2half(dist(rng));
  for (auto& x : h_cw) x = __float2half(0.4f * dist(rng));
  for (auto& x : h_cb) x = __float2half(0.1f * dist(rng));
  for (auto& x : h_nw) x = __float2half(1.0f + 0.2f * dist(rng));
  for (auto& x : h_alog) x = -1.5f + 0.5f * dist(rng);
  for (auto& x : h_dtb) x = 0.5f * dist(rng);
  for (auto& x : h_cstate) x = __float2half(0.2f * dist(rng));
  for (auto& x : h_sstate) x = 0.1f * dist(rng);

  std::vector<double> h_sstate_d(h_sstate.begin(), h_sstate.end());
  auto ref = cpu_gdn_ref_fp64(h_qkv, h_z, h_b, h_a, h_cw, h_cb, h_alog, h_dtb,
                              h_nw, h_cstate, h_sstate_d, h_slots, h_q_start,
                              num_seqs, num_k_heads, num_v_heads, k_dim, v_dim,
                              conv_k, eps, false);

  DevBuf<__half> d_qkv(sess, h_qkv.size()), d_z(sess, h_z.size());
  DevBuf<__half> d_b(sess, h_b.size()), d_a(sess, h_a.size());
  DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size());
  DevBuf<__half> d_nw(sess, h_nw.size()), d_cstate(sess, h_cstate.size());
  DevBuf<__half> d_out(sess, num_tokens * total_v);
  DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size());
  DevBuf<float> d_sstate(sess, h_sstate.size());
  DevBuf<int32_t> d_slots(sess, h_slots.size()),
      d_qstart(sess, h_q_start.size());

  CHECK_TRUE(d_qkv.upload(h_qkv, st), "ul qkv");
  CHECK_TRUE(d_z.upload(h_z, st), "ul z");
  CHECK_TRUE(d_b.upload(h_b, st), "ul b");
  CHECK_TRUE(d_a.upload(h_a, st), "ul a");
  CHECK_TRUE(d_cw.upload(h_cw, st), "ul cw");
  CHECK_TRUE(d_cb.upload(h_cb, st), "ul cb");
  CHECK_TRUE(d_nw.upload(h_nw, st), "ul nw");
  CHECK_TRUE(d_alog.upload(h_alog, st), "ul alog");
  CHECK_TRUE(d_dtb.upload(h_dtb, st), "ul dtb");
  CHECK_TRUE(d_cstate.upload(h_cstate, st), "ul cstate");
  CHECK_TRUE(d_sstate.upload(h_sstate, st), "ul sstate");
  CHECK_TRUE(d_slots.upload(h_slots, st), "ul slots");
  CHECK_TRUE(d_qstart.upload(h_q_start, st), "ul qstart");

  OnecatGdnStepDesc desc{};
  desc.qkv = d_qkv.ptr;
  desc.z = d_z.ptr;
  desc.b = d_b.ptr;
  desc.a = d_a.ptr;
  desc.conv_weight = d_cw.ptr;
  desc.conv_bias = d_cb.ptr;
  desc.a_log = d_alog.ptr;
  desc.dt_bias = d_dtb.ptr;
  desc.norm_weight = d_nw.ptr;
  desc.conv_state = d_cstate.ptr;
  desc.ssm_state = d_sstate.ptr;
  desc.state_slots = d_slots.ptr;
  desc.out_state_slots = nullptr;
  desc.query_start_loc = d_qstart.ptr;
  desc.output = d_out.ptr;
  desc.workspace = nullptr;
  desc.workspace_bytes = 0;
  desc.num_seqs = num_seqs;
  desc.num_tokens = num_tokens;
  desc.num_k_heads = num_k_heads;
  desc.num_v_heads = num_v_heads;
  desc.k_head_dim = k_dim;
  desc.v_head_dim = v_dim;
  desc.conv_kernel = conv_k;
  desc.rms_eps = eps;
  desc.dt_bias_fp32 = true;
  desc.gemma_norm = false;

  CHECK_OK(onecat_gdn_forward(sess, &desc, st));

  std::vector<__half> got_out_h, got_cstate;
  std::vector<float> got_sstate_f;
  CHECK_TRUE(d_out.download(got_out_h, st), "dl gdn out");
  CHECK_TRUE(d_cstate.download(got_cstate, st), "dl cstate");
  CHECK_TRUE(d_sstate.download(got_sstate_f, st), "dl sstate");

  std::vector<double> got_out(got_out_h.size());
  for (size_t i = 0; i < got_out_h.size(); ++i)
    got_out[i] = __half2float(got_out_h[i]);
  std::vector<double> got_sstate(got_sstate_f.begin(), got_sstate_f.end());

  const double out_cos = cosine_similarity(got_out, ref.output);
  const double st_cos = cosine_similarity(got_sstate, ref.ssm_state);
  const double out_mad = max_abs_diff(got_out, ref.output);
  std::printf(
      "       GDN prefill vs FP64: out_cos=%.6f state_cos=%.6f "
      "out_max_err=%.3e\n",
      out_cos, st_cos, out_mad);
  CHECK_TRUE(out_cos >= 0.9999, "GDN output cosine >= 0.9999");
  CHECK_TRUE(st_cos >= 0.9999, "GDN ssm_state cosine >= 0.9999");
  CHECK_TRUE(got_cstate.size() == ref.conv_state.size(), "conv_state size");
  for (size_t i = 0; i < got_cstate.size(); ++i) {
    CHECK_TRUE(
        __half_as_ushort(got_cstate[i]) == __half_as_ushort(ref.conv_state[i]),
        "conv_state bitwise exact vs CPU");
  }

  // 3. Incremental 1-token decode consistency vs 9-token prefill (seq 0 on slot
  // 2) Copy initial slot 2 state into slot 3 and step 9 times (1 token per
  // step).
  std::vector<__half> dec_cstate = h_cstate;
  std::vector<float> dec_sstate = h_sstate;
  const size_t c_slot_sz = static_cast<size_t>(qkv_dim) * state_len;
  const size_t s_slot_sz = static_cast<size_t>(num_v_heads) * k_dim * v_dim;
  std::copy(dec_cstate.begin() + 2 * c_slot_sz,
            dec_cstate.begin() + 3 * c_slot_sz,
            dec_cstate.begin() + 3 * c_slot_sz);
  std::copy(dec_sstate.begin() + 2 * s_slot_sz,
            dec_sstate.begin() + 3 * s_slot_sz,
            dec_sstate.begin() + 3 * s_slot_sz);

  CHECK_TRUE(d_cstate.upload(dec_cstate, st), "ul dec cstate");
  CHECK_TRUE(d_sstate.upload(dec_sstate, st), "ul dec sstate");

  DevBuf<int32_t> d_slot1(sess, 1), d_qs1(sess, 2);
  CHECK_TRUE(d_slot1.upload(std::vector<int32_t>{3}, st), "ul slot 3");
  CHECK_TRUE(d_qs1.upload(std::vector<int32_t>{0, 1}, st), "ul qs1");
  DevBuf<__half> d_dec_out(sess, total_v);

  std::vector<double> dec_outputs(9 * total_v);
  for (int32_t t = 0; t < 9; ++t) {
    OnecatGdnStepDesc dstep = desc;
    dstep.qkv = d_qkv.ptr + static_cast<size_t>(t) * qkv_dim;
    dstep.z = d_z.ptr + static_cast<size_t>(t) * total_v;
    dstep.b = d_b.ptr + static_cast<size_t>(t) * num_v_heads;
    dstep.a = d_a.ptr + static_cast<size_t>(t) * num_v_heads;
    dstep.state_slots = d_slot1.ptr;
    dstep.query_start_loc = d_qs1.ptr;
    dstep.output = d_dec_out.ptr;
    dstep.num_seqs = 1;
    dstep.num_tokens = 1;
    CHECK_OK(onecat_gdn_forward(sess, &dstep, st));
    std::vector<__half> step_out;
    CHECK_TRUE(d_dec_out.download(step_out, st), "dl step out");
    for (int32_t i = 0; i < total_v; ++i) {
      dec_outputs[t * total_v + i] = __half2float(step_out[i]);
    }
  }

  std::vector<__half> dec_final_cs;
  std::vector<float> dec_final_ss;
  CHECK_TRUE(d_cstate.download(dec_final_cs, st), "dl dec cs");
  CHECK_TRUE(d_sstate.download(dec_final_ss, st), "dl dec ss");

  std::vector<double> pref_seq0(got_out.begin(), got_out.begin() + 9 * total_v);
  const double inc_cos = cosine_similarity(pref_seq0, dec_outputs);
  const double inc_mad = max_abs_diff(pref_seq0, dec_outputs);
  double st_diff = 0.0;
  for (size_t i = 0; i < s_slot_sz; ++i) {
    st_diff = std::max(
        st_diff,
        std::abs(static_cast<double>(got_sstate_f[2 * s_slot_sz + i]) -
                 static_cast<double>(dec_final_ss[3 * s_slot_sz + i])));
  }
  std::printf(
      "       GDN prefill vs 9x decode: cos=%.6f out_diff=%.3e "
      "state_diff=%.3e\n",
      inc_cos, inc_mad, st_diff);
  CHECK_TRUE(inc_cos >= 0.99999, "GDN prefill == incremental decode cos");
  CHECK_TRUE(st_diff < 1e-4, "GDN prefill == incremental decode ssm_state");
  for (size_t i = 0; i < c_slot_sz; ++i) {
    CHECK_TRUE(__half_as_ushort(got_cstate[2 * c_slot_sz + i]) ==
                   __half_as_ushort(dec_final_cs[3 * c_slot_sz + i]),
               "GDN prefill == incremental decode conv_state");
  }
  return true;
}

// ============================================================================
// Test 7B: GDN Speculative Verify (out_state_slots, seq_len=5, bit-exact)
// ============================================================================

bool test_gdn_spec_verify(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_spec_verify (out_state_slots, seq_len=5, bit-exact)\n");

  const int32_t num_k_heads = 4;
  const int32_t num_v_heads = 12;
  const int32_t k_dim = 128;
  const int32_t v_dim = 128;
  const int32_t conv_k = 4;
  const int32_t state_len = conv_k - 1;
  const int32_t qkv_dim = 2 * num_k_heads * k_dim + num_v_heads * v_dim;
  const int32_t total_v = num_v_heads * v_dim;
  const int32_t seq_len = 5;
  const int32_t max_slots = 10;
  const float eps = 1e-6f;

  std::mt19937 rng(9001);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<__half> h_qkv(seq_len * qkv_dim), h_z(seq_len * total_v);
  std::vector<__half> h_b(seq_len * num_v_heads), h_a(seq_len * num_v_heads);
  std::vector<__half> h_cw(qkv_dim * conv_k), h_cb(qkv_dim), h_nw(v_dim);
  std::vector<float> h_alog(num_v_heads), h_dtb(num_v_heads);
  const size_t c_slot_sz = static_cast<size_t>(qkv_dim) * state_len;
  const size_t s_slot_sz = static_cast<size_t>(num_v_heads) * k_dim * v_dim;
  std::vector<__half> h_cstate(max_slots * c_slot_sz, __float2half(0.0f));
  std::vector<float> h_sstate(max_slots * s_slot_sz, 0.0f);

  for (auto& x : h_qkv) x = __float2half(dist(rng));
  for (auto& x : h_z) x = __float2half(dist(rng));
  for (auto& x : h_b) x = __float2half(dist(rng));
  for (auto& x : h_a) x = __float2half(dist(rng));
  for (auto& x : h_cw) x = __float2half(0.4f * dist(rng));
  for (auto& x : h_cb) x = __float2half(0.1f * dist(rng));
  for (auto& x : h_nw) x = __float2half(1.0f + 0.2f * dist(rng));
  for (auto& x : h_alog) x = -1.5f + 0.5f * dist(rng);
  for (auto& x : h_dtb) x = 0.5f * dist(rng);

  // Populate initial input slot 1, and copy identically into slot 9 for 1-by-1
  // ref.
  for (size_t i = 0; i < c_slot_sz; ++i) {
    __half v = __float2half(0.25f * dist(rng));
    h_cstate[1 * c_slot_sz + i] = v;
    h_cstate[9 * c_slot_sz + i] = v;
  }
  for (size_t i = 0; i < s_slot_sz; ++i) {
    float v = 0.15f * dist(rng);
    h_sstate[1 * s_slot_sz + i] = v;
    h_sstate[9 * s_slot_sz + i] = v;
  }

  const std::vector<int32_t> h_in_slot = {1};
  const std::vector<int32_t> h_out_slots = {3, 4, 5, 6, 7};
  const std::vector<int32_t> h_qs = {0, seq_len};

  DevBuf<__half> d_qkv(sess, h_qkv.size()), d_z(sess, h_z.size());
  DevBuf<__half> d_b(sess, h_b.size()), d_a(sess, h_a.size());
  DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size());
  DevBuf<__half> d_nw(sess, h_nw.size()), d_cstate(sess, h_cstate.size());
  DevBuf<__half> d_out_ver(sess, seq_len * total_v), d_out_step(sess, total_v);
  DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size());
  DevBuf<float> d_sstate(sess, h_sstate.size());
  DevBuf<int32_t> d_in_slot(sess, 1), d_out_slots(sess, seq_len), d_qs(sess, 2);
  DevBuf<int32_t> d_ref_slot(sess, 1), d_qs1(sess, 2);

  CHECK_TRUE(d_qkv.upload(h_qkv, st), "ul qkv");
  CHECK_TRUE(d_z.upload(h_z, st), "ul z");
  CHECK_TRUE(d_b.upload(h_b, st), "ul b");
  CHECK_TRUE(d_a.upload(h_a, st), "ul a");
  CHECK_TRUE(d_cw.upload(h_cw, st), "ul cw");
  CHECK_TRUE(d_cb.upload(h_cb, st), "ul cb");
  CHECK_TRUE(d_nw.upload(h_nw, st), "ul nw");
  CHECK_TRUE(d_alog.upload(h_alog, st), "ul alog");
  CHECK_TRUE(d_dtb.upload(h_dtb, st), "ul dtb");
  CHECK_TRUE(d_cstate.upload(h_cstate, st), "ul cstate");
  CHECK_TRUE(d_sstate.upload(h_sstate, st), "ul sstate");
  CHECK_TRUE(d_in_slot.upload(h_in_slot, st), "ul in_slot");
  CHECK_TRUE(d_out_slots.upload(h_out_slots, st), "ul out_slots");
  CHECK_TRUE(d_qs.upload(h_qs, st), "ul qs");
  CHECK_TRUE(d_ref_slot.upload(std::vector<int32_t>{9}, st), "ul ref_slot");
  CHECK_TRUE(d_qs1.upload(std::vector<int32_t>{0, 1}, st), "ul qs1");

  OnecatGdnStepDesc desc{};
  desc.qkv = d_qkv.ptr;
  desc.z = d_z.ptr;
  desc.b = d_b.ptr;
  desc.a = d_a.ptr;
  desc.conv_weight = d_cw.ptr;
  desc.conv_bias = d_cb.ptr;
  desc.a_log = d_alog.ptr;
  desc.dt_bias = d_dtb.ptr;
  desc.norm_weight = d_nw.ptr;
  desc.conv_state = d_cstate.ptr;
  desc.ssm_state = d_sstate.ptr;
  desc.state_slots = d_in_slot.ptr;
  desc.out_state_slots = d_out_slots.ptr;
  desc.query_start_loc = d_qs.ptr;
  desc.output = d_out_ver.ptr;
  desc.workspace = nullptr;
  desc.workspace_bytes = 0;
  desc.num_seqs = 1;
  desc.num_tokens = seq_len;
  desc.num_k_heads = num_k_heads;
  desc.num_v_heads = num_v_heads;
  desc.k_head_dim = k_dim;
  desc.v_head_dim = v_dim;
  desc.conv_kernel = conv_k;
  desc.rms_eps = eps;
  desc.dt_bias_fp32 = true;
  desc.gemma_norm = false;

  CHECK_OK(onecat_gdn_forward(sess, &desc, st));

  std::vector<__half> ver_out, ver_cs;
  std::vector<float> ver_ss;
  CHECK_TRUE(d_out_ver.download(ver_out, st), "dl ver out");
  CHECK_TRUE(d_cstate.download(ver_cs, st), "dl ver cs");
  CHECK_TRUE(d_sstate.download(ver_ss, st), "dl ver ss");

  // 1. Verify input slot 1 is 100% bit-for-bit untouched!
  for (size_t i = 0; i < c_slot_sz; ++i) {
    CHECK_TRUE(__half_as_ushort(ver_cs[1 * c_slot_sz + i]) ==
                   __half_as_ushort(h_cstate[1 * c_slot_sz + i]),
               "spec verify input conv_state slot untouched");
  }
  for (size_t i = 0; i < s_slot_sz; ++i) {
    CHECK_TRUE(std::memcmp(&ver_ss[1 * s_slot_sz + i],
                           &h_sstate[1 * s_slot_sz + i], sizeof(float)) == 0,
               "spec verify input ssm_state slot untouched");
  }

  // 2. Step sequentially 1-by-1 on slot 9 and verify EVERY slot t=0..4
  // bit-for-bit!
  for (int32_t t = 0; t < seq_len; ++t) {
    OnecatGdnStepDesc step = desc;
    step.qkv = d_qkv.ptr + static_cast<size_t>(t) * qkv_dim;
    step.z = d_z.ptr + static_cast<size_t>(t) * total_v;
    step.b = d_b.ptr + static_cast<size_t>(t) * num_v_heads;
    step.a = d_a.ptr + static_cast<size_t>(t) * num_v_heads;
    step.state_slots = d_ref_slot.ptr;
    step.out_state_slots = nullptr;
    step.query_start_loc = d_qs1.ptr;
    step.output = d_out_step.ptr;
    step.num_seqs = 1;
    step.num_tokens = 1;
    CHECK_OK(onecat_gdn_forward(sess, &step, st));

    std::vector<__half> ref_out, ref_cs;
    std::vector<float> ref_ss;
    CHECK_TRUE(d_out_step.download(ref_out, st), "dl step out");
    CHECK_TRUE(d_cstate.download(ref_cs, st), "dl step cs");
    CHECK_TRUE(d_sstate.download(ref_ss, st), "dl step ss");

    const int32_t os = h_out_slots[t];
    for (int32_t i = 0; i < total_v; ++i) {
      CHECK_TRUE(__half_as_ushort(ver_out[t * total_v + i]) ==
                     __half_as_ushort(ref_out[i]),
                 "spec verify output bit-exact vs 1-by-1 decode");
    }
    for (size_t i = 0; i < c_slot_sz; ++i) {
      CHECK_TRUE(__half_as_ushort(ver_cs[os * c_slot_sz + i]) ==
                     __half_as_ushort(ref_cs[9 * c_slot_sz + i]),
                 "spec verify intermediate conv_state bit-exact");
    }
    for (size_t i = 0; i < s_slot_sz; ++i) {
      CHECK_TRUE(std::memcmp(&ver_ss[os * s_slot_sz + i],
                             &ref_ss[9 * s_slot_sz + i], sizeof(float)) == 0,
                 "spec verify intermediate ssm_state bit-exact");
    }
  }
  std::printf(
      "       GDN spec verify (5 tokens): all 5 intermediate slots + "
      "input slot preservation 100%% bit-exact!\n");
  return true;
}

// ============================================================================
// Test 7B2: GDN 3-in-1 Fused Verify + FP32 Pre-RMSNorm Scratch (`o_f32_scratch`)
//   Verifies `onecat_gdn_verify_fused_3in1` with `o_f32_scratch != nullptr`
//   matches `onecat_gdn_forward_vk` across R0={0,1,2,3,5}, VStrips={1,2,4}
//   (num_seqs={1,4,8}), SiLU/Sigmoid gates, `out_k16`, and extreme small
//   pre-RMSNorm scales (1e-4 regime where FP16 staging loses precision).
// ============================================================================

bool run_gdn_verify_3in1_case(OnecatSession sess, OnecatStream st,
                              const char* label,
                              const std::vector<int32_t>& r0_lens,
                              const std::vector<int32_t>& tc_lens,
                              float v_scale, float s_scale, float rms_eps,
                              bool check_out_k16,
                              bool compare_null_f16_degrades, uint32_t seed,
                              int32_t r1_per_seq = 6) {
  const int32_t num_seqs = static_cast<int32_t>(r0_lens.size());
  const int32_t num_k_heads = 2;
  const int32_t num_v_heads = 8;
  const int32_t k_dim = 128;
  const int32_t v_dim = 128;
  const int32_t conv_k = 4;
  const int32_t state_len = conv_k - 1;
  const int32_t q_dim = num_k_heads * k_dim;
  const int32_t total_v = num_v_heads * v_dim;
  const int32_t qkv_dim = 2 * q_dim + total_v;
  const int32_t num_slots = num_seqs + 2;
  const int32_t rbuf_nmax = num_seqs;
  // Rollback/conv-history stride: mirrors `kGdnVerifyTMax` in gdn_verify.cu (Stage 2: 16).
  constexpr int32_t kTMax = 16;
  const int32_t kR1PerSeq = r1_per_seq;

  bool any_r0 = false;
  for (int32_t r : r0_lens) {
    if (r > 0) any_r0 = true;
  }

  std::vector<int32_t> h_slots(num_seqs);
  std::vector<int32_t> h_qs_r1(num_seqs + 1, 0);
  std::vector<int32_t> h_qs_ref1(num_seqs + 1, 0);
  std::vector<int32_t> h_qs_r2(num_seqs + 1, 0);
  for (int32_t s = 0; s < num_seqs; ++s) {
    h_slots[s] = s + 1;
    h_qs_r1[s + 1] = h_qs_r1[s] + (any_r0 ? kR1PerSeq : 0);
    h_qs_ref1[s + 1] = h_qs_ref1[s] + r0_lens[s];
    h_qs_r2[s + 1] = h_qs_r2[s] + tc_lens[s];
  }
  const int32_t ntok_r1 = h_qs_r1[num_seqs];
  const int32_t ntok_ref1 = h_qs_ref1[num_seqs];
  const int32_t ntok_r2 = h_qs_r2[num_seqs];
  const int32_t max_toks = std::max(ntok_r1, ntok_r2);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<__half> h_qkv_r1(static_cast<size_t>(ntok_r1) * qkv_dim);
  std::vector<__half> h_z_r1(static_cast<size_t>(ntok_r1) * total_v);
  std::vector<__half> h_b_r1(static_cast<size_t>(ntok_r1) * num_v_heads);
  std::vector<__half> h_a_r1(static_cast<size_t>(ntok_r1) * num_v_heads);
  for (auto& x : h_qkv_r1) x = __float2half(dist(rng));
  for (auto& x : h_z_r1) x = __float2half(0.8f + 0.5f * dist(rng));
  for (auto& x : h_b_r1) x = __float2half(dist(rng));
  for (auto& x : h_a_r1) x = __float2half(dist(rng));

  std::vector<__half> h_qkv_r2(static_cast<size_t>(ntok_r2) * qkv_dim);
  std::vector<__half> h_z_r2(static_cast<size_t>(ntok_r2) * total_v);
  std::vector<__half> h_b_r2(static_cast<size_t>(ntok_r2) * num_v_heads);
  std::vector<__half> h_a_r2(static_cast<size_t>(ntok_r2) * num_v_heads);
  for (auto& x : h_qkv_r2) x = __float2half(dist(rng));
  for (auto& x : h_z_r2) x = __float2half(0.8f + 0.5f * dist(rng));
  for (auto& x : h_b_r2) x = __float2half(dist(rng));
  for (auto& x : h_a_r2) x = __float2half(dist(rng));

  std::vector<__half> h_qkv_ref1(static_cast<size_t>(ntok_ref1) * qkv_dim);
  std::vector<__half> h_z_ref1(static_cast<size_t>(ntok_ref1) * total_v);
  std::vector<__half> h_b_ref1(static_cast<size_t>(ntok_ref1) * num_v_heads);
  std::vector<__half> h_a_ref1(static_cast<size_t>(ntok_ref1) * num_v_heads);
  for (int32_t s = 0; s < num_seqs; ++s) {
    for (int32_t t = 0; t < r0_lens[s]; ++t) {
      const size_t src = static_cast<size_t>(h_qs_r1[s] + t);
      const size_t dst = static_cast<size_t>(h_qs_ref1[s] + t);
      std::copy_n(&h_qkv_r1[src * qkv_dim], qkv_dim, &h_qkv_ref1[dst * qkv_dim]);
      std::copy_n(&h_z_r1[src * total_v], total_v, &h_z_ref1[dst * total_v]);
      std::copy_n(&h_b_r1[src * num_v_heads], num_v_heads,
                  &h_b_ref1[dst * num_v_heads]);
      std::copy_n(&h_a_r1[src * num_v_heads], num_v_heads,
                  &h_a_ref1[dst * num_v_heads]);
    }
  }

  std::vector<__half> h_cw(static_cast<size_t>(qkv_dim) * conv_k);
  std::vector<__half> h_cb(qkv_dim);
  std::vector<__half> h_nw(v_dim);
  std::vector<float> h_alog(num_v_heads), h_dtb(num_v_heads);
  for (int32_t c = 0; c < qkv_dim; ++c) {
    const bool is_v = (c >= 2 * q_dim);
    const float cw_scale = is_v ? v_scale : 0.4f;
    for (int32_t j = 0; j < conv_k; ++j) {
      h_cw[static_cast<size_t>(c) * conv_k + j] =
          __float2half(cw_scale * dist(rng));
    }
    h_cb[c] = __float2half((!is_v || v_scale >= 0.1f) ? (0.05f * dist(rng))
                                                      : 0.0f);
  }
  for (auto& x : h_nw) x = __float2half(1.0f + 0.15f * dist(rng));
  for (auto& x : h_alog) x = -1.5f + 0.4f * dist(rng);
  for (auto& x : h_dtb) x = 0.3f * dist(rng);

  const size_t c_slot_sz = static_cast<size_t>(qkv_dim) * state_len;
  const size_t s_slot_sz = static_cast<size_t>(num_v_heads) * k_dim * v_dim;
  std::vector<__half> h_cstate(static_cast<size_t>(num_slots) * c_slot_sz);
  std::vector<float> h_sstate(static_cast<size_t>(num_slots) * s_slot_sz);
  for (auto& x : h_cstate) x = __float2half(0.25f * dist(rng));
  for (auto& x : h_sstate) x = s_scale * dist(rng);

  DevBuf<__half> d_qkv_r1(sess, std::max<size_t>(h_qkv_r1.size(), 1));
  DevBuf<__half> d_z_r1(sess, std::max<size_t>(h_z_r1.size(), 1));
  DevBuf<__half> d_b_r1(sess, std::max<size_t>(h_b_r1.size(), 1));
  DevBuf<__half> d_a_r1(sess, std::max<size_t>(h_a_r1.size(), 1));
  DevBuf<__half> d_qkv_ref1(sess, std::max<size_t>(h_qkv_ref1.size(), 1));
  DevBuf<__half> d_z_ref1(sess, std::max<size_t>(h_z_ref1.size(), 1));
  DevBuf<__half> d_b_ref1(sess, std::max<size_t>(h_b_ref1.size(), 1));
  DevBuf<__half> d_a_ref1(sess, std::max<size_t>(h_a_ref1.size(), 1));
  DevBuf<__half> d_qkv_r2(sess, h_qkv_r2.size()), d_z_r2(sess, h_z_r2.size());
  DevBuf<__half> d_b_r2(sess, h_b_r2.size()), d_a_r2(sess, h_a_r2.size());
  DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size());
  DevBuf<__half> d_nw(sess, h_nw.size());
  DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size());
  DevBuf<__half> d_cs_ref(sess, h_cstate.size()),
      d_cs_ver(sess, h_cstate.size());
  DevBuf<float> d_ss_ref(sess, h_sstate.size()),
      d_ss_ver(sess, h_sstate.size());
  DevBuf<int32_t> d_slots(sess, num_seqs), d_qs_r1(sess, num_seqs + 1),
      d_qs_ref1(sess, num_seqs + 1), d_qs_r2(sess, num_seqs + 1);
  DevBuf<int32_t> d_rlen_zero(sess, num_seqs), d_rlen_r2(sess, num_seqs);
  DevBuf<int32_t> d_rmap_s0(sess, num_seqs), d_rmap_r2(sess, num_seqs);

  const size_t rbuf_seq_fl =
      static_cast<size_t>(kTMax) * (q_dim + total_v + num_v_heads * 2);
  const size_t rbuf_elems = 2u * static_cast<size_t>(rbuf_nmax) * rbuf_seq_fl;
  const size_t chist_elems =
      2u * static_cast<size_t>(rbuf_nmax) * kTMax * qkv_dim;
  DevBuf<float> d_rbuf(sess, rbuf_elems);
  DevBuf<__half> d_chist(sess, chist_elems);
  DevBuf<float> d_o_f32(sess, static_cast<size_t>(max_toks) * total_v);
  DevBuf<__half> d_out_r1(sess, std::max<size_t>(ntok_r1, 1) * total_v);
  DevBuf<__half> d_out_ref(sess, static_cast<size_t>(ntok_r2) * total_v);
  DevBuf<__half> d_out_ver(sess, static_cast<size_t>(ntok_r2) * total_v);
  DevBuf<__half> d_out_k16(
      sess, check_out_k16 ? (static_cast<size_t>(ntok_r2) * total_v) : 1u);

  std::vector<int32_t> h_rlen_zero(num_seqs, 0);
  std::vector<int32_t> h_rmap_s0(num_seqs), h_rmap_r2(num_seqs);
  for (int32_t s = 0; s < num_seqs; ++s) {
    h_rmap_s0[s] = (s << 1) | 0;
    h_rmap_r2[s] = (s << 1) | (any_r0 ? 1 : 0);
  }

  CHECK_TRUE(d_qkv_r1.upload(h_qkv_r1, st) && d_z_r1.upload(h_z_r1, st) &&
                 d_b_r1.upload(h_b_r1, st) && d_a_r1.upload(h_a_r1, st) &&
                 d_qkv_ref1.upload(h_qkv_ref1, st) &&
                 d_z_ref1.upload(h_z_ref1, st) &&
                 d_b_ref1.upload(h_b_ref1, st) &&
                 d_a_ref1.upload(h_a_ref1, st) &&
                 d_qkv_r2.upload(h_qkv_r2, st) && d_z_r2.upload(h_z_r2, st) &&
                 d_b_r2.upload(h_b_r2, st) && d_a_r2.upload(h_a_r2, st) &&
                 d_cw.upload(h_cw, st) && d_cb.upload(h_cb, st) &&
                 d_nw.upload(h_nw, st) && d_alog.upload(h_alog, st) &&
                 d_dtb.upload(h_dtb, st) && d_cs_ref.upload(h_cstate, st) &&
                 d_ss_ref.upload(h_sstate, st) &&
                 d_slots.upload(h_slots, st) && d_qs_r1.upload(h_qs_r1, st) &&
                 d_qs_ref1.upload(h_qs_ref1, st) &&
                 d_qs_r2.upload(h_qs_r2, st) &&
                 d_rlen_zero.upload(h_rlen_zero, st) &&
                 d_rlen_r2.upload(r0_lens, st) &&
                 d_rmap_s0.upload(h_rmap_s0, st) &&
                 d_rmap_r2.upload(h_rmap_r2, st),
             "upload gdn_verify_3in1 inputs");

  // 1. Exact reference via `onecat_gdn_forward_vk` (workspace=NULL -> FP32 seq).
  OnecatGdnStepDesc ref_desc{};
  ref_desc.conv_weight = d_cw.ptr;
  ref_desc.conv_bias = d_cb.ptr;
  ref_desc.a_log = d_alog.ptr;
  ref_desc.dt_bias = d_dtb.ptr;
  ref_desc.norm_weight = d_nw.ptr;
  ref_desc.conv_state = d_cs_ref.ptr;
  ref_desc.ssm_state = d_ss_ref.ptr;
  ref_desc.state_slots = d_slots.ptr;
  ref_desc.out_state_slots = nullptr;
  ref_desc.workspace = nullptr;
  ref_desc.workspace_bytes = 0;
  ref_desc.num_seqs = num_seqs;
  ref_desc.num_k_heads = num_k_heads;
  ref_desc.num_v_heads = num_v_heads;
  ref_desc.k_head_dim = k_dim;
  ref_desc.v_head_dim = v_dim;
  ref_desc.conv_kernel = conv_k;
  ref_desc.rms_eps = rms_eps;
  ref_desc.dt_bias_fp32 = true;
  ref_desc.gemma_norm = false;

  if (any_r0) {
    ref_desc.qkv = d_qkv_ref1.ptr;
    ref_desc.z = d_z_ref1.ptr;
    ref_desc.b = d_b_ref1.ptr;
    ref_desc.a = d_a_ref1.ptr;
    ref_desc.query_start_loc = d_qs_ref1.ptr;
    ref_desc.output = d_out_r1.ptr;
    ref_desc.num_tokens = ntok_ref1;
    CHECK_OK(onecat_gdn_forward_vk(sess, &ref_desc, st));
  }
  std::vector<__half> ref_cs_committed;
  std::vector<float> ref_ss_committed;
  CHECK_TRUE(d_cs_ref.download(ref_cs_committed, st) &&
                 d_ss_ref.download(ref_ss_committed, st),
             "dl ref committed state");

  ref_desc.qkv = d_qkv_r2.ptr;
  ref_desc.z = d_z_r2.ptr;
  ref_desc.b = d_b_r2.ptr;
  ref_desc.a = d_a_r2.ptr;
  ref_desc.query_start_loc = d_qs_r2.ptr;
  ref_desc.output = d_out_ref.ptr;
  ref_desc.num_tokens = ntok_r2;
  CHECK_OK(onecat_gdn_forward_vk(sess, &ref_desc, st));

  std::vector<__half> h_out_ref;
  CHECK_TRUE(d_out_ref.download(h_out_ref, st), "dl ref output");
  std::vector<double> ref_out_d(h_out_ref.size());
  for (size_t i = 0; i < h_out_ref.size(); ++i) {
    ref_out_d[i] = __half2float(h_out_ref[i]);
  }

  auto run_3in1_pass = [&](float* o_f32_ptr, bool with_k16,
                           std::vector<__half>& out_h,
                           std::vector<__half>& out_k16_h,
                           std::vector<__half>& cs_h,
                           std::vector<float>& ss_h) -> bool {
    CHECK_TRUE(d_cs_ver.upload(h_cstate, st) && d_ss_ver.upload(h_sstate, st),
               "reset ver state");
    CHECK_OK(onecat_memset_async(d_rbuf.ptr, 0, rbuf_elems * sizeof(float), st));
    CHECK_OK(
        onecat_memset_async(d_chist.ptr, 0, chist_elems * sizeof(__half), st));
    CHECK_OK(onecat_memset_async(
        d_out_ver.ptr, 0x7F, static_cast<size_t>(ntok_r2) * total_v * 2, st));
    if (with_k16) {
      CHECK_OK(onecat_memset_async(
          d_out_k16.ptr, 0x7F, static_cast<size_t>(ntok_r2) * total_v * 2, st));
    }

    OnecatGdnVerify3In1Desc vdesc{};
    vdesc.conv_weight = d_cw.ptr;
    vdesc.conv_bias = d_cb.ptr;
    vdesc.a_log = d_alog.ptr;
    vdesc.dt_bias = d_dtb.ptr;
    vdesc.norm_weight = d_nw.ptr;
    vdesc.conv_state = d_cs_ver.ptr;
    vdesc.ssm_state = d_ss_ver.ptr;
    vdesc.rbuf = d_rbuf.ptr;
    vdesc.conv_hist = d_chist.ptr;
    vdesc.state_slots = d_slots.ptr;
    vdesc.o_f32_scratch = o_f32_ptr;
    vdesc.num_seqs = num_seqs;
    vdesc.num_k_heads = num_k_heads;
    vdesc.num_v_heads = num_v_heads;
    vdesc.num_slots = num_slots;
    vdesc.rbuf_nmax = rbuf_nmax;
    vdesc.qkv_row_stride = qkv_dim;
    vdesc.z_row_stride = total_v;
    vdesc.ba_row_stride = num_v_heads;
    vdesc.rms_eps = rms_eps;
    vdesc.dt_bias_fp32 = true;
    vdesc.gemma_norm = false;

    if (any_r0) {
      vdesc.qkv_ptr = d_qkv_r1.ptr;
      vdesc.z_ptr = d_z_r1.ptr;
      vdesc.b_ptr = d_b_r1.ptr;
      vdesc.a_ptr = d_a_r1.ptr;
      vdesc.query_start_loc = d_qs_r1.ptr;
      vdesc.replay_lens = d_rlen_zero.ptr;
      vdesc.rmap = d_rmap_s0.ptr;
      vdesc.output = d_out_r1.ptr;
      vdesc.out_k16 = nullptr;
      vdesc.num_tokens = ntok_r1;
      CHECK_OK(onecat_gdn_verify_fused_3in1(sess, &vdesc, st));
    }

    vdesc.qkv_ptr = d_qkv_r2.ptr;
    vdesc.z_ptr = d_z_r2.ptr;
    vdesc.b_ptr = d_b_r2.ptr;
    vdesc.a_ptr = d_a_r2.ptr;
    vdesc.query_start_loc = d_qs_r2.ptr;
    vdesc.replay_lens = d_rlen_r2.ptr;
    vdesc.rmap = d_rmap_r2.ptr;
    vdesc.output = d_out_ver.ptr;
    vdesc.out_k16 = with_k16 ? d_out_k16.ptr : nullptr;
    vdesc.num_tokens = ntok_r2;
    CHECK_OK(onecat_gdn_verify_fused_3in1(sess, &vdesc, st));

    CHECK_TRUE(d_out_ver.download(out_h, st) && d_cs_ver.download(cs_h, st) &&
                   d_ss_ver.download(ss_h, st),
               "dl ver outputs/state");
    if (with_k16) {
      CHECK_TRUE(d_out_k16.download(out_k16_h, st), "dl ver out_k16");
    }
    return true;
  };

  // 2. Run 3-in-1 WITH `o_f32_scratch != nullptr`.
  std::vector<__half> ver_out_h, ver_k16_h, ver_cs_h;
  std::vector<float> ver_ss_f;
  if (!run_3in1_pass(d_o_f32.ptr, check_out_k16, ver_out_h, ver_k16_h, ver_cs_h,
                     ver_ss_f)) {
    return false;
  }

  for (size_t i = 0; i < ver_cs_h.size(); ++i) {
    CHECK_TRUE(__half_as_ushort(ver_cs_h[i]) ==
                   __half_as_ushort(ref_cs_committed[i]),
               "gdn_verify_3in1 committed conv_state bit-exact vs forward_vk");
  }
  std::vector<double> ver_ss_d(ver_ss_f.begin(), ver_ss_f.end());
  std::vector<double> ref_ss_d(ref_ss_committed.begin(),
                               ref_ss_committed.end());
  const double st_mad = max_abs_diff(ver_ss_d, ref_ss_d);
  const double st_cos = cosine_similarity(ver_ss_d, ref_ss_d);
  CHECK_TRUE(st_mad < 1e-5, "gdn_verify_3in1 committed ssm_state err < 1e-5");
  CHECK_TRUE(st_cos >= 0.999999,
             "gdn_verify_3in1 committed ssm_state cos >= 0.999999");

  std::vector<double> ver_out_d(ver_out_h.size());
  for (size_t i = 0; i < ver_out_h.size(); ++i) {
    ver_out_d[i] = __half2float(ver_out_h[i]);
  }
  const double out_cos = cosine_similarity(ver_out_d, ref_out_d);
  const double out_mad = max_abs_diff(ver_out_d, ref_out_d);

  if (check_out_k16) {
    for (int32_t tok = 0; tok < ntok_r2; ++tok) {
      for (int32_t col = 0; col < total_v; ++col) {
        const size_t grp = static_cast<size_t>(col / 16);
        const size_t sub = static_cast<size_t>(col % 16);
        const size_t k16_idx =
            (grp * static_cast<size_t>(ntok_r2) + static_cast<size_t>(tok)) *
                16 +
            sub;
        const size_t out_idx = static_cast<size_t>(tok) * total_v + col;
        CHECK_TRUE(__half_as_ushort(ver_k16_h[k16_idx]) ==
                       __half_as_ushort(ver_out_h[out_idx]),
                   "gdn_verify_3in1 out_k16 bitwise exact vs output");
      }
    }
  }

  if (compare_null_f16_degrades) {
    std::vector<__half> f16_out_h, unused_k16, f16_cs_h;
    std::vector<float> f16_ss_f;
    if (!run_3in1_pass(nullptr, false, f16_out_h, unused_k16, f16_cs_h,
                       f16_ss_f)) {
      return false;
    }
    std::vector<double> f16_out_d(f16_out_h.size());
    for (size_t i = 0; i < f16_out_h.size(); ++i) {
      f16_out_d[i] = __half2float(f16_out_h[i]);
    }
    const double f16_mad = max_abs_diff(f16_out_d, ref_out_d);
    const double f16_cos = cosine_similarity(f16_out_d, ref_out_d);
    std::printf(
        "       %-34s f32(cos=%.6f err=%.3e) vs null_f16(cos=%.6f err=%.3e) "
        "st_err=%.3e\n",
        label, out_cos, out_mad, f16_cos, f16_mad, st_mad);
    CHECK_TRUE(out_cos >= 0.99999,
               "gdn_verify_3in1 small-scale f32 scratch cos >= 0.99999");
    CHECK_TRUE(out_mad < 2e-3,
               "gdn_verify_3in1 small-scale f32 scratch err < 2e-3");
    CHECK_TRUE(f16_mad > 5e-3 && out_mad < f16_mad * 0.25,
               "gdn_verify_3in1 f32 scratch eliminates FP16 pre-RMSNorm loss");
  } else {
    std::printf("       %-34s cos=%.6f err=%.3e st_err=%.3e\n", label, out_cos,
                out_mad, st_mad);
    CHECK_TRUE(out_cos >= 0.99999, "gdn_verify_3in1 f32 scratch cos >= 0.99999");
    CHECK_TRUE(out_mad < 2e-3, "gdn_verify_3in1 f32 scratch err < 2e-3");
  }
  return true;
}

bool test_gdn_verify_3in1_f32_scratch(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_verify_3in1_f32_scratch (R0=0..5, VStrips=1/2/4, "
      "1e-4 pre-RMSNorm parity)\n");

  // 0. Host validation: misaligned or output-aliasing `o_f32_scratch` rejected.
  {
    DevBuf<float> d_dummy(sess, 64);
    DevBuf<__half> d_out(sess, 64);
    DevBuf<int32_t> d_i32(sess, 8);
    CHECK_TRUE(d_dummy.ptr != nullptr && d_out.ptr != nullptr &&
                   d_i32.ptr != nullptr,
               "alloc gdn_verify_3in1 validation bufs");
    OnecatGdnVerify3In1Desc bad{};
    bad.qkv_ptr = d_out.ptr;
    bad.z_ptr = d_out.ptr;
    bad.b_ptr = d_out.ptr;
    bad.a_ptr = d_out.ptr;
    bad.conv_weight = d_out.ptr;
    bad.a_log = d_dummy.ptr;
    bad.dt_bias = d_dummy.ptr;
    bad.norm_weight = d_out.ptr;
    bad.conv_state = d_out.ptr;
    bad.ssm_state = d_dummy.ptr;
    bad.rbuf = d_dummy.ptr;
    bad.conv_hist = d_out.ptr;
    bad.state_slots = d_i32.ptr;
    bad.query_start_loc = d_i32.ptr;
    bad.rmap = d_i32.ptr;
    bad.output = d_out.ptr;
    bad.num_seqs = 1;
    bad.num_tokens = 1;
    bad.num_k_heads = 2;
    bad.num_v_heads = 8;
    bad.num_slots = 2;
    bad.rbuf_nmax = 1;
    bad.o_f32_scratch = d_dummy.ptr + 1;  // 4-byte aligned (misaligned for 16B)
    CHECK_TRUE(onecat_gdn_verify_fused_3in1(sess, &bad, st) ==
                   ONECAT_ERR_INVALID_ARG,
               "misaligned o_f32_scratch must return ONECAT_ERR_INVALID_ARG");
    bad.o_f32_scratch = reinterpret_cast<float*>(d_out.ptr);
    CHECK_TRUE(onecat_gdn_verify_fused_3in1(sess, &bad, st) ==
                   ONECAT_ERR_INVALID_ARG,
               "aliasing o_f32_scratch==output must return INVALID_ARG");
  }

  // 1. VStrips=1 (num_seqs=1, total_heads=8 <= 16) across R0 = 0, 1, 2, 3, 5.
  for (int32_t r0 : {0, 1, 2, 3, 5}) {
    char lbl[48];
    std::snprintf(lbl, sizeof(lbl), "VStrips=1 seq=1 R0=%d Tc=5", r0);
    if (!run_gdn_verify_3in1_case(sess, st, lbl, {r0}, {5}, 0.4f, 0.15f, 1e-6f,
                                  r0 == 3, false,
                                  9400u + static_cast<uint32_t>(r0) * 19u)) {
      return false;
    }
  }

  // 2. VStrips=2 (num_seqs=4, total_heads=32 <= 48), SiLU + Sigmoid gates.
  if (!run_gdn_verify_3in1_case(sess, st, "VStrips=2 seq=4 R0={0,1,2,3}",
                                {0, 1, 2, 3}, {5, 4, 3, 6}, 0.4f, 0.15f, 1e-6f,
                                true, false, 9501u)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "VStrips=2 seq=4 R0={5,2,3,1} sig",
                                {5, 2, 3, 1}, {4, 5, 2, 3}, 0.4f, 0.15f, -1e-6f,
                                false, false, 9502u)) {
    return false;
  }

  // 3. VStrips=4 (num_seqs=8, total_heads=64 > 48), full mixed R0=0..5.
  if (!run_gdn_verify_3in1_case(sess, st, "VStrips=4 seq=8 R0={0,1,2,3,5..}",
                                {0, 1, 2, 3, 5, 0, 3, 5},
                                {5, 4, 6, 3, 5, 1, 2, 4}, 0.4f, 0.15f, 1e-6f,
                                true, false, 9601u)) {
    return false;
  }

  // 4. Extreme small pre-RMSNorm scales (1e-4 regime): standard eps + FP16
  //    subnormal-precision discriminator across VStrips=1 and VStrips=4.
  if (!run_gdn_verify_3in1_case(sess, st, "small-1e-4 VStrips=1 eps=1e-6",
                                {3}, {5}, 1e-4f, 2e-3f, 1e-6f, false, false,
                                9701u)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "small-1e-4 VStrips=1 underflow",
                                {2}, {5}, 1e-4f, 5e-5f, 1e-13f, true, true,
                                9702u)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "small-1e-4 VStrips=4 underflow",
                                {0, 1, 2, 3, 5, 1, 2, 3},
                                {4, 5, 3, 4, 5, 2, 3, 4}, 1e-4f, 5e-5f, 1e-13f,
                                false, true, 9703u)) {
    return false;
  }

  // 5. Stage 2 wide verification: 16-token rounds, replaying up to 15 accepted tokens.
  if (!run_gdn_verify_3in1_case(sess, st, "wide VStrips=2 seq=4 R0={0,7,12,15} Tc<=16",
                                {0, 7, 12, 15}, {16, 9, 16, 13}, 0.4f, 0.15f, 1e-6f,
                                true, false, 9801u, 16)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "wide VStrips=4 seq=8 R0={1,16,3,8,..}",
                                {1, 16, 3, 8, 0, 11, 15, 5},
                                {16, 16, 7, 12, 16, 1, 16, 9}, 0.4f, 0.15f, 1e-6f,
                                false, false, 9802u, 16)) {
    return false;
  }
  // 1-wave kernel variants (total_heads 8 -> 416t 32-lane, 16 -> 512t 16-lane).
  if (!run_gdn_verify_3in1_case(sess, st, "wide 1wave-416 seq=1 R0=12 Tc=16",
                                {12}, {16}, 0.4f, 0.15f, 1e-6f, true, false,
                                9803u, 16)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "wide 1wave-512 seq=2 R0={15,9}",
                                {15, 9}, {16, 14}, 0.4f, 0.15f, -1e-6f, true,
                                false, 9804u, 16)) {
    return false;
  }
  if (!run_gdn_verify_3in1_case(sess, st, "wide 1wave-512 seq=2 R0={16,0}",
                                {16, 0}, {11, 16}, 0.4f, 0.15f, 1e-6f, false,
                                false, 9805u, 16)) {
    return false;
  }
  return true;
}

// ============================================================================
// Test 7C: Chunked WY-Representation TensorCore GDN Prefill (512 & 2048 +
// MultiSeq)
// ============================================================================

bool run_gdn_chunked_wy_case(OnecatSession sess, OnecatStream st,
                             const char* label,
                             const std::vector<int32_t>& seq_lens,
                             bool run_cpu_fp64, bool bench_timing) {
  const int32_t num_seqs = static_cast<int32_t>(seq_lens.size());
  const int32_t num_k_heads = 4;
  const int32_t num_v_heads = 12;
  const int32_t k_dim = 128;
  const int32_t v_dim = 128;
  const int32_t conv_k = 4;
  const int32_t state_len = conv_k - 1;
  const int32_t qkv_dim = 2 * num_k_heads * k_dim + num_v_heads * v_dim;
  const int32_t total_v = num_v_heads * v_dim;
  const float eps = 1e-6f;

  std::vector<int32_t> h_qs(num_seqs + 1, 0);
  std::vector<int32_t> h_slots(num_seqs);
  for (int32_t s = 0; s < num_seqs; ++s) {
    h_qs[s + 1] = h_qs[s] + seq_lens[s];
    h_slots[s] = s;
  }
  const int32_t num_tokens = h_qs[num_seqs];
  const int32_t max_slots = num_seqs + 1;

  std::mt19937 rng(7070 + num_tokens);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<__half> h_qkv(static_cast<size_t>(num_tokens) * qkv_dim);
  std::vector<__half> h_z(static_cast<size_t>(num_tokens) * total_v);
  std::vector<__half> h_b(static_cast<size_t>(num_tokens) * num_v_heads);
  std::vector<__half> h_a(static_cast<size_t>(num_tokens) * num_v_heads);
  std::vector<__half> h_cw(qkv_dim * conv_k), h_cb(qkv_dim), h_nw(v_dim);
  std::vector<float> h_alog(num_v_heads), h_dtb(num_v_heads);
  const size_t c_slot_sz = static_cast<size_t>(qkv_dim) * state_len;
  const size_t s_slot_sz = static_cast<size_t>(num_v_heads) * k_dim * v_dim;
  std::vector<__half> h_cstate(max_slots * c_slot_sz);
  std::vector<float> h_sstate(max_slots * s_slot_sz);

  for (auto& x : h_qkv) x = __float2half(dist(rng));
  for (auto& x : h_z) x = __float2half(dist(rng));
  for (auto& x : h_b) x = __float2half(dist(rng));
  for (auto& x : h_a) x = __float2half(dist(rng));
  for (auto& x : h_cw) x = __float2half(0.35f * dist(rng));
  for (auto& x : h_cb) x = __float2half(0.1f * dist(rng));
  for (auto& x : h_nw) x = __float2half(1.0f + 0.15f * dist(rng));
  for (auto& x : h_alog) x = -1.8f + 0.4f * dist(rng);
  for (auto& x : h_dtb) x = 0.4f * dist(rng);
  for (auto& x : h_cstate) x = __float2half(0.2f * dist(rng));
  for (auto& x : h_sstate) x = 0.08f * dist(rng);

  DevBuf<__half> d_qkv(sess, h_qkv.size()), d_z(sess, h_z.size());
  DevBuf<__half> d_b(sess, h_b.size()), d_a(sess, h_a.size());
  DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size());
  DevBuf<__half> d_nw(sess, h_nw.size());
  DevBuf<__half> d_cs_wy(sess, h_cstate.size()),
      d_cs_seq(sess, h_cstate.size());
  DevBuf<float> d_ss_wy(sess, h_sstate.size()), d_ss_seq(sess, h_sstate.size());
  DevBuf<__half> d_out_wy(sess, static_cast<size_t>(num_tokens) * total_v);
  DevBuf<__half> d_out_seq(sess, static_cast<size_t>(num_tokens) * total_v);
  DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size());
  DevBuf<int32_t> d_slots(sess, h_slots.size()), d_qs(sess, h_qs.size());
  const size_t ws_bytes = 64u * 1024u * 1024u;
  DevBuf<uint8_t> d_ws(sess, ws_bytes);

  CHECK_TRUE(d_qkv.upload(h_qkv, st), "ul qkv");
  CHECK_TRUE(d_z.upload(h_z, st), "ul z");
  CHECK_TRUE(d_b.upload(h_b, st), "ul b");
  CHECK_TRUE(d_a.upload(h_a, st), "ul a");
  CHECK_TRUE(d_cw.upload(h_cw, st), "ul cw");
  CHECK_TRUE(d_cb.upload(h_cb, st), "ul cb");
  CHECK_TRUE(d_nw.upload(h_nw, st), "ul nw");
  CHECK_TRUE(d_alog.upload(h_alog, st), "ul alog");
  CHECK_TRUE(d_dtb.upload(h_dtb, st), "ul dtb");
  CHECK_TRUE(d_slots.upload(h_slots, st), "ul slots");
  CHECK_TRUE(d_qs.upload(h_qs, st), "ul qs");
  CHECK_TRUE(d_cs_wy.upload(h_cstate, st), "ul cs_wy");
  CHECK_TRUE(d_ss_wy.upload(h_sstate, st), "ul ss_wy");
  CHECK_TRUE(d_cs_seq.upload(h_cstate, st), "ul cs_seq");
  CHECK_TRUE(d_ss_seq.upload(h_sstate, st), "ul ss_seq");

  OnecatGdnStepDesc desc_wy{};
  desc_wy.qkv = d_qkv.ptr;
  desc_wy.z = d_z.ptr;
  desc_wy.b = d_b.ptr;
  desc_wy.a = d_a.ptr;
  desc_wy.conv_weight = d_cw.ptr;
  desc_wy.conv_bias = d_cb.ptr;
  desc_wy.a_log = d_alog.ptr;
  desc_wy.dt_bias = d_dtb.ptr;
  desc_wy.norm_weight = d_nw.ptr;
  desc_wy.conv_state = d_cs_wy.ptr;
  desc_wy.ssm_state = d_ss_wy.ptr;
  desc_wy.state_slots = d_slots.ptr;
  desc_wy.out_state_slots = nullptr;
  desc_wy.query_start_loc = d_qs.ptr;
  desc_wy.output = d_out_wy.ptr;
  desc_wy.workspace = d_ws.ptr;
  desc_wy.workspace_bytes = ws_bytes;
  desc_wy.num_seqs = num_seqs;
  desc_wy.num_tokens = num_tokens;
  desc_wy.num_k_heads = num_k_heads;
  desc_wy.num_v_heads = num_v_heads;
  desc_wy.k_head_dim = k_dim;
  desc_wy.v_head_dim = v_dim;
  desc_wy.conv_kernel = conv_k;
  desc_wy.rms_eps = eps;
  desc_wy.dt_bias_fp32 = true;
  desc_wy.gemma_norm = false;

  OnecatGdnStepDesc desc_seq = desc_wy;
  desc_seq.conv_state = d_cs_seq.ptr;
  desc_seq.ssm_state = d_ss_seq.ptr;
  desc_seq.output = d_out_seq.ptr;
  desc_seq.workspace = nullptr;
  desc_seq.workspace_bytes = 0;

  CHECK_OK(onecat_gdn_forward(sess, &desc_wy, st));
  CHECK_OK(onecat_gdn_forward(sess, &desc_seq, st));

  std::vector<__half> got_wy_h, got_seq_h, cs_wy, cs_seq;
  std::vector<float> ss_wy_f, ss_seq_f;
  CHECK_TRUE(d_out_wy.download(got_wy_h, st), "dl out_wy");
  CHECK_TRUE(d_out_seq.download(got_seq_h, st), "dl out_seq");
  CHECK_TRUE(d_cs_wy.download(cs_wy, st), "dl cs_wy");
  CHECK_TRUE(d_cs_seq.download(cs_seq, st), "dl cs_seq");
  CHECK_TRUE(d_ss_wy.download(ss_wy_f, st), "dl ss_wy");
  CHECK_TRUE(d_ss_seq.download(ss_seq_f, st), "dl ss_seq");

  std::vector<double> wy_out(got_wy_h.size()), seq_out(got_seq_h.size());
  for (size_t i = 0; i < got_wy_h.size(); ++i) {
    wy_out[i] = __half2float(got_wy_h[i]);
    seq_out[i] = __half2float(got_seq_h[i]);
  }
  std::vector<double> wy_ss(ss_wy_f.begin(), ss_wy_f.end());
  std::vector<double> seq_ss(ss_seq_f.begin(), ss_seq_f.end());

  const double seq_out_cos = cosine_similarity(wy_out, seq_out);
  const double seq_out_mad = max_abs_diff(wy_out, seq_out);
  const double seq_st_cos = cosine_similarity(wy_ss, seq_ss);
  const double seq_st_mad = max_abs_diff(wy_ss, seq_ss);

  for (size_t i = 0; i < cs_wy.size(); ++i) {
    CHECK_TRUE(__half_as_ushort(cs_wy[i]) == __half_as_ushort(cs_seq[i]),
               "Chunked WY conv_state bit-exact vs sequential");
  }

  double fp64_out_cos = 1.0, fp64_out_mad = 0.0, fp64_st_cos = 1.0;
  if (run_cpu_fp64) {
    std::vector<double> init_ss_d(h_sstate.begin(), h_sstate.end());
    auto ref = cpu_gdn_ref_fp64(h_qkv, h_z, h_b, h_a, h_cw, h_cb, h_alog, h_dtb,
                                h_nw, h_cstate, init_ss_d, h_slots, h_qs,
                                num_seqs, num_k_heads, num_v_heads, k_dim,
                                v_dim, conv_k, eps, false);
    fp64_out_cos = cosine_similarity(wy_out, ref.output);
    fp64_out_mad = max_abs_diff(wy_out, ref.output);
    fp64_st_cos = cosine_similarity(wy_ss, ref.ssm_state);
  }

  float wy_ms = 0.0f, seq_ms = 0.0f;
  if (bench_timing) {
    OnecatEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_OK(onecat_event_create(sess, true, &ev0));
    CHECK_OK(onecat_event_create(sess, true, &ev1));
    constexpr int kIters = 10;
    for (int i = 0; i < 2; ++i)
      CHECK_OK(onecat_gdn_forward(sess, &desc_wy, st));
    CHECK_OK(onecat_stream_sync(st));
    CHECK_OK(onecat_event_record(ev0, st));
    for (int i = 0; i < kIters; ++i)
      CHECK_OK(onecat_gdn_forward(sess, &desc_wy, st));
    CHECK_OK(onecat_event_record(ev1, st));
    CHECK_OK(onecat_event_sync(ev1));
    float us_wy = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_wy));
    wy_ms = (us_wy / kIters) * 1e-3f;

    CHECK_OK(onecat_gdn_forward(sess, &desc_seq, st));
    CHECK_OK(onecat_stream_sync(st));
    CHECK_OK(onecat_event_record(ev0, st));
    for (int i = 0; i < 3; ++i)
      CHECK_OK(onecat_gdn_forward(sess, &desc_seq, st));
    CHECK_OK(onecat_event_record(ev1, st));
    CHECK_OK(onecat_event_sync(ev1));
    float us_seq = 0.0f;
    CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &us_seq));
    seq_ms = (us_seq / 3.0f) * 1e-3f;
    onecat_event_destroy(ev0);
    onecat_event_destroy(ev1);
  }

  if (bench_timing) {
    std::printf(
        "       %-26s vs_seq(cos=%.6f err=%.3e st_cos=%.6f st_err=%.3e) "
        "vs_fp64(cos=%.6f err=%.3e st_cos=%.6f) WY=%.3f ms SEQ=%.3f ms "
        "(%.1fx)\n",
        label, seq_out_cos, seq_out_mad, seq_st_cos, seq_st_mad, fp64_out_cos,
        fp64_out_mad, fp64_st_cos, wy_ms, seq_ms,
        (wy_ms > 0.0f) ? (seq_ms / wy_ms) : 0.0f);
  } else {
    std::printf(
        "       %-26s vs_seq(cos=%.6f err=%.3e st_cos=%.6f) "
        "vs_fp64(cos=%.6f err=%.3e st_cos=%.6f)\n",
        label, seq_out_cos, seq_out_mad, seq_st_cos, fp64_out_cos, fp64_out_mad,
        fp64_st_cos);
  }
  CHECK_TRUE(seq_out_cos >= 0.9999, "GDN WY vs seq output cos >= 0.9999");
  CHECK_TRUE(seq_out_mad < 2e-3, "GDN WY vs seq output max_err < 2e-3");
  CHECK_TRUE(seq_st_cos >= 0.9999, "GDN WY vs seq state cos >= 0.9999");
  if (run_cpu_fp64) {
    CHECK_TRUE(fp64_out_cos >= 0.9999, "GDN WY vs FP64 output cos >= 0.9999");
    CHECK_TRUE(fp64_out_mad < 2e-3, "GDN WY vs FP64 output max_err < 2e-3");
    CHECK_TRUE(fp64_st_cos >= 0.9999, "GDN WY vs FP64 state cos >= 0.9999");
  }
  return true;
}

bool test_gdn_chunked_wy_schedule_invariance_and_strong_decay(
    OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_chunked_wy_schedule_invariance_and_strong_decay\n");
  const int32_t k_dim = 128, v_dim = 128, conv_k = 4;
  const float eps = 1e-6f;

  // 1. ScheduleMode bit-for-bit invariance:
  //    HV=12 (ScheduleMode 0 bv=24/16 at num_seqs=1 vs Mode 2 bv=32 at num_seqs=2)
  //    HV=8  (ScheduleMode 1 bv=16    at num_seqs=1 vs Mode 2 bv=32 at num_seqs=2)
  const int32_t hv_cases[2] = {12, 8};
  for (int32_t num_v_heads : hv_cases) {
    const int32_t num_k_heads = 4;
    const int32_t seq_len = 192;  // 3 chunks (chunks 1 & 2 exercise H_old scaling)
    const int32_t qkv_dim = (2 * num_k_heads + num_v_heads) * k_dim;
    const int32_t v_dim_tot = num_v_heads * v_dim;
    const size_t state_elems =
        static_cast<size_t>(num_v_heads) * k_dim * v_dim;
    const size_t cstate_elems = static_cast<size_t>(qkv_dim) * (conv_k - 1);

    std::mt19937 rng(7700 + num_v_heads);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // Repeating 11-token periodic pattern with strong decay (RSI-0003 stress).
    std::vector<__half> h_qkv1(static_cast<size_t>(seq_len) * qkv_dim);
    std::vector<__half> h_z1(static_cast<size_t>(seq_len) * v_dim_tot);
    std::vector<__half> h_b1(static_cast<size_t>(seq_len) * num_v_heads);
    std::vector<__half> h_a1(static_cast<size_t>(seq_len) * num_v_heads);
    for (int32_t t = 0; t < seq_len; ++t) {
      const int32_t p = t % 11;
      for (int32_t c = 0; c < qkv_dim; ++c) {
        h_qkv1[static_cast<size_t>(t) * qkv_dim + c] =
            (t < 11) ? __float2half(dist(rng))
                     : h_qkv1[static_cast<size_t>(p) * qkv_dim + c];
      }
      for (int32_t c = 0; c < v_dim_tot; ++c) {
        h_z1[static_cast<size_t>(t) * v_dim_tot + c] = __float2half(dist(rng));
      }
      for (int32_t vh = 0; vh < num_v_heads; ++vh) {
        h_b1[static_cast<size_t>(t) * num_v_heads + vh] =
            __float2half(1.2f + dist(rng));
        h_a1[static_cast<size_t>(t) * num_v_heads + vh] =
            __float2half(0.6f + dist(rng));
      }
    }

    std::vector<__half> h_cw(static_cast<size_t>(qkv_dim) * conv_k);
    std::vector<__half> h_cb(qkv_dim);
    std::vector<__half> h_nw(v_dim);
    std::vector<float> h_alog(num_v_heads), h_dtb(num_v_heads);
    for (auto& x : h_cw) x = __float2half(dist(rng));
    for (auto& x : h_cb) x = __float2half(dist(rng) * 0.1f);
    for (auto& x : h_nw) x = __float2half(0.8f + dist(rng) * 0.2f);
    for (int32_t vh = 0; vh < num_v_heads; ++vh) {
      h_alog[vh] = -0.3f + 0.1f * (vh % 5);
      h_dtb[vh] = 0.2f;
    }

    // Duplicate seq 0 into a 2-sequence batch so num_seqs=2 uses ScheduleMode 2.
    std::vector<__half> h_qkv2;
    h_qkv2.reserve(h_qkv1.size() * 2);
    h_qkv2.insert(h_qkv2.end(), h_qkv1.begin(), h_qkv1.end());
    h_qkv2.insert(h_qkv2.end(), h_qkv1.begin(), h_qkv1.end());
    std::vector<__half> h_z2;
    h_z2.reserve(h_z1.size() * 2);
    h_z2.insert(h_z2.end(), h_z1.begin(), h_z1.end());
    h_z2.insert(h_z2.end(), h_z1.begin(), h_z1.end());
    std::vector<__half> h_b2;
    h_b2.reserve(h_b1.size() * 2);
    h_b2.insert(h_b2.end(), h_b1.begin(), h_b1.end());
    h_b2.insert(h_b2.end(), h_b1.begin(), h_b1.end());
    std::vector<__half> h_a2;
    h_a2.reserve(h_a1.size() * 2);
    h_a2.insert(h_a2.end(), h_a1.begin(), h_a1.end());
    h_a2.insert(h_a2.end(), h_a1.begin(), h_a1.end());

    // Initial non-zero state with deliberately skewed per-quad magnitudes.
    std::vector<__half> h_cs1(cstate_elems, __float2half(0.0f));
    std::vector<float> h_ss1(state_elems, 0.0f);
    for (int32_t vh = 0; vh < num_v_heads; ++vh) {
      for (int32_t kd = 0; kd < k_dim; ++kd) {
        for (int32_t vd = 0; vd < v_dim; ++vd) {
          const float scale = (vd < 8) ? 8.0f : ((vd < 16) ? 0.01f : 0.5f);
          h_ss1[(static_cast<size_t>(vh) * k_dim + kd) * v_dim + vd] =
              dist(rng) * scale;
        }
      }
    }
    std::vector<__half> h_cs2(cstate_elems * 2, __float2half(0.0f));
    std::vector<float> h_ss2;
    h_ss2.reserve(state_elems * 2);
    h_ss2.insert(h_ss2.end(), h_ss1.begin(), h_ss1.end());
    h_ss2.insert(h_ss2.end(), h_ss1.begin(), h_ss1.end());

    DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size()),
        d_nw(sess, h_nw.size());
    DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size());
    DevBuf<__half> d_qkv1(sess, h_qkv1.size()), d_z1(sess, h_z1.size()),
        d_b1(sess, h_b1.size()), d_a1(sess, h_a1.size()),
        d_out1(sess, h_z1.size()), d_out_seq(sess, h_z1.size()),
        d_cs1(sess, h_cs1.size()), d_cs_seq(sess, h_cs1.size());
    DevBuf<float> d_ss1(sess, h_ss1.size()), d_ss_seq(sess, h_ss1.size());
    DevBuf<int32_t> d_sl1(sess, 1), d_qs1(sess, 2);

    DevBuf<__half> d_qkv2(sess, h_qkv2.size()), d_z2(sess, h_z2.size()),
        d_b2(sess, h_b2.size()), d_a2(sess, h_a2.size()),
        d_out2(sess, h_z2.size()), d_cs2(sess, h_cs2.size());
    DevBuf<float> d_ss2(sess, h_ss2.size());
    DevBuf<int32_t> d_sl2(sess, 2), d_qs2(sess, 3);
    DevBuf<uint8_t> d_ws(sess, 16u * 1024u * 1024u);

    CHECK_TRUE(d_cw.upload(h_cw, st), "ul cw");
    CHECK_TRUE(d_cb.upload(h_cb, st), "ul cb");
    CHECK_TRUE(d_nw.upload(h_nw, st), "ul nw");
    CHECK_TRUE(d_alog.upload(h_alog, st), "ul alog");
    CHECK_TRUE(d_dtb.upload(h_dtb, st), "ul dtb");
    CHECK_TRUE(d_qkv1.upload(h_qkv1, st), "ul qkv1");
    CHECK_TRUE(d_z1.upload(h_z1, st), "ul z1");
    CHECK_TRUE(d_b1.upload(h_b1, st), "ul b1");
    CHECK_TRUE(d_a1.upload(h_a1, st), "ul a1");
    CHECK_TRUE(d_cs1.upload(h_cs1, st), "ul cs1");
    CHECK_TRUE(d_ss1.upload(h_ss1, st), "ul ss1");
    CHECK_TRUE(d_cs_seq.upload(h_cs1, st), "ul cs_seq");
    CHECK_TRUE(d_ss_seq.upload(h_ss1, st), "ul ss_seq");
    CHECK_TRUE(d_sl1.upload(std::vector<int32_t>{0}, st), "ul sl1");
    CHECK_TRUE(d_qs1.upload(std::vector<int32_t>{0, seq_len}, st), "ul qs1");

    CHECK_TRUE(d_qkv2.upload(h_qkv2, st), "ul qkv2");
    CHECK_TRUE(d_z2.upload(h_z2, st), "ul z2");
    CHECK_TRUE(d_b2.upload(h_b2, st), "ul b2");
    CHECK_TRUE(d_a2.upload(h_a2, st), "ul a2");
    CHECK_TRUE(d_cs2.upload(h_cs2, st), "ul cs2");
    CHECK_TRUE(d_ss2.upload(h_ss2, st), "ul ss2");
    CHECK_TRUE(d_sl2.upload(std::vector<int32_t>{0, 1}, st), "ul sl2");
    CHECK_TRUE(d_qs2.upload(std::vector<int32_t>{0, seq_len, 2 * seq_len}, st),
               "ul qs2");

    OnecatGdnStepDesc d1{};
    d1.qkv = d_qkv1.ptr;
    d1.z = d_z1.ptr;
    d1.b = d_b1.ptr;
    d1.a = d_a1.ptr;
    d1.conv_weight = d_cw.ptr;
    d1.conv_bias = d_cb.ptr;
    d1.a_log = d_alog.ptr;
    d1.dt_bias = d_dtb.ptr;
    d1.norm_weight = d_nw.ptr;
    d1.conv_state = d_cs1.ptr;
    d1.ssm_state = d_ss1.ptr;
    d1.state_slots = d_sl1.ptr;
    d1.out_state_slots = nullptr;
    d1.query_start_loc = d_qs1.ptr;
    d1.output = d_out1.ptr;
    d1.workspace = d_ws.ptr;
    d1.workspace_bytes = d_ws.count;
    d1.num_seqs = 1;
    d1.num_tokens = seq_len;
    d1.num_k_heads = num_k_heads;
    d1.num_v_heads = num_v_heads;
    d1.k_head_dim = k_dim;
    d1.v_head_dim = v_dim;
    d1.conv_kernel = conv_k;
    d1.rms_eps = eps;
    d1.dt_bias_fp32 = true;
    d1.gemma_norm = false;

    OnecatGdnStepDesc dseq = d1;
    dseq.conv_state = d_cs_seq.ptr;
    dseq.ssm_state = d_ss_seq.ptr;
    dseq.output = d_out_seq.ptr;
    dseq.workspace = nullptr;
    dseq.workspace_bytes = 0;

    OnecatGdnStepDesc d2 = d1;
    d2.qkv = d_qkv2.ptr;
    d2.z = d_z2.ptr;
    d2.b = d_b2.ptr;
    d2.a = d_a2.ptr;
    d2.conv_state = d_cs2.ptr;
    d2.ssm_state = d_ss2.ptr;
    d2.state_slots = d_sl2.ptr;
    d2.query_start_loc = d_qs2.ptr;
    d2.output = d_out2.ptr;
    d2.num_seqs = 2;
    d2.num_tokens = 2 * seq_len;

    CHECK_OK(onecat_gdn_forward(sess, &d1, st));
    CHECK_OK(onecat_gdn_forward(sess, &dseq, st));
    CHECK_OK(onecat_gdn_forward(sess, &d2, st));

    std::vector<__half> o1, o2, oseq;
    std::vector<float> s1, s2, sseq;
    CHECK_TRUE(d_out1.download(o1, st), "dl o1");
    CHECK_TRUE(d_out2.download(o2, st), "dl o2");
    CHECK_TRUE(d_out_seq.download(oseq, st), "dl oseq");
    CHECK_TRUE(d_ss1.download(s1, st), "dl s1");
    CHECK_TRUE(d_ss2.download(s2, st), "dl s2");
    CHECK_TRUE(d_ss_seq.download(sseq, st), "dl sseq");

    int out_bit_diffs = 0;
    for (size_t i = 0; i < o1.size(); ++i) {
      if (__half_as_ushort(o1[i]) != __half_as_ushort(o2[i]) ||
          __half_as_ushort(o1[i]) != __half_as_ushort(o2[o1.size() + i])) {
        ++out_bit_diffs;
      }
    }
    int st_bit_diffs = 0;
    for (size_t i = 0; i < s1.size(); ++i) {
      if (std::memcmp(&s1[i], &s2[i], sizeof(float)) != 0 ||
          std::memcmp(&s1[i], &s2[s1.size() + i], sizeof(float)) != 0) {
        ++st_bit_diffs;
      }
    }
    CHECK_TRUE(out_bit_diffs == 0,
               "GDN WY ScheduleMode 0/1 vs 2 output must be bit-identical");
    CHECK_TRUE(st_bit_diffs == 0,
               "GDN WY ScheduleMode 0/1 vs 2 ssm_state must be bit-identical");

    std::vector<double> v1(o1.size()), vs(oseq.size()), ss1(s1.begin(), s1.end()),
        sss(sseq.begin(), sseq.end());
    for (size_t i = 0; i < o1.size(); ++i) {
      v1[i] = __half2float(o1[i]);
      vs[i] = __half2float(oseq[i]);
    }
    CHECK_TRUE(cosine_similarity(v1, vs) >= 0.9999,
               "GDN damped WY strong-decay output cos >= 0.9999");
    CHECK_TRUE(max_abs_diff(v1, vs) < 2e-3,
               "GDN damped WY strong-decay output mad < 2e-3");
    CHECK_TRUE(cosine_similarity(ss1, sss) >= 0.9999,
               "GDN damped WY strong-decay state cos >= 0.9999");
    std::printf("       HV=%d ScheduleMode bit-exact + strong-decay PASSED!\n",
                num_v_heads);
  }
  return true;
}

bool test_gdn_chunk_o_f32_and_rsi0003_hot_tail(OnecatSession sess,
                                               OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_chunk_o_f32_and_rsi0003_hot_tail "
      "(WY o_f32 1e-4 + RSI-0003 q_len=16 B=2)\n");
  constexpr int32_t kNumKHeads = 2;
  constexpr int32_t kNumVHeads = 8;
  constexpr int32_t kDim = 128;
  constexpr int32_t kConvK = 4;
  constexpr int32_t kStateLen = kConvK - 1;
  constexpr int32_t kQDim = kNumKHeads * kDim;
  constexpr int32_t kTotalV = kNumVHeads * kDim;
  constexpr int32_t kQkvDim = 2 * kQDim + kTotalV;
  constexpr size_t kConvSlotElems = static_cast<size_t>(kQkvDim) * kStateLen;
  constexpr size_t kSsmSlotElems =
      static_cast<size_t>(kNumVHeads) * kDim * kDim;

  DevBuf<uint8_t> d_ws(sess, 4u * 1024u * 1024u);
  CHECK_TRUE(d_ws.ptr != nullptr, "alloc gdn chunk workspace");

  // (a) `onecat_gdn_forward_vk` WITH workspace != nullptr (num_tokens=64,
  //     num_seqs=1 -> WY `gdn_chunk_prefill.cu` with FP32 `o_f32`) matches
  //     exact FP32 recurrence (`workspace == nullptr`) in the small-magnitude
  //     1e-4 pre-RMSNorm `o` regime for both sigmoid (-1e-6) and SiLU (1e-6).
  {
    constexpr int32_t kTokens = 64;
    std::mt19937 rng(9810);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<__half> h_qkv(static_cast<size_t>(kTokens) * kQkvDim);
    std::vector<__half> h_z(static_cast<size_t>(kTokens) * kTotalV);
    std::vector<__half> h_b(static_cast<size_t>(kTokens) * kNumVHeads);
    std::vector<__half> h_a(static_cast<size_t>(kTokens) * kNumVHeads);
    for (auto& x : h_qkv) x = __float2half(dist(rng));
    for (auto& x : h_z) x = __float2half(0.8f + 0.5f * dist(rng));
    for (auto& x : h_b) x = __float2half(dist(rng));
    for (auto& x : h_a) x = __float2half(dist(rng));

    std::vector<__half> h_cw(static_cast<size_t>(kQkvDim) * kConvK);
    std::vector<__half> h_cb(kQkvDim);
    std::vector<__half> h_nw(kDim);
    std::vector<float> h_alog(kNumVHeads), h_dtb(kNumVHeads);
    for (int32_t c = 0; c < kQkvDim; ++c) {
      const bool is_v = (c >= 2 * kQDim);
      const float cw_scale = is_v ? 1e-2f : 0.4f;
      for (int32_t j = 0; j < kConvK; ++j) {
        h_cw[static_cast<size_t>(c) * kConvK + j] =
            __float2half(cw_scale * dist(rng));
      }
      h_cb[c] = __float2half(is_v ? 0.0f : (0.05f * dist(rng)));
    }
    for (auto& x : h_nw) x = __float2half(1.0f + 0.15f * dist(rng));
    for (auto& x : h_alog) x = -1.5f + 0.4f * dist(rng);
    for (auto& x : h_dtb) x = 0.3f * dist(rng);

    std::vector<__half> h_cs(kConvSlotElems);
    std::vector<float> h_ss(kSsmSlotElems);
    for (auto& x : h_cs) x = __float2half(0.25f * dist(rng));
    for (auto& x : h_ss) x = 3e-3f * dist(rng);

    DevBuf<__half> d_qkv(sess, h_qkv.size()), d_z(sess, h_z.size()),
        d_b(sess, h_b.size()), d_a(sess, h_a.size()), d_cw(sess, h_cw.size()),
        d_cb(sess, h_cb.size()), d_nw(sess, h_nw.size()),
        d_cs_wy(sess, h_cs.size()), d_cs_seq(sess, h_cs.size()),
        d_out_wy(sess, h_z.size()), d_out_seq(sess, h_z.size());
    DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size()),
        d_ss_wy(sess, h_ss.size()), d_ss_seq(sess, h_ss.size());
    DevBuf<int32_t> d_slots(sess, 1), d_qs(sess, 2);

    CHECK_TRUE(d_qkv.upload(h_qkv, st) && d_z.upload(h_z, st) &&
                   d_b.upload(h_b, st) && d_a.upload(h_a, st) &&
                   d_cw.upload(h_cw, st) && d_cb.upload(h_cb, st) &&
                   d_nw.upload(h_nw, st) && d_alog.upload(h_alog, st) &&
                   d_dtb.upload(h_dtb, st) &&
                   d_slots.upload(std::vector<int32_t>{0}, st) &&
                   d_qs.upload(std::vector<int32_t>{0, kTokens}, st),
               "upload gdn o_f32 inputs");

    for (float rms_eps : {-1e-6f, 1e-6f}) {
      CHECK_TRUE(d_cs_wy.upload(h_cs, st) && d_ss_wy.upload(h_ss, st) &&
                     d_cs_seq.upload(h_cs, st) && d_ss_seq.upload(h_ss, st),
                 "reset gdn o_f32 states");
      CHECK_OK(onecat_memset_async(d_out_wy.ptr, 0x7F,
                                   d_out_wy.count * sizeof(__half), st));
      CHECK_OK(onecat_memset_async(d_out_seq.ptr, 0x7F,
                                   d_out_seq.count * sizeof(__half), st));

      OnecatGdnStepDesc desc_wy{};
      desc_wy.qkv = d_qkv.ptr;
      desc_wy.z = d_z.ptr;
      desc_wy.b = d_b.ptr;
      desc_wy.a = d_a.ptr;
      desc_wy.conv_weight = d_cw.ptr;
      desc_wy.conv_bias = d_cb.ptr;
      desc_wy.a_log = d_alog.ptr;
      desc_wy.dt_bias = d_dtb.ptr;
      desc_wy.norm_weight = d_nw.ptr;
      desc_wy.conv_state = d_cs_wy.ptr;
      desc_wy.ssm_state = d_ss_wy.ptr;
      desc_wy.state_slots = d_slots.ptr;
      desc_wy.out_state_slots = nullptr;
      desc_wy.query_start_loc = d_qs.ptr;
      desc_wy.output = d_out_wy.ptr;
      desc_wy.workspace = d_ws.ptr;
      desc_wy.workspace_bytes = d_ws.count;
      desc_wy.num_seqs = 1;
      desc_wy.num_tokens = kTokens;
      desc_wy.num_k_heads = kNumKHeads;
      desc_wy.num_v_heads = kNumVHeads;
      desc_wy.k_head_dim = kDim;
      desc_wy.v_head_dim = kDim;
      desc_wy.conv_kernel = kConvK;
      desc_wy.rms_eps = rms_eps;
      desc_wy.dt_bias_fp32 = true;
      desc_wy.gemma_norm = false;

      OnecatGdnStepDesc desc_seq = desc_wy;
      desc_seq.conv_state = d_cs_seq.ptr;
      desc_seq.ssm_state = d_ss_seq.ptr;
      desc_seq.output = d_out_seq.ptr;
      desc_seq.workspace = nullptr;
      desc_seq.workspace_bytes = 0;

      CHECK_OK(onecat_gdn_forward_vk(sess, &desc_wy, st));
      CHECK_OK(onecat_gdn_forward_vk(sess, &desc_seq, st));

      std::vector<__half> got_wy_h, got_seq_h, cs_wy, cs_seq;
      std::vector<float> ss_wy_f, ss_seq_f;
      CHECK_TRUE(d_out_wy.download(got_wy_h, st) &&
                     d_out_seq.download(got_seq_h, st) &&
                     d_cs_wy.download(cs_wy, st) &&
                     d_cs_seq.download(cs_seq, st) &&
                     d_ss_wy.download(ss_wy_f, st) &&
                     d_ss_seq.download(ss_seq_f, st),
                 "dl gdn o_f32 outputs");

      for (size_t i = 0; i < cs_wy.size(); ++i) {
        CHECK_TRUE(__half_as_ushort(cs_wy[i]) == __half_as_ushort(cs_seq[i]),
                   "GDN VK WY o_f32 conv_state must match exact recurrence");
      }

      std::vector<double> wy_d(got_wy_h.size()), seq_d(got_seq_h.size());
      double max_out = 0.0;
      for (size_t i = 0; i < got_wy_h.size(); ++i) {
        const float wv = __half2float(got_wy_h[i]);
        const float sv = __half2float(got_seq_h[i]);
        CHECK_TRUE(std::isfinite(wv) && std::isfinite(sv),
                   "GDN VK WY o_f32 output must be finite");
        wy_d[i] = wv;
        seq_d[i] = sv;
        max_out = std::max(max_out, std::abs(seq_d[i]));
      }
      CHECK_TRUE(max_out > 1e-2,
                 "GDN VK WY o_f32 output must be non-trivial");

      std::vector<double> ss_wy_d(ss_wy_f.begin(), ss_wy_f.end());
      std::vector<double> ss_seq_d(ss_seq_f.begin(), ss_seq_f.end());
      const double out_cos = cosine_similarity(wy_d, seq_d);
      const double out_mad = max_abs_diff(wy_d, seq_d);
      const double st_cos = cosine_similarity(ss_wy_d, ss_seq_d);
      std::printf(
          "       WY o_f32 1e-4 (%s eps=%.1e) cos=%.6f err=%.3e st_cos=%.6f\n",
          (rms_eps < 0.0f) ? "sigmoid" : "silu   ", rms_eps, out_cos, out_mad,
          st_cos);
      CHECK_TRUE(out_cos >= 0.9999, "GDN VK WY o_f32 1e-4 cos >= 0.9999");
      CHECK_TRUE(out_mad < 3e-3, "GDN VK WY o_f32 1e-4 max_err < 3e-3");
      CHECK_TRUE(st_cos >= 0.9999, "GDN VK WY o_f32 1e-4 state cos >= 0.9999");
    }
  }

  // (b) RSI-0003 hot-tail regression: `num_seqs=2, q_len=16` (`num_tokens=32`,
  //     `workspace != nullptr`) must match `num_seqs=1, q_len=16` BIT-EXACT,
  //     proving `num_tokens < 32 * num_seqs` stays on exact FP32 recurrence.
  {
    constexpr int32_t kTailLen = 16;
    std::mt19937 rng(9820);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<__half> h_qkv1(static_cast<size_t>(kTailLen) * kQkvDim);
    std::vector<__half> h_z1(static_cast<size_t>(kTailLen) * kTotalV);
    std::vector<__half> h_b1(static_cast<size_t>(kTailLen) * kNumVHeads);
    std::vector<__half> h_a1(static_cast<size_t>(kTailLen) * kNumVHeads);
    for (auto& x : h_qkv1) x = __float2half(dist(rng));
    for (auto& x : h_z1) x = __float2half(0.8f + 0.5f * dist(rng));
    for (auto& x : h_b1) x = __float2half(dist(rng));
    for (auto& x : h_a1) x = __float2half(dist(rng));

    std::vector<__half> h_cw(static_cast<size_t>(kQkvDim) * kConvK);
    std::vector<__half> h_cb(kQkvDim);
    std::vector<__half> h_nw(kDim);
    std::vector<float> h_alog(kNumVHeads), h_dtb(kNumVHeads);
    for (auto& x : h_cw) x = __float2half(0.35f * dist(rng));
    for (auto& x : h_cb) x = __float2half(0.05f * dist(rng));
    for (auto& x : h_nw) x = __float2half(1.0f + 0.15f * dist(rng));
    for (auto& x : h_alog) x = -1.2f + 0.4f * dist(rng);
    for (auto& x : h_dtb) x = 0.25f * dist(rng);

    std::vector<__half> h_cs1(kConvSlotElems);
    std::vector<float> h_ss1(kSsmSlotElems);
    for (auto& x : h_cs1) x = __float2half(0.25f * dist(rng));
    for (auto& x : h_ss1) x = 0.15f * dist(rng);

    auto dup2 = [](const auto& v) {
      auto out = v;
      out.insert(out.end(), v.begin(), v.end());
      return out;
    };
    const auto h_qkv2 = dup2(h_qkv1);
    const auto h_z2 = dup2(h_z1);
    const auto h_b2 = dup2(h_b1);
    const auto h_a2 = dup2(h_a1);
    const auto h_cs2 = dup2(h_cs1);
    const auto h_ss2 = dup2(h_ss1);

    DevBuf<__half> d_cw(sess, h_cw.size()), d_cb(sess, h_cb.size()),
        d_nw(sess, h_nw.size()), d_qkv1(sess, h_qkv1.size()),
        d_z1(sess, h_z1.size()), d_b1(sess, h_b1.size()),
        d_a1(sess, h_a1.size()), d_cs1(sess, h_cs1.size()),
        d_out1(sess, h_z1.size()), d_qkv2(sess, h_qkv2.size()),
        d_z2(sess, h_z2.size()), d_b2(sess, h_b2.size()),
        d_a2(sess, h_a2.size()), d_cs2(sess, h_cs2.size()),
        d_out2(sess, h_z2.size());
    DevBuf<float> d_alog(sess, h_alog.size()), d_dtb(sess, h_dtb.size()),
        d_ss1(sess, h_ss1.size()), d_ss2(sess, h_ss2.size());
    DevBuf<int32_t> d_sl1(sess, 1), d_qs1(sess, 2), d_sl2(sess, 2),
        d_qs2(sess, 3);

    CHECK_TRUE(
        d_cw.upload(h_cw, st) && d_cb.upload(h_cb, st) &&
            d_nw.upload(h_nw, st) && d_alog.upload(h_alog, st) &&
            d_dtb.upload(h_dtb, st) && d_qkv1.upload(h_qkv1, st) &&
            d_z1.upload(h_z1, st) && d_b1.upload(h_b1, st) &&
            d_a1.upload(h_a1, st) && d_qkv2.upload(h_qkv2, st) &&
            d_z2.upload(h_z2, st) && d_b2.upload(h_b2, st) &&
            d_a2.upload(h_a2, st) &&
            d_sl1.upload(std::vector<int32_t>{0}, st) &&
            d_qs1.upload(std::vector<int32_t>{0, kTailLen}, st) &&
            d_sl2.upload(std::vector<int32_t>{0, 1}, st) &&
            d_qs2.upload(std::vector<int32_t>{0, kTailLen, 2 * kTailLen}, st),
        "upload RSI-0003 hot-tail inputs");

    for (float rms_eps : {-1e-6f, 1e-6f}) {
      CHECK_TRUE(d_cs1.upload(h_cs1, st) && d_ss1.upload(h_ss1, st) &&
                     d_cs2.upload(h_cs2, st) && d_ss2.upload(h_ss2, st),
                 "reset RSI-0003 hot-tail states");
      CHECK_OK(onecat_memset_async(d_out1.ptr, 0x7F,
                                   d_out1.count * sizeof(__half), st));
      CHECK_OK(onecat_memset_async(d_out2.ptr, 0x7F,
                                   d_out2.count * sizeof(__half), st));

      OnecatGdnStepDesc d1{};
      d1.qkv = d_qkv1.ptr;
      d1.z = d_z1.ptr;
      d1.b = d_b1.ptr;
      d1.a = d_a1.ptr;
      d1.conv_weight = d_cw.ptr;
      d1.conv_bias = d_cb.ptr;
      d1.a_log = d_alog.ptr;
      d1.dt_bias = d_dtb.ptr;
      d1.norm_weight = d_nw.ptr;
      d1.conv_state = d_cs1.ptr;
      d1.ssm_state = d_ss1.ptr;
      d1.state_slots = d_sl1.ptr;
      d1.out_state_slots = nullptr;
      d1.query_start_loc = d_qs1.ptr;
      d1.output = d_out1.ptr;
      d1.workspace = nullptr;
      d1.workspace_bytes = 0;
      d1.num_seqs = 1;
      d1.num_tokens = kTailLen;
      d1.num_k_heads = kNumKHeads;
      d1.num_v_heads = kNumVHeads;
      d1.k_head_dim = kDim;
      d1.v_head_dim = kDim;
      d1.conv_kernel = kConvK;
      d1.rms_eps = rms_eps;
      d1.dt_bias_fp32 = true;
      d1.gemma_norm = false;

      OnecatGdnStepDesc d2 = d1;
      d2.qkv = d_qkv2.ptr;
      d2.z = d_z2.ptr;
      d2.b = d_b2.ptr;
      d2.a = d_a2.ptr;
      d2.conv_state = d_cs2.ptr;
      d2.ssm_state = d_ss2.ptr;
      d2.state_slots = d_sl2.ptr;
      d2.query_start_loc = d_qs2.ptr;
      d2.output = d_out2.ptr;
      d2.workspace = d_ws.ptr;
      d2.workspace_bytes = d_ws.count;
      d2.num_seqs = 2;
      d2.num_tokens = 2 * kTailLen;

      CHECK_OK(onecat_gdn_forward_vk(sess, &d1, st));
      CHECK_OK(onecat_gdn_forward_vk(sess, &d2, st));

      std::vector<__half> o1, o2, cs1, cs2;
      std::vector<float> ss1, ss2;
      CHECK_TRUE(d_out1.download(o1, st) && d_out2.download(o2, st) &&
                     d_cs1.download(cs1, st) && d_cs2.download(cs2, st) &&
                     d_ss1.download(ss1, st) && d_ss2.download(ss2, st),
                 "dl RSI-0003 hot-tail outputs");

      double max_o1 = 0.0;
      for (size_t i = 0; i < o1.size(); ++i) {
        const float v = __half2float(o1[i]);
        CHECK_TRUE(std::isfinite(v), "RSI-0003 q_len=16 output must be finite");
        max_o1 = std::max(max_o1, std::abs(static_cast<double>(v)));
      }
      CHECK_TRUE(max_o1 > 1e-2, "RSI-0003 q_len=16 output must be non-trivial");

      int32_t out_diffs = 0, cs_diffs = 0, ss_diffs = 0;
      for (size_t i = 0; i < o1.size(); ++i) {
        if (__half_as_ushort(o1[i]) != __half_as_ushort(o2[i]) ||
            __half_as_ushort(o1[i]) != __half_as_ushort(o2[o1.size() + i])) {
          ++out_diffs;
        }
      }
      for (size_t i = 0; i < cs1.size(); ++i) {
        if (__half_as_ushort(cs1[i]) != __half_as_ushort(cs2[i]) ||
            __half_as_ushort(cs1[i]) != __half_as_ushort(cs2[cs1.size() + i])) {
          ++cs_diffs;
        }
      }
      for (size_t i = 0; i < ss1.size(); ++i) {
        if (std::memcmp(&ss1[i], &ss2[i], sizeof(float)) != 0 ||
            std::memcmp(&ss1[i], &ss2[ss1.size() + i], sizeof(float)) != 0) {
          ++ss_diffs;
        }
      }
      CHECK_TRUE(out_diffs == 0,
                 "RSI-0003 num_seqs=2 q_len=16 output must match B=1 bit-exact");
      CHECK_TRUE(
          cs_diffs == 0,
          "RSI-0003 num_seqs=2 q_len=16 conv_state must match B=1 bit-exact");
      CHECK_TRUE(
          ss_diffs == 0,
          "RSI-0003 num_seqs=2 q_len=16 ssm_state must match B=1 bit-exact");
      std::printf(
          "       RSI-0003 hot-tail B=2 q_len=16 (%s) BIT-EXACT vs B=1 "
          "(out/cs/ss diffs=0)!\n",
          (rms_eps < 0.0f) ? "sigmoid" : "silu   ");
    }
  }
  return true;
}

bool test_gdn_chunked_wy_prefill(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_gdn_chunked_wy_prefill (HV=12, HK=4, D=128, C=64 "
      "HMMA884)\n");
  if (!run_gdn_chunked_wy_case(sess, st, "multi-seq {137, 73}", {137, 73}, true,
                               false))
    return false;
  if (!run_gdn_chunked_wy_case(sess, st, "prefill seq_len=512", {512}, true,
                               true))
    return false;
  if (!run_gdn_chunked_wy_case(sess, st, "prefill seq_len=2048", {2048}, true,
                               true))
    return false;
  if (!test_gdn_chunked_wy_schedule_invariance_and_strong_decay(sess, st))
    return false;
  if (!test_gdn_chunk_o_f32_and_rsi0003_hot_tail(sess, st)) return false;
  return true;
}

// ============================================================================
// Test 8: Argmax (248,320 Vocab + Tie-Break) & Philox Top-K / Top-P Sampler
// ============================================================================

bool test_argmax_and_sampler(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_argmax_and_sampler (vocab=248,320 + Philox + "
      "top-K/top-P)\n");

  // 1. Argmax FP16 & FP32 over Qwen3.5/3.8 vocab_size = 248,320 with
  // tie-breaking.
  const int32_t batch = 3;
  const int32_t vocab = 248320;
  std::vector<float> h_logits_f32(static_cast<size_t>(batch) * vocab, -3.0f);
  std::vector<__half> h_logits_f16(static_cast<size_t>(batch) * vocab,
                                   __float2half(-3.0f));

  // Row 0: unique max at 248319 (tail boundary)
  // Row 1: exact tie at 12345 and 200000 -> lowest index 12345 MUST win!
  // Row 2: unique max at 0
  const int32_t expected[3] = {248319, 12345, 0};
  h_logits_f32[0LL * vocab + 248319] = 9.5f;
  h_logits_f16[0LL * vocab + 248319] = __float2half(9.5f);

  h_logits_f32[1LL * vocab + 12345] = 7.25f;
  h_logits_f32[1LL * vocab + 200000] = 7.25f;
  h_logits_f16[1LL * vocab + 12345] = __float2half(7.25f);
  h_logits_f16[1LL * vocab + 200000] = __float2half(7.25f);

  h_logits_f32[2LL * vocab + 0] = 4.0f;
  h_logits_f16[2LL * vocab + 0] = __float2half(4.0f);

  DevBuf<float> d_f32(sess, h_logits_f32.size());
  DevBuf<__half> d_f16(sess, h_logits_f16.size());
  DevBuf<int32_t> d_ids(sess, batch);
  CHECK_TRUE(d_f32.upload(h_logits_f32, st), "ul logits f32");
  CHECK_TRUE(d_f16.upload(h_logits_f16, st), "ul logits f16");

  CHECK_OK(onecat_argmax_fp16(d_f16.ptr, d_ids.ptr, batch, vocab, false, st));
  std::vector<int32_t> got_ids;
  CHECK_TRUE(d_ids.download(got_ids, st), "dl argmax f16");
  for (int b = 0; b < batch; ++b) {
    CHECK_TRUE(got_ids[b] == expected[b], "argmax FP16 exact + tie-break");
  }

  CHECK_OK(onecat_argmax_fp16(d_f32.ptr, d_ids.ptr, batch, vocab, true, st));
  CHECK_TRUE(d_ids.download(got_ids, st), "dl argmax f32");
  for (int b = 0; b < batch; ++b) {
    CHECK_TRUE(got_ids[b] == expected[b], "argmax FP32 exact + tie-break");
  }

  // 2. Sampler: greedy (row 0), top_k=5 (row 1), tight top_p=0.5 (row 2).
  const int32_t svocab = 4096;
  std::vector<float> h_slog(3 * svocab, -20.0f);
  // Row 0: greedy max at 777
  h_slog[0 * svocab + 777] = 5.0f;
  h_slog[0 * svocab + 1000] = 4.9f;
  // Row 1: exact 5 high logits in {10, 200, 1500, 3000, 4090}
  const int32_t top5[5] = {10, 200, 1500, 3000, 4090};
  for (int32_t idx : top5) h_slog[1 * svocab + idx] = 6.0f;
  h_slog[1 * svocab + 42] =
      5.5f;  // 6th highest -> must be excluded by top_k=5!
  // Row 2: dominant token 3333 with prob > 0.85 -> top_p=0.5 MUST always pick
  // 3333
  h_slog[2 * svocab + 3333] = 8.0f;
  h_slog[2 * svocab + 1111] = 5.0f;
  h_slog[2 * svocab + 2222] = 4.5f;

  DevBuf<float> d_slog(sess, h_slog.size());
  DevBuf<float> d_temps(sess, 3), d_topps(sess, 3);
  DevBuf<int32_t> d_topks(sess, 3);
  CHECK_TRUE(d_slog.upload(h_slog, st), "ul slog");
  CHECK_TRUE(d_temps.upload(std::vector<float>{0.0f, 1.0f, 1.0f}, st), "ul T");
  CHECK_TRUE(d_topps.upload(std::vector<float>{1.0f, 1.0f, 0.5f}, st), "ul P");
  CHECK_TRUE(d_topks.upload(std::vector<int32_t>{0, 5, 0}, st), "ul K");

  OnecatSampleDesc sdesc{};
  sdesc.logits = d_slog.ptr;
  sdesc.out_token_ids = d_ids.ptr;
  sdesc.temperatures = d_temps.ptr;
  sdesc.top_ps = d_topps.ptr;
  sdesc.top_ks = d_topks.ptr;
  sdesc.seed = 0x123456789ABCDEF0ULL;
  sdesc.batch_size = 3;
  sdesc.vocab_size = svocab;
  sdesc.logits_fp32 = true;

  std::vector<int32_t> first_draw;
  int unique_top5 = 0;
  bool seen_top5[5] = {false, false, false, false, false};

  for (uint64_t step = 0; step < 32; ++step) {
    sdesc.step_offset = step;
    CHECK_OK(onecat_sample_tokens(&sdesc, st));
    std::vector<int32_t> draw;
    CHECK_TRUE(d_ids.download(draw, st), "dl sample");
    if (step == 0) first_draw = draw;

    CHECK_TRUE(draw[0] == 777, "temp=0 greedy exact");
    bool in_top5 = false;
    for (int j = 0; j < 5; ++j) {
      if (draw[1] == top5[j]) {
        in_top5 = true;
        if (!seen_top5[j]) {
          seen_top5[j] = true;
          ++unique_top5;
        }
      }
    }
    CHECK_TRUE(in_top5, "top_k=5 strictly excludes non-top5 tokens");
    CHECK_TRUE(draw[2] == 3333, "top_p=0.5 strictly selects dominant nucleus");
  }

  // Re-run step_offset = 0 to verify deterministic Philox reproducibility.
  sdesc.step_offset = 0;
  CHECK_OK(onecat_sample_tokens(&sdesc, st));
  std::vector<int32_t> replay_draw;
  CHECK_TRUE(d_ids.download(replay_draw, st), "dl replay");
  CHECK_TRUE(replay_draw == first_draw, "Philox sampling is deterministic");
  CHECK_TRUE(unique_top5 >= 3, "Philox explores top-5 distribution");

  std::printf(
      "       Argmax(248320) + Philox sampler PASSED (top5 coverage=%d/5)\n",
      unique_top5);
  return true;
}

// ============================================================================
// Test 9: Vocab-Parallel TP Argmax, 4-Way Row Split, and 2-Way Row Concat
// ============================================================================

bool test_tp_argmax_split_concat(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_tp_argmax_split_concat (TP4 248320 + split4 + "
      "concat2)\n");

  // 1. Vocab-Parallel TP=4 Argmax over 248,320 = 4 * 62,080 with ties.
  {
    const int32_t world = 4;
    const int32_t batch = 5;
    const int32_t local_v = 62080;
    const int32_t full_v = world * local_v;
    std::vector<__half> h_full(static_cast<size_t>(batch) * full_v,
                               __float2half(-2.5f));
    // Row 0: unique max on rank 0 at idx 17
    // Row 1: unique max on rank 3 tail at idx 248319
    // Row 2: cross-rank exact tie between rank 1 (+500) and rank 3 (+100) ->
    // rank 1 wins! Row 3: intra-rank exact tie on rank 2 at (+333) and (+40000)
    // -> +333 wins! Row 4: exact tie across ALL 4 ranks -> rank 0 lowest index
    // wins!
    const int32_t expected[5] = {17, 248319, local_v + 500, 2 * local_v + 333,
                                 42};
    h_full[0LL * full_v + 17] = __float2half(8.0f);
    h_full[1LL * full_v + 248319] = __float2half(11.5f);
    h_full[2LL * full_v + local_v + 500] = __float2half(6.25f);
    h_full[2LL * full_v + 3 * local_v + 100] = __float2half(6.25f);
    h_full[3LL * full_v + 2 * local_v + 333] = __float2half(5.5f);
    h_full[3LL * full_v + 2 * local_v + 40000] = __float2half(5.5f);
    for (int32_t r = 0; r < world; ++r) {
      h_full[4LL * full_v + r * local_v + 42] = __float2half(9.0f);
    }

    DevBuf<float> d_gvals(sess, static_cast<size_t>(world) * batch);
    DevBuf<int32_t> d_gids(sess, static_cast<size_t>(world) * batch);
    DevBuf<int32_t> d_final(sess, batch);
    DevBuf<__half> d_shard(sess, static_cast<size_t>(batch) * local_v);

    std::vector<__half> h_shard(static_cast<size_t>(batch) * local_v);
    for (int32_t r = 0; r < world; ++r) {
      for (int32_t b = 0; b < batch; ++b) {
        std::copy(
            h_full.begin() + static_cast<size_t>(b) * full_v + r * local_v,
            h_full.begin() + static_cast<size_t>(b) * full_v +
                (r + 1) * local_v,
            h_shard.begin() + static_cast<size_t>(b) * local_v);
      }
      CHECK_TRUE(d_shard.upload(h_shard, st), "ul shard");
      CHECK_OK(onecat_local_argmax_fp16(
          d_shard.ptr, d_gvals.ptr + static_cast<size_t>(r) * batch,
          d_gids.ptr + static_cast<size_t>(r) * batch, batch, local_v,
          r * local_v, st));
    }

    CHECK_OK(onecat_reduce_local_argmax(d_gvals.ptr, d_gids.ptr, d_final.ptr,
                                        world, batch, st));
    std::vector<int32_t> got_tp;
    CHECK_TRUE(d_final.download(got_tp, st), "dl tp argmax");

    // Also cross-check against full unsharded onecat_argmax_fp16.
    DevBuf<__half> d_full(sess, h_full.size());
    DevBuf<int32_t> d_ref(sess, batch);
    CHECK_TRUE(d_full.upload(h_full, st), "ul full logits");
    CHECK_OK(
        onecat_argmax_fp16(d_full.ptr, d_ref.ptr, batch, full_v, false, st));
    std::vector<int32_t> got_ref;
    CHECK_TRUE(d_ref.download(got_ref, st), "dl ref argmax");

    for (int32_t b = 0; b < batch; ++b) {
      CHECK_TRUE(got_tp[b] == expected[b], "TP local+reduce argmax exact");
      CHECK_TRUE(got_tp[b] == got_ref[b], "TP argmax == full-vocab argmax");
    }
  }

  // 2. onecat_split_4way_fp16 (aligned + unaligned + zero-dim skipped)
  for (int mode = 0; mode < 2; ++mode) {
    const int32_t T = 17;
    const int32_t d0 = (mode == 0) ? 1024 : 13;
    const int32_t d1 = (mode == 0) ? 512 : 0;
    const int32_t d2 = (mode == 0) ? 256 : 7;
    const int32_t d3 = (mode == 0) ? 128 : 25;
    const int32_t tot = d0 + d1 + d2 + d3;

    std::vector<uint16_t> h_src(static_cast<size_t>(T) * tot);
    for (size_t i = 0; i < h_src.size(); ++i)
      h_src[i] = static_cast<uint16_t>((i * 40503u + 131u) & 0xFFFFu);

    DevBuf<uint16_t> d_src(sess, h_src.size());
    DevBuf<uint16_t> d_o0(sess, static_cast<size_t>(T) * d0);
    DevBuf<uint16_t> d_o1(sess, static_cast<size_t>(T) * d1);
    DevBuf<uint16_t> d_o2(sess, static_cast<size_t>(T) * d2);
    DevBuf<uint16_t> d_o3(sess, static_cast<size_t>(T) * d3);
    CHECK_TRUE(d_src.upload(h_src, st), "ul split4 src");

    OnecatSplit4WayDesc s4_desc{};
    s4_desc.src = d_src.ptr;
    s4_desc.out0 = d_o0.ptr;
    s4_desc.out1 = (d1 > 0) ? d_o1.ptr : nullptr;
    s4_desc.out2 = d_o2.ptr;
    s4_desc.out3 = d_o3.ptr;
    s4_desc.num_tokens = T;
    s4_desc.d0 = d0;
    s4_desc.d1 = d1;
    s4_desc.d2 = d2;
    s4_desc.d3 = d3;
    CHECK_OK(onecat_split_4way_fp16(&s4_desc, st));

    std::vector<uint16_t> o0, o1, o2, o3;
    CHECK_TRUE(d_o0.download(o0, st), "dl o0");
    if (d1 > 0) CHECK_TRUE(d_o1.download(o1, st), "dl o1");
    CHECK_TRUE(d_o2.download(o2, st), "dl o2");
    CHECK_TRUE(d_o3.download(o3, st), "dl o3");

    for (int32_t r = 0; r < T; ++r) {
      for (int32_t c = 0; c < d0; ++c)
        CHECK_TRUE(o0[r * d0 + c] == h_src[r * tot + c], "split4 d0 exact");
      for (int32_t c = 0; c < d1; ++c)
        CHECK_TRUE(o1[r * d1 + c] == h_src[r * tot + d0 + c],
                   "split4 d1 exact");
      for (int32_t c = 0; c < d2; ++c)
        CHECK_TRUE(o2[r * d2 + c] == h_src[r * tot + d0 + d1 + c],
                   "split4 d2 exact");
      for (int32_t c = 0; c < d3; ++c)
        CHECK_TRUE(o3[r * d3 + c] == h_src[r * tot + d0 + d1 + d2 + c],
                   "split4 d3 exact");
    }
  }

  // 3. onecat_concat_2way_fp16 (aligned MTP 5120+5120 & unaligned 17+31)
  for (int mode = 0; mode < 2; ++mode) {
    const int32_t T = 13;
    const int32_t da = (mode == 0) ? 5120 : 17;
    const int32_t db = (mode == 0) ? 5120 : 31;
    std::vector<uint16_t> h_a(static_cast<size_t>(T) * da);
    std::vector<uint16_t> h_b(static_cast<size_t>(T) * db);
    for (size_t i = 0; i < h_a.size(); ++i)
      h_a[i] = static_cast<uint16_t>((i * 2654435761u) & 0xFFFFu);
    for (size_t i = 0; i < h_b.size(); ++i)
      h_b[i] = static_cast<uint16_t>((i * 2246822519u + 7u) & 0xFFFFu);

    DevBuf<uint16_t> d_a(sess, h_a.size()), d_b(sess, h_b.size());
    DevBuf<uint16_t> d_out(sess, static_cast<size_t>(T) * (da + db));
    CHECK_TRUE(d_a.upload(h_a, st), "ul concat a");
    CHECK_TRUE(d_b.upload(h_b, st), "ul concat b");

    CHECK_OK(
        onecat_concat_2way_fp16(d_a.ptr, d_b.ptr, d_out.ptr, T, da, db, st));
    std::vector<uint16_t> got;
    CHECK_TRUE(d_out.download(got, st), "dl concat out");

    for (int32_t r = 0; r < T; ++r) {
      for (int32_t c = 0; c < da; ++c)
        CHECK_TRUE(got[r * (da + db) + c] == h_a[r * da + c],
                   "concat2 a exact");
      for (int32_t c = 0; c < db; ++c)
        CHECK_TRUE(got[r * (da + db) + da + c] == h_b[r * db + c],
                   "concat2 b exact");
    }
  }

  std::printf(
      "       TP4 argmax + split_4way_fp16 + concat_2way_fp16 PASSED!\n");
  return true;
}

// ============================================================================
// Test 10: GPU Penalties + u32 Bitmask, TP4 Sparse Top-K & Spec Rejection
// ============================================================================

bool test_penalties_mask_topk_and_spec_rejection(OnecatSession sess,
                                                 OnecatStream st) {
  std::printf(
      "[RUN ] test_penalties_mask_topk_and_spec_rejection (pen/mask + TP4 "
      "248320 Top64/LSE + spec rejection chi2)\n");

  // 10A. onecat_apply_penalties_and_mask_fp16 exact FP32 + FP16 reference match
  {
    const int32_t world = 4, local_v = 1024, full_v = world * local_v;
    const int32_t num_seqs = 2, verify_k = 4, num_rows = num_seqs * verify_k;
    const int32_t words = (full_v + 31) / 32;
    std::mt19937 rng(20260411u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    std::vector<float> orig_f32(static_cast<size_t>(num_rows) * full_v);
    for (float& v : orig_f32) v = dist(rng);

    std::vector<float> reps = {1.25f, 1.40f};
    std::vector<float> pres = {0.35f, 0.0f};
    std::vector<float> freq = {0.15f, 0.25f};
    // Seq 0 history: tok 10 (prompt-only, cnt=0), tok 1050 (cnt=2), tok 3100 (cnt=1)
    // Seq 1 history: tok 2048 (cnt=3)
    std::vector<int32_t> h_off = {0, 3, 4};
    std::vector<int32_t> h_ids = {10, 1050, 3100, 2048};
    std::vector<int32_t> h_cnt = {0, 2, 1, 3};
    // Spec drafts [num_seqs, verify_k] with draft_col_offset=1 (anchor in col 0):
    // Seq 0 drafts: [10 (in hist cnt=0!), 2099 (novel), 2099 (repeated novel)]
    // Seq 1 drafts: [500 (novel), 2048 (in hist cnt=3), 4000 (novel)]
    std::vector<int32_t> drafts = {
        77, 10, 2099, 2099,
        88, 500, 2048, 4000,
    };
    // CSR logit_bias: seq 0 -> (1050, +2.5), (2099, -1.75); seq 1 -> (500, +1.25)
    std::vector<int32_t> b_off = {0, 2, 3};
    std::vector<int32_t> b_ids = {1050, 2099, 500};
    std::vector<float> b_vals = {2.5f, -1.75f, 1.25f};

    // Compact u32 grammar bitmask: row 0 & row 5 constrained, others unconstrained (-1)
    std::vector<uint32_t> bitmask(static_cast<size_t>(2) * words, 0u);
    auto set_bit = [&](int32_t mrow, int32_t tid) {
      bitmask[static_cast<size_t>(mrow) * words + (tid >> 5)] |=
          (1u << (tid & 31));
    };
    const int32_t m0_allowed[] = {10, 1050, 2099, 3100, 4095};
    for (int32_t tid : m0_allowed) set_bit(0, tid);
    const int32_t m1_allowed[] = {500, 2048, 4000};
    for (int32_t tid : m1_allowed) set_bit(1, tid);
    std::vector<int32_t> row_mask_idx = {0, -1, -1, -1, -1, 1, -1, -1};

    // Independent CPU FP32 reference
    std::vector<float> ref_f32 = orig_f32;
    for (int32_t r = 0; r < num_rows; ++r) {
      const int32_t s = r / verify_k;
      const int32_t lpos = r % verify_k;
      for (int32_t gid = 0; gid < full_v; ++gid) {
        float v = ref_f32[static_cast<size_t>(r) * full_v + gid];
        bool seen = false;
        int32_t cnt = 0;
        for (int32_t e = h_off[s]; e < h_off[s + 1]; ++e) {
          if (h_ids[e] == gid) {
            seen = true;
            cnt = h_cnt[e];
          }
        }
        for (int32_t m = 0; m < lpos; ++m) {
          if (drafts[s * verify_k + 1 + m] == gid) {
            seen = true;
            ++cnt;
          }
        }
        if (seen) {
          if (reps[s] != 1.0f) v = (v > 0.0f) ? (v / reps[s]) : (v * reps[s]);
          if (cnt > 0) v -= pres[s] + freq[s] * static_cast<float>(cnt);
        }
        for (int32_t e = b_off[s]; e < b_off[s + 1]; ++e) {
          if (b_ids[e] == gid) v += b_vals[e];
        }
        const int32_t mr = row_mask_idx[r];
        if (mr >= 0) {
          const uint32_t w = bitmask[static_cast<size_t>(mr) * words + (gid >> 5)];
          if (((w >> (gid & 31)) & 1u) == 0u) v = -INFINITY;
        }
        ref_f32[static_cast<size_t>(r) * full_v + gid] = v;
      }
    }

    DevBuf<float> d_reps(sess, reps.size()), d_pres(sess, pres.size()),
        d_freq(sess, freq.size()), d_bvals(sess, b_vals.size());
    DevBuf<int32_t> d_hoff(sess, h_off.size()), d_hids(sess, h_ids.size()),
        d_hcnt(sess, h_cnt.size()), d_drafts(sess, drafts.size()),
        d_boff(sess, b_off.size()), d_bids(sess, b_ids.size()),
        d_rmask(sess, row_mask_idx.size());
    DevBuf<uint32_t> d_bmask(sess, bitmask.size());
    CHECK_TRUE(d_reps.upload(reps, st) && d_pres.upload(pres, st) &&
                   d_freq.upload(freq, st) && d_hoff.upload(h_off, st) &&
                   d_hids.upload(h_ids, st) && d_hcnt.upload(h_cnt, st) &&
                   d_drafts.upload(drafts, st) && d_boff.upload(b_off, st) &&
                   d_bids.upload(b_ids, st) && d_bvals.upload(b_vals, st) &&
                   d_bmask.upload(bitmask, st) &&
                   d_rmask.upload(row_mask_idx, st),
               "upload pen/mask descriptors");

    DevBuf<float> d_shard_f32(sess, static_cast<size_t>(num_rows) * local_v);
    DevBuf<__half> d_shard_f16(sess, static_cast<size_t>(num_rows) * local_v);
    for (int32_t rk = 0; rk < world; ++rk) {
      std::vector<float> s_f32(static_cast<size_t>(num_rows) * local_v);
      std::vector<__half> s_f16(static_cast<size_t>(num_rows) * local_v);
      for (int32_t r = 0; r < num_rows; ++r) {
        for (int32_t c = 0; c < local_v; ++c) {
          const float v =
              orig_f32[static_cast<size_t>(r) * full_v + rk * local_v + c];
          s_f32[static_cast<size_t>(r) * local_v + c] = v;
          s_f16[static_cast<size_t>(r) * local_v + c] = __float2half(v);
        }
      }
      CHECK_TRUE(d_shard_f32.upload(s_f32, st) && d_shard_f16.upload(s_f16, st),
                 "ul shard logits");
      OnecatPenaltyMaskDesc desc{};
      desc.logits = d_shard_f32.ptr;
      desc.num_rows = num_rows;
      desc.local_vocab_size = local_v;
      desc.vocab_offset = rk * local_v;
      desc.full_vocab_size = full_v;
      desc.logits_fp32 = true;
      desc.num_seqs = num_seqs;
      desc.repetition_penalties = d_reps.ptr;
      desc.presence_penalties = d_pres.ptr;
      desc.frequency_penalties = d_freq.ptr;
      desc.hist_offsets = d_hoff.ptr;
      desc.hist_token_ids = d_hids.ptr;
      desc.hist_token_counts = d_hcnt.ptr;
      desc.spec_draft_tokens = d_drafts.ptr;
      desc.verify_k = verify_k;
      desc.draft_row_stride = verify_k;
      desc.draft_col_offset = 1;
      desc.bias_offsets = d_boff.ptr;
      desc.bias_token_ids = d_bids.ptr;
      desc.bias_values = d_bvals.ptr;
      desc.grammar_bitmask = d_bmask.ptr;
      desc.row_bitmask_indices = d_rmask.ptr;
      desc.bitmask_words = words;
      CHECK_OK(onecat_apply_penalties_and_mask_fp16(&desc, st));

      desc.logits = d_shard_f16.ptr;
      desc.logits_fp32 = false;
      CHECK_OK(onecat_apply_penalties_and_mask_fp16(&desc, st));

      std::vector<float> got_f32;
      std::vector<__half> got_f16;
      CHECK_TRUE(d_shard_f32.download(got_f32, st) &&
                     d_shard_f16.download(got_f16, st),
                 "dl shard logits");
      for (int32_t r = 0; r < num_rows; ++r) {
        for (int32_t c = 0; c < local_v; ++c) {
          const float exp_v =
              ref_f32[static_cast<size_t>(r) * full_v + rk * local_v + c];
          const float g32 = got_f32[static_cast<size_t>(r) * local_v + c];
          const float g16 =
              __half2float(got_f16[static_cast<size_t>(r) * local_v + c]);
          if (std::isinf(exp_v) && exp_v < 0.0f) {
            CHECK_TRUE(std::isinf(g32) && g32 < 0.0f, "fp32 mask -inf");
            CHECK_TRUE(std::isinf(g16) && g16 < 0.0f, "fp16 mask -inf");
          } else {
            CHECK_TRUE(std::fabs(g32 - exp_v) < 1e-5f,
                       "fp32 penalties+bias exact");
            CHECK_TRUE(std::fabs(g16 - exp_v) < 2e-2f,
                       "fp16 penalties+bias bounded");
          }
        }
      }
    }
  }

  // 10B. TP4 248,320-vocab local_topk_fp16 + tp_merge_topk_and_sample exactness
  {
    const int32_t world = 4, local_v = 62080, full_v = world * local_v;
    const int32_t batch = 4, k = 64, pack_stride = 2 * k + 2, top_lp_n = 5;
    std::vector<__half> h_full(static_cast<size_t>(batch) * full_v);
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-6.0f, 2.0f);
    for (int32_t b = 0; b < batch; ++b) {
      for (int32_t c = 0; c < full_v; ++c) {
        h_full[static_cast<size_t>(b) * full_v + c] = __float2half(dist(rng));
      }
    }
    // Row 0: distinct high logits across all 4 shards
    for (int32_t j = 0; j < 80; ++j) {
      const int32_t gid = ((j * 3097 + 19) % full_v);
      h_full[0LL * full_v + gid] = __float2half(10.0f - 0.05f * j);
    }
    // Row 1: >600 exact ties on shard 2 to exercise Pass 3 tie-rank collector!
    for (int32_t c = 0; c < 700; ++c) {
      h_full[1LL * full_v + 2 * local_v + 1000 + c * 3] = __float2half(7.5f);
    }
    h_full[1LL * full_v + 10] = __float2half(9.0f);
    h_full[1LL * full_v + 3 * local_v + 5] = __float2half(8.5f);
    // Row 2: strict grammar mask leaving ONLY 7 finite tokens across 248,320
    const uint16_t raw_neginf = 0xFC00u;
    __half h_neginf;
    std::memcpy(&h_neginf, &raw_neginf, sizeof(h_neginf));
    for (int32_t c = 0; c < full_v; ++c) h_full[2LL * full_v + c] = h_neginf;
    const int32_t r2_ids[7] = {12, 62079, 62080, 124165, 186240, 200000, 248319};
    const float r2_vals[7] = {3.0f, 5.0f, 4.5f, 2.0f, 5.0f, 1.5f, 3.5f};
    for (int32_t i = 0; i < 7; ++i)
      h_full[2LL * full_v + r2_ids[i]] = __float2half(r2_vals[i]);
    // Row 3: greedy temp=0 with known peak + exact T=1.0 LSE check
    h_full[3LL * full_v + 3 * local_v + 4242] = __float2half(12.25f);

    std::vector<float> temps = {0.8f, 1.0f, 0.7f, 0.0f};
    std::vector<float> top_ps = {0.9f, 1.0f, 0.95f, 1.0f};
    std::vector<int32_t> top_ks = {32, 64, -1, -1};
    std::vector<float> min_ps = {0.0f, 0.0f, 0.05f, 0.0f};

    DevBuf<__half> d_shard(sess, static_cast<size_t>(batch) * local_v);
    DevBuf<uint32_t> d_gpacked(
        sess, static_cast<size_t>(world) * batch * pack_stride);
    DevBuf<float> d_temps(sess, batch), d_top_ps(sess, batch),
        d_min_ps(sess, batch), d_tok_lp(sess, batch),
        d_top_lp_v(sess, static_cast<size_t>(batch) * top_lp_n),
        d_mvals(sess, static_cast<size_t>(batch) * k), d_glse(sess, batch);
    DevBuf<int32_t> d_top_ks(sess, batch), d_out_toks(sess, batch),
        d_top_lp_i(sess, static_cast<size_t>(batch) * top_lp_n),
        d_mids(sess, static_cast<size_t>(batch) * k);
    CHECK_TRUE(d_temps.upload(temps, st) && d_top_ps.upload(top_ps, st) &&
                   d_top_ks.upload(top_ks, st) && d_min_ps.upload(min_ps, st),
               "ul topk sampling params");

    std::vector<__half> h_shard(static_cast<size_t>(batch) * local_v);
    for (int32_t rk = 0; rk < world; ++rk) {
      for (int32_t b = 0; b < batch; ++b) {
        std::copy(
            h_full.begin() + static_cast<size_t>(b) * full_v + rk * local_v,
            h_full.begin() + static_cast<size_t>(b) * full_v +
                (rk + 1) * local_v,
            h_shard.begin() + static_cast<size_t>(b) * local_v);
      }
      CHECK_TRUE(d_shard.upload(h_shard, st), "ul topk shard");
      OnecatLocalTopkDesc ldesc{};
      ldesc.logits = d_shard.ptr;
      ldesc.temperatures = d_temps.ptr;
      ldesc.out_packed =
          d_gpacked.ptr + static_cast<size_t>(rk) * batch * pack_stride;
      ldesc.num_rows = batch;
      ldesc.local_vocab_size = local_v;
      ldesc.vocab_offset = rk * local_v;
      ldesc.k = k;
      ldesc.rows_per_seq = 1;
      ldesc.logits_fp32 = false;
      CHECK_OK(onecat_local_topk_fp16(&ldesc, st));
    }

    OnecatTpMergeSampleDesc mdesc{};
    mdesc.gathered_packed = d_gpacked.ptr;
    mdesc.temperatures = d_temps.ptr;
    mdesc.top_ps = d_top_ps.ptr;
    mdesc.top_ks = d_top_ks.ptr;
    mdesc.min_ps = d_min_ps.ptr;
    mdesc.out_token_ids = d_out_toks.ptr;
    mdesc.out_token_logprobs = d_tok_lp.ptr;
    mdesc.out_top_logprob_vals = d_top_lp_v.ptr;
    mdesc.out_top_logprob_ids = d_top_lp_i.ptr;
    mdesc.out_merged_vals = d_mvals.ptr;
    mdesc.out_merged_ids = d_mids.ptr;
    mdesc.out_global_lse = d_glse.ptr;
    mdesc.seed = 42ULL;
    mdesc.step_offset = 17ULL;
    mdesc.tp_size = world;
    mdesc.num_rows = batch;
    mdesc.k = k;
    mdesc.top_logprobs_n = top_lp_n;
    CHECK_OK(onecat_tp_merge_topk_and_sample(&mdesc, st));

    std::vector<int32_t> got_toks, got_mids, got_tlp_i;
    std::vector<float> got_mvals, got_glse, got_tok_lp, got_tlp_v;
    CHECK_TRUE(d_out_toks.download(got_toks, st) &&
                   d_mids.download(got_mids, st) &&
                   d_mvals.download(got_mvals, st) &&
                   d_glse.download(got_glse, st) &&
                   d_tok_lp.download(got_tok_lp, st) &&
                   d_top_lp_v.download(got_tlp_v, st) &&
                   d_top_lp_i.download(got_tlp_i, st),
               "dl topk merge outputs");

    for (int32_t b = 0; b < batch; ++b) {
      const double inv_t = (temps[b] > 0.0f) ? (1.0 / temps[b]) : 1.0;
      std::vector<std::pair<float, int32_t>> finite_cands;
      finite_cands.reserve(full_v);
      double max_v = -std::numeric_limits<double>::infinity();
      for (int32_t c = 0; c < full_v; ++c) {
        const float v = __half2float(h_full[static_cast<size_t>(b) * full_v + c]);
        if (std::isfinite(v)) {
          finite_cands.push_back({v, c});
          if (v > max_v) max_v = v;
        }
      }
      double sum_exp = 0.0;
      for (const auto& p : finite_cands)
        sum_exp += std::exp((static_cast<double>(p.first) - max_v) * inv_t);
      const double ref_lse = max_v * inv_t + std::log(sum_exp);
      CHECK_TRUE(std::fabs(static_cast<double>(got_glse[b]) - ref_lse) < 1e-4,
                 "global logsumexp exact < 1e-4");

      const int32_t n_check =
          std::min<int32_t>(k, static_cast<int32_t>(finite_cands.size()));
      std::partial_sort(
          finite_cands.begin(), finite_cands.begin() + n_check,
          finite_cands.end(), [](const auto& x, const auto& y) {
            return (x.first > y.first) ||
                   (x.first == y.first && x.second < y.second);
          });
      for (int32_t i = 0; i < k; ++i) {
        const int32_t gi = got_mids[static_cast<size_t>(b) * k + i];
        const float gv = got_mvals[static_cast<size_t>(b) * k + i];
        if (i < n_check) {
          CHECK_TRUE(gi == finite_cands[i].second, "merged top-K id exact");
          CHECK_TRUE(gv == finite_cands[i].first, "merged top-K val exact");
        } else {
          CHECK_TRUE(gi == -1 && std::isinf(gv) && gv < 0.0f,
                     "masked top-K pad exact");
        }
      }
      for (int32_t i = 0; i < top_lp_n; ++i) {
        CHECK_TRUE(got_tlp_i[static_cast<size_t>(b) * top_lp_n + i] ==
                       finite_cands[i].second,
                   "top_logprobs id exact");
        const double ref_lp =
            static_cast<double>(finite_cands[i].first) * inv_t - ref_lse;
        CHECK_TRUE(
            std::fabs(
                static_cast<double>(got_tlp_v[static_cast<size_t>(b) * top_lp_n + i]) -
                ref_lp) < 1e-4,
            "top_logprobs val exact < 1e-4");
      }
      CHECK_TRUE(got_toks[b] >= 0 && got_toks[b] < full_v,
                 "sampled token id in [0, full_v)");
      const float sampled_v =
          __half2float(h_full[static_cast<size_t>(b) * full_v + got_toks[b]]);
      const double ref_tok_lp = static_cast<double>(sampled_v) * inv_t - ref_lse;
      CHECK_TRUE(
          std::fabs(static_cast<double>(got_tok_lp[b]) - ref_tok_lp) < 1e-4,
          "sampled token logprob exact < 1e-4");
    }
    CHECK_TRUE(got_toks[3] == 3 * local_v + 4242, "greedy row 3 exact argmax");
    bool r2_ok = false;
    for (int32_t id : r2_ids) {
      if (got_toks[2] == id) r2_ok = true;
    }
    CHECK_TRUE(r2_ok, "grammar-masked row 2 sampled allowed token");

    // Quick FP32 local_topk_f32_kernel sanity check (exact Top-16 + LSE)
    const int32_t f32_v = 2048, f32_k = 16;
    std::vector<float> h_f32(f32_v, -5.0f);
    for (int32_t i = 0; i < 32; ++i) h_f32[i * 53 + 7] = 6.0f - 0.1f * i;
    DevBuf<float> d_f32(sess, f32_v), d_v32(sess, f32_k), d_lse32(sess, 1);
    DevBuf<int32_t> d_i32(sess, f32_k);
    CHECK_TRUE(d_f32.upload(h_f32, st), "ul f32 topk");
    OnecatLocalTopkDesc fdesc{};
    fdesc.logits = d_f32.ptr;
    fdesc.out_topk_vals = d_v32.ptr;
    fdesc.out_topk_ids = d_i32.ptr;
    fdesc.out_local_lse = d_lse32.ptr;
    fdesc.num_rows = 1;
    fdesc.local_vocab_size = f32_v;
    fdesc.vocab_offset = 10000;
    fdesc.k = f32_k;
    fdesc.logits_fp32 = true;
    CHECK_OK(onecat_local_topk_fp16(&fdesc, st));
    std::vector<float> gv32, glse32;
    std::vector<int32_t> gi32;
    CHECK_TRUE(d_v32.download(gv32, st) && d_i32.download(gi32, st) &&
                   d_lse32.download(glse32, st),
               "dl f32 topk");
    for (int32_t i = 0; i < f32_k; ++i) {
      CHECK_TRUE(gi32[i] == 10000 + i * 53 + 7, "f32 topk id exact");
      CHECK_TRUE(std::fabs(gv32[i] - (6.0f - 0.1f * i)) < 1e-5f,
                 "f32 topk val exact");
    }
  }

  // 10C. onecat_spec_rejection_sample_topk: greedy exactness + chi2 unbiasedness
  {
    // Part 1: Exact greedy equivalence at temp == 0.0 (3 seqs, verify_k = 6)
    const int32_t world = 4, local_v = 1024, full_v = world * local_v;
    const int32_t num_seqs = 3, verify_k = 6, total_rows = num_seqs * verify_k;
    const int32_t k = 64, pack_stride = 2 * k + 2;
    std::vector<__half> h_logits(static_cast<size_t>(total_rows) * full_v,
                                 __float2half(-3.0f));
    const int32_t peaks[3][6] = {
        {100, 200, 300, 400, 500, 600},
        {1100, 2200, 3300, 150, 250, 350},
        {50, 1070, 2090, 3110, 4000, 777},
    };
    for (int32_t s = 0; s < num_seqs; ++s) {
      for (int32_t j = 0; j < verify_k; ++j) {
        h_logits[static_cast<size_t>(s * verify_k + j) * full_v + peaks[s][j]] =
            __float2half(8.0f);
      }
    }
    // Drafts (verify_k - 1 = 5 per seq):
    // Seq 0: draft 0 mismatches (999 != 100) -> accept 1: [100]
    // Seq 1: drafts 0,1,2 match, draft 3 mismatches (888 != 150) -> accept 4
    // Seq 2: all 5 drafts match -> accept 6 (including bonus 777)
    std::vector<int32_t> drafts = {
        999, 200, 300, 400, 500,
        1100, 2200, 3300, 888, 250,
        50, 1070, 2090, 3110, 4000,
    };
    std::vector<float> temps(num_seqs, 0.0f);
    DevBuf<__half> d_sh(sess, static_cast<size_t>(total_rows) * local_v);
    DevBuf<uint32_t> d_gp(sess,
                          static_cast<size_t>(world) * total_rows * pack_stride);
    DevBuf<float> d_t(sess, num_seqs);
    DevBuf<int32_t> d_dr(sess, drafts.size()), d_ac(sess, num_seqs),
        d_at(sess, total_rows);
    CHECK_TRUE(d_t.upload(temps, st) && d_dr.upload(drafts, st), "ul greedy rej");
    std::vector<__half> h_sh(static_cast<size_t>(total_rows) * local_v);
    for (int32_t rk = 0; rk < world; ++rk) {
      for (int32_t r = 0; r < total_rows; ++r) {
        std::copy(
            h_logits.begin() + static_cast<size_t>(r) * full_v + rk * local_v,
            h_logits.begin() + static_cast<size_t>(r) * full_v +
                (rk + 1) * local_v,
            h_sh.begin() + static_cast<size_t>(r) * local_v);
      }
      CHECK_TRUE(d_sh.upload(h_sh, st), "ul greedy rej shard");
      OnecatLocalTopkDesc ld{};
      ld.logits = d_sh.ptr;
      ld.temperatures = d_t.ptr;
      ld.out_packed =
          d_gp.ptr + static_cast<size_t>(rk) * total_rows * pack_stride;
      ld.num_rows = total_rows;
      ld.local_vocab_size = local_v;
      ld.vocab_offset = rk * local_v;
      ld.k = k;
      ld.rows_per_seq = verify_k;
      CHECK_OK(onecat_local_topk_fp16(&ld, st));
    }
    OnecatSpecRejectionTopkDesc rd{};
    rd.gathered_packed = d_gp.ptr;
    rd.draft_tokens = d_dr.ptr;
    rd.temperatures = d_t.ptr;
    rd.out_accepted_counts = d_ac.ptr;
    rd.out_accepted_tokens = d_at.ptr;
    rd.seed = 123ULL;
    rd.step_offset = 1ULL;
    rd.tp_size = world;
    rd.num_seqs = num_seqs;
    rd.verify_k = verify_k;
    rd.k = k;
    rd.draft_row_stride = verify_k - 1;
    rd.draft_col_offset = 0;
    CHECK_OK(onecat_spec_rejection_sample_topk(&rd, st));
    std::vector<int32_t> ac, at;
    CHECK_TRUE(d_ac.download(ac, st) && d_at.download(at, st), "dl greedy rej");
    CHECK_TRUE(ac[0] == 1 && at[0] == 100 && at[1] == -1,
               "greedy rej seq 0 exact");
    CHECK_TRUE(ac[1] == 4 && at[6] == 1100 && at[7] == 2200 && at[8] == 3300 &&
                   at[9] == 150 && at[10] == -1,
               "greedy rej seq 1 exact");
    CHECK_TRUE(ac[2] == 6 && at[12] == 50 && at[13] == 1070 && at[14] == 2090 &&
                   at[15] == 3110 && at[16] == 4000 && at[17] == 777,
               "greedy rej seq 2 exact");

    // Part 2: Unbiased Pearson Chi-Squared test at temp=0.8, top_p=0.9 (N=4000)
    const int32_t N = 4000, vk = 2, n_toks = 12;
    const float temp = 0.8f, top_p = 0.9f;
    const int32_t tok_ids[n_toks] = {10,  1050, 2060, 3070, 25,   1080,
                                     2100, 3150, 40,   1120, 2200, 3300};
    const float tok_logits[n_toks] = {2.4f, 2.1f, 1.8f, 1.5f, 1.2f, 0.9f,
                                      0.6f, 0.3f, 0.0f, -0.5f, -1.5f, -3.0f};
    // Analytical filtered target distribution at temp=0.8, top_p=0.9
    double full_probs[n_toks], filt_probs[n_toks];
    double max_l = tok_logits[0], z = 0.0;
    for (int i = 0; i < n_toks; ++i)
      z += std::exp((tok_logits[i] - max_l) / temp);
    const double global_lse = max_l / temp + std::log(z);
    double cum = 0.0, keep_sum = 0.0;
    int kept_n = 0;
    for (int i = 0; i < n_toks; ++i) {
      full_probs[i] = std::exp(tok_logits[i] / temp - global_lse);
      const bool keep = (i == 0) || (cum < top_p);
      cum += full_probs[i];
      filt_probs[i] = keep ? full_probs[i] : 0.0;
      keep_sum += filt_probs[i];
      if (keep) kept_n = i + 1;
    }
    for (int i = 0; i < n_toks; ++i) filt_probs[i] /= keep_sum;

    // Pack identical TP=1 Top-K row for all N*2 rows (tests pure rejection math
    // over 4,000 independent Philox draws with draft = tok_ids[2]).
    const int32_t draft_idx = 2, draft_tok = tok_ids[draft_idx];
    std::vector<uint32_t> h_pack(static_cast<size_t>(N) * vk * pack_stride, 0u);
    auto f2u = [](float v) {
      uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      return u;
    };
    for (int32_t r = 0; r < N * vk; ++r) {
      uint32_t* p = &h_pack[static_cast<size_t>(r) * pack_stride];
      for (int32_t i = 0; i < k; ++i) {
        if (i < n_toks) {
          p[i] = f2u(tok_logits[i]);
          p[k + i] = static_cast<uint32_t>(tok_ids[i]);
        } else {
          p[i] = f2u(-INFINITY);
          p[k + i] = static_cast<uint32_t>(-1);
        }
      }
      p[2 * k] = f2u(static_cast<float>(global_lse));
      p[2 * k + 1] = f2u(tok_logits[draft_idx]);
    }
    std::vector<int32_t> h_dr(N, draft_tok);
    std::vector<float> h_ts(N, temp), h_ps(N, top_p);
    DevBuf<uint32_t> d_pk(sess, h_pack.size());
    DevBuf<int32_t> d_dr2(sess, N), d_ac2(sess, N), d_at2(sess, N * vk);
    DevBuf<float> d_t2(sess, N), d_p2(sess, N), d_lp2(sess, N * vk);
    CHECK_TRUE(d_pk.upload(h_pack, st) && d_dr2.upload(h_dr, st) &&
                   d_t2.upload(h_ts, st) && d_p2.upload(h_ps, st),
               "ul chi2 rejection inputs");
    OnecatSpecRejectionTopkDesc chi_rd{};
    chi_rd.gathered_packed = d_pk.ptr;
    chi_rd.draft_tokens = d_dr2.ptr;
    chi_rd.temperatures = d_t2.ptr;
    chi_rd.top_ps = d_p2.ptr;
    chi_rd.out_accepted_counts = d_ac2.ptr;
    chi_rd.out_accepted_tokens = d_at2.ptr;
    chi_rd.out_accepted_logprobs = d_lp2.ptr;
    chi_rd.seed = 2026ULL;
    chi_rd.step_offset = 99ULL;
    chi_rd.tp_size = 1;
    chi_rd.num_seqs = N;
    chi_rd.verify_k = vk;
    chi_rd.k = k;
    chi_rd.draft_row_stride = 1;
    chi_rd.draft_col_offset = 0;
    CHECK_OK(onecat_spec_rejection_sample_topk(&chi_rd, st));

    std::vector<int32_t> got_ac2, got_at2;
    std::vector<float> got_lp2;
    CHECK_TRUE(d_ac2.download(got_ac2, st) && d_at2.download(got_at2, st) &&
                   d_lp2.download(got_lp2, st),
               "dl chi2 outputs");
    std::vector<int32_t> obs(n_toks, 0);
    int32_t acc_two = 0;
    for (int32_t s = 0; s < N; ++s) {
      if (got_ac2[s] == 2) ++acc_two;
      const int32_t tok = got_at2[s * vk];
      int idx = -1;
      for (int i = 0; i < n_toks; ++i) {
        if (tok_ids[i] == tok) idx = i;
      }
      CHECK_TRUE(idx >= 0 && idx < kept_n,
                 "spec rejection emitted strictly in-nucleus token");
      ++obs[idx];
      const double ref_lp = tok_logits[idx] / temp - global_lse;
      CHECK_TRUE(std::fabs(static_cast<double>(got_lp2[s * vk]) - ref_lp) < 1e-4,
                 "spec rejection accepted logprob exact < 1e-4");
    }
    double chi2 = 0.0;
    for (int i = 0; i < kept_n; ++i) {
      const double expected_c = N * filt_probs[i];
      const double diff = obs[i] - expected_c;
      chi2 += (diff * diff) / expected_c;
    }
    const double emp_acc = static_cast<double>(acc_two) / N;
    std::printf(
        "       Spec rejection chi2=%.2f (df=%d, kept=%d, emp_acc=%.4f vs "
        "p_draft=%.4f)\n",
        chi2, kept_n - 1, kept_n, emp_acc, filt_probs[draft_idx]);
    CHECK_TRUE(chi2 < 35.0, "spec rejection unbiased chi2 < 35.0");
    CHECK_TRUE(std::fabs(emp_acc - filt_probs[draft_idx]) < 0.03,
               "spec rejection accept rate matches p_draft");

    // Part 3: host-proposed (point-mass) drafts at the widest round, verify_k = 16, with top_k and
    // per-sequence seeds. Every emitted token, accepted, resampled or bonus, must follow the
    // filtered target; a draft outside the kept set is never accepted and biases nothing.
    const int32_t wn = 6000, wk = 16, wtoks = 8, wkeep = 5;
    const float wlog[wtoks] = {6.0f, 4.0f, 3.5f, 3.0f, 2.5f, 2.0f, 1.0f, 0.0f};
    double wz = 0.0, wkept = 0.0, wprob[wkeep];
    for (int i = 0; i < wtoks; ++i) wz += std::exp(wlog[i] - wlog[0]);
    for (int i = 0; i < wkeep; ++i) wkept += std::exp(wlog[i] - wlog[0]);
    for (int i = 0; i < wkeep; ++i)
      wprob[i] = std::exp(wlog[i] - wlog[0]) / wkept;
    std::vector<uint32_t> w_pack(static_cast<size_t>(wn) * wk * pack_stride);
    for (int32_t r = 0; r < wn * wk; ++r) {
      uint32_t* p = &w_pack[static_cast<size_t>(r) * pack_stride];
      for (int32_t i = 0; i < k; ++i) {
        p[i] = f2u(i < wtoks ? wlog[i] : -INFINITY);
        p[k + i] = static_cast<uint32_t>(i < wtoks ? tok_ids[i] : -1);
      }
      p[2 * k] = f2u(static_cast<float>(wlog[0] + std::log(wz)));
      p[2 * k + 1] = f2u(-INFINITY);
    }
    std::vector<float> w_t(wn, 1.0f), w_p(wn, 1.0f);
    std::vector<int32_t> w_k(wn, wkeep);
    std::vector<uint64_t> w_s(wn);
    for (int32_t i = 0; i < wn; ++i) w_s[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
    DevBuf<uint32_t> d_wpk(sess, w_pack.size());
    DevBuf<float> d_wt(sess, wn), d_wp(sess, wn);
    DevBuf<int32_t> d_wtk(sess, wn), d_wdr(sess, wn * (wk - 1)), d_wac(sess, wn),
        d_wat(sess, wn * wk);
    DevBuf<uint64_t> d_ws(sess, wn);
    CHECK_TRUE(d_wpk.upload(w_pack, st) && d_wt.upload(w_t, st) &&
                   d_wp.upload(w_p, st) && d_wtk.upload(w_k, st) &&
                   d_ws.upload(w_s, st),
               "ul wide rejection inputs");
    for (const int32_t wdraft : {0, wkeep}) {  // likely token, then one outside top_k
      std::vector<int32_t> w_dr(static_cast<size_t>(wn) * (wk - 1),
                                tok_ids[wdraft]);
      CHECK_TRUE(d_wdr.upload(w_dr, st), "ul wide drafts");
      OnecatSpecRejectionTopkDesc wrd{};
      wrd.gathered_packed = d_wpk.ptr;
      wrd.draft_tokens = d_wdr.ptr;
      wrd.temperatures = d_wt.ptr;
      wrd.top_ps = d_wp.ptr;
      wrd.top_ks = d_wtk.ptr;
      wrd.out_accepted_counts = d_wac.ptr;
      wrd.out_accepted_tokens = d_wat.ptr;
      wrd.tp_size = 1;
      wrd.num_seqs = wn;
      wrd.verify_k = wk;
      wrd.k = k;
      wrd.draft_row_stride = wk - 1;
      wrd.seeds = d_ws.ptr;
      CHECK_OK(onecat_spec_rejection_sample_topk(&wrd, st));
      std::vector<int32_t> wac, wat;
      CHECK_TRUE(d_wac.download(wac, st) && d_wat.download(wat, st),
                 "dl wide rejection outputs");
      std::vector<int64_t> seen(wkeep, 0);
      int64_t emitted = 0, full = 0;
      for (int32_t q = 0; q < wn; ++q) {
        CHECK_TRUE(wac[q] >= 1 && wac[q] <= wk, "wide accepted count in range");
        full += wac[q] == wk;
        for (int32_t j = 0; j < wac[q]; ++j, ++emitted) {
          int idx = -1;
          for (int i = 0; i < wkeep; ++i)
            if (tok_ids[i] == wat[q * wk + j]) idx = i;
          CHECK_TRUE(idx >= 0, "wide round emitted a token outside top_k");
          ++seen[idx];
        }
      }
      double wchi = 0.0;
      for (int i = 0; i < wkeep; ++i) {
        const double want = emitted * wprob[i];
        wchi += (seen[i] - want) * (seen[i] - want) / want;
      }
      std::printf("       Wide point-mass drafts: draft=%d emitted=%lld full=%lld "
                  "chi2=%.2f (df=%d)\n",
                  wdraft, static_cast<long long>(emitted),
                  static_cast<long long>(full), wchi, wkeep - 1);
      CHECK_TRUE(wchi < 25.0, "wide point-mass drafts keep the target distribution");
      const double p_full = wdraft == 0 ? std::pow(wprob[0], wk - 1) : 0.0;
      CHECK_TRUE(std::fabs(static_cast<double>(full) / wn - p_full) < 0.015,
                 "wide rounds are fully accepted as often as the target allows");
    }
  }

  std::printf(
      "       Penalties/bitmask + TP4 Top64/LSE + spec rejection PASSED!\n");
  return true;
}

bool test_decode_ring_advance(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_decode_ring_advance (multi-block boundary wrap-around + "
      "in-place alias)\n");

  constexpr int32_t kBatch = 4;
  constexpr int32_t kMaxBlocks = 4;
  constexpr int32_t kBlockSize = 16;

  // seq 0: pos 15 -> 16 (block 0 -> block 1: phys 7 -> phys 3, slot 48)
  // seq 1: pos 31 -> 32 (block 1 -> block 2: phys 9 -> phys 12, slot 192)
  // seq 2: pos  5 ->  6 (stays in block 0: phys 2, slot 38)
  // seq 3: pos 47 -> 48 (block 2 -> block 3: phys 14 -> phys 5, slot 80)
  const std::vector<int32_t> h_sampled = {101, 202, 303, 404};
  const std::vector<int32_t> h_pos = {15, 31, 5, 47};
  const std::vector<int32_t> h_seq_lens = {16, 32, 6, 48};
  const std::vector<int32_t> h_bt = {
      7,  3,  11, 15,  // seq 0
      4,  9,  12, 13,  // seq 1
      2,  6,  8,  10,  // seq 2
      1,  0,  14, 5,   // seq 3
  };

  DevBuf<int32_t> d_sampled(sess, kBatch);
  DevBuf<int32_t> d_pos(sess, kBatch);
  DevBuf<int32_t> d_sl(sess, kBatch);
  DevBuf<int32_t> d_bt(sess, kBatch * kMaxBlocks);
  DevBuf<int32_t> d_out_tok(sess, kBatch);
  DevBuf<int32_t> d_out_pos(sess, kBatch);
  DevBuf<int32_t> d_out_sl(sess, kBatch);
  DevBuf<int32_t> d_out_slot(sess, kBatch);

  CHECK_TRUE(d_sampled.upload(h_sampled, st) && d_pos.upload(h_pos, st) &&
                 d_sl.upload(h_seq_lens, st) && d_bt.upload(h_bt, st),
             "upload decode_ring_advance inputs");

  OnecatDecodeRingAdvanceDesc desc{};
  desc.d_sampled_tokens = d_sampled.ptr;
  desc.d_positions = d_pos.ptr;
  desc.d_seq_lens = d_sl.ptr;
  desc.block_table = d_bt.ptr;
  desc.d_next_token_ids = d_out_tok.ptr;
  desc.d_next_positions = d_out_pos.ptr;
  desc.d_next_seq_lens = d_out_sl.ptr;
  desc.d_next_slot_mapping = d_out_slot.ptr;
  desc.batch_size = kBatch;
  desc.max_blocks_per_seq = kMaxBlocks;
  desc.block_size = kBlockSize;

  CHECK_OK(onecat_spec_advance_decode_ring(&desc, st));

  std::vector<int32_t> got_tok, got_pos, got_sl, got_slot;
  CHECK_TRUE(d_out_tok.download(got_tok, st) &&
                 d_out_pos.download(got_pos, st) &&
                 d_out_sl.download(got_sl, st) &&
                 d_out_slot.download(got_slot, st),
             "download decode_ring_advance outputs");

  const std::vector<int32_t> exp_pos = {16, 32, 6, 48};
  const std::vector<int32_t> exp_sl = {17, 33, 7, 49};
  const std::vector<int32_t> exp_slot = {3 * 16 + 0, 12 * 16 + 0, 2 * 16 + 6,
                                         5 * 16 + 0};
  for (int32_t i = 0; i < kBatch; ++i) {
    CHECK_TRUE(got_tok[i] == h_sampled[i], "next_token_ids exact");
    CHECK_TRUE(got_pos[i] == exp_pos[i], "next_positions exact");
    CHECK_TRUE(got_sl[i] == exp_sl[i], "next_seq_lens exact");
    CHECK_TRUE(got_slot[i] == exp_slot[i],
               "next_slot_mapping multi-block boundary exact");
  }

  // Verify safe in-place aliasing (d_positions == d_next_positions, etc.) for
  // a second advance: pos 16 -> 17 (block 1 offset 1: 3 * 16 + 1 = 49).
  const std::vector<int32_t> h_sampled2 = {505, 606, 707, 808};
  CHECK_TRUE(d_sampled.upload(h_sampled2, st), "upload step 2 sampled tokens");
  OnecatDecodeRingAdvanceDesc inplace{};
  inplace.d_sampled_tokens = d_sampled.ptr;
  inplace.d_positions = d_out_pos.ptr;
  inplace.d_seq_lens = d_out_sl.ptr;
  inplace.block_table = d_bt.ptr;
  inplace.d_next_token_ids = d_out_tok.ptr;
  inplace.d_next_positions = d_out_pos.ptr;
  inplace.d_next_seq_lens = d_out_sl.ptr;
  inplace.d_next_slot_mapping = d_out_slot.ptr;
  inplace.batch_size = kBatch;
  inplace.max_blocks_per_seq = kMaxBlocks;
  inplace.block_size = kBlockSize;

  CHECK_OK(onecat_spec_advance_decode_ring(&inplace, st));
  CHECK_TRUE(d_out_tok.download(got_tok, st) &&
                 d_out_pos.download(got_pos, st) &&
                 d_out_sl.download(got_sl, st) &&
                 d_out_slot.download(got_slot, st),
             "download in-place decode_ring_advance outputs");
  const std::vector<int32_t> exp_slot2 = {3 * 16 + 1, 12 * 16 + 1, 2 * 16 + 7,
                                          5 * 16 + 1};
  for (int32_t i = 0; i < kBatch; ++i) {
    CHECK_TRUE(got_tok[i] == h_sampled2[i], "in-place next_token_ids exact");
    CHECK_TRUE(got_pos[i] == exp_pos[i] + 1, "in-place next_positions exact");
    CHECK_TRUE(got_sl[i] == exp_sl[i] + 1, "in-place next_seq_lens exact");
    CHECK_TRUE(got_slot[i] == exp_slot2[i], "in-place next_slot_mapping exact");
  }

  // Verify optional NULL d_next_slot_mapping (MLA models without slot_mapping).
  inplace.block_table = nullptr;
  inplace.d_next_slot_mapping = nullptr;
  CHECK_OK(onecat_spec_advance_decode_ring(&inplace, st));
  CHECK_TRUE(d_out_pos.download(got_pos, st), "download null-slot positions");
  CHECK_TRUE(got_pos[0] == 18 && got_pos[3] == 50,
             "null-slot advance increments positions cleanly");

  // Regression [P0-07] + C=16 concurrent sequences: multimodal mRoPE decode
  // where d_positions[seq] != d_seq_lens[seq] - 1 (mrope_position_delta != 0).
  // Physical KV slot MUST be computed from kv_pos = d_seq_lens[seq], NOT
  // next_pos = d_positions[seq] + 1, so prompt/image KV slots are never
  // overwritten.
  {
    constexpr int32_t kMmBatch = 16;
    constexpr int32_t kMmMaxBlocks = 8;
    std::vector<int32_t> mm_tok(kMmBatch), mm_pos(kMmBatch), mm_sl(kMmBatch);
    std::vector<int32_t> mm_bt(kMmBatch * kMmMaxBlocks);
    for (int32_t s = 0; s < kMmBatch; ++s) {
      mm_tok[s] = 1000 + s;
      // Compressed RoPE position (delta = -32..-47 relative to seq_len - 1)
      mm_pos[s] = 10 + s;
      mm_sl[s] = 48 + s * 3;  // logical_blk in [3..5], distinct from pos/16
      for (int32_t b = 0; b < kMmMaxBlocks; ++b) {
        mm_bt[s * kMmMaxBlocks + b] = s * 13 + b * 7 + 5;
      }
    }
    DevBuf<int32_t> d_mt(sess, kMmBatch), d_mp(sess, kMmBatch),
        d_msl(sess, kMmBatch), d_mbt(sess, kMmBatch * kMmMaxBlocks),
        d_mo_tok(sess, kMmBatch), d_mo_pos(sess, kMmBatch),
        d_mo_sl(sess, kMmBatch), d_mo_slot(sess, kMmBatch);
    CHECK_TRUE(d_mt.upload(mm_tok, st) && d_mp.upload(mm_pos, st) &&
                   d_msl.upload(mm_sl, st) && d_mbt.upload(mm_bt, st),
               "upload mRoPE decode_ring_advance inputs");
    OnecatDecodeRingAdvanceDesc mdesc{};
    mdesc.d_sampled_tokens = d_mt.ptr;
    mdesc.d_positions = d_mp.ptr;
    mdesc.d_seq_lens = d_msl.ptr;
    mdesc.block_table = d_mbt.ptr;
    mdesc.d_next_token_ids = d_mo_tok.ptr;
    mdesc.d_next_positions = d_mo_pos.ptr;
    mdesc.d_next_seq_lens = d_mo_sl.ptr;
    mdesc.d_next_slot_mapping = d_mo_slot.ptr;
    mdesc.batch_size = kMmBatch;
    mdesc.max_blocks_per_seq = kMmMaxBlocks;
    mdesc.block_size = kBlockSize;
    CHECK_OK(onecat_spec_advance_decode_ring(&mdesc, st));

    std::vector<int32_t> g_tok, g_pos, g_sl, g_slot;
    CHECK_TRUE(d_mo_tok.download(g_tok, st) && d_mo_pos.download(g_pos, st) &&
                   d_mo_sl.download(g_sl, st) && d_mo_slot.download(g_slot, st),
               "download mRoPE decode_ring_advance outputs");
    for (int32_t s = 0; s < kMmBatch; ++s) {
      const int32_t kv_pos = mm_sl[s];
      const int32_t l_blk = kv_pos / kBlockSize;
      const int32_t b_off = kv_pos - l_blk * kBlockSize;
      const int32_t exp_kv_slot =
          mm_bt[s * kMmMaxBlocks + l_blk] * kBlockSize + b_off;
      CHECK_TRUE(g_tok[s] == mm_tok[s], "mRoPE C=16 next_token exact");
      CHECK_TRUE(g_pos[s] == mm_pos[s] + 1, "mRoPE C=16 next_pos exact");
      CHECK_TRUE(g_sl[s] == mm_sl[s] + 1, "mRoPE C=16 next_seq_len exact");
      CHECK_TRUE(g_slot[s] == exp_kv_slot,
                 "mRoPE C=16 slot uses kv_pos=seq_len, not next_pos");
    }
  }

  std::printf(
      "       Decode ring advance (boundary + in-place + mRoPE C=16) PASSED!\n");
  return true;
}

bool test_qsa_batched_b1_to_16_and_dflash_g4(OnecatSession sess,
                                             OnecatStream st) {
  std::printf(
      "[TEST] QSA Batched B=1..16 (Persistent Scorer + Multi-CTA SMEM TopK + "
      "Union Sparse Decode) & DFlash2 G=4 >16K...\n");
  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

  // 1. Batched QSA B=1, 4, 16 (k1=8, up to 128 tokens) with max_pages=4097!
  //    Validates BOTH the 1-pass reg-cached path (seq_len_cb <= 1024) AND the
  //    multi-CTA 8KiB SMEM packed-u16 512-bin histogram (> 4096 cap fix!).
  constexpr int32_t kK1 = 8;
  constexpr int32_t kIdxHeads = 4;
  constexpr int32_t kIdxDim = 128;
  constexpr int32_t kPageSizeIdx = 4;
  constexpr int32_t kBlockSize = 16;
  constexpr int32_t kHQ = 4;
  constexpr int32_t kHKV = 1;
  constexpr int32_t kD = 256;
  constexpr int32_t kTopkPages = 16;
  constexpr int32_t kMaxPages = 4097;
  constexpr int32_t kPhysBlocks = 128;

  // Allocate shared physical KV & indexer caches (blocks indexed modulo kPhysBlocks)
  std::vector<half> h_k_idx(
      static_cast<size_t>(kPhysBlocks) * kPageSizeIdx * kIdxDim);
  std::vector<half> h_k_cache(
      static_cast<size_t>(kPhysBlocks) * kBlockSize * kHKV * kD);
  std::vector<half> h_v_cache(
      static_cast<size_t>(kPhysBlocks) * kBlockSize * kHKV * kD);
  for (auto& v : h_k_idx) v = __float2half_rn(dist(rng));
  for (auto& v : h_k_cache) v = __float2half_rn(dist(rng));
  for (auto& v : h_v_cache) v = __float2half_rn(dist(rng));
  DevBuf<half> d_k_idx(sess, h_k_idx.size()), d_kc(sess, h_k_cache.size()),
      d_vc(sess, h_v_cache.size());
  CHECK_TRUE(d_k_idx.upload(h_k_idx, st) && d_kc.upload(h_k_cache, st) &&
                 d_vc.upload(h_v_cache, st),
             "upload QSA caches");

  DevBuf<uint8_t> d_ws(sess, 32u * 1024u * 1024u);

  const int32_t batches[] = {1, 4, 16};
  for (int32_t B : batches) {
    const int32_t T = B * kK1;
    std::vector<half> h_q_idx(static_cast<size_t>(T) * kIdxHeads * kIdxDim);
    std::vector<half> h_q(static_cast<size_t>(T) * kHQ * kD);
    for (auto& v : h_q_idx) v = __float2half_rn(dist(rng));
    for (auto& v : h_q) v = __float2half_rn(dist(rng));

    std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages, 0);
    std::vector<int32_t> h_sl_cb(B), h_sl(B), h_t2s(T), h_qpos(T);
    for (int32_t b = 0; b < B; ++b) {
      // Mix short (<=1024 pages, 1-pass reg path) and long (>1024 pages, multi-CTA path)
      const int32_t n_pages = (b == 0) ? 1400 : (300 + b * 24);
      h_sl_cb[b] = n_pages * kPageSizeIdx;
      h_sl[b] = n_pages * kBlockSize;
      for (int32_t p = 0; p < kMaxPages; ++p) {
        h_bt[static_cast<size_t>(b) * kMaxPages + p] =
            (b * 17 + p * 13 + 3) % kPhysBlocks;
      }
      for (int32_t r = 0; r < kK1; ++r) {
        h_t2s[b * kK1 + r] = b;
        h_qpos[b * kK1 + r] = h_sl[b] - kK1 + r;
      }
    }

    const int32_t total_cols = kMaxPages * kPageSizeIdx;
    DevBuf<half> d_q_idx(sess, h_q_idx.size()), d_q(sess, h_q.size()),
        d_out(sess, static_cast<size_t>(T) * kHQ * kD);
    DevBuf<float> d_scores(sess, static_cast<size_t>(T) * total_cols);
    DevBuf<int32_t> d_bt(sess, h_bt.size()), d_sl_cb(sess, B), d_sl(sess, B),
        d_t2s(sess, T), d_qpos(sess, T),
        d_topk(sess, static_cast<size_t>(T) * kTopkPages);
    CHECK_TRUE(d_q_idx.upload(h_q_idx, st) && d_q.upload(h_q, st) &&
                   d_bt.upload(h_bt, st) && d_sl_cb.upload(h_sl_cb, st) &&
                   d_sl.upload(h_sl, st) && d_t2s.upload(h_t2s, st) &&
                   d_qpos.upload(h_qpos, st),
               "upload batched QSA inputs");

    OnecatQsaScorerDesc sc{};
    sc.q_idx = d_q_idx.ptr;
    sc.k_idx_cache = d_k_idx.ptr;
    sc.block_table = d_bt.ptr;
    sc.token_to_seq = d_t2s.ptr;
    sc.seq_lens = d_sl_cb.ptr;
    sc.out_scores = d_scores.ptr;
    sc.out_topk_indices = nullptr;
    sc.num_rows = T;
    sc.idx_heads = kIdxHeads;
    sc.idx_dim = kIdxDim;
    sc.page_size = kPageSizeIdx;
    sc.max_pages = kMaxPages;
    sc.topk = 0;
    CHECK_OK(onecat_qsa_index_score(sess, &sc, st));

    OnecatQsaTopkPagesDesc tk{};
    tk.scores = d_scores.ptr;
    tk.token_to_seq = d_t2s.ptr;
    tk.query_positions = d_qpos.ptr;
    tk.seq_lens = d_sl.ptr;
    tk.out_topk_pages = d_topk.ptr;
    tk.num_seqs = B;
    tk.num_tokens = T;
    tk.max_pages = kMaxPages;
    tk.page_size_idx = kPageSizeIdx;
    tk.block_size = kBlockSize;
    tk.topk_num_pages = kTopkPages;
    tk.min_sparse_kv_len = 0;
    CHECK_OK(onecat_attn_qsa_scores_to_topk_pages(&tk, st));

    OnecatQsaSparseAttnDesc sa{};
    sa.q = d_q.ptr;
    sa.k_cache = d_kc.ptr;
    sa.v_cache = d_vc.ptr;
    sa.k_scales = nullptr;
    sa.v_scales = nullptr;
    sa.block_table = d_bt.ptr;
    sa.topk_pages = d_topk.ptr;
    sa.token_to_seq = d_t2s.ptr;
    sa.seq_lens = d_sl.ptr;
    sa.query_positions = d_qpos.ptr;
    sa.output = d_out.ptr;
    sa.workspace = d_ws.ptr;
    sa.workspace_bytes = d_ws.count;
    sa.num_seqs = B;
    sa.num_tokens = T;
    sa.topk_num_pages = kTopkPages;
    sa.max_blocks_per_seq = kMaxPages;
    sa.num_q_heads = kHQ;
    sa.num_kv_heads = kHKV;
    sa.head_dim = kD;
    sa.block_size = kBlockSize;
    sa.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    sa.kv_codec = ONECAT_KV_FP16;
    CHECK_OK(onecat_qsa_sparse_decode_gated(sess, &sa, nullptr, 0, st));

    std::vector<float> got_scores;
    std::vector<int32_t> got_topk;
    std::vector<half> got_out;
    CHECK_TRUE(d_scores.download(got_scores, st) &&
                   d_topk.download(got_topk, st) &&
                   d_out.download(got_out, st),
               "download batched QSA outputs");

    // Verify scorer on sampled rows (first, mid, last token)
    const int32_t check_toks[3] = {0, T / 2, T - 1};
    for (int32_t t : check_toks) {
      const int32_t b = h_t2s[t];
      const int32_t n_cb = h_sl_cb[b];
      const int32_t np = (n_cb + kPageSizeIdx - 1) / kPageSizeIdx;
      const size_t row_off = static_cast<size_t>(t) * total_cols;
      std::vector<double> ref_sc(n_cb, 0.0), got_sc(n_cb, 0.0);
      std::vector<float> page_max(np, -std::numeric_limits<float>::infinity());
      for (int32_t p = 0; p < np; ++p) {
        const int32_t blk = h_bt[static_cast<size_t>(b) * kMaxPages + p];
        for (int32_t off = 0; off < kPageSizeIdx; ++off) {
          const int32_t col = p * kPageSizeIdx + off;
          if (col >= n_cb) break;
          double sum_h = 0.0;
          for (int32_t h = 0; h < kIdxHeads; ++h) {
            double dot = 0.0;
            for (int32_t d = 0; d < kIdxDim; ++d) {
              dot += static_cast<double>(__half2float(
                         h_q_idx[(static_cast<size_t>(t) * kIdxHeads + h) *
                                     kIdxDim +
                                 d])) *
                     static_cast<double>(__half2float(
                         h_k_idx[(static_cast<size_t>(blk) * kPageSizeIdx +
                                  off) *
                                     kIdxDim +
                                 d]));
            }
            if (dot > 0.0) sum_h += dot;
          }
          ref_sc[col] = sum_h;
          got_sc[col] = static_cast<double>(got_scores[row_off + col]);
          page_max[p] = std::max(page_max[p], got_scores[row_off + col]);
        }
      }
      const double cos_sc = cosine_similarity(ref_sc, got_sc);
      CHECK_TRUE(cos_sc > 0.9999, "batched QSA persistent scorer cos > 0.9999");

      // Verify top-K page validity & exact threshold parity (forced_last pinned to +INF)
      const int32_t forced_last = h_qpos[t] / kBlockSize;
      std::vector<float> sorted_sc;
      sorted_sc.reserve(np);
      for (int32_t p = 0; p < np; ++p) {
        if (p != forced_last) {
          sorted_sc.push_back(page_max[p]);
        }
      }
      std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
      const float kth_val = sorted_sc[kTopkPages - 2];
      std::vector<int32_t> pages(
          got_topk.begin() + static_cast<size_t>(t) * kTopkPages,
          got_topk.begin() + static_cast<size_t>(t + 1) * kTopkPages);
      bool saw_last = false;
      for (int32_t p : pages) {
        CHECK_TRUE(p >= 0 && p < np, "batched QSA topk page in range");
        if (p == forced_last) {
          saw_last = true;
        } else {
          CHECK_TRUE(page_max[p] >= kth_val - 1e-6f,
                     "batched QSA topk score >= kth");
        }
      }
      CHECK_TRUE(saw_last, "batched QSA topk includes forced last page");
      // Verify sparse attention output against exact CPU FP64 causal reference!
      const int32_t valid_len = std::min(h_sl[b], h_qpos[t] + 1);
      const float sm_scale = sa.softmax_scale;
      std::vector<double> ref_o(kHQ * kD, 0.0), got_o(kHQ * kD, 0.0);
      for (int32_t qh = 0; qh < kHQ; ++qh) {
        std::vector<double> logits;
        std::vector<std::pair<int32_t, int32_t>> kv_locs;
        for (int32_t p : pages) {
          if (p < 0) continue;
          const int32_t blk = h_bt[static_cast<size_t>(b) * kMaxPages + p];
          const int32_t tok0 = p * kBlockSize;
          for (int32_t o = 0; o < kBlockSize; ++o) {
            if (tok0 + o >= valid_len) break;
            double dot = 0.0;
            for (int32_t d = 0; d < kD; ++d) {
              dot += static_cast<double>(__half2float(
                         h_q[(static_cast<size_t>(t) * kHQ + qh) * kD + d])) *
                     static_cast<double>(__half2float(
                         h_k_cache[(static_cast<size_t>(blk) * kBlockSize + o) *
                                       kD +
                                   d]));
            }
            logits.push_back(dot * sm_scale);
            kv_locs.push_back({blk, o});
          }
        }
        double mx = -1e30;
        for (double x : logits) mx = std::max(mx, x);
        double denom = 0.0;
        for (double& x : logits) {
          x = std::exp(x - mx);
          denom += x;
        }
        for (int32_t d = 0; d < kD; ++d) {
          double acc = 0.0;
          for (size_t idx = 0; idx < logits.size(); ++idx) {
            const int32_t blk = kv_locs[idx].first;
            const int32_t o = kv_locs[idx].second;
            acc += (logits[idx] / denom) *
                   static_cast<double>(__half2float(
                       h_v_cache[(static_cast<size_t>(blk) * kBlockSize + o) *
                                     kD +
                                 d]));
          }
          ref_o[qh * kD + d] = acc;
          got_o[qh * kD + d] = static_cast<double>(__half2float(
              got_out[(static_cast<size_t>(t) * kHQ + qh) * kD + d]));
        }
      }
      const double cos_o = cosine_similarity(ref_o, got_o);
      CHECK_TRUE(cos_o > 0.9999, "batched QSA sparse decode cos > 0.9999");
    }
  }

  // 1b. TP=1/TP=2 GQA=8 QSA dense (H1 @ B=1, G4 @ B=4) + sparse (HQ=8/16, HKV=1/2) parity!
  for (int cfg_idx = 0; cfg_idx < 3; ++cfg_idx) {
    const int32_t gB = (cfg_idx == 2) ? 4 : 1;
    const int32_t gHQ = (cfg_idx == 1) ? 16 : 8;
    const int32_t gHKV = gHQ / 8;  // GQA=8 (TP=2: 8/1, TP=1: 16/2)
    const int32_t gK1 = 8;
    const int32_t gT = gB * gK1;
    constexpr int32_t gPhys = 64;
    constexpr int32_t gMaxBlk = 32;
    constexpr int32_t gTopk = 16;
    std::vector<half> h_q(static_cast<size_t>(gT) * gHQ * kD);
    std::vector<half> h_kc(static_cast<size_t>(gPhys) * kBlockSize * gHKV * kD);
    std::vector<half> h_vc(static_cast<size_t>(gPhys) * kBlockSize * gHKV * kD);
    for (auto& v : h_q) v = __float2half_rn(dist(rng));
    for (auto& v : h_kc) v = __float2half_rn(dist(rng));
    for (auto& v : h_vc) v = __float2half_rn(dist(rng));
    std::vector<int32_t> h_bt(static_cast<size_t>(gB) * gMaxBlk, 0);
    std::vector<int32_t> h_sl(gB, 0);
    std::vector<int32_t> h_t2s(gT, 0), h_qpos(gT, 0);
    std::vector<int32_t> h_topk(static_cast<size_t>(gT) * gTopk, -1);
    for (int32_t b = 0; b < gB; ++b) {
      h_sl[b] = 180 + b * 24;
      for (int32_t p = 0; p < gMaxBlk; ++p) {
        h_bt[static_cast<size_t>(b) * gMaxBlk + p] = (b * 13 + p * 5 + 1) % gPhys;
      }
      const int32_t np = (h_sl[b] + kBlockSize - 1) / kBlockSize;
      for (int32_t j = 0; j < gK1; ++j) {
        const int32_t t = b * gK1 + j;
        h_t2s[t] = b;
        h_qpos[t] = h_sl[b] - gK1 + j;
        const int32_t lim = std::min(np, gTopk);
        for (int32_t i = 0; i < lim; ++i) {
          h_topk[static_cast<size_t>(t) * gTopk + i] = np - 1 - i;
        }
      }
    }
    DevBuf<half> d_gq(sess, h_q.size()), d_gkc(sess, h_kc.size()),
        d_gvc(sess, h_vc.size()), d_gdout(sess, h_q.size()),
        d_gsout(sess, h_q.size());
    DevBuf<int32_t> d_gbt(sess, h_bt.size()), d_gsl(sess, gB),
        d_gt2s(sess, gT), d_gqpos(sess, gT), d_gtopk(sess, h_topk.size());
    CHECK_TRUE(d_gq.upload(h_q, st) && d_gkc.upload(h_kc, st) &&
                   d_gvc.upload(h_vc, st) && d_gbt.upload(h_bt, st) &&
                   d_gsl.upload(h_sl, st) && d_gt2s.upload(h_t2s, st) &&
                   d_gqpos.upload(h_qpos, st) && d_gtopk.upload(h_topk, st),
               "upload GQA=8 QSA inputs");
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    OnecatQsaDenseDecodeDesc dd{};
    dd.q = d_gq.ptr;
    dd.k_cache = d_gkc.ptr;
    dd.v_cache = d_gvc.ptr;
    dd.block_table = d_gbt.ptr;
    dd.token_to_seq = d_gt2s.ptr;
    dd.seq_lens = d_gsl.ptr;
    dd.query_positions = d_gqpos.ptr;
    dd.q_gate = nullptr;
    dd.output = d_gdout.ptr;
    dd.workspace = d_ws.ptr;
    dd.workspace_bytes = d_ws.count;
    dd.num_seqs = gB;
    dd.num_tokens = gT;
    dd.max_blocks_per_seq = gMaxBlk;
    dd.num_q_heads = gHQ;
    dd.num_kv_heads = gHKV;
    dd.block_size = kBlockSize;
    dd.softmax_scale = sm_scale;
    dd.max_dense_kv_len = 2048;
    CHECK_OK(onecat_qsa_dense_decode_g4_m8_fp16(&dd, st));

    OnecatQsaSparseAttnDesc sd{};
    sd.q = d_gq.ptr;
    sd.k_cache = d_gkc.ptr;
    sd.v_cache = d_gvc.ptr;
    sd.block_table = d_gbt.ptr;
    sd.topk_pages = d_gtopk.ptr;
    sd.token_to_seq = d_gt2s.ptr;
    sd.seq_lens = d_gsl.ptr;
    sd.query_positions = d_gqpos.ptr;
    sd.output = d_gsout.ptr;
    sd.workspace = d_ws.ptr;
    sd.workspace_bytes = d_ws.count;
    sd.num_seqs = gB;
    sd.num_tokens = gT;
    sd.topk_num_pages = gTopk;
    sd.max_blocks_per_seq = gMaxBlk;
    sd.num_q_heads = gHQ;
    sd.num_kv_heads = gHKV;
    sd.head_dim = kD;
    sd.block_size = kBlockSize;
    sd.softmax_scale = sm_scale;
    sd.kv_codec = ONECAT_KV_FP16;
    CHECK_OK(onecat_qsa_sparse_decode_gated(sess, &sd, nullptr, 0, st));

    std::vector<half> got_d, got_s;
    CHECK_TRUE(d_gdout.download(got_d, st) && d_gsout.download(got_s, st),
               "download GQA=8 QSA outputs");
    for (int32_t t : {0, gT - 1}) {
      const int32_t b = h_t2s[t];
      const int32_t valid_len = std::min(h_sl[b], h_qpos[t] + 1);
      std::vector<double> ref_o(gHQ * kD, 0.0), gd_o(gHQ * kD, 0.0),
          gs_o(gHQ * kD, 0.0);
      for (int32_t qh = 0; qh < gHQ; ++qh) {
        const int32_t kvh = qh / 8;
        std::vector<double> logits(valid_len, 0.0);
        double mx = -1e30;
        for (int32_t pos = 0; pos < valid_len; ++pos) {
          const int32_t blk = h_bt[static_cast<size_t>(b) * gMaxBlk + (pos / kBlockSize)];
          const int32_t o = pos % kBlockSize;
          const size_t kv_base =
              ((static_cast<size_t>(blk) * kBlockSize + o) * gHKV + kvh) * kD;
          double dot = 0.0;
          for (int32_t d = 0; d < kD; ++d) {
            dot += static_cast<double>(__half2float(
                       h_q[(static_cast<size_t>(t) * gHQ + qh) * kD + d])) *
                   static_cast<double>(__half2float(h_kc[kv_base + d]));
          }
          logits[pos] = dot * sm_scale;
          mx = std::max(mx, logits[pos]);
        }
        double denom = 0.0;
        for (double& x : logits) {
          x = std::exp(x - mx);
          denom += x;
        }
        for (int32_t d = 0; d < kD; ++d) {
          double acc = 0.0;
          for (int32_t pos = 0; pos < valid_len; ++pos) {
            const int32_t blk = h_bt[static_cast<size_t>(b) * gMaxBlk + (pos / kBlockSize)];
            const int32_t o = pos % kBlockSize;
            const size_t kv_base =
                ((static_cast<size_t>(blk) * kBlockSize + o) * gHKV + kvh) * kD;
            acc += (logits[pos] / denom) *
                   static_cast<double>(__half2float(h_vc[kv_base + d]));
          }
          ref_o[qh * kD + d] = acc;
          gd_o[qh * kD + d] = static_cast<double>(
              __half2float(got_d[(static_cast<size_t>(t) * gHQ + qh) * kD + d]));
          gs_o[qh * kD + d] = static_cast<double>(
              __half2float(got_s[(static_cast<size_t>(t) * gHQ + qh) * kD + d]));
        }
      }
      CHECK_TRUE(cosine_similarity(ref_o, gd_o) > 0.9999,
                 "GQA=8 QSA dense decode cos > 0.9999");
      CHECK_TRUE(cosine_similarity(ref_o, gs_o) > 0.9999,
                 "GQA=8 QSA sparse decode cos > 0.9999");
    }
  }

  // 2. DFlash2 context paged GQA G=4 (>16K effective KV span) parity test!
  {
    constexpr int32_t kB = 2;
    constexpr int32_t kDFQ = 8;
    constexpr int32_t kDFKV = 2;
    constexpr int32_t kDfD = 128;
    constexpr int32_t kMaxBlk = 1025;  // 1025 * 16 = 16400 > 16384 -> triggers G=4!
    constexpr int32_t kPhysDf = 64;
    std::vector<half> h_q(kB * kK1 * kDFQ * kDfD);
    std::vector<half> h_kc(kPhysDf * kBlockSize * kDFKV * kDfD);
    std::vector<half> h_vc(kPhysDf * kBlockSize * kDFKV * kDfD);
    for (auto& v : h_q) v = __float2half_rn(dist(rng));
    for (auto& v : h_kc) v = __float2half_rn(dist(rng));
    for (auto& v : h_vc) v = __float2half_rn(dist(rng));
    std::vector<int32_t> h_bt(kB * kMaxBlk, 0);
    std::vector<int32_t> h_sl = {48, 72};
    for (int32_t b = 0; b < kB; ++b) {
      for (int32_t p = 0; p < kMaxBlk; ++p) {
        h_bt[b * kMaxBlk + p] = (b * 11 + p * 7 + 1) % kPhysDf;
      }
    }
    DevBuf<half> d_q(sess, h_q.size()), d_kc2(sess, h_kc.size()),
        d_vc2(sess, h_vc.size()), d_out(sess, h_q.size());
    DevBuf<int32_t> d_bt(sess, h_bt.size()), d_sl(sess, kB);
    CHECK_TRUE(d_q.upload(h_q, st) && d_kc2.upload(h_kc, st) &&
                   d_vc2.upload(h_vc, st) && d_bt.upload(h_bt, st) &&
                   d_sl.upload(h_sl, st),
               "upload DFlash2 G=4 inputs");
    OnecatSpecPagedGqaDesc gd{};
    gd.q = d_q.ptr;
    gd.k_cache = d_kc2.ptr;
    gd.v_cache = d_vc2.ptr;
    gd.block_table = d_bt.ptr;
    gd.seq_lens = d_sl.ptr;
    gd.output = d_out.ptr;
    gd.workspace = d_ws.ptr;
    gd.workspace_bytes = d_ws.count;
    gd.num_seqs = kB;
    gd.max_blocks_per_seq = kMaxBlk;
    gd.num_q_heads = kDFQ;
    gd.num_kv_heads = kDFKV;
    gd.block_size = kBlockSize;
    gd.sliding_window = 0;
    gd.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kDfD));
    gd.is_causal = true;
    CHECK_OK(onecat_spec_paged_gqa_fp16(&gd, st));
    std::vector<half> got_out;
    CHECK_TRUE(d_out.download(got_out, st), "download DFlash2 G=4 output");
    std::vector<double> ref_v(h_q.size(), 0.0), got_v(h_q.size(), 0.0);
    for (int32_t b = 0; b < kB; ++b) {
      const int32_t slen = h_sl[b];
      for (int32_t r = 0; r < kK1; ++r) {
        const int32_t causal_end = slen - kK1 + r + 1;
        for (int32_t qh = 0; qh < kDFQ; ++qh) {
          const int32_t kvh = qh / (kDFQ / kDFKV);
          std::vector<double> lg(causal_end, 0.0);
          double mx = -1e30;
          for (int32_t kv = 0; kv < causal_end; ++kv) {
            const int32_t blk = h_bt[b * kMaxBlk + kv / kBlockSize];
            const int32_t off = kv % kBlockSize;
            double dot = 0.0;
            for (int32_t d = 0; d < kDfD; ++d) {
              dot += static_cast<double>(__half2float(
                         h_q[((b * kK1 + r) * kDFQ + qh) * kDfD + d])) *
                     static_cast<double>(__half2float(
                         h_kc[((blk * kBlockSize + off) * kDFKV + kvh) * kDfD +
                              d]));
            }
            lg[kv] = dot * gd.softmax_scale;
            mx = std::max(mx, lg[kv]);
          }
          double den = 0.0;
          for (double& x : lg) {
            x = std::exp(x - mx);
            den += x;
          }
          for (int32_t d = 0; d < kDfD; ++d) {
            double acc = 0.0;
            for (int32_t kv = 0; kv < causal_end; ++kv) {
              const int32_t blk = h_bt[b * kMaxBlk + kv / kBlockSize];
              const int32_t off = kv % kBlockSize;
              acc += (lg[kv] / den) *
                     static_cast<double>(__half2float(
                         h_vc[((blk * kBlockSize + off) * kDFKV + kvh) * kDfD +
                              d]));
            }
            const size_t oi = ((b * kK1 + r) * kDFQ + qh) * kDfD + d;
            ref_v[oi] = acc;
            got_v[oi] = static_cast<double>(__half2float(got_out[oi]));
          }
        }
      }
    }
    const double cos_g4 = cosine_similarity(ref_v, got_v);
    CHECK_TRUE(cos_g4 > 0.9999, "DFlash2 G=4 >16K paged GQA cos > 0.9999");
  }

  std::printf(
      "       QSA Batched B=1,4,16 (max_pages=4097) + DFlash2 G=4 PASSED!\n");
  return true;
}

bool test_dcp_sharded_attention_and_lse_combine(OnecatSession sess,
                                                OnecatStream st) {
  std::printf("[TEST] DCP=2 sharded paged/sparse attention + LSE combine (short, 4K, 32K)...\n");
  std::mt19937 rng(7024);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  constexpr int32_t kDcp = 2;
  constexpr int32_t kKvH = 1;
  constexpr int32_t kD = 256;
  constexpr int32_t kBs = 16;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  // 1. Slot mapping test: even/odd virtual blocks + dummy + -1 skip.
  {
    const std::vector<int32_t> h_vslots = {0, 15, 16, 31, 32, 49, -1, 100 * kBs + 3};
    DevBuf<int32_t> d_vs(sess, h_vslots.size()), d_p0(sess, h_vslots.size()),
        d_p1(sess, h_vslots.size());
    CHECK_TRUE(d_vs.upload(h_vslots, st), "upload virtual slots");
    for (int32_t dr = 0; dr < kDcp; ++dr) {
      OnecatDcpSlotMapDesc sm{};
      sm.virtual_slots = d_vs.ptr;
      sm.phys_slots = (dr == 0) ? d_p0.ptr : d_p1.ptr;
      sm.num_tokens = static_cast<int32_t>(h_vslots.size());
      sm.block_size = kBs;
      sm.dcp_size = kDcp;
      sm.dcp_rank = dr;
      sm.virtual_dummy_block = 100;
      sm.phys_dummy_block = 50;
      CHECK_OK(onecat_attn_dcp_map_slots(&sm, st));
    }
    std::vector<int32_t> p0, p1;
    CHECK_TRUE(d_p0.download(p0, st) && d_p1.download(p1, st), "dl mapped slots");
    const std::vector<int32_t> exp0 = {0, 15, -1, -1, 16, -1, -1, 50 * kBs + 3};
    const std::vector<int32_t> exp1 = {-1, -1, 0, 15, -1, 17, -1, 50 * kBs + 3};
    CHECK_TRUE(p0 == exp0 && p1 == exp1, "DCP=2 slot mapping exact match");
  }

  // 2. End-to-end DCP=2 vs single-rank full paged attention at short (1 block -> 1 shard empty!),
  //    medium decode (4096 ctx), long decode (32768 ctx), multi-token verify (q_len=5),
  //    and causal prefill (q_len=48, ctx=96), with fused q_gate check!
  struct Case {
    const char* name;
    int32_t local_q;
    int32_t q_len;
    int32_t kv_len;
    bool use_gate;
    bool sparse;
  };
  const Case cases[] = {
      {"single_block_empty_peer", 4, 1, 7, false, false},
      {"verify_q5_ctx4096_gated", 4, 5, 4096, true, false},
      {"decode_q1_ctx32768_splitk", 4, 1, 32768, true, false},
      {"prefill_q48_ctx96", 4, 48, 96, false, false},
      {"sparse_q1_ctx4096", 4, 1, 4096, true, true},
      {"sparse_q4_ctx4096", 4, 4, 4096, true, true},
      {"sparse_q8_ctx4096_dflash7", 4, 8, 4096, true, true},
      {"sparse_q8_ctx256_short_dense", 4, 8, 256, true, true},
      {"flash_gqa12_prefill_q48_ctx96", 6, 48, 96, false, false},
      {"flash_gqa12_verify_q6_sparse", 6, 6, 4096, true, true},
      {"flash_gqa12_verify_q8_sparse", 6, 8, 4096, true, true},
      {"flash_gqa12_prefill_q64_sparse", 6, 64, 4096, true, true},
  };

  DevBuf<uint8_t> d_ws(sess, 64 * 1024 * 1024);

  for (const auto& tc : cases) {
    const int32_t kLocalQ = tc.local_q;
    const int32_t num_vblks = (tc.kv_len + kBs - 1) / kBs;
    const int32_t v_dummy = num_vblks;
    const int32_t p_dummy = (num_vblks + kDcp - 1) / kDcp;
    const int32_t phys_blks = p_dummy + 1;
    const int32_t total_q = kDcp * kLocalQ;

    // Build full virtual KV + sharded physical KVs (rank 0 = even, rank 1 = odd)
    std::vector<__half> h_q_full(tc.q_len * total_q * kD);
    std::vector<__half> h_q_dcp(kDcp * tc.q_len * kLocalQ * kD);
    std::vector<__half> h_gate_full(tc.q_len * total_q * kD);
    for (auto& x : h_q_full) x = __float2half_rn(dist(rng));
    for (auto& x : h_gate_full) x = __float2half_rn(dist(rng));
    for (int32_t t = 0; t < tc.q_len; ++t) {
      for (int32_t r = 0; r < kDcp; ++r) {
        for (int32_t h = 0; h < kLocalQ; ++h) {
          for (int32_t d = 0; d < kD; ++d) {
            h_q_dcp[((r * tc.q_len + t) * kLocalQ + h) * kD + d] =
                h_q_full[(t * total_q + r * kLocalQ + h) * kD + d];
          }
        }
      }
    }

    const size_t full_kv_elems = static_cast<size_t>(num_vblks + 1) * kBs * kKvH * kD;
    const size_t shard_kv_elems = static_cast<size_t>(phys_blks) * kBs * kKvH * kD;
    std::vector<__half> h_kf(full_kv_elems, __float2half_rn(0.0f));
    std::vector<__half> h_vf(full_kv_elems, __float2half_rn(0.0f));
    std::vector<__half> h_k0(shard_kv_elems, __float2half_rn(0.0f)),
        h_v0(shard_kv_elems, __float2half_rn(0.0f));
    std::vector<__half> h_k1(shard_kv_elems, __float2half_rn(0.0f)),
        h_v1(shard_kv_elems, __float2half_rn(0.0f));
    for (int32_t vb = 0; vb < num_vblks; ++vb) {
      const int32_t pb = vb / kDcp;
      auto& dst_k = (vb % kDcp == 0) ? h_k0 : h_k1;
      auto& dst_v = (vb % kDcp == 0) ? h_v0 : h_v1;
      for (int32_t o = 0; o < kBs; ++o) {
        for (int32_t d = 0; d < kD; ++d) {
          const __half kv = __float2half_rn(dist(rng));
          const __half vv = __float2half_rn(dist(rng));
          const size_t fidx = (static_cast<size_t>(vb) * kBs + o) * kD + d;
          const size_t pidx = (static_cast<size_t>(pb) * kBs + o) * kD + d;
          h_kf[fidx] = kv;
          h_vf[fidx] = vv;
          dst_k[pidx] = kv;
          dst_v[pidx] = vv;
        }
      }
    }

    std::vector<int32_t> h_bt(num_vblks);
    for (int32_t i = 0; i < num_vblks; ++i) h_bt[i] = i;
    std::vector<int32_t> h_sl = {tc.kv_len};
    std::vector<int32_t> h_qs = {0, tc.q_len};
    std::vector<int32_t> h_pos(tc.q_len);
    for (int32_t t = 0; t < tc.q_len; ++t) h_pos[t] = tc.kv_len - tc.q_len + t;

    const int32_t topk_n = tc.sparse ? 32 : 0;
    std::vector<int32_t> h_topk(tc.q_len * std::max(1, topk_n), -1);
    std::vector<int32_t> h_topk_dcp(tc.q_len * std::max(1, topk_n), -1);
    if (tc.sparse) {
      if (num_vblks <= topk_n) {
        // Short sequence (<= sparse budget): ref attends to all pages 0..num_vblks-1,
        // while DCP receives intentionally poisoned -1 topk_pages to verify the
        // gated dense fast-path never reads stale topk_pages when active_pages <= topk_n!
        for (int32_t t = 0; t < tc.q_len; ++t) {
          for (int32_t p = 0; p < num_vblks; ++p) {
            h_topk[t * topk_n + p] = p;
          }
        }
      } else {
        for (int32_t t = 0; t < tc.q_len; ++t) {
          for (int32_t p = 0; p < topk_n; ++p) {
            const int32_t lp = (p * 7 + t) % num_vblks;
            h_topk[t * topk_n + p] = lp;
            h_topk_dcp[t * topk_n + p] = lp;
          }
        }
      }
    }

    DevBuf<__half> d_qf(sess, h_q_full.size()), d_qd(sess, h_q_dcp.size());
    DevBuf<__half> d_gf(sess, h_gate_full.size());
    DevBuf<__half> d_kf(sess, h_kf.size()), d_vf(sess, h_vf.size());
    DevBuf<__half> d_k0(sess, h_k0.size()), d_v0(sess, h_v0.size());
    DevBuf<__half> d_k1(sess, h_k1.size()), d_v1(sess, h_v1.size());
    DevBuf<int32_t> d_bt(sess, h_bt.size()), d_sl(sess, 1), d_qs(sess, 2),
        d_pos(sess, h_pos.size()), d_tk(sess, h_topk.size()),
        d_tk_dcp(sess, h_topk_dcp.size()), d_t2s(sess, tc.q_len);
    std::vector<int32_t> h_t2s(tc.q_len, 0);
    CHECK_TRUE(d_qf.upload(h_q_full, st) && d_qd.upload(h_q_dcp, st) &&
                   d_gf.upload(h_gate_full, st) && d_kf.upload(h_kf, st) &&
                   d_vf.upload(h_vf, st) && d_k0.upload(h_k0, st) &&
                   d_v0.upload(h_v0, st) && d_k1.upload(h_k1, st) &&
                   d_v1.upload(h_v1, st) && d_bt.upload(h_bt, st) &&
                   d_sl.upload(h_sl, st) && d_qs.upload(h_qs, st) &&
                   d_pos.upload(h_pos, st) && d_tk.upload(h_topk, st) &&
                   d_tk_dcp.upload(h_topk_dcp, st) && d_t2s.upload(h_t2s, st),
               "upload DCP parity tensors");

    // Reference single-rank full attention
    DevBuf<__half> d_ref(sess, h_q_full.size());
    if (tc.sparse) {
      OnecatQsaSparseAttnDesc sd{};
      sd.q = d_qf.ptr;
      sd.k_cache = d_kf.ptr;
      sd.v_cache = d_vf.ptr;
      sd.block_table = d_bt.ptr;
      sd.topk_pages = d_tk.ptr;
      sd.token_to_seq = d_t2s.ptr;
      sd.seq_lens = d_sl.ptr;
      sd.query_positions = d_pos.ptr;
      sd.output = d_ref.ptr;
      sd.workspace = d_ws.ptr;
      sd.workspace_bytes = d_ws.count;
      sd.num_seqs = 1;
      sd.num_tokens = tc.q_len;
      sd.topk_num_pages = topk_n;
      sd.max_blocks_per_seq = num_vblks;
      sd.num_q_heads = total_q;
      sd.num_kv_heads = kKvH;
      sd.head_dim = kD;
      sd.block_size = kBs;
      sd.softmax_scale = scale;
      sd.kv_codec = ONECAT_KV_FP16;
      CHECK_OK(onecat_qsa_sparse_attention(sess, &sd, st));
      if (tc.use_gate) {
        CHECK_OK(onecat_sigmoid_mul_fp16(d_ref.ptr, d_gf.ptr, d_ref.ptr,
                                         static_cast<int64_t>(h_q_full.size()),
                                         st));
      }
    } else {
      OnecatPagedAttnDesc pd{};
      pd.q = d_qf.ptr;
      pd.k_cache = d_kf.ptr;
      pd.v_cache = d_vf.ptr;
      pd.block_table = d_bt.ptr;
      pd.seq_lens = d_sl.ptr;
      pd.query_start_loc = d_qs.ptr;
      pd.output = d_ref.ptr;
      pd.workspace = d_ws.ptr;
      pd.workspace_bytes = d_ws.count;
      pd.num_seqs = 1;
      pd.num_tokens = tc.q_len;
      pd.max_q_len = tc.q_len;
      pd.max_kv_len = tc.kv_len;
      pd.max_blocks_per_seq = num_vblks;
      pd.num_q_heads = total_q;
      pd.num_kv_heads = kKvH;
      pd.head_dim = kD;
      pd.block_size = kBs;
      pd.softmax_scale = scale;
      pd.kv_codec = ONECAT_KV_FP16;
      pd.is_causal = true;
      if (tc.use_gate) {
        CHECK_OK(onecat_paged_attention_gated_fp16(sess, &pd, d_gf.ptr, st));
      } else {
        CHECK_OK(onecat_paged_attention(sess, &pd, st));
      }
    }

    // Simulated 2-rank DCP execution (packed zero-copy peer layout!)
    const size_t o_slice_bytes =
        static_cast<size_t>(tc.q_len) * kLocalQ * kD * sizeof(__half);
    const size_t lse_slice_bytes =
        static_cast<size_t>(tc.q_len) * kLocalQ * sizeof(float);
    const size_t slot_bytes = ((o_slice_bytes + lse_slice_bytes + 15) / 16) * 16;
    DevBuf<uint8_t> d_loc0(sess, kDcp * slot_bytes), d_loc1(sess, kDcp * slot_bytes);
    for (int32_t dr = 0; dr < kDcp; ++dr) {
      uint8_t* base = (dr == 0) ? d_loc0.ptr : d_loc1.ptr;
      OnecatDcpPagedLseDesc dd{};
      dd.q = d_qd.ptr;
      dd.k_cache = (dr == 0) ? d_k0.ptr : d_k1.ptr;
      dd.v_cache = (dr == 0) ? d_v0.ptr : d_v1.ptr;
      dd.block_table = d_bt.ptr;
      dd.topk_pages = tc.sparse ? d_tk_dcp.ptr : nullptr;
      dd.seq_lens = d_sl.ptr;
      dd.query_start_loc = d_qs.ptr;
      dd.query_positions = tc.sparse ? d_pos.ptr : nullptr;
      dd.out_local = base;
      dd.lse_local = reinterpret_cast<float*>(base + o_slice_bytes);
      dd.workspace = d_ws.ptr;
      dd.workspace_bytes = d_ws.count;
      dd.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
      dd.num_seqs = 1;
      dd.num_tokens = tc.q_len;
      dd.max_q_len = tc.q_len;
      dd.max_kv_len = tc.kv_len;
      dd.max_blocks_per_seq = num_vblks;
      dd.topk_num_pages = topk_n;
      dd.dcp_size = kDcp;
      dd.dcp_rank = dr;
      dd.virtual_dummy_block = v_dummy;
      dd.phys_dummy_block = p_dummy;
      dd.local_q_heads = kLocalQ;
      dd.num_kv_heads = kKvH;
      dd.head_dim = kD;
      dd.block_size = kBs;
      dd.softmax_scale = scale;
      dd.kv_codec = ONECAT_KV_FP16;
      dd.is_causal = true;
      CHECK_OK(onecat_attn_dcp_paged_lse(sess, &dd, st));
    }

    // Combine rank 0 & rank 1 slices via onecat_attn_dcp_lse_combine and verify against d_ref!
    std::vector<__half> h_ref;
    CHECK_TRUE(d_ref.download(h_ref, st), "dl ref out");
    double max_abs_diff = 0.0;
    for (int32_t dr = 0; dr < kDcp; ++dr) {
      std::vector<__half> h_gate_r(tc.q_len * kLocalQ * kD);
      for (int32_t t = 0; t < tc.q_len; ++t) {
        for (int32_t h = 0; h < kLocalQ; ++h) {
          for (int32_t d = 0; d < kD; ++d) {
            h_gate_r[(t * kLocalQ + h) * kD + d] =
                h_gate_full[(t * total_q + dr * kLocalQ + h) * kD + d];
          }
        }
      }
      DevBuf<__half> d_gr(sess, h_gate_r.size()), d_outr(sess, h_gate_r.size());
      CHECK_TRUE(d_gr.upload(h_gate_r, st), "upload rank gate");
      uint8_t* my_loc = (dr == 0 ? d_loc0.ptr : d_loc1.ptr) + dr * slot_bytes;
      uint8_t* peer_loc = (dr == 0 ? d_loc1.ptr : d_loc0.ptr) + dr * slot_bytes;
      OnecatDcpLseCombineDesc cd{};
      cd.out_partials = my_loc;
      cd.lse_partials = reinterpret_cast<const float*>(my_loc + o_slice_bytes);
      cd.peer_out_base = peer_loc;
      cd.peer_lse_base = reinterpret_cast<const float*>(peer_loc + o_slice_bytes);
      cd.q_gate = tc.use_gate ? d_gr.ptr : nullptr;
      cd.output = d_outr.ptr;
      cd.num_tokens = tc.q_len;
      cd.num_q_heads = kLocalQ;
      cd.head_dim = kD;
      cd.num_shards = kDcp;
      CHECK_OK(onecat_attn_dcp_lse_combine(&cd, st));

      std::vector<__half> h_got;
      CHECK_TRUE(d_outr.download(h_got, st), "dl DCP combined out");
      for (int32_t t = 0; t < tc.q_len; ++t) {
        for (int32_t h = 0; h < kLocalQ; ++h) {
          for (int32_t d = 0; d < kD; ++d) {
            const double got = __half2float(h_got[(t * kLocalQ + h) * kD + d]);
            const double ref =
                __half2float(h_ref[(t * total_q + dr * kLocalQ + h) * kD + d]);
            max_abs_diff = std::max(max_abs_diff, std::abs(got - ref));
          }
        }
      }
    }
    std::printf("       DCP=2 vs full %-28s max_abs_diff = %.3e\n", tc.name,
                max_abs_diff);
    CHECK_TRUE(max_abs_diff < 1.5e-3,
               "DCP=2 sharded attention matches single-rank full attention < 1.5e-3");
  }
  std::printf("       DCP=2 slot map + paged/sparse LSE + combine PASSED!\n");
  return true;
}

// ============================================================================
// Test 15: Per-Sequence Seeds Batch-Position Invariance & top_k>64 min_p/logprobs
// ============================================================================
bool test_seeds_minp_and_full_vocab_logprobs(OnecatSession sess,
                                             OnecatStream st) {
  std::printf(
      "[TEST] Per-sequence seeds invariance + top_k>64 min_p & logprobs...\n");

  // Part A: Batch-position invariance for `onecat_sample_tokens`,
  // `onecat_tp_merge_topk_and_sample`, and `onecat_spec_rejection_sample_topk`.
  {
    const int32_t B = 4, V = 256, k = 32;
    std::mt19937 rng(9911);
    std::uniform_real_distribution<float> ld(-2.0f, 2.0f);
    std::vector<__half> row_target(V), row_other(V);
    for (int32_t i = 0; i < V; ++i) {
      row_target[i] = __float2half_rn(ld(rng));
      row_other[i] = __float2half_rn(ld(rng));
    }
    // Batch A: target at index 0; Batch B: target at index 3.
    std::vector<__half> h_logits_a(B * V), h_logits_b(B * V);
    for (int32_t b = 0; b < B; ++b) {
      const auto& src_a = (b == 0) ? row_target : row_other;
      const auto& src_b = (b == 3) ? row_target : row_other;
      std::copy(src_a.begin(), src_a.end(), h_logits_a.begin() + b * V);
      std::copy(src_b.begin(), src_b.end(), h_logits_b.begin() + b * V);
    }
    // Uniform logits force a tie across both the top-k and top-p cutoffs.
    std::fill_n(h_logits_a.begin() + V, V, __float2half_rn(0.0f));
    std::fill_n(h_logits_b.begin() + V, V, __float2half_rn(0.0f));
    const std::vector<uint64_t> seeds_a = {0xCAFEBABE1111ULL, 11ULL, 22ULL, 33ULL};
    const std::vector<uint64_t> seeds_b = {33ULL, 11ULL, 22ULL, 0xCAFEBABE1111ULL};
    const std::vector<float> temps(B, 0.9f), min_ps(B, 0.05f);
    const std::vector<float> top_ps = {0.95f, 0.45f, 0.95f, 0.95f};
    const std::vector<int32_t> top_ks_big(B, 128), top_ks_small(B, 32);

    DevBuf<__half> d_la(sess, h_logits_a.size()), d_lb(sess, h_logits_b.size());
    DevBuf<uint64_t> d_sa(sess, B), d_sb(sess, B);
    DevBuf<float> d_t(sess, B), d_p(sess, B), d_mp(sess, B);
    DevBuf<int32_t> d_kb(sess, B), d_ks(sess, B), d_oa(sess, B), d_ob(sess, B);
    CHECK_TRUE(d_la.upload(h_logits_a, st) && d_lb.upload(h_logits_b, st) &&
                   d_sa.upload(seeds_a, st) && d_sb.upload(seeds_b, st) &&
                   d_t.upload(temps, st) && d_p.upload(top_ps, st) &&
                   d_mp.upload(min_ps, st) && d_kb.upload(top_ks_big, st) &&
                   d_ks.upload(top_ks_small, st),
               "ul seeds invariance inputs");

    // 1) onecat_sample_tokens (top_k = 128 > 64)
    for (uint64_t step = 0; step < 10; ++step) {
      OnecatSampleDesc da{}, db{};
      da.logits = d_la.ptr;
      da.out_token_ids = d_oa.ptr;
      da.temperatures = d_t.ptr;
      da.top_ps = d_p.ptr;
      da.top_ks = d_kb.ptr;
      da.min_ps = d_mp.ptr;
      da.seeds = d_sa.ptr;
      da.seed = 0ULL;
      da.step_offset = step;
      da.batch_size = B;
      da.vocab_size = V;
      db = da;
      db.logits = d_lb.ptr;
      db.out_token_ids = d_ob.ptr;
      db.seeds = d_sb.ptr;
      CHECK_OK(onecat_sample_tokens(&da, st));
      CHECK_OK(onecat_sample_tokens(&db, st));
      std::vector<int32_t> oa, ob;
      CHECK_TRUE(d_oa.download(oa, st) && d_ob.download(ob, st), "dl sample_tokens");
      CHECK_TRUE(oa[0] == ob[3],
                 "sample_tokens per-seq seed must be invariant to batch index");
    }

    // 2) onecat_tp_merge_topk_and_sample (tp_size = 1)
    const int32_t pack_stride = 2 * k + 2;
    DevBuf<uint32_t> d_pa(sess, B * pack_stride), d_pb(sess, B * pack_stride);
    OnecatLocalTopkDesc lta{}, ltb{};
    lta.logits = d_la.ptr;
    lta.temperatures = d_t.ptr;
    lta.out_packed = d_pa.ptr;
    lta.num_rows = B;
    lta.local_vocab_size = V;
    lta.vocab_offset = 0;
    lta.k = k;
    lta.rows_per_seq = 1;
    ltb = lta;
    ltb.logits = d_lb.ptr;
    ltb.out_packed = d_pb.ptr;
    CHECK_OK(onecat_local_topk_fp16(&lta, st));
    CHECK_OK(onecat_local_topk_fp16(&ltb, st));

    for (uint64_t step = 0; step < 10; ++step) {
      OnecatTpMergeSampleDesc ma{}, mb{};
      ma.gathered_packed = d_pa.ptr;
      ma.temperatures = d_t.ptr;
      ma.top_ps = d_p.ptr;
      ma.top_ks = d_ks.ptr;
      ma.min_ps = d_mp.ptr;
      ma.out_token_ids = d_oa.ptr;
      ma.seed = 0ULL;
      ma.step_offset = step;
      ma.tp_size = 1;
      ma.num_rows = B;
      ma.k = k;
      ma.seeds = d_sa.ptr;
      mb = ma;
      mb.gathered_packed = d_pb.ptr;
      mb.out_token_ids = d_ob.ptr;
      mb.seeds = d_sb.ptr;
      CHECK_OK(onecat_tp_merge_topk_and_sample(&ma, st));
      CHECK_OK(onecat_tp_merge_topk_and_sample(&mb, st));
      std::vector<int32_t> oa, ob;
      CHECK_TRUE(d_oa.download(oa, st) && d_ob.download(ob, st), "dl tp_merge");
      CHECK_TRUE(oa[0] == ob[3],
                 "tp_merge_topk_and_sample per-seq seed must be batch-position invariant");

      // An unrestricted neighbor routes this same bounded row through the
      // full-vocabulary sampler. Keep its seeded draw invariant to that choice.
      OnecatSampleDesc dense{};
      dense.logits = d_la.ptr;
      dense.out_token_ids = d_ob.ptr;
      dense.temperatures = d_t.ptr;
      dense.top_ps = d_p.ptr;
      dense.top_ks = d_ks.ptr;
      dense.min_ps = d_mp.ptr;
      dense.seeds = d_sa.ptr;
      dense.step_offset = step;
      dense.batch_size = B;
      dense.vocab_size = V;
      CHECK_OK(onecat_sample_tokens(&dense, st));
      CHECK_TRUE(d_ob.download(ob, st), "dl full-vocab bounded rows");
      CHECK_TRUE(oa == ob, "sparse and full-vocab seeded draws must agree");
    }

    // 3) onecat_spec_rejection_sample_topk (verify_k = 2, draft_tokens = [target_top])
    const int32_t vk = 2;
    std::vector<__half> h_ra(B * vk * V), h_rb(B * vk * V);
    for (int32_t b = 0; b < B; ++b) {
      for (int32_t j = 0; j < vk; ++j) {
        const auto& sa = (b == 0) ? row_target : row_other;
        const auto& sb = (b == 3) ? row_target : row_other;
        std::copy(sa.begin(), sa.end(), h_ra.begin() + (b * vk + j) * V);
        std::copy(sb.begin(), sb.end(), h_rb.begin() + (b * vk + j) * V);
      }
    }
    std::vector<int32_t> h_draft(B, 0);
    DevBuf<__half> d_ra(sess, h_ra.size()), d_rb(sess, h_rb.size());
    DevBuf<uint32_t> d_gpa(sess, B * vk * pack_stride), d_gpb(sess, B * vk * pack_stride);
    DevBuf<int32_t> d_dr(sess, B), d_aca(sess, B), d_acb(sess, B);
    DevBuf<int32_t> d_ata(sess, B * vk), d_atb(sess, B * vk);
    CHECK_TRUE(d_ra.upload(h_ra, st) && d_rb.upload(h_rb, st) && d_dr.upload(h_draft, st),
               "ul rej seeds inputs");
    OnecatLocalTopkDesc rla = lta, rlb = ltb;
    rla.logits = d_ra.ptr;
    rla.out_packed = d_gpa.ptr;
    rla.num_rows = B * vk;
    rla.rows_per_seq = vk;
    rlb.logits = d_rb.ptr;
    rlb.out_packed = d_gpb.ptr;
    rlb.num_rows = B * vk;
    rlb.rows_per_seq = vk;
    CHECK_OK(onecat_local_topk_fp16(&rla, st));
    CHECK_OK(onecat_local_topk_fp16(&rlb, st));

    for (uint64_t step = 0; step < 10; ++step) {
      OnecatSpecRejectionTopkDesc rda{}, rdb{};
      rda.gathered_packed = d_gpa.ptr;
      rda.draft_tokens = d_dr.ptr;
      rda.temperatures = d_t.ptr;
      rda.top_ps = d_p.ptr;
      rda.top_ks = d_ks.ptr;
      rda.min_ps = d_mp.ptr;
      rda.out_accepted_counts = d_aca.ptr;
      rda.out_accepted_tokens = d_ata.ptr;
      rda.seed = 0ULL;
      rda.step_offset = step;
      rda.tp_size = 1;
      rda.num_seqs = B;
      rda.verify_k = vk;
      rda.k = k;
      rda.draft_row_stride = 1;
      rda.seeds = d_sa.ptr;
      rdb = rda;
      rdb.gathered_packed = d_gpb.ptr;
      rdb.out_accepted_counts = d_acb.ptr;
      rdb.out_accepted_tokens = d_atb.ptr;
      rdb.seeds = d_sb.ptr;
      CHECK_OK(onecat_spec_rejection_sample_topk(&rda, st));
      CHECK_OK(onecat_spec_rejection_sample_topk(&rdb, st));
      std::vector<int32_t> aca, acb, ata, atb;
      CHECK_TRUE(d_aca.download(aca, st) && d_acb.download(acb, st) &&
                     d_ata.download(ata, st) && d_atb.download(atb, st),
                 "dl rej seeds");
      CHECK_TRUE(aca[0] == acb[3] && ata[0] == atb[3 * vk] &&
                     ata[1] == atb[3 * vk + 1],
                 "spec_rejection_sample_topk per-seq seed must be batch-position invariant");
    }
  }

  // Part B: `onecat_sample_tokens` (top_k = 128 > 64) min_p + exact logprobs + top_logprobs
  {
    const int32_t B = 3, V = 512, top_lp_n = 5;
    std::mt19937 rng(9912);
    std::uniform_real_distribution<float> ld(-3.0f, 1.5f);
    std::vector<__half> h_logits(B * V);
    for (auto& h : h_logits) h = __float2half_rn(ld(rng));
    // Make row 2 have a distinct clear maximum at token 333 so min_p=0.99 isolates it.
    h_logits[2 * V + 333] = __float2half_rn(8.0f);

    const std::vector<float> temps = {0.8f, 0.0f, 1.0f};
    const std::vector<float> top_ps = {0.95f, 1.0f, 1.0f};
    const std::vector<int32_t> top_ks = {128, 128, 128};
    const std::vector<float> min_ps = {0.15f, 0.0f, 0.99f};
    const std::vector<uint64_t> seeds = {101ULL, 202ULL, 303ULL};

    DevBuf<__half> d_logits(sess, h_logits.size());
    DevBuf<float> d_t(sess, B), d_p(sess, B), d_mp(sess, B);
    DevBuf<int32_t> d_k(sess, B), d_out_tok(sess, B);
    DevBuf<uint64_t> d_seeds(sess, B);
    DevBuf<float> d_tok_lp(sess, B), d_tlp_v(sess, B * top_lp_n);
    DevBuf<int32_t> d_tlp_i(sess, B * top_lp_n);
    CHECK_TRUE(d_logits.upload(h_logits, st) && d_t.upload(temps, st) &&
                   d_p.upload(top_ps, st) && d_mp.upload(min_ps, st) &&
                   d_k.upload(top_ks, st) && d_seeds.upload(seeds, st),
               "ul sample_tokens logprobs");

    OnecatSampleDesc sd{};
    sd.logits = d_logits.ptr;
    sd.out_token_ids = d_out_tok.ptr;
    sd.temperatures = d_t.ptr;
    sd.top_ps = d_p.ptr;
    sd.top_ks = d_k.ptr;
    sd.seed = 0ULL;
    sd.step_offset = 7ULL;
    sd.batch_size = B;
    sd.vocab_size = V;
    sd.logits_fp32 = false;
    sd.min_ps = d_mp.ptr;
    sd.seeds = d_seeds.ptr;
    sd.out_token_logprobs = d_tok_lp.ptr;
    sd.out_top_logprob_vals = d_tlp_v.ptr;
    sd.out_top_logprob_ids = d_tlp_i.ptr;
    sd.top_logprobs_n = top_lp_n;
    CHECK_OK(onecat_sample_tokens(&sd, st));

    std::vector<int32_t> got_tok, got_tlp_i;
    std::vector<float> got_tok_lp, got_tlp_v;
    CHECK_TRUE(d_out_tok.download(got_tok, st) &&
                   d_tok_lp.download(got_tok_lp, st) &&
                   d_tlp_v.download(got_tlp_v, st) &&
                   d_tlp_i.download(got_tlp_i, st),
               "dl sample_tokens logprobs");

    CHECK_TRUE(got_tok[2] == 333,
               "min_p=0.99 must filter out all tokens except max_logit token 333");

    for (int32_t b = 0; b < B; ++b) {
      const double inv_t = (temps[b] > 0.0f) ? (1.0 / temps[b]) : 1.0;
      std::vector<std::pair<float, int32_t>> cands;
      cands.reserve(V);
      double max_v = -1e30;
      for (int32_t c = 0; c < V; ++c) {
        const float v = __half2float(h_logits[b * V + c]);
        cands.push_back({v, c});
        if (v > max_v) max_v = v;
      }
      double sum_e = 0.0;
      for (const auto& kv : cands) sum_e += std::exp((kv.first - max_v) * inv_t);
      const double ref_lse = max_v * inv_t + std::log(sum_e);

      const int32_t chosen = got_tok[b];
      CHECK_TRUE(chosen >= 0 && chosen < V, "chosen token out of range");
      const double chosen_v = __half2float(h_logits[b * V + chosen]);
      if (min_ps[b] > 0.0f && temps[b] > 0.0f) {
        const double rel_p = std::exp((chosen_v - max_v) * inv_t);
        CHECK_TRUE(chosen_v == max_v || rel_p + 1e-5 >= min_ps[b],
                   "sampled token violated min_p threshold");
      }
      const double ref_tok_lp = chosen_v * inv_t - ref_lse;
      CHECK_TRUE(std::abs(got_tok_lp[b] - ref_tok_lp) < 2e-4,
                 "out_token_logprobs mismatch vs FP64 full-vocab reference");

      std::sort(cands.begin(), cands.end(),
                [](const auto& a, const auto& b2) {
                  return (a.first != b2.first) ? (a.first > b2.first)
                                               : (a.second < b2.second);
                });
      if (temps[b] <= 0.0f) {
        CHECK_TRUE(chosen == cands[0].second, "greedy row must select argmax");
      }
      for (int32_t j = 0; j < top_lp_n; ++j) {
        const double ref_lp = cands[j].first * inv_t - ref_lse;
        CHECK_TRUE(got_tlp_i[b * top_lp_n + j] == cands[j].second,
                   "out_top_logprob_ids rank mismatch");
        CHECK_TRUE(std::abs(got_tlp_v[b * top_lp_n + j] - ref_lp) < 2e-4,
                   "out_top_logprob_vals mismatch vs FP64 reference");
      }
    }
  }
  // Part C: OOB-safety regression across exact-block and unaligned vocab sizes
  // (V in {100, 256, 257, 513}, FP16 & FP32) covering top_k + top_p + min_p + top_logprobs.
  {
    const int32_t vocab_cases[] = {100, 256, 257, 513};
    const int32_t B = 4, top_lp_n = 5;
    std::mt19937 rng(1897);
    std::uniform_real_distribution<float> ld(-2.5f, 2.5f);
    for (int fp32_mode = 0; fp32_mode < 2; ++fp32_mode) {
      for (int32_t V : vocab_cases) {
        const std::vector<float> temps = {0.8f, 1.0f, 0.7f, 0.9f};
        const std::vector<float> top_ps = {0.9f, 0.85f, 1.0f, 0.95f};
        const std::vector<int32_t> top_ks = {
            std::min<int32_t>(128, V - 1), std::min<int32_t>(64, V - 1),
            std::min<int32_t>(V / 2, 128), 0};
        const std::vector<float> min_ps = {0.05f, 0.0f, 0.1f, 0.02f};
        const std::vector<uint64_t> seeds = {11ULL, 22ULL, 33ULL, 44ULL};

        DevBuf<float> d_t(sess, B), d_p(sess, B), d_mp(sess, B);
        DevBuf<int32_t> d_k(sess, B), d_out_tok(sess, B);
        DevBuf<uint64_t> d_seeds(sess, B);
        DevBuf<float> d_tok_lp(sess, B), d_tlp_v(sess, B * top_lp_n);
        DevBuf<int32_t> d_tlp_i(sess, B * top_lp_n);
        CHECK_TRUE(d_t.upload(temps, st) && d_p.upload(top_ps, st) &&
                       d_mp.upload(min_ps, st) && d_k.upload(top_ks, st) &&
                       d_seeds.upload(seeds, st),
                   "ul sampler oob regression params");

        OnecatSampleDesc sd{};
        sd.out_token_ids = d_out_tok.ptr;
        sd.temperatures = d_t.ptr;
        sd.top_ps = d_p.ptr;
        sd.top_ks = d_k.ptr;
        sd.seed = 0ULL;
        sd.step_offset = 19ULL;
        sd.batch_size = B;
        sd.vocab_size = V;
        sd.logits_fp32 = (fp32_mode != 0);
        sd.min_ps = d_mp.ptr;
        sd.seeds = d_seeds.ptr;
        sd.out_token_logprobs = d_tok_lp.ptr;
        sd.out_top_logprob_vals = d_tlp_v.ptr;
        sd.out_top_logprob_ids = d_tlp_i.ptr;
        sd.top_logprobs_n = top_lp_n;

        if (fp32_mode != 0) {
          std::vector<float> h_f(static_cast<size_t>(B) * V);
          for (auto& x : h_f) x = ld(rng);
          DevBuf<float> d_logits(sess, h_f.size());
          CHECK_TRUE(d_logits.upload(h_f, st), "ul fp32 oob logits");
          sd.logits = d_logits.ptr;
          CHECK_OK(onecat_sample_tokens(&sd, st));
        } else {
          std::vector<__half> h_h(static_cast<size_t>(B) * V);
          for (auto& x : h_h) x = __float2half_rn(ld(rng));
          DevBuf<__half> d_logits(sess, h_h.size());
          CHECK_TRUE(d_logits.upload(h_h, st), "ul fp16 oob logits");
          sd.logits = d_logits.ptr;
          CHECK_OK(onecat_sample_tokens(&sd, st));
        }
        std::vector<int32_t> got_tok;
        CHECK_TRUE(d_out_tok.download(got_tok, st), "dl sampler oob tokens");
        for (int32_t b = 0; b < B; ++b) {
          CHECK_TRUE(got_tok[b] >= 0 && got_tok[b] < V,
                     "oob regression token id out of range");
        }
      }
    }
  }
  std::printf("       Per-sequence seeds invariance + top_k>64 min_p/logprobs PASSED!\n");
  return true;
}

bool test_tq4_nc_kv_and_qsa_attention(OnecatSession sess, OnecatStream st) {
  std::printf("[TEST] TQ4-NC Encoder Oracle + Reconstructed-Cache FP32 Attention Oracle + Negatives (D=256)...\n");
  constexpr int32_t kT = 513;  // Non-multiple-of-16 tail (32 full blocks + 1 tail token)
  constexpr int32_t kHq = 4;
  constexpr int32_t kHkv = 1;
  constexpr int32_t kD = 256;
  constexpr int32_t kBlk = 16;
  constexpr int32_t kPages = (kT + kBlk - 1) / kBlk;  // 33 pages
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  // Independent CPU canonical codebook & H_8/sqrt(8) reference (separate from CUDA header)
  static constexpr float kRefC[16] = {
      -2.732578f, -2.069017f, -1.618026f, -1.256262f,
      -0.942388f, -0.656817f, -0.388097f, -0.128428f,
      +0.128428f, +0.388097f, +0.656817f, +0.942388f,
      +1.256262f, +1.618026f, +2.069017f, +2.732578f,
  };
  static constexpr float kInvS8 = 0.3535533905932737622f;
  auto cpu_h8_vec = [&](std::vector<float>& v) {
    for (int32_t g = 0; g < kD; g += 8) {
      float x[8];
      for (int i = 0; i < 8; ++i) x[i] = v[g + i];
      for (int step = 1; step < 8; step <<= 1) {
        for (int i = 0; i < 8; i += 2 * step) {
          for (int j = 0; j < step; ++j) {
            float a = x[i + j], b = x[i + j + step];
            x[i + j] = a + b;
            x[i + j + step] = a - b;
          }
        }
      }
      for (int i = 0; i < 8; ++i) v[g + i] = x[i] * kInvS8;
    }
  };
  auto cpu_decode_vec = [&](const uint8_t* bytes, float sc) {
    std::vector<float> v(kD);
    for (int i = 0; i < kD; i += 2) {
      uint8_t b = bytes[i >> 1];
      v[i + 0] = kRefC[b & 15u];
      v[i + 1] = kRefC[(b >> 4) & 15u];
    }
    cpu_h8_vec(v);
    for (float& x : v) x *= sc;
    return v;
  };
  auto cpu_encode_vec = [&](const std::vector<float>& in, std::vector<uint8_t>& out_b, float& out_sc) {
    std::vector<float> r = in;
    cpu_h8_vec(r);
    double nsq = 0.0;
    for (float x : r) nsq += double(x) * double(x);
    float inv_rms = 1.0f / std::sqrt(std::max(float(nsq / kD), 1e-12f));
    out_b.assign(kD / 2, 0u);
    double qsq = 0.0;
    for (int i = 0; i < kD; ++i) {
      float z = r[i] * inv_rms;
      int best = 0;
      float best_d = std::fabs(z - kRefC[0]);
      for (int c = 1; c < 16; ++c) {
        float d = std::fabs(z - kRefC[c]);
        if (d < best_d || (d == best_d && z >= 0.0f)) { best_d = d; best = c; }
      }
      qsq += double(kRefC[best]) * double(kRefC[best]);
      if ((i & 1) == 0) out_b[i >> 1] = static_cast<uint8_t>(best & 15);
      else out_b[i >> 1] |= static_cast<uint8_t>((best & 15) << 4);
    }
    out_sc = (nsq > 1e-12) ? std::sqrt(float(nsq / std::max(qsq, 1e-12))) : 0.0f;
  };

  std::mt19937 rng(424242);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<__half> h_q(kT * kHq * kD), h_k(kT * kHkv * kD), h_v(kT * kHkv * kD);
  for (auto& x : h_q) x = __float2half(dist(rng));
  // Distinct K/V scales: K ~ 4x larger, V ~ 0.25x smaller
  for (auto& x : h_k) x = __float2half(dist(rng) * 4.0f);
  for (auto& x : h_v) x = __float2half(dist(rng) * 0.25f);
  // Special edge-case V vectors at slots 0, 1, 2, 3:
  // slot 0: all 16 centroids cycled (exercises every nibble 0..15)
  // slot 1: exact zero vector
  // slot 2: coherent vector (all +1.5)
  // slot 3: extreme outlier (+32.0 on dim 0, 0.05 elsewhere)
  {
    std::vector<float> v0(kD);
    for (int d = 0; d < kD; ++d) v0[d] = kRefC[d & 15];
    cpu_h8_vec(v0);  // pre-unrotate so H8(v0) hits every centroid!
    for (int d = 0; d < kD; ++d) {
      h_v[0 * kD + d] = __float2half(v0[d]);
      h_v[1 * kD + d] = __float2half(0.0f);
      h_v[2 * kD + d] = __float2half(1.5f);
      h_v[3 * kD + d] = __float2half(d == 0 ? 32.0f : 0.05f);
    }
  }
  std::vector<__half> h_wn(kD, __float2half(1.0f));
  // Non-monotonic physical block permutation!
  std::vector<int32_t> h_bt(kPages);
  for (int32_t p = 0; p < kPages; ++p) h_bt[p] = (p * 13 + 7) % kPages;
  std::vector<int32_t> h_pos(kT), h_slots(kT), h_seq{kT}, h_qsl{0, kT};
  for (int32_t i = 0; i < kT; ++i) {
    h_pos[i] = i;
    int32_t lb = i / kBlk, off = i % kBlk;
    h_slots[i] = h_bt[lb] * kBlk + off;
  }

  std::vector<float> h_cs(kT * 64, 0.0f);
  for (int32_t i = 0; i < kT; ++i) {
    for (int32_t j = 0; j < 32; ++j) {
      h_cs[i * 64 + j] = 1.0f;
      h_cs[i * 64 + 32 + j] = 0.0f;
    }
  }
  const size_t kCacheToks = static_cast<size_t>(kPages) * kBlk;
  void *d_q_fp16 = nullptr, *d_k_fp16 = nullptr, *d_q_tq4 = nullptr, *d_k_tq4 = nullptr;
  void *d_v = nullptr, *d_wn = nullptr, *d_cs = nullptr;
  void *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_qsl = nullptr;
  void *d_kc_fp16 = nullptr, *d_vc_fp16 = nullptr;
  void *d_kc_tq4 = nullptr, *d_vc_tq4 = nullptr, *d_ks_tq4 = nullptr, *d_vs_tq4 = nullptr;
  void *d_out_fp16 = nullptr, *d_out_tq4 = nullptr, *d_ws = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, h_q.size() * 2, &d_q_fp16));
  CHECK_OK(onecat_vram_alloc(sess, h_k.size() * 2, &d_k_fp16));
  CHECK_OK(onecat_vram_alloc(sess, h_q.size() * 2, &d_q_tq4));
  CHECK_OK(onecat_vram_alloc(sess, h_k.size() * 2, &d_k_tq4));
  CHECK_OK(onecat_vram_alloc(sess, h_v.size() * 2, &d_v));
  CHECK_OK(onecat_vram_alloc(sess, h_wn.size() * 2, &d_wn));
  CHECK_OK(onecat_vram_alloc(sess, h_cs.size() * 4, &d_cs));
  CHECK_OK(onecat_vram_alloc(sess, kT * 4, &d_pos));
  CHECK_OK(onecat_vram_alloc(sess, kT * 4, &d_slots));
  CHECK_OK(onecat_vram_alloc(sess, kPages * 4, &d_bt));
  CHECK_OK(onecat_vram_alloc(sess, 4, &d_seq));
  CHECK_OK(onecat_vram_alloc(sess, 8, &d_qsl));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * kD * 2, &d_kc_fp16));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * kD * 2, &d_vc_fp16));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * (kD / 2), &d_kc_tq4));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * (kD / 2), &d_vc_tq4));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * 4, &d_ks_tq4));
  CHECK_OK(onecat_vram_alloc(sess, kCacheToks * kHkv * 4, &d_vs_tq4));
  CHECK_OK(onecat_vram_alloc(sess, h_q.size() * 2, &d_out_fp16));
  CHECK_OK(onecat_vram_alloc(sess, h_q.size() * 2, &d_out_tq4));
  CHECK_OK(onecat_vram_alloc(sess, 64 * 1024 * 1024, &d_ws));

  CHECK_OK(onecat_memcpy_h2d_async(d_q_fp16, h_q.data(), h_q.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_k_fp16, h_k.data(), h_k.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_q_tq4, h_q.data(), h_q.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_k_tq4, h_k.data(), h_k.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_v, h_v.data(), h_v.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_wn, h_wn.data(), h_wn.size() * 2, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_cs, h_cs.data(), h_cs.size() * 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_pos, h_pos.data(), kT * 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_slots, h_slots.data(), kT * 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_bt, h_bt.data(), kPages * 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_seq, h_seq.data(), 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_qsl, h_qsl.data(), 8, st));

  OnecatQkNormRopeKvDesc w_fp16{};
  w_fp16.q = d_q_fp16; w_fp16.k = d_k_fp16; w_fp16.v = d_v;
  w_fp16.q_norm_w = d_wn; w_fp16.k_norm_w = d_wn; w_fp16.cos_sin_cache = d_cs;
  w_fp16.positions = static_cast<const int32_t*>(d_pos);
  w_fp16.slot_mapping = static_cast<const int32_t*>(d_slots);
  w_fp16.k_cache = d_kc_fp16; w_fp16.v_cache = d_vc_fp16;
  w_fp16.num_tokens = kT; w_fp16.num_q_heads = kHq; w_fp16.num_kv_heads = kHkv;
  w_fp16.head_dim = kD; w_fp16.rotary_dim = 64; w_fp16.block_size = kBlk;
  w_fp16.rms_eps = 1e-6f; w_fp16.neox_style = true; w_fp16.kv_codec = ONECAT_KV_FP16;
  CHECK_OK(onecat_qk_norm_rope_kv_write(&w_fp16, st));

  OnecatQkNormRopeKvDesc w_tq4 = w_fp16;
  w_tq4.q = d_q_tq4; w_tq4.k = d_k_tq4;
  w_tq4.k_cache = d_kc_tq4; w_tq4.v_cache = d_vc_tq4;
  w_tq4.k_scales = d_ks_tq4; w_tq4.v_scales = d_vs_tq4;
  w_tq4.kv_codec = ONECAT_KV_TQ4_NC;
  CHECK_OK(onecat_qk_norm_rope_kv_write(&w_tq4, st));

  // Read back GPU-written TQ4 cache & scales + post-RoPE Q for independent CPU oracles
  std::vector<uint8_t> h_kc_tq4(kCacheToks * (kD / 2)), h_vc_tq4(kCacheToks * (kD / 2));
  std::vector<float> h_ks_tq4(kCacheToks), h_vs_tq4(kCacheToks);
  std::vector<__half> h_q_post(kT * kHq * kD);
  CHECK_OK(onecat_memcpy_d2h_async(h_kc_tq4.data(), d_kc_tq4, h_kc_tq4.size(), st));
  CHECK_OK(onecat_memcpy_d2h_async(h_vc_tq4.data(), d_vc_tq4, h_vc_tq4.size(), st));
  CHECK_OK(onecat_memcpy_d2h_async(h_ks_tq4.data(), d_ks_tq4, h_ks_tq4.size() * 4, st));
  CHECK_OK(onecat_memcpy_d2h_async(h_vs_tq4.data(), d_vs_tq4, h_vs_tq4.size() * 4, st));
  CHECK_OK(onecat_memcpy_d2h_async(h_q_post.data(), d_q_tq4, h_q_post.size() * 2, st));
  CHECK_OK(onecat_stream_sync(st));

  bool ok = true;
  // A. Independent Encoder Oracle on edge-case V slots 0..3 (all-16-nibbles, zero, coherent, outlier)
  int32_t enc_nibble_mismatches = 0;
  float enc_max_scale_err = 0.0f;
  for (int t = 0; t < 4; ++t) {
    std::vector<float> vin(kD);
    for (int d = 0; d < kD; ++d) vin[d] = __half2float(h_v[t * kD + d]);
    std::vector<uint8_t> exp_b;
    float exp_sc = 0.0f;
    cpu_encode_vec(vin, exp_b, exp_sc);
    const int32_t sl = h_slots[t];
    for (int b = 0; b < kD / 2; ++b) {
      uint8_t got = h_vc_tq4[sl * (kD / 2) + b];
      if ((got & 15u) != (exp_b[b] & 15u)) ++enc_nibble_mismatches;
      if (((got >> 4) & 15u) != ((exp_b[b] >> 4) & 15u)) ++enc_nibble_mismatches;
    }
    enc_max_scale_err = std::max(enc_max_scale_err, std::fabs(h_vs_tq4[sl] - exp_sc));
  }
  std::printf("       [encoder_oracle_v0..3] nibble_mismatches=%d max_scale_err=%.2e\n",
              enc_nibble_mismatches, enc_max_scale_err);
  CHECK_TRUE(enc_nibble_mismatches == 0, "TQ4-NC encoder nibble mismatch vs CPU oracle");
  CHECK_TRUE(enc_max_scale_err < 1e-4f, "TQ4-NC encoder scale mismatch vs CPU oracle");
  ok &= (enc_nibble_mismatches == 0 && enc_max_scale_err < 1e-4f);

  // Reconstruct all K_hat, V_hat in logical token order [0..kT) from GPU bytes
  std::vector<std::vector<float>> k_hat(kT), v_hat(kT);
  for (int t = 0; t < kT; ++t) {
    int32_t sl = h_slots[t];
    k_hat[t] = cpu_decode_vec(&h_kc_tq4[sl * (kD / 2)], h_ks_tq4[sl]);
    v_hat[t] = cpu_decode_vec(&h_vc_tq4[sl * (kD / 2)], h_vs_tq4[sl]);
  }
  auto cpu_attn_row = [&](int q_tok, int qh, int kv_len) {
    std::vector<double> logits(kv_len);
    double m = -1e30;
    for (int j = 0; j < kv_len; ++j) {
      double dot = 0.0;
      for (int d = 0; d < kD; ++d) {
        dot += double(__half2float(h_q_post[(q_tok * kHq + qh) * kD + d])) * double(k_hat[j][d]);
      }
      logits[j] = dot * double(scale);
      if (logits[j] > m) m = logits[j];
    }
    double l = 0.0;
    std::vector<double> out(kD, 0.0);
    for (int j = 0; j < kv_len; ++j) {
      double w = std::exp(logits[j] - m);
      l += w;
      for (int d = 0; d < kD; ++d) out[d] += w * double(v_hat[j][d]);
    }
    std::vector<float> res(kD);
    for (int d = 0; d < kD; ++d) res[d] = float(out[d] / l);
    return res;
  };
  auto check_vs_oracle = [&](const char* label, int q_tok_start, int n_q, int kv_len,
                             bool causal, double min_cos_recon, float max_abs_recon) -> bool {
    const size_t n_elems = static_cast<size_t>(n_q) * kHq * kD;
    std::vector<__half> got(n_elems), unq(n_elems);
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), d_out_tq4, n_elems * 2, st));
    CHECK_OK(onecat_memcpy_d2h_async(unq.data(), d_out_fp16, n_elems * 2, st));
    CHECK_OK(onecat_stream_sync(st));
    double dot_r = 0.0, na_r = 0.0, nb_r = 0.0, dot_u = 0.0, na_u = 0.0, nb_u = 0.0;
    float max_abs = 0.0f;
    int nans = 0;
    // Check sample of rows (all rows if n_q <= 8, else first 4 + last 4)
    for (int qi = 0; qi < n_q; ++qi) {
      if (n_q > 8 && qi >= 4 && qi < n_q - 4) continue;
      int cur_kv = causal ? std::min(kv_len, q_tok_start + qi + 1) : kv_len;
      for (int qh = 0; qh < kHq; ++qh) {
        auto ref = cpu_attn_row(q_tok_start + qi, qh, cur_kv);
        for (int d = 0; d < kD; ++d) {
          size_t idx = (static_cast<size_t>(qi) * kHq + qh) * kD + d;
          float fg = __half2float(got[idx]);
          float fu = __half2float(unq[idx]);
          if (!std::isfinite(fg)) ++nans;
          max_abs = std::max(max_abs, std::fabs(fg - ref[d]));
          dot_r += double(fg) * double(ref[d]); na_r += double(fg) * fg; nb_r += double(ref[d]) * ref[d];
          dot_u += double(fg) * double(fu); na_u += double(fg) * fg; nb_u += double(fu) * fu;
        }
      }
    }
    const double cos_r = dot_r / (std::sqrt(na_r * nb_r) + 1e-12);
    const double cos_u = dot_u / (std::sqrt(na_u * nb_u) + 1e-12);
    std::printf("       [%s] recon_oracle(cos=%.6f max_abs=%.2e) vs_fp16(cos=%.6f) nans=%d\n",
                label, cos_r, max_abs, cos_u, nans);
    CHECK_TRUE(nans == 0, "TQ4-NC produced non-finite output");
    CHECK_TRUE(cos_r >= min_cos_recon && max_abs <= max_abs_recon,
               "TQ4-NC kernel mismatch vs reconstructed-cache FP32 oracle");
    return nans == 0 && cos_r >= min_cos_recon && max_abs <= max_abs_recon;
  };

  // B1. One-valid-key fixture (seq_len=1 -> output MUST equal reconstructed V_hat[0] regardless of Q!)
  std::vector<int32_t> h_seq1{1}, h_qsl1{0, 1};
  CHECK_OK(onecat_memcpy_h2d_async(d_seq, h_seq1.data(), 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_qsl, h_qsl1.data(), 8, st));
  OnecatPagedAttnDesc pa_fp16{};
  pa_fp16.q = d_q_fp16; pa_fp16.k_cache = d_kc_fp16; pa_fp16.v_cache = d_vc_fp16;
  pa_fp16.block_table = static_cast<const int32_t*>(d_bt);
  pa_fp16.seq_lens = static_cast<const int32_t*>(d_seq);
  pa_fp16.query_start_loc = static_cast<const int32_t*>(d_qsl);
  pa_fp16.output = d_out_fp16; pa_fp16.workspace = d_ws;
  pa_fp16.workspace_bytes = 64 * 1024 * 1024;
  pa_fp16.num_seqs = 1; pa_fp16.num_tokens = 1; pa_fp16.max_blocks_per_seq = kPages;
  pa_fp16.num_q_heads = kHq; pa_fp16.num_kv_heads = kHkv; pa_fp16.head_dim = kD;
  pa_fp16.block_size = kBlk; pa_fp16.max_q_len = 1; pa_fp16.max_kv_len = 1;
  pa_fp16.softmax_scale = scale; pa_fp16.is_causal = true; pa_fp16.kv_codec = ONECAT_KV_FP16;
  OnecatPagedAttnDesc pa_tq4 = pa_fp16;
  pa_tq4.q = d_q_tq4; pa_tq4.k_cache = d_kc_tq4; pa_tq4.v_cache = d_vc_tq4;
  pa_tq4.k_scales = d_ks_tq4; pa_tq4.v_scales = d_vs_tq4;
  pa_tq4.output = d_out_tq4; pa_tq4.kv_codec = ONECAT_KV_TQ4_NC;
  CHECK_OK(onecat_paged_attention(sess, &pa_fp16, st));
  CHECK_OK(onecat_paged_attention(sess, &pa_tq4, st));
  ok &= check_vs_oracle("one_valid_key_v0", 0, 1, 1, false, 0.9999, 5e-3f);

  // B2. v37 128x128 Q/O-Hadamard FA2 Prefill (T=512, non-monotonic block table!)
  std::vector<int32_t> h_seq512{512}, h_qsl512{0, 512};
  CHECK_OK(onecat_memcpy_h2d_async(d_seq, h_seq512.data(), 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_qsl, h_qsl512.data(), 8, st));
  pa_fp16.num_tokens = 512; pa_fp16.max_q_len = 512; pa_fp16.max_kv_len = 512;
  pa_tq4.num_tokens = 512; pa_tq4.max_q_len = 512; pa_tq4.max_kv_len = 512;
  CHECK_OK(onecat_paged_attention(sess, &pa_fp16, st));
  CHECK_OK(onecat_paged_attention(sess, &pa_tq4, st));
  ok &= check_vs_oracle("v37_fa2_prefill_512", 0, 512, 512, true, 0.9995, 1.5e-2f);

  // B3. Paged Decode on tail length T=513 (non-monotonic block table + 1-token tail page!)
  CHECK_OK(onecat_memcpy_h2d_async(d_seq, h_seq.data(), 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_qsl, h_qsl1.data(), 8, st));
  pa_fp16.num_tokens = 1; pa_fp16.max_q_len = 1; pa_fp16.max_kv_len = kT;
  pa_tq4.num_tokens = 1; pa_tq4.max_q_len = 1; pa_tq4.max_kv_len = kT;
  CHECK_OK(onecat_paged_attention(sess, &pa_fp16, st));
  CHECK_OK(onecat_paged_attention(sess, &pa_tq4, st));
  ok &= check_vs_oracle("paged_decode_513_tail", 0, 1, kT, false, 0.9999, 5e-3f);

  // B4. QSA Sparse Decode (multi-split AND single-split on T=513 tail!)
  void *d_topk = nullptr, *d_t2s = nullptr, *d_qpos = nullptr;
  std::vector<int32_t> h_topk(kPages), h_t2s{0}, h_qpos{kT - 1};
  for (int32_t p = 0; p < kPages; ++p) h_topk[p] = p;
  CHECK_OK(onecat_vram_alloc(sess, kPages * 4, &d_topk));
  CHECK_OK(onecat_vram_alloc(sess, 4, &d_t2s));
  CHECK_OK(onecat_vram_alloc(sess, 4, &d_qpos));
  CHECK_OK(onecat_memcpy_h2d_async(d_topk, h_topk.data(), kPages * 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_t2s, h_t2s.data(), 4, st));
  CHECK_OK(onecat_memcpy_h2d_async(d_qpos, h_qpos.data(), 4, st));

  OnecatQsaSparseAttnDesc qs_fp16{};
  qs_fp16.q = d_q_fp16; qs_fp16.k_cache = d_kc_fp16; qs_fp16.v_cache = d_vc_fp16;
  qs_fp16.block_table = static_cast<const int32_t*>(d_bt);
  qs_fp16.topk_pages = static_cast<const int32_t*>(d_topk);
  qs_fp16.token_to_seq = static_cast<const int32_t*>(d_t2s);
  qs_fp16.seq_lens = static_cast<const int32_t*>(d_seq);
  qs_fp16.query_positions = static_cast<const int32_t*>(d_qpos);
  qs_fp16.output = d_out_fp16; qs_fp16.workspace = d_ws;
  qs_fp16.workspace_bytes = 64 * 1024 * 1024;
  qs_fp16.num_seqs = 1; qs_fp16.num_tokens = 1; qs_fp16.topk_num_pages = kPages;
  qs_fp16.max_blocks_per_seq = kPages; qs_fp16.num_q_heads = kHq;
  qs_fp16.num_kv_heads = kHkv; qs_fp16.head_dim = kD; qs_fp16.block_size = kBlk;
  qs_fp16.softmax_scale = scale; qs_fp16.kv_codec = ONECAT_KV_FP16;
  OnecatQsaSparseAttnDesc qs_tq4 = qs_fp16;
  qs_tq4.q = d_q_tq4; qs_tq4.k_cache = d_kc_tq4; qs_tq4.v_cache = d_vc_tq4;
  qs_tq4.k_scales = d_ks_tq4; qs_tq4.v_scales = d_vs_tq4;
  qs_tq4.output = d_out_tq4; qs_tq4.kv_codec = ONECAT_KV_TQ4_NC;
  CHECK_OK(onecat_qsa_sparse_attention(sess, &qs_fp16, st));
  CHECK_OK(onecat_qsa_sparse_attention(sess, &qs_tq4, st));
  ok &= check_vs_oracle("qsa_sparse_splitk_513", 0, 1, kT, false, 0.9999, 5e-3f);

  qs_fp16.workspace = nullptr; qs_fp16.workspace_bytes = 0;
  qs_tq4.workspace = nullptr; qs_tq4.workspace_bytes = 0;
  CHECK_OK(onecat_qsa_sparse_attention(sess, &qs_fp16, st));
  CHECK_OK(onecat_qsa_sparse_attention(sess, &qs_tq4, st));
  ok &= check_vs_oracle("qsa_sparse_1split_513", 0, 1, kT, false, 0.9999, 5e-3f);

  // C. Negative fail-closed tests: head_dim=128 & invalid codec discriminant must fail cleanly!
  OnecatPagedAttnDesc bad_pa = pa_tq4;
  bad_pa.head_dim = 128;
  CHECK_TRUE(onecat_paged_attention(sess, &bad_pa, st) == ONECAT_ERR_UNSUPPORTED,
             "TQ4-NC paged_attention must reject head_dim=128");
  OnecatQsaSparseAttnDesc bad_qs = qs_tq4;
  bad_qs.head_dim = 128;
  CHECK_TRUE(onecat_qsa_sparse_attention(sess, &bad_qs, st) == ONECAT_ERR_UNSUPPORTED,
             "TQ4-NC qsa_sparse_attention must reject head_dim=128");
  OnecatQsaSparseAttnDesc bad_disc = qs_tq4;
  bad_disc.kv_codec = static_cast<OnecatKvCodec>(99);
  CHECK_TRUE(onecat_qsa_sparse_attention(sess, &bad_disc, st) == ONECAT_ERR_UNSUPPORTED,
             "qsa_sparse_attention must reject invalid kv_codec discriminant");

  // Verify backend capability bit ONECAT_CAP_KV_TQ4_QSA_D256 is advertised
  OnecatBackendInfo binfo{};
  CHECK_OK(onecat_query_backend_info(&binfo));
  CHECK_TRUE((binfo.caps_mask & ONECAT_CAP_KV_TQ4_QSA_D256) != 0u,
             "lib1cat_sm70.so must advertise ONECAT_CAP_KV_TQ4_QSA_D256");

  for (void* p : {d_q_fp16, d_k_fp16, d_q_tq4, d_k_tq4, d_v, d_wn, d_cs,
                  d_pos, d_slots, d_bt, d_seq, d_qsl, d_kc_fp16, d_vc_fp16,
                  d_kc_tq4, d_vc_tq4, d_ks_tq4, d_vs_tq4, d_out_fp16, d_out_tq4,
                  d_ws, d_topk, d_t2s, d_qpos}) {
    onecat_vram_free(sess, p);
  }
  return ok;
}

// ============================================================================
// Test 17: DCP Token-Sparse MQA/GQA D=256 Attention + LSE Combine + V100 Bench
//   Verifies end-to-end composability:
//     onecat_attn_dcp_map_slots -> onecat_qk_norm_rope_kv_write ->
//     onecat_attn_dcp_token_sparse_mqa -> onecat_attn_dcp_lse_combine
//   against an exact CPU FP64 softmax reference across M=1/4/32, top_k=64/2048,
//   dcp_size=1/2/4, FP16/FP8_E4M3/INT8 KV, flat & AG Q layouts, -1 padding,
//   causal/OOB guarding, empty DCP shards, and general GQA.
// ============================================================================

bool test_dcp_token_sparse_mqa_d256(OnecatSession sess, OnecatStream st) {
  std::printf(
      "[RUN ] test_dcp_token_sparse_mqa_d256 (M=1/4/32, top_k=64/2048, "
      "dcp=1/2/4, FP16/FP8/INT8, FP64 ref + V100 timing)\n");
  constexpr int32_t kD = 256;
  constexpr int32_t kBs = 16;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

  std::mt19937 rng(20261218);
  std::uniform_real_distribution<float> dist(-0.65f, 0.65f);

  DevBuf<uint8_t> d_ws(sess, 16 * 1024 * 1024);
  CHECK_TRUE(d_ws.ptr != nullptr, "alloc token-sparse workspace");

  struct Case {
    const char* name;
    int32_t num_seqs;
    int32_t num_tokens;
    int32_t max_q_len;
    bool pass_token_to_seq;
    bool pass_query_pos;
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t top_k;
    int32_t topk_stride;
    int32_t dcp_size;
    int32_t q_is_ag;
    bool pass_lse_when_dcp1;
    OnecatKvCodec codec;
    int32_t base_seq_len;
  };

  const Case cases[] = {
      {"M1_tk64_dcp1_fp16_nolse", 1, 1, 1, true, true, 4, 1, 64, 64, 1, 0,
       false, ONECAT_KV_FP16, 256},
      {"M1_tk64_dcp1_fp16_lse", 1, 1, 1, false, true, 4, 1, 64, 64, 1, 0, true,
       ONECAT_KV_FP16, 256},
      {"M4_mtp3_tk2048_dcp4_fp16", 1, 4, 4, false, true, 4, 1, 2048, 2048, 4, 0,
       true, ONECAT_KV_FP16, 4096},
      {"M4_mtp3_tk2048_dcp4_fp8", 1, 4, 4, true, true, 4, 1, 2048, 2048, 4, 0,
       true, ONECAT_KV_FP8_E4M3, 4096},
      {"M4_mtp3_tk2048_dcp2_int8", 1, 4, 4, true, true, 4, 1, 2048, 2048, 2, 0,
       true, ONECAT_KV_INT8_PER_TOKEN_HEAD, 4096},
      {"M32_4seq_tk2048_dcp4_fp16", 4, 32, 8, true, true, 4, 1, 2048, 2112, 4,
       0, true, ONECAT_KV_FP16, 2600},
      {"M4_ag16h_tk2048_dcp4_fp8", 1, 4, 4, true, true, 4, 1, 2048, 2048, 4, 1,
       true, ONECAT_KV_FP8_E4M3, 4096},
      {"M2_gqa6x2_tk64_dcp2_fp16", 2, 2, 1, true, false, 6, 2, 64, 64, 2, 0,
       true, ONECAT_KV_FP16, 300},
      {"M2_empty_ranks_allneg1", 1, 2, 2, true, true, 4, 1, 64, 64, 4, 0, true,
       ONECAT_KV_FP16, 12},
  };

  for (const auto& tc : cases) {
    const int32_t dcp = tc.dcp_size;
    const int32_t num_q_groups = (tc.q_is_ag != 0 && dcp > 1) ? dcp : 1;
    const int32_t total_q_rows = num_q_groups * tc.num_tokens * tc.num_q_heads;
    const int32_t tk_stride = (tc.topk_stride > 0) ? tc.topk_stride : tc.top_k;

    std::vector<int32_t> h_seq_lens(tc.num_seqs);
    int32_t total_kv_toks = 0;
    int32_t max_blocks_per_seq = 0;
    for (int32_t s = 0; s < tc.num_seqs; ++s) {
      h_seq_lens[s] = std::max(1, tc.base_seq_len - s * 137);
      const int32_t blks = (h_seq_lens[s] + kBs - 1) / kBs;
      max_blocks_per_seq = std::max(max_blocks_per_seq, blks);
      total_kv_toks += h_seq_lens[s];
    }

    // Build non-monotonic permuted virtual block table across all sequences.
    int32_t total_seq_vblks = 0;
    for (int32_t s = 0; s < tc.num_seqs; ++s) {
      total_seq_vblks += (h_seq_lens[s] + kBs - 1) / kBs;
    }
    const int32_t usable_vblks = std::max(total_seq_vblks, dcp);
    const int32_t v_dummy = usable_vblks;
    const int32_t phys_usable = (usable_vblks + dcp - 1) / dcp;
    const int32_t p_dummy = phys_usable;
    const int32_t phys_total = p_dummy + 1;

    std::vector<int32_t> perm_vblks(usable_vblks);
    std::iota(perm_vblks.begin(), perm_vblks.end(), 0);
    std::shuffle(perm_vblks.begin(), perm_vblks.end(), rng);

    std::vector<int32_t> h_bt(
        static_cast<size_t>(tc.num_seqs) * max_blocks_per_seq, -1);
    std::vector<int32_t> h_vslots(total_kv_toks);
    std::vector<__half> h_k_in(static_cast<size_t>(total_kv_toks) *
                               tc.num_kv_heads * kD);
    std::vector<__half> h_v_in(static_cast<size_t>(total_kv_toks) *
                               tc.num_kv_heads * kD);
    for (auto& x : h_k_in) x = __float2half_rn(dist(rng));
    for (auto& x : h_v_in) x = __float2half_rn(dist(rng));

    int32_t vb_cursor = 0;
    int32_t tok_cursor = 0;
    for (int32_t s = 0; s < tc.num_seqs; ++s) {
      const int32_t blks = (h_seq_lens[s] + kBs - 1) / kBs;
      for (int32_t lb = 0; lb < blks; ++lb) {
        h_bt[static_cast<size_t>(s) * max_blocks_per_seq + lb] =
            perm_vblks[vb_cursor++];
      }
      for (int32_t p = 0; p < h_seq_lens[s]; ++p) {
        const int32_t vb =
            h_bt[static_cast<size_t>(s) * max_blocks_per_seq + (p / kBs)];
        h_vslots[tok_cursor++] = vb * kBs + (p % kBs);
      }
    }

    // Generate Q, token_to_seq, query_positions, and topk_tokens (with -1 / OOB / future guards).
    std::vector<__half> h_q(static_cast<size_t>(total_q_rows) * kD);
    for (auto& x : h_q) x = __float2half_rn(dist(rng));

    std::vector<int32_t> h_t2s(tc.num_tokens);
    std::vector<int32_t> h_qpos(tc.num_tokens);
    std::vector<int32_t> h_topk(static_cast<size_t>(tc.num_tokens) * tk_stride,
                                -1);
    const bool is_empty_case =
        (std::strcmp(tc.name, "M2_empty_ranks_allneg1") == 0);
    for (int32_t t = 0; t < tc.num_tokens; ++t) {
      const int32_t sid =
          (tc.max_q_len > 0) ? (t / tc.max_q_len) : std::min(t, tc.num_seqs - 1);
      h_t2s[t] = sid;
      const int32_t slen = h_seq_lens[sid];
      const int32_t q_off = (tc.max_q_len > 0) ? (t % tc.max_q_len) : 0;
      const int32_t qpos =
          std::max(0, slen - std::max(1, tc.max_q_len) + q_off);
      h_qpos[t] = qpos;

      if (is_empty_case && t == 1) {
        // Leave all entries -1 (0 valid tokens across ALL ranks!).
        continue;
      }
      const int32_t valid_budget = std::min(tc.top_k, slen);
      std::vector<int32_t> pool(slen);
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int32_t j = 0; j < tc.top_k; ++j) {
        if (j % 19 == 3) {
          h_topk[static_cast<size_t>(t) * tk_stride + j] = -1;  // -1 padded
        } else if (j % 37 == 5) {
          h_topk[static_cast<size_t>(t) * tk_stride + j] =
              slen + 7;  // OOB >= seq_len
        } else if (tc.pass_query_pos && (j % 29 == 7) && (qpos + 1 < slen)) {
          h_topk[static_cast<size_t>(t) * tk_stride + j] =
              qpos + 1;  // future causal token (must be masked!)
        } else if (j < valid_budget) {
          h_topk[static_cast<size_t>(t) * tk_stride + j] = pool[j];
        } else {
          h_topk[static_cast<size_t>(t) * tk_stride + j] = -1;
        }
      }
      // Guarantee at least one valid in-bounds causal token for non-empty rows.
      if (tc.top_k > 0) {
        h_topk[static_cast<size_t>(t) * tk_stride + 0] =
            std::min(qpos, slen - 1);
      }
    }

    // Upload common inputs and populate per-rank sharded KV caches via
    // onecat_attn_dcp_map_slots + onecat_qk_norm_rope_kv_write!
    DevBuf<__half> d_q(sess, h_q.size());
    DevBuf<__half> d_k_in(sess, h_k_in.size());
    DevBuf<__half> d_v_in(sess, h_v_in.size());
    DevBuf<int32_t> d_vslots(sess, h_vslots.size());
    DevBuf<int32_t> d_pslots(sess, h_vslots.size());
    DevBuf<int32_t> d_bt(sess, h_bt.size());
    DevBuf<int32_t> d_sl(sess, h_seq_lens.size());
    DevBuf<int32_t> d_t2s(sess, h_t2s.size());
    DevBuf<int32_t> d_qpos(sess, h_qpos.size());
    DevBuf<int32_t> d_topk(sess, h_topk.size());
    CHECK_TRUE(d_q.upload(h_q, st) && d_k_in.upload(h_k_in, st) &&
                   d_v_in.upload(h_v_in, st) && d_vslots.upload(h_vslots, st) &&
                   d_bt.upload(h_bt, st) && d_sl.upload(h_seq_lens, st) &&
                   d_t2s.upload(h_t2s, st) && d_qpos.upload(h_qpos, st) &&
                   d_topk.upload(h_topk, st),
               "upload token-sparse inputs");

    const size_t elem_bytes = (tc.codec == ONECAT_KV_FP16) ? 2u : 1u;
    const size_t kv_cache_bytes = static_cast<size_t>(phys_total) * kBs *
                                  tc.num_kv_heads * kD * elem_bytes;
    const size_t scale_elems =
        static_cast<size_t>(phys_total) * kBs * tc.num_kv_heads;
    const bool has_scales = (tc.codec != ONECAT_KV_FP16);

    const size_t o_slice_bytes = static_cast<size_t>(tc.num_tokens) *
                                 tc.num_q_heads * kD * sizeof(__half);
    const size_t lse_slice_bytes =
        static_cast<size_t>(tc.num_tokens) * tc.num_q_heads * sizeof(float);
    const size_t slot_bytes =
        ((o_slice_bytes + lse_slice_bytes + 15u) / 16u) * 16u;
    const size_t per_rank_out_bytes =
        (tc.q_is_ag != 0 && dcp > 1) ? (static_cast<size_t>(dcp) * slot_bytes)
                                     : o_slice_bytes;

    // Host copies of GPU-written KV caches for exact FP64 reference.
    std::vector<std::vector<uint8_t>> h_kc(dcp), h_vc(dcp);
    std::vector<std::vector<float>> h_ks(dcp), h_vs(dcp);

    // Per-rank contiguous (out, lse) outputs on GPU for combine.
    DevBuf<uint8_t> d_all_out_lse(
        sess, static_cast<size_t>(dcp) *
                  ((tc.q_is_ag != 0 && dcp > 1) ? per_rank_out_bytes
                                                : slot_bytes));
    DevBuf<__half> d_flat_out(sess, static_cast<size_t>(dcp) * tc.num_tokens *
                                        tc.num_q_heads * kD);
    DevBuf<float> d_flat_lse(sess, static_cast<size_t>(dcp) * tc.num_tokens *
                                       tc.num_q_heads);

    for (int32_t dr = 0; dr < dcp; ++dr) {
      DevBuf<uint8_t> d_kc(sess, kv_cache_bytes);
      DevBuf<uint8_t> d_vc(sess, kv_cache_bytes);
      DevBuf<float> d_ks(sess, has_scales ? scale_elems : 1u);
      DevBuf<float> d_vs(sess, has_scales ? scale_elems : 1u);
      CHECK_OK(onecat_memset_async(d_kc.ptr, 0, kv_cache_bytes, st));
      CHECK_OK(onecat_memset_async(d_vc.ptr, 0, kv_cache_bytes, st));
      if (has_scales) {
        CHECK_OK(
            onecat_memset_async(d_ks.ptr, 0, scale_elems * sizeof(float), st));
        CHECK_OK(
            onecat_memset_async(d_vs.ptr, 0, scale_elems * sizeof(float), st));
      }

      const int32_t* write_slots = d_vslots.ptr;
      if (dcp > 1) {
        OnecatDcpSlotMapDesc sm{};
        sm.virtual_slots = d_vslots.ptr;
        sm.phys_slots = d_pslots.ptr;
        sm.num_tokens = total_kv_toks;
        sm.block_size = kBs;
        sm.dcp_size = dcp;
        sm.dcp_rank = dr;
        sm.virtual_dummy_block = v_dummy;
        sm.phys_dummy_block = p_dummy;
        CHECK_OK(onecat_attn_dcp_map_slots(&sm, st));
        write_slots = d_pslots.ptr;
      }

      // Restore d_k_in before KV write (qk_norm_rope_kv_write is in-place on k).
      CHECK_TRUE(d_k_in.upload(h_k_in, st), "reset k_in");
      OnecatQkNormRopeKvDesc wr{};
      wr.q = nullptr;
      wr.k = d_k_in.ptr;
      wr.v = d_v_in.ptr;
      wr.slot_mapping = write_slots;
      wr.k_cache = d_kc.ptr;
      wr.v_cache = d_vc.ptr;
      wr.k_scales = has_scales ? d_ks.ptr : nullptr;
      wr.v_scales = has_scales ? d_vs.ptr : nullptr;
      wr.num_tokens = total_kv_toks;
      wr.num_q_heads = 0;
      wr.num_kv_heads = tc.num_kv_heads;
      wr.head_dim = kD;
      wr.rotary_dim = 0;
      wr.block_size = kBs;
      wr.rms_eps = 1e-6f;
      wr.kv_codec = tc.codec;
      CHECK_OK(onecat_qk_norm_rope_kv_write(&wr, st));

      CHECK_TRUE(d_kc.download(h_kc[dr], st) && d_vc.download(h_vc[dr], st),
                 "dl sharded kv");
      if (has_scales) {
        CHECK_TRUE(d_ks.download(h_ks[dr], st) && d_vs.download(h_vs[dr], st),
                   "dl sharded scales");
      }

      OnecatDcpTokenSparseMqaDesc td{};
      td.q = d_q.ptr;
      td.k_cache = d_kc.ptr;
      td.v_cache = d_vc.ptr;
      td.k_scales = has_scales ? d_ks.ptr : nullptr;
      td.v_scales = has_scales ? d_vs.ptr : nullptr;
      td.block_table = d_bt.ptr;
      td.topk_tokens = d_topk.ptr;
      td.token_to_seq = tc.pass_token_to_seq ? d_t2s.ptr : nullptr;
      td.seq_lens = d_sl.ptr;
      td.query_positions = tc.pass_query_pos ? d_qpos.ptr : nullptr;
      if (tc.q_is_ag != 0 && dcp > 1) {
        uint8_t* rank_base =
            d_all_out_lse.ptr + static_cast<size_t>(dr) * per_rank_out_bytes;
        td.out_local = rank_base;
        td.lse_local = reinterpret_cast<float*>(rank_base + o_slice_bytes);
        td.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
      } else {
        td.out_local =
            d_flat_out.ptr + static_cast<size_t>(dr) * tc.num_tokens *
                                 tc.num_q_heads * kD;
        td.lse_local =
            (dcp == 1 && !tc.pass_lse_when_dcp1)
                ? nullptr
                : (d_flat_lse.ptr +
                   static_cast<size_t>(dr) * tc.num_tokens * tc.num_q_heads);
        td.peer_stride_bytes = 0;
      }
      td.workspace = d_ws.ptr;
      td.workspace_bytes = d_ws.count;
      td.num_seqs = tc.num_seqs;
      td.num_tokens = tc.num_tokens;
      td.max_q_len = tc.max_q_len;
      td.top_k = tc.top_k;
      td.topk_stride = tc.topk_stride;
      td.max_blocks_per_seq = max_blocks_per_seq;
      td.num_q_heads = tc.num_q_heads;
      td.num_kv_heads = tc.num_kv_heads;
      td.head_dim = kD;
      td.block_size = kBs;
      td.dcp_size = dcp;
      td.dcp_rank = dr;
      td.virtual_dummy_block = v_dummy;
      td.phys_dummy_block = p_dummy;
      td.q_is_ag_layout = tc.q_is_ag;
      td.softmax_scale = scale;
      td.kv_codec = tc.codec;
      CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&td, st));
      CHECK_OK(onecat_stream_sync(st));
    }

    // For empty-rank test, verify ranks with 0 owned tokens emitted exact -INF LSE.
    if (is_empty_case) {
      std::vector<float> h_lse_all;
      CHECK_TRUE(d_flat_lse.download(h_lse_all, st), "dl empty-rank lse");
      const int32_t owner_blk0 = h_bt[0] % dcp;
      for (int32_t dr = 0; dr < dcp; ++dr) {
        for (int32_t h = 0; h < tc.num_q_heads; ++h) {
          const float l0 =
              h_lse_all[(dr * tc.num_tokens + 0) * tc.num_q_heads + h];
          const float l1 =
              h_lse_all[(dr * tc.num_tokens + 1) * tc.num_q_heads + h];
          if (dr != owner_blk0) {
            CHECK_TRUE(std::isinf(l0) && l0 < 0.0f,
                       "empty DCP rank must emit -INFINITY LSE");
          } else {
            CHECK_TRUE(std::isfinite(l0), "owner DCP rank must emit finite LSE");
          }
          CHECK_TRUE(std::isinf(l1) && l1 < 0.0f,
                     "all-(-1) token must emit -INFINITY LSE on every rank");
        }
      }
    }

    // Combine across DCP shards via onecat_attn_dcp_lse_combine (when dcp > 1).
    std::vector<__half> h_got(static_cast<size_t>(total_q_rows) * kD);
    std::vector<float> h_lse_dcp1;
    if (dcp == 1) {
      CHECK_OK(onecat_memcpy_d2h_async(h_got.data(), d_flat_out.ptr,
                                       h_got.size() * sizeof(__half), st));
      if (tc.pass_lse_when_dcp1) {
        h_lse_dcp1.resize(static_cast<size_t>(tc.num_tokens) * tc.num_q_heads);
        CHECK_OK(onecat_memcpy_d2h_async(h_lse_dcp1.data(), d_flat_lse.ptr,
                                         h_lse_dcp1.size() * sizeof(float), st));
      }
      CHECK_OK(onecat_stream_sync(st));
    } else if (tc.q_is_ag == 0) {
      DevBuf<__half> d_comb(sess, static_cast<size_t>(tc.num_tokens) *
                                      tc.num_q_heads * kD);
      OnecatDcpLseCombineDesc cd{};
      cd.out_partials = d_flat_out.ptr;
      cd.lse_partials = d_flat_lse.ptr;
      cd.output = d_comb.ptr;
      cd.peer_stride_bytes = 0;  // contiguous [dcp, M, Hq, D] / [dcp, M, Hq]
      cd.num_tokens = tc.num_tokens;
      cd.num_q_heads = tc.num_q_heads;
      cd.head_dim = kD;
      cd.num_shards = dcp;
      CHECK_OK(onecat_attn_dcp_lse_combine(&cd, st));
      CHECK_TRUE(d_comb.download(h_got, st), "dl combined flat output");
    } else {
      DevBuf<__half> d_comb(sess, static_cast<size_t>(tc.num_tokens) *
                                      tc.num_q_heads * kD);
      for (int32_t sr = 0; sr < dcp; ++sr) {
        const uint8_t* base_sr =
            d_all_out_lse.ptr + static_cast<size_t>(sr) * slot_bytes;
        OnecatDcpLseCombineDesc cd{};
        cd.out_partials = base_sr;
        cd.lse_partials = reinterpret_cast<const float*>(base_sr + o_slice_bytes);
        cd.output = d_comb.ptr;
        cd.peer_stride_bytes = static_cast<int64_t>(per_rank_out_bytes);
        cd.num_tokens = tc.num_tokens;
        cd.num_q_heads = tc.num_q_heads;
        cd.head_dim = kD;
        cd.num_shards = dcp;
        CHECK_OK(onecat_attn_dcp_lse_combine(&cd, st));
        std::vector<__half> h_sr;
        CHECK_TRUE(d_comb.download(h_sr, st), "dl combined AG slice");
        std::copy(h_sr.begin(), h_sr.end(),
                  h_got.begin() + static_cast<size_t>(sr) * tc.num_tokens *
                                      tc.num_q_heads * kD);
      }
    }

    // Independent exact CPU FP64 softmax reference over dequantized sharded KV.
    auto dequant_kv_elem = [&](int32_t owner_r, int64_t slot_h, int32_t d,
                               bool is_v) -> double {
      const auto& buf = is_v ? h_vc[owner_r] : h_kc[owner_r];
      const size_t elem_idx = static_cast<size_t>(slot_h) * kD + d;
      if (tc.codec == ONECAT_KV_FP16) {
        __half hv;
        std::memcpy(&hv, &buf[elem_idx * 2], 2);
        return static_cast<double>(__half2float(hv));
      }
      const float sc = is_v ? h_vs[owner_r][slot_h] : h_ks[owner_r][slot_h];
      if (tc.codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        return static_cast<double>(static_cast<int8_t>(buf[elem_idx])) *
               static_cast<double>(sc);
      }
      return static_cast<double>(host_fp8_e4m3fn_to_f32(buf[elem_idx])) *
             static_cast<double>(sc);
    };

    const int32_t q_per_kv = tc.num_q_heads / tc.num_kv_heads;
    std::vector<double> got_all, ref_all;
    got_all.reserve(h_got.size());
    ref_all.reserve(h_got.size());
    double worst_abs = 0.0;
    double worst_lse = 0.0;
    int32_t nans = 0;

    for (int32_t sr = 0; sr < num_q_groups; ++sr) {
      for (int32_t t = 0; t < tc.num_tokens; ++t) {
        const int32_t sid = h_t2s[t];
        const int32_t slen = h_seq_lens[sid];
        const int32_t kv_limit =
            tc.pass_query_pos ? std::min(slen, std::max(0, h_qpos[t] + 1))
                              : slen;
        for (int32_t h = 0; h < tc.num_q_heads; ++h) {
          const int32_t kvh = h / q_per_kv;
          const size_t row =
              (static_cast<size_t>(sr) * tc.num_tokens + t) * tc.num_q_heads + h;
          struct OwnerSlot {
            int32_t owner;
            int64_t slot_h;
          };
          std::vector<double> scores;
          std::vector<OwnerSlot> owners_slots;
          double m = -std::numeric_limits<double>::infinity();
          for (int32_t j = 0; j < tc.top_k; ++j) {
            const int32_t pos = h_topk[static_cast<size_t>(t) * tk_stride + j];
            if (pos < 0 || pos >= kv_limit) continue;
            const int32_t lb = pos / kBs;
            const int32_t off = pos % kBs;
            const int32_t vb =
                h_bt[static_cast<size_t>(sid) * max_blocks_per_seq + lb];
            if (vb < 0) continue;
            const int32_t owner_r = (dcp == 1) ? 0 : (vb % dcp);
            const int32_t pb = (dcp == 1) ? vb : (vb / dcp);
            const int64_t slot_h =
                (static_cast<int64_t>(pb) * kBs + off) * tc.num_kv_heads + kvh;
            double dot = 0.0;
            for (int32_t d = 0; d < kD; ++d) {
              const double qv =
                  static_cast<double>(__half2float(h_q[row * kD + d]));
              dot += qv * dequant_kv_elem(owner_r, slot_h, d, false);
            }
            const double s = dot * static_cast<double>(scale);
            m = std::max(m, s);
            scores.push_back(s);
            owners_slots.push_back({owner_r, slot_h});
          }

          std::vector<double> ref(kD, 0.0);
          double lse_ref = -std::numeric_limits<double>::infinity();
          if (!scores.empty()) {
            double l = 0.0;
            for (size_t idx = 0; idx < scores.size(); ++idx) {
              const double w = std::exp(scores[idx] - m);
              l += w;
              for (int32_t d = 0; d < kD; ++d) {
                ref[d] += w * dequant_kv_elem(owners_slots[idx].owner,
                                              owners_slots[idx].slot_h, d, true);
              }
            }
            for (int32_t d = 0; d < kD; ++d) ref[d] /= l;
            lse_ref = m + std::log(l);
          }

          if (dcp == 1 && tc.pass_lse_when_dcp1) {
            const float lg = h_lse_dcp1[row];
            if (std::isfinite(lse_ref)) {
              worst_lse = std::max(worst_lse, std::abs(double(lg) - lse_ref));
            } else {
              CHECK_TRUE(std::isinf(lg) && lg < 0.0f, "empty lse == -INF");
            }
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
    }

    const double cos = cosine_similarity(got_all, ref_all);
    std::printf(
        "       %-28s max_abs=%.3e cos=%.6f lse_err=%.3e nans=%d\n", tc.name,
        worst_abs, cos, worst_lse, nans);
    CHECK_TRUE(nans == 0, "token-sparse MQA produced NaN/Inf");
    CHECK_TRUE(worst_abs < 2.0e-3,
               "token-sparse MQA max_abs vs CPU FP64 < 2e-3");
    CHECK_TRUE(cos > 0.99998, "token-sparse MQA cosine vs CPU FP64 > 0.99998");
    CHECK_TRUE(worst_lse < 1.0e-3, "token-sparse MQA LSE vs CPU FP64 < 1e-3");
  }

  // Negative / edge API checks: num_tokens == 0 -> ONECAT_OK; head_dim != 256 -> UNSUPPORTED.
  {
    OnecatDcpTokenSparseMqaDesc empty_d{};
    empty_d.num_tokens = 0;
    CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&empty_d, st));

    DevBuf<uint8_t> d_tiny(sess, 64);
    OnecatDcpTokenSparseMqaDesc bad_d{};
    bad_d.q = d_tiny.ptr;
    bad_d.k_cache = d_tiny.ptr;
    bad_d.v_cache = d_tiny.ptr;
    bad_d.block_table = reinterpret_cast<const int32_t*>(d_tiny.ptr);
    bad_d.topk_tokens = reinterpret_cast<const int32_t*>(d_tiny.ptr);
    bad_d.seq_lens = reinterpret_cast<const int32_t*>(d_tiny.ptr);
    bad_d.out_local = d_tiny.ptr;
    bad_d.num_seqs = 1;
    bad_d.num_tokens = 1;
    bad_d.top_k = 1;
    bad_d.max_blocks_per_seq = 1;
    bad_d.num_q_heads = 4;
    bad_d.num_kv_heads = 1;
    bad_d.head_dim = 128;
    bad_d.block_size = 16;
    bad_d.dcp_size = 1;
    bad_d.dcp_rank = 0;
    bad_d.kv_codec = ONECAT_KV_FP16;
    CHECK_TRUE(onecat_attn_dcp_token_sparse_mqa(&bad_d, st) ==
                   ONECAT_ERR_UNSUPPORTED,
               "head_dim=128 must fail closed with ONECAT_ERR_UNSUPPORTED");
  }

  // V100 Latency Microbenchmark: M=4 (MTP3), top_k=2048, dcp_size=4, D=256.
  {
    constexpr int32_t kM = 4;
    constexpr int32_t kTopK = 2048;
    constexpr int32_t kDcp = 4;
    constexpr int32_t kSeqLen = 131072;  // 128K context!
    constexpr int32_t kVBlks = kSeqLen / kBs;
    constexpr int32_t kPBlks = kVBlks / kDcp + 1;

    std::vector<int32_t> h_bt(kVBlks);
    for (int32_t b = 0; b < kVBlks; ++b) h_bt[b] = b;
    std::vector<int32_t> h_sl = {kSeqLen};
    std::vector<int32_t> h_t2s(kM, 0);
    std::vector<int32_t> h_qpos = {kSeqLen - 4, kSeqLen - 3, kSeqLen - 2,
                                   kSeqLen - 1};
    // Realistic MTP3 top-2048 indices spread across 128K context (~90% shared).
    std::vector<int32_t> h_tk(kM * kTopK);
    for (int32_t j = 0; j < kTopK; ++j) {
      const int32_t base_pos = (j * 63) % (kSeqLen - 16);
      for (int32_t t = 0; t < kM; ++t) {
        h_tk[t * kTopK + j] = (j < 1850) ? base_pos : ((base_pos + t * 37) % kSeqLen);
      }
    }
    DevBuf<__half> d_qb(sess, kDcp * kM * 4 * kD);
    DevBuf<uint8_t> d_kcb(sess, static_cast<size_t>(kPBlks) * kBs * kD * 2);
    DevBuf<uint8_t> d_vcb(sess, static_cast<size_t>(kPBlks) * kBs * kD * 2);
    DevBuf<float> d_ksb(sess, static_cast<size_t>(kPBlks) * kBs);
    DevBuf<float> d_vsb(sess, static_cast<size_t>(kPBlks) * kBs);
    DevBuf<int32_t> d_btb(sess, h_bt.size()), d_slb(sess, 1), d_t2sb(sess, kM),
        d_qposb(sess, kM), d_tkb(sess, h_tk.size());
    DevBuf<__half> d_ob(sess, kDcp * kM * 4 * kD);
    DevBuf<float> d_lb(sess, kDcp * kM * 4);
    CHECK_OK(onecat_memset_async(d_qb.ptr, 0, d_qb.count * 2, st));
    CHECK_OK(onecat_memset_async(d_kcb.ptr, 0, d_kcb.count, st));
    CHECK_OK(onecat_memset_async(d_vcb.ptr, 0, d_vcb.count, st));
    CHECK_OK(onecat_memset_async(d_ksb.ptr, 0, d_ksb.count * 4, st));
    CHECK_OK(onecat_memset_async(d_vsb.ptr, 0, d_vsb.count * 4, st));
    CHECK_TRUE(d_btb.upload(h_bt, st) && d_slb.upload(h_sl, st) &&
                   d_t2sb.upload(h_t2s, st) && d_qposb.upload(h_qpos, st) &&
                   d_tkb.upload(h_tk, st),
               "upload bench tensors");

    auto run_bench = [&](const char* label, OnecatKvCodec codec,
                         int32_t q_ag) -> bool {
      OnecatDcpTokenSparseMqaDesc bd{};
      bd.q = d_qb.ptr;
      bd.k_cache = d_kcb.ptr;
      bd.v_cache = d_vcb.ptr;
      bd.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ksb.ptr;
      bd.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vsb.ptr;
      bd.block_table = d_btb.ptr;
      bd.topk_tokens = d_tkb.ptr;
      bd.token_to_seq = d_t2sb.ptr;
      bd.seq_lens = d_slb.ptr;
      bd.query_positions = d_qposb.ptr;
      bd.out_local = d_ob.ptr;
      bd.lse_local = d_lb.ptr;
      bd.workspace = d_ws.ptr;
      bd.workspace_bytes = d_ws.count;
      bd.num_seqs = 1;
      bd.num_tokens = kM;
      bd.max_q_len = kM;
      bd.top_k = kTopK;
      bd.topk_stride = kTopK;
      bd.max_blocks_per_seq = kVBlks;
      bd.num_q_heads = 4;
      bd.num_kv_heads = 1;
      bd.head_dim = kD;
      bd.block_size = kBs;
      bd.dcp_size = kDcp;
      bd.dcp_rank = 0;
      bd.virtual_dummy_block = -1;
      bd.phys_dummy_block = -1;
      bd.q_is_ag_layout = q_ag;
      bd.softmax_scale = scale;
      bd.kv_codec = codec;

      constexpr int kWarm = 20;
      constexpr int kIters = 200;
      for (int i = 0; i < kWarm; ++i) {
        CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&bd, st));
      }
      CHECK_OK(onecat_stream_sync(st));

      OnecatEvent ev0 = nullptr, ev1 = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &ev0));
      CHECK_OK(onecat_event_create(sess, true, &ev1));
      CHECK_OK(onecat_event_record(ev0, st));
      for (int i = 0; i < kIters; ++i) {
        CHECK_OK(onecat_attn_dcp_token_sparse_mqa(&bd, st));
      }
      CHECK_OK(onecat_event_record(ev1, st));
      CHECK_OK(onecat_event_sync(ev1));
      float total_us = 0.0f;
      CHECK_OK(onecat_event_elapsed_us(ev0, ev1, &total_us));
      onecat_event_destroy(ev0);
      onecat_event_destroy(ev1);
      const float avg_us = total_us / static_cast<float>(kIters);
      std::printf("       [BENCH] %-34s %.2f us/layer (8 layers = %.3f ms)\n",
                  label, avg_us, avg_us * 8.0f * 1e-3f);
      return true;
    };

    if (!run_bench("M=4 Hq=4  tk=2048 dcp=4 FP16 (128K)", ONECAT_KV_FP16, 0))
      return false;
    if (!run_bench("M=4 Hq=4  tk=2048 dcp=4 FP8  (128K)", ONECAT_KV_FP8_E4M3, 0))
      return false;
    if (!run_bench("M=4 Hq=16 tk=2048 dcp=4 FP8  (AG4)", ONECAT_KV_FP8_E4M3, 1))
      return false;
  }

  return true;
}

// ============================================================================
// Test 18: Sampler Edge-Case Temperatures (+Inf with -Inf Grammar Mask, NaN,
//          Subnormal 1e-42f) & Rejection Sampler Scalar draft_probs Guard
// ============================================================================

bool test_sampler_edge_temps_and_rejection_guard(OnecatSession sess,
                                                 OnecatStream st) {
  std::printf(
      "[RUN ] Test 18: sampler edge temps (+Inf/-Inf mask, NaN, 1e-42f) & "
      "rejection draft_probs guard\n");
  constexpr int32_t kV = 256;
  constexpr int32_t kTopLp = 4;
  const int32_t allowed[4] = {17, 42, 99, 200};
  const float inf_f = std::numeric_limits<float>::infinity();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const uint16_t neg_inf_h_bits = 0xFC00u;
  __half neg_inf_h{};
  std::memcpy(&neg_inf_h, &neg_inf_h_bits, sizeof(neg_inf_h));

  // Part A: temp = +Inf with -Inf grammar mask (both FP16 & FP32) never emits masked token 0.
  for (bool is_fp32 : {false, true}) {
    constexpr int32_t kB = 4;
    std::vector<float> h_f32(static_cast<size_t>(kB) * kV, -inf_f);
    std::vector<__half> h_f16(static_cast<size_t>(kB) * kV, neg_inf_h);
    for (int32_t b = 0; b < kB; ++b) {
      for (int i = 0; i < 4; ++i) {
        const float lv = 1.0f + 0.5f * static_cast<float>(i);
        h_f32[static_cast<size_t>(b) * kV + allowed[i]] = lv;
        h_f16[static_cast<size_t>(b) * kV + allowed[i]] = __float2half_rn(lv);
      }
    }
    std::vector<float> h_temps(kB, inf_f);
    DevBuf<float> d_lf32(sess, h_f32.size());
    DevBuf<__half> d_lf16(sess, h_f16.size());
    DevBuf<float> d_t(sess, kB), d_lp(sess, kB), d_tlpv(sess, kB * kTopLp);
    DevBuf<int32_t> d_out(sess, kB), d_tlpi(sess, kB * kTopLp);
    CHECK_TRUE(d_lf32.upload(h_f32, st) && d_lf16.upload(h_f16, st) &&
                   d_t.upload(h_temps, st),
               "upload +Inf temp sampler inputs");

    for (uint64_t step = 0; step < 16; ++step) {
      OnecatSampleDesc sd{};
      sd.logits = is_fp32 ? static_cast<const void*>(d_lf32.ptr)
                          : static_cast<const void*>(d_lf16.ptr);
      sd.out_token_ids = d_out.ptr;
      sd.temperatures = d_t.ptr;
      sd.out_token_logprobs = d_lp.ptr;
      sd.out_top_logprob_vals = d_tlpv.ptr;
      sd.out_top_logprob_ids = d_tlpi.ptr;
      sd.seed = 0x51A5EEDULL;
      sd.step_offset = step;
      sd.batch_size = kB;
      sd.vocab_size = kV;
      sd.top_logprobs_n = kTopLp;
      sd.logits_fp32 = is_fp32;
      CHECK_OK(onecat_sample_tokens(&sd, st));

      std::vector<int32_t> got_tok, got_tlpi;
      std::vector<float> got_lp, got_tlpv;
      CHECK_TRUE(d_out.download(got_tok, st) && d_lp.download(got_lp, st) &&
                     d_tlpv.download(got_tlpv, st) &&
                     d_tlpi.download(got_tlpi, st),
                 "download +Inf temp sampler outputs");
      const float exp_lp = -std::log(4.0f);
      for (int32_t b = 0; b < kB; ++b) {
        const bool in_allowed =
            (got_tok[b] == allowed[0] || got_tok[b] == allowed[1] ||
             got_tok[b] == allowed[2] || got_tok[b] == allowed[3]);
        CHECK_TRUE(in_allowed,
                   "temp=+Inf with -Inf grammar mask must never emit masked token 0");
        CHECK_TRUE(std::isfinite(got_lp[b]) &&
                       std::fabs(got_lp[b] - exp_lp) < 1e-3f,
                   "temp=+Inf logprob must equal -log(N_unmasked)");
      }
      for (float v : got_tlpv) {
        CHECK_TRUE(!std::isnan(v), "temp=+Inf top_logprobs must not contain NaN");
      }
    }

    // Part B: temp = NaN and subnormal temp = 1e-42f cleanly use greedy path with finite logprobs.
    constexpr int32_t kB2 = 2;
    std::vector<float> h2_f32(static_cast<size_t>(kB2) * kV, -2.0f);
    std::vector<__half> h2_f16(static_cast<size_t>(kB2) * kV,
                               __float2half_rn(-2.0f));
    h2_f32[0] = -inf_f;
    h2_f16[0] = neg_inf_h;
    h2_f32[73] = 6.0f;
    h2_f16[73] = __float2half_rn(6.0f);
    h2_f32[kV + 0] = -inf_f;
    h2_f16[kV + 0] = neg_inf_h;
    h2_f32[kV + 129] = 6.0f;
    h2_f16[kV + 129] = __float2half_rn(6.0f);

    std::vector<float> h2_t = {nan_f, 1e-42f};
    DevBuf<float> d2_f32(sess, h2_f32.size()), d2_t(sess, kB2), d2_lp(sess, kB2);
    DevBuf<__half> d2_f16(sess, h2_f16.size());
    DevBuf<int32_t> d2_out(sess, kB2);
    CHECK_TRUE(d2_f32.upload(h2_f32, st) && d2_f16.upload(h2_f16, st) &&
                   d2_t.upload(h2_t, st),
               "upload NaN/subnormal temp inputs");
    OnecatSampleDesc sd2{};
    sd2.logits = is_fp32 ? static_cast<const void*>(d2_f32.ptr)
                         : static_cast<const void*>(d2_f16.ptr);
    sd2.out_token_ids = d2_out.ptr;
    sd2.temperatures = d2_t.ptr;
    sd2.out_token_logprobs = d2_lp.ptr;
    sd2.seed = 42ULL;
    sd2.step_offset = 1ULL;
    sd2.batch_size = kB2;
    sd2.vocab_size = kV;
    sd2.logits_fp32 = is_fp32;
    CHECK_OK(onecat_sample_tokens(&sd2, st));

    std::vector<int32_t> got_tok2;
    std::vector<float> got_lp2;
    CHECK_TRUE(d2_out.download(got_tok2, st) && d2_lp.download(got_lp2, st),
               "download NaN/subnormal temp outputs");
    CHECK_TRUE(got_tok2[0] == 73 && std::isfinite(got_lp2[0]),
               "temp=NaN must fall back to greedy with finite logprob");
    CHECK_TRUE(got_tok2[1] == 129 && std::isfinite(got_lp2[1]),
               "subnormal temp=1e-42f must fall back to greedy with finite logprob");
  }

  // Part C: onecat_spec_rejection_sample_topk rejects biased scalar draft_probs != NULL.
  {
    DevBuf<uint32_t> d_pk(sess, 16);
    DevBuf<int32_t> d_dr(sess, 1), d_ac(sess, 1), d_at(sess, 2);
    DevBuf<float> d_dp(sess, 1);
    OnecatSpecRejectionTopkDesc rd{};
    rd.gathered_packed = d_pk.ptr;
    rd.draft_tokens = d_dr.ptr;
    rd.draft_probs = d_dp.ptr;
    rd.out_accepted_counts = d_ac.ptr;
    rd.out_accepted_tokens = d_at.ptr;
    rd.tp_size = 1;
    rd.num_seqs = 1;
    rd.verify_k = 2;
    rd.k = 4;
    CHECK_TRUE(onecat_spec_rejection_sample_topk(&rd, st) ==
                   ONECAT_ERR_UNSUPPORTED,
               "spec_rejection_sample_topk must reject non-null scalar draft_probs");
  }
  std::printf(
      "       [PASS] sampler edge temps (+Inf/-Inf mask, NaN, 1e-42f) & "
      "rejection guard\n");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const bool tq4_only = (argc > 1 && std::strcmp(argv[1], "--tq4-only") == 0);
  const bool dcp_sparse_only =
      (argc > 1 && std::strcmp(argv[1], "--dcp-sparse-only") == 0);
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_attn_ssm_spec.\n");
    return 0;
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  bool ok = true;
  if (tq4_only) {
    ok &= test_tq4_nc_kv_and_qsa_attention(sess, st);
  } else if (dcp_sparse_only) {
    ok &= test_dcp_token_sparse_mqa_d256(sess, st);
  } else {
    ok &= test_rope_init_fp64_cache(sess, st);
    ok &= test_qk_norm_rope_kv_write(sess, st);
    ok &= test_qk_norm_mrope_kv_write(sess, st);
    ok &= test_paged_attention_all(sess, st);
    ok &= test_qsa_index_score(sess, st);
    ok &= test_gdn_split_and_forward(sess, st);
    ok &= test_gdn_spec_verify(sess, st);
    ok &= test_gdn_verify_3in1_f32_scratch(sess, st);
    ok &= test_gdn_chunked_wy_prefill(sess, st);
    ok &= test_argmax_and_sampler(sess, st);
    ok &= test_tp_argmax_split_concat(sess, st);
    ok &= test_penalties_mask_topk_and_spec_rejection(sess, st);
    ok &= test_decode_ring_advance(sess, st);
    ok &= test_qsa_batched_b1_to_16_and_dflash_g4(sess, st);
    ok &= test_dcp_sharded_attention_and_lse_combine(sess, st);
    ok &= test_seeds_minp_and_full_vocab_logprobs(sess, st);
    ok &= test_tq4_nc_kv_and_qsa_attention(sess, st);
    ok &= test_dcp_token_sparse_mqa_d256(sess, st);
    ok &= test_sampler_edge_temps_and_rejection_guard(sess, st);
  }

  onecat_session_destroy(sess);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "[SUMMARY] test_attn_ssm_spec FAILED (%d failures)\n",
                 g_failures);
    return 1;
  }
  std::printf("[SUMMARY] test_attn_ssm_spec: ALL TESTS PASSED!\n");
  return 0;
}
