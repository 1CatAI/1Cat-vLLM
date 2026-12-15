// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — SM70 Normal-Path Cross-Chunk / Cross-M Numerical Contract CTest.
//
// Enforces tight operator-level numerical error bounds across the 4 production
// prefill operator pairs exercised when prefix caching shifts chunk boundaries
// (e.g. cold 1024+48 vs warm 1008+64 on Hybrid GDN + INT8/FP16 KV models):
//   1. Comm AR+RMSNorm : h5120_SP (M=1024) vs 1stage_push (M=64) + 128x TP2 invariance
//   2. PagedAttn D=256 : v37 (q=64, kv=1072) vs bm96_bn32 (q=48, kv=1072) [INT8 & FP16]
//   3. GDN WY C=64     : (1024+48) vs (1008+64) vs sequential FP32 reference
//   4. NVFP4 QPN2 GEMM : dequant+cuBLASLt (M=1024) vs dense_tiled_hmma (M=64)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

namespace {

int g_failures = 0;

#define EXPECT_OK(expr)                                                     \
  do {                                                                      \
    OnecatStatus _st = (expr);                                              \
    if (_st != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d (%s)\n",          \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),        \
                   onecat_last_error());                                    \
      ++g_failures;                                                         \
      return false;                                                         \
    }                                                                       \
  } while (0)

#define EXPECT_CUDA(expr)                                                    \
  do {                                                                       \
    cudaError_t _ce = (expr);                                                \
    if (_ce != cudaSuccess) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__,   \
                   #expr, cudaGetErrorString(_ce));                          \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct DiffStats {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  size_t diff_elems = 0;
  size_t non_finite = 0;
};

DiffStats compare_fp16(const __half* a, const __half* b, size_t n) {
  DiffStats s{};
  double d2 = 0.0;
  double r2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const float fa = __half2float(a[i]);
    const float fb = __half2float(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
      ++s.non_finite;
      continue;
    }
    const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
    if (d > 0.0) ++s.diff_elems;
    if (d > s.max_abs) s.max_abs = d;
    d2 += d * d;
    r2 += static_cast<double>(fa) * static_cast<double>(fa);
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  return s;
}

DiffStats compare_f32(const float* a, const float* b, size_t n) {
  DiffStats s{};
  double d2 = 0.0;
  double r2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      ++s.non_finite;
      continue;
    }
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > 0.0) ++s.diff_elems;
    if (d > s.max_abs) s.max_abs = d;
    d2 += d * d;
    r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
  }
  s.rel_l2 = std::sqrt(d2 / (r2 + 1e-12));
  return s;
}

bool check_bound(const char* name, const DiffStats& s, double max_rel_l2,
                 double max_abs_lim) {
  const bool ok = (s.non_finite == 0) && (s.rel_l2 <= max_rel_l2) &&
                  (s.max_abs <= max_abs_lim);
  std::printf("  [%s] %-42s relL2=%.6f (<=%.6f) maxAbs=%.6f (<=%.6f) diff=%zu nan=%zu\n",
              ok ? "PASS" : "FAIL", name, s.rel_l2, max_rel_l2, s.max_abs,
              max_abs_lim, s.diff_elems, s.non_finite);
  if (!ok) ++g_failures;
  return ok;
}

bool test_comm_sp_vs_1stage_bounds(int32_t dev_count) {
  if (dev_count < 2) {
    std::printf("  [SKIP] Comm h5120_SP vs 1stage_push (requires >= 2 GPUs)\n");
    return true;
  }
  OnecatSession sess[2] = {nullptr, nullptr};
  OnecatComm comms[2] = {nullptr, nullptr};
  OnecatStream streams[2] = {nullptr, nullptr};
  for (int r = 0; r < 2; ++r) {
    EXPECT_OK(onecat_session_create(r, &sess[r]));
    EXPECT_OK(onecat_stream_create(sess[r], 0, &streams[r]));
  }
  EXPECT_OK(onecat_comm_create_local_p2p(sess, 2, comms));
  if (!onecat_comm_has_nvlink_p2p(comms[0])) {
    std::printf("  [SKIP] Comm h5120_SP vs 1stage_push (NVLink P2P unavailable)\n");
    for (int r = 0; r < 2; ++r) {
      onecat_comm_destroy(comms[r]);
      onecat_stream_destroy(streams[r]);
      onecat_session_destroy(sess[r]);
    }
    return true;
  }

  constexpr int32_t kH = 5120;
  constexpr int32_t kMBig = 1024;
  constexpr int32_t kMSm = 64;
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);

  std::vector<__half> h0(static_cast<size_t>(kMBig) * kH);
  std::vector<__half> h1(static_cast<size_t>(kMBig) * kH);
  std::vector<__half> res(static_cast<size_t>(kMBig) * kH);
  std::vector<__half> w(kH);
  for (size_t i = 0; i < h0.size(); ++i) {
    h0[i] = __float2half_rn(dist(rng));
    h1[i] = __float2half_rn(dist(rng));
    res[i] = __float2half_rn(dist(rng) * 2.5f);
  }
  for (int32_t i = 0; i < kH; ++i) w[i] = __float2half_rn(wdist(rng));

  __half* d_h_sp[2] = {nullptr, nullptr};
  __half* d_r_sp[2] = {nullptr, nullptr};
  __half* d_h_1s[2] = {nullptr, nullptr};
  __half* d_r_1s[2] = {nullptr, nullptr};
  __half* d_w[2] = {nullptr, nullptr};
  for (int r = 0; r < 2; ++r) {
    EXPECT_CUDA(cudaSetDevice(r));
    EXPECT_CUDA(cudaMalloc(&d_h_sp[r], h0.size() * 2));
    EXPECT_CUDA(cudaMalloc(&d_r_sp[r], res.size() * 2));
    EXPECT_CUDA(cudaMalloc(&d_h_1s[r], static_cast<size_t>(kMSm) * kH * 2));
    EXPECT_CUDA(cudaMalloc(&d_r_1s[r], static_cast<size_t>(kMSm) * kH * 2));
    EXPECT_CUDA(cudaMalloc(&d_w[r], static_cast<size_t>(kH) * 2));
    EXPECT_CUDA(cudaMemcpy(d_h_sp[r], r == 0 ? h0.data() : h1.data(),
                           h0.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(d_r_sp[r], res.data(), res.size() * 2,
                           cudaMemcpyHostToDevice));
    const size_t tail_off = static_cast<size_t>(kMBig - kMSm) * kH;
    EXPECT_CUDA(cudaMemcpy(d_h_1s[r], (r == 0 ? h0.data() : h1.data()) + tail_off,
                           static_cast<size_t>(kMSm) * kH * 2,
                           cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(d_r_1s[r], res.data() + tail_off,
                           static_cast<size_t>(kMSm) * kH * 2,
                           cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(d_w[r], w.data(), static_cast<size_t>(kH) * 2,
                           cudaMemcpyHostToDevice));
  }

  for (int r = 0; r < 2; ++r) {
    OnecatCommRmsNormDesc d{};
    d.hidden_inout = d_h_sp[r];
    d.residual_inout = d_r_sp[r];
    d.norm_weight = d_w[r];
    d.num_tokens = kMBig;
    d.hidden_size = kH;
    d.eps = 1e-6f;
    d.gemma_style = true;
    EXPECT_OK(onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comms[r], &d, streams[r]));
  }
  for (int r = 0; r < 2; ++r) {
    OnecatCommRmsNormDesc d{};
    d.hidden_inout = d_h_1s[r];
    d.residual_inout = d_r_1s[r];
    d.norm_weight = d_w[r];
    d.num_tokens = kMSm;
    d.hidden_size = kH;
    d.eps = 1e-6f;
    d.gemma_style = true;
    EXPECT_OK(onecat_comm_1stage_push_rms_norm_fp16(comms[r], &d, streams[r]));
  }
  for (int r = 0; r < 2; ++r) EXPECT_OK(onecat_stream_sync(streams[r]));

  std::vector<__half> o_sp0(static_cast<size_t>(kMSm) * kH);
  std::vector<__half> o_sp1(static_cast<size_t>(kMSm) * kH);
  std::vector<__half> o_1s0(static_cast<size_t>(kMSm) * kH);
  const size_t tail_off = static_cast<size_t>(kMBig - kMSm) * kH;
  EXPECT_CUDA(cudaSetDevice(0));
  EXPECT_CUDA(cudaMemcpy(o_sp0.data(), d_h_sp[0] + tail_off, o_sp0.size() * 2,
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(o_1s0.data(), d_h_1s[0], o_1s0.size() * 2,
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaSetDevice(1));
  EXPECT_CUDA(cudaMemcpy(o_sp1.data(), d_h_sp[1] + tail_off, o_sp1.size() * 2,
                         cudaMemcpyDeviceToHost));

  bool ok = true;
  ok &= check_bound("comm h5120_SP rank0 vs rank1 (1x)",
                    compare_fp16(o_sp0.data(), o_sp1.data(), o_sp0.size()),
                    0.0, 0.0);
  ok &= check_bound("comm h5120_SP(M=1024) vs 1stage(M=64)",
                    compare_fp16(o_sp0.data(), o_1s0.data(), o_sp0.size()),
                    1e-4, 2e-3);

  // 128 back-to-back calls (64 layers x 2 norms) verify zero inter-call race on M=1008.
  for (int iter = 0; iter < 128; ++iter) {
    for (int r = 0; r < 2; ++r) {
      OnecatCommRmsNormDesc d{};
      d.hidden_inout = d_h_sp[r];
      d.residual_inout = d_r_sp[r];
      d.norm_weight = d_w[r];
      d.num_tokens = 1008;
      d.hidden_size = kH;
      d.eps = 1e-6f;
      d.gemma_style = true;
      EXPECT_OK(onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comms[r], &d, streams[r]));
    }
  }
  for (int r = 0; r < 2; ++r) EXPECT_OK(onecat_stream_sync(streams[r]));
  std::vector<__half> stress0(1008u * kH), stress1(1008u * kH);
  EXPECT_CUDA(cudaSetDevice(0));
  EXPECT_CUDA(cudaMemcpy(stress0.data(), d_h_sp[0], stress0.size() * 2,
                         cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaSetDevice(1));
  EXPECT_CUDA(cudaMemcpy(stress1.data(), d_h_sp[1], stress1.size() * 2,
                         cudaMemcpyDeviceToHost));
  ok &= check_bound("comm h5120_SP(M=1008) 128x rank0==rank1",
                    compare_fp16(stress0.data(), stress1.data(), stress0.size()),
                    0.0, 0.0);

  for (int r = 0; r < 2; ++r) {
    EXPECT_CUDA(cudaSetDevice(r));
    cudaFree(d_h_sp[r]);
    cudaFree(d_r_sp[r]);
    cudaFree(d_h_1s[r]);
    cudaFree(d_r_1s[r]);
    cudaFree(d_w[r]);
    onecat_comm_destroy(comms[r]);
    onecat_stream_destroy(streams[r]);
    onecat_session_destroy(sess[r]);
  }
  return ok;
}

bool test_paged_attn_v37_vs_bm96_bounds(OnecatSession sess,
                                        OnecatStream stream) {
  constexpr int32_t kNqh = 12, kNkvh = 2, kHd = 256, kBs = 16;
  constexpr int32_t kKvLen = 1072, kNblk = kKvLen / kBs;
  constexpr int32_t kQBig = 64, kQSm = 48;
  std::mt19937 rng(456);
  std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> idist(-127, 127);
  std::uniform_real_distribution<float> sdist(0.01f, 0.06f);

  std::vector<__half> q(static_cast<size_t>(kQBig) * kNqh * kHd);
  std::vector<int8_t> kc_i8(static_cast<size_t>(kKvLen) * kNkvh * kHd);
  std::vector<int8_t> vc_i8(static_cast<size_t>(kKvLen) * kNkvh * kHd);
  std::vector<float> ks(static_cast<size_t>(kKvLen) * kNkvh);
  std::vector<float> vs(static_cast<size_t>(kKvLen) * kNkvh);
  std::vector<__half> kc_f16(kc_i8.size()), vc_f16(vc_i8.size());
  std::vector<int32_t> bt(kNblk);
  for (auto& x : q) x = __float2half_rn(qdist(rng));
  for (size_t i = 0; i < ks.size(); ++i) {
    ks[i] = sdist(rng);
    vs[i] = sdist(rng);
  }
  for (size_t i = 0; i < kc_i8.size(); ++i) {
    kc_i8[i] = static_cast<int8_t>(idist(rng));
    vc_i8[i] = static_cast<int8_t>(idist(rng));
    const size_t sh = i / kHd;
    kc_f16[i] = __float2half_rn(static_cast<float>(kc_i8[i]) * ks[sh]);
    vc_f16[i] = __float2half_rn(static_cast<float>(vc_i8[i]) * vs[sh]);
  }
  for (int32_t i = 0; i < kNblk; ++i) bt[i] = i;

  __half *d_q = nullptr, *d_ob = nullptr, *d_os = nullptr;
  __half *d_kf16 = nullptr, *d_vf16 = nullptr;
  int8_t *d_ki8 = nullptr, *d_vi8 = nullptr;
  float *d_ks = nullptr, *d_vs = nullptr;
  int32_t *d_bt = nullptr, *d_sl = nullptr, *d_qsl_b = nullptr, *d_qsl_s = nullptr;
  void* d_ws = nullptr;
  EXPECT_CUDA(cudaSetDevice(0));
  EXPECT_CUDA(cudaMalloc(&d_q, q.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_ob, q.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_os, static_cast<size_t>(kQSm) * kNqh * kHd * 2));
  EXPECT_CUDA(cudaMalloc(&d_ki8, kc_i8.size()));
  EXPECT_CUDA(cudaMalloc(&d_vi8, vc_i8.size()));
  EXPECT_CUDA(cudaMalloc(&d_kf16, kc_f16.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_vf16, vc_f16.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_ks, ks.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_vs, vs.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_bt, bt.size() * 4));
  EXPECT_CUDA(cudaMalloc(&d_sl, 4));
  EXPECT_CUDA(cudaMalloc(&d_qsl_b, 8));
  EXPECT_CUDA(cudaMalloc(&d_qsl_s, 8));
  EXPECT_CUDA(cudaMalloc(&d_ws, 64u << 20));
  EXPECT_CUDA(cudaMemcpy(d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ki8, kc_i8.data(), kc_i8.size(), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_vi8, vc_i8.data(), vc_i8.size(), cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_kf16, kc_f16.data(), kc_f16.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_vf16, vc_f16.data(), vc_f16.size() * 2, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_vs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_bt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  const int32_t sl = kKvLen, qsl_b[2] = {0, kQBig}, qsl_s[2] = {0, kQSm};
  EXPECT_CUDA(cudaMemcpy(d_sl, &sl, 4, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_qsl_b, qsl_b, 8, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_qsl_s, qsl_s, 8, cudaMemcpyHostToDevice));

  bool ok = true;
  for (OnecatKvCodec codec :
       {ONECAT_KV_INT8_PER_TOKEN_HEAD, ONECAT_KV_FP16}) {
    OnecatPagedAttnDesc db{};
    db.q = d_q;
    db.k_cache = (codec == ONECAT_KV_FP16) ? static_cast<void*>(d_kf16)
                                           : static_cast<void*>(d_ki8);
    db.v_cache = (codec == ONECAT_KV_FP16) ? static_cast<void*>(d_vf16)
                                           : static_cast<void*>(d_vi8);
    db.k_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_ks;
    db.v_scales = (codec == ONECAT_KV_FP16) ? nullptr : d_vs;
    db.block_table = d_bt;
    db.seq_lens = d_sl;
    db.query_start_loc = d_qsl_b;
    db.output = d_ob;
    db.workspace = d_ws;
    db.workspace_bytes = 64u << 20;
    db.num_seqs = 1;
    db.num_tokens = kQBig;
    db.max_q_len = kQBig;
    db.max_kv_len = kKvLen;
    db.max_blocks_per_seq = kNblk;
    db.num_q_heads = kNqh;
    db.num_kv_heads = kNkvh;
    db.head_dim = kHd;
    db.block_size = kBs;
    db.softmax_scale = 1.0f / 16.0f;
    db.kv_codec = codec;
    db.is_causal = true;
    EXPECT_OK(onecat_paged_attention(sess, &db, stream));

    OnecatPagedAttnDesc ds = db;
    ds.q = d_q + static_cast<size_t>(kQBig - kQSm) * kNqh * kHd;
    ds.query_start_loc = d_qsl_s;
    ds.output = d_os;
    ds.num_tokens = kQSm;
    ds.max_q_len = kQSm;
    EXPECT_OK(onecat_paged_attention(sess, &ds, stream));
    EXPECT_OK(onecat_stream_sync(stream));

    std::vector<__half> ob(q.size()), os(static_cast<size_t>(kQSm) * kNqh * kHd);
    EXPECT_CUDA(cudaMemcpy(ob.data(), d_ob, ob.size() * 2, cudaMemcpyDeviceToHost));
    EXPECT_CUDA(cudaMemcpy(os.data(), d_os, os.size() * 2, cudaMemcpyDeviceToHost));
    const size_t off = static_cast<size_t>(kQBig - kQSm) * kNqh * kHd;
    const char* label = (codec == ONECAT_KV_FP16)
                            ? "paged_attn FP16 v37(q=64) vs bm96(q=48)"
                            : "paged_attn INT8 v37(q=64) vs bm96(q=48)";
    ok &= check_bound(label, compare_fp16(ob.data() + off, os.data(), os.size()),
                      5e-4, 1e-2);
  }

  cudaFree(d_q); cudaFree(d_ob); cudaFree(d_os);
  cudaFree(d_ki8); cudaFree(d_vi8); cudaFree(d_kf16); cudaFree(d_vf16);
  cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_bt); cudaFree(d_sl);
  cudaFree(d_qsl_b); cudaFree(d_qsl_s); cudaFree(d_ws);
  return ok;
}

bool test_gdn_wy_cross_chunk_split_bounds(OnecatSession sess,
                                          OnecatStream stream) {
  constexpr int32_t kNkh = 8, kNvh = 24, kKd = 128, kVd = 128, kCk = 4;
  constexpr int32_t kT = 1072;
  constexpr int32_t kQkvDim = 2 * kNkh * kKd + kNvh * kVd;
  std::mt19937 rng(789);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<__half> qkv(static_cast<size_t>(kT) * kQkvDim);
  std::vector<__half> z(static_cast<size_t>(kT) * kNvh * kVd);
  std::vector<__half> b(static_cast<size_t>(kT) * kNvh);
  std::vector<__half> a(static_cast<size_t>(kT) * kNvh);
  std::vector<__half> cw(static_cast<size_t>(kQkvDim) * kCk);
  std::vector<__half> cb(kQkvDim, __float2half_rn(0.0f));
  std::vector<__half> nw(kVd, __float2half_rn(1.0f));
  std::vector<float> alog(kNvh, -1.0f), dtb(kNvh, -0.5f);
  for (auto& x : qkv) x = __float2half_rn(dist(rng));
  for (auto& x : z) x = __float2half_rn(dist(rng));
  for (auto& x : b) x = __float2half_rn(dist(rng) * 2.0f);
  for (auto& x : a) x = __float2half_rn(dist(rng) * 2.0f);
  for (auto& x : cw) x = __float2half_rn(dist(rng));

  auto run_chunks = [&](std::vector<int32_t> lens, bool use_ws,
                        std::vector<float>& st_out,
                        std::vector<__half>& o_out) -> bool {
    __half *dqkv = nullptr, *dz = nullptr, *db = nullptr, *da = nullptr;
    __half *dcw = nullptr, *dcb = nullptr, *dnw = nullptr, *dcs = nullptr, *dout = nullptr;
    float *dalog = nullptr, *ddtb = nullptr, *dssm = nullptr;
    int32_t *dslot = nullptr, *dqsl = nullptr;
    void* dws = nullptr;
    EXPECT_CUDA(cudaMalloc(&dqkv, qkv.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dz, z.size() * 2));
    EXPECT_CUDA(cudaMalloc(&db, b.size() * 2));
    EXPECT_CUDA(cudaMalloc(&da, a.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dcw, cw.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dcb, cb.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dnw, nw.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dalog, alog.size() * 4));
    EXPECT_CUDA(cudaMalloc(&ddtb, dtb.size() * 4));
    EXPECT_CUDA(cudaMalloc(&dcs, static_cast<size_t>(kQkvDim) * 3 * 2));
    EXPECT_CUDA(cudaMalloc(&dssm, static_cast<size_t>(kNvh) * 128 * 128 * 4));
    EXPECT_CUDA(cudaMalloc(&dout, z.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dslot, 4));
    EXPECT_CUDA(cudaMalloc(&dqsl, 8));
    if (use_ws) EXPECT_CUDA(cudaMalloc(&dws, 128u << 20));
    EXPECT_CUDA(cudaMemset(dcs, 0, static_cast<size_t>(kQkvDim) * 3 * 2));
    EXPECT_CUDA(cudaMemset(dssm, 0, static_cast<size_t>(kNvh) * 128 * 128 * 4));
    EXPECT_CUDA(cudaMemcpy(dqkv, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(dz, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(dcw, cw.data(), cw.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(dcb, cb.data(), cb.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(dnw, nw.data(), nw.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(dalog, alog.data(), alog.size() * 4, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(ddtb, dtb.data(), dtb.size() * 4, cudaMemcpyHostToDevice));
    const int32_t zero = 0;
    EXPECT_CUDA(cudaMemcpy(dslot, &zero, 4, cudaMemcpyHostToDevice));

    int32_t off = 0;
    for (int32_t len : lens) {
      const int32_t qsl[2] = {0, len};
      EXPECT_CUDA(cudaMemcpy(dqsl, qsl, 8, cudaMemcpyHostToDevice));
      OnecatGdnStepDesc gd{};
      gd.qkv = dqkv + static_cast<size_t>(off) * kQkvDim;
      gd.z = dz + static_cast<size_t>(off) * kNvh * kVd;
      gd.b = db + static_cast<size_t>(off) * kNvh;
      gd.a = da + static_cast<size_t>(off) * kNvh;
      gd.conv_weight = dcw;
      gd.conv_bias = dcb;
      gd.a_log = dalog;
      gd.dt_bias = ddtb;
      gd.norm_weight = dnw;
      gd.conv_state = dcs;
      gd.ssm_state = dssm;
      gd.state_slots = dslot;
      gd.query_start_loc = dqsl;
      gd.output = dout + static_cast<size_t>(off) * kNvh * kVd;
      gd.workspace = dws;
      gd.workspace_bytes = use_ws ? (128u << 20) : 0;
      gd.num_seqs = 1;
      gd.num_tokens = len;
      gd.num_k_heads = kNkh;
      gd.num_v_heads = kNvh;
      gd.k_head_dim = kKd;
      gd.v_head_dim = kVd;
      gd.conv_kernel = kCk;
      gd.rms_eps = 1e-6f;
      gd.dt_bias_fp32 = true;
      gd.gemma_norm = false;
      EXPECT_OK(onecat_gdn_forward_vk(sess, &gd, stream));
      EXPECT_OK(onecat_stream_sync(stream));
      off += len;
    }
    st_out.resize(static_cast<size_t>(kNvh) * 128 * 128);
    o_out.resize(z.size());
    EXPECT_CUDA(cudaMemcpy(st_out.data(), dssm, st_out.size() * 4, cudaMemcpyDeviceToHost));
    EXPECT_CUDA(cudaMemcpy(o_out.data(), dout, o_out.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(dqkv); cudaFree(dz); cudaFree(db); cudaFree(da);
    cudaFree(dcw); cudaFree(dcb); cudaFree(dnw); cudaFree(dalog);
    cudaFree(ddtb); cudaFree(dcs); cudaFree(dssm); cudaFree(dout);
    cudaFree(dslot); cudaFree(dqsl); if (dws) cudaFree(dws);
    return true;
  };

  std::vector<float> s_ref, s_cold, s_warm;
  std::vector<__half> o_ref, o_cold, o_warm;
  if (!run_chunks({kT}, false, s_ref, o_ref)) return false;
  if (!run_chunks({1024, 48}, true, s_cold, o_cold)) return false;
  if (!run_chunks({1008, 64}, true, s_warm, o_warm)) return false;

  // Sub-chunk prefix splits (< 64 tok/seq: 48 vs 16+32 vs 32+16) stay on exact
  // FP32 recurrence and must match bit-for-bit (0 diff).
  std::vector<float> s48, s1632, s3216;
  std::vector<__half> o48, o1632, o3216;
  if (!run_chunks({48}, true, s48, o48)) return false;
  if (!run_chunks({16, 32}, true, s1632, o1632)) return false;
  if (!run_chunks({32, 16}, true, s3216, o3216)) return false;

  const size_t row_elems = static_cast<size_t>(kNvh) * kVd;
  bool ok = true;
  ok &= check_bound("GDN sub-64 out: (48) vs (16+32) exact",
                    compare_fp16(o48.data(), o1632.data(), 48u * row_elems),
                    0.0, 0.0);
  ok &= check_bound("GDN sub-64 out: (48) vs (32+16) exact",
                    compare_fp16(o48.data(), o3216.data(), 48u * row_elems),
                    0.0, 0.0);
  ok &= check_bound("GDN sub-64 state: (48) vs (16+32) exact",
                    compare_f32(s48.data(), s1632.data(), s48.size()),
                    0.0, 0.0);
  ok &= check_bound("GDN sub-64 state: (48) vs (32+16) exact",
                    compare_f32(s48.data(), s3216.data(), s48.size()),
                    0.0, 0.0);
  ok &= check_bound("gdn WY (1024+48) vs (1008+64) tok=1007",
                    compare_fp16(o_cold.data() + 1007u * row_elems,
                                 o_warm.data() + 1007u * row_elems, row_elems),
                    0.0, 0.0);
  ok &= check_bound("gdn WY (1024+48) vs (1008+64) ssm_state",
                    compare_f32(s_cold.data(), s_warm.data(), s_cold.size()),
                    5e-4, 1e-3);
  ok &= check_bound("gdn WY (1024+48) vs (1008+64) tail[1008..1072)",
                    compare_fp16(o_cold.data() + 1008u * row_elems,
                                 o_warm.data() + 1008u * row_elems,
                                 64u * row_elems),
                    1e-3, 5e-3);
  ok &= check_bound("gdn WY (1008+64) vs seq FP32 tail[1008..1072)",
                    compare_fp16(o_ref.data() + 1008u * row_elems,
                                 o_warm.data() + 1008u * row_elems,
                                 64u * row_elems),
                    1e-3, 5e-3);
  return ok;
}

bool test_nvfp4_qpn2_cublaslt_vs_tiled_bounds(OnecatSession sess,
                                              OnecatStream stream) {
  constexpr int32_t kMBig = 1024, kMSm = 64, kN = 5120, kK = 5120;
  const size_t raw_c_bytes = static_cast<size_t>(kN) * (kK / 2);
  const size_t raw_s_bytes = static_cast<size_t>(kN) * (kK / 16);
  std::mt19937 rng(321);
  std::uniform_int_distribution<int> cdist(0, 255);
  std::uniform_int_distribution<int> sdist(0x30, 0x3F);
  std::uniform_real_distribution<float> adist(-2.0f, 2.0f);

  std::vector<uint8_t> raw_c(raw_c_bytes), raw_s(raw_s_bytes);
  std::vector<__half> a_big(static_cast<size_t>(kMBig) * kK);
  for (auto& b : raw_c) b = static_cast<uint8_t>(cdist(rng));
  for (auto& b : raw_s) b = static_cast<uint8_t>(sdist(rng));
  for (auto& h : a_big) h = __float2half_rn(adist(rng));

  uint8_t *d_rc = nullptr, *d_rs = nullptr, *d_qc = nullptr, *d_qs = nullptr;
  __half *d_a = nullptr, *d_ob = nullptr, *d_os = nullptr;
  void* d_ws = nullptr;
  EXPECT_CUDA(cudaSetDevice(0));
  EXPECT_CUDA(cudaMalloc(&d_rc, raw_c_bytes));
  EXPECT_CUDA(cudaMalloc(&d_rs, raw_s_bytes));
  EXPECT_CUDA(cudaMalloc(&d_qc, raw_c_bytes));
  EXPECT_CUDA(cudaMalloc(&d_qs, raw_s_bytes));
  EXPECT_CUDA(cudaMalloc(&d_a, a_big.size() * 2));
  EXPECT_CUDA(cudaMalloc(&d_ob, static_cast<size_t>(kMBig) * kN * 2));
  EXPECT_CUDA(cudaMalloc(&d_os, static_cast<size_t>(kMSm) * kN * 2));
  EXPECT_CUDA(cudaMalloc(&d_ws, 128u << 20));
  EXPECT_CUDA(cudaMemcpy(d_rc, raw_c.data(), raw_c_bytes, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_rs, raw_s.data(), raw_s_bytes, cudaMemcpyHostToDevice));
  EXPECT_CUDA(cudaMemcpy(d_a, a_big.data(), a_big.size() * 2, cudaMemcpyHostToDevice));

  EXPECT_OK(onecat_repack_nvfp4_to_qpn2(sess, d_rc, d_rs, d_qc, d_qs, kN, kK, stream));
  OnecatGemmNvfp4Desc db{};
  db.input = d_a;
  db.weight_codes = d_qc;
  db.weight_scales = d_qs;
  db.global_scale_host = 0.01f;
  db.output = d_ob;
  db.workspace = d_ws;
  db.workspace_bytes = 128u << 20;
  db.m = kMBig;
  db.n = kN;
  db.k = kK;
  db.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  EXPECT_OK(onecat_gemm_nvfp4(sess, &db, stream));

  OnecatGemmNvfp4Desc ds = db;
  ds.input = d_a + static_cast<size_t>(kMBig - kMSm) * kK;
  ds.output = d_os;
  ds.m = kMSm;
  EXPECT_OK(onecat_gemm_nvfp4(sess, &ds, stream));
  EXPECT_OK(onecat_stream_sync(stream));

  std::vector<__half> ob(static_cast<size_t>(kMSm) * kN);
  std::vector<__half> os(static_cast<size_t>(kMSm) * kN);
  EXPECT_CUDA(cudaMemcpy(ob.data(), d_ob + static_cast<size_t>(kMBig - kMSm) * kN,
                         ob.size() * 2, cudaMemcpyDeviceToHost));
  EXPECT_CUDA(cudaMemcpy(os.data(), d_os, os.size() * 2, cudaMemcpyDeviceToHost));

  const bool ok = check_bound("nvfp4 QPN2 cuBLASLt(1024) vs tiled(64)",
                              compare_fp16(ob.data(), os.data(), os.size()),
                              1e-3, 1.5e-2);
  cudaFree(d_rc); cudaFree(d_rs); cudaFree(d_qc); cudaFree(d_qs);
  cudaFree(d_a); cudaFree(d_ob); cudaFree(d_os); cudaFree(d_ws);
  return ok;
}

bool test_fp16_gemm_batch_invariance_bounds(OnecatSession sess,
                                            OnecatStream stream) {
  struct Shape {
    int32_t n;
    int32_t k;
    const char* label;
  };
  const Shape shapes[] = {
      {2048, 2048, "fp16 gemm 2048x2048"},
      {256, 2048, "fp16 gemm 256x2048"},
      {256, 8192, "fp16 gemm 256x8192"},
      {8192, 256, "fp16 gemm 8192x256"},
  };
  const int32_t ms[] = {16, 32, 48, 64, 128, 512, 1024};
  bool ok = true;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  for (const Shape& sh : shapes) {
    constexpr int32_t kMaxM = 1024;
    std::vector<__half> ha(static_cast<size_t>(kMaxM) * sh.k);
    std::vector<__half> hb(static_cast<size_t>(sh.n) * sh.k);
    for (auto& x : ha) x = __float2half_rn(dist(rng));
    for (auto& x : hb) x = __float2half_rn(dist(rng));

    __half *da = nullptr, *db = nullptr, *dc = nullptr;
    EXPECT_CUDA(cudaSetDevice(0));
    EXPECT_CUDA(cudaMalloc(&da, ha.size() * 2));
    EXPECT_CUDA(cudaMalloc(&db, hb.size() * 2));
    EXPECT_CUDA(cudaMalloc(&dc, static_cast<size_t>(kMaxM) * sh.n * 2));
    EXPECT_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
    EXPECT_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    // Stream-0 pageable H2D may still be in flight when launching on the
    // non-blocking session compute stream; drain stream 0 before launching.
    EXPECT_CUDA(cudaDeviceSynchronize());

    std::vector<__half> ref;
    for (int32_t m : ms) {
      EXPECT_CUDA(cudaMemset(dc, 0x5A, static_cast<size_t>(m) * sh.n * 2));
      EXPECT_CUDA(cudaDeviceSynchronize());
      OnecatGemmFp16Desc gd{};
      gd.a = da;
      gd.b = db;
      gd.c = dc;
      gd.m = m;
      gd.n = sh.n;
      gd.k = sh.k;
      gd.alpha = 1.0f;
      gd.beta = 0.0f;
      gd.accumulate_fp32 = true;
      EXPECT_OK(onecat_gemm_fp16(sess, &gd, stream));
      EXPECT_OK(onecat_stream_sync(stream));
      std::vector<__half> rows(16u * static_cast<size_t>(sh.n));
      EXPECT_CUDA(cudaMemcpy(rows.data(), dc, rows.size() * 2,
                             cudaMemcpyDeviceToHost));
      if (ref.empty()) {
        ref = rows;
      } else {
        char name[96];
        std::snprintf(name, sizeof(name), "%s M=16 vs M=%d", sh.label, m);
        ok &= check_bound(name, compare_fp16(ref.data(), rows.data(), rows.size()),
                          0.0, 0.0);
      }
    }
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
  }
  return ok;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM SM70 Prefix Cross-Chunk Numerical Contract Suite ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_prefix_numerics.\n");
    return 0;
  }

  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  bool ok = true;
  ok &= test_paged_attn_v37_vs_bm96_bounds(sess, stream);
  ok &= test_gdn_wy_cross_chunk_split_bounds(sess, stream);
  ok &= test_nvfp4_qpn2_cublaslt_vs_tiled_bounds(sess, stream);
  ok &= test_fp16_gemm_batch_invariance_bounds(sess, stream);
  onecat_session_destroy(sess);

  ok &= test_comm_sp_vs_1stage_bounds(dev_count);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL SM70 PREFIX NUMERICAL CONTRACT TESTS PASSED ===\n");
  return 0;
}
