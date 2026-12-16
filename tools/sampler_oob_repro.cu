// Minimal reproducer for the sample_tokens OOB read reported by compute-sanitizer
// at csrc/sm70/kernels/spec_decode/sampler.cu:258 (radix-select histogram).
//
// Mimics Part A of test_seeds_minp_and_full_vocab_logprobs: B=4, V=256, FP16
// logits, top_k=128 (>64), temp>0, min_p>0, per-sequence seeds.
//
// Build (from the sm70 worktree):
//   nvcc -O2 -arch=sm_70 -Icsrc/sm70/include tools/sampler_oob_repro.cu \
//        -Lbuild/cpp -l1cat_sm70 -o build/cpp/sampler_oob_repro
// Run:
//   LD_LIBRARY_PATH=build/cpp ./build/cpp/sampler_oob_repro
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cstdio>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session_create: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  // Env-driven so one binary can bisect the faulting path.
  const int32_t B = std::getenv("R_B") ? std::atoi(std::getenv("R_B")) : 4;
  const int32_t V = std::getenv("R_V") ? std::atoi(std::getenv("R_V")) : 256;
  const int32_t TOPK = std::getenv("R_TOPK") ? std::atoi(std::getenv("R_TOPK")) : 128;
  const float TEMP = std::getenv("R_TEMP") ? (float)atof(std::getenv("R_TEMP")) : 0.9f;
  const float MINP = std::getenv("R_MINP") ? (float)atof(std::getenv("R_MINP")) : 0.05f;
  const int USE_SEEDS = std::getenv("R_SEEDS") ? std::atoi(std::getenv("R_SEEDS")) : 1;
  std::mt19937 rng(9911);
  std::uniform_real_distribution<float> ld(-2.0f, 2.0f);

  std::vector<__half> h_logits(static_cast<size_t>(B) * V);
  for (auto& h : h_logits) h = __float2half_rn(ld(rng));
  const std::vector<uint64_t> seeds = {0xCAFEBABE1111ULL, 11ULL, 22ULL, 33ULL};
  const std::vector<float> temps(B, TEMP), top_ps(B, 0.95f), min_ps(B, MINP);
  const std::vector<int32_t> top_ks(B, TOPK);

  void *d_logits = nullptr, *d_out = nullptr, *d_t = nullptr, *d_p = nullptr;
  void *d_mp = nullptr, *d_k = nullptr, *d_s = nullptr;
  // Typed views for the descriptor (same addresses as the raw allocations).
  if (onecat_vram_alloc(sess, h_logits.size() * sizeof(__half), &d_logits) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(int32_t), &d_out) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(float), &d_t) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(float), &d_p) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(float), &d_mp) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(int32_t), &d_k) != ONECAT_OK ||
      onecat_vram_alloc(sess, B * sizeof(uint64_t), &d_s) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] vram_alloc: %s\n", onecat_last_error());
    return 1;
  }
  onecat_memcpy_h2d_async(d_logits, h_logits.data(), h_logits.size() * sizeof(__half), st);
  onecat_memcpy_h2d_async(d_t, temps.data(), B * sizeof(float), st);
  onecat_memcpy_h2d_async(d_p, top_ps.data(), B * sizeof(float), st);
  onecat_memcpy_h2d_async(d_mp, min_ps.data(), B * sizeof(float), st);
  onecat_memcpy_h2d_async(d_k, top_ks.data(), B * sizeof(int32_t), st);
  onecat_memcpy_h2d_async(d_s, seeds.data(), B * sizeof(uint64_t), st);
  onecat_stream_sync(st);

  OnecatSampleDesc d{};
  d.logits = d_logits;
  d.out_token_ids = static_cast<int32_t*>(d_out);
  d.temperatures = static_cast<const float*>(d_t);
  d.top_ps = static_cast<const float*>(d_p);
  d.top_ks = TOPK > 0 ? static_cast<const int32_t*>(d_k) : nullptr;
  d.min_ps = static_cast<const float*>(d_mp);
  d.seeds = USE_SEEDS ? static_cast<const uint64_t*>(d_s) : nullptr;
  d.seed = 0ULL;
  d.step_offset = 0ULL;
  d.batch_size = B;
  d.vocab_size = V;
  d.logits_fp32 = false;
  d.top_logprobs_n = 0;

  std::printf("[repro] B=%d V=%d topk=%d temp=%g minp=%g seeds=%d logits=%p bytes=%zu\n", B, V, TOPK, TEMP, MINP, USE_SEEDS, d_logits,
              h_logits.size() * sizeof(__half));
  const OnecatStatus rc = onecat_sample_tokens(&d, st);
  std::printf("[repro] onecat_sample_tokens rc=%d (%s)\n", (int)rc, onecat_last_error());
  onecat_stream_sync(st);
  std::printf("[repro] done (sync ok)\n");

  onecat_vram_free(sess, d_logits);
  onecat_vram_free(sess, d_out);
  onecat_vram_free(sess, d_t);
  onecat_vram_free(sess, d_p);
  onecat_vram_free(sess, d_mp);
  onecat_vram_free(sess, d_k);
  onecat_vram_free(sess, d_s);
  onecat_session_destroy(sess);
  return 0;
}