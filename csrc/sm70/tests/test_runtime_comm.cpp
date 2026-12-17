// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Runtime & L1 NVLink P2P Comm Comprehensive Test Suite.
// Pure C++20 consuming ONLY the pure C ABI headers (onecat/*.h) — zero CUDA
// headers!
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/trace.h"
#include "onecat/types.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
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

// Exact IEEE-754 binary16 <-> float32 conversion (pure C++20, zero CUDA deps).
uint16_t float_to_fp16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;

  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
    }
    return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
  }
  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mant = (mant | 0x00800000u) >> (1 - exp);
    uint32_t round_bit = (mant & 0x00001000u);
    uint32_t sticky = (mant & 0x00000FFFu);
    mant >>= 13;
    if (round_bit && (sticky || (mant & 1u))) {
      ++mant;
    }
    return static_cast<uint16_t>(sign | mant);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t round_bit = (mant & 0x00001000u);
  uint32_t sticky = (mant & 0x00000FFFu);
  mant >>= 13;
  if (round_bit && (sticky || (mant & 1u))) {
    ++mant;
    if (mant == 0x0400u) {
      mant = 0;
      ++exp;
      if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               mant);
}

float fp16_to_float(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ---- Test 1: ABI Version & Error Handling ----
bool test_abi_and_error() {
  CHECK_TRUE(onecat_abi_version() == ONECAT_ABI_VERSION,
             "ABI version mismatch");
  onecat_clear_error();
  CHECK_TRUE(std::strlen(onecat_last_error()) == 0,
             "clear_error did not empty thread-local error");

  OnecatStatus st = onecat_device_count(nullptr);
  CHECK_TRUE(st == ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on NULL out_count");
  CHECK_TRUE(std::strlen(onecat_last_error()) > 0,
             "expected non-empty error string after failure");
  onecat_clear_error();

  CHECK_TRUE(onecat_query_backend_info(nullptr) == ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on NULL OnecatBackendInfo*");
  onecat_clear_error();

  OnecatBackendInfo bi{};
  CHECK_OK(onecat_query_backend_info(&bi));
  CHECK_TRUE(bi.abi_version == ONECAT_ABI_VERSION,
             "backend info abi_version mismatch");
  CHECK_TRUE(bi.min_sm == 70u && bi.max_sm == 70u,
             "expected SM70 backend min_sm=70, max_sm=70");
  CHECK_TRUE(std::strcmp(bi.arch_name, "sm70") == 0,
             "expected arch_name == sm70");
  CHECK_TRUE(std::strcmp(bi.backend_lib, "lib1cat_sm70.so") == 0,
             "expected backend_lib == lib1cat_sm70.so");
  const uint32_t expected_caps =
      static_cast<uint32_t>(ONECAT_CAP_WMMA_FP16) |
      static_cast<uint32_t>(ONECAT_CAP_NVLINK_P2P_LL) |
      static_cast<uint32_t>(ONECAT_CAP_FP8_EMULATED) |
      static_cast<uint32_t>(ONECAT_CAP_LORA_BGMV) |
      static_cast<uint32_t>(ONECAT_CAP_MOE_GEGLU) |
      static_cast<uint32_t>(ONECAT_CAP_GREEN_CTX_LANE) |
      static_cast<uint32_t>(ONECAT_CAP_KV_TQ4_QSA_D256);
  CHECK_TRUE((bi.caps_mask & expected_caps) == expected_caps,
             "expected SM70 backend capability bits missing");
  std::printf("[PASS] test_abi_and_error (ABI=%u, arch=%s, lib=%s, caps=0x%x)\n",
              onecat_abi_version(), bi.arch_name, bi.backend_lib, bi.caps_mask);
  return true;
}

// ---- Test 2: Device Query, Session, Streams & Events ----
bool test_device_session_events(int32_t dev_count) {
  for (int32_t d = 0; d < dev_count; ++d) {
    OnecatDeviceInfo info{};
    CHECK_OK(onecat_device_query(d, &info));
    CHECK_TRUE(info.device_id == d, "device_id mismatch");
    CHECK_TRUE(info.sm_major >= 6, "unexpected SM major");
    CHECK_TRUE(info.sm_count > 0, "expected positive sm_count");
    CHECK_TRUE(info.total_vram_bytes > 0, "expected positive VRAM");
    std::printf(
        "  GPU %d: %s | SM%d%d | %d SMs | SM %d MHz / Mem %d MHz | "
        "VRAM %.2f/%.2f GiB | P2P mask 0x%x\n",
        info.device_id, info.name, info.sm_major, info.sm_minor, info.sm_count,
        info.sm_clock_mhz, info.mem_clock_mhz,
        static_cast<double>(info.free_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
        info.nvlink_peers_mask);
  }

  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_TRUE(onecat_session_device_id(sess) == 0, "session device_id != 0");
  OnecatStream comp = onecat_session_compute_stream(sess);
  OnecatStream copy = onecat_session_copy_stream(sess);
  OnecatStream comm = onecat_session_comm_stream(sess);
  CHECK_TRUE(comp && copy && comm, "session primary streams must be non-NULL");

  OnecatStream hi_stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 1, &hi_stream));

  OnecatEvent ev_start = nullptr;
  OnecatEvent ev_end = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev_start));
  CHECK_OK(onecat_event_create(sess, true, &ev_end));

  void* dev_buf = nullptr;
  constexpr size_t kBytes = 4ull * 1024ull * 1024ull;
  CHECK_OK(onecat_vram_alloc(sess, kBytes, &dev_buf));
  CHECK_OK(onecat_event_record(ev_start, hi_stream));
  CHECK_OK(onecat_memset_async(dev_buf, 0x5A, kBytes, hi_stream));
  CHECK_OK(onecat_event_record(ev_end, hi_stream));
  CHECK_OK(onecat_event_sync(ev_end));

  bool ev_ready = false;
  CHECK_OK(onecat_event_query(ev_end, &ev_ready));
  CHECK_TRUE(ev_ready, "synced event must report ready");

  float us = -1.0f;
  CHECK_OK(onecat_event_elapsed_us(ev_start, ev_end, &us));
  CHECK_TRUE(us >= 0.0f && std::isfinite(us), "invalid event elapsed us");

  onecat_vram_free(sess, dev_buf);
  onecat_event_destroy(ev_end);
  onecat_event_destroy(ev_start);
  onecat_stream_destroy(hi_stream);
  CHECK_OK(onecat_session_sync(sess));
  onecat_session_destroy(sess);
  std::printf("[PASS] test_device_session_events (4 MiB memset=%.2f us)\n", us);
  return true;
}

// ---- Test 3: VRAM Pool Alloc / Align / Coalesce / OOM / Reset ----
bool test_vram_pool() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));

  constexpr size_t kCap = 16ull * 1024ull * 1024ull;
  OnecatVramPool pool = nullptr;
  CHECK_OK(onecat_vram_pool_create(sess, kCap, &pool));

  void* a = nullptr;
  void* b = nullptr;
  void* c = nullptr;
  CHECK_OK(onecat_vram_pool_alloc(pool, 1ull * 1024ull * 1024ull, 256, &a));
  CHECK_OK(onecat_vram_pool_alloc(pool, 2ull * 1024ull * 1024ull, 4096, &b));
  CHECK_OK(onecat_vram_pool_alloc(pool, 1ull * 1024ull * 1024ull, 65536, &c));

  CHECK_TRUE((reinterpret_cast<uintptr_t>(a) % 256) == 0, "A alignment");
  CHECK_TRUE((reinterpret_cast<uintptr_t>(b) % 4096) == 0, "B alignment");
  CHECK_TRUE((reinterpret_cast<uintptr_t>(c) % 65536) == 0, "C alignment");
  CHECK_TRUE(a != b && b != c && a != c, "overlapping pool blocks");

  OnecatVramPoolStats st{};
  CHECK_OK(onecat_vram_pool_stats(pool, &st));
  CHECK_TRUE(st.capacity_bytes == kCap, "pool capacity mismatch");
  CHECK_TRUE(st.num_live_blocks == 3, "expected 3 live blocks");
  CHECK_TRUE(st.allocated_bytes == 4ull * 1024ull * 1024ull,
             "expected 4 MiB allocated");

  // Free A and C first, then middle block B -> must coalesce into 1 free block!
  CHECK_OK(onecat_vram_pool_free(pool, a));
  CHECK_OK(onecat_vram_pool_free(pool, c));
  CHECK_OK(onecat_vram_pool_free(pool, b));

  CHECK_OK(onecat_vram_pool_stats(pool, &st));
  CHECK_TRUE(st.allocated_bytes == 0, "expected 0 allocated after freeing all");
  CHECK_TRUE(st.num_live_blocks == 0, "expected 0 live blocks");
  CHECK_TRUE(st.num_free_blocks == 1,
             "expected 1 coalesced free block covering entire slab");

  // Allocate full 16 MiB contiguous block to prove coalescing succeeded.
  void* full = nullptr;
  CHECK_OK(onecat_vram_pool_alloc(pool, kCap, 256, &full));
  CHECK_TRUE(full != nullptr, "full slab allocation failed");

  // Next allocation must return ONECAT_ERR_OOM.
  void* oom_ptr = nullptr;
  OnecatStatus oom_st = onecat_vram_pool_alloc(pool, 256, 256, &oom_ptr);
  CHECK_TRUE(oom_st == ONECAT_ERR_OOM, "expected ONECAT_ERR_OOM on full pool");

  // O(1) arena reset must reclaim full capacity while preserving peak_bytes.
  CHECK_OK(onecat_vram_pool_reset(pool));
  CHECK_OK(onecat_vram_pool_stats(pool, &st));
  CHECK_TRUE(st.allocated_bytes == 0 && st.num_live_blocks == 0 &&
                 st.num_free_blocks == 1 && st.peak_bytes == kCap,
             "unexpected pool stats after reset");

  onecat_vram_pool_destroy(pool);
  onecat_session_destroy(sess);
  std::printf("[PASS] test_vram_pool (16 MiB slab, coalesce + O(1) reset)\n");
  return true;
}

// ---- Test 4: PinnedRing H2D Integrity & Streaming Bandwidth ----
bool test_pinned_ring() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream copy_s = onecat_session_copy_stream(sess);

  constexpr uint32_t kSlots = 4;
  constexpr size_t kSlotBytes = 4ull * 1024ull * 1024ull;
  constexpr uint32_t kVerifyChunks = 8;  // 32 MiB verification
  constexpr size_t kTotalVerifyBytes = kSlotBytes * kVerifyChunks;

  OnecatPinnedRing ring = nullptr;
  CHECK_OK(onecat_pinned_ring_create(sess, kSlots, kSlotBytes, &ring));

  void* dev_dst = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, kTotalVerifyBytes, &dev_dst));

  for (uint32_t c = 0; c < kVerifyChunks; ++c) {
    uint32_t slot_idx = 0;
    void* host_ptr = nullptr;
    CHECK_OK(onecat_pinned_ring_acquire(ring, &slot_idx, &host_ptr));
    auto* u32_ptr = static_cast<uint32_t*>(host_ptr);
    const size_t n_u32 = kSlotBytes / sizeof(uint32_t);
    const uint32_t base = c * 0x01000000u;
    for (size_t i = 0; i < n_u32; ++i) {
      u32_ptr[i] = base + static_cast<uint32_t>(i);
    }
    uint8_t* dev_chunk = static_cast<uint8_t*>(dev_dst) + c * kSlotBytes;
    CHECK_OK(onecat_pinned_ring_submit_h2d(ring, slot_idx, dev_chunk,
                                           kSlotBytes, copy_s));
  }
  CHECK_OK(onecat_pinned_ring_sync_all(ring));
  CHECK_OK(onecat_stream_sync(copy_s));

  std::vector<uint32_t> readback(kTotalVerifyBytes / sizeof(uint32_t), 0);
  CHECK_OK(onecat_memcpy_d2h_async(readback.data(), dev_dst, kTotalVerifyBytes,
                                   copy_s));
  CHECK_OK(onecat_stream_sync(copy_s));

  const size_t n_u32_per_chunk = kSlotBytes / sizeof(uint32_t);
  for (uint32_t c = 0; c < kVerifyChunks; ++c) {
    const uint32_t base = c * 0x01000000u;
    for (size_t i = 0; i < n_u32_per_chunk; i += 4093) {
      const uint32_t got = readback[c * n_u32_per_chunk + i];
      const uint32_t exp = base + static_cast<uint32_t>(i);
      CHECK_TRUE(got == exp, "PinnedRing H2D data verification mismatch");
    }
  }

  // Bandwidth benchmark: 256 MiB (64 x 4 MiB slots).
  constexpr uint32_t kBenchChunks = 64;
  const double t0 = now_sec();
  for (uint32_t c = 0; c < kBenchChunks; ++c) {
    uint32_t slot_idx = 0;
    void* host_ptr = nullptr;
    CHECK_OK(onecat_pinned_ring_acquire(ring, &slot_idx, &host_ptr));
    uint8_t* dev_chunk =
        static_cast<uint8_t*>(dev_dst) + (c % kVerifyChunks) * kSlotBytes;
    CHECK_OK(onecat_pinned_ring_submit_h2d(ring, slot_idx, dev_chunk,
                                           kSlotBytes, copy_s));
  }
  CHECK_OK(onecat_pinned_ring_sync_all(ring));
  CHECK_OK(onecat_stream_sync(copy_s));
  const double dt = std::max(1e-9, now_sec() - t0);
  const double gbps =
      (static_cast<double>(kBenchChunks) * static_cast<double>(kSlotBytes)) /
      (dt * 1e9);

  onecat_vram_free(sess, dev_dst);
  onecat_pinned_ring_destroy(ring);
  onecat_session_destroy(sess);
  std::printf("[PASS] test_pinned_ring (256 MiB streaming H2D: %.2f GB/s)\n",
              gbps);
  return true;
}

// ---- Test 5: CUDA Graph Capture & Replay ----
bool test_graph_cache() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream comp_s = onecat_session_compute_stream(sess);

  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));

  constexpr size_t kN = 256 * 1024;
  constexpr size_t kBytes = kN * sizeof(uint32_t);
  void* d_src = nullptr;
  void* d_dst = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, kBytes, &d_src));
  CHECK_OK(onecat_vram_alloc(sess, kBytes, &d_dst));

  constexpr uint64_t kBucket = 0x1001ull;
  CHECK_TRUE(!onecat_graph_has(cache, kBucket), "bucket should not exist yet");

  CHECK_OK(onecat_graph_begin_capture(cache, comp_s));
  CHECK_OK(onecat_memcpy_d2d_async(d_dst, d_src, kBytes, comp_s));
  CHECK_OK(onecat_graph_end_capture(cache, kBucket, comp_s));

  CHECK_TRUE(onecat_graph_has(cache, kBucket), "bucket missing after capture");
  CHECK_TRUE(onecat_graph_count(cache) == 1, "graph count should be 1");

  // Populate d_src with fresh pattern, zero d_dst, then replay graph!
  std::vector<uint32_t> h_in(kN);
  std::vector<uint32_t> h_out(kN, 0);
  for (size_t i = 0; i < kN; ++i) {
    h_in[i] = 0xC0FFEE00u ^ static_cast<uint32_t>(i * 2654435761u);
  }
  CHECK_OK(onecat_memcpy_h2d_async(d_src, h_in.data(), kBytes, comp_s));
  CHECK_OK(onecat_memset_async(d_dst, 0, kBytes, comp_s));
  CHECK_OK(onecat_graph_launch(cache, kBucket, comp_s));
  CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_dst, kBytes, comp_s));
  CHECK_OK(onecat_stream_sync(comp_s));

  CHECK_TRUE(std::memcmp(h_in.data(), h_out.data(), kBytes) == 0,
             "CUDA Graph replay produced wrong bytes");

  // Measure replay latency.
  constexpr int kIters = 100;
  const double t0 = now_sec();
  for (int i = 0; i < kIters; ++i) {
    CHECK_OK(onecat_graph_launch(cache, kBucket, comp_s));
  }
  CHECK_OK(onecat_stream_sync(comp_s));
  const double us_per_replay = ((now_sec() - t0) * 1e6) / kIters;

  onecat_vram_free(sess, d_dst);
  onecat_vram_free(sess, d_src);
  onecat_graph_cache_destroy(cache);
  onecat_session_destroy(sess);
  std::printf("[PASS] test_graph_cache (1 MiB D2D graph replay: %.2f us)\n",
              us_per_replay);
  return true;
}

// ---- Test 6: POSIX SHM Abort Coordinator ----
bool test_abort_coordinator() {
  const std::string shm1 =
      "/onecat_test_abort_t1_" + std::to_string(static_cast<long>(getpid()));
  OnecatAbortCoord c0 = nullptr;
  OnecatAbortCoord c1 = nullptr;
  CHECK_OK(onecat_abort_create(shm1.c_str(), 0, 2, &c0));
  CHECK_OK(onecat_abort_create(shm1.c_str(), 1, 2, &c1));

  onecat_abort_heartbeat(c0);
  onecat_abort_heartbeat(c1);
  CHECK_TRUE(!onecat_abort_is_triggered(c0), "rank 0 should not be aborted");
  CHECK_TRUE(!onecat_abort_is_triggered(c1), "rank 1 should not be aborted");
  CHECK_TRUE(onecat_abort_check_peers(c0, 500),
             "rank 0 should see healthy peer");
  CHECK_TRUE(onecat_abort_check_peers(c1, 500),
             "rank 1 should see healthy peer");

  // Stop heartbeating rank 1 for 40ms -> rank 0 watchdog (20ms) must trip
  // abort!
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  onecat_abort_heartbeat(c0);
  CHECK_TRUE(!onecat_abort_check_peers(c0, 20),
             "watchdog should detect timed-out rank 1");
  CHECK_TRUE(onecat_abort_is_triggered(c0), "rank 0 abort flag must be set");
  CHECK_TRUE(onecat_abort_is_triggered(c1),
             "rank 1 must observe shared abort flag immediately");
  onecat_abort_destroy(c1);
  onecat_abort_destroy(c0);

  // Test explicit trigger propagation.
  const std::string shm2 =
      "/onecat_test_abort_t2_" + std::to_string(static_cast<long>(getpid()));
  CHECK_OK(onecat_abort_create(shm2.c_str(), 0, 2, &c0));
  CHECK_OK(onecat_abort_create(shm2.c_str(), 1, 2, &c1));
  onecat_abort_trigger(c0, 42);
  CHECK_TRUE(onecat_abort_is_triggered(c1),
             "explicit abort trigger must propagate via POSIX SHM");
  CHECK_TRUE(!onecat_abort_check_peers(c1, 5000),
             "check_peers must return false after explicit abort");
  onecat_abort_destroy(c1);
  onecat_abort_destroy(c0);

  std::printf(
      "[PASS] test_abort_coordinator (POSIX SHM heartbeat + trigger)\n");
  return true;
}

// ---- Test 7: Hardware CUDA Tracer JSON Output ----
bool test_cuda_tracer() {
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream comp_s = onecat_session_compute_stream(sess);

  OnecatTracer tracer = nullptr;
  CHECK_OK(onecat_tracer_create(sess, 32, &tracer));

  void* d_a = nullptr;
  void* d_b = nullptr;
  constexpr size_t kBytes = 2ull * 1024ull * 1024ull;
  CHECK_OK(onecat_vram_alloc(sess, kBytes, &d_a));
  CHECK_OK(onecat_vram_alloc(sess, kBytes, &d_b));

  uint32_t s0 = 0, s1 = 0;
  CHECK_OK(onecat_tracer_begin(tracer, "runtime", "memset_a", comp_s, &s0));
  CHECK_OK(onecat_memset_async(d_a, 1, kBytes, comp_s));
  CHECK_OK(onecat_tracer_end(tracer, s0, comp_s));

  CHECK_OK(
      onecat_tracer_begin(tracer, "runtime", "memcpy_a_to_b", comp_s, &s1));
  CHECK_OK(onecat_memcpy_d2d_async(d_b, d_a, kBytes, comp_s));
  CHECK_OK(onecat_tracer_end(tracer, s1, comp_s));

  const std::string trace_path = "/tmp/onecat_test_trace_" +
                                 std::to_string(static_cast<long>(getpid())) +
                                 ".json";
  CHECK_OK(onecat_tracer_flush_json(tracer, trace_path.c_str()));

  std::ifstream ifs(trace_path);
  CHECK_TRUE(ifs.good(), "failed to open flushed trace JSON");
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string json = oss.str();
  ifs.close();
  (void)unlink(trace_path.c_str());

  CHECK_TRUE(json.find("\"traceEvents\"") != std::string::npos,
             "missing traceEvents key");
  CHECK_TRUE(json.find("\"memset_a\"") != std::string::npos,
             "missing memset_a span");
  CHECK_TRUE(json.find("\"memcpy_a_to_b\"") != std::string::npos,
             "missing memcpy_a_to_b span");
  CHECK_TRUE(json.find("\"ph\":\"X\"") != std::string::npos,
             "missing complete event phase X");
  CHECK_TRUE(json.find("\"dur\":") != std::string::npos,
             "missing duration field");

  onecat_tracer_reset(tracer);
  onecat_vram_free(sess, d_b);
  onecat_vram_free(sess, d_a);
  onecat_tracer_destroy(tracer);
  onecat_session_destroy(sess);
  std::printf("[PASS] test_cuda_tracer (Chrome/Perfetto JSON verified)\n");
  return true;
}

// ---- Test 8: Multi-GPU Full-Mesh NVLink P2P Collectives ----
bool test_nvlink_p2p_collectives(int32_t dev_count) {
  const int32_t W = std::min<int32_t>(dev_count, 4);
  std::vector<OnecatSession> sessions(static_cast<size_t>(W), nullptr);
  std::vector<OnecatComm> comms(static_cast<size_t>(W), nullptr);
  std::vector<OnecatStream> streams(static_cast<size_t>(W), nullptr);

  for (int32_t r = 0; r < W; ++r) {
    CHECK_OK(onecat_session_create(r, &sessions[static_cast<size_t>(r)]));
    streams[static_cast<size_t>(r)] =
        onecat_session_comm_stream(sessions[static_cast<size_t>(r)]);
  }
  CHECK_OK(onecat_comm_create_local_p2p(sessions.data(), W, comms.data()));

  for (int32_t r = 0; r < W; ++r) {
    CHECK_TRUE(onecat_comm_rank(comms[static_cast<size_t>(r)]) == r,
               "comm rank mismatch");
    CHECK_TRUE(onecat_comm_world_size(comms[static_cast<size_t>(r)]) == W,
               "comm world_size mismatch");
  }
  std::printf("  Testing Local P2P Comm with world_size=%d (nvlink_p2p=%s)\n",
              W, onecat_comm_has_nvlink_p2p(comms[0]) ? "true" : "false");

  // Helper to run rank-parallel collective lambdas.
  auto run_all_ranks = [&](auto&& fn) -> bool {
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(W));
    for (int32_t r = 0; r < W; ++r) {
      threads.emplace_back([&, r]() {
        if (!fn(r)) {
          ok.store(false);
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    return ok.load();
  };

  // --- 8a. NVLink P2P Broadcast (correctness + 64 MiB bandwidth) ---
  {
    constexpr size_t kBcastBytes = 64ull * 1024ull * 1024ull;
    std::vector<void*> bufs(static_cast<size_t>(W), nullptr);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], kBcastBytes,
                                 &bufs[static_cast<size_t>(r)]));
    }

    // Test broadcasting from root = 0 AND (if W > 1) root = W - 1!
    std::vector<int32_t> roots = {0};
    if (W > 1) {
      roots.push_back(W - 1);
    }

    const size_t n_u32 = kBcastBytes / sizeof(uint32_t);
    std::vector<uint32_t> h_root(n_u32);
    for (int32_t root : roots) {
      for (size_t i = 0; i < n_u32; ++i) {
        h_root[i] = static_cast<uint32_t>(root * 99991u + i * 1315423911u);
      }
      for (int32_t r = 0; r < W; ++r) {
        if (r == root) {
          CHECK_OK(onecat_memcpy_h2d_async(bufs[static_cast<size_t>(r)],
                                           h_root.data(), kBcastBytes,
                                           streams[static_cast<size_t>(r)]));
        } else {
          CHECK_OK(onecat_memset_async(bufs[static_cast<size_t>(r)], 0,
                                       kBcastBytes,
                                       streams[static_cast<size_t>(r)]));
        }
      }

      const bool ok = run_all_ranks([&](int32_t r) {
        if (onecat_comm_broadcast(comms[static_cast<size_t>(r)],
                                  bufs[static_cast<size_t>(r)], kBcastBytes,
                                  root, streams[static_cast<size_t>(r)]) !=
            ONECAT_OK) {
          return false;
        }
        return onecat_stream_sync(streams[static_cast<size_t>(r)]) == ONECAT_OK;
      });
      CHECK_TRUE(ok, "P2P broadcast failed");

      std::vector<uint32_t> h_chk(n_u32, 0);
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_memcpy_d2h_async(
            h_chk.data(), bufs[static_cast<size_t>(r)], kBcastBytes,
            streams[static_cast<size_t>(r)]));
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
        for (size_t i = 0; i < n_u32; i += 8191) {
          CHECK_TRUE(h_chk[i] == h_root[i], "P2P broadcast byte mismatch");
        }
      }
    }

    // Benchmark 64 MiB broadcast over NVLink (warmup + 15 iterations).
    constexpr int kWarmup = 3;
    constexpr int kIters = 15;
    for (int it = 0; it < kWarmup; ++it) {
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   return onecat_comm_broadcast(
                              comms[static_cast<size_t>(r)],
                              bufs[static_cast<size_t>(r)], kBcastBytes, 0,
                              streams[static_cast<size_t>(r)]) == ONECAT_OK;
                 }),
                 "broadcast warmup failed");
    }
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
    }

    const double t0 = now_sec();
    for (int it = 0; it < kIters; ++it) {
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   return onecat_comm_broadcast(
                              comms[static_cast<size_t>(r)],
                              bufs[static_cast<size_t>(r)], kBcastBytes, 0,
                              streams[static_cast<size_t>(r)]) == ONECAT_OK;
                 }),
                 "broadcast bench failed");
    }
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
    }
    const double dt = std::max(1e-9, (now_sec() - t0) / kIters);
    const double agg_gbps =
        (W > 1)
            ? (static_cast<double>(W - 1) * static_cast<double>(kBcastBytes)) /
                  (dt * 1e9)
            : 0.0;
    const double eff_gbps = static_cast<double>(kBcastBytes) / (dt * 1e9);
    std::printf(
        "  [BENCH] NVLink Broadcast 64 MiB (%d GPUs): %.1f us | eff %.2f GB/s "
        "| agg P2P %.2f GB/s\n",
        W, dt * 1e6, eff_gbps, agg_gbps);

    // Verify 4-byte (<16B) single-token broadcast & top1x_argmax are CUDA-Graph safe
    // on BOTH NVLink P2P and host-mapped zero-copy PCIe LL comm!
    if (W == 2 || W == 4) {
      std::vector<void*> d_tok(static_cast<size_t>(W), nullptr);
      std::vector<void*> d_pk(static_cast<size_t>(W), nullptr);
      std::vector<void*> d_out(static_cast<size_t>(W), nullptr);
      std::vector<OnecatGraphCache> gc(static_cast<size_t>(W), nullptr);
      constexpr int32_t kRows = 8;
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_vram_alloc(sessions[r], 4, &d_tok[r]));
        CHECK_OK(onecat_vram_alloc(sessions[r], kRows * 8, &d_pk[r]));
        CHECK_OK(onecat_vram_alloc(sessions[r], kRows * 4, &d_out[r]));
        CHECK_OK(onecat_graph_cache_create(sessions[r], &gc[r]));
      }
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   if (onecat_graph_begin_capture(gc[r], streams[r]) != ONECAT_OK)
                     return false;
                   if (onecat_comm_broadcast(comms[r], d_tok[r], 4, 0, streams[r]) !=
                       ONECAT_OK)
                     return false;
                   if (onecat_comm_top1x_argmax(
                           comms[r], d_pk[r], static_cast<int32_t*>(d_out[r]),
                           kRows, streams[r]) != ONECAT_OK)
                     return false;
                   return onecat_graph_end_capture(gc[r], 77u, streams[r]) ==
                          ONECAT_OK;
                 }),
                 "4B broadcast + top1x_argmax CUDA Graph capture failed");
      for (int iter = 0; iter < 16; ++iter) {
        const int32_t exp_tok = 42000 + iter;
        for (int32_t r = 0; r < W; ++r) {
          const int32_t init_tok = (r == 0) ? exp_tok : -1;
          CHECK_OK(onecat_memcpy_h2d_async(d_tok[r], &init_tok, 4, streams[r]));
          uint32_t pk[kRows * 2];
          for (int32_t row = 0; row < kRows; ++row) {
            const float val = (r == (row + iter) % W) ? 10.0f : static_cast<float>(r);
            uint32_t vbits = 0;
            std::memcpy(&vbits, &val, sizeof(vbits));
            pk[row * 2] = vbits;
            pk[row * 2 + 1] = static_cast<uint32_t>(r * 1000 + row);
          }
          CHECK_OK(onecat_memcpy_h2d_async(d_pk[r], pk, sizeof(pk), streams[r]));
        }
        CHECK_TRUE(run_all_ranks([&](int32_t r) {
                     return onecat_graph_launch(gc[r], 77u, streams[r]) ==
                            ONECAT_OK;
                   }),
                   "4B broadcast + top1x_argmax CUDA Graph replay failed");
        for (int32_t r = 0; r < W; ++r) {
          int32_t got_tok = 0;
          int32_t got_ids[kRows] = {};
          CHECK_OK(onecat_memcpy_d2h_async(&got_tok, d_tok[r], 4, streams[r]));
          CHECK_OK(
              onecat_memcpy_d2h_async(got_ids, d_out[r], sizeof(got_ids), streams[r]));
          CHECK_OK(onecat_stream_sync(streams[r]));
          CHECK_TRUE(got_tok == exp_tok, "4B graph broadcast token mismatch");
          for (int32_t row = 0; row < kRows; ++row) {
            const int32_t win_r = (row + iter) % W;
            CHECK_TRUE(got_ids[row] == win_r * 1000 + row,
                       "graph top1x_argmax winner mismatch");
          }
        }
      }
      for (int32_t r = 0; r < W; ++r) {
        onecat_graph_cache_destroy(gc[r]);
        onecat_vram_free(sessions[r], d_out[r]);
        onecat_vram_free(sessions[r], d_pk[r]);
        onecat_vram_free(sessions[r], d_tok[r]);
      }
    }

    for (int32_t r = 0; r < W; ++r) {
      onecat_vram_free(sessions[static_cast<size_t>(r)],
                       bufs[static_cast<size_t>(r)]);
    }
  }

  // --- 8b. NVLink P2P AllReduce FP16 (small 1-shot, medium 1-shot, large
  // chunked, odd tail) ---
  {
    const std::vector<size_t> test_counts = {4096, 65536, 300007, 524288};
    for (size_t count : test_counts) {
      const size_t nbytes = count * sizeof(uint16_t);
      std::vector<void*> d_in(static_cast<size_t>(W), nullptr);
      std::vector<void*> d_out(static_cast<size_t>(W), nullptr);
      std::vector<std::vector<uint16_t>> h_in(static_cast<size_t>(W),
                                              std::vector<uint16_t>(count));
      std::vector<double> ref_fp64(count, 0.0);

      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                   &d_in[static_cast<size_t>(r)]));
        CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                   &d_out[static_cast<size_t>(r)]));
        for (size_t i = 0; i < count; ++i) {
          const float v =
              0.25f * std::sin(static_cast<float>(i % 997) * 0.013f +
                               static_cast<float>(r + 1) * 0.7f) +
              0.1f * static_cast<float>(r - 1);
          const uint16_t h = float_to_fp16(v);
          h_in[static_cast<size_t>(r)][i] = h;
          ref_fp64[i] += static_cast<double>(fp16_to_float(h));
        }
        CHECK_OK(onecat_memcpy_h2d_async(
            d_in[static_cast<size_t>(r)], h_in[static_cast<size_t>(r)].data(),
            nbytes, streams[static_cast<size_t>(r)]));
      }
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
      }

      // Out-of-place AllReduce across all ranks in parallel threads.
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   return onecat_comm_all_reduce(
                              comms[static_cast<size_t>(r)],
                              d_in[static_cast<size_t>(r)],
                              d_out[static_cast<size_t>(r)], count,
                              ONECAT_DTYPE_FP16,
                              streams[static_cast<size_t>(r)]) == ONECAT_OK;
                 }),
                 "P2P AllReduce FP16 failed");
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
      }

      double max_abs_err = 0.0;
      std::vector<uint16_t> h_out(count);
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_memcpy_d2h_async(h_out.data(),
                                         d_out[static_cast<size_t>(r)], nbytes,
                                         streams[static_cast<size_t>(r)]));
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
        for (size_t i = 0; i < count; ++i) {
          const double got = static_cast<double>(fp16_to_float(h_out[i]));
          const double exp = static_cast<double>(
              fp16_to_float(float_to_fp16(static_cast<float>(ref_fp64[i]))));
          const double err = std::fabs(got - exp);
          if (err > max_abs_err) {
            max_abs_err = err;
          }
        }
      }
      CHECK_TRUE(max_abs_err <= 2e-3,
                 "P2P AllReduce FP16 exceeded FP64 reference tolerance");

      // Also verify in-place single-host-thread sequential launch (proves
      // host-free device barrier on BOTH NVLink P2P and host-mapped PCIe!).
      {
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_memcpy_h2d_async(d_out[static_cast<size_t>(r)],
                                           h_in[static_cast<size_t>(r)].data(),
                                           nbytes,
                                           streams[static_cast<size_t>(r)]));
        }
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_comm_all_reduce(
              comms[static_cast<size_t>(r)], d_out[static_cast<size_t>(r)],
              d_out[static_cast<size_t>(r)], count, ONECAT_DTYPE_FP16,
              streams[static_cast<size_t>(r)]));
        }
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_memcpy_d2h_async(
              h_out.data(), d_out[static_cast<size_t>(r)], nbytes,
              streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
          for (size_t i = 0; i < count; i += 257) {
            const double got = static_cast<double>(fp16_to_float(h_out[i]));
            const double exp = static_cast<double>(
                fp16_to_float(float_to_fp16(static_cast<float>(ref_fp64[i]))));
            CHECK_TRUE(std::fabs(got - exp) <= 2e-3,
                       "in-place sequential P2P AllReduce mismatch");
          }
        }
      }

      // Benchmark latency & busbw (warmup + 50 iterations).
      constexpr int kWarmup = 5;
      constexpr int kIters = 50;
      for (int it = 0; it < kWarmup; ++it) {
        CHECK_TRUE(run_all_ranks([&](int32_t r) {
                     return onecat_comm_all_reduce(
                                comms[static_cast<size_t>(r)],
                                d_in[static_cast<size_t>(r)],
                                d_out[static_cast<size_t>(r)], count,
                                ONECAT_DTYPE_FP16,
                                streams[static_cast<size_t>(r)]) == ONECAT_OK;
                   }),
                   "AllReduce warmup failed");
      }
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
      }

      const double t0 = now_sec();
      for (int it = 0; it < kIters; ++it) {
        CHECK_TRUE(run_all_ranks([&](int32_t r) {
                     return onecat_comm_all_reduce(
                                comms[static_cast<size_t>(r)],
                                d_in[static_cast<size_t>(r)],
                                d_out[static_cast<size_t>(r)], count,
                                ONECAT_DTYPE_FP16,
                                streams[static_cast<size_t>(r)]) == ONECAT_OK;
                   }),
                   "AllReduce bench failed");
      }
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
      }
      const double dt = std::max(1e-9, (now_sec() - t0) / kIters);
      const double algbw = static_cast<double>(nbytes) / (dt * 1e9);
      const double busbw =
          (W > 1) ? algbw * (2.0 * static_cast<double>(W - 1) / W) : algbw;
      std::printf(
          "  [BENCH] NVLink AllReduce FP16 count=%zu (%zu KiB): %.2f us | "
          "algbw=%.2f GB/s | busbw=%.2f GB/s | max_err=%.2e\n",
          count, nbytes / 1024, dt * 1e6, algbw, busbw, max_abs_err);

      for (int32_t r = 0; r < W; ++r) {
        onecat_vram_free(sessions[static_cast<size_t>(r)],
                         d_in[static_cast<size_t>(r)]);
        onecat_vram_free(sessions[static_cast<size_t>(r)],
                         d_out[static_cast<size_t>(r)]);
      }
    }
  }

  // --- 8c. AllReduce FP32 + AllGather + Barrier ---
  {
    constexpr size_t kCount = 16384;
    const size_t nbytes = kCount * sizeof(float);
    std::vector<void*> d_in(static_cast<size_t>(W), nullptr);
    std::vector<void*> d_out(static_cast<size_t>(W), nullptr);
    std::vector<void*> d_gather(static_cast<size_t>(W), nullptr);
    std::vector<double> ref_fp64(kCount, 0.0);

    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                 &d_in[static_cast<size_t>(r)]));
      CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                 &d_out[static_cast<size_t>(r)]));
      CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)],
                                 nbytes * static_cast<size_t>(W),
                                 &d_gather[static_cast<size_t>(r)]));
      std::vector<float> h_in(kCount);
      for (size_t i = 0; i < kCount; ++i) {
        h_in[i] = static_cast<float>((r + 1) * 10) +
                  static_cast<float>(i % 251) * 0.01f;
        ref_fp64[i] += static_cast<double>(h_in[i]);
      }
      CHECK_OK(onecat_memcpy_h2d_async(d_in[static_cast<size_t>(r)],
                                       h_in.data(), nbytes,
                                       streams[static_cast<size_t>(r)]));
    }
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
    }

    CHECK_TRUE(
        run_all_ranks([&](int32_t r) {
          if (onecat_comm_all_reduce(
                  comms[static_cast<size_t>(r)], d_in[static_cast<size_t>(r)],
                  d_out[static_cast<size_t>(r)], kCount, ONECAT_DTYPE_FP32,
                  streams[static_cast<size_t>(r)]) != ONECAT_OK) {
            return false;
          }
          if (onecat_comm_all_gather(
                  comms[static_cast<size_t>(r)], d_in[static_cast<size_t>(r)],
                  d_gather[static_cast<size_t>(r)], kCount, ONECAT_DTYPE_FP32,
                  streams[static_cast<size_t>(r)]) != ONECAT_OK) {
            return false;
          }
          return onecat_comm_barrier(comms[static_cast<size_t>(r)],
                                     streams[static_cast<size_t>(r)]) ==
                 ONECAT_OK;
        }),
        "FP32 AllReduce / AllGather / Barrier failed");

    std::vector<float> h_out(kCount);
    std::vector<float> h_gather(kCount * static_cast<size_t>(W));
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
      CHECK_OK(onecat_memcpy_d2h_async(h_out.data(),
                                       d_out[static_cast<size_t>(r)], nbytes,
                                       streams[static_cast<size_t>(r)]));
      CHECK_OK(onecat_memcpy_d2h_async(
          h_gather.data(), d_gather[static_cast<size_t>(r)],
          nbytes * static_cast<size_t>(W), streams[static_cast<size_t>(r)]));
      CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));

      for (size_t i = 0; i < kCount; ++i) {
        CHECK_TRUE(
            std::fabs(static_cast<double>(h_out[i]) - ref_fp64[i]) < 1e-4,
            "FP32 AllReduce mismatch");
      }
      for (int32_t p = 0; p < W; ++p) {
        for (size_t i = 0; i < kCount; i += 257) {
          const float exp = static_cast<float>((p + 1) * 10) +
                            static_cast<float>(i % 251) * 0.01f;
          CHECK_TRUE(std::fabs(h_gather[static_cast<size_t>(p) * kCount + i] -
                               exp) < 1e-5f,
                     "AllGather mismatch");
        }
      }
      onecat_vram_free(sessions[static_cast<size_t>(r)],
                       d_in[static_cast<size_t>(r)]);
      onecat_vram_free(sessions[static_cast<size_t>(r)],
                       d_out[static_cast<size_t>(r)]);
      onecat_vram_free(sessions[static_cast<size_t>(r)],
                       d_gather[static_cast<size_t>(r)]);
    }
  }

  // --- 8d. Fused P2P AllReduce + Residual Add + RMSNorm (Standard & Gemma) ---
  {
    const float eps = 1e-6f;
    for (bool gemma : {false, true}) {
      for (int32_t num_tokens : {8, 160}) {
        const int32_t hidden_size = 4096;
        const size_t total_elems =
            static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
        const size_t act_bytes = total_elems * sizeof(uint16_t);
        const size_t w_bytes =
            static_cast<size_t>(hidden_size) * sizeof(uint16_t);

        std::vector<uint16_t> h_weight(static_cast<size_t>(hidden_size));
        for (int32_t d = 0; d < hidden_size; ++d) {
          const float w =
              gemma ? (0.05f * std::cos(static_cast<float>(d) * 0.01f))
                    : (0.9f + 0.2f * std::sin(static_cast<float>(d) * 0.01f));
          h_weight[static_cast<size_t>(d)] = float_to_fp16(w);
        }

        std::vector<uint16_t> h_res(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
          h_res[i] = float_to_fp16(
              0.3f * std::cos(static_cast<float>(i % 509) * 0.02f));
        }

        std::vector<std::vector<uint16_t>> h_hid(
            static_cast<size_t>(W), std::vector<uint16_t>(total_elems));
        std::vector<void*> d_hid(static_cast<size_t>(W), nullptr);
        std::vector<void*> d_res(static_cast<size_t>(W), nullptr);
        std::vector<void*> d_w(static_cast<size_t>(W), nullptr);

        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)],
                                     act_bytes,
                                     &d_hid[static_cast<size_t>(r)]));
          CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)],
                                     act_bytes,
                                     &d_res[static_cast<size_t>(r)]));
          CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], w_bytes,
                                     &d_w[static_cast<size_t>(r)]));
          for (size_t i = 0; i < total_elems; ++i) {
            const float v =
                0.2f * std::sin(static_cast<float>(i % 733) * 0.017f +
                                static_cast<float>(r) * 0.5f);
            h_hid[static_cast<size_t>(r)][i] = float_to_fp16(v);
          }
          CHECK_OK(onecat_memcpy_h2d_async(d_hid[static_cast<size_t>(r)],
                                           h_hid[static_cast<size_t>(r)].data(),
                                           act_bytes,
                                           streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_memcpy_h2d_async(d_res[static_cast<size_t>(r)],
                                           h_res.data(), act_bytes,
                                           streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_memcpy_h2d_async(d_w[static_cast<size_t>(r)],
                                           h_weight.data(), w_bytes,
                                           streams[static_cast<size_t>(r)]));
        }
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
        }

        // Exact CPU FP64 reference.
        std::vector<double> ref_res(total_elems, 0.0);
        std::vector<double> ref_norm(total_elems, 0.0);
        for (int32_t t = 0; t < num_tokens; ++t) {
          double sum_sq = 0.0;
          for (int32_t d = 0; d < hidden_size; ++d) {
            const size_t idx = static_cast<size_t>(t) * hidden_size + d;
            double acc = static_cast<double>(fp16_to_float(h_res[idx]));
            for (int32_t r = 0; r < W; ++r) {
              acc += static_cast<double>(
                  fp16_to_float(h_hid[static_cast<size_t>(r)][idx]));
            }
            ref_res[idx] = acc;
            sum_sq += acc * acc;
          }
          const double inv_rms =
              1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_size) +
                              static_cast<double>(eps));
          for (int32_t d = 0; d < hidden_size; ++d) {
            const size_t idx = static_cast<size_t>(t) * hidden_size + d;
            const double w = static_cast<double>(fp16_to_float(h_weight[d])) +
                             (gemma ? 1.0 : 0.0);
            ref_norm[idx] = ref_res[idx] * inv_rms * w;
          }
        }

        CHECK_TRUE(run_all_ranks([&](int32_t r) {
                     OnecatCommRmsNormDesc rn_desc{};
                     rn_desc.hidden_inout = d_hid[static_cast<size_t>(r)];
                     rn_desc.residual_inout = d_res[static_cast<size_t>(r)];
                     rn_desc.norm_weight = d_w[static_cast<size_t>(r)];
                     rn_desc.num_tokens = num_tokens;
                     rn_desc.hidden_size = hidden_size;
                     rn_desc.eps = eps;
                     rn_desc.gemma_style = gemma;
                     return onecat_comm_all_reduce_rms_norm_fp16(
                                comms[static_cast<size_t>(r)], &rn_desc,
                                streams[static_cast<size_t>(r)]) == ONECAT_OK;
                   }),
                   "fused AllReduce + RMSNorm failed");

        double max_res_err = 0.0;
        double max_norm_err = 0.0;
        std::vector<uint16_t> got_hid(total_elems);
        std::vector<uint16_t> got_res(total_elems);
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_memcpy_d2h_async(
              got_hid.data(), d_hid[static_cast<size_t>(r)], act_bytes,
              streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_memcpy_d2h_async(
              got_res.data(), d_res[static_cast<size_t>(r)], act_bytes,
              streams[static_cast<size_t>(r)]));
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
          for (size_t i = 0; i < total_elems; ++i) {
            max_res_err = std::max(
                max_res_err,
                std::fabs(static_cast<double>(fp16_to_float(got_res[i])) -
                          ref_res[i]));
            max_norm_err = std::max(
                max_norm_err,
                std::fabs(static_cast<double>(fp16_to_float(got_hid[i])) -
                          ref_norm[i]));
          }
          onecat_vram_free(sessions[static_cast<size_t>(r)],
                           d_hid[static_cast<size_t>(r)]);
          onecat_vram_free(sessions[static_cast<size_t>(r)],
                           d_res[static_cast<size_t>(r)]);
          onecat_vram_free(sessions[static_cast<size_t>(r)],
                           d_w[static_cast<size_t>(r)]);
        }
        CHECK_TRUE(max_res_err <= 5e-3,
                   "fused AllReduce+RMSNorm residual error too high");
        CHECK_TRUE(max_norm_err <= 5e-3,
                   "fused AllReduce+RMSNorm output error too high");
        std::printf(
            "  [PASS] Fused AR+RMSNorm (gemma=%d, tokens=%d, H=%d): "
            "res_err=%.2e, norm_err=%.2e\n",
            static_cast<int>(gemma), num_tokens, hidden_size, max_res_err,
            max_norm_err);
      }
    }
  }

  // Test 7d: 1-hop NVLink P2P Pair Exchange (`r <-> r ^ 1`, single + multi-chunk,
  // with and without fused `self_dst` copy).
  if ((W & 1) == 0) {
    const size_t pair_sizes[] = {64u, 16384u, 270336u, 3u * 1024u * 1024u + 16u};
    for (size_t nbytes : pair_sizes) {
      for (bool with_self : {false, true}) {
        const size_t n_u32 = nbytes / sizeof(uint32_t);
        std::vector<void*> d_send(static_cast<size_t>(W), nullptr);
        std::vector<void*> d_recv(static_cast<size_t>(W), nullptr);
        std::vector<void*> d_self(static_cast<size_t>(W), nullptr);
        for (int32_t r = 0; r < W; ++r) {
          std::vector<uint32_t> h_in(n_u32);
          for (size_t i = 0; i < n_u32; ++i) {
            h_in[i] = static_cast<uint32_t>(r * 0x1000000u + (i & 0xFFFFFu));
          }
          CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                     &d_send[static_cast<size_t>(r)]));
          CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                     &d_recv[static_cast<size_t>(r)]));
          if (with_self) {
            CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)], nbytes,
                                       &d_self[static_cast<size_t>(r)]));
          }
          CHECK_OK(onecat_memcpy_h2d_async(d_send[static_cast<size_t>(r)],
                                           h_in.data(), nbytes,
                                           streams[static_cast<size_t>(r)]));
        }
        std::vector<std::thread> workers;
        std::vector<OnecatStatus> statuses(static_cast<size_t>(W), ONECAT_OK);
        for (int32_t r = 0; r < W; ++r) {
          workers.emplace_back([&, r]() {
            const int32_t peer = r ^ 1;
            statuses[static_cast<size_t>(r)] = onecat_comm_pair_exchange(
                comms[static_cast<size_t>(r)], d_send[static_cast<size_t>(r)],
                d_recv[static_cast<size_t>(r)],
                with_self ? d_self[static_cast<size_t>(r)] : nullptr, nbytes,
                peer, streams[static_cast<size_t>(r)]);
          });
        }
        for (auto& th : workers) th.join();
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(statuses[static_cast<size_t>(r)]);
          std::vector<uint32_t> h_recv(n_u32, 0u);
          CHECK_OK(onecat_memcpy_d2h_async(h_recv.data(),
                                           d_recv[static_cast<size_t>(r)], nbytes,
                                           streams[static_cast<size_t>(r)]));
          std::vector<uint32_t> h_self(with_self ? n_u32 : 0u, 0u);
          if (with_self) {
            CHECK_OK(onecat_memcpy_d2h_async(
                h_self.data(), d_self[static_cast<size_t>(r)], nbytes,
                streams[static_cast<size_t>(r)]));
          }
          CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
          const int32_t peer = r ^ 1;
          for (size_t i = 0; i < n_u32; i += (n_u32 > 1024 ? 1021 : 1)) {
            const uint32_t exp_p =
                static_cast<uint32_t>(peer * 0x1000000u + (i & 0xFFFFFu));
            CHECK_TRUE(h_recv[i] == exp_p, "pair_exchange recv mismatch");
            if (with_self) {
              const uint32_t exp_s =
                  static_cast<uint32_t>(r * 0x1000000u + (i & 0xFFFFFu));
              CHECK_TRUE(h_self[i] == exp_s, "pair_exchange self_dst mismatch");
            }
          }
          onecat_vram_free(sessions[static_cast<size_t>(r)],
                           d_send[static_cast<size_t>(r)]);
          onecat_vram_free(sessions[static_cast<size_t>(r)],
                           d_recv[static_cast<size_t>(r)]);
          if (with_self) {
            onecat_vram_free(sessions[static_cast<size_t>(r)],
                             d_self[static_cast<size_t>(r)]);
          }
        }
      }
    }
    std::printf("  [PASS] NVLink P2P PairExchange (64B..3MiB, self_dst=0/1)\n");
  }

  // Test 7e: NVLink P2P All-to-All (1-RTT LL 64B..256KiB + chunked push-write
  // 512KiB..6MiB + interleaved AllGather LL/chunked sharing LL ring!).
  {
    const size_t a2a_slices[] = {64u, 98304u, 262144u, 524288u,
                                 5u * 1024u * 1024u};
    for (size_t slice_bytes : a2a_slices) {
      const size_t n_u32_slice = slice_bytes / sizeof(uint32_t);
      const size_t total_bytes = slice_bytes * static_cast<size_t>(W);
      std::vector<void*> d_send(static_cast<size_t>(W), nullptr);
      std::vector<void*> d_recv(static_cast<size_t>(W), nullptr);
      for (int32_t r = 0; r < W; ++r) {
        std::vector<uint32_t> h_in(n_u32_slice * static_cast<size_t>(W));
        for (int32_t dst = 0; dst < W; ++dst) {
          for (size_t i = 0; i < n_u32_slice; ++i) {
            h_in[static_cast<size_t>(dst) * n_u32_slice + i] =
                static_cast<uint32_t>((r << 24) | (dst << 20) | (i & 0xFFFFFu));
          }
        }
        CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)],
                                   total_bytes, &d_send[static_cast<size_t>(r)]));
        CHECK_OK(onecat_vram_alloc(sessions[static_cast<size_t>(r)],
                                   total_bytes, &d_recv[static_cast<size_t>(r)]));
        CHECK_OK(onecat_memcpy_h2d_async(d_send[static_cast<size_t>(r)],
                                         h_in.data(), total_bytes,
                                         streams[static_cast<size_t>(r)]));
      }
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   if (onecat_comm_all_to_all(
                           comms[static_cast<size_t>(r)],
                           d_send[static_cast<size_t>(r)],
                           d_recv[static_cast<size_t>(r)], slice_bytes,
                           ONECAT_DTYPE_UINT8,
                           streams[static_cast<size_t>(r)]) != ONECAT_OK) {
                     return false;
                   }
                   return onecat_stream_sync(streams[static_cast<size_t>(r)]) ==
                          ONECAT_OK;
                 }),
                 "P2P all_to_all failed");

      std::vector<uint32_t> h_out(n_u32_slice * static_cast<size_t>(W), 0u);
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_memcpy_d2h_async(h_out.data(),
                                         d_recv[static_cast<size_t>(r)],
                                         total_bytes,
                                         streams[static_cast<size_t>(r)]));
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
        const size_t step = (n_u32_slice > 1024) ? 997 : 1;
        for (int32_t src = 0; src < W; ++src) {
          for (size_t i = 0; i < n_u32_slice; i += step) {
            const uint32_t got =
                h_out[static_cast<size_t>(src) * n_u32_slice + i];
            const uint32_t exp =
                static_cast<uint32_t>((src << 24) | (r << 20) | (i & 0xFFFFFu));
            CHECK_TRUE(got == exp, "P2P all_to_all data mismatch");
          }
        }
        // Also test interleaved AllGather of the same slice_bytes to prove
        // shared LL ring slot rotation between AllToAll and AllGather!
        CHECK_OK(onecat_memset_async(d_recv[static_cast<size_t>(r)], 0,
                                     total_bytes,
                                     streams[static_cast<size_t>(r)]));
      }
      CHECK_TRUE(run_all_ranks([&](int32_t r) {
                   if (onecat_comm_all_gather(
                           comms[static_cast<size_t>(r)],
                           d_send[static_cast<size_t>(r)],
                           d_recv[static_cast<size_t>(r)], slice_bytes,
                           ONECAT_DTYPE_UINT8,
                           streams[static_cast<size_t>(r)]) != ONECAT_OK) {
                     return false;
                   }
                   return onecat_stream_sync(streams[static_cast<size_t>(r)]) ==
                          ONECAT_OK;
                 }),
                 "interleaved P2P all_gather failed");
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_memcpy_d2h_async(h_out.data(),
                                         d_recv[static_cast<size_t>(r)],
                                         total_bytes,
                                         streams[static_cast<size_t>(r)]));
        CHECK_OK(onecat_stream_sync(streams[static_cast<size_t>(r)]));
        const size_t step = (n_u32_slice > 1024) ? 997 : 1;
        for (int32_t src = 0; src < W; ++src) {
          for (size_t i = 0; i < n_u32_slice; i += step) {
            const uint32_t got =
                h_out[static_cast<size_t>(src) * n_u32_slice + i];
            const uint32_t exp =
                static_cast<uint32_t>((src << 24) | (i & 0xFFFFFu));
            CHECK_TRUE(got == exp, "interleaved P2P all_gather mismatch");
          }
        }
        onecat_vram_free(sessions[static_cast<size_t>(r)],
                         d_send[static_cast<size_t>(r)]);
        onecat_vram_free(sessions[static_cast<size_t>(r)],
                         d_recv[static_cast<size_t>(r)]);
      }
    }
    std::printf("  [PASS] NVLink P2P AllToAll + Interleaved AllGather (64B..5MiB)\n");
  }

  for (int32_t r = 0; r < W; ++r) {
    onecat_comm_destroy(comms[static_cast<size_t>(r)]);
    onecat_session_destroy(sessions[static_cast<size_t>(r)]);
  }
  std::printf("[PASS] test_nvlink_p2p_collectives (world_size=%d)\n", W);
  return true;
}

// ---- Test 9: Green Context SM Partitioning & Concurrent Dual-Comm Safety ----
bool test_sm_partition_and_dual_comm(int32_t dev_count) {
  // Invalid argument checks.
  CHECK_TRUE(onecat_sm_partition_supported(0, nullptr, nullptr, nullptr) ==
                 ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on NULL out_supported");
  CHECK_TRUE(onecat_sm_partition_create(nullptr, 0, nullptr) ==
                 ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on NULL sess/out_part");
  CHECK_TRUE(onecat_sm_partition_stream(nullptr) == nullptr,
             "expected NULL stream for NULL partition");
  OnecatSmPartitionInfo dummy_info{};
  CHECK_TRUE(onecat_sm_partition_query(nullptr, &dummy_info) ==
                 ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on NULL partition query");
  onecat_clear_error();

  OnecatDeviceInfo dev0{};
  CHECK_OK(onecat_device_query(0, &dev0));

  int32_t drv_ver = 0;
  int32_t min_gran = 0;
  bool supported = false;
  CHECK_OK(onecat_sm_partition_supported(0, &drv_ver, &min_gran, &supported));
  CHECK_TRUE(min_gran > 0, "expected positive SM partition granularity");
  std::printf(
      "  SM Partition probe (dev0): driver=%d | total_sms=%d | min_gran=%d | "
      "supported=%s\n",
      drv_ver, dev0.sm_count, min_gran, supported ? "true" : "false");

  // Create two independent OnecatSessions on GPU 0 (Main + Prefill Lane).
  OnecatSession main_sess = nullptr;
  OnecatSession lane_sess = nullptr;
  CHECK_OK(onecat_session_create(0, &main_sess));
  CHECK_OK(onecat_session_create(0, &lane_sess));

  OnecatSmPartition bad_part = nullptr;
  CHECK_TRUE(onecat_sm_partition_create(lane_sess, -4, &bad_part) ==
                 ONECAT_ERR_INVALID_ARG,
             "expected INVALID_ARG on negative requested_sms");
  onecat_clear_error();

  // 9a. Whole-GPU partition (requested_sms = 0 -> Full Tier non-blocking stream).
  OnecatSmPartition full_part = nullptr;
  CHECK_OK(onecat_sm_partition_create(lane_sess, 0, &full_part));
  OnecatStream full_stream = onecat_sm_partition_stream(full_part);
  CHECK_TRUE(full_stream != nullptr, "whole-GPU partition stream is NULL");

  OnecatSmPartitionInfo full_info{};
  CHECK_OK(onecat_sm_partition_query(full_part, &full_info));
  CHECK_TRUE(full_info.device_id == 0, "full partition device_id mismatch");
  CHECK_TRUE(full_info.requested_sms == 0, "full partition requested_sms != 0");
  CHECK_TRUE(full_info.granted_sms == dev0.sm_count,
             "full partition granted_sms != total_sms");
  CHECK_TRUE(full_info.total_sms == dev0.sm_count,
             "full partition total_sms mismatch");
  CHECK_TRUE(!full_info.green_ctx_active,
             "whole-GPU partition must report green_ctx_active=false");

  constexpr size_t kBufBytes = 2ull * 1024ull * 1024ull;
  void* d_full_a = nullptr;
  void* d_full_b = nullptr;
  CHECK_OK(onecat_vram_alloc(lane_sess, kBufBytes, &d_full_a));
  CHECK_OK(onecat_vram_alloc(lane_sess, kBufBytes, &d_full_b));
  CHECK_OK(onecat_memset_async(d_full_a, 0x5Au, kBufBytes, full_stream));
  CHECK_OK(onecat_memcpy_d2d_async(d_full_b, d_full_a, kBufBytes, full_stream));
  std::vector<uint8_t> h_chk(kBufBytes, 0u);
  CHECK_OK(onecat_memcpy_d2h_async(h_chk.data(), d_full_b, kBufBytes,
                                   full_stream));
  CHECK_OK(onecat_stream_sync(full_stream));
  for (size_t i = 0; i < kBufBytes; i += 4093) {
    CHECK_TRUE(h_chk[i] == 0x5Au, "whole-GPU partition copy mismatch");
  }
  onecat_vram_free(lane_sess, d_full_b);
  onecat_vram_free(lane_sess, d_full_a);
  onecat_sm_partition_destroy(full_part);

  // 9b. Restricted Green Context SM partition + concurrent Main/Lane execution.
  if (supported && dev0.sm_count > min_gran) {
    int32_t req_sms = (dev0.sm_count * 60) / 100;
    req_sms = std::max(min_gran, std::min(req_sms, dev0.sm_count - min_gran));
    OnecatSmPartition restricted_part = nullptr;
    CHECK_OK(onecat_sm_partition_create(lane_sess, req_sms, &restricted_part));
    OnecatStream lane_stream = onecat_sm_partition_stream(restricted_part);
    CHECK_TRUE(lane_stream != nullptr, "restricted partition stream is NULL");

    OnecatSmPartitionInfo r_info{};
    CHECK_OK(onecat_sm_partition_query(restricted_part, &r_info));
    CHECK_TRUE(r_info.green_ctx_active,
               "restricted partition must report green_ctx_active=true");
    CHECK_TRUE(r_info.granted_sms >= req_sms && r_info.granted_sms < dev0.sm_count,
               "restricted partition granted_sms out of expected range");
    CHECK_TRUE(r_info.driver_version >= 12050,
               "expected driver_version >= 12050 for active Green Context");
    std::printf(
        "  [PASS] Green Context SM partition active: req=%d -> granted=%d / "
        "%d SMs (driver=%d)\n",
        r_info.requested_sms, r_info.granted_sms, r_info.total_sms,
        r_info.driver_version);

    void* d_m0 = nullptr;
    void* d_m1 = nullptr;
    void* d_l0 = nullptr;
    void* d_l1 = nullptr;
    CHECK_OK(onecat_vram_alloc(main_sess, kBufBytes, &d_m0));
    CHECK_OK(onecat_vram_alloc(main_sess, kBufBytes, &d_m1));
    CHECK_OK(onecat_vram_alloc(lane_sess, kBufBytes, &d_l0));
    CHECK_OK(onecat_vram_alloc(lane_sess, kBufBytes, &d_l1));

    std::atomic<bool> main_ok{true};
    std::atomic<bool> lane_ok{true};
    OnecatStream main_stream = onecat_session_compute_stream(main_sess);

    std::thread t_main([&]() {
      std::vector<uint8_t> h_out(kBufBytes, 0u);
      for (int it = 0; it < 32; ++it) {
        const uint8_t pat = static_cast<uint8_t>(0xA0u + (it & 0x0Fu));
        if (onecat_memset_async(d_m0, pat, kBufBytes, main_stream) !=
                ONECAT_OK ||
            onecat_memcpy_d2d_async(d_m1, d_m0, kBufBytes, main_stream) !=
                ONECAT_OK) {
          main_ok.store(false);
          return;
        }
      }
      if (onecat_memcpy_d2h_async(h_out.data(), d_m1, kBufBytes, main_stream) !=
              ONECAT_OK ||
          onecat_stream_sync(main_stream) != ONECAT_OK) {
        main_ok.store(false);
        return;
      }
      const uint8_t exp = static_cast<uint8_t>(0xA0u + (31 & 0x0Fu));
      for (size_t i = 0; i < kBufBytes; i += 4093) {
        if (h_out[i] != exp) {
          main_ok.store(false);
          return;
        }
      }
    });

    std::thread t_lane([&]() {
      std::vector<uint8_t> h_out(kBufBytes, 0u);
      for (int it = 0; it < 32; ++it) {
        const uint8_t pat = static_cast<uint8_t>(0x30u + (it & 0x0Fu));
        if (onecat_memset_async(d_l0, pat, kBufBytes, lane_stream) !=
                ONECAT_OK ||
            onecat_memcpy_d2d_async(d_l1, d_l0, kBufBytes, lane_stream) !=
                ONECAT_OK) {
          lane_ok.store(false);
          return;
        }
      }
      if (onecat_memcpy_d2h_async(h_out.data(), d_l1, kBufBytes, lane_stream) !=
              ONECAT_OK ||
          onecat_stream_sync(lane_stream) != ONECAT_OK) {
        lane_ok.store(false);
        return;
      }
      const uint8_t exp = static_cast<uint8_t>(0x30u + (31 & 0x0Fu));
      for (size_t i = 0; i < kBufBytes; i += 4093) {
        if (h_out[i] != exp) {
          lane_ok.store(false);
          return;
        }
      }
    });

    t_main.join();
    t_lane.join();
    CHECK_TRUE(main_ok.load(), "concurrent Main stream work failed");
    CHECK_TRUE(lane_ok.load(), "concurrent Green Context Lane work failed");

    onecat_vram_free(lane_sess, d_l1);
    onecat_vram_free(lane_sess, d_l0);
    onecat_vram_free(main_sess, d_m1);
    onecat_vram_free(main_sess, d_m0);
    onecat_sm_partition_destroy(restricted_part);
  } else if (dev0.sm_count > min_gran) {
    OnecatSmPartition unsup_part = nullptr;
    const OnecatStatus st =
        onecat_sm_partition_create(lane_sess, min_gran, &unsup_part);
    CHECK_TRUE(st == ONECAT_ERR_UNSUPPORTED,
               "expected ONECAT_ERR_UNSUPPORTED when Green Context unavailable");
    CHECK_TRUE(unsup_part == nullptr, "failed create must leave out_part NULL");
    onecat_clear_error();
    std::printf(
        "  [SKIP] Restricted Green Context unsupported on driver=%d "
        "(graceful ONECAT_ERR_UNSUPPORTED verified)\n",
        drv_ver);
  }

  onecat_session_destroy(lane_sess);
  onecat_session_destroy(main_sess);

  // 9c. Concurrent Dual-OnecatComm + Dual-OnecatSession AllReduce (dev_count >= 2).
  if (dev_count >= 2) {
    const int32_t W = std::min<int32_t>(dev_count, 4);
    std::vector<OnecatSession> main_s(static_cast<size_t>(W), nullptr);
    std::vector<OnecatSession> lane_s(static_cast<size_t>(W), nullptr);
    std::vector<OnecatComm> main_c(static_cast<size_t>(W), nullptr);
    std::vector<OnecatComm> lane_c(static_cast<size_t>(W), nullptr);
    std::vector<OnecatSmPartition> lane_p(static_cast<size_t>(W), nullptr);
    std::vector<OnecatSmPartition> main_p(static_cast<size_t>(W), nullptr);
    std::vector<OnecatStream> main_st(static_cast<size_t>(W), nullptr);
    std::vector<OnecatStream> lane_st(static_cast<size_t>(W), nullptr);

    const int32_t lane_req_sms =
        (supported && dev0.sm_count > min_gran)
            ? std::max(min_gran,
                       std::min((dev0.sm_count * 60) / 100,
                                dev0.sm_count - min_gran))
            : 0;

    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_session_create(r, &main_s[static_cast<size_t>(r)]));
      CHECK_OK(onecat_session_create(r, &lane_s[static_cast<size_t>(r)]));
      if (lane_req_sms > 0) {
        CHECK_OK(onecat_sm_partition_create_pair(
            lane_s[static_cast<size_t>(r)], lane_req_sms,
            &lane_p[static_cast<size_t>(r)], &main_p[static_cast<size_t>(r)]));
        OnecatSmPartitionInfo pi{};
        OnecatSmPartitionInfo ri{};
        CHECK_OK(onecat_sm_partition_query(lane_p[static_cast<size_t>(r)], &pi));
        CHECK_OK(onecat_sm_partition_query(main_p[static_cast<size_t>(r)], &ri));
        CHECK_TRUE(pi.green_ctx_active && ri.green_ctx_active,
                   "disjoint pair must activate Green Context on both partitions");
        CHECK_TRUE(pi.granted_sms + ri.granted_sms == pi.total_sms,
                   "disjoint pair SMs must sum to total_sms");
        main_st[static_cast<size_t>(r)] =
            onecat_sm_partition_stream(main_p[static_cast<size_t>(r)]);
      } else {
        CHECK_OK(onecat_sm_partition_create(
            lane_s[static_cast<size_t>(r)], 0,
            &lane_p[static_cast<size_t>(r)]));
        main_st[static_cast<size_t>(r)] =
            onecat_session_comm_stream(main_s[static_cast<size_t>(r)]);
      }
      lane_st[static_cast<size_t>(r)] =
          onecat_sm_partition_stream(lane_p[static_cast<size_t>(r)]);
    }
    CHECK_OK(onecat_comm_create_local_p2p(main_s.data(), W, main_c.data()));
    CHECK_OK(onecat_comm_create_local_p2p(lane_s.data(), W, lane_c.data()));

    // Main group exercises small 1-RTT LL AllReduce (4096 FP16 = 8 KiB) while
    // Lane group simultaneously exercises large RS+AG AllReduce (262144 FP16 = 512 KiB).
    constexpr size_t kMainCount = 4096;
    constexpr size_t kLaneCount = 262144;
    const size_t main_bytes = kMainCount * sizeof(uint16_t);
    const size_t lane_bytes = kLaneCount * sizeof(uint16_t);

    std::vector<void*> d_main_in(static_cast<size_t>(W), nullptr);
    std::vector<void*> d_main_out(static_cast<size_t>(W), nullptr);
    std::vector<void*> d_lane_in(static_cast<size_t>(W), nullptr);
    std::vector<void*> d_lane_out(static_cast<size_t>(W), nullptr);
    std::vector<double> ref_main(kMainCount, 0.0);
    std::vector<double> ref_lane(kLaneCount, 0.0);

    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(main_s[static_cast<size_t>(r)], main_bytes,
                                 &d_main_in[static_cast<size_t>(r)]));
      CHECK_OK(onecat_vram_alloc(main_s[static_cast<size_t>(r)], main_bytes,
                                 &d_main_out[static_cast<size_t>(r)]));
      CHECK_OK(onecat_vram_alloc(lane_s[static_cast<size_t>(r)], lane_bytes,
                                 &d_lane_in[static_cast<size_t>(r)]));
      CHECK_OK(onecat_vram_alloc(lane_s[static_cast<size_t>(r)], lane_bytes,
                                 &d_lane_out[static_cast<size_t>(r)]));

      std::vector<uint16_t> h_m(kMainCount);
      for (size_t i = 0; i < kMainCount; ++i) {
        const uint16_t h =
            float_to_fp16(0.25f * static_cast<float>(r + 1) +
                          0.01f * static_cast<float>(i % 31));
        h_m[i] = h;
        ref_main[i] += static_cast<double>(fp16_to_float(h));
      }
      std::vector<uint16_t> h_l(kLaneCount);
      for (size_t i = 0; i < kLaneCount; ++i) {
        const uint16_t h =
            float_to_fp16(-0.15f * static_cast<float>(r + 1) +
                          0.02f * static_cast<float>(i % 53));
        h_l[i] = h;
        ref_lane[i] += static_cast<double>(fp16_to_float(h));
      }
      CHECK_OK(onecat_memcpy_h2d_async(d_main_in[static_cast<size_t>(r)],
                                       h_m.data(), main_bytes,
                                       main_st[static_cast<size_t>(r)]));
      CHECK_OK(onecat_memcpy_h2d_async(d_lane_in[static_cast<size_t>(r)],
                                       h_l.data(), lane_bytes,
                                       lane_st[static_cast<size_t>(r)]));
    }
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_stream_sync(main_st[static_cast<size_t>(r)]));
      CHECK_OK(onecat_stream_sync(lane_st[static_cast<size_t>(r)]));
    }

    constexpr int kDualIters = 24;
    std::atomic<bool> dual_ok{true};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(2 * W));
    for (int32_t r = 0; r < W; ++r) {
      threads.emplace_back([&, r]() {
        for (int it = 0; it < kDualIters; ++it) {
          if (onecat_comm_all_reduce(
                  main_c[static_cast<size_t>(r)],
                  d_main_in[static_cast<size_t>(r)],
                  d_main_out[static_cast<size_t>(r)], kMainCount,
                  ONECAT_DTYPE_FP16,
                  main_st[static_cast<size_t>(r)]) != ONECAT_OK) {
            dual_ok.store(false);
            return;
          }
        }
        if (onecat_stream_sync(main_st[static_cast<size_t>(r)]) != ONECAT_OK) {
          dual_ok.store(false);
        }
      });
      threads.emplace_back([&, r]() {
        for (int it = 0; it < kDualIters; ++it) {
          if (onecat_comm_all_reduce(
                  lane_c[static_cast<size_t>(r)],
                  d_lane_in[static_cast<size_t>(r)],
                  d_lane_out[static_cast<size_t>(r)], kLaneCount,
                  ONECAT_DTYPE_FP16,
                  lane_st[static_cast<size_t>(r)]) != ONECAT_OK) {
            dual_ok.store(false);
            return;
          }
        }
        if (onecat_stream_sync(lane_st[static_cast<size_t>(r)]) != ONECAT_OK) {
          dual_ok.store(false);
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    CHECK_TRUE(dual_ok.load(),
               "concurrent Dual-OnecatComm AllReduce failed or deadlocked");

    std::vector<uint16_t> h_main_out(kMainCount);
    std::vector<uint16_t> h_lane_out(kLaneCount);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_memcpy_d2h_async(h_main_out.data(),
                                       d_main_out[static_cast<size_t>(r)],
                                       main_bytes,
                                       main_st[static_cast<size_t>(r)]));
      CHECK_OK(onecat_stream_sync(main_st[static_cast<size_t>(r)]));
      for (size_t i = 0; i < kMainCount; i += 17) {
        const double got = static_cast<double>(fp16_to_float(h_main_out[i]));
        const double exp = static_cast<double>(
            fp16_to_float(float_to_fp16(static_cast<float>(ref_main[i]))));
        CHECK_TRUE(std::fabs(got - exp) <= 2e-3,
                   "dual-comm Main AllReduce output mismatch");
      }

      CHECK_OK(onecat_memcpy_d2h_async(h_lane_out.data(),
                                       d_lane_out[static_cast<size_t>(r)],
                                       lane_bytes,
                                       lane_st[static_cast<size_t>(r)]));
      CHECK_OK(onecat_stream_sync(lane_st[static_cast<size_t>(r)]));
      for (size_t i = 0; i < kLaneCount; i += 257) {
        const double got = static_cast<double>(fp16_to_float(h_lane_out[i]));
        const double exp = static_cast<double>(
            fp16_to_float(float_to_fp16(static_cast<float>(ref_lane[i]))));
        CHECK_TRUE(std::fabs(got - exp) <= 2e-3,
                   "dual-comm Lane AllReduce output mismatch");
      }

      onecat_vram_free(lane_s[static_cast<size_t>(r)],
                       d_lane_out[static_cast<size_t>(r)]);
      onecat_vram_free(lane_s[static_cast<size_t>(r)],
                       d_lane_in[static_cast<size_t>(r)]);
    }

    // Also verify cross-stream CUDA Graph replay (captured on primary compute stream,
    // replayed on 32-SM complementary Green Context) concurrently with 1024-tok H=5120
    // fused prefill RS+Norm+AG on the 48-SM Prefill Lane Green Context!
    if (W == 4 && lane_req_sms > 0) {
      constexpr int32_t kPfToks = 1024;
      constexpr int32_t kHidden = 5120;
      const size_t pf_bytes = static_cast<size_t>(kPfToks) * kHidden * sizeof(uint16_t);
      const size_t w_bytes = static_cast<size_t>(kHidden) * sizeof(uint16_t);
      std::vector<void*> d_pf_h(4, nullptr), d_pf_r(4, nullptr), d_pf_w(4, nullptr);
      std::vector<OnecatGraphCache> gcache(4, nullptr);
      for (int32_t r = 0; r < 4; ++r) {
        CHECK_OK(onecat_vram_alloc(lane_s[r], pf_bytes, &d_pf_h[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], pf_bytes, &d_pf_r[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], w_bytes, &d_pf_w[r]));
        CHECK_OK(onecat_memset_async(d_pf_h[r], 0, pf_bytes, lane_st[r]));
        CHECK_OK(onecat_memset_async(d_pf_r[r], 0, pf_bytes, lane_st[r]));
        CHECK_OK(onecat_memset_async(d_pf_w[r], 0, w_bytes, lane_st[r]));
        CHECK_OK(onecat_stream_sync(lane_st[r]));
        CHECK_OK(onecat_graph_cache_create(main_s[r], &gcache[r]));
        // Capture Main AllReduce graph on primary stream
        OnecatStream prim = onecat_session_compute_stream(main_s[r]);
        CHECK_OK(onecat_graph_begin_capture(gcache[r], prim));
        CHECK_OK(onecat_comm_all_reduce(main_c[r], d_main_in[r], d_main_out[r],
                                        kMainCount, ONECAT_DTYPE_FP16, prim));
        CHECK_OK(onecat_graph_end_capture(gcache[r], 1u, prim));
      }
      constexpr int kStress = 64;
      std::atomic<bool> stress_ok{true};
      std::vector<std::thread> sth;
      for (int32_t r = 0; r < 4; ++r) {
        sth.emplace_back([&, r]() {
          for (int it = 0; it < kStress; ++it) {
            if (onecat_graph_launch(gcache[r], 1u, main_st[r]) != ONECAT_OK) {
              stress_ok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(main_st[r]) != ONECAT_OK) stress_ok.store(false);
        });
        sth.emplace_back([&, r]() {
          OnecatCommRmsNormDesc d{};
          d.hidden_inout = d_pf_h[r];
          d.residual_inout = d_pf_r[r];
          d.norm_weight = d_pf_w[r];
          d.num_tokens = kPfToks;
          d.hidden_size = kHidden;
          d.eps = 1e-6f;
          d.gemma_style = true;
          for (int it = 0; it < kStress; ++it) {
            if (onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
                    lane_c[r], &d, lane_st[r]) != ONECAT_OK) {
              stress_ok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(lane_st[r]) != ONECAT_OK) stress_ok.store(false);
        });
      }
      for (auto& t : sth) t.join();
      CHECK_TRUE(stress_ok.load(),
                 "disjoint Green Context Graph-replay + 1024-tok prefill AR stress failed");
      for (int32_t r = 0; r < 4; ++r) {
        onecat_graph_cache_destroy(gcache[r]);
        onecat_vram_free(lane_s[r], d_pf_w[r]);
        onecat_vram_free(lane_s[r], d_pf_r[r]);
        onecat_vram_free(lane_s[r], d_pf_h[r]);
      }
      std::printf(
          "  [PASS] Disjoint 48/32 SM Pair: 64x Concurrent Graph-Replay + "
          "1024-tok H=5120 Prefill AR (W=4)\n");

      // RSI-0001 / RSI-0002 regression: concurrent dual-Session cuBLASLt FP16
      // GEMMs (per-Session handles + private 32 MiB workspaces, zero shared
      // Split-K barrier collision) + dual-HcPeerPool SP-HC collectives on
      // disjoint 48/32 SM Green Context partitions across all 4 GPUs!
      constexpr int32_t kGmM = 1024;
      constexpr int32_t kGmN = 4096;
      constexpr int32_t kGmK = 2048;
      const size_t gm_a_bytes = static_cast<size_t>(kGmM) * kGmK * sizeof(uint16_t);
      const size_t gm_b_bytes = static_cast<size_t>(kGmN) * kGmK * sizeof(uint16_t);
      const size_t gm_c_bytes = static_cast<size_t>(kGmM) * kGmN * sizeof(uint16_t);
      std::vector<void*> dm_a(4, nullptr), dm_b(4, nullptr), dm_c(4, nullptr);
      std::vector<void*> dl_a(4, nullptr), dl_b(4, nullptr), dl_c(4, nullptr);
      std::vector<OnecatHcPeerPool> main_hc(4, nullptr), lane_hc(4, nullptr);
      for (int32_t r = 0; r < 4; ++r) {
        CHECK_OK(onecat_vram_alloc(main_s[r], gm_a_bytes, &dm_a[r]));
        CHECK_OK(onecat_vram_alloc(main_s[r], gm_b_bytes, &dm_b[r]));
        CHECK_OK(onecat_vram_alloc(main_s[r], gm_c_bytes, &dm_c[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], gm_a_bytes, &dl_a[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], gm_b_bytes, &dl_b[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], gm_c_bytes, &dl_c[r]));
        CHECK_OK(onecat_memset_async(dm_a[r], 0, gm_a_bytes, main_st[r]));
        CHECK_OK(onecat_memset_async(dm_b[r], 0, gm_b_bytes, main_st[r]));
        CHECK_OK(onecat_memset_async(dl_a[r], 0, gm_a_bytes, lane_st[r]));
        CHECK_OK(onecat_memset_async(dl_b[r], 0, gm_b_bytes, lane_st[r]));
        CHECK_OK(onecat_stream_sync(main_st[r]));
        CHECK_OK(onecat_stream_sync(lane_st[r]));
      }
      // Eagerly create BOTH main_hc and lane_hc in lockstep before concurrent run
      // on full-mesh NVLink; on PCIe/host-mapped comm verify it cleanly returns
      // ONECAT_ERR_UNSUPPORTED so remote VRAM BAR writes are never attempted.
      if (onecat_comm_has_nvlink_p2p(main_c[0])) {
        std::atomic<bool> hc_init_ok{true};
        {
          std::vector<std::thread> ith;
          for (int32_t r = 0; r < 4; ++r) {
            ith.emplace_back([&, r]() {
              if (onecat_hc_prefill_peer_create(
                      main_s[r], main_c[r], 1024, 2048,
                      onecat_session_compute_stream(main_s[r]),
                      &main_hc[r]) != ONECAT_OK) {
                hc_init_ok.store(false);
              }
            });
          }
          for (auto& t : ith) t.join();
        }
        {
          std::vector<std::thread> ith;
          for (int32_t r = 0; r < 4; ++r) {
            ith.emplace_back([&, r]() {
              if (onecat_hc_prefill_peer_create(
                      lane_s[r], lane_c[r], 1024, 2048,
                      onecat_session_compute_stream(lane_s[r]),
                      &lane_hc[r]) != ONECAT_OK) {
                hc_init_ok.store(false);
              }
            });
          }
          for (auto& t : ith) t.join();
        }
        CHECK_TRUE(hc_init_ok.load(), "eager dual HcPeerPool creation failed");
      } else {
        CHECK_TRUE(onecat_hc_prefill_peer_create(
                       main_s[0], main_c[0], 1024, 2048,
                       onecat_session_compute_stream(main_s[0]),
                       &main_hc[0]) == ONECAT_ERR_UNSUPPORTED,
                   "HcPeerPool must return UNSUPPORTED without full-mesh NVLink");
      }

      std::atomic<bool> dual_gemm_ok{true};
      std::vector<std::thread> gth;
      for (int32_t r = 0; r < 4; ++r) {
        gth.emplace_back([&, r]() {
          OnecatGemmFp16Desc gd{};
          gd.a = dm_a[r];
          gd.b = dm_b[r];
          gd.c = dm_c[r];
          gd.m = kGmM;
          gd.n = kGmN;
          gd.k = kGmK;
          gd.alpha = 1.0f;
          gd.beta = 0.0f;
          gd.accumulate_fp32 = true;
          for (int it = 0; it < 24; ++it) {
            if (onecat_gemm_fp16(main_s[r], &gd, main_st[r]) != ONECAT_OK) {
              dual_gemm_ok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(main_st[r]) != ONECAT_OK) dual_gemm_ok.store(false);
        });
        gth.emplace_back([&, r]() {
          OnecatGemmFp16Desc gd{};
          gd.a = dl_a[r];
          gd.b = dl_b[r];
          gd.c = dl_c[r];
          gd.m = kGmM;
          gd.n = kGmN;
          gd.k = kGmK;
          gd.alpha = 1.0f;
          gd.beta = 0.0f;
          gd.accumulate_fp32 = true;
          for (int it = 0; it < 24; ++it) {
            if (onecat_gemm_fp16(lane_s[r], &gd, lane_st[r]) != ONECAT_OK) {
              dual_gemm_ok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(lane_st[r]) != ONECAT_OK) dual_gemm_ok.store(false);
        });
      }
      for (auto& t : gth) t.join();
      CHECK_TRUE(dual_gemm_ok.load(),
                 "concurrent dual-Session cuBLASLt FP16 GEMM deadlocked or failed");
      for (int32_t r = 0; r < 4; ++r) {
        onecat_hc_prefill_peer_destroy(lane_hc[r]);
        onecat_hc_prefill_peer_destroy(main_hc[r]);
        onecat_vram_free(lane_s[r], dl_c[r]);
        onecat_vram_free(lane_s[r], dl_b[r]);
        onecat_vram_free(lane_s[r], dl_a[r]);
        onecat_vram_free(main_s[r], dm_c[r]);
        onecat_vram_free(main_s[r], dm_b[r]);
        onecat_vram_free(main_s[r], dm_a[r]);
      }
      std::printf(
          "  [PASS] RSI-0001/0002 Guard: Concurrent Dual-Session cuBLASLt + "
          "Dual HcPeerPool on 48/32 SM Pair (W=4)\n");

      // Regression guard for 16-SM Restricted Green Contexts (Qwen4 TP4 16/64):
      // 64-tok H=5120 1-stage sentinel-push AR+RMSNorm (+K16 twin, 64 > 16 CTAs)
      // and 2 MiB DCP pair_exchange must stay deadlock-free and bit-exact!
      constexpr int32_t kPushToks = 64;
      constexpr int32_t kPushH = 5120;
      const size_t push_bytes = static_cast<size_t>(kPushToks) * kPushH * sizeof(uint16_t);
      const size_t push_w_bytes = static_cast<size_t>(kPushH) * sizeof(uint16_t);
      const size_t pair_bytes = 2u * 1024u * 1024u;
      std::vector<OnecatSmPartition> p16(4, nullptr);
      std::vector<OnecatStream> st16(4, nullptr);
      std::vector<void*> d_ph(4, nullptr), d_pr(4, nullptr), d_pw(4, nullptr),
          d_pk16(4, nullptr), d_ps(4, nullptr), d_pd(4, nullptr);
      std::vector<uint16_t> h_w(kPushH, float_to_fp16(1.0f));
      std::vector<uint16_t> h_in(static_cast<size_t>(kPushToks) * kPushH);
      for (int32_t r = 0; r < 4; ++r) {
        CHECK_OK(onecat_sm_partition_create(lane_s[r], 16, &p16[r]));
        st16[r] = onecat_sm_partition_stream(p16[r]);
        CHECK_OK(onecat_vram_alloc(lane_s[r], push_bytes, &d_ph[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], push_bytes, &d_pr[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], push_w_bytes, &d_pw[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], push_bytes, &d_pk16[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], pair_bytes, &d_ps[r]));
        CHECK_OK(onecat_vram_alloc(lane_s[r], pair_bytes, &d_pd[r]));
        for (int32_t t = 0; t < kPushToks; ++t) {
          const float base = 0.25f * static_cast<float>(r + 1) +
                             0.125f * static_cast<float>((t % 5) + 1);
          for (int32_t c = 0; c < kPushH; ++c) {
            h_in[static_cast<size_t>(t) * kPushH + c] =
                float_to_fp16((c & 1) ? -base : base);
          }
        }
        CHECK_OK(onecat_memcpy_h2d_async(d_ph[r], h_in.data(), push_bytes, st16[r]));
        CHECK_OK(onecat_memset_async(d_pr[r], 0, push_bytes, st16[r]));
        CHECK_OK(onecat_memcpy_h2d_async(d_pw[r], h_w.data(), push_w_bytes, st16[r]));
        CHECK_OK(onecat_memset_async(d_ps[r], r + 1, pair_bytes, st16[r]));
        CHECK_OK(onecat_stream_sync(st16[r]));
      }
      std::atomic<bool> ok16{true};
      std::vector<std::thread> th16;
      for (int32_t r = 0; r < 4; ++r) {
        th16.emplace_back([&, r]() {
          OnecatCommRmsNormDesc pd{};
          pd.hidden_inout = d_ph[r];
          pd.residual_inout = d_pr[r];
          pd.norm_weight = d_pw[r];
          pd.k16_output = d_pk16[r];
          pd.num_tokens = kPushToks;
          pd.hidden_size = kPushH;
          pd.eps = 1e-6f;
          pd.gemma_style = false;
          pd.recv_only = false;
          for (int it = 0; it < 4; ++it) {
            if (onecat_comm_1stage_push_rms_norm_fp16(lane_c[r], &pd, st16[r]) !=
                ONECAT_OK) {
              ok16.store(false);
              return;
            }
            if (onecat_comm_pair_exchange(lane_c[r], d_ps[r], d_pd[r], nullptr,
                                          pair_bytes, r ^ 1, st16[r]) !=
                ONECAT_OK) {
              ok16.store(false);
              return;
            }
          }
          if (onecat_stream_sync(st16[r]) != ONECAT_OK) ok16.store(false);
        });
      }
      for (auto& t : th16) t.join();
      CHECK_TRUE(ok16.load(),
                 "16-SM Green Context 64-tok push_rms_norm + 2 MiB pair_exchange failed");
      // Verify K16 twin matches normed hidden_inout on every token (0..63), including >16!
      std::vector<uint16_t> h_out(static_cast<size_t>(kPushToks) * kPushH);
      std::vector<uint16_t> h_k16(static_cast<size_t>(kPushToks) * kPushH);
      CHECK_OK(onecat_memcpy_d2h_async(h_out.data(), d_ph[0], push_bytes, st16[0]));
      CHECK_OK(onecat_memcpy_d2h_async(h_k16.data(), d_pk16[0], push_bytes, st16[0]));
      CHECK_OK(onecat_stream_sync(st16[0]));
      for (int32_t t = 0; t < kPushToks; ++t) {
        for (int32_t c = 0; c < kPushH; c += 257) {
          const size_t k16_pos =
              (static_cast<size_t>(c >> 4) * kPushToks + static_cast<size_t>(t)) * 16u +
              static_cast<size_t>(c & 15);
          CHECK_TRUE(h_k16[k16_pos] == h_out[static_cast<size_t>(t) * kPushH + c],
                     "16-SM 64-tok push_rms_norm K16 twin mismatch");
          const float v = std::fabs(fp16_to_float(h_out[static_cast<size_t>(t) * kPushH + c]));
          CHECK_TRUE(std::fabs(v - 1.0f) <= 2e-2f,
                     "16-SM 64-tok push_rms_norm unit-RMS magnitude mismatch");
        }
      }
      for (int32_t r = 0; r < 4; ++r) {
        onecat_vram_free(lane_s[r], d_pd[r]);
        onecat_vram_free(lane_s[r], d_ps[r]);
        onecat_vram_free(lane_s[r], d_pk16[r]);
        onecat_vram_free(lane_s[r], d_pw[r]);
        onecat_vram_free(lane_s[r], d_pr[r]);
        onecat_vram_free(lane_s[r], d_ph[r]);
        onecat_sm_partition_destroy(p16[r]);
      }
      std::printf(
          "  [PASS] 16-SM Restricted Partition: 64-tok H=5120 Push+RMSNorm+K16 "
          "& 2 MiB PairExchange (W=4)\n");
    }

    for (int32_t r = 0; r < W; ++r) {
      onecat_vram_free(main_s[static_cast<size_t>(r)],
                       d_main_out[static_cast<size_t>(r)]);
      onecat_vram_free(main_s[static_cast<size_t>(r)],
                       d_main_in[static_cast<size_t>(r)]);
      if (main_p[static_cast<size_t>(r)]) {
        onecat_sm_partition_destroy(main_p[static_cast<size_t>(r)]);
      }
      onecat_sm_partition_destroy(lane_p[static_cast<size_t>(r)]);
      onecat_comm_destroy(lane_c[static_cast<size_t>(r)]);
      onecat_comm_destroy(main_c[static_cast<size_t>(r)]);
      onecat_session_destroy(lane_s[static_cast<size_t>(r)]);
      onecat_session_destroy(main_s[static_cast<size_t>(r)]);
    }
    std::printf(
        "  [PASS] Concurrent Dual-OnecatComm AllReduce (W=%d, %d iters x 2 "
        "groups, lane_req_sms=%d)\n",
        W, kDualIters, lane_req_sms);
  }

  std::printf("[PASS] test_sm_partition_and_dual_comm\n");
  return true;
}

// ---- Test 10: Mini-PD v2 Dual-Pair Green Contexts + Single-Graph Cross-Partition Replay ----
// Proves on real SM70 silicon (Zero-Degradation Contract):
//   1. Creating TWO complementary Green Context pairs simultaneously on the same
//      GPU (Profile A = 56P/24D, Profile B = 24P/56D) succeeds with exact SM grants.
//   2. ONE single OnecatGraphCache bucket captured once on `primary` (80 SMs)
//      containing FP16 GEMM + 1-RTT LL AllReduce (80 CTAs @ 4/SM = 20 SM floor)
//      replays bit-exact with zero re-capture across primary (80), Profile A (24),
//      and Profile B (56) while the complementary Prefill Lane runs concurrent GEMM!
bool test_multi_pair_green_ctx_graph_replay(int32_t dev_count) {
  if (dev_count < 4) {
    std::printf("[SKIP] test_multi_pair_green_ctx_graph_replay (need 4 GPUs)\n");
    return true;
  }
  bool green_ok = false;
  int32_t drv_ver = 0, min_gran = 0;
  CHECK_OK(onecat_sm_partition_supported(0, &drv_ver, &min_gran, &green_ok));
  if (!green_ok) {
    std::printf("[SKIP] test_multi_pair_green_ctx_graph_replay (no Green Ctx)\n");
    return true;
  }
  OnecatDeviceInfo info0{};
  CHECK_OK(onecat_device_query(0, &info0));
  if (info0.sm_count < 64) {
    std::printf("[SKIP] test_multi_pair_green_ctx_graph_replay (sm_count=%d < 64)\n",
                info0.sm_count);
    return true;
  }

  constexpr int32_t W = 4;
  const int32_t prof_a_lane = (info0.sm_count >= 80) ? 56 : (info0.sm_count - 24);
  const int32_t prof_b_lane = 24;
  std::vector<OnecatSession> main_s(W, nullptr), lane_s(W, nullptr);
  std::vector<OnecatComm> main_c(W, nullptr);
  std::vector<OnecatSmPartition> lane_a(W, nullptr), main_a(W, nullptr);
  std::vector<OnecatSmPartition> lane_b(W, nullptr), main_b(W, nullptr);
  std::vector<OnecatGraphCache> gcache(W, nullptr);
  std::vector<void*> dm_a(W, nullptr), dm_b(W, nullptr), dm_c(W, nullptr), dm_ar(W, nullptr);
  std::vector<void*> dl_a(W, nullptr), dl_b(W, nullptr), dl_c(W, nullptr);

  constexpr int32_t kM = 16, kN = 1024, kK = 1024;
  constexpr int32_t kLM = 256, kLN = 1024, kLK = 1024;
  const size_t ma_bytes = static_cast<size_t>(kM) * kK * sizeof(uint16_t);
  const size_t mb_bytes = static_cast<size_t>(kN) * kK * sizeof(uint16_t);
  const size_t mc_bytes = static_cast<size_t>(kM) * kN * sizeof(uint16_t);
  const size_t la_bytes = static_cast<size_t>(kLM) * kLK * sizeof(uint16_t);
  const size_t lb_bytes = static_cast<size_t>(kLN) * kLK * sizeof(uint16_t);
  const size_t lc_bytes = static_cast<size_t>(kLM) * kLN * sizeof(uint16_t);

  for (int32_t r = 0; r < W; ++r) {
    CHECK_OK(onecat_session_create(r, &main_s[r]));
    CHECK_OK(onecat_session_create(r, &lane_s[r]));
    CHECK_OK(onecat_sm_partition_create_pair(lane_s[r], prof_a_lane, &lane_a[r], &main_a[r]));
    CHECK_OK(onecat_sm_partition_create_pair(lane_s[r], prof_b_lane, &lane_b[r], &main_b[r]));
    OnecatSmPartitionInfo ia_l{}, ia_m{}, ib_l{}, ib_m{};
    CHECK_OK(onecat_sm_partition_query(lane_a[r], &ia_l));
    CHECK_OK(onecat_sm_partition_query(main_a[r], &ia_m));
    CHECK_OK(onecat_sm_partition_query(lane_b[r], &ib_l));
    CHECK_OK(onecat_sm_partition_query(main_b[r], &ib_m));
    CHECK_TRUE(ia_l.green_ctx_active && ia_m.green_ctx_active &&
                   ib_l.green_ctx_active && ib_m.green_ctx_active,
               "dual-pair Green Contexts must all be active");
    CHECK_TRUE(ia_l.granted_sms + ia_m.granted_sms == info0.sm_count,
               "Profile A disjoint SM sum mismatch");
    CHECK_TRUE(ib_l.granted_sms + ib_m.granted_sms == info0.sm_count,
               "Profile B disjoint SM sum mismatch");
    CHECK_OK(onecat_graph_cache_create(main_s[r], &gcache[r]));
    CHECK_OK(onecat_vram_alloc(main_s[r], ma_bytes, &dm_a[r]));
    CHECK_OK(onecat_vram_alloc(main_s[r], mb_bytes, &dm_b[r]));
    CHECK_OK(onecat_vram_alloc(main_s[r], mc_bytes, &dm_c[r]));
    CHECK_OK(onecat_vram_alloc(main_s[r], mc_bytes, &dm_ar[r]));
    CHECK_OK(onecat_vram_alloc(lane_s[r], la_bytes, &dl_a[r]));
    CHECK_OK(onecat_vram_alloc(lane_s[r], lb_bytes, &dl_b[r]));
    CHECK_OK(onecat_vram_alloc(lane_s[r], lc_bytes, &dl_c[r]));
  }
  CHECK_OK(onecat_comm_create_local_p2p(main_s.data(), W, main_c.data()));

  // Initialize deterministic FP16 inputs per rank.
  std::vector<uint16_t> h_ma(kM * kK), h_mb(kN * kK, float_to_fp16(0.03125f));
  std::vector<uint16_t> h_la(kLM * kLK, float_to_fp16(0.0625f));
  for (int32_t r = 0; r < W; ++r) {
    const uint16_t val = float_to_fp16(0.125f * static_cast<float>(r + 1));
    std::fill(h_ma.begin(), h_ma.end(), val);
    OnecatStream st = onecat_session_compute_stream(main_s[r]);
    CHECK_OK(onecat_memcpy_h2d_async(dm_a[r], h_ma.data(), ma_bytes, st));
    CHECK_OK(onecat_memcpy_h2d_async(dm_b[r], h_mb.data(), mb_bytes, st));
    CHECK_OK(onecat_memset_async(dm_c[r], 0, mc_bytes, st));
    CHECK_OK(onecat_memset_async(dm_ar[r], 0, mc_bytes, st));
    CHECK_OK(onecat_stream_sync(st));
    OnecatStream lst = onecat_session_compute_stream(lane_s[r]);
    CHECK_OK(onecat_memcpy_h2d_async(dl_a[r], h_la.data(), la_bytes, lst));
    CHECK_OK(onecat_memcpy_h2d_async(dl_b[r], h_mb.data(), lb_bytes, lst));
    CHECK_OK(onecat_memset_async(dl_c[r], 0, lc_bytes, lst));
    CHECK_OK(onecat_stream_sync(lst));
  }

  // Warmup + capture ONE single Graph bucket (key=0x42) on primary_stream (80 SMs).
  constexpr uint64_t kBucket = 0x42ull;
  auto run_body = [&](int32_t r, OnecatStream st) -> OnecatStatus {
    OnecatGemmFp16Desc gd{};
    gd.a = dm_a[r];
    gd.b = dm_b[r];
    gd.c = dm_c[r];
    gd.m = kM;
    gd.n = kN;
    gd.k = kK;
    gd.alpha = 1.0f;
    gd.beta = 0.0f;
    gd.accumulate_fp32 = true;
    OnecatStatus s = onecat_gemm_fp16(main_s[r], &gd, st);
    if (s != ONECAT_OK) return s;
    return onecat_comm_all_reduce(main_c[r], dm_c[r], dm_ar[r],
                                  static_cast<size_t>(kM) * kN,
                                  ONECAT_DTYPE_FP16, st);
  };

  std::atomic<bool> cap_ok{true};
  {
    std::vector<std::thread> th;
    for (int32_t r = 0; r < W; ++r) {
      th.emplace_back([&, r]() {
        OnecatStream st = onecat_session_compute_stream(main_s[r]);
        if (run_body(r, st) != ONECAT_OK || onecat_stream_sync(st) != ONECAT_OK) {
          cap_ok.store(false);
          return;
        }
        if (onecat_graph_begin_capture(gcache[r], st) != ONECAT_OK ||
            run_body(r, st) != ONECAT_OK ||
            onecat_graph_end_capture(gcache[r], kBucket, st) != ONECAT_OK) {
          cap_ok.store(false);
        }
      });
    }
    for (auto& t : th) t.join();
  }
  CHECK_TRUE(cap_ok.load(), "failed to capture single 4-GPU GEMM+LL_AR graph");

  // Replay the EXACT SAME graph bucket on: (0) primary 80 SM, (1) Profile A 24D + 56P, (2) Profile B 56D + 24P.
  std::vector<uint16_t> ref_out(kM * kN), cur_out(kM * kN);
  for (int mode = 0; mode < 3; ++mode) {
    std::atomic<bool> mode_ok{true};
    std::vector<std::thread> th;
    for (int32_t r = 0; r < W; ++r) {
      OnecatStream dst =
          (mode == 0) ? onecat_session_compute_stream(main_s[r])
                      : onecat_sm_partition_stream(mode == 1 ? main_a[r] : main_b[r]);
      th.emplace_back([&, r, dst]() {
        for (int it = 0; it < 16; ++it) {
          if (onecat_graph_launch(gcache[r], kBucket, dst) != ONECAT_OK) {
            mode_ok.store(false);
            return;
          }
        }
        if (onecat_stream_sync(dst) != ONECAT_OK) mode_ok.store(false);
      });
      if (mode > 0) {
        OnecatStream lst =
            onecat_sm_partition_stream(mode == 1 ? lane_a[r] : lane_b[r]);
        th.emplace_back([&, r, lst]() {
          OnecatGemmFp16Desc gd{};
          gd.a = dl_a[r];
          gd.b = dl_b[r];
          gd.c = dl_c[r];
          gd.m = kLM;
          gd.n = kLN;
          gd.k = kLK;
          gd.alpha = 1.0f;
          gd.beta = 0.0f;
          gd.accumulate_fp32 = true;
          for (int it = 0; it < 16; ++it) {
            if (onecat_gemm_fp16(lane_s[r], &gd, lst) != ONECAT_OK) {
              mode_ok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(lst) != ONECAT_OK) mode_ok.store(false);
        });
      }
    }
    for (auto& t : th) t.join();
    CHECK_TRUE(mode_ok.load(),
               "single-graph cross-partition replay failed or deadlocked");
    OnecatStream s0 =
        (mode == 0) ? onecat_session_compute_stream(main_s[0])
                    : onecat_sm_partition_stream(mode == 1 ? main_a[0] : main_b[0]);
    CHECK_OK(onecat_memcpy_d2h_async(
        mode == 0 ? ref_out.data() : cur_out.data(), dm_ar[0], mc_bytes, s0));
    CHECK_OK(onecat_stream_sync(s0));
    if (mode > 0) {
      CHECK_TRUE(std::memcmp(ref_out.data(), cur_out.data(), mc_bytes) == 0,
                 "single-graph replay across Green Context profiles not bit-exact!");
    }
  }

  for (int32_t r = 0; r < W; ++r) {
    onecat_vram_free(lane_s[r], dl_c[r]);
    onecat_vram_free(lane_s[r], dl_b[r]);
    onecat_vram_free(lane_s[r], dl_a[r]);
    onecat_vram_free(main_s[r], dm_ar[r]);
    onecat_vram_free(main_s[r], dm_c[r]);
    onecat_vram_free(main_s[r], dm_b[r]);
    onecat_vram_free(main_s[r], dm_a[r]);
    onecat_graph_cache_destroy(gcache[r]);
    onecat_comm_destroy(main_c[r]);
    onecat_sm_partition_destroy(main_b[r]);
    onecat_sm_partition_destroy(lane_b[r]);
    onecat_sm_partition_destroy(main_a[r]);
    onecat_sm_partition_destroy(lane_a[r]);
    onecat_session_destroy(lane_s[r]);
    onecat_session_destroy(main_s[r]);
  }
  std::printf(
      "[PASS] test_multi_pair_green_ctx_graph_replay (80D -> 24D/56P -> 56D/24P "
      "single-graph bit-exact + concurrent 4-GPU LL_AR)\n");
  return true;
}

bool test_unified_comm_hal_4modes(int32_t dev_count) {
  if (dev_count < 2) {
    std::printf(
        "[SKIP] test_unified_comm_hal_4modes: requires >= 2 GPUs (found %d)\n",
        dev_count);
    return true;
  }
  const int32_t W = (dev_count >= 4) ? 4 : 2;

  // 1. Verify extended OnecatDeviceInfo topology probes.
  for (int32_t r = 0; r < W; ++r) {
    OnecatDeviceInfo info{};
    CHECK_OK(onecat_device_query(r, &info));
    CHECK_TRUE(info.can_map_host_memory == 0 || info.can_map_host_memory == 1,
               "can_map_host_memory must be boolean 0/1");
    if (info.nvlink_peers_mask != 0u) {
      CHECK_TRUE((info.p2p_peers_mask & info.nvlink_peers_mask) ==
                     info.nvlink_peers_mask,
                 "NVLink peers must be a subset of P2P peers");
    }
  }

  std::vector<OnecatSession> sessions(W, nullptr);
  std::vector<OnecatStream> streams(W, nullptr);
  for (int32_t r = 0; r < W; ++r) {
    CHECK_OK(onecat_session_create(r, &sessions[r]));
    streams[r] = onecat_session_compute_stream(sessions[r]);
  }

  auto verify_mode = [&](OnecatCommMode mode, const char* label,
                         bool allow_unavailable) -> bool {
    std::vector<OnecatComm> comms(W, nullptr);
    OnecatStatus st = onecat_comm_create_local(sessions.data(), W, mode,
                                               comms.data());
    if (st != ONECAT_OK) {
      if (allow_unavailable) {
        std::printf("  [SKIP] Comm HAL mode=%s unavailable on host: %s\n",
                    label, onecat_last_error());
        return true;
      }
      std::fprintf(stderr, "[FAIL] onecat_comm_create_local(%s) failed: %s\n",
                   label, onecat_last_error());
      ++g_failures;
      return false;
    }

    // Validate capabilities metadata on rank 0.
    OnecatCommCaps caps{};
    CHECK_OK(onecat_comm_get_caps(comms[0], &caps));
    CHECK_TRUE(caps.world_size == W && caps.rank == 0,
               "caps world_size/rank mismatch");
    if (mode == ONECAT_COMM_MODE_NVLINK_P2P) {
      CHECK_TRUE(caps.active_mode == ONECAT_COMM_MODE_NVLINK_P2P,
                 "expected active_mode=NVLINK_P2P");
      CHECK_TRUE(onecat_comm_has_nvlink_p2p(comms[0]),
                 "NVLINK_P2P must report has_nvlink_p2p=true");
      CHECK_TRUE((caps.flags & ONECAT_COMM_CAP_P2P_LL) != 0u,
                 "NVLINK_P2P must expose CAP_P2P_LL");
    } else if (mode == ONECAT_COMM_MODE_PCIE_P2P) {
      CHECK_TRUE(caps.active_mode == ONECAT_COMM_MODE_PCIE_P2P,
                 "expected active_mode=PCIE_P2P");
      CHECK_TRUE(!onecat_comm_has_nvlink_p2p(comms[0]),
                 "PCIE_P2P must truthfully report has_nvlink_p2p=false");
      CHECK_TRUE((caps.flags & ONECAT_COMM_CAP_P2P_LL) != 0u &&
                     (caps.flags & ONECAT_COMM_CAP_PAIRWISE_LARGE) != 0u,
                 "PCIE_P2P must expose CAP_P2P_LL and CAP_PAIRWISE_LARGE");
    } else if (mode == ONECAT_COMM_MODE_HOST_MAPPED) {
      CHECK_TRUE(caps.active_mode == ONECAT_COMM_MODE_HOST_MAPPED,
                 "expected active_mode=HOST_MAPPED");
      CHECK_TRUE(!onecat_comm_has_nvlink_p2p(comms[0]),
                 "HOST_MAPPED must report has_nvlink_p2p=false");
      CHECK_TRUE((caps.flags & ONECAT_COMM_CAP_HOST_MAPPED) != 0u,
                 "HOST_MAPPED must expose CAP_HOST_MAPPED");
    } else if (mode == ONECAT_COMM_MODE_NCCL) {
      CHECK_TRUE(caps.active_mode == ONECAT_COMM_MODE_NCCL,
                 "expected active_mode=NCCL");
      CHECK_TRUE(!onecat_comm_has_nvlink_p2p(comms[0]),
                 "NCCL must report has_nvlink_p2p=false");
    }

    // (a) Large AllReduce (512 KiB FP16 + 1 MiB FP32 -> exercises Pairwise
    // Butterfly on PCIE_P2P W=4, host-mapped on HOST_MAPPED, and NCCL).
    constexpr size_t kArFp16Elems = 262144;  // 512 KiB (> 256 KiB threshold)
    constexpr size_t kArFp32Elems = 262144;  // 1 MiB
    const size_t ar16_bytes = kArFp16Elems * sizeof(uint16_t);
    const size_t ar32_bytes = kArFp32Elems * sizeof(float);
    std::vector<void*> d_in16(W, nullptr), d_out16(W, nullptr);
    std::vector<void*> d_in32(W, nullptr), d_out32(W, nullptr);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[r], ar16_bytes, &d_in16[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], ar16_bytes, &d_out16[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], ar32_bytes, &d_in32[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], ar32_bytes, &d_out32[r]));
      std::vector<uint16_t> h16(kArFp16Elems);
      std::vector<float> h32(kArFp32Elems);
      for (size_t i = 0; i < kArFp16Elems; ++i) {
        const float base = static_cast<float>((i % 31) + 1) * 0.25f;
        h16[i] = float_to_fp16(base + static_cast<float>(r + 1));
        h32[i] = base + static_cast<float>((r + 1) * 3);
      }
      CHECK_OK(onecat_memcpy_h2d_async(d_in16[r], h16.data(), ar16_bytes,
                                       streams[r]));
      CHECK_OK(onecat_memcpy_h2d_async(d_in32[r], h32.data(), ar32_bytes,
                                       streams[r]));
      CHECK_OK(onecat_stream_sync(streams[r]));
    }
    {
      std::atomic<bool> ok{true};
      std::vector<std::thread> th;
      for (int32_t r = 0; r < W; ++r) {
        th.emplace_back([&, r]() {
          if (onecat_comm_all_reduce(comms[r], d_in16[r], d_out16[r],
                                     kArFp16Elems, ONECAT_DTYPE_FP16,
                                     streams[r]) != ONECAT_OK) {
            ok.store(false);
            return;
          }
          if (onecat_comm_all_reduce(comms[r], d_in32[r], d_out32[r],
                                     kArFp32Elems, ONECAT_DTYPE_FP32,
                                     streams[r]) != ONECAT_OK) {
            ok.store(false);
            return;
          }
          if (onecat_stream_sync(streams[r]) != ONECAT_OK) ok.store(false);
        });
      }
      for (auto& t : th) t.join();
      CHECK_TRUE(ok.load(), "large AllReduce failed across ranks");
    }
    const float rank_sum = static_cast<float>(W * (W + 1) / 2);
    for (int32_t r = 0; r < W; ++r) {
      std::vector<uint16_t> out16(kArFp16Elems);
      std::vector<float> out32(kArFp32Elems);
      CHECK_OK(onecat_memcpy_d2h_async(out16.data(), d_out16[r], ar16_bytes,
                                       streams[r]));
      CHECK_OK(onecat_memcpy_d2h_async(out32.data(), d_out32[r], ar32_bytes,
                                       streams[r]));
      CHECK_OK(onecat_stream_sync(streams[r]));
      for (size_t i = 0; i < kArFp16Elems; i += 257) {
        const float base = static_cast<float>((i % 31) + 1) * 0.25f;
        const float exp16 = static_cast<float>(W) * base + rank_sum;
        const float exp32 = static_cast<float>(W) * base + 3.0f * rank_sum;
        const float got16 = fp16_to_float(out16[i]);
        CHECK_TRUE(std::fabs(got16 - exp16) < 0.05f,
                   "large FP16 AllReduce numerical mismatch");
        CHECK_TRUE(std::fabs(out32[i] - exp32) < 1e-3f,
                   "large FP32 AllReduce numerical mismatch");
      }
    }

    // (b) Large AllGather (512 KiB/rank) + Large Broadcast (1 MiB, root=W-1).
    constexpr size_t kAgSliceElems = 131072;  // 512 KiB FP32 per rank
    const size_t ag_slice_bytes = kAgSliceElems * sizeof(float);
    const size_t ag_out_bytes = ag_slice_bytes * static_cast<size_t>(W);
    std::vector<void*> d_ag_in(W, nullptr), d_ag_out(W, nullptr);
    for (int32_t r = 0; r < W; ++r) {
      CHECK_OK(onecat_vram_alloc(sessions[r], ag_slice_bytes, &d_ag_in[r]));
      CHECK_OK(onecat_vram_alloc(sessions[r], ag_out_bytes, &d_ag_out[r]));
      std::vector<float> h(kAgSliceElems, static_cast<float>(r * 100 + 7));
      h[kAgSliceElems - 1] = static_cast<float>(r * 100 + 99);
      CHECK_OK(onecat_memcpy_h2d_async(d_ag_in[r], h.data(), ag_slice_bytes,
                                       streams[r]));
      CHECK_OK(onecat_stream_sync(streams[r]));
    }
    {
      std::atomic<bool> ok{true};
      std::vector<std::thread> th;
      for (int32_t r = 0; r < W; ++r) {
        th.emplace_back([&, r]() {
          if (onecat_comm_all_gather(comms[r], d_ag_in[r], d_ag_out[r],
                                     kAgSliceElems, ONECAT_DTYPE_FP32,
                                     streams[r]) != ONECAT_OK) {
            ok.store(false);
            return;
          }
          if (onecat_comm_broadcast(comms[r], d_in32[r], ar32_bytes, W - 1,
                                    streams[r]) != ONECAT_OK) {
            ok.store(false);
            return;
          }
          if (onecat_stream_sync(streams[r]) != ONECAT_OK) ok.store(false);
        });
      }
      for (auto& t : th) t.join();
      CHECK_TRUE(ok.load(), "large AllGather/Broadcast failed across ranks");
    }
    for (int32_t r = 0; r < W; ++r) {
      std::vector<float> got_ag(kAgSliceElems * static_cast<size_t>(W));
      std::vector<float> got_bc(kArFp32Elems);
      CHECK_OK(onecat_memcpy_d2h_async(got_ag.data(), d_ag_out[r], ag_out_bytes,
                                       streams[r]));
      CHECK_OK(onecat_memcpy_d2h_async(got_bc.data(), d_in32[r], ar32_bytes,
                                       streams[r]));
      CHECK_OK(onecat_stream_sync(streams[r]));
      for (int32_t src = 0; src < W; ++src) {
        const size_t base = static_cast<size_t>(src) * kAgSliceElems;
        CHECK_TRUE(std::fabs(got_ag[base] - static_cast<float>(src * 100 + 7)) <
                       1e-4f,
                   "large AllGather head mismatch");
        CHECK_TRUE(std::fabs(got_ag[base + kAgSliceElems - 1] -
                             static_cast<float>(src * 100 + 99)) < 1e-4f,
                   "large AllGather tail mismatch");
      }
      const float exp_bc0 = 0.25f + static_cast<float>(W * 3);
      CHECK_TRUE(std::fabs(got_bc[0] - exp_bc0) < 1e-4f,
                 "large Broadcast mismatch");
    }

    // (c) CUDA Graph capture & replay on device-comm modes (NVLINK/PCIE_P2P/HOST_MAPPED).
    if (mode != ONECAT_COMM_MODE_NCCL) {
      std::vector<OnecatGraphCache> gc(W, nullptr);
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_graph_cache_create(sessions[r], &gc[r]));
      }
      std::atomic<bool> gok{true};
      std::vector<std::thread> th;
      for (int32_t r = 0; r < W; ++r) {
        th.emplace_back([&, r]() {
          constexpr uint64_t kKey = 256u;
          if (onecat_graph_begin_capture(gc[r], streams[r]) != ONECAT_OK) {
            gok.store(false);
            return;
          }
          if (onecat_comm_all_reduce(comms[r], d_in16[r], d_out16[r],
                                     kArFp16Elems, ONECAT_DTYPE_FP16,
                                     streams[r]) != ONECAT_OK) {
            gok.store(false);
            return;
          }
          if (onecat_graph_end_capture(gc[r], kKey, streams[r]) != ONECAT_OK) {
            gok.store(false);
            return;
          }
          for (int it = 0; it < 4; ++it) {
            if (onecat_graph_launch(gc[r], kKey, streams[r]) != ONECAT_OK) {
              gok.store(false);
              return;
            }
          }
          if (onecat_stream_sync(streams[r]) != ONECAT_OK) gok.store(false);
        });
      }
      for (auto& t : th) t.join();
      for (int32_t r = 0; r < W; ++r) onecat_graph_cache_destroy(gc[r]);
      CHECK_TRUE(gok.load(), "CUDA Graph capture+replay failed for comm mode");
    }

    for (int32_t r = 0; r < W; ++r) {
      onecat_vram_free(sessions[r], d_ag_out[r]);
      onecat_vram_free(sessions[r], d_ag_in[r]);
      onecat_vram_free(sessions[r], d_out32[r]);
      onecat_vram_free(sessions[r], d_in32[r]);
      onecat_vram_free(sessions[r], d_out16[r]);
      onecat_vram_free(sessions[r], d_in16[r]);
      onecat_comm_destroy(comms[r]);
    }
    std::printf(
        "  [PASS] Comm HAL mode=%-11s tier=%d flags=0x%x (512KiB FP16 AR + "
        "1MiB FP32 AR + 512KiB AG + 1MiB Bcast%s)\n",
        label, caps.tier, caps.flags,
        (mode != ONECAT_COMM_MODE_NCCL) ? " + CUDA Graph" : "");
    return true;
  };

  CHECK_TRUE(verify_mode(ONECAT_COMM_MODE_AUTO, "auto", false),
             "AUTO comm mode failed");
  CHECK_TRUE(verify_mode(ONECAT_COMM_MODE_PCIE_P2P, "pcie_p2p", true),
             "PCIE_P2P comm mode failed");
  CHECK_TRUE(verify_mode(ONECAT_COMM_MODE_HOST_MAPPED, "host_mapped", false),
             "HOST_MAPPED comm mode failed");
  CHECK_TRUE(verify_mode(ONECAT_COMM_MODE_NCCL, "nccl", true),
             "NCCL comm mode failed");

  // 2. Non-NVLink Mini-PD Green Context concurrency test (PCIE_P2P + HOST_MAPPED):
  //    Main (24D) decode AllReduce concurrent with Lane (56P) 1 MiB Prefill AllReduce.
  int32_t drv_ver = 0, min_gran = 0;
  bool green_ok = false;
  OnecatDeviceInfo dev0{};
  if (onecat_sm_partition_supported(0, &drv_ver, &min_gran, &green_ok) ==
          ONECAT_OK &&
      green_ok && onecat_device_query(0, &dev0) == ONECAT_OK &&
      dev0.sm_count >= 48) {
    for (OnecatCommMode cm :
         {ONECAT_COMM_MODE_PCIE_P2P, ONECAT_COMM_MODE_HOST_MAPPED}) {
      std::vector<OnecatSession> ms(W, nullptr), ls(W, nullptr);
      std::vector<OnecatSmPartition> mp(W, nullptr), lp(W, nullptr);
      for (int32_t r = 0; r < W; ++r) {
        CHECK_OK(onecat_session_create(r, &ms[r]));
        CHECK_OK(onecat_session_create(r, &ls[r]));
        CHECK_OK(onecat_sm_partition_create_pair(ms[r], 56, &lp[r], &mp[r]));
      }
      std::vector<OnecatComm> mc(W, nullptr), lc(W, nullptr);
      if (onecat_comm_create_local(ms.data(), W, cm, mc.data()) == ONECAT_OK &&
          onecat_comm_create_local(ls.data(), W, cm, lc.data()) == ONECAT_OK) {
        constexpr size_t kDecElems = 8192;    // 16 KiB decode
        constexpr size_t kPreElems = 262144;  // 512 KiB prefill (>256 KiB)
        std::vector<void*> dm(W, nullptr), dl(W, nullptr);
        for (int32_t r = 0; r < W; ++r) {
          CHECK_OK(onecat_vram_alloc(ms[r], kDecElems * 2, &dm[r]));
          CHECK_OK(onecat_vram_alloc(ls[r], kPreElems * 2, &dl[r]));
          CHECK_OK(onecat_memset_async(dm[r], 0, kDecElems * 2,
                                       onecat_sm_partition_stream(mp[r])));
          CHECK_OK(onecat_memset_async(dl[r], 0, kPreElems * 2,
                                       onecat_sm_partition_stream(lp[r])));
          CHECK_OK(onecat_stream_sync(onecat_sm_partition_stream(mp[r])));
          CHECK_OK(onecat_stream_sync(onecat_sm_partition_stream(lp[r])));
        }
        std::atomic<bool> ok{true};
        std::vector<std::thread> th;
        for (int32_t r = 0; r < W; ++r) {
          th.emplace_back([&, r]() {
            OnecatStream st = onecat_sm_partition_stream(mp[r]);
            for (int it = 0; it < 16; ++it) {
              if (onecat_comm_all_reduce(mc[r], dm[r], dm[r], kDecElems,
                                         ONECAT_DTYPE_FP16, st) != ONECAT_OK) {
                ok.store(false);
                return;
              }
            }
            if (onecat_stream_sync(st) != ONECAT_OK) ok.store(false);
          });
          th.emplace_back([&, r]() {
            OnecatStream st = onecat_sm_partition_stream(lp[r]);
            for (int it = 0; it < 16; ++it) {
              if (onecat_comm_all_reduce(lc[r], dl[r], dl[r], kPreElems,
                                         ONECAT_DTYPE_FP16, st) != ONECAT_OK) {
                ok.store(false);
                return;
              }
            }
            if (onecat_stream_sync(st) != ONECAT_OK) ok.store(false);
          });
        }
        for (auto& t : th) t.join();
        CHECK_TRUE(ok.load(),
                   "concurrent non-NVLink Green Context Mini-PD AR failed");
        for (int32_t r = 0; r < W; ++r) {
          onecat_vram_free(ls[r], dl[r]);
          onecat_vram_free(ms[r], dm[r]);
          onecat_comm_destroy(lc[r]);
          onecat_comm_destroy(mc[r]);
        }
        std::printf(
            "  [PASS] Non-NVLink Mini-PD Green Context (24D/56P) concurrent "
            "Main+Lane AR mode=%d (W=%d)\n",
            static_cast<int>(cm), W);
      } else {
        for (int32_t r = 0; r < W; ++r) {
          if (lc[r]) onecat_comm_destroy(lc[r]);
          if (mc[r]) onecat_comm_destroy(mc[r]);
        }
      }
      for (int32_t r = 0; r < W; ++r) {
        onecat_sm_partition_destroy(mp[r]);
        onecat_sm_partition_destroy(lp[r]);
        onecat_session_destroy(ls[r]);
        onecat_session_destroy(ms[r]);
      }
    }
  }

  for (int32_t r = 0; r < W; ++r) {
    onecat_session_destroy(sessions[r]);
  }
  std::printf("[PASS] test_unified_comm_hal_4modes (W=%d)\n", W);
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM 2.0.0 L0 Runtime & L1 Comm Test Suite ===\n");
  if (!test_abi_and_error()) {
    return 1;
  }

  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_device_count failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  std::printf("Detected %d CUDA device(s).\n", dev_count);
  if (dev_count == 0) {
    std::printf("[SKIP] No CUDA GPUs detected; running CPU-only tests.\n");
    if (!test_abort_coordinator()) {
      return 1;
    }
    return g_failures == 0 ? 0 : 1;
  }

  bool ok = true;
  ok &= test_device_session_events(dev_count);
  ok &= test_vram_pool();
  ok &= test_pinned_ring();
  ok &= test_graph_cache();
  ok &= test_abort_coordinator();
  ok &= test_cuda_tracer();
  ok &= test_nvlink_p2p_collectives(dev_count);
  ok &= test_sm_partition_and_dual_comm(dev_count);
  ok &= test_multi_pair_green_ctx_graph_replay(dev_count);
  ok &= test_unified_comm_hal_4modes(dev_count);

  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL L0-L1 RUNTIME & COMM TESTS PASSED ===\n");
  return 0;
}
