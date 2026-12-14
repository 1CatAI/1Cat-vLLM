// SPDX-License-Identifier: Apache-2.0
// Standalone CPU regression test for vllm::ple::MiniPool covering:
// 1) Parallelism switching (1/2/4/8/12/16) & edge total sizes
// 2) Deterministically lagging worker threads across 8->16 transitions and sleep handshakes
// 3) Asymmetric in-shard slow workers verifying output completeness on return
// 4) Concurrent callers sharing a single MiniPool (static sync_pool serialization)
// 5) Exception safety (both worker shard and main shard throwing)
// 6) Safe shutdown across idle, spinning, sleeping, and post-burst states

#define VLLM_PLE_MINIPOOL_TEST_HOOK
#include "ple_mini_pool.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

using vllm::ple::MiniPool;

namespace {

std::atomic<int> g_lag_mode{0};
std::atomic<int> g_hook_hits_p0{0};
std::atomic<int> g_hook_hits_p1{0};

void lag_hook(int tid, int point) {
  int mode = g_lag_mode.load(std::memory_order_acquire);
  if (mode == 0) return;
  if (mode == 1 && point == 0 && tid >= 8) {
    g_hook_hits_p0.fetch_add(1, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  } else if (mode == 2 && point == 1 && (tid % 2 == 1)) {
    g_hook_hits_p1.fetch_add(1, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::microseconds(300));
  } else if (mode == 3) {
    if (point == 0 && (tid % 3 == 0)) {
      g_hook_hits_p0.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::yield();
    } else if (point == 1 && (tid % 3 == 1)) {
      g_hook_hits_p1.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::abort();
  }
}

void test_parallelism_switching_and_edges() {
  MiniPool pool(16);
  const int nt_seq[] = {1, 2, 4, 8, 16, 8, 16, 12, 8, 16, 3, 15, 16, 1, 8, 16};
  const int64_t totals[] = {0, 1, 2, 7, 15, 16, 17, 63, 64, 127, 256, 1025, 2048};

  for (int iter = 0; iter < 80; ++iter) {
    int nt = nt_seq[iter % (sizeof(nt_seq) / sizeof(nt_seq[0]))];
    int64_t total = totals[iter % (sizeof(totals) / sizeof(totals[0]))];
    std::vector<std::atomic<int>> hits(static_cast<size_t>(total));
    std::vector<uint64_t> out(static_cast<size_t>(total), 0);
    for (int64_t i = 0; i < total; ++i) hits[i].store(0, std::memory_order_relaxed);

    const uint64_t salt = static_cast<uint64_t>(iter + 1) * 0x9E3779B97F4A7C15ull;
    pool.parallel_for(total, nt, [&](int64_t a, int64_t b) {
      for (int64_t i = a; i < b; ++i) {
        hits[i].fetch_add(1, std::memory_order_relaxed);
        out[i] = static_cast<uint64_t>(i) ^ salt;
      }
    });

    for (int64_t i = 0; i < total; ++i) {
      check(hits[i].load(std::memory_order_relaxed) == 1, "edge: shard not executed exactly once");
      check(out[i] == (static_cast<uint64_t>(i) ^ salt), "edge: output buffer incomplete on return");
    }
  }
  std::printf("[PASS] test_parallelism_switching_and_edges\n");
}

void test_lagging_threads_8_to_16() {
  MiniPool pool(16);
  pool.set_test_hook(&lag_hook);

  // Mode 1: lag workers tid>=8 right after completing a 16-thread batch while
  // consecutive 8-thread batches execute and then immediately jump back to 16.
  g_hook_hits_p0.store(0);
  g_hook_hits_p1.store(0);
  g_lag_mode.store(1, std::memory_order_release);

  constexpr int64_t kN = 512;
  std::vector<std::atomic<int>> hits(kN);
  std::vector<uint64_t> out(kN);

  for (int round = 0; round < 60; ++round) {
    // Sequence mirrors online PLE cold miss: 16t decode -> 8t prefetch/madvise -> 8t -> 16t decode -> 12t fanout
    const int pattern[] = {16, 8, 8, 16, 12, 4, 16};
    for (int step = 0; step < 7; ++step) {
      int nt = pattern[step];
      for (int64_t i = 0; i < kN; ++i) {
        hits[i].store(0, std::memory_order_relaxed);
        out[i] = 0;
      }
      const uint64_t tag = static_cast<uint64_t>((round * 16 + step + 1) * 1315423911ull);
      pool.parallel_for(kN, nt, [&](int64_t a, int64_t b) {
        // Also asymmetrically delay the highest slice on some rounds so main
        // thread must genuinely wait for the slowest worker before returning.
        if (nt == 16 && b == kN && (round % 5 == 0)) {
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        for (int64_t i = a; i < b; ++i) {
          hits[i].fetch_add(1, std::memory_order_relaxed);
          out[i] = (static_cast<uint64_t>(i) * 31u + 7u) ^ tag;
        }
      });
      for (int64_t i = 0; i < kN; ++i) {
        check(hits[i].load(std::memory_order_relaxed) == 1, "lag_mode1: exec count != 1");
        check(out[i] == ((static_cast<uint64_t>(i) * 31u + 7u) ^ tag), "lag_mode1: output mismatch");
      }
    }
  }
  check(g_hook_hits_p0.load() > 0, "lag_mode1: expected post-batch lag hook hits");

  // Mode 2: force workers to enter sleep transition with injected lag before slot.mu,
  // verifying the Dekker handshake never loses a wakeup.
  g_lag_mode.store(2, std::memory_order_release);
  for (int round = 0; round < 20; ++round) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));  // let workers exit spin
    for (int64_t i = 0; i < kN; ++i) {
      hits[i].store(0, std::memory_order_relaxed);
      out[i] = 0;
    }
    int nt = (round & 1) ? 16 : 8;
    const uint64_t tag = static_cast<uint64_t>(round + 10000);
    pool.parallel_for(kN, nt, [&](int64_t a, int64_t b) {
      for (int64_t i = a; i < b; ++i) {
        hits[i].fetch_add(1, std::memory_order_relaxed);
        out[i] = static_cast<uint64_t>(i) + tag;
      }
    });
    for (int64_t i = 0; i < kN; ++i) {
      check(hits[i].load(std::memory_order_relaxed) == 1, "lag_mode2: exec count != 1");
      check(out[i] == static_cast<uint64_t>(i) + tag, "lag_mode2: output mismatch");
    }
  }
  check(g_hook_hits_p1.load() > 0, "lag_mode2: expected pre-sleep lag hook hits");

  g_lag_mode.store(0, std::memory_order_release);
  pool.set_test_hook(nullptr);
  std::printf("[PASS] test_lagging_threads_8_to_16 (hook_p0=%d, hook_p1=%d)\n",
              g_hook_hits_p0.load(), g_hook_hits_p1.load());
}

void test_concurrent_callers_shared_pool() {
  // Mirrors exl3_ngram_trellis_decode_rows_cpu sharing static MiniPool sync_pool(16).
  MiniPool shared_pool(16);
  shared_pool.set_test_hook(&lag_hook);
  g_lag_mode.store(3, std::memory_order_release);

  constexpr int kCallers = 8;
  constexpr int kRoundsPerCaller = 80;
  std::vector<std::thread> callers;
  std::atomic<int> completed_batches{0};

  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&, c] {
      const int nts[] = {2, 4, 8, 12, 16, 1, 8, 16};
      for (int r = 0; r < kRoundsPerCaller; ++r) {
        int nt = nts[(c + r) % 8];
        int64_t n = 128 + ((c * 37 + r * 19) % 384);
        std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
        std::vector<uint64_t> out(static_cast<size_t>(n), 0);
        for (int64_t i = 0; i < n; ++i) hits[i].store(0, std::memory_order_relaxed);

        const uint64_t tag = (static_cast<uint64_t>(c) << 32) | static_cast<uint64_t>(r + 1);
        shared_pool.parallel_for(n, nt, [&](int64_t a, int64_t b) {
          for (int64_t i = a; i < b; ++i) {
            hits[i].fetch_add(1, std::memory_order_relaxed);
            out[i] = static_cast<uint64_t>(i) ^ tag;
          }
        });

        for (int64_t i = 0; i < n; ++i) {
          check(hits[i].load(std::memory_order_relaxed) == 1, "concurrent: exec count != 1");
          check(out[i] == (static_cast<uint64_t>(i) ^ tag), "concurrent: output mismatch");
        }
        completed_batches.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& t : callers) t.join();
  g_lag_mode.store(0, std::memory_order_release);
  shared_pool.set_test_hook(nullptr);
  check(completed_batches.load() == kCallers * kRoundsPerCaller, "concurrent: batch count mismatch");
  std::printf("[PASS] test_concurrent_callers_shared_pool (%d batches across %d callers)\n",
              completed_batches.load(), kCallers);
}

void test_exception_safety() {
  MiniPool pool(8);
  // 1) Worker shard throws; all other shards still complete cleanly before rethrow.
  std::atomic<int> done_non_throwing{0};
  bool caught = false;
  try {
    pool.parallel_for(256, 8, [&](int64_t a, int64_t) {
      if (a == 96) {
        throw std::runtime_error("worker_boom");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      done_non_throwing.fetch_add(1, std::memory_order_relaxed);
    });
  } catch (const std::runtime_error& e) {
    caught = (std::string(e.what()) == "worker_boom");
  }
  check(caught, "exception: worker exception not propagated");
  check(done_non_throwing.load() == 7, "exception: non-throwing shards did not drain before return");

  // 2) Main shard (0) throws; workers still drain before return.
  std::atomic<int> workers_done{0};
  caught = false;
  try {
    pool.parallel_for(256, 8, [&](int64_t a, int64_t) {
      if (a == 0) {
        throw std::runtime_error("main_boom");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      workers_done.fetch_add(1, std::memory_order_relaxed);
    });
  } catch (const std::runtime_error& e) {
    caught = (std::string(e.what()) == "main_boom");
  }
  check(caught, "exception: main exception not propagated");
  check(workers_done.load() == 7, "exception: workers did not drain when main threw");

  // 3) Pool remains completely usable after exceptions.
  std::vector<int> out(128, 0);
  pool.parallel_for(128, 8, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) out[i] = static_cast<int>(i + 1);
  });
  for (int i = 0; i < 128; ++i) check(out[i] == i + 1, "exception: pool broken after recovery");
  std::printf("[PASS] test_exception_safety\n");
}

void test_safe_shutdown() {
  // Rapid create/destroy across 0-work, spinning, sleeping, and post-burst states.
  for (int iter = 0; iter < 50; ++iter) {
    int threads = (iter % 5 == 0) ? 1 : ((iter % 2 == 0) ? 16 : 8);
    MiniPool pool(threads);
    if (iter % 4 == 1) {
      // Immediate destroy with zero work while workers may still be starting/spinning
    } else if (iter % 4 == 2) {
      // Let workers fall asleep before destroying
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } else {
      // Burst 8 -> 16 then destroy immediately while spinning
      std::vector<int> out(256, 0);
      pool.parallel_for(256, 8, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) out[i] = 1;
      });
      pool.parallel_for(256, threads, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) out[i] += 1;
      });
      for (int v : out) check(v == 2, "shutdown: output mismatch");
    }
  }
  std::printf("[PASS] test_safe_shutdown (50 cycles)\n");
}

}  // namespace

int main() {
  test_parallelism_switching_and_edges();
  test_lagging_threads_8_to_16();
  test_concurrent_callers_shared_pool();
  test_exception_safety();
  test_safe_shutdown();
  std::printf("ALL_MINIPOOL_CPP_TESTS_PASSED\n");
  return 0;
}
