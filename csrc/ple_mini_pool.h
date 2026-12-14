// SPDX-License-Identifier: Apache-2.0
// Lightweight fork-join thread pool for native CPU PLE trellis decode.
//
// Synchronization contract:
// 1. Concurrent parallel_for() submissions to the same MiniPool (including
//    process-wide static pools) are serialized by submit_mu_.
// 2. Each parallel_for() binds its task callback, completion counter, and
//    exception state into one stack-allocated Batch whose lifetime spans until
//    batch.remaining reaches zero (even if a shard throws).
// 3. Only participating workers [1..nt-1] receive a pointer to Batch in their
//    dedicated cache-line-aligned WorkerSlot. Each participating worker
//    atomically consumes its slot once via exchange(nullptr, acq_rel), runs
//    its shard once, and decrements batch.remaining once with release ordering.
// 4. Non-participating or lagging workers never observe another batch, cannot
//    duplicate-execute or over-decrement remaining, and sleep/wake uses a
//    seq_cst Dekker handshake paired with per-slot mutex/cv.
// 5. Shutdown synchronizes per-slot atomic stop flags under each slot mutex.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace vllm::ple {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

class MiniPool {
 public:
#ifdef VLLM_PLE_MINIPOOL_TEST_HOOK
  // Test-only hook points inside worker_loop:
  //   0: immediately after acknowledging batch completion (between batches)
  //   1: immediately before acquiring slot.mu to transition to sleep
  using TestHookFn = void (*)(int tid, int point);
  void set_test_hook(TestHookFn fn) {
    test_hook_.store(fn, std::memory_order_release);
  }
#endif

  explicit MiniPool(int num_threads)
      : num_threads_(std::max(1, num_threads)) {
    slots_.reserve(num_threads_);
    for (int t = 0; t < num_threads_; ++t) {
      slots_.push_back(std::make_unique<WorkerSlot>());
    }
    workers_.reserve(num_threads_ - 1);
    for (int t = 1; t < num_threads_; ++t) {
      workers_.emplace_back([this, t] { worker_loop(t); });
    }
  }

  ~MiniPool() {
    std::lock_guard<std::mutex> submit_lk(submit_mu_);
    for (int t = 1; t < num_threads_; ++t) {
      WorkerSlot& slot = *slots_[t];
      {
        std::lock_guard<std::mutex> lk(slot.mu);
        slot.stop.store(true, std::memory_order_release);
      }
      slot.cv.notify_one();
    }
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  MiniPool(const MiniPool&) = delete;
  MiniPool& operator=(const MiniPool&) = delete;

  int size() const { return num_threads_; }

  template <typename Fn>
  void parallel_for(int64_t total, int active_threads, Fn&& fn) {
    if (total <= 0) return;
    int nt = std::min<int>(active_threads, num_threads_);
    if (nt <= 1 || total <= 1) {
      fn(0, total);
      return;
    }
    int64_t chunk = (total + nt - 1) / nt;
    nt = static_cast<int>((total + chunk - 1) / chunk);
    if (nt <= 1) {
      fn(0, total);
      return;
    }

    // Serialize submissions so shared pools (e.g. static sync_pool) are safe
    // under concurrent callers and every participating slot is idle before use.
    std::lock_guard<std::mutex> submit_lk(submit_mu_);

    struct Context {
      std::remove_reference_t<Fn>* fn;
      int64_t total;
      int64_t chunk;
    } ctx{&fn, total, chunk};

    auto invoker = [](void* raw_ctx, int tid) {
      const auto* c = static_cast<const Context*>(raw_ctx);
      int64_t begin = static_cast<int64_t>(tid) * c->chunk;
      int64_t end = std::min(c->total, begin + c->chunk);
      if (begin < end) (*c->fn)(begin, end);
    };

    // Batch owns both the task descriptor and its completion counter for this
    // call. parallel_for never returns (even on exception) before remaining==0.
    Batch batch(invoker, &ctx, nt - 1);

    // Publish batch pointers to all participating workers first so spinning
    // workers begin immediately without waiting on any sleeping worker mutex.
    for (int t = 1; t < nt; ++t) {
      Batch* prev = slots_[t]->job.exchange(&batch, std::memory_order_seq_cst);
      if (prev != nullptr) std::abort();
    }
    // Dekker handshake: pair seq_cst job store above with seq_cst sleeping load.
    for (int t = 1; t < nt; ++t) {
      WorkerSlot& slot = *slots_[t];
      if (slot.sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(slot.mu);
        slot.cv.notify_one();
      }
    }

    // Main thread executes shard 0; always drain participating workers before
    // returning or rethrowing so stack-allocated batch & captures stay valid.
    std::exception_ptr main_exc = nullptr;
    try {
      batch.invoke(batch.ctx, 0);
    } catch (...) {
      main_exc = std::current_exception();
    }

    while (batch.remaining.load(std::memory_order_acquire) != 0) {
      cpu_relax();
    }

    if (main_exc) std::rethrow_exception(main_exc);
    if (batch.exc) std::rethrow_exception(batch.exc);
  }

 private:
  static constexpr int kSpinIters = 4000;

  struct Batch {
    void (*invoke)(void*, int);
    void* ctx;
    std::atomic<int> remaining;
    std::mutex exc_mu;
    std::exception_ptr exc = nullptr;

    Batch(void (*inv)(void*, int), void* c, int worker_count)
        : invoke(inv), ctx(c), remaining(worker_count) {}

    void record_exception(std::exception_ptr e) {
      std::lock_guard<std::mutex> lk(exc_mu);
      if (!exc) exc = std::move(e);
    }
  };

  struct alignas(64) WorkerSlot {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<Batch*> job{nullptr};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> stop{false};
  };

  void worker_loop(int tid) {
    WorkerSlot& slot = *slots_[tid];
    while (true) {
      Batch* batch = nullptr;
      if (slot.job.load(std::memory_order_relaxed) != nullptr) {
        batch = slot.job.exchange(nullptr, std::memory_order_acq_rel);
      }
      if (batch == nullptr) {
        for (int spins = 0; spins < kSpinIters; ++spins) {
          if (slot.job.load(std::memory_order_relaxed) != nullptr ||
              slot.stop.load(std::memory_order_acquire)) {
            break;
          }
          cpu_relax();
        }
        if (slot.job.load(std::memory_order_relaxed) != nullptr) {
          batch = slot.job.exchange(nullptr, std::memory_order_acq_rel);
        }
      }
      if (batch == nullptr) {
        if (slot.stop.load(std::memory_order_acquire)) return;
#ifdef VLLM_PLE_MINIPOOL_TEST_HOOK
        if (auto hook = test_hook_.load(std::memory_order_acquire)) {
          hook(tid, 1);
        }
#endif
        {
          std::unique_lock<std::mutex> lk(slot.mu);
          slot.sleeping.store(true, std::memory_order_seq_cst);
          if (!slot.stop.load(std::memory_order_acquire) &&
              slot.job.load(std::memory_order_seq_cst) == nullptr) {
            slot.cv.wait(lk, [&] {
              return slot.stop.load(std::memory_order_acquire) ||
                     slot.job.load(std::memory_order_acquire) != nullptr;
            });
          }
          slot.sleeping.store(false, std::memory_order_seq_cst);
        }
        if (slot.job.load(std::memory_order_relaxed) != nullptr) {
          batch = slot.job.exchange(nullptr, std::memory_order_acq_rel);
        }
        if (batch == nullptr) {
          if (slot.stop.load(std::memory_order_acquire)) return;
          continue;
        }
      }
      try {
        batch->invoke(batch->ctx, tid);
      } catch (...) {
        batch->record_exception(std::current_exception());
      }
      batch->remaining.fetch_sub(1, std::memory_order_release);
#ifdef VLLM_PLE_MINIPOOL_TEST_HOOK
      if (auto hook = test_hook_.load(std::memory_order_acquire)) {
        hook(tid, 0);
      }
#endif
    }
  }

  int num_threads_;
  std::mutex submit_mu_;
  std::vector<std::unique_ptr<WorkerSlot>> slots_;
  std::vector<std::thread> workers_;
#ifdef VLLM_PLE_MINIPOOL_TEST_HOOK
  std::atomic<TestHookFn> test_hook_{nullptr};
#endif
};

}  // namespace vllm::ple
