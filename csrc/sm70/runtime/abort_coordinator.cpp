// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Multi-Rank POSIX SHM Abort Coordinator (<=200ms
// watchdog).
#include "runtime/internal.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>

namespace {

constexpr uint32_t kMaxAbortRanks = 64;
constexpr uint64_t kAbortShmMagic = 0x3143415441425254ull;  // "1CATABRT"
constexpr int32_t kPeerTimeoutReason = -2;
constexpr size_t kMaxSignalSlots = 16;

struct AbortShmLayout {
  std::atomic<uint64_t> magic;
  std::atomic<uint32_t> world_size;
  std::atomic<uint32_t> abort_flag;
  std::atomic<int32_t> reason_code;
  std::atomic<uint32_t> trigger_rank;
  std::atomic<uint64_t> created_ns;
  std::atomic<uint64_t> active_mask;
  std::atomic<uint64_t> rank_heartbeat_ns[kMaxAbortRanks];
};

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "64-bit atomics must be lock-free for cross-process SHM");
static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "32-bit atomics must be lock-free for cross-process SHM");
static_assert(std::atomic<int32_t>::is_always_lock_free,
              "32-bit signed atomics must be lock-free for cross-process SHM");

uint64_t monotonic_now_ns() noexcept {
  struct timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 1;
  }
  const uint64_t ns = static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
                      static_cast<uint64_t>(ts.tv_nsec);
  return ns == 0 ? 1 : ns;
}

std::atomic<AbortShmLayout*> g_sig_targets[kMaxSignalSlots] = {};
struct sigaction g_prev_sigterm{};
struct sigaction g_prev_sigint{};
std::once_flag g_sig_install_once;

void on_termination_signal(int sig) {
  // Async-signal-safe: only lock-free atomic stores, sigaction, and raise.
  for (size_t i = 0; i < kMaxSignalSlots; ++i) {
    AbortShmLayout* shm = g_sig_targets[i].load(std::memory_order_acquire);
    if (shm != nullptr) {
      int32_t expected_reason = 0;
      shm->reason_code.compare_exchange_strong(
          expected_reason, static_cast<int32_t>(sig), std::memory_order_relaxed,
          std::memory_order_relaxed);
      shm->abort_flag.store(1u, std::memory_order_release);
    }
  }

  const struct sigaction& prev =
      (sig == SIGTERM) ? g_prev_sigterm : g_prev_sigint;
  sigaction(sig, &prev, nullptr);
  raise(sig);
}

void install_signal_hooks_once() {
  std::call_once(g_sig_install_once, []() {
    struct sigaction sa{};
    sa.sa_handler = on_termination_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGTERM, &sa, &g_prev_sigterm);
    (void)sigaction(SIGINT, &sa, &g_prev_sigint);
  });
}

int register_signal_target(AbortShmLayout* shm) noexcept {
  for (size_t i = 0; i < kMaxSignalSlots; ++i) {
    AbortShmLayout* expected = nullptr;
    if (g_sig_targets[i].compare_exchange_strong(expected, shm,
                                                 std::memory_order_release,
                                                 std::memory_order_relaxed)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

void unregister_signal_target(int slot, AbortShmLayout* shm) noexcept {
  if (slot >= 0 && static_cast<size_t>(slot) < kMaxSignalSlots) {
    AbortShmLayout* expected = shm;
    (void)g_sig_targets[slot].compare_exchange_strong(
        expected, nullptr, std::memory_order_release,
        std::memory_order_relaxed);
  }
}

std::string normalize_shm_name(const char* raw_name) {
  if (!raw_name || raw_name[0] == '\0') {
    return {};
  }
  if (raw_name[0] == '/') {
    return std::string(raw_name);
  }
  return std::string("/") + raw_name;
}

}  // namespace

struct OnecatAbortCoordImpl {
  std::string shm_name;
  int fd = -1;
  AbortShmLayout* shm = nullptr;
  uint32_t rank = 0;
  uint32_t world_size = 1;
  bool owns_shm = false;
  int sig_slot = -1;

  ~OnecatAbortCoordImpl() {
    if (shm != nullptr) {
      unregister_signal_target(sig_slot, shm);
      (void)munmap(shm, sizeof(AbortShmLayout));
      shm = nullptr;
    }
    if (fd >= 0) {
      (void)close(fd);
      fd = -1;
    }
    if (owns_shm && !shm_name.empty()) {
      (void)shm_unlink(shm_name.c_str());
    }
  }
};

extern "C" {

OnecatStatus onecat_abort_create(const char* shm_name, uint32_t rank,
                                 uint32_t world_size,
                                 OnecatAbortCoord* out_coord) {
  if (!shm_name || shm_name[0] == '\0' || !out_coord || world_size == 0 ||
      world_size > kMaxAbortRanks || rank >= world_size) {
    onecat::detail::set_last_error(
        "onecat_abort_create: invalid arg (rank=%u, world_size=%u, max=%u)",
        rank, world_size, kMaxAbortRanks);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_coord = nullptr;

  std::unique_ptr<OnecatAbortCoordImpl> impl(new (std::nothrow)
                                                 OnecatAbortCoordImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_abort_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->shm_name = normalize_shm_name(shm_name);
  impl->rank = rank;
  impl->world_size = world_size;

  bool created = false;
  int fd = shm_open(impl->shm_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd >= 0) {
    created = true;
  } else if (errno == EEXIST) {
    fd = shm_open(impl->shm_name.c_str(), O_RDWR, 0600);
    if (fd < 0) {
      onecat::detail::set_last_error(
          "onecat_abort_create: shm_open('%s') failed: %s",
          impl->shm_name.c_str(), std::strerror(errno));
      return ONECAT_ERR_IO;
    }
  } else {
    onecat::detail::set_last_error(
        "onecat_abort_create: shm_open('%s') failed: %s",
        impl->shm_name.c_str(), std::strerror(errno));
    return ONECAT_ERR_IO;
  }

  impl->fd = fd;
  impl->owns_shm = created;

  if (created) {
    if (ftruncate(fd, static_cast<off_t>(sizeof(AbortShmLayout))) != 0) {
      onecat::detail::set_last_error(
          "onecat_abort_create: ftruncate('%s') failed: %s",
          impl->shm_name.c_str(), std::strerror(errno));
      return ONECAT_ERR_IO;
    }
  } else {
    // Wait briefly if peer just created the segment and has not finished
    // ftruncate.
    struct stat st{};
    bool sized = false;
    for (int attempt = 0; attempt < 500; ++attempt) {
      if (fstat(fd, &st) == 0 &&
          static_cast<size_t>(st.st_size) >= sizeof(AbortShmLayout)) {
        sized = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!sized) {
      onecat::detail::set_last_error(
          "onecat_abort_create: peer SHM '%s' not sized in time",
          impl->shm_name.c_str());
      return ONECAT_ERR_IO;
    }
  }

  void* mapped = mmap(nullptr, sizeof(AbortShmLayout), PROT_READ | PROT_WRITE,
                      MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    onecat::detail::set_last_error("onecat_abort_create: mmap('%s') failed: %s",
                                   impl->shm_name.c_str(),
                                   std::strerror(errno));
    return ONECAT_ERR_IO;
  }
  impl->shm = static_cast<AbortShmLayout*>(mapped);

  const uint64_t now = monotonic_now_ns();
  if (created) {
    impl->shm = new (mapped) AbortShmLayout{};
    impl->shm->world_size.store(world_size, std::memory_order_relaxed);
    impl->shm->abort_flag.store(0u, std::memory_order_relaxed);
    impl->shm->reason_code.store(0, std::memory_order_relaxed);
    impl->shm->trigger_rank.store(UINT32_MAX, std::memory_order_relaxed);
    impl->shm->created_ns.store(now, std::memory_order_relaxed);
    impl->shm->active_mask.store(0ull, std::memory_order_relaxed);
    for (uint32_t i = 0; i < kMaxAbortRanks; ++i) {
      impl->shm->rank_heartbeat_ns[i].store(0ull, std::memory_order_relaxed);
    }
    impl->shm->magic.store(kAbortShmMagic, std::memory_order_release);
  } else {
    bool ready = false;
    for (int attempt = 0; attempt < 500; ++attempt) {
      if (impl->shm->magic.load(std::memory_order_acquire) == kAbortShmMagic) {
        ready = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!ready) {
      onecat::detail::set_last_error(
          "onecat_abort_create: peer SHM '%s' magic not initialized",
          impl->shm_name.c_str());
      return ONECAT_ERR_IO;
    }
  }

  // Stamp initial heartbeat for this rank and register SIGTERM/SIGINT hooks.
  impl->shm->rank_heartbeat_ns[rank].store(now, std::memory_order_release);
  impl->shm->active_mask.fetch_or(1ull << rank, std::memory_order_acq_rel);

  install_signal_hooks_once();
  impl->sig_slot = register_signal_target(impl->shm);

  *out_coord = impl.release();
  return ONECAT_OK;
}

void onecat_abort_destroy(OnecatAbortCoord coord) { delete coord; }

void onecat_abort_heartbeat(OnecatAbortCoord coord) {
  if (!coord || !coord->shm) {
    return;
  }
  const uint64_t now = monotonic_now_ns();
  coord->shm->rank_heartbeat_ns[coord->rank].store(now,
                                                   std::memory_order_release);
}

void onecat_abort_trigger(OnecatAbortCoord coord, int32_t reason_code) {
  if (!coord || !coord->shm) {
    return;
  }
  uint32_t expected_flag = 0u;
  if (coord->shm->abort_flag.compare_exchange_strong(
          expected_flag, 1u, std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    coord->shm->reason_code.store(reason_code, std::memory_order_relaxed);
    coord->shm->trigger_rank.store(coord->rank, std::memory_order_release);
  }
}

bool onecat_abort_is_triggered(OnecatAbortCoord coord) {
  if (!coord || !coord->shm) {
    return true;
  }
  return coord->shm->abort_flag.load(std::memory_order_acquire) != 0u;
}

// Returns true iff no abort is triggered and every peer has heartbeated within
// `timeout_ms`. Automatically triggers the shared abort flag on peer timeout.
bool onecat_abort_check_peers(OnecatAbortCoord coord, uint64_t timeout_ms) {
  if (!coord || !coord->shm) {
    return false;
  }
  if (coord->shm->abort_flag.load(std::memory_order_acquire) != 0u) {
    return false;
  }
  if (coord->world_size <= 1 || timeout_ms == 0) {
    return true;
  }

  const uint64_t now = monotonic_now_ns();
  const uint64_t timeout_ns = timeout_ms * 1000000ull;
  const uint64_t created_ns =
      coord->shm->created_ns.load(std::memory_order_acquire);

  for (uint32_t r = 0; r < coord->world_size; ++r) {
    if (r == coord->rank) {
      continue;
    }
    uint64_t last_ns =
        coord->shm->rank_heartbeat_ns[r].load(std::memory_order_acquire);
    if (last_ns == 0) {
      last_ns = created_ns;
    }
    if (now > last_ns && (now - last_ns) > timeout_ns) {
      onecat_abort_trigger(coord, kPeerTimeoutReason);
      return false;
    }
  }
  return true;
}

}  // extern "C"
