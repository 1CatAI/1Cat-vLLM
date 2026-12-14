// SPDX-License-Identifier: Apache-2.0
// Native multi-threaded AVX2+F16C PLE fast lane for EXL3 n-gram trellis tables.
// Decodes tail-biting mul1 trellis rows directly into host-mapped FP16 TP
// result buffers, maintains an in-RAM decoded FP16 row cache, and pre-decodes
// online MTP draft-ring tokens asynchronously while the GPU executes.

#include <torch/all.h>
#include <torch/library.h>

#include "ple_mini_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#ifdef __linux__
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

constexpr int64_t kHeader = 8;
constexpr int64_t kHeads = 16;
constexpr int64_t kRowDim = 160;
constexpr int64_t kOutRowBytes = kRowDim * 2;  // FP16 [160]
constexpr int64_t kWays = 4;
constexpr uint32_t kMul1Mult = 0x83DCD12Du;

enum Stat : int64_t {
  kRequests = 0,
  kRows,
  kHits,
  kMisses,
  kTotalNs,
  kMaxNs,
  kError,
  kLastSeq,
  kHashNs,
  kLookupNs,
  kResetWaitNs,
  kPrefetchPositions,
  kPrefetchPages,
  kColdPages,
  kWindowChecked,
  kWindowMatched,
  kStats
};

enum Error : int64_t {
  kOk = 0,
  kBadRequest = 1,
  kNonfinite = 2,
  kOverflow = 3,
};

using vllm::ple::cpu_relax;
using vllm::ple::MiniPool;

inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline int64_t python_mod(uint64_t mixed, int64_t size) {
  int64_t value = static_cast<int64_t>(mixed);
  int64_t remainder = value % size;
  return remainder < 0 ? remainder + size : remainder;
}

inline float fp16_bits_to_f32(uint16_t bits) {
#if defined(__F16C__)
  return _cvtsh_ss(bits);
#else
  return static_cast<float>(c10::Half(bits, c10::Half::from_bits()));
#endif
}

inline uint16_t f32_to_fp16_bits(float v) {
#if defined(__F16C__)
  return _cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
  return c10::Half(v).x;
#endif
}

// Bit-exact with exl3.py mul1_codebook(cpu).float().
const float* get_mul1_codebook_f32() {
  static std::vector<float> table = []() {
    std::vector<float> cb(65536);
    const float k_inv = fp16_bits_to_f32(0x1EEEu);
    const float k_bias = fp16_bits_to_f32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      uint32_t prod = s * kMul1Mult;
      uint32_t bsum = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) +
                      ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu);
      uint16_t h_bits = static_cast<uint16_t>(0x6400u + bsum);
      float h = fp16_bits_to_f32(h_bits);
      // PyTorch computes (h * k_inv + k_bias).to(float16), then .float()
      uint16_t q_bits = f32_to_fp16_bits(h * k_inv + k_bias);
      cb[s] = fp16_bits_to_f32(q_bits);
    }
    return cb;
  }();
  return table.data();
}

// Bit-exact decode of one EXL3 n-gram trellis row into 160 FP16 values.
inline void decode_trellis_row_k8(const uint8_t* __restrict__ src,
                                  const float* __restrict__ cb,
                                  const float* __restrict__ bias,
                                  uint16_t* __restrict__ dst) {
  uint16_t scale_bits;
  std::memcpy(&scale_bits, src, sizeof(scale_bits));
  const float scale = fp16_bits_to_f32(scale_bits);
  const uint8_t* sym = src + 2;  // 160 bytes = 80 uint16 words little-endian

#if defined(__AVX2__) && defined(__F16C__)
  const __m256 vscale = _mm256_set1_ps(scale);
  uint32_t prev = sym[kRowDim - 1];
  for (int d = 0; d < kRowDim; d += 8) {
    uint32_t s0 = sym[d + 0];
    uint32_t s1 = sym[d + 1];
    uint32_t s2 = sym[d + 2];
    uint32_t s3 = sym[d + 3];
    uint32_t s4 = sym[d + 4];
    uint32_t s5 = sym[d + 5];
    uint32_t s6 = sym[d + 6];
    uint32_t s7 = sym[d + 7];

    float c0 = cb[(prev << 8) | s0];
    float c1 = cb[(s0 << 8) | s1];
    float c2 = cb[(s1 << 8) | s2];
    float c3 = cb[(s2 << 8) | s3];
    float c4 = cb[(s3 << 8) | s4];
    float c5 = cb[(s4 << 8) | s5];
    float c6 = cb[(s5 << 8) | s6];
    float c7 = cb[(s6 << 8) | s7];
    prev = s7;

    __m256 vc = _mm256_set_ps(c7, c6, c5, c4, c3, c2, c1, c0);
    __m256 vb = _mm256_loadu_ps(bias + d);
    // Separate mul + add (no FMA) to stay 100% bit-exact with PyTorch fp32 path.
    __m256 v = _mm256_add_ps(_mm256_mul_ps(vc, vscale), vb);
    __m128i vh = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), vh);
  }
#else
  uint32_t prev = sym[kRowDim - 1];
  for (int d = 0; d < kRowDim; ++d) {
    uint32_t cur = sym[d];
    float v = cb[(prev << 8) | cur] * scale + bias[d];
    dst[d] = f32_to_fp16_bits(v);
    prev = cur;
  }
#endif
}

inline void decode_trellis_row_generic(const uint8_t* __restrict__ src, int K,
                                       const float* __restrict__ cb,
                                       const float* __restrict__ bias,
                                       uint16_t* __restrict__ dst) {
  uint16_t scale_bits;
  std::memcpy(&scale_bits, src, sizeof(scale_bits));
  const float scale = fp16_bits_to_f32(scale_bits);
  const uint16_t* stream = reinterpret_cast<const uint16_t*>(src + 2);
  const int words = (kRowDim * K) / 16;
  const uint32_t mask = (1u << K) - 1u;

  uint16_t syms[kRowDim];
  for (int d = 0; d < kRowDim; ++d) {
    int bit = d * K;
    int widx = bit >> 4;
    int shift = bit & 15;
    uint32_t win = static_cast<uint32_t>(stream[widx]) |
                   (static_cast<uint32_t>(stream[(widx + 1) % words]) << 16);
    syms[d] = static_cast<uint16_t>((win >> shift) & mask);
  }
  const int span = (15 + K) / K;
  for (int d = 0; d < kRowDim; ++d) {
    uint32_t state = 0;
    for (int j = 0; j < span; ++j) {
      int idx = d - j;
      if (idx < 0) idx += kRowDim;
      state |= static_cast<uint32_t>(syms[idx]) << (j * K);
    }
    state &= 0xFFFFu;
    dst[d] = f32_to_fp16_bits(cb[state] * scale + bias[d]);
  }
}

inline void decode_trellis_row(const uint8_t* __restrict__ src, int K,
                               const float* __restrict__ cb,
                               const float* __restrict__ bias,
                               uint16_t* __restrict__ dst) {
  if (K == 8) {
    decode_trellis_row_k8(src, cb, bias, dst);
  } else {
    decode_trellis_row_generic(src, K, cb, bias, dst);
  }
}

class DecodedRowCache {
 public:
  DecodedRowCache(int64_t capacity_rows) {
    sets_ = capacity_rows / kWays;
    if (sets_ <= 0) return;
    tags_.assign(sets_ * kWays, -1);
    stamps_.assign(sets_ * kWays, 0);
    data_.reset(new uint8_t[sets_ * kWays * kOutRowBytes]);
  }

  bool enabled() const { return sets_ > 0; }

  const uint8_t* find(int64_t row) {
    int64_t base = set_of(row) * kWays;
    for (int64_t way = 0; way < kWays; ++way) {
      if (tags_[base + way] == row) {
        stamps_[base + way] = ++clock_;
        return data_.get() + (base + way) * kOutRowBytes;
      }
    }
    return nullptr;
  }

  bool contains(int64_t row) const {
    int64_t base = set_of(row) * kWays;
    for (int64_t way = 0; way < kWays; ++way) {
      if (tags_[base + way] == row) return true;
    }
    return false;
  }

  void insert(int64_t row, const uint8_t* bytes) {
    int64_t base = set_of(row) * kWays;
    int64_t victim = base;
    for (int64_t way = 0; way < kWays; ++way) {
      if (tags_[base + way] == row) {
        stamps_[base + way] = ++clock_;
        return;
      }
      if (tags_[base + way] < 0) {
        victim = base + way;
        break;
      }
      if (stamps_[base + way] < stamps_[victim]) victim = base + way;
    }
    tags_[victim] = row;
    stamps_[victim] = ++clock_;
    std::memcpy(data_.get() + victim * kOutRowBytes, bytes, kOutRowBytes);
  }

 private:
  int64_t set_of(int64_t row) const {
    uint64_t mixed = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ull;
    return static_cast<int64_t>((mixed >> 17) % static_cast<uint64_t>(sets_));
  }

  int64_t sets_ = 0;
  uint64_t clock_ = 0;
  std::vector<int64_t> tags_;
  std::vector<uint64_t> stamps_;
  std::unique_ptr<uint8_t[]> data_;
};

struct TrellisLaneConfig {
  torch::Tensor request_owner;
  torch::Tensor ring_owner;
  int64_t* request;
  int64_t max_reqs;
  int64_t max_tokens;
  std::vector<const uint8_t*> shards;
  int64_t shard_rows;
  int64_t src_row_bytes;
  int64_t num_rows;
  int K;
  float head_bias[kHeads][kRowDim];
  uint64_t multipliers[3];
  int64_t sizes[kHeads];
  int64_t offsets[kHeads];
  int64_t eos;
  std::vector<uint8_t*> results;
  std::vector<int32_t*> flags;
  int64_t idle_spin_us;
  bool clamp_tokens;
  const int64_t* ring = nullptr;
  int64_t ring_reqs = 0;
  int64_t ring_spec = 0;
  int num_threads = 16;
};

class TrellisLane {
 public:
  TrellisLane(TrellisLaneConfig config, int64_t cache_rows)
      : config_(std::move(config)),
        cb_(get_mul1_codebook_f32()),
        cache_(cache_rows),
        pool_(config_.num_threads) {
    rows_.resize(config_.max_tokens * kHeads);
    misses_.reserve(config_.max_tokens * kHeads);
    for (auto& value : stats_) value.store(0);
    last_seq_ = load_acquire(&config_.request[0]);
    thread_ = std::thread([this] { run(); });
  }

  ~TrellisLane() {
    stop_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
  }

  void stats(int64_t* out) const {
    for (int64_t i = 0; i < kStats; ++i) out[i] = stats_[i].load();
  }

 private:
  static int64_t load_acquire(const int64_t* address) {
    return __atomic_load_n(address, __ATOMIC_ACQUIRE);
  }

  const uint8_t* src_row_ptr(int64_t row) const {
    return config_.shards[row / config_.shard_rows] +
           (row % config_.shard_rows) * config_.src_row_bytes;
  }

  void run() {
#ifdef __linux__
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
#endif
    int64_t idle_since = now_ns();
    uint64_t spins = 0;
    while (!stop_.load(std::memory_order_acquire)) {
      int64_t seq = load_acquire(&config_.request[0]);
      if (seq != last_seq_) {
        last_seq_ = seq;
        int64_t error = serve();
        if (error != kOk) {
          stats_[kError].store(error);
          return;
        }
        idle_since = now_ns();
        continue;
      }
      if (config_.ring != nullptr && prefetch_drafts()) {
        idle_since = now_ns();
        continue;
      }
      if ((++spins & 63) != 0) {
        cpu_relax();
        continue;
      }
      if (now_ns() - idle_since > config_.idle_spin_us * 1000) {
#ifdef __linux__
        timespec pause{0, 20000};
        nanosleep(&pause, nullptr);
#else
        std::this_thread::yield();
#endif
      }
    }
  }

  int64_t serve() {
    const int64_t start = now_ns();
    const int64_t* request = config_.request;
    const int64_t num_tokens = request[1];
    const int64_t num_reqs = request[2];
    if (num_tokens <= 0 || num_tokens > config_.max_tokens || num_reqs <= 0 ||
        num_reqs > config_.max_reqs) {
      return kBadRequest;
    }
    const int64_t* starts = request + kHeader;
    const int64_t* context = starts + config_.max_reqs + 1;
    const int64_t* tokens = context + config_.max_reqs * 2;
    hash(tokens, starts, context, num_tokens, num_reqs);
    if (config_.ring != nullptr)
      check_window(tokens, starts, context, num_reqs);
    __atomic_store_n(&config_.request[4], last_seq_, __ATOMIC_RELEASE);
    const int64_t hashed = now_ns();

    for (int32_t* flag : config_.flags) {
      while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0) {
        if (stop_.load(std::memory_order_acquire)) return kOk;
        cpu_relax();
      }
    }
    const int64_t reset = now_ns();

    int64_t error = gather_and_decode(num_tokens);
    if (error != kOk) return error;

    // Fan-out decoded FP16 results to other TP ranks (parallel for large batches)
    const int64_t total_bytes = num_tokens * kHeads * kOutRowBytes;
    const size_t n_res = config_.results.size();
    if (n_res > 1) {
      if (total_bytes >= 262144) {
        const uint8_t* src0 = config_.results[0];
        const int64_t n_chunks = 64;
        pool_.parallel_for(n_chunks, std::min(pool_.size(), 12),
                           [&](int64_t c0, int64_t c1) {
          int64_t b0 = (c0 * total_bytes) / n_chunks;
          int64_t b1 = (c1 * total_bytes) / n_chunks;
          int64_t len = b1 - b0;
          for (size_t r = 1; r < n_res; ++r) {
            std::memcpy(config_.results[r] + b0, src0 + b0, len);
          }
        });
      } else {
        for (size_t r = 1; r < n_res; ++r) {
          std::memcpy(config_.results[r], config_.results[0], total_bytes);
        }
      }
    }
    for (int32_t* flag : config_.flags) {
      __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
    }
    const int64_t done = now_ns();
    stats_[kRequests].fetch_add(1);
    stats_[kRows].fetch_add(num_tokens * kHeads);
    stats_[kHashNs].fetch_add(hashed - start);
    stats_[kResetWaitNs].fetch_add(reset - hashed);
    stats_[kLookupNs].fetch_add(done - reset);
    stats_[kTotalNs].fetch_add(done - start);
    if (done - start > stats_[kMaxNs].load())
      stats_[kMaxNs].store(done - start);
    stats_[kLastSeq].store(last_seq_);
    return kOk;
  }

  void hash_position(uint64_t current, int64_t previous_value,
                     int64_t previous2_value, int64_t* out) const {
    const int64_t eos = config_.eos;
    const uint64_t* m = config_.multipliers;
    uint64_t previous = static_cast<uint64_t>(previous_value);
    uint64_t previous2 =
        static_cast<uint64_t>(previous_value == eos ? eos : previous2_value);
    uint64_t mixed2 = (current * m[0]) ^ (previous * m[1]);
    uint64_t mixed3 = mixed2 ^ (previous2 * m[2]);
    for (int64_t h = 0; h < 8; ++h) {
      out[h] = python_mod(mixed2, config_.sizes[h]) + config_.offsets[h];
    }
    for (int64_t h = 8; h < kHeads; ++h) {
      out[h] = python_mod(mixed3, config_.sizes[h]) + config_.offsets[h];
    }
  }

  // Strictly online prefetch for real drafted tokens published in DraftTokenRing:
  // 1) Issue non-blocking MADV_WILLNEED for cold pages
  // 2) Pre-decode uncached draft rows into DecodedRowCache, yielding immediately
  //    if a real verify request arrives.
  bool prefetch_drafts() {
    const int64_t* ring = config_.ring;
    const int64_t round = __atomic_load_n(&ring[0], __ATOMIC_ACQUIRE);
    const int64_t valid = __atomic_load_n(&ring[1], __ATOMIC_ACQUIRE);
    if (round == 0) return false;
    if (round != ring_round_) {
      ring_round_ = round;
      ring_done_ = 0;
    }
    const int64_t limit = std::min<int64_t>(valid, config_.ring_spec + 1);
    const int64_t num_reqs = ring[2];
    if (limit <= ring_done_ || num_reqs <= 0 || num_reqs > config_.ring_reqs) {
      return false;
    }
    const int64_t* context = ring + kHeader;
    const int64_t* drafts = context + config_.ring_reqs * 3;
    int64_t rows[kHeads];
    int64_t pages = 0;
    prefetch_todo_.clear();
#ifdef __linux__
    static const uintptr_t page =
        static_cast<uintptr_t>(sysconf(_SC_PAGE_SIZE));
#endif
    for (int64_t r = 0; r < num_reqs; ++r) {
      auto token = [&](int64_t index) -> int64_t {
        return index < 3 ? context[r * 3 + index]
                         : drafts[r * config_.ring_spec + index - 3];
      };
      for (int64_t p = ring_done_; p < limit; ++p) {
        hash_position(static_cast<uint64_t>(token(p + 2)), token(p + 1),
                      token(p), rows);
        for (int64_t h = 0; h < kHeads; ++h) {
          int64_t row = rows[h];
          if (row < 0 || row >= config_.num_rows) continue;
          if (cache_.enabled() && cache_.contains(row)) continue;
          prefetch_todo_.push_back({row, static_cast<int>(h)});
#ifdef __linux__
          uintptr_t address = reinterpret_cast<uintptr_t>(src_row_ptr(row));
          uintptr_t first = address / page * page;
          uintptr_t last = (address + config_.src_row_bytes - 1) / page * page;
          for (uintptr_t q = first; q <= last; q += page) {
            unsigned char resident = 0;
            if (mincore(reinterpret_cast<void*>(q), page, &resident) == 0 &&
                !(resident & 1)) {
              madvise(reinterpret_cast<void*>(q), page, MADV_WILLNEED);
              ++pages;
            }
          }
#endif
        }
      }
    }
    stats_[kPrefetchPositions].fetch_add((limit - ring_done_) * num_reqs);
    stats_[kPrefetchPages].fetch_add(pages);
    ring_done_ = limit;

    // Pre-decode drafted rows into DecodedRowCache in parallel chunks while
    // GPU is busy, yielding immediately if a real verify request arrives.
    if (cache_.enabled() && !prefetch_todo_.empty()) {
      const size_t n = prefetch_todo_.size();
      if (prefetch_buf_.size() < n * kRowDim) {
        prefetch_buf_.resize(n * kRowDim);
      }
      // Decode in chunks of 128 rows across threads so cold NVMe faults overlap
      // while keeping worst-case preemption latency under ~0.5 ms.
      constexpr size_t kChunk = 128;
      for (size_t base = 0; base < n; base += kChunk) {
        if (load_acquire(&config_.request[0]) != last_seq_) break;
        const size_t cnt = std::min(kChunk, n - base);
        int nt = cnt >= 32 ? std::min(pool_.size(), 8) : 1;
        pool_.parallel_for(static_cast<int64_t>(cnt), nt,
                           [&](int64_t a, int64_t b) {
          for (int64_t j = a; j < b; ++j) {
            const auto& item = prefetch_todo_[base + j];
            decode_trellis_row(src_row_ptr(item.row), config_.K, cb_,
                               config_.head_bias[item.head],
                               prefetch_buf_.data() + (base + j) * kRowDim);
          }
        });
        for (size_t j = 0; j < cnt; ++j) {
          const auto& item = prefetch_todo_[base + j];
          cache_.insert(
              item.row,
              reinterpret_cast<const uint8_t*>(
                  prefetch_buf_.data() + (base + j) * kRowDim));
        }
      }
    }
    return true;
  }

  void hash(const int64_t* tokens, const int64_t* starts,
            const int64_t* context, int64_t num_tokens, int64_t num_reqs) {
    const int64_t eos = config_.eos;
    int64_t max_seq = 1;
    for (int64_t r = 0; r < num_reqs; ++r) {
      max_seq = std::max(max_seq, starts[r + 1] - starts[r]);
    }
    const int64_t num_valid = std::min(starts[num_reqs], num_tokens);
    auto token_at = [&](int64_t req, int64_t index) -> int64_t {
      if (index < 2) return context[req * 2 + index];
      int64_t begin = std::min(starts[req], num_valid);
      int64_t end = std::min(starts[req + 1], num_valid);
      int64_t position = begin + index - 2;
      if (position < end) {
        return config_.clamp_tokens ? std::max<int64_t>(tokens[position], 0)
                                    : tokens[position];
      }
      return eos;
    };
    int64_t req = 0;
    for (int64_t pos = 0; pos < num_tokens; ++pos) {
      while (req + 1 < num_reqs && pos >= starts[req + 1]) ++req;
      int64_t col =
          std::min(std::max<int64_t>(pos - starts[req], 0), max_seq - 1);
      hash_position(static_cast<uint64_t>(token_at(req, col + 2)),
                    token_at(req, col + 1), token_at(req, col),
                    rows_.data() + pos * kHeads);
    }
  }

  void check_window(const int64_t* tokens, const int64_t* starts,
                    const int64_t* context, int64_t num_reqs) {
    const int64_t* ring = config_.ring;
    if (ring[2] != num_reqs) return;
    const int64_t window = config_.ring_spec + 1;
    const int64_t* ring_context = ring + kHeader;
    const int64_t* drafts = ring_context + config_.ring_reqs * 3;
    for (int64_t r = 0; r < num_reqs; ++r) {
      if (starts[r + 1] - starts[r] != window) continue;
      stats_[kWindowChecked].fetch_add(1);
      bool same = ring_context[r * 3] == context[r * 2] &&
                  ring_context[r * 3 + 1] == context[r * 2 + 1] &&
                  ring_context[r * 3 + 2] == tokens[starts[r]];
      for (int64_t k = 1; same && k < window; ++k) {
        same = drafts[r * config_.ring_spec + k - 1] == tokens[starts[r] + k];
      }
      if (same) stats_[kWindowMatched].fetch_add(1);
    }
  }

  int64_t gather_and_decode(int64_t num_tokens) {
    const int64_t count = num_tokens * kHeads;
    uint8_t* out = config_.results[0];
    misses_.clear();
    for (int64_t i = 0; i < count; ++i) {
      int64_t row = rows_[i];
      if (row < 0 || row >= config_.num_rows) return kBadRequest;
      const uint8_t* cached = cache_.enabled() ? cache_.find(row) : nullptr;
      if (cached != nullptr) {
        std::memcpy(out + i * kOutRowBytes, cached, kOutRowBytes);
      } else {
        misses_.push_back(i);
      }
    }
    const int64_t n_miss = static_cast<int64_t>(misses_.size());
    stats_[kHits].fetch_add(count - n_miss);
    stats_[kMisses].fetch_add(n_miss);
    if (n_miss == 0) return kOk;

#ifdef __linux__
    static const uintptr_t page =
        static_cast<uintptr_t>(sysconf(_SC_PAGE_SIZE));
    auto issue_madvise = [&](int64_t m0, int64_t m1) {
      int64_t local_cold = 0;
      for (int64_t m = m0; m < m1; ++m) {
        int64_t row = rows_[misses_[m]];
        uintptr_t address = reinterpret_cast<uintptr_t>(src_row_ptr(row));
        uintptr_t first = address / page * page;
        uintptr_t last = (address + config_.src_row_bytes - 1) / page * page;
        for (uintptr_t p = first; p <= last; p += page) {
          unsigned char resident = 0;
          if (mincore(reinterpret_cast<void*>(p), page, &resident) == 0 &&
              !(resident & 1)) {
            madvise(reinterpret_cast<void*>(p), page, MADV_WILLNEED);
            ++local_cold;
          }
        }
      }
      if (local_cold > 0) stats_[kColdPages].fetch_add(local_cold);
    };
    if (n_miss >= 1024) {
      pool_.parallel_for(n_miss, std::min(pool_.size(), 8), issue_madvise);
    } else {
      issue_madvise(0, n_miss);
    }
#endif

    // Parallel AVX2+F16C trellis decode directly into results[0]
    int active_threads = 1;
    if (n_miss >= 512) {
      active_threads = pool_.size();
    } else if (n_miss >= 64) {
      active_threads = std::min(pool_.size(), 8);
    } else if (n_miss >= 16) {
      active_threads = std::min(pool_.size(), 4);
    }
    pool_.parallel_for(n_miss, active_threads, [&](int64_t m0, int64_t m1) {
      for (int64_t m = m0; m < m1; ++m) {
        int64_t idx = misses_[m];
        int64_t row = rows_[idx];
        int head = static_cast<int>(idx & (kHeads - 1));
        uint16_t* dst =
            reinterpret_cast<uint16_t*>(out + idx * kOutRowBytes);
        decode_trellis_row(src_row_ptr(row), config_.K, cb_,
                           config_.head_bias[head], dst);
      }
    });

    // Populate decoded row cache for future steps (fast memcpy from out)
    if (cache_.enabled()) {
      for (int64_t m = 0; m < n_miss; ++m) {
        int64_t idx = misses_[m];
        cache_.insert(rows_[idx], out + idx * kOutRowBytes);
      }
    }
    return kOk;
  }

  struct PrefetchItem {
    int64_t row;
    int head;
  };

  TrellisLaneConfig config_;
  const float* cb_;
  DecodedRowCache cache_;
  MiniPool pool_;
  std::vector<int64_t> rows_;
  std::vector<int64_t> misses_;
  std::vector<PrefetchItem> prefetch_todo_;
  std::vector<uint16_t> prefetch_buf_;
  int64_t last_seq_ = 0;
  int64_t ring_round_ = 0;
  int64_t ring_done_ = 0;
  std::atomic<int64_t> stats_[kStats];
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

std::mutex trellis_lanes_mutex;
int64_t next_trellis_lane = 1;
std::unordered_map<int64_t, std::unique_ptr<TrellisLane>> trellis_lanes;

}  // namespace

int64_t ple_fast_lane_trellis_start(
    torch::Tensor request, int64_t max_reqs, int64_t max_tokens,
    std::vector<int64_t> shard_ptrs, int64_t shard_rows, int64_t src_row_bytes,
    int64_t num_rows, int64_t K, torch::Tensor head_bias,
    std::vector<int64_t> multipliers, std::vector<int64_t> sizes,
    std::vector<int64_t> offsets, int64_t eos, std::vector<int64_t> result_ptrs,
    std::vector<int64_t> flag_ptrs, int64_t cache_bytes, int64_t idle_spin_us,
    bool clamp_tokens, std::optional<torch::Tensor> draft_ring,
    int64_t ring_reqs, int64_t ring_spec, int64_t num_threads) {
  TORCH_CHECK(request.device().is_cpu() && request.scalar_type() == at::kLong &&
                  request.is_contiguous(),
              "PLE trellis fast lane request must be a contiguous CPU int64 tensor");
  TORCH_CHECK(max_reqs > 0 && max_tokens > 0 && shard_rows > 0 &&
                  src_row_bytes > 2 && num_rows > 0,
              "PLE trellis fast lane dimensions must be positive");
  TORCH_CHECK(K >= 2 && K <= 8 && (kRowDim * K) % 16 == 0,
              "PLE trellis fast lane unsupported K=", K);
  TORCH_CHECK(src_row_bytes == (1 + (kRowDim * K) / 16) * 2,
              "PLE trellis fast lane src_row_bytes mismatch");
  TORCH_CHECK(!shard_ptrs.empty() &&
                  static_cast<int64_t>(shard_ptrs.size()) >=
                      (num_rows + shard_rows - 1) / shard_rows,
              "PLE trellis fast lane shards must cover every row");
  for (int64_t p : shard_ptrs) {
    TORCH_CHECK(p != 0, "PLE trellis fast lane shard pointer is null");
  }
  TORCH_CHECK(head_bias.device().is_cpu() && head_bias.dim() == 2 &&
                  head_bias.size(0) == kHeads && head_bias.size(1) == kRowDim,
              "PLE trellis fast lane head_bias must be CPU [16, 160]");
  TORCH_CHECK(multipliers.size() == 3 && sizes.size() == kHeads &&
                  offsets.size() == kHeads,
              "PLE trellis fast lane supports 16-head trigram tables");
  TORCH_CHECK(!result_ptrs.empty() && result_ptrs.size() == flag_ptrs.size(),
              "PLE trellis fast lane needs one result buffer per flag");

  TrellisLaneConfig config;
  config.request_owner = request;
  config.request = request.data_ptr<int64_t>();
  config.max_reqs = max_reqs;
  config.max_tokens = max_tokens;
  for (int64_t p : shard_ptrs) {
    config.shards.push_back(reinterpret_cast<const uint8_t*>(p));
  }
  config.shard_rows = shard_rows;
  config.src_row_bytes = src_row_bytes;
  config.num_rows = num_rows;
  config.K = static_cast<int>(K);

  auto bias_f32 = head_bias.to(torch::kFloat32).contiguous();
  std::memcpy(config.head_bias, bias_f32.data_ptr<float>(),
              sizeof(config.head_bias));

  for (int i = 0; i < 3; ++i) {
    config.multipliers[i] = static_cast<uint64_t>(multipliers[i]);
  }
  for (int64_t h = 0; h < kHeads; ++h) {
    TORCH_CHECK(sizes[h] > 0, "PLE head sizes must be positive");
    config.sizes[h] = sizes[h];
    config.offsets[h] = offsets[h];
  }
  config.eos = eos;
  for (size_t i = 0; i < result_ptrs.size(); ++i) {
    TORCH_CHECK(result_ptrs[i] != 0 && flag_ptrs[i] != 0,
                "PLE trellis fast lane result/flag pointer is null");
    config.results.push_back(reinterpret_cast<uint8_t*>(result_ptrs[i]));
    config.flags.push_back(reinterpret_cast<int32_t*>(flag_ptrs[i]));
  }
  config.idle_spin_us = std::max<int64_t>(idle_spin_us, 0);
  config.clamp_tokens = clamp_tokens;
  if (draft_ring.has_value() && ring_reqs > 0 && ring_spec > 0) {
    const torch::Tensor& ring = *draft_ring;
    TORCH_CHECK(ring.device().is_cpu() && ring.scalar_type() == at::kLong &&
                    ring.is_contiguous() &&
                    ring.numel() >= kHeader + ring_reqs * (3 + ring_spec),
                "PLE trellis draft ring must be a large enough CPU int64 tensor");
    config.ring_owner = ring;
    config.ring = ring.data_ptr<int64_t>();
    config.ring_reqs = ring_reqs;
    config.ring_spec = ring_spec;
  }
  config.num_threads = static_cast<int>(std::clamp<int64_t>(num_threads, 1, 32));

  std::lock_guard<std::mutex> guard(trellis_lanes_mutex);
  int64_t handle = next_trellis_lane++;
  int64_t cache_rows = std::max<int64_t>(cache_bytes, 0) / kOutRowBytes;
  trellis_lanes.emplace(
      handle, std::make_unique<TrellisLane>(std::move(config), cache_rows));
  return handle;
}

torch::Tensor ple_fast_lane_trellis_stats(int64_t handle) {
  auto out = torch::zeros({kStats}, torch::kLong);
  std::lock_guard<std::mutex> guard(trellis_lanes_mutex);
  auto it = trellis_lanes.find(handle);
  TORCH_CHECK(it != trellis_lanes.end(), "Unknown PLE trellis fast lane handle");
  it->second->stats(out.data_ptr<int64_t>());
  return out;
}

void ple_fast_lane_trellis_stop(int64_t handle) {
  std::unique_ptr<TrellisLane> lane;
  {
    std::lock_guard<std::mutex> guard(trellis_lanes_mutex);
    auto it = trellis_lanes.find(handle);
    if (it == trellis_lanes.end()) return;
    lane = std::move(it->second);
    trellis_lanes.erase(it);
  }
}

// Direct synchronous multi-threaded CPU batch decoder (also accelerates
// NgramTrellisRowReader.lookup fallback & enables direct unit verification).
torch::Tensor exl3_ngram_trellis_decode_rows_cpu(
    std::vector<int64_t> shard_ptrs, int64_t shard_rows, int64_t src_row_bytes,
    int64_t num_rows, int64_t K, torch::Tensor head_bias,
    torch::Tensor head_offsets, torch::Tensor row_ids, int64_t num_threads) {
  auto ids = row_ids.to(torch::kLong).contiguous().reshape({-1});
  const int64_t N = ids.numel();
  auto out = torch::empty({N, kRowDim}, torch::kFloat16);
  if (N == 0) return out;

  TORCH_CHECK(head_bias.device().is_cpu() && head_bias.dim() == 2 &&
                  head_bias.size(1) == kRowDim,
              "head_bias must be CPU [H, 160]");
  TORCH_CHECK(head_offsets.device().is_cpu() &&
                  head_offsets.numel() == head_bias.size(0),
              "head_offsets must match head_bias.size(0)");
  auto bias_f32 = head_bias.to(torch::kFloat32).contiguous();
  auto offs_i64 = head_offsets.to(torch::kLong).contiguous();
  const int64_t num_heads = bias_f32.size(0);
  const float* bias_ptr = bias_f32.data_ptr<float>();
  const int64_t* offs_ptr = offs_i64.data_ptr<int64_t>();
  const int64_t* id_ptr = ids.data_ptr<int64_t>();
  uint16_t* dst_ptr = reinterpret_cast<uint16_t*>(out.data_ptr<at::Half>());
  const float* cb = get_mul1_codebook_f32();
  const int Ki = static_cast<int>(K);

  std::vector<const uint8_t*> shards;
  shards.reserve(shard_ptrs.size());
  for (int64_t p : shard_ptrs) {
    shards.push_back(reinterpret_cast<const uint8_t*>(p));
  }

  auto decode_slice = [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
      int64_t row = id_ptr[i];
      TORCH_CHECK(row >= 0 && row < num_rows, "row id out of range: ", row);
      const uint8_t* src =
          shards[row / shard_rows] + (row % shard_rows) * src_row_bytes;
      // Find head via upper_bound - 1
      int64_t lo = 0, hi = num_heads;
      while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (offs_ptr[mid] <= row) lo = mid + 1;
        else hi = mid;
      }
      int64_t head = std::max<int64_t>(0, lo - 1);
      decode_trellis_row(src, Ki, cb, bias_ptr + head * kRowDim,
                         dst_ptr + i * kRowDim);
    }
  };

  int nt = static_cast<int>(std::clamp<int64_t>(num_threads, 1, 32));
  if (nt <= 1 || N < 128) {
    decode_slice(0, N);
  } else {
    static MiniPool sync_pool(16);
    sync_pool.parallel_for(N, std::min(nt, sync_pool.size()), decode_slice);
  }
  return out;
}

#ifdef EXL3_PLE_FAST_LANE_STANDALONE
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "ple_fast_lane_trellis_start(Tensor request, int max_reqs, "
      "int max_tokens, int[] shard_ptrs, int shard_rows, int src_row_bytes, "
      "int num_rows, int K, Tensor head_bias, int[] multipliers, int[] sizes, "
      "int[] offsets, int eos, int[] result_ptrs, int[] flag_ptrs, "
      "int cache_bytes, int idle_spin_us, bool clamp_tokens, "
      "Tensor? draft_ring, int ring_reqs, int ring_spec, "
      "int num_threads=16) -> int");
  ops.impl("ple_fast_lane_trellis_start", torch::kCPU,
           &ple_fast_lane_trellis_start);
  ops.def("ple_fast_lane_trellis_stats(int handle) -> Tensor");
  ops.impl("ple_fast_lane_trellis_stats", &ple_fast_lane_trellis_stats);
  ops.def("ple_fast_lane_trellis_stop(int handle) -> ()");
  ops.impl("ple_fast_lane_trellis_stop", &ple_fast_lane_trellis_stop);
  ops.def(
      "exl3_ngram_trellis_decode_rows_cpu(int[] shard_ptrs, int shard_rows, "
      "int src_row_bytes, int num_rows, int K, Tensor head_bias, "
      "Tensor head_offsets, Tensor row_ids, int num_threads=16) -> Tensor");
  ops.impl("exl3_ngram_trellis_decode_rows_cpu", torch::kCPU,
           &exl3_ngram_trellis_decode_rows_cpu);
}
#endif
