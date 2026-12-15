// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Raw VRAM, Async Memcpy/Memset & 256B Best-Fit VRAM Pool.
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {

constexpr size_t kMinVramAlign = 256;

constexpr bool is_power_of_two(size_t x) noexcept {
  return x != 0 && (x & (x - 1)) == 0;
}

constexpr size_t align_up(size_t val, size_t alignment) noexcept {
  return (val + (alignment - 1)) & ~(alignment - 1);
}

struct LiveBlock {
  size_t offset = 0;
  size_t size = 0;
};

}  // namespace

struct OnecatVramPoolImpl {
  int32_t device_id = -1;
  uint8_t* base_ptr = nullptr;
  size_t capacity_bytes = 0;
  size_t allocated_bytes = 0;
  size_t peak_bytes = 0;

  std::mutex mu;
  // Offset -> block size (sorted by address for O(log N) neighbor coalescing).
  std::map<size_t, size_t> free_by_offset;
  // Block size -> offset (sorted by size for O(log N) best-fit lookup).
  std::multimap<size_t, size_t> free_by_size;
  std::unordered_map<void*, LiveBlock> live_blocks;

  ~OnecatVramPoolImpl() {
    if (base_ptr != nullptr && device_id >= 0) {
      onecat::detail::ScopedDevice sd(device_id);
      (void)cudaFree(base_ptr);
      base_ptr = nullptr;
    }
  }

  void erase_size_entry(size_t sz, size_t off) {
    auto range = free_by_size.equal_range(sz);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second == off) {
        free_by_size.erase(it);
        return;
      }
    }
  }

  void insert_free_block(size_t off, size_t sz) {
    if (sz == 0) {
      return;
    }
    free_by_offset.emplace(off, sz);
    free_by_size.emplace(sz, off);
  }
};

extern "C" {

OnecatStatus onecat_vram_alloc(OnecatSession sess, size_t nbytes,
                               void** out_ptr) {
  if (!sess || !out_ptr) {
    onecat::detail::set_last_error(
        "onecat_vram_alloc: sess or out_ptr is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_device(sess));
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaMalloc(out_ptr, nbytes));
  return ONECAT_OK;
}

void onecat_vram_free(OnecatSession sess, void* ptr) {
  if (!ptr) {
    return;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_device(sess));
  (void)cudaFree(ptr);
}

OnecatStatus onecat_memcpy_h2d_async(void* dst_dev, const void* src_host,
                                     size_t nbytes, OnecatStream stream) {
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev || !src_host) {
    onecat::detail::set_last_error(
        "onecat_memcpy_h2d_async: dst_dev or src_host is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, nbytes,
                                    cudaMemcpyHostToDevice,
                                    onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_memcpy_d2h_async(void* dst_host, const void* src_dev,
                                     size_t nbytes, OnecatStream stream) {
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_host || !src_dev) {
    onecat::detail::set_last_error(
        "onecat_memcpy_d2h_async: dst_host or src_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_host, src_dev, nbytes,
                                    cudaMemcpyDeviceToHost,
                                    onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_memcpy_d2d_async(void* dst_dev, const void* src_dev,
                                     size_t nbytes, OnecatStream stream) {
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev || !src_dev) {
    onecat::detail::set_last_error(
        "onecat_memcpy_d2d_async: dst_dev or src_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_dev, nbytes,
                                    cudaMemcpyDeviceToDevice,
                                    onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_memset_async(void* dst_dev, int32_t value, size_t nbytes,
                                 OnecatStream stream) {
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev) {
    onecat::detail::set_last_error("onecat_memset_async: dst_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaMemsetAsync(dst_dev, static_cast<int>(value), nbytes,
                                    onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_vram_pool_create(OnecatSession sess, size_t capacity_bytes,
                                     OnecatVramPool* out_pool) {
  if (!sess || !out_pool || capacity_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_create: invalid argument (sess=%p, capacity=%zu)",
        static_cast<void*>(sess), capacity_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_pool = nullptr;

  if (capacity_bytes > SIZE_MAX - kMinVramAlign) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_create: capacity_bytes overflow (%zu)",
        capacity_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t aligned_cap = align_up(capacity_bytes, kMinVramAlign);
  const int dev_id = onecat::detail::unwrap_device(sess);

  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatVramPoolImpl> impl(new (std::nothrow)
                                               OnecatVramPoolImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_vram_pool_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = dev_id;
  impl->capacity_bytes = aligned_cap;

  void* raw_ptr = nullptr;
  ONECAT_CUDA_CHECK(cudaMalloc(&raw_ptr, aligned_cap));
  impl->base_ptr = static_cast<uint8_t*>(raw_ptr);
  impl->insert_free_block(0, aligned_cap);

  *out_pool = impl.release();
  return ONECAT_OK;
}

void onecat_vram_pool_destroy(OnecatVramPool pool) { delete pool; }

OnecatStatus onecat_vram_pool_alloc(OnecatVramPool pool, size_t nbytes,
                                    size_t alignment, void** out_ptr) {
  if (!pool || !out_ptr) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_alloc: pool or out_ptr is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;

  if (alignment != 0 && !is_power_of_two(alignment)) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_alloc: alignment %zu must be 0 or power of two",
        alignment);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (nbytes > pool->capacity_bytes) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_alloc: requested %zu bytes exceeds pool capacity %zu",
        nbytes, pool->capacity_bytes);
    return ONECAT_ERR_OOM;
  }

  const size_t eff_align = std::max<size_t>(kMinVramAlign, alignment);
  const size_t need = align_up(nbytes, kMinVramAlign);
  if (need > pool->capacity_bytes) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_alloc: aligned request %zu exceeds pool capacity %zu",
        need, pool->capacity_bytes);
    return ONECAT_ERR_OOM;
  }

  std::lock_guard<std::mutex> lock(pool->mu);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(pool->base_ptr);

  for (auto it = pool->free_by_size.lower_bound(need);
       it != pool->free_by_size.end(); ++it) {
    const size_t blk_size = it->first;
    const size_t blk_off = it->second;

    const uintptr_t raw_addr = base_addr + blk_off;
    const uintptr_t aligned_addr =
        (raw_addr + (eff_align - 1)) & ~(static_cast<uintptr_t>(eff_align) - 1);
    const size_t lead_pad = static_cast<size_t>(aligned_addr - raw_addr);
    if (lead_pad > blk_size || (blk_size - lead_pad) < need) {
      continue;
    }

    const size_t alloc_off = blk_off + lead_pad;
    const size_t tail_off = alloc_off + need;
    const size_t blk_end = blk_off + blk_size;

    pool->free_by_offset.erase(blk_off);
    pool->free_by_size.erase(it);

    if (lead_pad > 0) {
      pool->insert_free_block(blk_off, lead_pad);
    }
    if (blk_end > tail_off) {
      pool->insert_free_block(tail_off, blk_end - tail_off);
    }

    void* ptr = pool->base_ptr + alloc_off;
    pool->live_blocks.emplace(ptr, LiveBlock{alloc_off, need});
    pool->allocated_bytes += need;
    if (pool->allocated_bytes > pool->peak_bytes) {
      pool->peak_bytes = pool->allocated_bytes;
    }
    *out_ptr = ptr;
    return ONECAT_OK;
  }

  onecat::detail::set_last_error(
      "onecat_vram_pool_alloc: OOM requesting %zu bytes (aligned %zu, "
      "alignment=%zu, allocated=%zu/%zu, free_blocks=%zu)",
      nbytes, need, eff_align, pool->allocated_bytes, pool->capacity_bytes,
      pool->free_by_offset.size());
  return ONECAT_ERR_OOM;
}

OnecatStatus onecat_vram_pool_free(OnecatVramPool pool, void* ptr) {
  if (!pool) {
    onecat::detail::set_last_error("onecat_vram_pool_free: pool is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!ptr) {
    return ONECAT_OK;
  }

  std::lock_guard<std::mutex> lock(pool->mu);
  auto live_it = pool->live_blocks.find(ptr);
  if (live_it == pool->live_blocks.end()) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_free: pointer %p is not a live allocation in pool",
        ptr);
    return ONECAT_ERR_INVALID_ARG;
  }

  size_t new_off = live_it->second.offset;
  size_t new_size = live_it->second.size;
  pool->live_blocks.erase(live_it);
  pool->allocated_bytes -= new_size;

  auto next_it = pool->free_by_offset.lower_bound(new_off);
  if (next_it != pool->free_by_offset.begin()) {
    auto prev_it = std::prev(next_it);
    if (prev_it->first + prev_it->second == new_off) {
      new_off = prev_it->first;
      new_size += prev_it->second;
      pool->erase_size_entry(prev_it->second, prev_it->first);
      pool->free_by_offset.erase(prev_it);
    }
  }
  if (next_it != pool->free_by_offset.end() &&
      new_off + new_size == next_it->first) {
    new_size += next_it->second;
    pool->erase_size_entry(next_it->second, next_it->first);
    pool->free_by_offset.erase(next_it);
  }

  pool->insert_free_block(new_off, new_size);
  return ONECAT_OK;
}

OnecatStatus onecat_vram_pool_reset(OnecatVramPool pool) {
  if (!pool) {
    onecat::detail::set_last_error("onecat_vram_pool_reset: pool is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  pool->live_blocks.clear();
  pool->free_by_offset.clear();
  pool->free_by_size.clear();
  pool->allocated_bytes = 0;
  pool->insert_free_block(0, pool->capacity_bytes);
  return ONECAT_OK;
}

OnecatStatus onecat_vram_pool_stats(OnecatVramPool pool,
                                    OnecatVramPoolStats* out_stats) {
  if (!pool || !out_stats) {
    onecat::detail::set_last_error(
        "onecat_vram_pool_stats: pool or out_stats is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  out_stats->capacity_bytes = pool->capacity_bytes;
  out_stats->allocated_bytes = pool->allocated_bytes;
  out_stats->peak_bytes = pool->peak_bytes;
  out_stats->num_live_blocks = pool->live_blocks.size();
  out_stats->num_free_blocks = pool->free_by_offset.size();
  return ONECAT_OK;
}

}  // extern "C"
