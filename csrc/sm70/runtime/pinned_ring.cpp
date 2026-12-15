// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Multi-Buffered Pinned Host Ring for Streaming H2D.
#include "runtime/internal.hpp"

#include <memory>
#include <mutex>
#include <new>
#include <vector>

struct OnecatPinnedRingImpl {
  struct Slot {
    void* host_ptr = nullptr;
    cudaEvent_t done_event = nullptr;
    bool in_flight = false;
  };

  int32_t device_id = -1;
  uint32_t num_slots = 0;
  size_t slot_bytes = 0;
  uint32_t next_slot = 0;
  std::mutex mu;
  std::vector<Slot> slots;

  ~OnecatPinnedRingImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    for (auto& s : slots) {
      if (s.in_flight && s.done_event != nullptr) {
        (void)cudaEventSynchronize(s.done_event);
        s.in_flight = false;
      }
      if (s.done_event != nullptr) {
        (void)cudaEventDestroy(s.done_event);
        s.done_event = nullptr;
      }
      if (s.host_ptr != nullptr) {
        (void)cudaFreeHost(s.host_ptr);
        s.host_ptr = nullptr;
      }
    }
  }
};

extern "C" {

OnecatStatus onecat_pinned_ring_create(OnecatSession sess, uint32_t num_slots,
                                       size_t slot_bytes,
                                       OnecatPinnedRing* out_ring) {
  if (!sess || !out_ring || num_slots == 0 || slot_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_create: invalid arg (sess=%p, num_slots=%u, "
        "slot_bytes=%zu)",
        static_cast<void*>(sess), num_slots, slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ring = nullptr;

  const int dev_id = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatPinnedRingImpl> impl(new (std::nothrow)
                                                 OnecatPinnedRingImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_pinned_ring_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = dev_id;
  impl->num_slots = num_slots;
  impl->slot_bytes = slot_bytes;
  impl->slots.resize(num_slots);

  for (uint32_t i = 0; i < num_slots; ++i) {
    ONECAT_CUDA_CHECK(cudaHostAlloc(&impl->slots[i].host_ptr, slot_bytes,
                                    cudaHostAllocDefault));
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->slots[i].done_event,
                                               cudaEventDisableTiming));
    impl->slots[i].in_flight = false;
  }

  *out_ring = impl.release();
  return ONECAT_OK;
}

void onecat_pinned_ring_destroy(OnecatPinnedRing ring) { delete ring; }

OnecatStatus onecat_pinned_ring_acquire(OnecatPinnedRing ring,
                                        uint32_t* out_slot_idx,
                                        void** out_host_ptr) {
  if (!ring || !out_slot_idx || !out_host_ptr) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_acquire: ring, out_slot_idx, or out_host_ptr is "
        "NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const uint32_t idx = ring->next_slot;
  ring->next_slot = (ring->next_slot + 1u) % ring->num_slots;

  auto& slot = ring->slots[idx];
  if (slot.in_flight) {
    ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
    slot.in_flight = false;
  }

  *out_slot_idx = idx;
  *out_host_ptr = slot.host_ptr;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_submit_h2d(OnecatPinnedRing ring,
                                           uint32_t slot_idx, void* dst_dev,
                                           size_t nbytes, OnecatStream stream) {
  if (!ring || slot_idx >= ring->num_slots) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: invalid ring or slot_idx %u", slot_idx);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes > ring->slot_bytes) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: nbytes %zu exceeds slot_bytes %zu",
        nbytes, ring->slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: dst_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  auto& slot = ring->slots[slot_idx];
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev, slot.host_ptr, nbytes,
                                    cudaMemcpyHostToDevice, cu_stream));
  ONECAT_CUDA_CHECK(cudaEventRecord(slot.done_event, cu_stream));
  slot.in_flight = true;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_sync_all(OnecatPinnedRing ring) {
  if (!ring) {
    onecat::detail::set_last_error("onecat_pinned_ring_sync_all: ring is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  for (auto& slot : ring->slots) {
    if (slot.in_flight) {
      ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
      slot.in_flight = false;
    }
  }
  return ONECAT_OK;
}

}  // extern "C"
