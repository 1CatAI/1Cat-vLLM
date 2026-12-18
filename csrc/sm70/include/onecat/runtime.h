// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Runtime C ABI (Device, VRAM Pool, Pinned Ring, Graph
// Cache, Abort). STRICT HYGIENE: Zero CUDA/Torch/Python headers.
#ifndef ONECAT_RUNTIME_H
#define ONECAT_RUNTIME_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Hardware Probe ----
OnecatStatus onecat_device_count(int32_t* out_count);
OnecatStatus onecat_device_query(int32_t device_id, OnecatDeviceInfo* out_info);
// PCI bus id of a device ("0000:1A:00.0"), NUL-terminated into out[len].
OnecatStatus onecat_device_pci_bus_id(int32_t device_id, char* out, int32_t len);

// ---- Device Session (owns cuBLAS/cuBLASLt handles & primary streams) ----
OnecatStatus onecat_session_create(int32_t device_id, OnecatSession* out_sess);
void onecat_session_destroy(OnecatSession sess);
int32_t onecat_session_device_id(OnecatSession sess);
OnecatStream onecat_session_compute_stream(OnecatSession sess);
OnecatStream onecat_session_copy_stream(OnecatSession sess);
OnecatStream onecat_session_comm_stream(OnecatSession sess);
OnecatStatus onecat_session_bind_thread(OnecatSession sess);
OnecatStatus onecat_session_sync(OnecatSession sess);

// ---- Streams & Hardware Cross-Stream Events ----
OnecatStatus onecat_stream_create(OnecatSession sess, int32_t high_priority,
                                  OnecatStream* out_stream);
void onecat_stream_destroy(OnecatStream stream);
OnecatStatus onecat_stream_sync(OnecatStream stream);

OnecatStatus onecat_event_create(OnecatSession sess, bool enable_timing,
                                 OnecatEvent* out_event);
void onecat_event_destroy(OnecatEvent event);
OnecatStatus onecat_event_record(OnecatEvent event, OnecatStream stream);
OnecatStatus onecat_stream_wait_event(OnecatStream stream, OnecatEvent event);
OnecatStatus onecat_event_sync(OnecatEvent event);
OnecatStatus onecat_event_query(OnecatEvent event, bool* out_ready);
OnecatStatus onecat_event_elapsed_us(OnecatEvent start, OnecatEvent end,
                                     float* out_us);

// ---- Raw Device Memory & Static 256B-Aligned Weight Arena ----
OnecatStatus onecat_vram_alloc(OnecatSession sess, size_t nbytes,
                               void** out_ptr);
void onecat_vram_free(OnecatSession sess, void* ptr);

OnecatStatus onecat_memcpy_h2d_async(void* dst_dev, const void* src_host,
                                     size_t nbytes, OnecatStream stream);
OnecatStatus onecat_memcpy_d2h_async(void* dst_host, const void* src_dev,
                                     size_t nbytes, OnecatStream stream);
OnecatStatus onecat_memcpy_d2d_async(void* dst_dev, const void* src_dev,
                                     size_t nbytes, OnecatStream stream);
OnecatStatus onecat_memset_async(void* dst_dev, int32_t value, size_t nbytes,
                                 OnecatStream stream);

// ---- Stream-Ordered Best-Fit VRAM Pool (zero cudaMalloc during serving) ----
typedef struct OnecatVramPoolStats {
  size_t capacity_bytes;
  size_t allocated_bytes;
  size_t peak_bytes;
  size_t num_live_blocks;
  size_t num_free_blocks;
} OnecatVramPoolStats;

OnecatStatus onecat_vram_pool_create(OnecatSession sess, size_t capacity_bytes,
                                     OnecatVramPool* out_pool);
void onecat_vram_pool_destroy(OnecatVramPool pool);
OnecatStatus onecat_vram_pool_alloc(OnecatVramPool pool, size_t nbytes,
                                    size_t alignment, void** out_ptr);
OnecatStatus onecat_vram_pool_free(OnecatVramPool pool, void* ptr);
OnecatStatus onecat_vram_pool_reset(OnecatVramPool pool);
OnecatStatus onecat_vram_pool_stats(OnecatVramPool pool,
                                    OnecatVramPoolStats* out_stats);

// ---- Double-Buffered Pinned Host Ring (for .1cw streaming H2D) ----
OnecatStatus onecat_pinned_ring_create(OnecatSession sess, uint32_t num_slots,
                                       size_t slot_bytes,
                                       OnecatPinnedRing* out_ring);
void onecat_pinned_ring_destroy(OnecatPinnedRing ring);
OnecatStatus onecat_pinned_ring_acquire(OnecatPinnedRing ring,
                                        uint32_t* out_slot_idx,
                                        void** out_host_ptr);
OnecatStatus onecat_pinned_ring_submit_h2d(OnecatPinnedRing ring,
                                           uint32_t slot_idx, void* dst_dev,
                                           size_t nbytes, OnecatStream stream);
OnecatStatus onecat_pinned_ring_sync_all(OnecatPinnedRing ring);

// Standalone page-locked host allocation for zero-bubble async H2D/D2H
// metadata.
OnecatStatus onecat_pinned_alloc(void** out_ptr, size_t bytes);
OnecatStatus onecat_pinned_free(void* ptr);
// Page-locked host memory mapped into the device address space (portable):
// kernels read it in place over PCIe. *out_dev is its address on the calling
// thread's device. Freed with onecat_pinned_free(*out_host).
OnecatStatus onecat_pinned_alloc_mapped(void** out_host, void** out_dev,
                                        size_t bytes);

// ---- Fixed-Bucket CUDA Graph Cache (<2s capture, zero TorchDynamo) ----
OnecatStatus onecat_graph_cache_create(OnecatSession sess,
                                       OnecatGraphCache* out_cache);
void onecat_graph_cache_destroy(OnecatGraphCache cache);
OnecatStatus onecat_graph_begin_capture(OnecatGraphCache cache,
                                        OnecatStream stream);
OnecatStatus onecat_graph_end_capture(OnecatGraphCache cache,
                                      uint64_t bucket_key, OnecatStream stream);
bool onecat_graph_has(OnecatGraphCache cache, uint64_t bucket_key);
OnecatStatus onecat_graph_launch(OnecatGraphCache cache, uint64_t bucket_key,
                                 OnecatStream stream);
uint32_t onecat_graph_count(OnecatGraphCache cache);

// ---- Multi-Rank Abort Coordinator (<=200ms POSIX SHM watchdog) ----
OnecatStatus onecat_abort_create(const char* shm_name, uint32_t rank,
                                 uint32_t world_size,
                                 OnecatAbortCoord* out_coord);
void onecat_abort_destroy(OnecatAbortCoord coord);
void onecat_abort_heartbeat(OnecatAbortCoord coord);
void onecat_abort_trigger(OnecatAbortCoord coord, int32_t reason_code);
bool onecat_abort_is_triggered(OnecatAbortCoord coord);
bool onecat_abort_check_peers(OnecatAbortCoord coord, uint64_t timeout_ms);

// ---- Multi-Architecture Backend Identity & Capabilities ----
typedef enum OnecatBackendCaps {
  ONECAT_CAP_WMMA_FP16 = 1u << 0,
  ONECAT_CAP_NVLINK_P2P_LL = 1u << 1,
  ONECAT_CAP_FP8_EMULATED = 1u << 2,
  ONECAT_CAP_FP8_NATIVE_TC = 1u << 3,
  ONECAT_CAP_BF16_NATIVE = 1u << 4,
  ONECAT_CAP_TMA_WGMMA = 1u << 5,
  ONECAT_CAP_LORA_BGMV = 1u << 6,
  ONECAT_CAP_MOE_GEGLU = 1u << 7,
  ONECAT_CAP_GREEN_CTX_LANE = 1u << 8,
  ONECAT_CAP_KV_TQ4_QSA_D256 = 1u << 9
} OnecatBackendCaps;

typedef struct OnecatBackendInfo {
  uint32_t abi_version;
  uint32_t min_sm;
  uint32_t max_sm;
  uint32_t caps_mask;
  char arch_name[16];     // e.g. "sm70"
  char backend_lib[32];   // e.g. "lib1cat_sm70.so"
} OnecatBackendInfo;

OnecatStatus onecat_query_backend_info(OnecatBackendInfo* out);

// ---- Hardware SM Partitioning (CUDA 12.5+ Green Contexts for Same-GPU Mini-PD) ----
typedef struct OnecatSmPartitionInfo {
  int32_t device_id;
  int32_t requested_sms;
  int32_t granted_sms;
  int32_t total_sms;
  int32_t driver_version;
  bool green_ctx_active;  // true = hardware SM-confined Green Context; false = whole-GPU fallback stream
} OnecatSmPartitionInfo;

OnecatStatus onecat_sm_partition_supported(int32_t device_id,
                                           int32_t* out_driver_version,
                                           int32_t* out_min_sm_granularity,
                                           bool* out_supported);
OnecatStatus onecat_sm_partition_create(OnecatSession sess,
                                        int32_t requested_sms,
                                        OnecatSmPartition* out_part);
OnecatStatus onecat_sm_partition_create_pair(OnecatSession sess,
                                             int32_t primary_sms,
                                             OnecatSmPartition* out_primary,
                                             OnecatSmPartition* out_remainder);
void onecat_sm_partition_destroy(OnecatSmPartition part);
OnecatStream onecat_sm_partition_stream(OnecatSmPartition part);
OnecatStatus onecat_sm_partition_query(OnecatSmPartition part,
                                       OnecatSmPartitionInfo* out_info);

// ---- Automated C <-> Rust ABI Layout Verification Table ----
typedef struct OnecatAbiLayoutEntry {
  const char* struct_name;
  const char* field_name;  // NULL for struct-size entry
  size_t size_or_offset;
} OnecatAbiLayoutEntry;

const OnecatAbiLayoutEntry* onecat_abi_layout_table(size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_RUNTIME_H
