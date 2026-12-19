// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal C++20/CUDA runtime bridge for L0/L1/L2 translation
// units. Not part of the public C ABI (pure C callers only include
// <onecat/*.h>).
#ifndef ONECAT_RUNTIME_INTERNAL_HPP
#define ONECAT_RUNTIME_INTERNAL_HPP

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "onecat/runtime.h"
#include "onecat/types.h"

struct OnecatStreamImpl {
  cudaStream_t stream = nullptr;
  int32_t device_id = -1;
  bool owned = true;
  bool mla_topk_preallocated = false;
  uint32_t* mla_topk_part_hist = nullptr;
  uint32_t* mla_topk_meta = nullptr;
};

namespace onecat::detail {

// 32 MiB pre-allocated workspace per DeviceSession for cuBLAS / cuBLASLt.
inline constexpr size_t kCublasWorkspaceBytes = 32ull * 1024ull * 1024ull;

// Per-session deterministic Split-K scratch for tiny-N FP16 HMMA (128 KiB + 256 B).
// Eliminates process-global __device__ BSS contention across concurrent Mini-PD sessions.
inline constexpr size_t kFp16TinyNPartialElems = 64ull * 8ull * 64ull;
inline constexpr size_t kFp16TinyNDoneElems = 64ull;

// Per-stream Multi-CTA MLA Indexer Top-K scratch (1.25 MiB + 1 KiB).
// Eliminates process-global __device__ BSS contention across concurrent Mini-PD
// streams while staying 100% CUDA-Graph safe (pre-allocated on session compute
// and SM-partition streams).
inline constexpr int32_t kMlaTopkMctaMaxRows = 64;
inline constexpr int32_t kMlaTopkMctaSplits = 20;
inline constexpr size_t kMlaTopkMctaPartHistElems =
    2ull * static_cast<size_t>(kMlaTopkMctaMaxRows) *
    static_cast<size_t>(kMlaTopkMctaSplits) * 256ull;
inline constexpr size_t kMlaTopkMctaMetaElems =
    static_cast<size_t>(kMlaTopkMctaMaxRows) * 8ull;

void set_last_error(const char* fmt, ...);

OnecatStatus check_cuda(cudaError_t err, const char* file, int line = 0);
OnecatStatus check_cublas(cublasStatus_t st, const char* file, int line = 0);

cudaStream_t unwrap_stream(OnecatStream s);
int unwrap_stream_device(OnecatStream s);
int unwrap_device(OnecatSession s);
cublasHandle_t unwrap_cublas(OnecatSession s);
cublasLtHandle_t unwrap_cublaslt(OnecatSession s);
void* unwrap_cublas_ws(OnecatSession s, size_t* out_bytes);
void unwrap_fp16_tiny_n_scratch(OnecatSession s, float** out_partial,
                                unsigned int** out_done);
OnecatStatus alloc_mla_topk_mcta_scratch(OnecatStreamImpl& s);
void free_mla_topk_mcta_scratch(OnecatStreamImpl& s) noexcept;
void unwrap_mla_topk_mcta_scratch(OnecatStream s, uint32_t** out_hist,
                                  uint32_t** out_meta);

// One-time init check for ONECAT_DISABLE_NVLINK=1 (simulates PCIe-only topology
// on NVLink hardware and provides an explicit escape hatch on flaky PCIe/ACS hosts).
bool is_nvlink_disabled_by_env() noexcept;

// Whether `device_id` can read and write `peer` directly, over NVLink or PCIe.
// The P2P collectives only load and store peer memory (their atomics stay on
// local counters), so PCIe peers without native atomics qualify. Comm init
// still verifies every link with a live write/readback before using it.
bool has_direct_peer_access(int32_t device_id, int32_t peer) noexcept;

// RAII device switcher so multi-GPU calls on one host thread never leak device
// state.
struct ScopedDevice {
  int prev_device = -1;
  bool switched = false;
  cudaError_t err = cudaSuccess;

  explicit ScopedDevice(int target_device) noexcept {
    if (target_device < 0) {
      return;
    }
    int cur = -1;
    err = cudaGetDevice(&cur);
    if (err != cudaSuccess) {
      // Clear sticky error if no device was bound yet and bind directly.
      (void)cudaGetLastError();
      err = cudaSetDevice(target_device);
      return;
    }
    if (cur != target_device) {
      err = cudaSetDevice(target_device);
      if (err == cudaSuccess) {
        prev_device = cur;
        switched = true;
      }
    }
  }

  ~ScopedDevice() noexcept {
    if (switched && prev_device >= 0) {
      (void)cudaSetDevice(prev_device);
    }
  }

  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;
};

}  // namespace onecat::detail

#define ONECAT_CUDA_CHECK(expr)                                             \
  do {                                                                      \
    cudaError_t _onecat_err = (expr);                                       \
    if (_onecat_err != cudaSuccess) {                                       \
      return ::onecat::detail::check_cuda(_onecat_err, __FILE__, __LINE__); \
    }                                                                       \
  } while (0)

#define ONECAT_CUBLAS_CHECK(expr)                                            \
  do {                                                                       \
    cublasStatus_t _onecat_st = (expr);                                      \
    if (_onecat_st != CUBLAS_STATUS_SUCCESS) {                               \
      return ::onecat::detail::check_cublas(_onecat_st, __FILE__, __LINE__); \
    }                                                                        \
  } while (0)

#endif  // ONECAT_RUNTIME_INTERNAL_HPP
