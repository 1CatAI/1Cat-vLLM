// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Shared SM70 TP2/TP4 direct-push mailbox contract between NVFP4 QPN2 producer
// GEMMs and sm70_mtp_row_recv_gemma_rms_norm (bit-exact with standalone
// sm70_mtp_row_push_allreduce_gemma_rms_norm).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm::sm70 {

constexpr int kSm70PublishedMaxRows = 64;
constexpr int kSm70PublishedPacksPerRow = 640;  // 5120 half / 8 half per uint4
constexpr int kSm70PublishedStride =
    kSm70PublishedMaxRows * kSm70PublishedPacksPerRow;  // 40960
constexpr size_t kSm70PublishedMetaBytes = 4096;
constexpr uint16_t kSm70PublishedSentinel = 0x7f7fu;

struct Sm70Tp4MailboxPtrs {
  void* ptrs[4];
};

struct Sm70Tp4PublishedMailbox {
  void* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
  int world_size = 0;  // 2 or 4
  int rank = -1;
  bool ready = false;
  bool allow_direct_push = true;
  bool pushed_active = false;
  const void* pushed_ptr = nullptr;
  int pushed_m = 0;
};

// Defined in custom_all_reduce.cu so all translation units share one singleton.
Sm70Tp4PublishedMailbox& tp4_published_mailbox();

__device__ __forceinline__ uint16_t sm70_mb_escape_u16(uint16_t bits) {
  return bits == kSm70PublishedSentinel ? static_cast<uint16_t>(0x7e00u) : bits;
}

__device__ __forceinline__ void sm70_mb_store_v4(const uint4& src, void* addr) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(src.x), "r"(src.y), "r"(src.z), "r"(src.w)
               : "memory");
}

}  // namespace vllm::sm70
