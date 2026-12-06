#pragma once

#include "sm70_turbomind/ops/sm70_tp4_mailbox.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(USE_ROCM)
typedef __hip_bfloat16 nv_bfloat16;
#endif

#include <iostream>
#include <atomic>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

#include "cub_helpers.h"
#include "custom_all_reduce_policy.h"
#include "sm70_tile_runtime_signal.cuh"

namespace vllm {
#define CUDACHECK(cmd)                                              \
  do {                                                              \
    cudaError_t e = cmd;                                            \
    if (e != cudaSuccess) {                                         \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, \
             cudaGetErrorString(e));                                \
      exit(EXIT_FAILURE);                                           \
    }                                                               \
  } while (0)

// Maximal number of signal slots. The default production all-reduce still
// launches at most defaultBlockLimit CTAs unless explicitly overridden.
constexpr int kMaxBlocks = sm70_tile_runtime::kMaxBlocks;

// Default number of blocks in allreduce kernel.
#ifndef USE_ROCM
const int defaultBlockLimit = 36;
inline CUpointer_attribute rangeStartAddrAttr =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#else
const int defaultBlockLimit = 16;
inline hipPointer_attribute rangeStartAddrAttr =
    HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#endif

constexpr size_t kSm70Tp2SmallAllreduceBytes = 40 * 1024;
constexpr size_t kSm70Tp8HierarchicalAllreduce8KiBBytes = 4096 * sizeof(half);
constexpr size_t kSm70Tp8HierarchicalAllreduce64KiBBytes =
    8 * 4096 * sizeof(half);
constexpr int kSm70Tp8HierarchicalPushWorldSize = 8;
constexpr int kSm70Tp8HierarchicalPushCliqueSize = 4;
constexpr int kSm70Tp8HierarchicalPushThreads = 128;
constexpr int kSm70Tp8HierarchicalPushMaxBlocks = 64;
constexpr int kSm70Tp8HierarchicalPushEpochs = 2;
constexpr size_t kSm70Tp8HierarchicalPushSignalBytes =
    ((kSm70Tp8HierarchicalPushMaxBlocks * sizeof(uint32_t) + 127) / 128) * 128;
constexpr size_t kSm70Tp8HierarchicalPushCliqueBytes =
    kSm70Tp8HierarchicalPushEpochs * kSm70Tp8HierarchicalPushCliqueSize *
    kSm70Tp8HierarchicalAllreduce64KiBBytes;
// Each FP32 clique partial occupies twice the bytes of its FP16 input.
constexpr size_t kSm70Tp8HierarchicalPushCrossBytes =
    kSm70Tp8HierarchicalPushEpochs * 2 *
    kSm70Tp8HierarchicalAllreduce64KiBBytes;
constexpr size_t kSm70Tp8HierarchicalPushBufferBytes =
    kSm70Tp8HierarchicalPushSignalBytes + kSm70Tp8HierarchicalPushCliqueBytes +
    kSm70Tp8HierarchicalPushCrossBytes;
constexpr size_t kSm70Tp4MtpVerifierBytesPerRequest = 5 * 2048 * sizeof(half);
constexpr int kSm70Tp8CompletionSignalSlotBase = 2;
constexpr int kSm70GemmaRmsNormHiddenSize = 5120;
constexpr int kSm70GemmaRmsNormThreads = 1024;
constexpr int kSm70LongPrefillSignalBlocks =
    sm70_tile_runtime::kMaxSignalBlocks;
constexpr int kSm70LongPrefillMaxTokensPerRank = 4096;
// DFlash2 verifies eight positions at once. These constants mirror SGLang's
// two-epoch one-shot push collective while keeping its storage separate from
// vLLM's pull-collective metadata and intermediate buffers.
constexpr int kSm70Tp4PushAllreduceWorldSize = 4;
constexpr int kSm70Tp4PushAllreduceBlocks = 80;
constexpr int kSm70Tp4PushAllreduceThreads = 128;
constexpr int kSm70Tp4PushAllreduceEpochs = 2;
constexpr uint16_t kSm70Tp4PushAllreduceSentinel = 0x7f7f;
constexpr int kSm70Tp4PushAllreduceSentinelByte = 0x7f;
constexpr size_t kSm70Tp4PushAllreduceM8Bytes =
    8 * kSm70GemmaRmsNormHiddenSize * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceBytes = kSm70Tp4PushAllreduceM8Bytes;
constexpr size_t kSm70Tp4PushAllreduceM16Bytes =
    16 * kSm70GemmaRmsNormHiddenSize * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceM32Bytes =
    32 * kSm70GemmaRmsNormHiddenSize * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceM64Bytes =
    64 * kSm70GemmaRmsNormHiddenSize * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceMaxBytes = kSm70Tp4PushAllreduceM64Bytes;
constexpr size_t kSm70Tp4PushAllreduce8KiBBytes = 4096 * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceQwen4ExpBytes = 2560 * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceQwen4ExpMtp5Bytes =
    5 * 2560 * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceQwen38M2Bytes = 2 * 2560 * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceQwen38M4Bytes = 4 * 2560 * sizeof(half);
constexpr size_t kSm70Tp4PushAllreduceQwen38M8Bytes = 8 * 2560 * sizeof(half);
constexpr int kSm70Tp4PushAllreduceMaxTiles =
    kSm70Tp4PushAllreduceMaxBytes / (kSm70Tp4PushAllreduceThreads * 16);
constexpr size_t kSm70Tp4PushAllreduceSignalBytes =
    ((kSm70Tp4PushAllreduceMaxTiles * sizeof(uint32_t) + 127) / 128) * 128;
constexpr size_t kSm70Tp4PushAllreduceGenericBufferBytes =
    kSm70Tp4PushAllreduceSignalBytes + kSm70Tp4PushAllreduceEpochs *
                                           kSm70Tp4PushAllreduceWorldSize *
                                           kSm70Tp4PushAllreduceMaxBytes;
// HC decode can overlap the ordinary MoE push collective on vLLM's auxiliary
// stream. Keep both its epoch words and payloads disjoint so an HC poll cannot
// observe or clear a concurrently running all-reduce packet. The ordinary
// collective payload capacity above includes the optional larger messages.
constexpr int kSm70Qwen38HcGatePushBlocks = 10;
constexpr int kSm70Qwen38HcDownEpochIndex = 0;
constexpr int kSm70Qwen38HcGateEpochIndexBase = 1;
constexpr size_t kSm70Qwen38HcPushSignalOffset =
    kSm70Tp4PushAllreduceGenericBufferBytes;
constexpr size_t kSm70Qwen38HcPushSignalBytes = 128;
constexpr size_t kSm70Qwen38HcDownPushBytes = 256;
constexpr size_t kSm70Qwen38HcGatePushBytes = 2560 * sizeof(half);
constexpr size_t kSm70Qwen38HcDownPushOffset =
    kSm70Qwen38HcPushSignalOffset + kSm70Qwen38HcPushSignalBytes;
constexpr size_t kSm70Qwen38HcGatePushOffset =
    kSm70Qwen38HcDownPushOffset + kSm70Tp4PushAllreduceEpochs *
                                      kSm70Tp4PushAllreduceWorldSize *
                                      kSm70Qwen38HcDownPushBytes;
constexpr size_t kSm70Qwen38HcUpFusedEpochOffset =
    kSm70Qwen38HcGatePushOffset + kSm70Tp4PushAllreduceEpochs *
                                      kSm70Tp4PushAllreduceWorldSize *
                                      kSm70Qwen38HcGatePushBytes;
// The fused up/mix/gather uses 160 independent generation counters and exact
// half-plus-tag packets, separate from both legacy HC and auxiliary MoE data.
constexpr int kSm70Qwen38HcUpFusedBlocks = 160;
constexpr size_t kSm70Qwen38HcUpFusedPacketOffset =
    kSm70Qwen38HcUpFusedEpochOffset +
    kSm70Qwen38HcUpFusedBlocks * sizeof(uint32_t);
// Full-K down finish owns 44 column-pair counters per eight-token tile.
constexpr size_t kSm70Qwen38HcBatchCounterBytes = 512;
constexpr size_t kSm70Qwen38HcBatchDownOffset =
    kSm70Qwen38HcUpFusedPacketOffset +
    kSm70Tp4PushAllreduceEpochs * 4 * 640 * sizeof(uint32_t);
// Separate channels preserve half bits and isolate batch HC from M1/MoE.
constexpr size_t kSm70Qwen38HcBatchOutputOffset =
    kSm70Qwen38HcBatchDownOffset + kSm70Qwen38HcBatchCounterBytes +
    kSm70Tp4PushAllreduceEpochs * 4 * 16 * 88 * sizeof(uint32_t);
// Fused up/output has tile-major packets and an independent epoch per block.
constexpr int kSm70Qwen38HcBatchFusedBlocks = 160;
constexpr size_t kSm70Qwen38HcBatchFusedOffset =
    kSm70Qwen38HcBatchOutputOffset + kSm70Qwen38HcBatchCounterBytes +
    kSm70Tp4PushAllreduceEpochs * 4 * 16 * 640 * sizeof(uint32_t);
constexpr size_t kSm70Tp4PushAllreduceLegacyBufferBytes =
    kSm70Qwen38HcBatchFusedOffset +
    kSm70Qwen38HcBatchFusedBlocks * sizeof(uint32_t) +
    kSm70Tp4PushAllreduceEpochs * 4 * 16 * 640 * sizeof(uint32_t);
// Private packets keep norm collectives separate from ordinary/HC push traffic.
constexpr int kSm70PushNormRows = 8;
constexpr int kSm70PushNormParts = 5;
struct alignas(8) Sm70PushNormMeta {
  uint32_t generation[kSm70PushNormRows];
  float partial[kSm70Tp4PushAllreduceEpochs][kSm70PushNormRows]
               [kSm70PushNormParts];
  uint64_t inverse_packet[kSm70PushNormRows];
};
struct alignas(8) Sm70PushNormPacketMeta {
  uint32_t generation[kSm70PushNormRows];
  uint64_t partial[kSm70PushNormRows][kSm70PushNormParts];
};
struct Sm70PushNormReferenceMeta {
  uint32_t generation[kSm70PushNormRows];
  uint32_t ready[kSm70PushNormRows][kSm70PushNormParts];
  uint32_t normalized[kSm70PushNormRows];
  float partial[kSm70PushNormRows][kSm70PushNormParts];
  float inverse[kSm70PushNormRows];
};
// Preserve IPC payload offsets and buffer capacity for both norm routes.
constexpr size_t kSm70PushNormMetaBytes = 512;
static_assert(sizeof(Sm70PushNormMeta) <= kSm70PushNormMetaBytes);
static_assert(sizeof(Sm70PushNormReferenceMeta) <= kSm70PushNormMetaBytes);
static_assert(sizeof(Sm70PushNormPacketMeta) <= kSm70PushNormMetaBytes);
constexpr size_t kSm70PushNormOffset =
    ((kSm70Tp4PushAllreduceLegacyBufferBytes + 127) / 128) * 128;
constexpr size_t kSm70PushNormPacketOffset =
    kSm70PushNormOffset + kSm70PushNormMetaBytes +
    kSm70Tp4PushAllreduceEpochs * kSm70Tp4PushAllreduceWorldSize *
        kSm70Tp4PushAllreduceM8Bytes;
// Batched verifier rows (2-4 requests of eight) use their own packets so
// their epochs never alternate with the eight-row route.
constexpr int kSm70PushNormBatchRows = 32;
struct alignas(8) Sm70PushNormBatchMeta {
  uint32_t generation[kSm70PushNormBatchRows];
  uint64_t partial[kSm70PushNormBatchRows][kSm70PushNormParts];
};
constexpr size_t kSm70PushNormBatchMetaBytes = 2048;
static_assert(sizeof(Sm70PushNormBatchMeta) <= kSm70PushNormBatchMetaBytes);
constexpr size_t kSm70PushNormBatchOffset =
    kSm70PushNormPacketOffset + kSm70PushNormMetaBytes;
constexpr size_t kSm70MtpNormOffset =
    kSm70PushNormBatchOffset + kSm70PushNormBatchMetaBytes +
    kSm70Tp4PushAllreduceEpochs * kSm70Tp4PushAllreduceWorldSize *
        kSm70Tp4PushAllreduceM32Bytes;

// MTP verifier batches keep independent epochs when the active row count
// changes.
constexpr int kSm70MtpNormRows = 64;
constexpr size_t kSm70MtpNormMetaBytes = 4096;
struct alignas(8) Sm70MtpNormMeta {
  uint32_t generation[kSm70MtpNormRows];
  uint64_t partial[kSm70MtpNormRows][4];
};
static_assert(sizeof(Sm70MtpNormMeta) <= kSm70MtpNormMetaBytes);
constexpr size_t kSm70Tp4PushAllreduceBufferBytes =
    kSm70MtpNormOffset + kSm70MtpNormMetaBytes +
    kSm70Tp4PushAllreduceEpochs * kSm70Tp4PushAllreduceWorldSize *
        kSm70MtpNormRows * kSm70GemmaRmsNormHiddenSize * sizeof(half);

// SM70 TP2 1-stage direct push buffer: 1 incoming peer slot per epoch, compact
// 2.51 MiB total footprint covering generic captured FP16 payloads through
// 640 KiB and 1..64-row fused AllReduce + Gemma RMSNorm.
constexpr int kSm70Tp2PushAllreduceWorldSize = 2;
constexpr int kSm70Tp2PushAllreduceEpochs = 2;
constexpr int kSm70Tp2PushAllreduceThreads = 512;
constexpr int kSm70Tp2PushAllreduceMaxBlocks = 80;
constexpr size_t kSm70Tp2PushAllreduceSignalBytes = 4096;
constexpr size_t kSm70Tp2PushAllreduceMaxBytes =
    kSm70MtpNormRows * kSm70GemmaRmsNormHiddenSize * sizeof(half);
static_assert(kSm70Tp2PushAllreduceMaxBlocks * kSm70Tp2PushAllreduceThreads *
                  16 ==
              kSm70Tp2PushAllreduceMaxBytes);
constexpr size_t kSm70Tp2NormOffset =
    kSm70Tp2PushAllreduceSignalBytes +
    kSm70Tp2PushAllreduceEpochs * kSm70Tp2PushAllreduceMaxBytes;
constexpr size_t kSm70Tp2NormMetaBytes = 4096;
constexpr size_t kSm70Tp2PushAllreduceBufferBytes =
    kSm70Tp2NormOffset + kSm70Tp2NormMetaBytes +
    kSm70Tp2PushAllreduceEpochs * kSm70MtpNormRows *
        kSm70GemmaRmsNormHiddenSize * sizeof(half);

static_assert(kSm70Qwen38HcGateEpochIndexBase + kSm70Qwen38HcGatePushBlocks <=
              kSm70Qwen38HcPushSignalBytes / sizeof(uint32_t));

// Concurrent MTP4 verification batches of Qwen4Exp/Flash-Next (H2560): two or
// more requests of five rows each, up to the qualified 320-KiB capacity.
// Growing H5120 verification storage must not expand this independent route.
inline bool sm70_qwen4exp_verify_batch_bytes(size_t bytes) {
  constexpr size_t request_bytes = 5 * 2560 * sizeof(half);
  return bytes % request_bytes == 0 && bytes >= 2 * request_bytes &&
         bytes <= kSm70Tp4PushAllreduceM32Bytes;
}

// Qwen4-35B-A3B (H2048 FP16 = 4096 B/row = 2 tiles/row) decode and MTP4
// verification batches across M=1..80 (up to the 320-KiB buffer capacity).
inline bool sm70_qwen4_h2048_bytes(size_t bytes) {
  constexpr size_t row_bytes = 2048 * sizeof(half);
  return bytes >= row_bytes && bytes <= kSm70Tp4PushAllreduceM32Bytes &&
         bytes % row_bytes == 0;
}

inline int sm70_tp4_push_allreduce_blocks(const CollectivePolicy& policy,
                                          size_t bytes,
                                          bool allow_generic = false,
                                          bool allow_large_verifier = false) {
  // Experimental message-size admission, independent of model or batch shape.
  // Each thread handles one 16-byte pack. Use the smallest covering grid,
  // bounded by the existing persistent buffer, including for known payloads.
  const char* small =
      policy.raw(CollectivePolicyField::sm70_tp4_push_allreduce_small_messages);
  if (allow_generic && small != nullptr && std::strcmp(small, "1") == 0 &&
      bytes > 0 && bytes <= kSm70Tp4PushAllreduceM8Bytes && bytes % 16 == 0) {
    return static_cast<int>((bytes + kSm70Tp4PushAllreduceThreads * 16 - 1) /
                            (kSm70Tp4PushAllreduceThreads * 16));
  }
  const char* concurrency =
      policy.raw(CollectivePolicyField::sm70_tp4_push_allreduce_concurrency);
  if (bytes == kSm70Tp4PushAllreduceM8Bytes ||
      (concurrency != nullptr && std::strcmp(concurrency, "1") == 0 &&
       (bytes == kSm70Tp4PushAllreduceM16Bytes ||
        bytes == kSm70Tp4PushAllreduceM32Bytes ||
        (allow_large_verifier &&
         policy.raw(CollectivePolicyField::custom_allreduce_algo) == nullptr &&
         bytes > kSm70Tp4PushAllreduceM32Bytes &&
         bytes <= kSm70Tp4PushAllreduceM64Bytes &&
         bytes % (kSm70GemmaRmsNormHiddenSize * sizeof(half)) == 0)))) {
    return kSm70Tp4PushAllreduceBlocks;
  }
  if (bytes == kSm70Tp4PushAllreduce8KiBBytes) {
    return 4;
  }
  if (bytes == kSm70Tp4PushAllreduceQwen4ExpBytes) {
    return 3;
  }
  const char* batch =
      policy.raw(CollectivePolicyField::sm70_tp4_push_allreduce_qwen38_batch);
  const bool batch_enabled = batch == nullptr || std::strcmp(batch, "1") == 0;
  const char* fastpath =
      policy.raw(CollectivePolicyField::sm70_qwen38_batch_fastpath);
  const bool m2_enabled =
      fastpath != nullptr && std::strcmp(fastpath, "1") == 0;
  if (batch_enabled &&
      ((m2_enabled && bytes == kSm70Tp4PushAllreduceQwen38M2Bytes) ||
       bytes == kSm70Tp4PushAllreduceQwen38M4Bytes ||
       bytes == kSm70Tp4PushAllreduceQwen38M8Bytes)) {
    const char* blocks = policy.raw(
        CollectivePolicyField::sm70_tp4_push_allreduce_qwen38_batch_blocks);
    if (blocks != nullptr) {
      const int parsed = std::atoi(blocks);
      const int min_blocks = (bytes + kSm70Tp4PushAllreduceThreads * 16 - 1) /
                             (kSm70Tp4PushAllreduceThreads * 16);
      // This push kernel handles one pack per thread, without a grid-stride
      // loop. An undersized launch silently leaves the output tail unwritten.
      if (parsed >= min_blocks && parsed <= kSm70Tp4PushAllreduceBlocks) {
        return parsed;
      }
    }
    return static_cast<int>(bytes / (kSm70Tp4PushAllreduceThreads * 16));
  }
  if (batch_enabled && (sm70_qwen4exp_verify_batch_bytes(bytes) ||
                        sm70_qwen4_h2048_bytes(bytes))) {
    // The push kernels stride over the payload, so larger batches reuse the
    // persistent per-block epochs.
    return static_cast<int>(
        std::min<size_t>(kSm70Tp4PushAllreduceBlocks,
                         (bytes + kSm70Tp4PushAllreduceThreads * 16 - 1) /
                             (kSm70Tp4PushAllreduceThreads * 16)));
  }
  const char* mtp5 =
      policy.raw(CollectivePolicyField::sm70_tp4_push_allreduce_mtp5);
  return bytes == kSm70Tp4PushAllreduceQwen4ExpMtp5Bytes &&
                 (mtp5 == nullptr || std::strcmp(mtp5, "1") == 0)
             ? 13
             : 0;
}

inline int sm70_tp4_push_allreduce_threads(size_t bytes) {
  // Per-128-pack-tile epochs keep every packed offset mapped to an invariant
  // epoch word across mixed-size calls, so larger captured decode messages
  // safely use 256 threads/block (fewer serial push-poll rounds and higher
  // NVLink write concurrency without epoch desync).
  return bytes > kSm70Tp4PushAllreduceM16Bytes
             ? 2 * kSm70Tp4PushAllreduceThreads
             : kSm70Tp4PushAllreduceThreads;
}

inline int sm70_gemma_rms_norm_threads(const CollectivePolicy& policy) {
  const char* raw =
      policy.raw(CollectivePolicyField::sm70_tp2_ar_gemma_rms_threads);
  if (raw == nullptr) return kSm70GemmaRmsNormThreads;
  const int threads = std::atoi(raw);
  return threads == 256 || threads == 512 || threads == 1024
             ? threads
             : kSm70GemmaRmsNormThreads;
}

inline int sm70_tp4_long_fused_norm_threads(const CollectivePolicy& policy) {
  const char* raw =
      policy.raw(CollectivePolicyField::sm70_tp4_long_fused_norm_threads);
  if (raw == nullptr) return 512;
  const int threads = std::atoi(raw);
  return threads == 256 || threads == 512 || threads == 1024 ? threads : 512;
}

inline int sm70_tp4_long_fused_norm_blocks(const CollectivePolicy& policy) {
  const char* raw =
      policy.raw(CollectivePolicyField::sm70_tp4_long_fused_norm_blocks);
  if (raw == nullptr) return 80;
  const int blocks = std::atoi(raw);
  return blocks >= 1 && blocks <= kSm70LongPrefillSignalBlocks ? blocks : 80;
}

inline bool custom_allreduce_current_device_is_sm70() {
#ifndef USE_ROCM
  int device = 0;
  CUDACHECK(cudaGetDevice(&device));
  if (device >= 0 && device < 64) {
    static int cached_arch[64] = {};
    if (cached_arch[device] == 0) {
      cudaDeviceProp prop{};
      CUDACHECK(cudaGetDeviceProperties(&prop, device));
      cached_arch[device] = prop.major * 10 + prop.minor;
    }
    return cached_arch[device] == 70;
  }
  cudaDeviceProp prop{};
  CUDACHECK(cudaGetDeviceProperties(&prop, device));
  return prop.major == 7 && prop.minor == 0;
#else
  return false;
#endif
}

inline bool sm70_tp8_hierarchical_custom_ar_enabled(
    const CollectivePolicy& policy, int world_size, bool fully_connected) {
  const char* raw =
      policy.raw(CollectivePolicyField::sm70_tp8_hierarchical_custom_ar);
  return raw != nullptr && std::atoi(raw) != 0 && world_size == 8 &&
         !fully_connected && custom_allreduce_current_device_is_sm70();
}

inline bool sm70_tp8_hierarchical_peer(int rank, int peer) {
  return rank / 4 == peer / 4 || rank + 4 == peer || peer + 4 == rank;
}

inline bool sm70_tp8_hierarchical_allreduce_size(size_t bytes) {
  return bytes == kSm70Tp8HierarchicalAllreduce8KiBBytes ||
         bytes == kSm70Tp8HierarchicalAllreduce64KiBBytes;
}

inline int sm70_tp8_hierarchical_push_blocks(const CollectivePolicy& policy,
                                             size_t bytes) {
  const int default_blocks =
      bytes == kSm70Tp8HierarchicalAllreduce64KiBBytes ? 16 : 4;
  const char* raw =
      policy.raw(CollectivePolicyField::sm70_tp8_hierarchical_push_blocks);
  if (raw == nullptr || raw[0] == '\0') return default_blocks;
  char* end = nullptr;
  const long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' || parsed < 1 ||
      parsed > kSm70Tp8HierarchicalPushMaxBlocks) {
    throw std::runtime_error(
        "Invalid VLLM_SM70_TP8_HIERARCHICAL_PUSH_BLOCKS: " + std::string(raw) +
        ". Expected an integer in [1, " +
        std::to_string(kSm70Tp8HierarchicalPushMaxBlocks) + "].");
  }
  return static_cast<int>(parsed);
}

inline int custom_allreduce_block_limit(const CollectivePolicy& policy,
                                        int default_limit, int world_size,
                                        bool fully_connected, size_t bytes,
                                        bool tune_sm70_tp4_mtp) {
  const char* raw =
      policy.raw(CollectivePolicyField::custom_allreduce_block_limit);
  if (raw == nullptr || raw[0] == '\0') {
    if (world_size == 2 && bytes <= kSm70Tp2SmallAllreduceBytes &&
        custom_allreduce_current_device_is_sm70()) {
      return 1;
    }
    const char* tune_raw =
        policy.raw(CollectivePolicyField::sm70_tp4_mtp_ar_block_tuning);
    const bool tuning_enabled =
        tune_raw != nullptr && tune_raw[0] != '\0' && std::atoi(tune_raw) != 0;
    if (tune_sm70_tp4_mtp && tuning_enabled &&
        default_limit == defaultBlockLimit && world_size == 4 &&
        fully_connected && custom_allreduce_current_device_is_sm70()) {
      if (bytes == kSm70Tp4MtpVerifierBytesPerRequest) {
        return 1;
      }
      if (bytes == 8 * kSm70Tp4MtpVerifierBytesPerRequest ||
          bytes == 12 * kSm70Tp4MtpVerifierBytesPerRequest ||
          bytes == 16 * kSm70Tp4MtpVerifierBytesPerRequest) {
        return 8;
      }
    }
    return default_limit;
  }
  char* end = nullptr;
  long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' || parsed <= 0 || parsed > kMaxBlocks) {
    throw std::runtime_error(
        "Invalid VLLM_CUSTOM_ALLREDUCE_BLOCK_LIMIT: " + std::string(raw) +
        ". Expected an integer in [1, " + std::to_string(kMaxBlocks) + "]");
  }
  return static_cast<int>(parsed);
}

inline int sm70_tp4_m5_allreduce_threads(const CollectivePolicy& policy,
                                         int world_size, bool fully_connected,
                                         size_t bytes) {
  const char* raw = policy.raw(CollectivePolicyField::sm70_tp4_m5_ar_threads);
  if (raw == nullptr || raw[0] == '\0') return 512;

  char* end = nullptr;
  const long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' ||
      (parsed != 128 && parsed != 256 && parsed != 512)) {
    throw std::runtime_error(
        "Invalid VLLM_SM70_TP4_M5_AR_THREADS: " + std::string(raw) +
        ". Expected one of 128, 256, 512.");
  }
  if (world_size != 4 || !fully_connected ||
      bytes != 5 * kSm70GemmaRmsNormHiddenSize * sizeof(half) ||
      !custom_allreduce_current_device_is_sm70()) {
    return 512;
  }
  return static_cast<int>(parsed);
}

inline bool sm70_tp4_small_allreduce_pack32(const CollectivePolicy& policy,
                                            int world_size,
                                            bool fully_connected,
                                            size_t bytes) {
  const char* raw = policy.raw(CollectivePolicyField::sm70_tp4_small_ar_pack32);
  return raw != nullptr && std::atoi(raw) != 0 && world_size == 4 &&
         fully_connected && bytes == 5120 * sizeof(half) &&
         custom_allreduce_current_device_is_sm70();
}

// Counter may overflow, but unsigned integer overflow is well-defined.
using FlagType = sm70_tile_runtime::FlagType;
using Signal = sm70_tile_runtime::Signal;
using RankData = sm70_tile_runtime::RankData;
using RankSignals = sm70_tile_runtime::RankSignals;

// like std::array, but aligned
template <typename T, int sz>
struct __align__(alignof(T) * sz) array_t {
  T data[sz];
  using type = T;
  static constexpr int size = sz;
};

// use packed type to maximize memory efficiency
// goal: generate ld.128 and st.128 instructions
template <typename T>
struct packed_t {
  // the (P)acked type for load/store
  using P = array_t<T, 16 / sizeof(T)>;
  // the (A)ccumulator type for reduction
  using A = array_t<float, 16 / sizeof(T)>;
};

#define DINLINE __device__ __forceinline__

// scalar cast functions
DINLINE float upcast_s(half val) { return __half2float(val); }

DINLINE float sm70_gemma_rms_norm_to_float(float val) { return val; }
DINLINE float sm70_gemma_rms_norm_to_float(half val) {
  return __half2float(val);
}

template <typename T>
DINLINE T downcast_s(float val);
template <>
DINLINE half downcast_s(float val) {
  return __float2half(val);
}

// scalar add functions
// for some reason when compiling with Pytorch, the + operator for half and
// bfloat is disabled so we call the intrinsics directly
DINLINE half& assign_add(half& a, half b) {
  a = __hadd(a, b);
  return a;
}
DINLINE float& assign_add(float& a, float b) { return a += b; }

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
DINLINE float upcast_s(nv_bfloat16 val) { return __bfloat162float(val); }
template <>
DINLINE nv_bfloat16 downcast_s(float val) {
  return __float2bfloat16(val);
}
DINLINE nv_bfloat16& assign_add(nv_bfloat16& a, nv_bfloat16 b) {
  a = __hadd(a, b);
  return a;
}
#endif

template <typename T, int N>
DINLINE array_t<T, N>& packed_assign_add(array_t<T, N>& a, array_t<T, N> b) {
#pragma unroll
  for (int i = 0; i < N; i++) {
    assign_add(a.data[i], b.data[i]);
  }
  return a;
}

template <typename T, int N>
DINLINE array_t<float, N> upcast(array_t<T, N> val) {
  if constexpr (std::is_same<T, float>::value) {
    return val;
  } else {
    array_t<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i++) {
      out.data[i] = upcast_s(val.data[i]);
    }
    return out;
  }
}

template <typename O>
DINLINE O downcast(array_t<float, O::size> val) {
  if constexpr (std::is_same<typename O::type, float>::value) {
    return val;
  } else {
    O out;
#pragma unroll
    for (int i = 0; i < O::size; i++) {
      out.data[i] = downcast_s<typename O::type>(val.data[i]);
    }
    return out;
  }
}

#if !defined(USE_ROCM)

static DINLINE void st_flag_release(FlagType* flag_addr, FlagType flag) {
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
  #else
  asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
  #endif
}

static DINLINE FlagType ld_flag_acquire(FlagType* flag_addr) {
  FlagType flag;
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
  #else
  asm volatile("ld.volatile.global.u32 %0, [%1]; membar.gl;"
               : "=r"(flag)
               : "l"(flag_addr));
  #endif
  return flag;
}

static DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}

static DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
  return flag;
}

static DINLINE void st_flag_sys_visible(FlagType* flag_addr, FlagType flag) {
  asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr)
               : "memory");
}

static DINLINE FlagType ld_flag_sys_visible(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.volatile.global.u32 %0, [%1]; membar.sys;"
               : "=r"(flag)
               : "l"(flag_addr)
               : "memory");
  return flag;
}

static DINLINE void membar_sys() { asm volatile("membar.sys;" ::: "memory"); }

// The TP4 pack32 route waits with volatile peer loads, then executes one
// system fence after the matching flag is visible. This preserves the input
// visibility contract without putting a system fence in every poll iteration.
template <int ngpus>
DINLINE void sm70_pack32_barrier_at_start(const RankSignals& sg,
                                          Signal* self_sg, int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    const unsigned int peer = threadIdx.x;
    auto peer_counter_ptr = &sg.signals[peer]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][peer];
    st_flag_sys_visible(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
    membar_sys();
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void sm70_pack32_barrier_at_end(const RankSignals& sg, Signal* self_sg,
                                        int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    const unsigned int peer = threadIdx.x;
    auto peer_counter_ptr = &sg.signals[peer]->end[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->end[blockIdx.x][peer];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

// This function is meant to be used as the first synchronization in the all
// reduce kernel. Publish the peer flag after a system fence, poll it with a
// volatile load, then execute one system fence after the matching value is
// visible. The post-poll fence preserves input visibility without putting a
// system fence in every spin-loop iteration.
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    // Write the expected counter value to peer and wait for correct value
    // from peer.
    st_flag_sys_visible(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
    membar_sys();
  }
  __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

// This function is meant to be used as the second or the final
// synchronization barrier in the all reduce kernel. If it's the final
// synchronization barrier, we don't need to make any visibility guarantees
// for prior memory accesses.
template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->end[blockIdx.x][threadIdx.x];
    // Write the expected counter value to peer and wait for correct value from
    // peer.
    if constexpr (!final_sync) {
      st_flag_release(peer_counter_ptr, flag);
      while (ld_flag_acquire(self_counter_ptr) != flag);
    } else {
      st_flag_volatile(peer_counter_ptr, flag);
      while (ld_flag_volatile(self_counter_ptr) != flag);
    }
  }
  if constexpr (!final_sync) __syncthreads();

  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

#else

template <int ngpus>
DINLINE void sm70_pack32_barrier_at_start(const RankSignals& sg,
                                          Signal* self_sg, int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    const unsigned int peer = threadIdx.x;
    __scoped_atomic_store_n(&sg.signals[peer]->start[blockIdx.x][rank], flag,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][peer],
                                  __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void sm70_pack32_barrier_at_end(const RankSignals& sg, Signal* self_sg,
                                        int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    const unsigned int peer = threadIdx.x;
    __scoped_atomic_store_n(&sg.signals[peer]->end[blockIdx.x][rank], flag,
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    while (__scoped_atomic_load_n(&self_sg->end[blockIdx.x][peer],
                                  __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    // simultaneously write to the corresponding flag of all ranks.
    // Latency = 1 p2p write
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                            flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    // wait until we got true from all ranks
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    // simultaneously write to the corresponding flag of all ranks.
    // Latency = 1 p2p write
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->end[blockIdx.x][rank],
                            flag,
                            final_sync ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    // wait until we got true from all ranks
    while (
        __scoped_atomic_load_n(&self_sg->end[blockIdx.x][threadIdx.x],
                               final_sync ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE,
                               __MEMORY_SCOPE_DEVICE) < flag);
  }
  if constexpr (!final_sync) __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

#endif

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}

// Adapted from SGLang-V100's SM70-capable one-shot push collective at
// haohervchb/sglang-V100@845b9fdf7a7e. SGLang uses positive zero as its empty
// slot sentinel. This variant preinitializes slots with a reserved FP16 NaN
// payload instead, preserving every finite payload bit, including signed zero.
DINLINE void sm70_push_escape_sentinel(half& value) {
  auto* bits = reinterpret_cast<uint16_t*>(&value);
  if (*bits == kSm70Tp4PushAllreduceSentinel) *bits = 0x7e00u;
}

DINLINE bool sm70_push_is_sentinel(const half& value) {
  const auto* bits = reinterpret_cast<const uint16_t*>(&value);
  return *bits == kSm70Tp4PushAllreduceSentinel;
}

template <typename P>
DINLINE void sm70_push_load_volatile_16b(P& value, const void* address,
                                         int offset) {
  static_assert(alignof(P) == 16 && sizeof(P) == 16);
  const auto* source = reinterpret_cast<const P*>(address) + offset;
  uint4 bits;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
               : "l"(source));
  value = *reinterpret_cast<const P*>(&bits);
}

template <typename P>
DINLINE void sm70_push_store_volatile_16b(const P& value, void* address,
                                          int offset) {
  static_assert(alignof(P) == 16 && sizeof(P) == 16);
  const uint4 bits = *reinterpret_cast<const uint4*>(&value);
  auto* destination = reinterpret_cast<P*>(address) + offset;
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(bits.x), "r"(bits.y), "r"(bits.z), "r"(bits.w),
                 "l"(destination));
}

template <typename P, int ngpus, typename A, int StartRank = 0>
DINLINE P sm70_push_reduce(P (&values)[ngpus]) {
  A accumulator = upcast(values[StartRank]);
#pragma unroll
  for (int rank = 1; rank < ngpus; ++rank) {
    packed_assign_add(accumulator, upcast(values[(StartRank + rank) % ngpus]));
  }
  return downcast<P>(accumulator);
}

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce_sum2(const P* ptrs_a[], const P* ptrs_b[], int idx) {
  P local = ptrs_a[0][idx];
  packed_assign_add(local, ptrs_b[0][idx]);
  A tmp = upcast(local);
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    local = ptrs_a[i][idx];
    packed_assign_add(local, ptrs_b[i][idx]);
    packed_assign_add(tmp, upcast(local));
  }
  return downcast<P>(tmp);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  // note: we don't reorder the address so the accumulation order is the same
  // for all ranks, ensuring bitwise identical results
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  // do the actual reduction
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

template <int ngpus>
__global__ void __launch_bounds__(512, 1)
    sm70_cross_device_reduce_1stage_pack32(RankData* _dp, RankSignals sg,
                                           Signal* self_sg,
                                           half* __restrict__ result, int rank,
                                           int size) {
  using P = array_t<half, 16>;
  using A = array_t<float, 16>;
  auto dp = *_dp;
  sm70_pack32_barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    reinterpret_cast<P*>(result)[idx] =
        packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  sm70_pack32_barrier_at_end<ngpus>(sg, self_sg, rank);
}

// Match the per-partition accumulation order of the TP4 two-stage reduction.
template <typename P, typename A>
DINLINE P sm70_push_reduce_partition(P (&values)[4], int owner) {
  switch (owner) {
    case 1:
      return sm70_push_reduce<P, 4, A, 1>(values);
    case 2:
      return sm70_push_reduce<P, 4, A, 2>(values);
    case 3:
      return sm70_push_reduce<P, 4, A, 3>(values);
    default:
      return sm70_push_reduce<P, 4, A>(values);
  }
}

DINLINE char* sm70_push_pick_ptr(const RankData& rd, int r) {
  return const_cast<char*>(reinterpret_cast<const char*>(
      (r == 0)
          ? rd.ptrs[0]
          : ((r == 1) ? rd.ptrs[1] : ((r == 2) ? rd.ptrs[2] : rd.ptrs[3]))));
}

DINLINE bool sm70_push_has_sentinel_u4(uint4 b) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(b.x, s) | __vcmpeq2(b.y, s) | __vcmpeq2(b.z, s) |
          __vcmpeq2(b.w, s)) != 0u;
}

DINLINE uint32_t sm70_push_escape_u32(uint32_t w) {
  if ((w & 0xffffu) == kSm70Tp4PushAllreduceSentinel)
    w = (w & 0xffff0000u) | 0x7e00u;
  if ((w >> 16) == kSm70Tp4PushAllreduceSentinel)
    w = (w & 0x0000ffffu) | 0x7e000000u;
  return w;
}

DINLINE uint4 sm70_push_escape_u4(uint4 b) {
  if (__builtin_expect(sm70_push_has_sentinel_u4(b), 0)) {
    b.x = sm70_push_escape_u32(b.x);
    b.y = sm70_push_escape_u32(b.y);
    b.z = sm70_push_escape_u32(b.z);
    b.w = sm70_push_escape_u32(b.w);
  }
  return b;
}

DINLINE uint4 sm70_push_ld_vol_u4(const uint4* p) {
  uint4 b;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(p));
  return b;
}

DINLINE void sm70_push_st_vol_u4(uint4* p, uint4 b) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w), "l"(p));
}

DINLINE uint32_t sm70_push_sum4_h2_exact(uint32_t w0, uint32_t w1, uint32_t w2,
                                         uint32_t w3) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w3));
  const half2 h = __float22half2_rn(make_float2(((f0.x + f1.x) + f2.x) + f3.x,
                                                ((f0.y + f1.y) + f2.y) + f3.y));
  return *reinterpret_cast<const uint32_t*>(&h);
}

DINLINE uint4 sm70_push_reduce4_u4_exact(uint4 r0, uint4 r1, uint4 r2,
                                         uint4 r3) {
  return make_uint4(sm70_push_sum4_h2_exact(r0.x, r1.x, r2.x, r3.x),
                    sm70_push_sum4_h2_exact(r0.y, r1.y, r2.y, r3.y),
                    sm70_push_sum4_h2_exact(r0.z, r1.z, r2.z, r3.z),
                    sm70_push_sum4_h2_exact(r0.w, r1.w, r2.w, r3.w));
}

template <int ngpus, bool RotatedOrder = false>
__global__ void __launch_bounds__(256, 4)
    sm70_cross_device_reduce_1stage_push(RankData push_buffers,
                                         const half* __restrict__ input,
                                         half* __restrict__ output, int rank,
                                         int packed_size) {
  static_assert(ngpus == kSm70Tp4PushAllreduceWorldSize);
  static_assert(kSm70Tp4PushAllreduceThreads == 128 &&
                kSm70Tp4PushAllreduceEpochs == 2);
  using P = typename packed_t<half>::P;

  char* const local_storage = sm70_push_pick_ptr(push_buffers, rank);
  auto* const local_epochs = reinterpret_cast<uint32_t*>(local_storage);
  constexpr int packed_stride = kSm70Tp4PushAllreduceMaxBytes / sizeof(P);
  const int p0 = rank ^ 1, p1 = rank ^ 2, p2 = rank ^ 3;
  char* const b_p0 =
      sm70_push_pick_ptr(push_buffers, p0) + kSm70Tp4PushAllreduceSignalBytes;
  char* const b_p1 =
      sm70_push_pick_ptr(push_buffers, p1) + kSm70Tp4PushAllreduceSignalBytes;
  char* const b_p2 =
      sm70_push_pick_ptr(push_buffers, p2) + kSm70Tp4PushAllreduceSignalBytes;
  char* const l_base = local_storage + kSm70Tp4PushAllreduceSignalBytes;
  const uint4 empty =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);

  const int first_offset = blockIdx.x * blockDim.x + threadIdx.x;
  const int grid_stride = gridDim.x * blockDim.x;
  uint32_t last_epoch = 0;

  for (int offset = first_offset; offset < packed_size; offset += grid_stride) {
    const int tile = offset >> 7;
    const uint32_t epoch = local_epochs[tile];
    last_epoch = epoch;
    const size_t ep_bytes =
        static_cast<size_t>(epoch * ngpus * packed_stride) * sizeof(P);
    const size_t own_off =
        ep_bytes + static_cast<size_t>(rank * packed_stride) * sizeof(P);
    const uint4 val_u4 = sm70_push_escape_u4(
        __ldg(reinterpret_cast<const uint4*>(input) + offset));
    sm70_push_st_vol_u4(reinterpret_cast<uint4*>(b_p0 + own_off) + offset,
                        val_u4);
    sm70_push_st_vol_u4(reinterpret_cast<uint4*>(b_p1 + own_off) + offset,
                        val_u4);
    sm70_push_st_vol_u4(reinterpret_cast<uint4*>(b_p2 + own_off) + offset,
                        val_u4);

    uint4* const src_p0 =
        reinterpret_cast<uint4*>(l_base + ep_bytes +
                                 static_cast<size_t>(p0 * packed_stride) *
                                     sizeof(P)) +
        offset;
    uint4* const src_p1 =
        reinterpret_cast<uint4*>(l_base + ep_bytes +
                                 static_cast<size_t>(p1 * packed_stride) *
                                     sizeof(P)) +
        offset;
    uint4* const src_p2 =
        reinterpret_cast<uint4*>(l_base + ep_bytes +
                                 static_cast<size_t>(p2 * packed_stride) *
                                     sizeof(P)) +
        offset;

    uint4 pv0, pv1, pv2;
    unsigned done = 0u;
    while (done != 7u) {
      if ((done & 1u) == 0u) {
        pv0 = sm70_push_ld_vol_u4(src_p0);
        if (!sm70_push_has_sentinel_u4(pv0)) {
          sm70_push_st_vol_u4(src_p0, empty);
          done |= 1u;
        }
      }
      if ((done & 2u) == 0u) {
        pv1 = sm70_push_ld_vol_u4(src_p1);
        if (!sm70_push_has_sentinel_u4(pv1)) {
          sm70_push_st_vol_u4(src_p1, empty);
          done |= 2u;
        }
      }
      if ((done & 4u) == 0u) {
        pv2 = sm70_push_ld_vol_u4(src_p2);
        if (!sm70_push_has_sentinel_u4(pv2)) {
          sm70_push_st_vol_u4(src_p2, empty);
          done |= 4u;
        }
      }
    }

    // Pure-register XOR inverse permutation -> canonical (r0, r1, r2, r3)
    // eliminates the 96-byte per-thread local-memory stack spill completely.
    const bool r_bit0 = (rank & 1) != 0;
    const bool r_bit1 = (rank & 2) != 0;
    const uint4 a0 = r_bit0 ? pv0 : val_u4;
    const uint4 a1 = r_bit0 ? val_u4 : pv0;
    const uint4 a2 = r_bit0 ? pv2 : pv1;
    const uint4 a3 = r_bit0 ? pv1 : pv2;
    const uint4 r0 = r_bit1 ? a2 : a0;
    const uint4 r1 = r_bit1 ? a3 : a1;
    const uint4 r2 = r_bit1 ? a0 : a2;
    const uint4 r3 = r_bit1 ? a1 : a3;

    uint4 reduced;
    if constexpr (RotatedOrder) {
      const int partition = offset / (packed_size / ngpus);
      const int owner = partition < ngpus ? partition : ngpus - 1;
      switch (owner) {
        case 1:
          reduced = sm70_push_reduce4_u4_exact(r1, r2, r3, r0);
          break;
        case 2:
          reduced = sm70_push_reduce4_u4_exact(r2, r3, r0, r1);
          break;
        case 3:
          reduced = sm70_push_reduce4_u4_exact(r3, r0, r1, r2);
          break;
        default:
          reduced = sm70_push_reduce4_u4_exact(r0, r1, r2, r3);
          break;
      }
    } else {
      reduced = sm70_push_reduce4_u4_exact(r0, r1, r2, r3);
    }
    reinterpret_cast<uint4*>(output)[offset] = reduced;
  }

  __syncthreads();
  if ((threadIdx.x & 127) == 0 && first_offset < packed_size) {
    if (first_offset + grid_stride >= packed_size) {
      local_epochs[first_offset >> 7] = last_epoch ^ 1u;
    } else {
      for (int offset = first_offset; offset < packed_size;
           offset += grid_stride) {
        local_epochs[offset >> 7] ^= 1u;
      }
    }
  }
}

template <bool SumTwoInputs>
__global__ void __launch_bounds__(kSm70Tp2PushAllreduceThreads, 1)
    sm70_tp2_cross_device_reduce_1stage_push(RankData push_buffers,
                                             const half* __restrict__ input_a,
                                             const half* __restrict__ input_b,
                                             half* __restrict__ output,
                                             int rank, int packed_size) {
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;

  const int peer_rank = 1 - rank;
  auto* local_storage =
      const_cast<char*>(reinterpret_cast<const char*>(push_buffers.ptrs[rank]));
  auto* peer_storage = const_cast<char*>(
      reinterpret_cast<const char*>(push_buffers.ptrs[peer_rank]));
  auto* local_epochs = reinterpret_cast<uint32_t*>(local_storage);
  const uint32_t epoch = local_epochs[blockIdx.x];
  constexpr int packed_stride = kSm70Tp2PushAllreduceMaxBytes / sizeof(P);
  const int epoch_offset = static_cast<int>(epoch) * packed_stride;
  const int offset = blockIdx.x * kSm70Tp2PushAllreduceThreads + threadIdx.x;

  if (offset < packed_size) {
    P own = reinterpret_cast<const P*>(input_a)[offset];
    if constexpr (SumTwoInputs) {
      packed_assign_add(own, reinterpret_cast<const P*>(input_b)[offset]);
    }
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      sm70_push_escape_sentinel(own.data[element]);
    }

    void* destination = peer_storage + kSm70Tp2PushAllreduceSignalBytes +
                        epoch_offset * sizeof(P);
    sm70_push_store_volatile_16b(own, destination, offset);

    void* source = local_storage + kSm70Tp2PushAllreduceSignalBytes +
                   epoch_offset * sizeof(P);
    P peer_val;
    while (true) {
      sm70_push_load_volatile_16b(peer_val, source, offset);
      bool missing = false;
#pragma unroll
      for (int element = 0; element < P::size; ++element) {
        missing |= sm70_push_is_sentinel(peer_val.data[element]);
      }
      if (!missing) break;
    }

    P empty;
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      *reinterpret_cast<uint16_t*>(&empty.data[element]) =
          kSm70Tp4PushAllreduceSentinel;
    }
    sm70_push_store_volatile_16b(empty, source, offset);

    P peers[2];
    peers[0] = rank == 0 ? own : peer_val;
    peers[1] = rank == 0 ? peer_val : own;
    reinterpret_cast<P*>(output)[offset] = sm70_push_reduce<P, 2, A>(peers);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    local_epochs[blockIdx.x] = epoch ^ 1u;
  }
}

template <int ngpus>
__global__ void __launch_bounds__(1024, 1)
    sm70_cross_device_reduce_sum2_1stage_push(RankData push_buffers,
                                              const half* __restrict__ input_a,
                                              const half* __restrict__ input_b,
                                              half* __restrict__ output,
                                              int rank, int packed_size) {
  static_assert(ngpus == kSm70Tp4PushAllreduceWorldSize);
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;

  auto* local_storage =
      const_cast<char*>(reinterpret_cast<const char*>(push_buffers.ptrs[rank]));
  auto* local_epochs = reinterpret_cast<uint32_t*>(local_storage);
  constexpr int packed_stride = kSm70Tp4PushAllreduceMaxBytes / sizeof(P);
  const int first_offset = blockIdx.x * blockDim.x + threadIdx.x;

  for (int offset = first_offset; offset < packed_size;
       offset += gridDim.x * blockDim.x) {
    const int tile = offset / kSm70Tp4PushAllreduceThreads;
    const uint32_t epoch = local_epochs[tile];
    const int epoch_offset = epoch * ngpus * packed_stride;
    P value_a = reinterpret_cast<const P*>(input_a)[offset];
    const P value_b = reinterpret_cast<const P*>(input_b)[offset];
    packed_assign_add(value_a, value_b);
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      sm70_push_escape_sentinel(value_a.data[element]);
    }

#pragma unroll
    for (int destination_rank = 0; destination_rank < ngpus;
         ++destination_rank) {
      auto* destination_base = const_cast<char*>(
          reinterpret_cast<const char*>(push_buffers.ptrs[destination_rank]));
      void* destination = destination_base + kSm70Tp4PushAllreduceSignalBytes +
                          (epoch_offset + rank * packed_stride) * sizeof(P);
      sm70_push_store_volatile_16b(value_a, destination, offset);
    }

    P peer_values[ngpus];
    while (true) {
      bool has_empty_slot = false;
#pragma unroll
      for (int source_rank = 0; source_rank < ngpus; ++source_rank) {
        const void* source =
            local_storage + kSm70Tp4PushAllreduceSignalBytes +
            (epoch_offset + source_rank * packed_stride) * sizeof(P);
        sm70_push_load_volatile_16b(peer_values[source_rank], source, offset);
#pragma unroll
        for (int element = 0; element < P::size; ++element) {
          has_empty_slot |=
              sm70_push_is_sentinel(peer_values[source_rank].data[element]);
        }
      }
      if (!has_empty_slot) break;
    }

    reinterpret_cast<P*>(output)[offset] =
        sm70_push_reduce<P, ngpus, A>(peer_values);

    P empty;
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      *reinterpret_cast<uint16_t*>(&empty.data[element]) =
          kSm70Tp4PushAllreduceSentinel;
    }
#pragma unroll
    for (int source_rank = 0; source_rank < ngpus; ++source_rank) {
      void* source = local_storage + kSm70Tp4PushAllreduceSignalBytes +
                     (epoch_offset + source_rank * packed_stride) * sizeof(P);
      sm70_push_store_volatile_16b(empty, source, offset);
    }
  }

  __syncthreads();
  if ((threadIdx.x % kSm70Tp4PushAllreduceThreads) == 0 &&
      first_offset < packed_size) {
    for (int offset = first_offset; offset < packed_size;
         offset += gridDim.x * blockDim.x) {
      const int tile = offset / kSm70Tp4PushAllreduceThreads;
      local_epochs[tile] =
          (local_epochs[tile] + 1) % kSm70Tp4PushAllreduceEpochs;
    }
  }
}

// Fine-grained two-level push reduction for the 4+4 NVLink topology used by
// the TP8 GLM verifier. Every packed lane first pushes its FP16 input within
// its four-GPU clique, forms an ordered FP32 clique partial, and exchanges the
// partial only with the directly connected rank in the other clique. The
// resulting tree is exactly (r0+r1+r2+r3) + (r4+r5+r6+r7).
template <bool SumTwoInputs>
static __global__ void __launch_bounds__(kSm70Tp8HierarchicalPushThreads, 1)
    sm70_tp8_hierarchical_reduce_push(RankData push_buffers,
                                      const half* __restrict__ input_a,
                                      const half* __restrict__ input_b,
                                      half* __restrict__ output, int rank,
                                      int packed_size) {
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  using F = array_t<float, 4>;

  constexpr int packed_stride =
      kSm70Tp8HierarchicalAllreduce64KiBBytes / sizeof(P);
  constexpr uint32_t fp32_sentinel = 0x7f7f7f7f;
  const int clique_base = rank < 4 ? 0 : 4;
  const int source_slot = rank - clique_base;
  const int pair_rank = rank < 4 ? rank + 4 : rank - 4;
  auto* local_storage =
      const_cast<char*>(reinterpret_cast<const char*>(push_buffers.ptrs[rank]));
  auto* local_epochs = reinterpret_cast<uint32_t*>(local_storage);
  const uint32_t epoch = local_epochs[blockIdx.x];
  const int clique_epoch_offset =
      epoch * kSm70Tp8HierarchicalPushCliqueSize * packed_stride;
  const int cross_epoch_offset = epoch * 2 * packed_stride;
  char* const local_clique =
      local_storage + kSm70Tp8HierarchicalPushSignalBytes;
  char* const local_cross = local_clique + kSm70Tp8HierarchicalPushCliqueBytes;

  for (int offset = blockIdx.x * blockDim.x + threadIdx.x; offset < packed_size;
       offset += gridDim.x * blockDim.x) {
    P value = reinterpret_cast<const P*>(input_a)[offset];
    if constexpr (SumTwoInputs) {
      packed_assign_add(value, reinterpret_cast<const P*>(input_b)[offset]);
    }
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      sm70_push_escape_sentinel(value.data[element]);
    }

#pragma unroll
    for (int destination_slot = 0;
         destination_slot < kSm70Tp8HierarchicalPushCliqueSize;
         ++destination_slot) {
      const int destination_rank = clique_base + destination_slot;
      auto* destination_storage = const_cast<char*>(
          reinterpret_cast<const char*>(push_buffers.ptrs[destination_rank]));
      void* destination =
          destination_storage + kSm70Tp8HierarchicalPushSignalBytes +
          (clique_epoch_offset + source_slot * packed_stride) * sizeof(P);
      sm70_push_store_volatile_16b(value, destination, offset);
    }

    P peer_values[kSm70Tp8HierarchicalPushCliqueSize];
    while (true) {
      bool has_empty_slot = false;
#pragma unroll
      for (int peer_slot = 0; peer_slot < kSm70Tp8HierarchicalPushCliqueSize;
           ++peer_slot) {
        const void* source =
            local_clique +
            (clique_epoch_offset + peer_slot * packed_stride) * sizeof(P);
        sm70_push_load_volatile_16b(peer_values[peer_slot], source, offset);
#pragma unroll
        for (int element = 0; element < P::size; ++element) {
          has_empty_slot |=
              sm70_push_is_sentinel(peer_values[peer_slot].data[element]);
        }
      }
      if (!has_empty_slot) break;
    }

    A partial = upcast(peer_values[0]);
#pragma unroll
    for (int peer_slot = 1; peer_slot < kSm70Tp8HierarchicalPushCliqueSize;
         ++peer_slot) {
      packed_assign_add(partial, upcast(peer_values[peer_slot]));
    }
#pragma unroll
    for (int element = 0; element < A::size; ++element) {
      auto* bits = reinterpret_cast<uint32_t*>(&partial.data[element]);
      if (*bits == fp32_sentinel) *bits = 0x7fc00000;
    }

    auto* pair_storage = const_cast<char*>(
        reinterpret_cast<const char*>(push_buffers.ptrs[pair_rank]));
    void* pair_cross = pair_storage + kSm70Tp8HierarchicalPushSignalBytes +
                       kSm70Tp8HierarchicalPushCliqueBytes;
    const auto* partial_words = reinterpret_cast<const F*>(&partial);
    sm70_push_store_volatile_16b(partial_words[0], pair_cross,
                                 cross_epoch_offset + 2 * offset);
    sm70_push_store_volatile_16b(partial_words[1], pair_cross,
                                 cross_epoch_offset + 2 * offset + 1);

    F pair_words[2];
    while (true) {
      bool has_empty_slot = false;
      sm70_push_load_volatile_16b(pair_words[0], local_cross,
                                  cross_epoch_offset + 2 * offset);
      sm70_push_load_volatile_16b(pair_words[1], local_cross,
                                  cross_epoch_offset + 2 * offset + 1);
#pragma unroll
      for (int word = 0; word < 2; ++word) {
#pragma unroll
        for (int element = 0; element < F::size; ++element) {
          has_empty_slot |=
              *reinterpret_cast<const uint32_t*>(
                  &pair_words[word].data[element]) == fp32_sentinel;
        }
      }
      if (!has_empty_slot) break;
    }

    A pair_partial;
#pragma unroll
    for (int element = 0; element < F::size; ++element) {
      pair_partial.data[element] = pair_words[0].data[element];
      pair_partial.data[element + F::size] = pair_words[1].data[element];
    }
    A total = rank < 4 ? partial : pair_partial;
    packed_assign_add(total, rank < 4 ? pair_partial : partial);
    reinterpret_cast<P*>(output)[offset] = downcast<P>(total);

    P empty_input;
#pragma unroll
    for (int element = 0; element < P::size; ++element) {
      *reinterpret_cast<uint16_t*>(&empty_input.data[element]) =
          kSm70Tp4PushAllreduceSentinel;
    }
#pragma unroll
    for (int peer_slot = 0; peer_slot < kSm70Tp8HierarchicalPushCliqueSize;
         ++peer_slot) {
      void* source =
          local_clique +
          (clique_epoch_offset + peer_slot * packed_stride) * sizeof(P);
      sm70_push_store_volatile_16b(empty_input, source, offset);
    }

    F empty_cross;
#pragma unroll
    for (int element = 0; element < F::size; ++element) {
      *reinterpret_cast<uint32_t*>(&empty_cross.data[element]) = fp32_sentinel;
    }
    sm70_push_store_volatile_16b(empty_cross, local_cross,
                                 cross_epoch_offset + 2 * offset);
    sm70_push_store_volatile_16b(empty_cross, local_cross,
                                 cross_epoch_offset + 2 * offset + 1);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    local_epochs[blockIdx.x] = (epoch + 1) % kSm70Tp8HierarchicalPushEpochs;
  }
}

// The opaque FP32-residual Gemma norm uses an eight-warp reduction. Share its
// arithmetic across peer-pull and peer-push collectives, including explicit
// FMA and cast boundaries. The caller publishes values and synchronizes first,
// then synchronizes again before consuming inverse_rms.
__device__ __forceinline__ void sm70_gemma_eight_warp_inverse(
    const float* shared_values, float* warp_sum, float& inverse_rms,
    float epsilon) {
  constexpr int Width = 5120;
  const int tid = threadIdx.x;
  if (tid < 256) {
    float v[24] = {};
#pragma unroll
    for (int chunk = 0; chunk < 3; ++chunk) {
      int col = tid * 8 + chunk * 2048;
      if (col < Width) {
        float4 s0 = reinterpret_cast<const float4*>(shared_values + col)[0];
        float4 s1 = reinterpret_cast<const float4*>(shared_values + col)[1];
        v[chunk * 8] = s0.x;
        v[chunk * 8 + 1] = s0.y;
        v[chunk * 8 + 2] = s0.z;
        v[chunk * 8 + 3] = s0.w;
        v[chunk * 8 + 4] = s1.x;
        v[chunk * 8 + 5] = s1.y;
        v[chunk * 8 + 6] = s1.z;
        v[chunk * 8 + 7] = s1.w;
      }
    }
    float variance = __fmul_rn(v[1], v[1]);
    variance = __fmaf_rn(v[0], v[0], variance);
#pragma unroll
    for (int i = 2; i < 16; ++i) variance = __fmaf_rn(v[i], v[i], variance);
#pragma unroll
    for (int i = 16; i < 24; ++i)
      variance = __fadd_rn(__fmul_rn(v[i], v[i]), variance);
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
      variance =
          __fadd_rn(variance, __shfl_xor_sync(0xffffffff, variance, offset));
    if ((tid & 31) == 0) warp_sum[tid / 32] = variance;
  }
  __syncthreads();
  if (tid == 0) {
    float partial[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partial[i] = __fadd_rn(warp_sum[i], warp_sum[i + 4]);
    float total = __fadd_rn(__fadd_rn(partial[0], partial[2]),
                            __fadd_rn(partial[1], partial[3]));
    float mean = __fmaf_rn(total, 1.0f / Width, epsilon), inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean));
    inverse_rms = inv;
  }
}

// This prototype deliberately stays narrow: it mirrors the FP32 Gemma RMSNorm
// reduction order for a [tokens, 5120] FP16 projection. Each CTA handles one
// row, retains the normal all-reduce peer order, and applies only its local
// residual after the peer reduction.
template <int Threads, int ngpus, typename ResidualT, typename WeightT,
          bool EightWarpOrder = false>
__global__ void __launch_bounds__(Threads, 1) sm70_peer_reduce_gemma_rms_norm(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    const ResidualT* __restrict__ residual, const WeightT* __restrict__ weight,
    half* __restrict__ normalized_out, float* __restrict__ residual_out,
    int rank, float epsilon, half* k16_out, int num_tokens) {
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  constexpr int kPackedWidth = P::size;
  constexpr int kVarianceVectorWidth = 4;

  __shared__ __align__(16) float residual_values[kSm70GemmaRmsNormHiddenSize];
  __shared__ float inverse_rms;
  __shared__ float warp_sum[8];
  using BlockReduce = cub::BlockReduce<float, Threads>;
  __shared__ typename BlockReduce::TempStorage reduce_store;

  const int row = blockIdx.x;
  const int row_offset = row * kSm70GemmaRmsNormHiddenSize;
  const int packed_per_row = kSm70GemmaRmsNormHiddenSize / kPackedWidth;
  const int tid = threadIdx.x;
  auto dp = *_dp;

  barrier_at_start<ngpus>(sg, self_sg, rank);

  for (int packed_idx = tid; packed_idx < packed_per_row;
       packed_idx += blockDim.x) {
    const P reduced = packed_reduce<P, ngpus, A>(
        (const P**)&dp.ptrs[0], row * packed_per_row + packed_idx);
    const int element_offset = row_offset + packed_idx * kPackedWidth;
#pragma unroll
    for (int i = 0; i < kPackedWidth; ++i) {
      const float value =
          __half2float(reduced.data[i]) +
          sm70_gemma_rms_norm_to_float(residual[element_offset + i]);
      residual_values[packed_idx * kPackedWidth + i] = value;
      residual_out[element_offset + i] = value;
    }
  }
  __syncthreads();

  if constexpr (EightWarpOrder) {
    sm70_gemma_eight_warp_inverse(residual_values, warp_sum, inverse_rms,
                                  epsilon);
  } else {
    // Match rms_norm_kernel<float, 4, 2>: each thread consumes vector indices
    // tid, tid + blockDim.x, ... and CUB reduces the resulting partial sums.
    float variance = 0.0f;
    for (int vector_idx = tid;
         vector_idx < kSm70GemmaRmsNormHiddenSize / kVarianceVectorWidth;
         vector_idx += blockDim.x) {
      const int element_offset = vector_idx * kVarianceVectorWidth;
#pragma unroll
      for (int i = 0; i < kVarianceVectorWidth; ++i) {
        const float value = residual_values[element_offset + i];
        variance += value * value;
      }
    }
    variance =
        BlockReduce(reduce_store).Reduce(variance, CubAddOp{}, blockDim.x);

    if (tid == 0) {
      inverse_rms = rsqrtf(variance / kSm70GemmaRmsNormHiddenSize + epsilon);
    }
  }
  __syncthreads();

  for (int vector_idx = tid;
       vector_idx < kSm70GemmaRmsNormHiddenSize / kVarianceVectorWidth;
       vector_idx += blockDim.x) {
    const int element_offset = vector_idx * kVarianceVectorWidth;
#pragma unroll
    for (int i = 0; i < kVarianceVectorWidth; ++i) {
      const int column = element_offset + i;
      const float gemma_weight =
          sm70_gemma_rms_norm_to_float(weight[column]) + 1.0f;
      const half value =
          __float2half_rn(residual_values[column] * inverse_rms * gemma_weight);
      normalized_out[row_offset + column] = value;
      if (k16_out != nullptr) {
        const size_t index =
            (static_cast<size_t>(column / 16) * num_tokens + row) * 16 +
            column % 16;
        k16_out[index] = value;
      }
    }
  }

  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

// Benchmark-only SM70 counterpart of NCCL's fused LSA RMSNorm example:
// reduce-scatter token rows, apply the mixed-dtype Gemma RMSNorm locally, then
// all-gather by writing the owned normalized rows into every peer output.
// Each rank launches one CTA per owned token and therefore moves the same
// asymptotic peer traffic as ring reduce-scatter + all-gather, without
// materializing an intermediate all-reduce tensor.
template <int Threads, int ngpus, typename ResidualT, typename WeightT>
__global__ void __launch_bounds__(Threads, 1)
    sm70_peer_reduce_scatter_gemma_rms_norm_all_gather(
        RankData* _input_dp, RankData* _output_dp, RankSignals sg,
        Signal* self_sg, const ResidualT* __restrict__ residual,
        const WeightT* __restrict__ weight, float* __restrict__ residual_out,
        int rank, int num_tokens, float epsilon) {
  static_assert(ngpus == 2 || ngpus == 4);
  static_assert(std::is_same_v<ResidualT, float>);
  using H4 = array_t<half, 4>;
  constexpr int kVarianceVectorWidth = 4;
  constexpr int kVectorsPerRow =
      kSm70GemmaRmsNormHiddenSize / kVarianceVectorWidth;
  constexpr int kVectorsPerThread = (kVectorsPerRow + Threads - 1) / Threads;

  __shared__ float inverse_rms;
  // Preserve the accepted local GemmaNorm reduction topology. The valid-item
  // count below limits participation to the threads in this launch.
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduce_store;

  const int tokens_per_rank = num_tokens / ngpus;
  const int tid = threadIdx.x;
  auto input_dp = *_input_dp;
  auto output_dp = *_output_dp;

  barrier_at_start<ngpus>(sg, self_sg, rank);

  for (int local_row = blockIdx.x; local_row < tokens_per_rank;
       local_row += gridDim.x) {
    const int row = rank * tokens_per_rank + local_row;
    const int vector_row_offset = row * kVectorsPerRow;
    float4 row_values[kVectorsPerThread];
    float variance = 0.0f;
#pragma unroll
    for (int iter = 0; iter < kVectorsPerThread; ++iter) {
      const int vector_idx = tid + iter * Threads;
      if (vector_idx >= kVectorsPerRow) continue;
      const int global_vector_idx = vector_row_offset + vector_idx;
      const H4 r0 =
          reinterpret_cast<const H4*>(input_dp.ptrs[0])[global_vector_idx];
      float4 reduced_f =
          make_float4(__half2float(r0.data[0]), __half2float(r0.data[1]),
                      __half2float(r0.data[2]), __half2float(r0.data[3]));
#pragma unroll
      for (int peer = 1; peer < ngpus; ++peer) {
        const H4 peer_value =
            reinterpret_cast<const H4*>(input_dp.ptrs[peer])[global_vector_idx];
        // Accumulate across ranks in FP32 to prevent intermediate FP16
        // overflow (>65504 -> +/-inf -> NaN in RMS variance) when summing
        // 4 or 8 partial outputs before adding the FP32 residual.
        reduced_f.x += __half2float(peer_value.data[0]);
        reduced_f.y += __half2float(peer_value.data[1]);
        reduced_f.z += __half2float(peer_value.data[2]);
        reduced_f.w += __half2float(peer_value.data[3]);
      }
      const float4 residual_value =
          reinterpret_cast<const float4*>(residual)[global_vector_idx];
      float4 value;
      value.x = reduced_f.x + residual_value.x;
      value.y = reduced_f.y + residual_value.y;
      value.z = reduced_f.z + residual_value.z;
      value.w = reduced_f.w + residual_value.w;
      row_values[iter] = value;
      // Keep the public [M, H] residual shape so the compiled model graph does
      // not change shape.  Only this rank's persistent token shard is valid;
      // the next fused boundary reads the same shard and ignores other rows.
      reinterpret_cast<float4*>(residual_out)[global_vector_idx] = value;
      // Match the accepted local GemmaNorm exactly: each thread accumulates
      // vector indices tid, tid + Threads, ... in x/y/z/w order before CUB.
      variance += value.x * value.x;
      variance += value.y * value.y;
      variance += value.z * value.z;
      variance += value.w * value.w;
    }
    variance =
        BlockReduce(reduce_store).Reduce(variance, CubAddOp{}, blockDim.x);
    if (tid == 0) {
      inverse_rms = rsqrtf(variance / kSm70GemmaRmsNormHiddenSize + epsilon);
    }
    __syncthreads();

    const float scale = inverse_rms;
#pragma unroll
    for (int iter = 0; iter < kVectorsPerThread; ++iter) {
      const int vector_idx = tid + iter * Threads;
      if (vector_idx >= kVectorsPerRow) continue;
      const int column = vector_idx * kVarianceVectorWidth;
      const float4 value = row_values[iter];
      H4 normalized_pack;
      normalized_pack.data[0] = __float2half_rn(
          value.x * scale *
          (sm70_gemma_rms_norm_to_float(weight[column]) + 1.0f));
      normalized_pack.data[1] = __float2half_rn(
          value.y * scale *
          (sm70_gemma_rms_norm_to_float(weight[column + 1]) + 1.0f));
      normalized_pack.data[2] = __float2half_rn(
          value.z * scale *
          (sm70_gemma_rms_norm_to_float(weight[column + 2]) + 1.0f));
      normalized_pack.data[3] = __float2half_rn(
          value.w * scale *
          (sm70_gemma_rms_norm_to_float(weight[column + 3]) + 1.0f));
#pragma unroll
      for (int peer = 0; peer < ngpus; ++peer) {
        auto* peer_output =
            reinterpret_cast<H4*>(const_cast<void*>(output_dp.ptrs[peer]));
        peer_output[vector_row_offset + vector_idx] = normalized_pack;
      }
    }
    // CUB's temporary storage is reused by the next persistent row.
    __syncthreads();
  }

  // The normalized rows are written directly into peer IPC buffers.  Unlike
  // an ordinary final all-reduce barrier, this barrier must publish those
  // remote stores before a peer starts its local output copy.
  barrier_at_end<ngpus>(sg, self_sg, rank);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) sm70_tile_runtime_reduce_kernel(
    RankData* _dp, RankSignals sg, Signal* self_sg, const T* __restrict__ input,
    T* __restrict__ staging, T* __restrict__ result, int rank, int packed_size,
    int tile_packed_size, int tile_count, int compute_iters) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;

  const int tid = threadIdx.x;
  auto dp = *_dp;

  for (int tile_id = blockIdx.x; tile_id < tile_count; tile_id += gridDim.x) {
    const int begin = tile_id * tile_packed_size;
    const int end = min(begin + tile_packed_size, packed_size);

    unsigned spin = static_cast<unsigned>(tid);
    for (int idx = begin + tid; idx < end; idx += blockDim.x) {
      P value = reinterpret_cast<const P*>(input)[idx];
      for (int iter = 0; iter < compute_iters; ++iter) {
#if !defined(USE_ROCM)
        asm volatile("mov.u32 %0, %0;" : "+r"(spin));
#endif
      }
      reinterpret_cast<P*>(staging)[idx] = value;
    }

    __syncthreads();

    const FlagType flag = self_sg->_flag[tile_id] + 1;
    if (tid < ngpus) {
      auto peer_flag = &sg.signals[tid]->start[tile_id][rank];
      st_flag_sys_visible(peer_flag, flag);
    }

    if (tid < ngpus) {
      auto self_flag = &self_sg->start[tile_id][tid];
      while (ld_flag_sys_visible(self_flag) != flag);
    }

    __syncthreads();

    for (int idx = begin + tid; idx < end; idx += blockDim.x) {
      reinterpret_cast<P*>(result)[idx] =
          packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
    }

    __syncthreads();
    if (tid == 0) {
      self_sg->_flag[tile_id] = flag;
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) sm70_tile_runtime_engine_kernel(
    RankData* _dp, RankSignals sg, Signal* self_sg, const T* __restrict__ input,
    T* __restrict__ staging, T* __restrict__ result, int rank, int packed_size,
    int tile_packed_size, int tile_count, int producer_blocks,
    int reducer_blocks, int compute_iters) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;

  const int tid = threadIdx.x;
  auto dp = *_dp;

  if (blockIdx.x < producer_blocks) {
    for (int tile_id = blockIdx.x; tile_id < tile_count;
         tile_id += producer_blocks) {
      const int begin = tile_id * tile_packed_size;
      const int end = min(begin + tile_packed_size, packed_size);

      unsigned spin = static_cast<unsigned>(tid);
      for (int idx = begin + tid; idx < end; idx += blockDim.x) {
        P value = reinterpret_cast<const P*>(input)[idx];
        for (int iter = 0; iter < compute_iters; ++iter) {
#if !defined(USE_ROCM)
          asm volatile("mov.u32 %0, %0;" : "+r"(spin));
#endif
        }
        reinterpret_cast<P*>(staging)[idx] = value;
      }

      __syncthreads();

      const FlagType flag = self_sg->_flag[tile_id] + 1;
      if (tid < ngpus) {
        auto peer_flag = &sg.signals[tid]->start[tile_id][rank];
        st_flag_sys_visible(peer_flag, flag);
      }
    }
    return;
  }

  const int reducer_block = blockIdx.x - producer_blocks;
  for (int tile_id = reducer_block; tile_id < tile_count;
       tile_id += reducer_blocks) {
    const int begin = tile_id * tile_packed_size;
    const int end = min(begin + tile_packed_size, packed_size);
    const FlagType flag = self_sg->_flag[tile_id] + 1;

    if (tid < ngpus) {
      auto self_flag = &self_sg->start[tile_id][tid];
      while (ld_flag_sys_visible(self_flag) != flag);
    }

    __syncthreads();

    for (int idx = begin + tid; idx < end; idx += blockDim.x) {
      reinterpret_cast<P*>(result)[idx] =
          packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
    }

    __syncthreads();
    if (tid == 0) {
      self_sg->_flag[tile_id] = flag;
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1)
    sm70_tile_runtime_wait_reduce_kernel(RankData* _dp, RankSignals sg,
                                         Signal* self_sg,
                                         T* __restrict__ result, int rank,
                                         int packed_size, int tile_packed_size,
                                         int tile_count) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;

  const int tid = threadIdx.x;
  auto dp = *_dp;

  for (int tile_id = blockIdx.x; tile_id < tile_count; tile_id += gridDim.x) {
    const int begin = tile_id * tile_packed_size;
    const int end = min(begin + tile_packed_size, packed_size);
    const FlagType flag = self_sg->_flag[tile_id] + 1;

    if (tid < ngpus) {
      auto self_flag = &self_sg->start[tile_id][tid];
      while (ld_flag_sys_visible(self_flag) != flag);
    }

    __syncthreads();

    for (int idx = begin + tid; idx < end; idx += blockDim.x) {
      reinterpret_cast<P*>(result)[idx] =
          packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
    }

    __syncthreads();
    if (tid == 0) {
      self_sg->_flag[tile_id] = flag;
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_sum2_1stage(RankData* _dp_a, RankData* _dp_b,
                                    RankSignals sg, Signal* self_sg,
                                    T* __restrict__ result, int rank,
                                    int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp_a = *_dp_a;
  auto dp_b = *_dp_b;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce_sum2<P, ngpus, A>(
        (const P**)&dp_a.ptrs[0], (const P**)&dp_b.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

template <typename P>
DINLINE P* get_tmp_buf(Signal* sg) {
  return (P*)(((Signal*)sg) + 1);
}

DINLINE FlagType sm70_tp8_clique_barrier(const RankSignals& sg, Signal* self_sg,
                                         int rank, int signal_slot) {
  const int tid = threadIdx.x;
  const int clique_base = rank < 4 ? 0 : 4;
  const FlagType flag = self_sg->_flag[0] + 1;
  if (tid < 4) {
    const int peer = clique_base + tid;
    st_flag_sys_visible(&sg.signals[peer]->start[signal_slot][rank], flag);
    while (ld_flag_sys_visible(&self_sg->start[signal_slot][peer]) != flag);
  }
  __syncthreads();
  if (tid == 0) self_sg->_flag[0] = flag;
  return flag;
}

static __global__ void __launch_bounds__(512, 1)
    sm70_tp8_hierarchical_reduce(RankData* _dp, RankSignals sg, Signal* self_sg,
                                 half* __restrict__ result, int rank,
                                 int packed_size) {
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;

  const int tid = threadIdx.x;
  const int clique_base = rank < 4 ? 0 : 4;
  const int pair_rank = rank < 4 ? rank + 4 : rank - 4;
  auto dp = *_dp;

  // The counter advances twice per call. Alternate signal/data slots so one
  // clique may safely run one round ahead of its paired clique.
  const int partial_slot = (self_sg->_flag[0] >> 1) & 1;
  const FlagType clique_flag =
      sm70_tp8_clique_barrier(sg, self_sg, rank, partial_slot);
  A* const self_partial = get_tmp_buf<A>(self_sg) + partial_slot * packed_size;
  const A* const pair_partial =
      get_tmp_buf<A>(sg.signals[pair_rank]) + partial_slot * packed_size;

  for (int idx = tid; idx < packed_size; idx += blockDim.x) {
    A partial{};
    partial = upcast(reinterpret_cast<const P*>(dp.ptrs[clique_base])[idx]);
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      packed_assign_add(
          partial,
          upcast(reinterpret_cast<const P*>(dp.ptrs[clique_base + i])[idx]));
    }
    self_partial[idx] = partial;
  }

  // Publish the FP32 clique partial only after every producer thread has made
  // its store visible to the paired GPU.
  __threadfence_system();
  __syncthreads();
  const FlagType pair_flag = clique_flag + 1;
  if (tid < 4) {
    const int peer = clique_base + tid;
    const int completion_slot = kSm70Tp8CompletionSignalSlotBase + partial_slot;
    st_flag_volatile(&sg.signals[peer]->end[completion_slot][rank], pair_flag);
    while (ld_flag_volatile(&self_sg->end[completion_slot][peer]) != pair_flag);
  } else if (tid == 4) {
    st_flag_release(&sg.signals[pair_rank]->end[partial_slot][rank], pair_flag);
    while (ld_flag_acquire(&self_sg->end[partial_slot][pair_rank]) !=
           pair_flag);
  }
  __syncthreads();

  for (int idx = tid; idx < packed_size; idx += blockDim.x) {
    // Both cliques form the same (ranks 0..3) + (ranks 4..7) FP32 tree,
    // independent of which side writes the output.
    A total = rank < 4 ? self_partial[idx] : pair_partial[idx];
    packed_assign_add(total, rank < 4 ? pair_partial[idx] : self_partial[idx]);
    reinterpret_cast<P*>(result)[idx] = downcast<P>(total);
  }
  if (tid == 0) self_sg->_flag[0] = pair_flag;
}

template <typename T, int ngpus, bool CanonicalOrder = false>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    // Medium SM70 messages previously used one-stage canonical rank order.
    // Preserve that arithmetic when sharing their reduction across devices;
    // temporary ownership and gather visibility retain the two-stage order.
    ptrs[i] = (const P*)_dp->ptrs[CanonicalOrder ? i : target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  // stage 1: reduce scatter
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  // stage 2: allgather. Note: it's important to match the tid between
  // the two stages, because visibility across devices is only guaranteed
  // between threads that have the same tid. If thread i computes the sum of
  // start + i in the first stage, then thread i also gathers start + i from
  // all ranks.

  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_sum2_2stage(RankData* _dp_a, RankData* _dp_b,
                                    RankSignals sg, Signal* self_sg,
                                    T* __restrict__ result, int rank,
                                    int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs_a[ngpus];
  const P* ptrs_b[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    ptrs_a[i] = (const P*)_dp_a->ptrs[target];
    ptrs_b[i] = (const P*)_dp_b->ptrs[target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  // Stage 1 mirrors cross_device_reduce_2stage, but each rank first forms
  // its local input_a + input_b value before the cross-rank reduction.
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce_sum2<P, ngpus, A>(ptrs_a, ptrs_b, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  // Stage 2 allgather is intentionally identical to cross_device_reduce_2stage
  // so the final reduction order matches custom_all_reduce(input_a + input_b).
  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

template <int ngpus>
__global__ void cross_device_top1_argmax(RankData* _dp, RankSignals sg,
                                         Signal* self_sg, int64_t* output,
                                         int rank, int rows) {
  barrier_at_start<ngpus>(sg, self_sg, rank);

  for (int row = threadIdx.x; row < rows; row += blockDim.x) {
    float best_value = -std::numeric_limits<float>::infinity();
    int64_t best_index = std::numeric_limits<int64_t>::max();

#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      const float* pair = reinterpret_cast<const float*>(_dp->ptrs[i]);
      const float value = pair[2 * row];
      const int64_t index = static_cast<int64_t>(llrintf(pair[2 * row + 1]));
      // Finite logits always outrank NaN; ties and all-NaN rows break by
      // smallest original vocabulary ID so all TP ranks agree
      // deterministically.
      const bool value_nan = isnan(value), best_nan = isnan(best_value);
      if (best_index == std::numeric_limits<int64_t>::max() ||
          (!value_nan && (best_nan || value > best_value ||
                          (value == best_value && index < best_index))) ||
          (value_nan && best_nan && index < best_index)) {
        best_value = value;
        best_index = index;
      }
    }
    output[row] = best_index;
  }

  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t));

// Each rank reduces one quarter of a row and broadcasts the rounded sum.
// Keep the reference rank order and eight-warp RMS variance tree.
template <typename Weight, int Rank>
__global__
__launch_bounds__(640, 1) void sm70_mtp_row_push_allreduce_gemma_rms_norm(
    RankData buffers, const half* __restrict__ input,
    const float* __restrict__ residual, const Weight* __restrict__ weight,
    half* __restrict__ output, half* __restrict__ k16_output,
    float* __restrict__ residual_out, const void* local_buffer, float epsilon,
    bool rotated_order) {
  constexpr int Width = 5120, Stride = kSm70MtpNormRows * Width / 8;
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int pack = row * 640 + tid, column = tid * 8;
  char* local = const_cast<char*>(reinterpret_cast<const char*>(local_buffer));
  auto* meta = reinterpret_cast<volatile Sm70MtpNormMeta*>(local);
  const uint32_t generation = meta->generation[row] + 1;
  const int epoch = (generation & 1) * 4 * Stride;
  char* data = local + kSm70MtpNormMetaBytes;
  P own = reinterpret_cast<const P*>(input)[pack];
#pragma unroll
  for (int i = 0; i < 8; ++i) sm70_push_escape_sentinel(own.data[i]);
  const int owner = tid / 160;
  if (owner != Rank) {
    char* destination =
        const_cast<char*>(reinterpret_cast<const char*>(buffers.ptrs[owner])) +
        kSm70MtpNormMetaBytes;
    sm70_push_store_volatile_16b(
        own, destination + (epoch + Rank * Stride) * sizeof(P), pack);
  }
  // Hoist local HBM reads above the NVLink spin-wait to overlap DRAM latency.
  const float4 ra = reinterpret_cast<const float4*>(residual)[pack * 2];
  const float4 rb = reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
  float weights[8];
  if constexpr (std::is_same_v<Weight, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + column));
    const float4 w1 =
        __ldg(reinterpret_cast<const float4*>(weight + column) + 1);
    weights[0] = w0.x;
    weights[1] = w0.y;
    weights[2] = w0.z;
    weights[3] = w0.w;
    weights[4] = w1.x;
    weights[5] = w1.y;
    weights[6] = w1.z;
    weights[7] = w1.w;
  } else {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const P packed_weight = *reinterpret_cast<const P*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      weights[i] = __half2float(packed_weight.data[i]);
  }
  P empty;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    *reinterpret_cast<uint16_t*>(&empty.data[i]) =
        kSm70Tp4PushAllreduceSentinel;
  P sum;
  if (owner == Rank) {
    P peers[4];
    peers[Rank] = own;
    uint32_t arrived = (1u << Rank);
    while (true) {
#pragma unroll
      for (int peer = 0; peer < 4; ++peer) {
        if (peer != Rank && !(arrived & (1u << peer))) {
          sm70_push_load_volatile_16b(
              peers[peer], data + (epoch + peer * Stride) * sizeof(P), pack);
          bool peer_missing = false;
#pragma unroll
          for (int i = 0; i < 8; ++i)
            peer_missing |= sm70_push_is_sentinel(peers[peer].data[i]);
          if (!peer_missing) arrived |= (1u << peer);
        }
      }
      if (arrived == 0xfu) break;
    }
    if (rotated_order) {
      const int partition_owner = pack / (gridDim.x * 160);
      sum = sm70_push_reduce_partition<P, A>(peers, partition_owner);
    } else {
      sum = sm70_push_reduce<P, 4, A>(peers);
    }
    // Dispatch remote NVLink broadcasts first before clearing local sentinels.
    P published = sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) sm70_push_escape_sentinel(published.data[i]);
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != Rank) {
        char* destination = const_cast<char*>(reinterpret_cast<const char*>(
                                buffers.ptrs[peer])) +
                            kSm70MtpNormMetaBytes;
        // The destination's own channel is unused by the scatter phase.
        sm70_push_store_volatile_16b(
            published, destination + (epoch + peer * Stride) * sizeof(P), pack);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != Rank)
        sm70_push_store_volatile_16b(
            empty, data + (epoch + peer * Stride) * sizeof(P), pack);
    }
  } else {
    while (true) {
      sm70_push_load_volatile_16b(
          sum, data + (epoch + Rank * Stride) * sizeof(P), pack);
      bool missing = false;
#pragma unroll
      for (int i = 0; i < 8; ++i) missing |= sm70_push_is_sentinel(sum.data[i]);
      if (!missing) break;
    }
    sm70_push_store_volatile_16b(
        empty, data + (epoch + Rank * Stride) * sizeof(P), pack);
  }
  const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  float values[8];
  __shared__ __align__(16) float shared_values[Width];
  __shared__ float warp_sum[8];
  __shared__ float inverse;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = __fadd_rn(__half2float(sum.data[i]), rv[i]);
  }
  const float4 v0 = make_float4(values[0], values[1], values[2], values[3]);
  const float4 v1 = make_float4(values[4], values[5], values[6], values[7]);
  reinterpret_cast<float4*>(shared_values)[tid * 2] = v0;
  reinterpret_cast<float4*>(shared_values)[tid * 2 + 1] = v1;
  __syncthreads();
  reinterpret_cast<float4*>(residual_out)[pack * 2] = v0;
  reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] = v1;
  sm70_gemma_eight_warp_inverse(shared_values, warp_sum, inverse, epsilon);
  if (tid == 0) {
    meta->generation[row] = generation;
  }
  __syncthreads();
  P normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float w = weights[i] + 1.0f;
    normalized.data[i] =
        __float2half_rn(__fmul_rn(__fmul_rn(values[i], inverse), w));
  }
  reinterpret_cast<P*>(output)[pack] = normalized;
  if (k16_output != nullptr) {
    const size_t packed_offset =
        (static_cast<size_t>(tid >> 1) * gridDim.x + row) * 2 + (tid & 1);
    reinterpret_cast<P*>(k16_output)[packed_offset] = normalized;
  }
}

// Zero-hop receive-only TP4 AllReduce + Gemma RMSNorm paired with a direct-push
// NVFP4 producer epilogue (nvfp4_qpn2_projection_direct_push_sm70_kernel).
// All 3 remote peers pushed directly into local inbox during the producer GEMM,
// eliminating both NVLink hops (push + scatter-broadcast) while preserving the
// exact rank-order FP32 reduction and 8-warp RMSNorm variance tree.
template <typename Weight, int Rank>
__global__ __launch_bounds__(640, 1) void sm70_mtp_row_recv_gemma_rms_norm(
    const half* __restrict__ input, const float* __restrict__ residual,
    const Weight* __restrict__ weight, half* __restrict__ output,
    half* __restrict__ k16_output, float* __restrict__ residual_out,
    const void* local_buffer, float epsilon) {
  constexpr int Width = 5120, Stride = kSm70MtpNormRows * Width / 8;
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int pack = row * 640 + tid, column = tid * 8;
  char* local = const_cast<char*>(reinterpret_cast<const char*>(local_buffer));
  auto* meta = reinterpret_cast<volatile Sm70MtpNormMeta*>(local);
  const uint32_t generation = meta->generation[row] + 1;
  const int epoch = (generation & 1) * 4 * Stride;
  char* data = local + kSm70MtpNormMetaBytes;

  // Hoist local HBM reads above the inbox check.
  P own = reinterpret_cast<const P*>(input)[pack];
#pragma unroll
  for (int i = 0; i < 8; ++i) sm70_push_escape_sentinel(own.data[i]);
  const float4 ra = reinterpret_cast<const float4*>(residual)[pack * 2];
  const float4 rb = reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
  float weights[8];
  if constexpr (std::is_same_v<Weight, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + column));
    const float4 w1 =
        __ldg(reinterpret_cast<const float4*>(weight + column) + 1);
    weights[0] = w0.x;
    weights[1] = w0.y;
    weights[2] = w0.z;
    weights[3] = w0.w;
    weights[4] = w1.x;
    weights[5] = w1.y;
    weights[6] = w1.z;
    weights[7] = w1.w;
  } else {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const P packed_weight = *reinterpret_cast<const P*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      weights[i] = __half2float(packed_weight.data[i]);
  }
  P empty;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    *reinterpret_cast<uint16_t*>(&empty.data[i]) =
        kSm70Tp4PushAllreduceSentinel;

  P peers[4];
  peers[Rank] = own;
  uint32_t arrived = (1u << Rank);
  while (arrived != 0xfu) {
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != Rank && !(arrived & (1u << peer))) {
        sm70_push_load_volatile_16b(
            peers[peer], data + (epoch + peer * Stride) * sizeof(P), pack);
        bool peer_missing = false;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          peer_missing |= sm70_push_is_sentinel(peers[peer].data[i]);
        if (!peer_missing) arrived |= (1u << peer);
      }
    }
  }
  const P sum = sm70_push_reduce<P, 4, A>(peers);

  const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  float values[8];
  float local_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = __fadd_rn(__half2float(sum.data[i]), rv[i]);
    local_sq = __fadd_rn(local_sq, __fmul_rn(values[i], values[i]));
  }
  const float4 v0 = make_float4(values[0], values[1], values[2], values[3]);
  const float4 v1 = make_float4(values[4], values[5], values[6], values[7]);
  reinterpret_cast<float4*>(residual_out)[pack * 2] = v0;
  reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] = v1;

  // All 20 warps reduce sum-of-squares directly in registers (zero 20 KiB SMEM
  // roundtrip, all 640 threads active).
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sq =
        __fadd_rn(local_sq, __shfl_down_sync(0xffffffffu, local_sq, offset));
  }
  __shared__ float warp_sum[20];
  __shared__ float inverse;
  if ((tid & 31) == 0) {
    warp_sum[tid >> 5] = local_sq;
  }
  __syncthreads();
  if (tid < 32) {
    float total = tid < 20 ? warp_sum[tid] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    }
    if (tid == 0) {
      inverse = rsqrtf(
          __fadd_rn(__fdiv_rn(total, static_cast<float>(Width)), epsilon));
    }
  }
  __syncthreads();
  const float inv = inverse;
  P normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float w = weights[i] + 1.0f;
    normalized.data[i] =
        __float2half_rn(__fmul_rn(__fmul_rn(values[i], inv), w));
  }
  reinterpret_cast<P*>(output)[pack] = normalized;
  if (k16_output != nullptr) {
    const size_t packed_offset =
        (static_cast<size_t>(tid >> 1) * gridDim.x + row) * 2 + (tid & 1);
    reinterpret_cast<P*>(k16_output)[packed_offset] = normalized;
  }
  // Defer mailbox sentinel resets off the RMSNorm critical path.
  // Local L2-coherent non-volatile stores avoid volatile scoreboard stalls;
  // kernel completion fences them before the next producer layer starts.
  const uint4 empty_v4 = *reinterpret_cast<const uint4*>(&empty);
#pragma unroll
  for (int peer = 0; peer < 4; ++peer) {
    if (peer != Rank) {
      __stcg(
          reinterpret_cast<uint4*>(data + (epoch + peer * Stride) * sizeof(P)) +
              pack,
          empty_v4);
    }
  }
  __syncthreads();
  if (tid == 0) {
    meta->generation[row] = generation;
  }
}

// TP2 DirectPush receive + Gemma RMSNorm (bit-exact with TP2 push norm,
// 20-warp register reduction + __stcg mailbox reset).
template <typename Weight, int Rank>
__global__ __launch_bounds__(640, 1) void sm70_tp2_row_recv_gemma_rms_norm(
    const half* __restrict__ input, const float* __restrict__ residual,
    const Weight* __restrict__ weight, half* __restrict__ output,
    half* __restrict__ k16_output, float* __restrict__ residual_out,
    const void* local_buffer, float epsilon) {
  static_assert(Rank == 0 || Rank == 1);
  constexpr int Peer = 1 - Rank;
  constexpr int Width = 5120, Stride = kSm70MtpNormRows * Width / 8;
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int pack = row * 640 + tid, column = tid * 8;
  char* local = const_cast<char*>(reinterpret_cast<const char*>(local_buffer));
  auto* meta = reinterpret_cast<volatile Sm70MtpNormMeta*>(local);
  const uint32_t generation = meta->generation[row] + 1;
  const int epoch = static_cast<int>(generation & 1u) * Stride;
  char* data = local + kSm70Tp2NormMetaBytes;

  P own = reinterpret_cast<const P*>(input)[pack];
#pragma unroll
  for (int i = 0; i < 8; ++i) sm70_push_escape_sentinel(own.data[i]);
  const float4 ra = reinterpret_cast<const float4*>(residual)[pack * 2];
  const float4 rb = reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
  float weights[8];
  if constexpr (std::is_same_v<Weight, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + column));
    const float4 w1 =
        __ldg(reinterpret_cast<const float4*>(weight + column) + 1);
    weights[0] = w0.x;
    weights[1] = w0.y;
    weights[2] = w0.z;
    weights[3] = w0.w;
    weights[4] = w1.x;
    weights[5] = w1.y;
    weights[6] = w1.z;
    weights[7] = w1.w;
  } else {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const P packed_weight = *reinterpret_cast<const P*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      weights[i] = __half2float(packed_weight.data[i]);
  }
  P empty;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    *reinterpret_cast<uint16_t*>(&empty.data[i]) =
        kSm70Tp4PushAllreduceSentinel;

  P peer_val;
  while (true) {
    sm70_push_load_volatile_16b(peer_val, data + epoch * sizeof(P), pack);
    bool missing = false;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      missing |= sm70_push_is_sentinel(peer_val.data[i]);
    if (!missing) break;
  }

  P peers[2];
  peers[Rank] = own;
  peers[Peer] = peer_val;
  const P sum = sm70_push_reduce<P, 2, A>(peers);

  const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  float values[8];
  float local_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = __fadd_rn(__half2float(sum.data[i]), rv[i]);
    local_sq = __fadd_rn(local_sq, __fmul_rn(values[i], values[i]));
  }
  reinterpret_cast<float4*>(residual_out)[pack * 2] =
      make_float4(values[0], values[1], values[2], values[3]);
  reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] =
      make_float4(values[4], values[5], values[6], values[7]);

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sq =
        __fadd_rn(local_sq, __shfl_down_sync(0xffffffffu, local_sq, offset));
  }
  __shared__ float warp_sum[20];
  __shared__ float inverse;
  if ((tid & 31) == 0) warp_sum[tid >> 5] = local_sq;
  __syncthreads();
  if (tid < 32) {
    float total = tid < 20 ? warp_sum[tid] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    }
    if (tid == 0) {
      inverse = rsqrtf(
          __fadd_rn(__fdiv_rn(total, static_cast<float>(Width)), epsilon));
    }
  }
  __syncthreads();
  const float inv = inverse;
  P normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    normalized.data[i] = __float2half_rn(
        __fmul_rn(__fmul_rn(values[i], inv), weights[i] + 1.0f));
  }
  reinterpret_cast<P*>(output)[pack] = normalized;
  if (k16_output != nullptr) {
    const size_t packed_offset =
        (static_cast<size_t>(tid >> 1) * gridDim.x + row) * 2 + (tid & 1);
    reinterpret_cast<P*>(k16_output)[packed_offset] = normalized;
  }
  __stcg(reinterpret_cast<uint4*>(data + epoch * sizeof(P)) + pack,
         *reinterpret_cast<const uint4*>(&empty));
  __syncthreads();
  if (tid == 0) meta->generation[row] = generation;
}

// Single-GPU (TP1) fast row-wise Residual Add + Gemma RMSNorm (640 threads,
// 20-warp register reduction, optional K16 twin write).
template <typename Weight>
__global__ __launch_bounds__(640, 1) void sm70_local_row_gemma_rms_norm(
    const half* __restrict__ input, const float* __restrict__ residual,
    const Weight* __restrict__ weight, half* __restrict__ output,
    half* __restrict__ k16_output, float* __restrict__ residual_out,
    float epsilon) {
  constexpr int Width = 5120;
  using P = typename packed_t<half>::P;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int pack = row * 640 + tid, column = tid * 8;
  const P own = reinterpret_cast<const P*>(input)[pack];
  const float4 ra = reinterpret_cast<const float4*>(residual)[pack * 2];
  const float4 rb = reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
  float weights[8];
  if constexpr (std::is_same_v<Weight, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + column));
    const float4 w1 =
        __ldg(reinterpret_cast<const float4*>(weight + column) + 1);
    weights[0] = w0.x;
    weights[1] = w0.y;
    weights[2] = w0.z;
    weights[3] = w0.w;
    weights[4] = w1.x;
    weights[5] = w1.y;
    weights[6] = w1.z;
    weights[7] = w1.w;
  } else {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const P packed_weight = *reinterpret_cast<const P*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      weights[i] = __half2float(packed_weight.data[i]);
  }
  const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  float values[8];
  float local_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = __fadd_rn(__half2float(own.data[i]), rv[i]);
    local_sq = __fadd_rn(local_sq, __fmul_rn(values[i], values[i]));
  }
  reinterpret_cast<float4*>(residual_out)[pack * 2] =
      make_float4(values[0], values[1], values[2], values[3]);
  reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] =
      make_float4(values[4], values[5], values[6], values[7]);

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sq =
        __fadd_rn(local_sq, __shfl_down_sync(0xffffffffu, local_sq, offset));
  }
  __shared__ float warp_sum[20];
  __shared__ float inverse;
  if ((tid & 31) == 0) warp_sum[tid >> 5] = local_sq;
  __syncthreads();
  if (tid < 32) {
    float total = tid < 20 ? warp_sum[tid] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    }
    if (tid == 0) {
      inverse = rsqrtf(
          __fadd_rn(__fdiv_rn(total, static_cast<float>(Width)), epsilon));
    }
  }
  __syncthreads();
  const float inv = inverse;
  P normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    normalized.data[i] = __float2half_rn(
        __fmul_rn(__fmul_rn(values[i], inv), weights[i] + 1.0f));
  }
  reinterpret_cast<P*>(output)[pack] = normalized;
  if (k16_output != nullptr) {
    const size_t packed_offset =
        (static_cast<size_t>(tid >> 1) * gridDim.x + row) * 2 + (tid & 1);
    reinterpret_cast<P*>(k16_output)[packed_offset] = normalized;
  }
}

// Single-hop TP2 push AllReduce + Gemma RMSNorm: each thread pushes one 16B
// pack directly to its peer while overlapping local residual/weight loads,
// achieving 1.0x payload bandwidth in a single one-way NVLink hop.
template <typename Weight, int Rank>
__global__
__launch_bounds__(640, 1) void sm70_tp2_row_push_allreduce_gemma_rms_norm(
    RankData buffers, const half* __restrict__ input,
    const float* __restrict__ residual, const Weight* __restrict__ weight,
    half* __restrict__ output, half* __restrict__ k16_output,
    float* __restrict__ residual_out, float epsilon) {
  static_assert(Rank == 0 || Rank == 1);
  constexpr int Peer = 1 - Rank;
  constexpr int Width = 5120, Stride = kSm70MtpNormRows * Width / 8;
  using P = typename packed_t<half>::P;
  using A = typename packed_t<half>::A;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int pack = row * 640 + tid, column = tid * 8;
  char* local =
      const_cast<char*>(reinterpret_cast<const char*>(buffers.ptrs[Rank]));
  char* peer_base =
      const_cast<char*>(reinterpret_cast<const char*>(buffers.ptrs[Peer]));
  auto* meta = reinterpret_cast<volatile Sm70MtpNormMeta*>(local);
  const uint32_t generation = meta->generation[row] + 1;
  const int epoch = static_cast<int>(generation & 1u) * Stride;
  char* local_data = local + kSm70Tp2NormMetaBytes;
  char* peer_data = peer_base + kSm70Tp2NormMetaBytes;

  P own = reinterpret_cast<const P*>(input)[pack];
#pragma unroll
  for (int i = 0; i < 8; ++i) sm70_push_escape_sentinel(own.data[i]);
  sm70_push_store_volatile_16b(own, peer_data + epoch * sizeof(P), pack);

  // Overlap local HBM/L2 residual and weight loads while the NVLink store is
  // in flight.
  const float4 ra = reinterpret_cast<const float4*>(residual)[pack * 2];
  const float4 rb = reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
  float weights[8];
  if constexpr (std::is_same_v<Weight, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + column));
    const float4 w1 =
        __ldg(reinterpret_cast<const float4*>(weight + column) + 1);
    weights[0] = w0.x;
    weights[1] = w0.y;
    weights[2] = w0.z;
    weights[3] = w0.w;
    weights[4] = w1.x;
    weights[5] = w1.y;
    weights[6] = w1.z;
    weights[7] = w1.w;
  } else {
    const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const P packed_weight = *reinterpret_cast<const P*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      weights[i] = __half2float(packed_weight.data[i]);
  }

  P empty;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    *reinterpret_cast<uint16_t*>(&empty.data[i]) =
        kSm70Tp4PushAllreduceSentinel;

  P peer_val;
  while (true) {
    sm70_push_load_volatile_16b(peer_val, local_data + epoch * sizeof(P), pack);
    bool missing = false;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      missing |= sm70_push_is_sentinel(peer_val.data[i]);
    if (!missing) break;
  }
  sm70_push_store_volatile_16b(empty, local_data + epoch * sizeof(P), pack);

  P peers[2];
  peers[Rank] = own;
  peers[Peer] = peer_val;
  const P sum = sm70_push_reduce<P, 2, A>(peers);

  const float rv[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  float values[8];
  __shared__ __align__(16) float shared_values[Width];
  __shared__ float warp_sum[8];
  __shared__ float inverse;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = __fadd_rn(__half2float(sum.data[i]), rv[i]);
  }
  const float4 v0 = make_float4(values[0], values[1], values[2], values[3]);
  const float4 v1 = make_float4(values[4], values[5], values[6], values[7]);
  reinterpret_cast<float4*>(shared_values)[tid * 2] = v0;
  reinterpret_cast<float4*>(shared_values)[tid * 2 + 1] = v1;
  __syncthreads();
  reinterpret_cast<float4*>(residual_out)[pack * 2] = v0;
  reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] = v1;
  sm70_gemma_eight_warp_inverse(shared_values, warp_sum, inverse, epsilon);
  if (tid == 0) {
    meta->generation[row] = generation;
  }
  __syncthreads();
  P normalized;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float w = weights[i] + 1.0f;
    normalized.data[i] =
        __float2half_rn(__fmul_rn(__fmul_rn(values[i], inverse), w));
  }
  reinterpret_cast<P*>(output)[pack] = normalized;
  if (k16_output != nullptr) {
    const size_t packed_offset =
        (static_cast<size_t>(tid >> 1) * gridDim.x + row) * 2 + (tid & 1);
    reinterpret_cast<P*>(k16_output)[packed_offset] = normalized;
  }
}

// The eight-row DFlash route uses five CTAs per row.
template <typename WeightT, bool Reference = false>
__global__ __launch_bounds__(128, 1) void sm70_push_allreduce_gemma_rms_norm(
    vllm::RankData buffers, const half* input, const float* residual,
    const WeightT* weight, half* output, float* residual_out, int rank,
    const void* local_buffer, float epsilon) {
  constexpr int Threads = 128, Parts = kSm70PushNormParts;
  constexpr int Width = kSm70GemmaRmsNormHiddenSize;
  constexpr int Elements = kSm70PushNormRows * Width;
  static_assert(Width % Parts == 0);
  using P = typename vllm::packed_t<half>::P;
  using A = typename vllm::packed_t<half>::A;
  constexpr int PacksPerPart = Width / Parts / P::size;
  static_assert(PacksPerPart <= Threads);
  const int row = blockIdx.x / Parts, part = blockIdx.x % Parts;
  const int tid = threadIdx.x;
  char* local = const_cast<char*>(reinterpret_cast<const char*>(local_buffer)) +
                kSm70PushNormOffset;
  using Meta = std::conditional_t<Reference, Sm70PushNormReferenceMeta,
                                  Sm70PushNormPacketMeta>;
  auto* meta = reinterpret_cast<volatile Meta*>(
      Reference ? local
                : local + kSm70PushNormPacketOffset - kSm70PushNormOffset);
  const uint32_t generation = meta->generation[row] + 1;
  const int epoch_offset = (generation & 1) * 4 * (Elements / P::size);
  const int pack = row * (Width / P::size) + part * PacksPerPart + tid;
  float values[P::size] = {};
  float variance = 0;
  if (tid < PacksPerPart) {
    P value = reinterpret_cast<const P*>(input)[pack];
#pragma unroll
    for (int i = 0; i < P::size; ++i)
      vllm::sm70_push_escape_sentinel(value.data[i]);
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != rank) {
        auto* base = const_cast<char*>(
                         reinterpret_cast<const char*>(buffers.ptrs[peer])) +
                     kSm70PushNormOffset;
        vllm::sm70_push_store_volatile_16b(
            value,
            base + kSm70PushNormMetaBytes +
                (epoch_offset + rank * (Elements / P::size)) * sizeof(P),
            pack);
      }
    }
    const float4 residual_a =
        reinterpret_cast<const float4*>(residual)[pack * 2];
    const float4 residual_b =
        reinterpret_cast<const float4*>(residual)[pack * 2 + 1];
    P peers[4];
    peers[rank] = value;
    uint32_t arrived = (1u << rank);
    while (true) {
#pragma unroll
      for (int peer = 0; peer < 4; ++peer) {
        if (peer != rank && !(arrived & (1u << peer))) {
          vllm::sm70_push_load_volatile_16b(
              peers[peer],
              local + kSm70PushNormMetaBytes +
                  (epoch_offset + peer * (Elements / P::size)) * sizeof(P),
              pack);
          bool peer_missing = false;
#pragma unroll
          for (int i = 0; i < P::size; ++i)
            peer_missing |= vllm::sm70_push_is_sentinel(peers[peer].data[i]);
          if (!peer_missing) arrived |= (1u << peer);
        }
      }
      if (arrived == 0xfu) break;
    }
    const P sum = vllm::sm70_push_reduce<P, 4, A>(peers);
    const float residual_values[8] = {residual_a.x, residual_a.y, residual_a.z,
                                      residual_a.w, residual_b.x, residual_b.y,
                                      residual_b.z, residual_b.w};
#pragma unroll
    for (int i = 0; i < P::size; ++i) {
      values[i] = __half2float(sum.data[i]) + residual_values[i];
      variance += values[i] * values[i];
    }
    reinterpret_cast<float4*>(residual_out)[pack * 2] =
        make_float4(values[0], values[1], values[2], values[3]);
    reinterpret_cast<float4*>(residual_out)[pack * 2 + 1] =
        make_float4(values[4], values[5], values[6], values[7]);
    P empty;
#pragma unroll
    for (int i = 0; i < P::size; ++i)
      *reinterpret_cast<uint16_t*>(&empty.data[i]) =
          vllm::kSm70Tp4PushAllreduceSentinel;
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != rank)
        vllm::sm70_push_store_volatile_16b(
            empty,
            local + kSm70PushNormMetaBytes +
                (epoch_offset + peer * (Elements / P::size)) * sizeof(P),
            pack);
    }
  }
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inverse;
  variance = Reduce(storage).Reduce(variance, CubAddOp{}, Threads);
  __syncthreads();
  if constexpr (Reference) {
    if (tid == 0) {
      meta->partial[row][part] = variance;
      __threadfence();
      meta->ready[row][part] = generation;
      if (part == 0) {
#pragma unroll
        for (int p = 0; p < Parts; ++p)
          while (meta->ready[row][p] != generation) {
          }
        float total = 0;
#pragma unroll
        for (int p = 0; p < Parts; ++p) total += meta->partial[row][p];
        meta->inverse[row] = rsqrtf(total / Width + epsilon);
        __threadfence();
        meta->normalized[row] = generation;
        // Every part has read generation before publishing its partial.
        meta->generation[row] = generation;
      } else {
        while (meta->normalized[row] != generation) {
        }
      }
      inverse = meta->inverse[row];
    }
  } else {
    if (tid == 0) {
      const uint64_t packet =
          (uint64_t(generation) << 32) | __float_as_uint(variance);
      asm volatile(
          "st.volatile.global.u64 [%0], %1;" ::"l"(&meta->partial[row][part]),
          "l"(packet)
          : "memory");
    }
    __syncwarp();
    if (tid < 32) {
      float own_partial = 0;
      if (tid < Parts) {
        uint64_t packet;
        do {
          asm volatile("ld.volatile.global.u64 %0, [%1];"
                       : "=l"(packet)
                       : "l"(&meta->partial[row][tid])
                       : "memory");
        } while (uint32_t(packet >> 32) != generation);
        own_partial = __uint_as_float(uint32_t(packet));
      }
      __syncwarp();
      float total = 0;
#pragma unroll
      for (int p = 0; p < Parts; ++p)
        total += __shfl_sync(0xffffffff, own_partial, p);
      if (tid == 0) {
        inverse = rsqrtf(total / Width + epsilon);
        // All producers read generation before their packets are observed.
        if (part == 0) meta->generation[row] = generation;
      }
    }
  }
  __syncthreads();
  if (tid < PacksPerPart) {
    const int column = (part * PacksPerPart + tid) * P::size;
    float weights[8];
    if constexpr (std::is_same_v<WeightT, float>) {
      const float4 a = reinterpret_cast<const float4*>(weight + column)[0];
      const float4 b = reinterpret_cast<const float4*>(weight + column)[1];
      weights[0] = a.x;
      weights[1] = a.y;
      weights[2] = a.z;
      weights[3] = a.w;
      weights[4] = b.x;
      weights[5] = b.y;
      weights[6] = b.z;
      weights[7] = b.w;
    } else {
      const P packed_weight =
          reinterpret_cast<const P*>(weight)[column / P::size];
#pragma unroll
      for (int i = 0; i < P::size; ++i)
        weights[i] = __half2float(packed_weight.data[i]);
    }
    P normalized;
#pragma unroll
    for (int i = 0; i < P::size; ++i)
      normalized.data[i] =
          __float2half_rn(values[i] * inverse * (weights[i] + 1.f));
    const auto* words = reinterpret_cast<const uint32_t*>(&normalized);
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(reinterpret_cast<P*>(output) + pack), "r"(words[0]),
                   "r"(words[1]), "r"(words[2]), "r"(words[3])
                 : "memory");
  }
}

// The same 40 CTAs as the eight-row kernel, each owning Rows / 8 rows, so
// residency (and with it the spin waits) is unchanged. Every row keeps its
// own generation, so rows alternate epochs independently.
template <typename WeightT, int Rows>
__global__
__launch_bounds__(128, 1) void sm70_push_allreduce_gemma_rms_norm_batch(
    vllm::RankData buffers, const half* input, const float* residual,
    const WeightT* weight, half* output, half* k16_output, float* residual_out,
    int rank, const void* local_buffer, float epsilon) {
  constexpr int Threads = 128, Parts = kSm70PushNormParts;
  constexpr int Width = kSm70GemmaRmsNormHiddenSize;
  constexpr int Groups = kSm70PushNormRows;
  constexpr int RowsPerCta = Rows / Groups;
  static_assert(Rows % Groups == 0 && Rows <= kSm70PushNormBatchRows);
  using P = typename vllm::packed_t<half>::P;
  using A = typename vllm::packed_t<half>::A;
  constexpr int Stride = kSm70PushNormBatchRows * Width / P::size;
  constexpr int PacksPerPart = Width / Parts / P::size;
  static_assert(PacksPerPart <= Threads);
  const int group = blockIdx.x / Parts, part = blockIdx.x % Parts;
  const int tid = threadIdx.x;
  char* local = const_cast<char*>(reinterpret_cast<const char*>(local_buffer)) +
                kSm70PushNormBatchOffset;
  auto* meta = reinterpret_cast<volatile Sm70PushNormBatchMeta*>(local);
  char* data = local + kSm70PushNormBatchMetaBytes;
  uint32_t generation[RowsPerCta];
  int epoch_offset[RowsPerCta], pack[RowsPerCta];
#pragma unroll
  for (int j = 0; j < RowsPerCta; ++j) {
    const int row = group + j * Groups;
    generation[j] = meta->generation[row] + 1;
    epoch_offset[j] = (generation[j] & 1) * 4 * Stride;
    pack[j] = row * (Width / P::size) + part * PacksPerPart + tid;
  }
  float values[RowsPerCta][P::size] = {};
  float variance[RowsPerCta] = {};
  if (tid < PacksPerPart) {
    // Push every row before polling any, overlapping the peer round trips.
#pragma unroll
    for (int j = 0; j < RowsPerCta; ++j) {
      P value = reinterpret_cast<const P*>(input)[pack[j]];
#pragma unroll
      for (int i = 0; i < P::size; ++i)
        vllm::sm70_push_escape_sentinel(value.data[i]);
#pragma unroll
      for (int peer = 0; peer < 4; ++peer) {
        auto* base = const_cast<char*>(
                         reinterpret_cast<const char*>(buffers.ptrs[peer])) +
                     kSm70PushNormBatchOffset + kSm70PushNormBatchMetaBytes;
        vllm::sm70_push_store_volatile_16b(
            value, base + (epoch_offset[j] + rank * Stride) * sizeof(P),
            pack[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < RowsPerCta; ++j) {
      P peers[4];
      while (true) {
        bool missing = false;
#pragma unroll
        for (int peer = 0; peer < 4; ++peer) {
          vllm::sm70_push_load_volatile_16b(
              peers[peer], data + (epoch_offset[j] + peer * Stride) * sizeof(P),
              pack[j]);
#pragma unroll
          for (int i = 0; i < P::size; ++i)
            missing |= vllm::sm70_push_is_sentinel(peers[peer].data[i]);
        }
        if (!missing) break;
      }
      const P sum = vllm::sm70_push_reduce<P, 4, A>(peers);
      const float4 residual_a =
          reinterpret_cast<const float4*>(residual)[pack[j] * 2];
      const float4 residual_b =
          reinterpret_cast<const float4*>(residual)[pack[j] * 2 + 1];
      const float residual_values[8] = {
          residual_a.x, residual_a.y, residual_a.z, residual_a.w,
          residual_b.x, residual_b.y, residual_b.z, residual_b.w};
#pragma unroll
      for (int i = 0; i < P::size; ++i) {
        values[j][i] = __half2float(sum.data[i]) + residual_values[i];
        variance[j] += values[j][i] * values[j][i];
      }
      reinterpret_cast<float4*>(residual_out)[pack[j] * 2] =
          make_float4(values[j][0], values[j][1], values[j][2], values[j][3]);
      reinterpret_cast<float4*>(residual_out)[pack[j] * 2 + 1] =
          make_float4(values[j][4], values[j][5], values[j][6], values[j][7]);
      P empty;
#pragma unroll
      for (int i = 0; i < P::size; ++i)
        *reinterpret_cast<uint16_t*>(&empty.data[i]) =
            vllm::kSm70Tp4PushAllreduceSentinel;
#pragma unroll
      for (int peer = 0; peer < 4; ++peer)
        vllm::sm70_push_store_volatile_16b(
            empty, data + (epoch_offset[j] + peer * Stride) * sizeof(P),
            pack[j]);
    }
  }
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inverse[RowsPerCta];
#pragma unroll
  for (int j = 0; j < RowsPerCta; ++j) {
    const float total =
        Reduce(storage).Reduce(variance[j], CubAddOp{}, Threads);
    __syncthreads();
    if (tid == 0) {
      const uint64_t packet =
          (uint64_t(generation[j]) << 32) | __float_as_uint(total);
      asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(
                       &meta->partial[group + j * Groups][part]),
                   "l"(packet)
                   : "memory");
    }
  }
  __syncwarp();
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < RowsPerCta; ++j) {
      const int row = group + j * Groups;
      float own_partial = 0;
      if (tid < Parts) {
        uint64_t packet;
        do {
          asm volatile("ld.volatile.global.u64 %0, [%1];"
                       : "=l"(packet)
                       : "l"(&meta->partial[row][tid])
                       : "memory");
        } while (uint32_t(packet >> 32) != generation[j]);
        own_partial = __uint_as_float(uint32_t(packet));
      }
      __syncwarp();
      float total = 0;
#pragma unroll
      for (int p = 0; p < Parts; ++p)
        total += __shfl_sync(0xffffffff, own_partial, p);
      if (tid == 0) {
        inverse[j] = rsqrtf(total / Width + epsilon);
        // All producers read generation before their packets are observed.
        if (part == 0) meta->generation[row] = generation[j];
      }
    }
  }
  __syncthreads();
  if (tid < PacksPerPart) {
    const int column = (part * PacksPerPart + tid) * P::size;
    float weights[8];
    if constexpr (std::is_same_v<WeightT, float>) {
      const float4 a = reinterpret_cast<const float4*>(weight + column)[0];
      const float4 b = reinterpret_cast<const float4*>(weight + column)[1];
      weights[0] = a.x;
      weights[1] = a.y;
      weights[2] = a.z;
      weights[3] = a.w;
      weights[4] = b.x;
      weights[5] = b.y;
      weights[6] = b.z;
      weights[7] = b.w;
    } else {
      const P packed_weight =
          reinterpret_cast<const P*>(weight)[column / P::size];
#pragma unroll
      for (int i = 0; i < P::size; ++i)
        weights[i] = __half2float(packed_weight.data[i]);
    }
#pragma unroll
    for (int j = 0; j < RowsPerCta; ++j) {
      P normalized;
#pragma unroll
      for (int i = 0; i < P::size; ++i)
        normalized.data[i] =
            __float2half_rn(values[j][i] * inverse[j] * (weights[i] + 1.f));
      const auto* words = reinterpret_cast<const uint32_t*>(&normalized);
      asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(reinterpret_cast<P*>(output) + pack[j]), "r"(words[0]),
                     "r"(words[1]), "r"(words[2]), "r"(words[3])
                   : "memory");
      if (k16_output != nullptr) {
        const int row = group + j * Groups, slice = column / P::size;
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :
                     : "l"(reinterpret_cast<P*>(k16_output) +
                           (static_cast<size_t>(slice >> 1) * Rows + row) * 2 +
                           (slice & 1)),
                       "r"(words[0]), "r"(words[1]), "r"(words[2]),
                       "r"(words[3])
                     : "memory");
      }
    }
  }
}

class CustomAllreduce {
 public:
  const CollectivePolicy policy_;
  std::atomic<bool> logged_norm_route_{false};
  std::atomic<bool> logged_sum2_route_{false};
  std::atomic<bool> logged_sum2_generic_push_{false};
  int rank_;
  int world_size_;
  // Full NVLink or xGMI connection between GPUs.
  bool fully_connected_;

  RankSignals sg_;
  // Stores a map from a pointer to its peer pointers from all ranks.
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  // Stores rank data from all ranks. This is mainly for cuda graph purposes.
  // For cuda graph to work, all kernel arguments must be fixed during graph
  // capture time. However, the peer pointers are not known during graph
  // capture time. Therefore, during capture, we increment the rank data
  // pointer and use that as the argument to the kernel. The kernel arguments
  // are stored in graph_unreg_buffers_. The actual peer pointers will be
  // filled in at the memory pointed to by the pointers in
  // graph_unreg_buffers_ when the IPC handles are exchanged between ranks.
  //
  // The overall process looks like this:
  // 1. Graph capture.
  // 2. Each rank obtains the IPC handles for each addresses used during cuda
  // graph capture using get_graph_buffer_ipc_meta.
  // 3. (In Python) all gather the IPC handles.
  // 4. Obtain the peer pointers by opening the IPC handles, and store them in
  // the rank data array at corresponding positions.
  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  // a map from IPC handles to opened IPC pointers
  std::map<IPC_KEY, char*> ipc_handles_;
  RankData sm70_tp2_push_buffers_{};
  bool sm70_tp2_push_buffers_registered_ = false;
  RankData sm70_tp4_push_buffers_{};
  bool sm70_tp4_push_buffers_registered_ = false;
  RankData sm70_tp8_hierarchical_push_buffers_{};
  bool sm70_tp8_hierarchical_push_buffers_registered_ = false;

  /**
   * Signals are an array of ipc-enabled buffers from all ranks.
   * For each of the buffer, the layout is as follows:
   * | -- sizeof(Signal) -- | ------ a few MB ----- |
   * The first section is for allreduce synchronization, and the second
   * section is for storing the intermediate results required by some
   * allreduce algos.
   *
   * Note: this class does not own any device memory. Any required buffers
   * are passed in from the constructor.
   */
  CustomAllreduce(Signal** signals, void* rank_data, size_t rank_data_sz,
                  int rank, int world_size, bool fully_connected = true,
                  CollectivePolicy policy = CollectivePolicy::legacy())
      : policy_(std::move(policy)),
        rank_(rank),
        world_size_(world_size),
        fully_connected_(fully_connected),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)) {
    for (int i = 0; i < world_size_; i++) {
      sg_.signals[i] = signals[i];
    }
  }

  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] =
        ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      CUDACHECK(cudaIpcOpenMemHandle((void**)&ipc_ptr,
                                     *((const cudaIpcMemHandle_t*)ipc_handle),
                                     cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      // note: must share the base address of each allocation, or we get wrong
      // address
      if (cuPointerGetAttribute(&base_ptr, rangeStartAddrAttr,
                                (CUdeviceptr)ptr) != CUDA_SUCCESS)
        throw std::runtime_error("failed to get pointer attr");
      CUDACHECK(cudaIpcGetMemHandle(
          (cudaIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
      offsets[i] = ((char*)ptr) - ((char*)base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    if (d_rank_data_base_ + num > d_rank_data_end_)
      throw std::runtime_error(
          "Rank data buffer is overflowed by " +
          std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
  }

  /**
   * Register already-shared IPC pointers.
   */
  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) {
      data.ptrs[i] = ptrs[i];
    }
    auto d_data = d_rank_data_base_++;
    CUDACHECK(
        cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  void register_sm70_tp2_push_buffer(void** ptrs) {
    if (world_size_ != kSm70Tp2PushAllreduceWorldSize || !fully_connected_ ||
        !custom_allreduce_current_device_is_sm70()) {
      throw std::runtime_error(
          "SM70 TP2 push all-reduce requires fully-connected TP2 on SM70.");
    }
    for (int peer = 0; peer < world_size_; ++peer) {
      if (ptrs[peer] == nullptr) {
        throw std::runtime_error(
            "SM70 TP2 push all-reduce received a null peer buffer.");
      }
      sm70_tp2_push_buffers_.ptrs[peer] = ptrs[peer];
    }
    auto* base = static_cast<char*>(ptrs[rank_]);
    CUDACHECK(cudaMemset(base, 0, kSm70Tp2PushAllreduceSignalBytes));
    CUDACHECK(
        cudaMemset(base + kSm70Tp2PushAllreduceSignalBytes,
                   kSm70Tp4PushAllreduceSentinelByte,
                   kSm70Tp2NormOffset - kSm70Tp2PushAllreduceSignalBytes));
    CUDACHECK(cudaMemset(base + kSm70Tp2NormOffset, 0, kSm70Tp2NormMetaBytes));
    CUDACHECK(cudaMemset(base + kSm70Tp2NormOffset + kSm70Tp2NormMetaBytes,
                         kSm70Tp4PushAllreduceSentinelByte,
                         kSm70Tp2PushAllreduceBufferBytes - kSm70Tp2NormOffset -
                             kSm70Tp2NormMetaBytes));
    sm70_tp2_push_buffers_registered_ = true;
  }

  void register_sm70_tp4_push_buffer(void** ptrs) {
    if (world_size_ != kSm70Tp4PushAllreduceWorldSize || !fully_connected_ ||
        !custom_allreduce_current_device_is_sm70()) {
      throw std::runtime_error(
          "SM70 push all-reduce requires fully-connected TP4 on SM70.");
    }
    for (int peer = 0; peer < world_size_; ++peer) {
      if (ptrs[peer] == nullptr) {
        throw std::runtime_error(
            "SM70 push all-reduce received a null peer buffer.");
      }
      sm70_tp4_push_buffers_.ptrs[peer] = ptrs[peer];
    }
    auto* generic_data =
        static_cast<char*>(ptrs[rank_]) + kSm70Tp4PushAllreduceSignalBytes;
    CUDACHECK(cudaMemset(generic_data, kSm70Tp4PushAllreduceSentinelByte,
                         kSm70Tp4PushAllreduceGenericBufferBytes -
                             kSm70Tp4PushAllreduceSignalBytes));
    auto* hc_signal =
        static_cast<char*>(ptrs[rank_]) + kSm70Qwen38HcPushSignalOffset;
    CUDACHECK(cudaMemset(hc_signal, 0, kSm70Qwen38HcPushSignalBytes));
    auto* hc_data =
        static_cast<char*>(ptrs[rank_]) + kSm70Qwen38HcDownPushOffset;
    CUDACHECK(cudaMemset(
        hc_data, kSm70Tp4PushAllreduceSentinelByte,
        kSm70Qwen38HcUpFusedEpochOffset - kSm70Qwen38HcDownPushOffset));
    // The first fused packet uses generation 1; zero is initially invalid.
    auto* hc_up =
        static_cast<char*>(ptrs[rank_]) + kSm70Qwen38HcUpFusedEpochOffset;
    CUDACHECK(cudaMemset(
        hc_up, 0,
        kSm70Tp4PushAllreduceBufferBytes - kSm70Qwen38HcUpFusedEpochOffset));
    auto* norm_meta = static_cast<char*>(ptrs[rank_]) + kSm70PushNormOffset;
    Sm70PushNormMeta initial_norm{};
    for (int epoch = 0; epoch < kSm70Tp4PushAllreduceEpochs; ++epoch)
      for (int row = 0; row < kSm70PushNormRows; ++row)
        for (int part = 0; part < kSm70PushNormParts; ++part)
          initial_norm.partial[epoch][row][part] = -1.0f;
    CUDACHECK(cudaMemcpy(norm_meta, &initial_norm, sizeof(initial_norm),
                         cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemset(norm_meta + kSm70PushNormMetaBytes,
                         kSm70Tp4PushAllreduceSentinelByte,
                         kSm70PushNormPacketOffset - kSm70PushNormOffset -
                             kSm70PushNormMetaBytes));
    // Batch packets start at generation 1 (the region above zeroed them).
    auto* batch_data = static_cast<char*>(ptrs[rank_]) +
                       kSm70PushNormBatchOffset + kSm70PushNormBatchMetaBytes;
    CUDACHECK(cudaMemset(batch_data, kSm70Tp4PushAllreduceSentinelByte,
                         kSm70MtpNormOffset - kSm70PushNormBatchOffset -
                             kSm70PushNormBatchMetaBytes));
    auto* mtp_data = static_cast<char*>(ptrs[rank_]) + kSm70MtpNormOffset +
                     kSm70MtpNormMetaBytes;
    CUDACHECK(cudaMemset(mtp_data, kSm70Tp4PushAllreduceSentinelByte,
                         kSm70Tp4PushAllreduceBufferBytes - kSm70MtpNormOffset -
                             kSm70MtpNormMetaBytes));
    sm70_tp4_push_buffers_registered_ = true;
  }

  void register_sm70_tp8_hierarchical_push_buffer(void** ptrs) {
    if (world_size_ != kSm70Tp8HierarchicalPushWorldSize || fully_connected_ ||
        !custom_allreduce_current_device_is_sm70()) {
      throw std::runtime_error(
          "SM70 hierarchical push all-reduce requires non-fully-connected "
          "TP8 on SM70.");
    }
    for (int peer = 0; peer < world_size_; ++peer) {
      if (sm70_tp8_hierarchical_peer(rank_, peer) && ptrs[peer] == nullptr) {
        throw std::runtime_error(
            "SM70 hierarchical push all-reduce received a null required "
            "peer buffer.");
      }
      sm70_tp8_hierarchical_push_buffers_.ptrs[peer] = ptrs[peer];
    }
    auto* local_data =
        static_cast<char*>(ptrs[rank_]) + kSm70Tp8HierarchicalPushSignalBytes;
    CUDACHECK(cudaMemset(local_data, kSm70Tp4PushAllreduceSentinelByte,
                         kSm70Tp8HierarchicalPushBufferBytes -
                             kSm70Tp8HierarchicalPushSignalBytes));
    sm70_tp8_hierarchical_push_buffers_registered_ = true;
  }

  RankData* rank_data_for_buffer(cudaStream_t stream, void* buffer,
                                 const char* op_name) {
    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(buffer);
    } else {
      auto it = buffers_.find(buffer);
      if (it == buffers_.end()) {
        throw std::runtime_error(
            std::string(op_name) + " buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(buffer)) +
            " is not registered!");
      }
      ptrs = it->second;
    }
    return ptrs;
  }

  // Note: when registering graph buffers, we intentionally choose to not
  // deduplicate the addresses. That means if the allocator reuses some
  // addresses, they will be registered again. This is to account for the
  // remote possibility of different allocation patterns between ranks. For
  // example, rank 1 may get the same input address for the second allreduce,
  // but rank 2 got a different address. IPC handles have internal reference
  // counting mechanism so overhead should be small.
  void register_graph_buffers(
      const std::vector<std::string>& handles,
      const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          if (sm70_tp8_hierarchical_custom_ar_enabled(policy_, world_size_,
                                                      fully_connected_) &&
              !sm70_tp8_hierarchical_peer(rank_, j)) {
            rd.ptrs[j] = nullptr;
            continue;
          }
          char* handle =
              open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    CUDACHECK(cudaMemcpy(d_rank_data_base_, rank_data.data(),
                         sizeof(RankData) * num_buffers,
                         cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  /**
   * Performs allreduce, assuming input has already been registered.
   *
   * Block and grid default configs are results after careful grid search.
   * Using 36 blocks give the best or close to the best runtime on the devices
   * I tried: A100, A10, A30, T4, V100. You'll notice that NCCL kernels also
   * only take a small amount of SMs. Not quite sure the underlying reason,
   * but my guess is that too many SMs will cause contention on NVLink bus.
   */
  template <typename T>
  void allreduce(cudaStream_t stream, T* input, T* output, int size,
                 int threads = 512, int block_limit = defaultBlockLimit) {
    block_limit = custom_allreduce_block_limit(
        policy_, block_limit, world_size_, fully_connected_,
        static_cast<size_t>(size) * sizeof(T), true);
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error(
          "custom allreduce currently requires input length to be multiple "
          "of " +
          std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks) + ". Got " +
                               std::to_string(block_limit));

    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if constexpr (std::is_same_v<T, half>) {
      const size_t raw_bytes = static_cast<size_t>(size) * sizeof(half);
      if (sm70_tp2_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          world_size_ == kSm70Tp2PushAllreduceWorldSize && fully_connected_ &&
          raw_bytes > 0 && raw_bytes <= kSm70Tp2PushAllreduceMaxBytes &&
          raw_bytes % 16 == 0 && custom_allreduce_current_device_is_sm70()) {
        const int packed_size = size / d;
        const int push_blocks = static_cast<int>(
            (raw_bytes + kSm70Tp2PushAllreduceThreads * 16 - 1) /
            (kSm70Tp2PushAllreduceThreads * 16));
        sm70_tp2_cross_device_reduce_1stage_push<false>
            <<<push_blocks, kSm70Tp2PushAllreduceThreads, 0, stream>>>(
                sm70_tp2_push_buffers_, input, nullptr, output, rank_,
                packed_size);
        return;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      // Push protocols copy directly from `input` into pre-registered push
      // buffers without reading `ptrs`. Dispatch them BEFORE appending `input`
      // to `graph_unreg_buffers_` so captured TP4/TP8 push allreduces do not
      // export and permanently pin hundreds of bogus activation IPC handles.
      const int packed_size = size / d;
      const auto push_bytes = packed_size * sizeof(typename packed_t<T>::P);
      if (sm70_tp4_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          world_size_ == kSm70Tp4PushAllreduceWorldSize && fully_connected_ &&
          custom_allreduce_current_device_is_sm70()) {
        const int push_blocks =
            sm70_tp4_push_allreduce_blocks(policy_, push_bytes, true, true);
        if (push_blocks > 0) {
          if (push_bytes >= 512 * 1024) {
            sm70_cross_device_reduce_1stage_push<kSm70Tp4PushAllreduceWorldSize,
                                                 true>
                <<<push_blocks, sm70_tp4_push_allreduce_threads(push_bytes), 0,
                   stream>>>(sm70_tp4_push_buffers_, input, output, rank_,
                             packed_size);
          } else {
            sm70_cross_device_reduce_1stage_push<kSm70Tp4PushAllreduceWorldSize>
                <<<push_blocks, sm70_tp4_push_allreduce_threads(push_bytes), 0,
                   stream>>>(sm70_tp4_push_buffers_, input, output, rank_,
                             packed_size);
          }
          return;
        }
      }
      if (sm70_tp8_hierarchical_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          sm70_tp8_hierarchical_custom_ar_enabled(policy_, world_size_,
                                                  fully_connected_) &&
          sm70_tp8_hierarchical_allreduce_size(push_bytes)) {
        const int push_blocks =
            sm70_tp8_hierarchical_push_blocks(policy_, push_bytes);
        sm70_tp8_hierarchical_reduce_push<false>
            <<<push_blocks, kSm70Tp8HierarchicalPushThreads, 0, stream>>>(
                sm70_tp8_hierarchical_push_buffers_, input, nullptr, output,
                rank_, packed_size);
        return;
      }
    }
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input);
    } else {
      auto it = buffers_.find(input);
      if (it == buffers_.end())
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      ptrs = it->second;
    }

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    if constexpr (std::is_same_v<T, half>) {
      if (sm70_tp8_hierarchical_custom_ar_enabled(policy_, world_size_,
                                                  fully_connected_) &&
          sm70_tp8_hierarchical_allreduce_size(bytes)) {
        sm70_tp8_hierarchical_reduce<<<1, 512, 0, stream>>>(
            ptrs, sg_, self_sg_, output, rank_, size);
        return;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      const char* blocks_override =
          policy_.raw(CollectivePolicyField::custom_allreduce_block_limit);
      if (world_size_ == 4 && fully_connected_ && bytes >= 384 * 1024 &&
          bytes < 512 * 1024 && block_limit == defaultBlockLimit &&
          (blocks_override == nullptr || blocks_override[0] == '\0') &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          policy_.raw(CollectivePolicyField::sm70_tp4_m5_ar_threads) ==
              nullptr &&
          custom_allreduce_current_device_is_sm70()) {
        cross_device_reduce_2stage<T, 4, true>
            <<<20, 256, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
        return;
      }
    }
    threads = sm70_tp4_m5_allreduce_threads(policy_, world_size_,
                                            fully_connected_, bytes);
    if constexpr (std::is_same_v<T, half>) {
      // Medium TP4 messages benefit from fewer participating warps/CTAs.
      // Keep the two-stage partition, rank order and visibility protocol;
      // explicit diagnostic dispatch overrides retain their existing launch.
      const char* blocks_override =
          policy_.raw(CollectivePolicyField::custom_allreduce_block_limit);
      if (world_size_ == 4 && fully_connected_ && bytes >= 512 * 1024 &&
          bytes <= 768 * 1024 && block_limit == defaultBlockLimit &&
          (blocks_override == nullptr || blocks_override[0] == '\0') &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          custom_allreduce_current_device_is_sm70()) {
        threads = 256;
        block_limit = 20;
      }
    }
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    if constexpr (std::is_same_v<T, half>) {
      if (blocks == 1 && threads == 512 &&
          sm70_tp4_small_allreduce_pack32(policy_, world_size_,
                                          fully_connected_, bytes)) {
        sm70_cross_device_reduce_1stage_pack32<4><<<1, 512, 0, stream>>>(
            ptrs, sg_, self_sg_, output, rank_, bytes / 32);
        return;
      }
    }

    // Check environment variable once
    const char* env_algo =
        policy_.raw(CollectivePolicyField::custom_allreduce_algo);
    bool force_1stage = false;
    bool force_2stage = false;
    if (env_algo != nullptr) {
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        force_1stage = true;
      } else if (std::strcmp(env_algo, "2stage") == 0 ||
                 std::strcmp(env_algo, "twoshot") == 0) {
        force_2stage = true;
      } else {
        throw std::runtime_error(
            "Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " + std::string(env_algo) +
            ". Valid values: 1stage, oneshot, 2stage, twoshot");
      }
    }

#define KL(ngpus, name)                                                       \
  name<T, ngpus><<<blocks, threads, 0, stream>>>(ptrs, sg_, self_sg_, output, \
                                                 rank_, size);
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_1stage) {                                 \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }

    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        throw std::runtime_error(
            "custom allreduce only supports num gpus in (2,4,6,8). Actual "
            "num "
            "gpus = " +
            std::to_string(world_size_));
    }
#undef REDUCE_CASE
#undef KL
  }

  // Whether sm70_allreduce_gemma_rms_norm will write k16_out for these rows.
  bool sm70_push_norm_batch_ready(int num_tokens) const {
    return (num_tokens == 16 || num_tokens == 24 || num_tokens == 32) &&
           fully_connected_ && sm70_tp4_push_buffers_registered_;
  }

  bool sm70_tp2_push_norm_ready(int num_tokens) const {
    return num_tokens >= 1 && num_tokens <= kSm70MtpNormRows &&
           fully_connected_ && sm70_tp2_push_buffers_registered_ &&
           policy_.raw(CollectivePolicyField::custom_allreduce_algo) == nullptr;
  }

  bool sm70_push_norm_mtp_ready(int num_tokens) const {
    return num_tokens >= 1 && num_tokens <= kSm70MtpNormRows &&
           fully_connected_ && sm70_tp4_push_buffers_registered_;
  }

  bool sm70_direct_push_allowed() const {
    const char* algo =
        policy_.raw(CollectivePolicyField::custom_allreduce_algo);
    if (world_size_ == 2) {
      return algo == nullptr;
    }
    if (world_size_ == 4) {
      if (algo == nullptr) return true;
      return std::strcmp(algo, "1stage") == 0 ||
             std::strcmp(algo, "oneshot") == 0;
    }
    return false;
  }

  template <int ngpus, typename ResidualT, typename WeightT,
            bool EightWarpOrder = false>
  void sm70_allreduce_gemma_rms_norm(
      cudaStream_t stream, half* input, const ResidualT* residual,
      const WeightT* weight, half* normalized_out, float* residual_out,
      int num_tokens, int hidden_size, float epsilon,
      bool benchmark_reference = false, half* k16_out = nullptr) {
    if (world_size_ != ngpus || !custom_allreduce_current_device_is_sm70()) {
      throw std::runtime_error("SM70 Gemma RMSNorm prototype requires TP" +
                               std::to_string(ngpus) + " on an SM70 device.");
    }
    if (hidden_size != kSm70GemmaRmsNormHiddenSize) {
      throw std::runtime_error(
          "SM70 Gemma RMSNorm prototype requires hidden_size=" +
          std::to_string(kSm70GemmaRmsNormHiddenSize) + ".");
    }
    constexpr int kMaxTokens = ngpus == 4 ? 64 : kMaxBlocks;
    if (num_tokens <= 0 || num_tokens > kMaxTokens) {
      throw std::runtime_error(
          "SM70 Gemma RMSNorm prototype supports tokens in [1, " +
          std::to_string(kMaxTokens) + "]. Got " + std::to_string(num_tokens) +
          ".");
    }

    if constexpr (ngpus == 2 && std::is_same_v<ResidualT, float>) {
      if (!benchmark_reference && sm70_tp2_push_norm_ready(num_tokens)) {
        auto& mb = vllm::sm70::tp4_published_mailbox();
        if (mb.pushed_active &&
            (mb.world_size != 2 ||
             mb.pushed_ptr != static_cast<const void*>(input) ||
             mb.pushed_m != num_tokens)) {
          TORCH_CHECK(false, "TP2 Direct-push mailbox mismatch: pushed_ptr=",
                      mb.pushed_ptr, " input=", static_cast<const void*>(input),
                      " pushed_m=", mb.pushed_m, " num_tokens=", num_tokens);
        }
        const bool producer_pushed =
            mb.pushed_active && mb.world_size == 2 &&
            mb.pushed_ptr == static_cast<const void*>(input) &&
            mb.pushed_m == num_tokens;
        mb.pushed_active = false;
        RankData tp2_norm_buffers{};
        for (int peer = 0; peer < 2; ++peer) {
          tp2_norm_buffers.ptrs[peer] =
              static_cast<const char*>(sm70_tp2_push_buffers_.ptrs[peer]) +
              kSm70Tp2NormOffset;
        }
        if (producer_pushed) {
          if (rank_ == 0) {
            sm70_tp2_row_recv_gemma_rms_norm<WeightT, 0>
                <<<num_tokens, 640, 0, stream>>>(
                    input, residual, weight, normalized_out, k16_out,
                    residual_out, tp2_norm_buffers.ptrs[rank_], epsilon);
          } else {
            sm70_tp2_row_recv_gemma_rms_norm<WeightT, 1>
                <<<num_tokens, 640, 0, stream>>>(
                    input, residual, weight, normalized_out, k16_out,
                    residual_out, tp2_norm_buffers.ptrs[rank_], epsilon);
          }
          return;
        }
        if (rank_ == 0) {
          sm70_tp2_row_push_allreduce_gemma_rms_norm<WeightT, 0>
              <<<num_tokens, 640, 0, stream>>>(tp2_norm_buffers, input,
                                               residual, weight, normalized_out,
                                               k16_out, residual_out, epsilon);
        } else {
          sm70_tp2_row_push_allreduce_gemma_rms_norm<WeightT, 1>
              <<<num_tokens, 640, 0, stream>>>(tp2_norm_buffers, input,
                                               residual, weight, normalized_out,
                                               k16_out, residual_out, epsilon);
        }
        return;
      }
    }

    if constexpr (ngpus == 4 && std::is_same_v<ResidualT, float>) {
      if (!benchmark_reference && sm70_push_norm_mtp_ready(num_tokens)) {
        auto& mb = vllm::sm70::tp4_published_mailbox();
        if (mb.pushed_active &&
            (mb.world_size != 4 ||
             mb.pushed_ptr != static_cast<const void*>(input) ||
             mb.pushed_m != num_tokens)) {
          TORCH_CHECK(false, "Direct-push mailbox mismatch: pushed_ptr=",
                      mb.pushed_ptr, " input=", static_cast<const void*>(input),
                      " pushed_m=", mb.pushed_m, " num_tokens=", num_tokens);
        }
        const bool producer_pushed =
            mb.pushed_active && mb.world_size == 4 &&
            mb.pushed_ptr == static_cast<const void*>(input) &&
            mb.pushed_m == num_tokens;
        mb.pushed_active = false;
        const char* algorithm =
            policy_.raw(CollectivePolicyField::custom_allreduce_algo);
        bool rotated_order =
            static_cast<size_t>(num_tokens) * hidden_size * sizeof(half) >=
            512 * 1024;
        if (algorithm != nullptr) {
          if (std::strcmp(algorithm, "1stage") == 0 ||
              std::strcmp(algorithm, "oneshot") == 0) {
            rotated_order = false;
          } else if (std::strcmp(algorithm, "2stage") == 0 ||
                     std::strcmp(algorithm, "twoshot") == 0) {
            rotated_order = true;
          } else {
            throw std::runtime_error("Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " +
                                     std::string(algorithm));
          }
        }
        RankData mtp_buffers{};
        for (int peer = 0; peer < 4; ++peer) {
          mtp_buffers.ptrs[peer] =
              static_cast<const char*>(sm70_tp4_push_buffers_.ptrs[peer]) +
              kSm70MtpNormOffset;
        }
        TORCH_CHECK(
            !(producer_pushed && rotated_order),
            "TP4 DirectPush cannot fall back to rotated_order push allreduce "
            "on the same mailbox");
        if (producer_pushed && !rotated_order) {
          switch (rank_) {
            case 0:
              sm70_mtp_row_recv_gemma_rms_norm<WeightT, 0>
                  <<<num_tokens, 640, 0, stream>>>(
                      input, residual, weight, normalized_out, k16_out,
                      residual_out, mtp_buffers.ptrs[rank_], epsilon);
              break;
            case 1:
              sm70_mtp_row_recv_gemma_rms_norm<WeightT, 1>
                  <<<num_tokens, 640, 0, stream>>>(
                      input, residual, weight, normalized_out, k16_out,
                      residual_out, mtp_buffers.ptrs[rank_], epsilon);
              break;
            case 2:
              sm70_mtp_row_recv_gemma_rms_norm<WeightT, 2>
                  <<<num_tokens, 640, 0, stream>>>(
                      input, residual, weight, normalized_out, k16_out,
                      residual_out, mtp_buffers.ptrs[rank_], epsilon);
              break;
            case 3:
              sm70_mtp_row_recv_gemma_rms_norm<WeightT, 3>
                  <<<num_tokens, 640, 0, stream>>>(
                      input, residual, weight, normalized_out, k16_out,
                      residual_out, mtp_buffers.ptrs[rank_], epsilon);
              break;
          }
          return;
        }
        switch (rank_) {
          case 0:
            sm70_mtp_row_push_allreduce_gemma_rms_norm<WeightT, 0>
                <<<num_tokens, 640, 0, stream>>>(
                    mtp_buffers, input, residual, weight, normalized_out,
                    k16_out, residual_out, mtp_buffers.ptrs[rank_], epsilon,
                    rotated_order);
            break;
          case 1:
            sm70_mtp_row_push_allreduce_gemma_rms_norm<WeightT, 1>
                <<<num_tokens, 640, 0, stream>>>(
                    mtp_buffers, input, residual, weight, normalized_out,
                    k16_out, residual_out, mtp_buffers.ptrs[rank_], epsilon,
                    rotated_order);
            break;
          case 2:
            sm70_mtp_row_push_allreduce_gemma_rms_norm<WeightT, 2>
                <<<num_tokens, 640, 0, stream>>>(
                    mtp_buffers, input, residual, weight, normalized_out,
                    k16_out, residual_out, mtp_buffers.ptrs[rank_], epsilon,
                    rotated_order);
            break;
          case 3:
            sm70_mtp_row_push_allreduce_gemma_rms_norm<WeightT, 3>
                <<<num_tokens, 640, 0, stream>>>(
                    mtp_buffers, input, residual, weight, normalized_out,
                    k16_out, residual_out, mtp_buffers.ptrs[rank_], epsilon,
                    rotated_order);
            break;
        }
        return;
      }
      if (num_tokens == kSm70PushNormRows && fully_connected_ &&
          sm70_tp4_push_buffers_registered_) {
        const int blocks = num_tokens * kSm70PushNormParts;
        if (benchmark_reference) {
          sm70_push_allreduce_gemma_rms_norm<WeightT, true>
              <<<blocks, 128, 0, stream>>>(
                  sm70_tp4_push_buffers_, input, residual, weight,
                  normalized_out, residual_out, rank_,
                  sm70_tp4_push_buffers_.ptrs[rank_], epsilon);
        } else {
          sm70_push_allreduce_gemma_rms_norm<WeightT>
              <<<blocks, 128, 0, stream>>>(
                  sm70_tp4_push_buffers_, input, residual, weight,
                  normalized_out, residual_out, rank_,
                  sm70_tp4_push_buffers_.ptrs[rank_], epsilon);
        }
        return;
      }
      if ((num_tokens == 16 || num_tokens == 24 || num_tokens == 32) &&
          !benchmark_reference && fully_connected_ &&
          sm70_tp4_push_buffers_registered_) {
#define VLLM_LAUNCH_SM70_PUSH_NORM_BATCH(ROWS)                                \
  sm70_push_allreduce_gemma_rms_norm_batch<WeightT, ROWS>                     \
      <<<40, 128, 0, stream>>>(sm70_tp4_push_buffers_, input, residual,       \
                               weight, normalized_out, k16_out, residual_out, \
                               rank_, sm70_tp4_push_buffers_.ptrs[rank_],     \
                               epsilon)
        if (num_tokens == 16) {
          VLLM_LAUNCH_SM70_PUSH_NORM_BATCH(16);
        } else if (num_tokens == 24) {
          VLLM_LAUNCH_SM70_PUSH_NORM_BATCH(24);
        } else {
          VLLM_LAUNCH_SM70_PUSH_NORM_BATCH(32);
        }
#undef VLLM_LAUNCH_SM70_PUSH_NORM_BATCH
        return;
      }
    }

    RankData* ptrs = rank_data_for_buffer(stream, input,
                                          "SM70 Gemma RMSNorm prototype input");
    if constexpr (ngpus == 4) {
      // Keep the same 1024-thread CUB reduction topology as vLLM rms_norm.
      // packed_reduce preserves the cross_device_reduce_1stage<half, 4>
      // rank order before the FP32 residual add.
      sm70_peer_reduce_gemma_rms_norm<kSm70GemmaRmsNormThreads, ngpus,
                                      ResidualT, WeightT>
          <<<num_tokens, kSm70GemmaRmsNormThreads, 0, stream>>>(
              ptrs, sg_, self_sg_, residual, weight, normalized_out,
              residual_out, rank_, epsilon, k16_out, num_tokens);
      return;
    }

    const int threads = sm70_gemma_rms_norm_threads(policy_);
#define VLLM_LAUNCH_SM70_GEMMA_RMS_NORM(THREADS)                               \
  sm70_peer_reduce_gemma_rms_norm<THREADS, ngpus, ResidualT, WeightT,          \
                                  EightWarpOrder>                              \
      <<<num_tokens, THREADS, 0, stream>>>(                                    \
          ptrs, sg_, self_sg_, residual, weight, normalized_out, residual_out, \
          rank_, epsilon, k16_out, num_tokens)
    switch (threads) {
      case 256:
        VLLM_LAUNCH_SM70_GEMMA_RMS_NORM(256);
        break;
      case 512:
        VLLM_LAUNCH_SM70_GEMMA_RMS_NORM(512);
        break;
      default:
        VLLM_LAUNCH_SM70_GEMMA_RMS_NORM(1024);
        break;
    }
#undef VLLM_LAUNCH_SM70_GEMMA_RMS_NORM
  }

  template <int ngpus, typename ResidualT, typename WeightT>
  void sm70_reduce_scatter_gemma_rms_norm_all_gather(
      cudaStream_t stream, half* input, half* shared_output,
      const ResidualT* residual, const WeightT* weight, float* residual_out,
      int num_tokens, int hidden_size, float epsilon) {
    if (world_size_ != ngpus || (ngpus != 2 && !fully_connected_) ||
        !custom_allreduce_current_device_is_sm70()) {
      throw std::runtime_error(
          "SM70 long-prefill fused norm requires P2P/fully connected TP" +
          std::to_string(ngpus) + " on SM70.");
    }
    if (hidden_size != kSm70GemmaRmsNormHiddenSize || num_tokens <= 0 ||
        num_tokens % ngpus != 0) {
      throw std::runtime_error(
          "SM70 long-prefill fused norm requires a TP-divisible [M, 5120] "
          "input.");
    }
    const int tokens_per_rank = num_tokens / ngpus;
    if (tokens_per_rank > kSm70LongPrefillMaxTokensPerRank) {
      throw std::runtime_error(
          "SM70 long-prefill fused norm exceeds the token-shard capacity.");
    }

    RankData* input_ptrs =
        rank_data_for_buffer(stream, input, "long-prefill fused norm input");
    RankData* output_ptrs = rank_data_for_buffer(
        stream, shared_output, "long-prefill fused norm output");
    const int threads = sm70_tp4_long_fused_norm_threads(policy_);
    const int blocks =
        std::min(tokens_per_rank, sm70_tp4_long_fused_norm_blocks(policy_));
#define VLLM_LAUNCH_SM70_TP4_LONG_FUSED_NORM(THREADS)                          \
  sm70_peer_reduce_scatter_gemma_rms_norm_all_gather<THREADS, ngpus,           \
                                                     ResidualT, WeightT>       \
      <<<blocks, THREADS, 0, stream>>>(input_ptrs, output_ptrs, sg_, self_sg_, \
                                       residual, weight, residual_out, rank_,  \
                                       num_tokens, epsilon)
    switch (threads) {
      case 256:
        VLLM_LAUNCH_SM70_TP4_LONG_FUSED_NORM(256);
        break;
      case 1024:
        VLLM_LAUNCH_SM70_TP4_LONG_FUSED_NORM(1024);
        break;
      default:
        VLLM_LAUNCH_SM70_TP4_LONG_FUSED_NORM(512);
        break;
    }
#undef VLLM_LAUNCH_SM70_TP4_LONG_FUSED_NORM
  }

  template <typename T>
  void allreduce_sum2(cudaStream_t stream, T* input_a, T* input_b, T* output,
                      int size, int threads = 512,
                      int block_limit = defaultBlockLimit) {
    block_limit = custom_allreduce_block_limit(
        policy_, block_limit, world_size_, fully_connected_,
        static_cast<size_t>(size) * sizeof(T), false);
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error(
          "custom allreduce sum2 currently requires input length to be "
          "multiple of " +
          std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks) + ". Got " +
                               std::to_string(block_limit));

    RankData* ptrs_a;
    RankData* ptrs_b;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if constexpr (std::is_same_v<T, half>) {
      const size_t raw_bytes = static_cast<size_t>(size) * sizeof(half);
      if (sm70_tp2_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          world_size_ == kSm70Tp2PushAllreduceWorldSize && fully_connected_ &&
          raw_bytes > 0 && raw_bytes <= kSm70Tp2PushAllreduceMaxBytes &&
          raw_bytes % 16 == 0 && custom_allreduce_current_device_is_sm70()) {
        const int packed_size = size / d;
        const int push_blocks = static_cast<int>(
            (raw_bytes + kSm70Tp2PushAllreduceThreads * 16 - 1) /
            (kSm70Tp2PushAllreduceThreads * 16));
        sm70_tp2_cross_device_reduce_1stage_push<true>
            <<<push_blocks, kSm70Tp2PushAllreduceThreads, 0, stream>>>(
                sm70_tp2_push_buffers_, input_a, input_b, output, rank_,
                packed_size);
        return;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      // Dispatch TP4/TP8 sum2 push fastpaths BEFORE appending input_a/input_b
      // to `graph_unreg_buffers_` (push kernels never read ptrs_a/ptrs_b).
      const int packed_size = size / d;
      const auto push_bytes = packed_size * sizeof(typename packed_t<T>::P);
      const char* batch = policy_.raw(
          CollectivePolicyField::sm70_tp4_push_allreduce_qwen38_batch);
      const bool qwen38_batch =
          (batch == nullptr || std::strcmp(batch, "1") == 0) &&
          (push_bytes == kSm70Tp4PushAllreduceQwen38M4Bytes ||
           push_bytes == kSm70Tp4PushAllreduceQwen38M8Bytes ||
           push_bytes == kSm70Tp4PushAllreduceBytes ||
           sm70_qwen4exp_verify_batch_bytes(push_bytes) ||
           sm70_qwen4_h2048_bytes(push_bytes));
      const char* batch_fastpath =
          policy_.raw(CollectivePolicyField::sm70_qwen38_batch_fastpath);
      const bool qwen38_m2 = push_bytes == kSm70Tp4PushAllreduceQwen38M2Bytes &&
                             batch_fastpath != nullptr &&
                             std::strcmp(batch_fastpath, "1") == 0 &&
                             (batch == nullptr || std::strcmp(batch, "1") == 0);
      const char* mtp5 =
          policy_.raw(CollectivePolicyField::sm70_tp4_push_allreduce_mtp5);
      const bool qwen38_mtp5 =
          (mtp5 == nullptr || std::strcmp(mtp5, "1") == 0) &&
          push_bytes == kSm70Tp4PushAllreduceQwen4ExpMtp5Bytes;
      const char* qwen4_exp_m1 =
          policy_.raw(CollectivePolicyField::sm70_tp4_push_allreduce_sum2_m1);
      const bool qwen4_exp_m1_enabled =
          push_bytes == kSm70Tp4PushAllreduceQwen4ExpBytes &&
          (qwen4_exp_m1 == nullptr || std::strcmp(qwen4_exp_m1, "1") == 0);

      const char* sum2_push_any =
          policy_.raw(CollectivePolicyField::sm70_tp4_sum2_push_any);
      const char* small = policy_.raw(
          CollectivePolicyField::sm70_tp4_push_allreduce_small_messages);
      const bool generic_small =
          sum2_push_any != nullptr && std::strcmp(sum2_push_any, "1") == 0 &&
          small != nullptr && std::strcmp(small, "1") == 0 && push_bytes > 0 &&
          push_bytes <= kSm70Tp4PushAllreduceM8Bytes && push_bytes % 16 == 0;

      if (sm70_tp8_hierarchical_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          sm70_tp8_hierarchical_custom_ar_enabled(policy_, world_size_,
                                                  fully_connected_) &&
          sm70_tp8_hierarchical_allreduce_size(push_bytes)) {
        const int push_blocks =
            sm70_tp8_hierarchical_push_blocks(policy_, push_bytes);
        sm70_tp8_hierarchical_reduce_push<true>
            <<<push_blocks, kSm70Tp8HierarchicalPushThreads, 0, stream>>>(
                sm70_tp8_hierarchical_push_buffers_, input_a, input_b, output,
                rank_, packed_size);
        return;
      }
      if (sm70_tp4_push_buffers_registered_ &&
          status == cudaStreamCaptureStatusActive &&
          policy_.raw(CollectivePolicyField::custom_allreduce_algo) ==
              nullptr &&
          world_size_ == kSm70Tp4PushAllreduceWorldSize && fully_connected_ &&
          (generic_small || qwen38_batch || qwen38_m2 || qwen38_mtp5 ||
           qwen4_exp_m1_enabled) &&
          custom_allreduce_current_device_is_sm70()) {
        const int push_blocks =
            sm70_tp4_push_allreduce_blocks(policy_, push_bytes, generic_small);
        if (push_blocks > 0) {
          if (generic_small && !logged_sum2_generic_push_.exchange(true)) {
            std::cerr << "V41 sum2 generic push active bytes=" << push_bytes
                      << " blocks=" << push_blocks << " rank=" << rank_
                      << std::endl;
          }
          sm70_cross_device_reduce_sum2_1stage_push<
              kSm70Tp4PushAllreduceWorldSize>
              <<<push_blocks, kSm70Tp4PushAllreduceThreads, 0, stream>>>(
                  sm70_tp4_push_buffers_, input_a, input_b, output, rank_,
                  packed_size);
          return;
        }
      }
    }
    if (status == cudaStreamCaptureStatusActive) {
      ptrs_a = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input_a);
      ptrs_b = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input_b);
    } else {
      auto it_a = buffers_.find(input_a);
      auto it_b = buffers_.find(input_b);
      if (it_a == buffers_.end() || it_b == buffers_.end())
        throw std::runtime_error(
            "custom allreduce sum2 input address is not registered!");
      ptrs_a = it_a->second;
      ptrs_b = it_b->second;
    }

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    const char* env_algo =
        policy_.raw(CollectivePolicyField::custom_allreduce_algo);
    bool force_1stage = false;
    bool force_2stage = false;
    if (env_algo != nullptr) {
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        force_1stage = true;
      } else if (std::strcmp(env_algo, "2stage") == 0 ||
                 std::strcmp(env_algo, "twoshot") == 0) {
        force_2stage = true;
      } else {
        throw std::runtime_error(
            "Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " + std::string(env_algo) +
            ". Valid values: 1stage, oneshot, 2stage, twoshot");
      }
    }

#define SUM2_KL(ngpus, name)                      \
  name<T, ngpus><<<blocks, threads, 0, stream>>>( \
      ptrs_a, ptrs_b, sg_, self_sg_, output, rank_, size);
#define SUM2_CASE(ngpus)                                   \
  case ngpus: {                                            \
    if (force_1stage) {                                    \
      SUM2_KL(ngpus, cross_device_reduce_sum2_1stage);     \
    } else if (force_2stage) {                             \
      SUM2_KL(ngpus, cross_device_reduce_sum2_2stage);     \
    } else {                                               \
      if (world_size_ == 2) {                              \
        SUM2_KL(ngpus, cross_device_reduce_sum2_1stage);   \
      } else if (fully_connected_) {                       \
        if ((world_size_ <= 4 && bytes < 512 * 1024) ||    \
            (world_size_ <= 8 && bytes < 256 * 1024)) {    \
          SUM2_KL(ngpus, cross_device_reduce_sum2_1stage); \
        } else {                                           \
          SUM2_KL(ngpus, cross_device_reduce_sum2_2stage); \
        }                                                  \
      }                                                    \
    }                                                      \
    break;                                                 \
  }

    switch (world_size_) {
      SUM2_CASE(2)
      SUM2_CASE(4)
      SUM2_CASE(6)
      SUM2_CASE(8)
      default:
        throw std::runtime_error(
            "custom allreduce sum2 only supports num gpus in (2,4,6,8). "
            "Actual num gpus = " +
            std::to_string(world_size_));
    }
#undef SUM2_CASE
#undef SUM2_KL
  }

  template <typename T>
  void tile_runtime_allreduce(cudaStream_t stream, const T* input, T* staging,
                              T* output, int size, int tile_numel,
                              int engine_blocks, int compute_iters) {
    if (world_size_ != 2) {
      throw std::runtime_error(
          "SM70 tile runtime prototype currently supports only TP2.");
    }

    auto pack = packed_t<T>::P::size;
    if (size % pack != 0 || tile_numel % pack != 0) {
      throw std::runtime_error(
          "SM70 tile runtime prototype requires size and tile_numel to be "
          "multiples of " +
          std::to_string(pack));
    }
    if (tile_numel <= 0) {
      throw std::runtime_error("tile_numel must be positive.");
    }

    const int packed_size = size / pack;
    const int tile_packed_size = tile_numel / pack;
    const int tile_count =
        (packed_size + tile_packed_size - 1) / tile_packed_size;
    if (tile_count <= 0 || tile_count > kMaxBlocks) {
      throw std::runtime_error(
          "SM70 tile runtime prototype supports tile_count in [1, " +
          std::to_string(kMaxBlocks) + "]. Got " + std::to_string(tile_count));
    }

    auto it = buffers_.find(staging);
    if (it == buffers_.end()) {
      throw std::runtime_error(
          "tile runtime staging buffer address " +
          std::to_string(reinterpret_cast<uint64_t>(staging)) +
          " is not registered!");
    }
    RankData* ptrs = it->second;

    const int threads = 256;
    int blocks = engine_blocks > 0 ? engine_blocks : tile_count;
    blocks = std::max(1, std::min(blocks, tile_count));
    compute_iters = std::max(0, compute_iters);

#define TILE_RUNTIME_CASE(ngpus)                                               \
  case ngpus: {                                                                \
    sm70_tile_runtime_reduce_kernel<T, ngpus><<<blocks, threads, 0, stream>>>( \
        ptrs, sg_, self_sg_, input, staging, output, rank_, packed_size,       \
        tile_packed_size, tile_count, compute_iters);                          \
    break;                                                                     \
  }

    switch (world_size_) {
      TILE_RUNTIME_CASE(2)
      default:
        throw std::runtime_error(
            "SM70 tile runtime prototype only supports world_size=2.");
    }
#undef TILE_RUNTIME_CASE
  }

  template <typename T>
  void tile_runtime_allreduce_engine(cudaStream_t stream, const T* input,
                                     T* staging, T* output, int size,
                                     int tile_numel, int producer_blocks,
                                     int reducer_blocks, int compute_iters) {
    if (world_size_ != 2) {
      throw std::runtime_error(
          "SM70 tile runtime engine currently supports only TP2.");
    }

    auto pack = packed_t<T>::P::size;
    if (size % pack != 0 || tile_numel % pack != 0) {
      throw std::runtime_error(
          "SM70 tile runtime engine requires size and tile_numel to be "
          "multiples of " +
          std::to_string(pack));
    }
    if (tile_numel <= 0) {
      throw std::runtime_error("tile_numel must be positive.");
    }

    const int packed_size = size / pack;
    const int tile_packed_size = tile_numel / pack;
    const int tile_count =
        (packed_size + tile_packed_size - 1) / tile_packed_size;
    if (tile_count <= 0 || tile_count > kMaxBlocks) {
      throw std::runtime_error(
          "SM70 tile runtime engine supports tile_count in [1, " +
          std::to_string(kMaxBlocks) + "]. Got " + std::to_string(tile_count));
    }

    auto it = buffers_.find(staging);
    if (it == buffers_.end()) {
      throw std::runtime_error(
          "tile runtime staging buffer address " +
          std::to_string(reinterpret_cast<uint64_t>(staging)) +
          " is not registered!");
    }
    RankData* ptrs = it->second;

    producer_blocks =
        producer_blocks > 0 ? producer_blocks : std::min(tile_count, 4);
    reducer_blocks = reducer_blocks > 0 ? reducer_blocks : tile_count;
    producer_blocks = std::max(1, std::min(producer_blocks, tile_count));
    reducer_blocks = std::max(1, std::min(reducer_blocks, tile_count));
    compute_iters = std::max(0, compute_iters);

    const int threads = 256;
    const int blocks = producer_blocks + reducer_blocks;

#define TILE_RUNTIME_ENGINE_CASE(ngpus)                                        \
  case ngpus: {                                                                \
    sm70_tile_runtime_engine_kernel<T, ngpus><<<blocks, threads, 0, stream>>>( \
        ptrs, sg_, self_sg_, input, staging, output, rank_, packed_size,       \
        tile_packed_size, tile_count, producer_blocks, reducer_blocks,         \
        compute_iters);                                                        \
    break;                                                                     \
  }

    switch (world_size_) {
      TILE_RUNTIME_ENGINE_CASE(2)
      default:
        throw std::runtime_error(
            "SM70 tile runtime engine only supports world_size=2.");
    }
#undef TILE_RUNTIME_ENGINE_CASE
  }

  template <typename T>
  void tile_runtime_wait_reduce(cudaStream_t stream, T* staging, T* output,
                                int size, int tile_numel, int reducer_blocks) {
    if (world_size_ != 2) {
      throw std::runtime_error(
          "SM70 tile runtime wait-reduce currently supports only TP2.");
    }

    auto pack = packed_t<T>::P::size;
    if (size % pack != 0 || tile_numel % pack != 0) {
      throw std::runtime_error(
          "SM70 tile runtime wait-reduce requires size and tile_numel to be "
          "multiples of " +
          std::to_string(pack));
    }
    if (tile_numel <= 0) {
      throw std::runtime_error("tile_numel must be positive.");
    }

    const int packed_size = size / pack;
    const int tile_packed_size = tile_numel / pack;
    const int tile_count =
        (packed_size + tile_packed_size - 1) / tile_packed_size;
    if (tile_count <= 0 || tile_count > kMaxBlocks) {
      throw std::runtime_error(
          "SM70 tile runtime wait-reduce supports tile_count in [1, " +
          std::to_string(kMaxBlocks) + "]. Got " + std::to_string(tile_count));
    }

    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(staging);
    } else {
      auto it = buffers_.find(staging);
      if (it == buffers_.end()) {
        throw std::runtime_error(
            "tile runtime wait-reduce staging address " +
            std::to_string(reinterpret_cast<uint64_t>(staging)) +
            " is not registered!");
      }
      ptrs = it->second;
    }

    reducer_blocks =
        reducer_blocks > 0 ? reducer_blocks : std::min(tile_count, 4);
    reducer_blocks = std::max(1, std::min(reducer_blocks, tile_count));

    constexpr int threads = 256;

#define TILE_RUNTIME_WAIT_REDUCE_CASE(ngpus)                                   \
  case ngpus: {                                                                \
    sm70_tile_runtime_wait_reduce_kernel<T, ngpus>                             \
        <<<reducer_blocks, threads, 0, stream>>>(                              \
            ptrs, sg_, self_sg_, output, rank_, packed_size, tile_packed_size, \
            tile_count);                                                       \
    break;                                                                     \
  }

    switch (world_size_) {
      TILE_RUNTIME_WAIT_REDUCE_CASE(2)
      default:
        throw std::runtime_error(
            "SM70 tile runtime wait-reduce only supports world_size=2.");
    }
#undef TILE_RUNTIME_WAIT_REDUCE_CASE
  }

  void top1_argmax(cudaStream_t stream, float* input_pair, int64_t* output,
                   int rows) {
    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input_pair);
    } else {
      auto it = buffers_.find(input_pair);
      if (it == buffers_.end())
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input_pair)) +
            " is not registered!");
      ptrs = it->second;
    }

#define TOP1_CASE(ngpus)                                                   \
  case ngpus: {                                                            \
    cross_device_top1_argmax<ngpus>                                        \
        <<<1, 128, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, rows); \
    break;                                                                 \
  }

    switch (world_size_) {
      TOP1_CASE(2)
      TOP1_CASE(4)
      TOP1_CASE(6)
      TOP1_CASE(8)
      default:
        throw std::runtime_error(
            "custom top1 argmax only supports num gpus in (2,4,6,8). Actual "
            "num gpus = " +
            std::to_string(world_size_));
    }
#undef TOP1_CASE
  }

  ~CustomAllreduce() {
    for (auto [_, ptr] : ipc_handles_) {
      CUDACHECK(cudaIpcCloseMemHandle(ptr));
    }
  }
};

/**
 * To inspect PTX/SASS, copy paste this header file to compiler explorer and
 add a template instantiation:
 * template void vllm::CustomAllreduce::allreduce<half>(cudaStream_t, half *,
 half *, int, int, int);
*/
}  // namespace vllm
