#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/library.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_radix_sort.cuh>

#include "fp8_kv_utils.cuh"
#include "fused_mma.h"

namespace {

int kv_cache_dtype_code_from_string(const std::string& kv_cache_dtype) {
  if (kv_cache_dtype == "auto" || kv_cache_dtype == "float16" ||
      kv_cache_dtype == "bfloat16") {
    return flash_v100::KV_CACHE_DTYPE_FP16;
  }
  if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
    return flash_v100::KV_CACHE_DTYPE_FP8_E4M3;
  }
  if (kv_cache_dtype == "fp8_e5m2") {
    return flash_v100::KV_CACHE_DTYPE_FP8_E5M2;
  }
  return -1;
}

constexpr int kWarpSize = 32;
constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
constexpr int kXQATCBlockN = 128;
constexpr int kXQATCStride = 128;
// QSA exposes selected four-token microblocks as virtual paged KV. Keep enough
// page slots for one full XQA tile at that minimum supported granularity.
constexpr int kXQATCPageIdsCapacity = kXQATCBlockN / 4;
constexpr int kXQATC256WideWarpCount = 8;
constexpr int kXQATC256WideThreads = kXQATC256WideWarpCount * kWarpSize;
constexpr int kXQATC256WideBlockM = 8;
constexpr int kXQATC256WideThreadsPerRow = kWarpSize;
constexpr int kXQATCG6DualCtaThreads = 6 * kWarpSize;
constexpr int kXQATCG6Pipeline8WarpThreads = 8 * kWarpSize;
constexpr int kXQARouteAllSeqLens = 0;
constexpr int kXQARouteShortSeqLens = -1;
constexpr int kXQARouteLongSeqLens = 1;
constexpr int kXQARouteP1024Sawtooth = 4;
constexpr int kXQARouteP256Sawtooth = 5;
constexpr int kXQARouteP1024SawtoothMid = 6;
constexpr int kXQARouteP1024SawtoothFinal = 7;
constexpr int kXQARouteRangeSeqLens = 8;
constexpr int kXQARouteWaveLongSeqLens = 9;
// The dense 256/128-half strides alias Volta shared-memory banks in the
// WMMA A/B fragment loads. Both padded strides remain 16-byte aligned.
constexpr int kXQATC256WidePaddedQStride = 264;
constexpr int kXQATC256WidePaddedKVStride = 136;
constexpr int kXQATC256WideAlignedPaddedQStride = 272;
constexpr int kXQATC256WideAlignedPaddedKVStride = 144;
constexpr int kXQATCQKPipelinePanelDim = 64;
constexpr int kXQATCQKPipelineKVStride = 72;
constexpr float kXQANegInf = -1.0e30f;

template <bool PADDED_SMEM, bool ALIGNED_PADDED_SMEM = false>
struct alignas(256) XQATCSmem256WideLayout {
  static_assert(!ALIGNED_PADDED_SMEM || PADDED_SMEM,
                "Aligned padding requires padded shared memory");
  static constexpr int kQStride =
      PADDED_SMEM ? (ALIGNED_PADDED_SMEM ? kXQATC256WideAlignedPaddedQStride
                                         : kXQATC256WidePaddedQStride)
                  : 256;
  static constexpr int kKVStride =
      PADDED_SMEM ? (ALIGNED_PADDED_SMEM ? kXQATC256WideAlignedPaddedKVStride
                                         : kXQATC256WidePaddedKVStride)
                  : kXQATCStride;
  static constexpr int kQKStride = kKVStride;
  alignas(16) __half q[kXQATC256WideBlockM * kQStride];
  union {
    alignas(16) __half k[kXQATCBlockN * kKVStride];
    alignas(16) __half v[kXQATCBlockN * kKVStride];
  } reuse_kv;
  struct {
    alignas(16) float s[kXQATC256WideBlockM * kXQATCBlockN];
    alignas(16) __half p[kXQATC256WideBlockM * kXQATCBlockN];
  } reuse_sp;
  alignas(16) float row_max[kXQATC256WideBlockM];
  alignas(16) float row_sum[kXQATC256WideBlockM];
  alignas(16) int page_ids[kXQATCPageIdsCapacity];

  __device__ __forceinline__ __half* k_buffer(int) { return reuse_kv.k; }
  __device__ __forceinline__ __half* v_buffer() { return reuse_kv.v; }
};

template <bool PADDED_SMEM, bool ALIGNED_PADDED_SMEM = false>
struct alignas(256) XQATCQKPipelineSmem256WideLayout {
  static_assert(!ALIGNED_PADDED_SMEM || PADDED_SMEM,
                "Aligned padding requires padded shared memory");
  static constexpr int kQStride =
      PADDED_SMEM ? (ALIGNED_PADDED_SMEM ? kXQATC256WideAlignedPaddedQStride
                                         : kXQATC256WidePaddedQStride)
                  : 256;
  static constexpr int kKVStride =
      PADDED_SMEM ? (ALIGNED_PADDED_SMEM ? kXQATC256WideAlignedPaddedKVStride
                                         : kXQATC256WidePaddedKVStride)
                  : kXQATCStride;
  static constexpr int kQKStride = kXQATCQKPipelineKVStride;
  struct QKBuffers {
    alignas(16) __half panel[2][kXQATCBlockN * kQKStride];
  };

  alignas(16) __half q[kXQATC256WideBlockM * kQStride];
  union {
    QKBuffers qk;
    alignas(16) __half v[kXQATCBlockN * kKVStride];
  } reuse_kv;
  struct {
    alignas(16) float s[kXQATC256WideBlockM * kXQATCBlockN];
    alignas(16) __half p[kXQATC256WideBlockM * kXQATCBlockN];
  } reuse_sp;
  alignas(16) float row_max[kXQATC256WideBlockM];
  alignas(16) float row_sum[kXQATC256WideBlockM];
  alignas(16) int page_ids[kXQATCPageIdsCapacity];

  __device__ __forceinline__ __half* k_buffer(int index) {
    return reuse_kv.qk.panel[index];
  }
  __device__ __forceinline__ __half* v_buffer() { return reuse_kv.v; }
};

constexpr int kXQATCStagedPVTileRows = 64;

template <bool PADDED_SMEM>
struct alignas(256) XQATCStagedPVSmem256Wide {
  static constexpr int kKVStride =
      PADDED_SMEM ? kXQATC256WidePaddedKVStride : kXQATCStride;
  alignas(16) __half v[kXQATCStagedPVTileRows * kKVStride];
  alignas(16) int page_ids[kXQATCPageIdsCapacity];
};

bool xqa_padded_smem_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_PADDED_SMEM");
  return value == nullptr || value[0] != '0';
}

bool xqa_g6_dual_cta_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_DUAL_CTA");
  return value != nullptr && value[0] == '1';
}

bool xqa_e4m3_batch_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_E4M3_BATCH_XQA");
  return value == nullptr || value[0] != '0';
}

bool xqa_e4m3_batch_optimized_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_E4M3_BATCH_XQA_OPTIMIZED");
  return value == nullptr || value[0] != '0';
}

bool xqa_e4m3_page800_fastpath_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_E4M3_PAGE800_FASTPATH");
  return value == nullptr || value[0] != '0';
}

bool xqa_e4m3_page800_fastpath_trace_enabled() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_E4M3_PAGE800_FASTPATH_TRACE");
  return value != nullptr && value[0] == '1';
}

void trace_xqa_e4m3_page800_fastpath(const int batch_size,
                                     const int partition_size,
                                     const bool active) {
  if (!active || !xqa_e4m3_page800_fastpath_trace_enabled()) {
    return;
  }
  static std::atomic<bool> traced{false};
  if (!traced.exchange(true, std::memory_order_relaxed)) {
    TORCH_WARN("Flash-V100 E4M3 page800 fast path active: batch=", batch_size,
               ", partition_size=", partition_size,
               ", standard interleaved Hkv=1, PV=half2");
  }
}

bool xqa_e5m2_g6_dual_cta_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E5M2_G6_DUAL_CTA");
  return value == nullptr || value[0] != '0';
}

bool xqa_e5m2_g6_split_reduce_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E5M2_G6_SPLIT_REDUCE");
  return value == nullptr || value[0] != '0';
}

bool xqa_e5m2_partition_page_ids_enabled() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_E5M2_PARTITION_PAGE_IDS");
  return value == nullptr || value[0] != '0';
}

bool xqa_e5m2_pair_load_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E5M2_PAIR_LOAD");
  return value == nullptr || value[0] != '0';
}

bool xqa_e5m2_batch_wide_load_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E5M2_BATCH_WIDE_LOAD");
  return value == nullptr || value[0] != '0';
}

bool dflash2_grouped_fixed_interleaved_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_DFLASH2_FIXED_INTERLEAVED");
  return value == nullptr || value[0] != '0';
}

bool dflash2_grouped_stage_page_ids_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_DFLASH2_STAGE_PAGE_IDS");
  return value == nullptr || value[0] != '0';
}

int xqa_e5m2_p1024_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E5M2_P1024_BEGIN");
  return value == nullptr ? 61633 : std::max(1, std::atoi(value));
}

int xqa_e5m2_scalar_xqa_seq_len() {
  const char* value = std::getenv("VLLM_FLASH_V100_DECODE_FP8_XQA_MIN_SEQ_LEN");
  return value == nullptr ? 16384 : std::max(1, std::atoi(value));
}

bool xqa_e5m2_g6_dual_cta_trace_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("VLLM_FLASH_V100_XQA_E5M2_G6_DUAL_CTA_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

bool xqa_mtp5_dual_cta_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA");
  return value == nullptr || value[0] == '1';
}

bool xqa_g6_dual_cta_dense_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_DUAL_CTA_DENSE");
  return value != nullptr && value[0] == '1';
}

bool xqa_g6_p1024_auto_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_AUTO");
  return value == nullptr || value[0] != '0';
}

bool xqa_g6_p1024_auto_trace_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_AUTO_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

bool xqa_g6_p1024_sawtooth_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH");
  return value == nullptr || value[0] != '0';
}

bool xqa_e4m3_g6_p64_p256_auto_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P64_P256_AUTO");
  return value != nullptr && value[0] == '1';
}

bool xqa_e4m3_g6_p64_p256_auto_trace_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P64_P256_AUTO_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

int xqa_e4m3_g6_p256_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P256_BEGIN");
  return value == nullptr ? 12288 : std::max(1, std::atoi(value));
}

int xqa_e4m3_g6_dual_cta_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_DUAL_CTA_BEGIN");
  return value == nullptr ? 32768 : std::max(1, std::atoi(value));
}

bool xqa_e4m3_g6_wave_partitions_enabled() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_WAVE_PARTITIONS");
  return value != nullptr && value[0] == '1';
}

bool xqa_e4m3_g6_merged_wave_launch_enabled() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_MERGED_WAVE_LAUNCH");
  return value != nullptr && value[0] == '1';
}

int xqa_e4m3_g6_p512_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P512_BEGIN");
  return value == nullptr ? 49152 : std::max(1, std::atoi(value));
}

int xqa_e4m3_g6_p896_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P896_BEGIN");
  return value == nullptr ? 98304 : std::max(1, std::atoi(value));
}

int xqa_e4m3_g6_p1664_begin() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_E4M3_G6_P1664_BEGIN");
  return value == nullptr ? 196608 : std::max(1, std::atoi(value));
}

bool decode_partition_size_overridden() {
  return std::getenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE") != nullptr;
}

bool xqa_g6_qk_pipeline_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_QK_PIPELINE");
  return value == nullptr || value[0] != '0';
}

int xqa_g6_qk_pipeline_warps() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_QK_PIPELINE_WARPS");
  return value != nullptr && std::atoi(value) == 6 ? 6 : 8;
}

bool xqa_g6_qk_pipeline_trace_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VLLM_FLASH_V100_XQA_G6_QK_PIPELINE_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

bool xqa_g6_p1024_sawtooth_trace_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

int xqa_g6_p1024_sawtooth_p1024_mid_seq_len() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH_P1024_MID_SEQ_LEN");
  return value == nullptr ? 111104 : std::max(1, std::atoi(value));
}

int xqa_g6_p1024_sawtooth_p256_long_seq_len() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH_P256_LONG_SEQ_LEN");
  return value == nullptr ? 147841 : std::max(1, std::atoi(value));
}

int xqa_g6_p1024_sawtooth_p1024_final_seq_len() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH_P1024_FINAL_SEQ_LEN");
  return value == nullptr ? 258176 : std::max(1, std::atoi(value));
}

bool xqa_split_reduce_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_SPLIT_REDUCE");
  return value != nullptr && value[0] == '1';
}

enum class XQABatchContextRoute : int {
  kDisabled = -1,
  kBaseline = 0,
  kDualCta = 1,
  kDualCtaSplit = 2,
};

bool xqa_batch_context_routing_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_BATCH_CONTEXT_ROUTING");
  return value == nullptr || value[0] != '0';
}

bool xqa_batch_context_routing_trace_enabled() {
  const char* value =
      std::getenv("VLLM_FLASH_V100_XQA_BATCH_CONTEXT_ROUTING_TRACE");
  return value != nullptr && value[0] == '1';
}

XQABatchContextRoute select_xqa_batch_context_route(const int batch_size,
                                                    const int max_seq_len,
                                                    const int partition_size) {
  if (!xqa_batch_context_routing_enabled() || batch_size < 4 ||
      max_seq_len <= 0) {
    return XQABatchContextRoute::kDisabled;
  }
  if (batch_size <= 4) {
    if (max_seq_len <= 8191) {
      return XQABatchContextRoute::kBaseline;
    }
    if (max_seq_len <= 12287) {
      return XQABatchContextRoute::kDualCta;
    }
    return partition_size == 1024 ? XQABatchContextRoute::kBaseline
                                  : XQABatchContextRoute::kDualCtaSplit;
  }
  if (batch_size <= 8) {
    if (max_seq_len <= 4095) {
      return XQABatchContextRoute::kBaseline;
    }
    return max_seq_len <= 12287 ? XQABatchContextRoute::kDualCta
                                : XQABatchContextRoute::kDualCtaSplit;
  }
  if (batch_size <= 12) {
    if (max_seq_len <= 2047) {
      return XQABatchContextRoute::kBaseline;
    }
    return max_seq_len <= 16000 ? XQABatchContextRoute::kDualCta
                                : XQABatchContextRoute::kDualCtaSplit;
  }
  return max_seq_len <= 12287 ? XQABatchContextRoute::kBaseline
                              : XQABatchContextRoute::kDualCta;
}

const char* xqa_batch_context_route_name(const XQABatchContextRoute route) {
  switch (route) {
    case XQABatchContextRoute::kBaseline:
      return "baseline";
    case XQABatchContextRoute::kDualCta:
      return "dual_cta";
    case XQABatchContextRoute::kDualCtaSplit:
      return "dual_cta_split";
    default:
      return "disabled";
  }
}

void trace_xqa_batch_context_route(const int batch_size, const int max_seq_len,
                                   const int partition_size,
                                   const int block_size,
                                   const XQABatchContextRoute route) {
  if (!xqa_batch_context_routing_trace_enabled() ||
      route == XQABatchContextRoute::kDisabled) {
    return;
  }
  const int batch_class = batch_size <= 4    ? 0
                          : batch_size <= 8  ? 1
                          : batch_size <= 12 ? 2
                                             : 3;
  const int context_class = max_seq_len <= 4095    ? 0
                            : max_seq_len <= 8191  ? 1
                            : max_seq_len <= 12287 ? 2
                            : max_seq_len <= 16000 ? 3
                                                   : 4;
  const unsigned long long bit =
      1ULL << (batch_class * 15 + context_class * 3 + static_cast<int>(route));
  static std::atomic<unsigned long long> traced_routes{0};
  const unsigned long long previous =
      traced_routes.fetch_or(bit, std::memory_order_relaxed);
  if ((previous & bit) == 0) {
    TORCH_WARN("Flash-V100 XQA batch/context route active: batch=", batch_size,
               ", max_seq_len=", max_seq_len,
               ", partition_size=", partition_size, ", block_size=", block_size,
               ", route=", xqa_batch_context_route_name(route));
  }
}

int xqa_block16_layout_mode() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_BLOCK16_LAYOUT");
  if (value == nullptr) {
    return 0;
  }
  const int mode = std::atoi(value);
  return mode == 1 || mode == 2 ? mode : 0;
}

bool xqa_block16_layout_required() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_BLOCK16_LAYOUT_REQUIRE");
  return value != nullptr && value[0] == '1';
}

bool xqa_block16_layout_trace_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VLLM_FLASH_V100_XQA_BLOCK16_LAYOUT_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

bool xqa_block784_index_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_BLOCK784_INDEX");
  return value == nullptr || value[0] != '0';
}

bool xqa_block784_index_trace_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("VLLM_FLASH_V100_XQA_BLOCK784_INDEX_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

bool xqa_aligned_padded_smem_enabled() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_ALIGNED_PADDED_SMEM");
  return value != nullptr && value[0] == '1';
}

bool xqa_aligned_padded_smem_trace_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("VLLM_FLASH_V100_XQA_ALIGNED_PADDED_SMEM_TRACE");
    return value != nullptr && value[0] == '1';
  }();
  return enabled;
}

int xqa_split_reduce_dim_tile() {
  const char* value = std::getenv("VLLM_FLASH_V100_XQA_SPLIT_REDUCE_D_TILE");
  if (value == nullptr) {
    return 8;
  }
  const int dim_tile = std::atoi(value);
  return dim_tile == 8 || dim_tile == 16 || dim_tile == 32 ? dim_tile : 8;
}

template <int SEQ_LEN_ROUTE>
__device__ __forceinline__ bool xqa_seq_len_route_active(
    const int seq_len, const int route_seq_len_begin,
    const int route_seq_len_end, const int route_seq_len_final) {
  if constexpr (SEQ_LEN_ROUTE == kXQARouteShortSeqLens) {
    return seq_len < route_seq_len_begin;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteLongSeqLens) {
    return seq_len >= route_seq_len_begin;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteP1024Sawtooth) {
    return (seq_len >= route_seq_len_begin && seq_len < route_seq_len_end) ||
           seq_len >= route_seq_len_final;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteP256Sawtooth) {
    return seq_len < route_seq_len_begin ||
           (seq_len >= route_seq_len_end && seq_len < route_seq_len_final);
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteP1024SawtoothMid) {
    return seq_len >= route_seq_len_begin && seq_len < route_seq_len_end;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteP1024SawtoothFinal) {
    return seq_len >= route_seq_len_final;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteRangeSeqLens) {
    return seq_len >= route_seq_len_begin && seq_len < route_seq_len_end;
  } else if constexpr (SEQ_LEN_ROUTE == kXQARouteWaveLongSeqLens) {
    return seq_len >= route_seq_len_begin;
  }
  return true;
}

__device__ __forceinline__ int xqa_sawtooth_partition_size(
    const int seq_len, const int p1024_mid_seq_len, const int p256_long_seq_len,
    const int p1024_final_seq_len) {
  const bool use_p1024 =
      (seq_len >= p1024_mid_seq_len && seq_len < p256_long_seq_len) ||
      seq_len >= p1024_final_seq_len;
  return use_p1024 ? 1024 : 256;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float shared[NUM_WARPS];
  __shared__ float result;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;

  val = warp_reduce_sum(val);
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();

  val = threadIdx.x < NUM_WARPS ? shared[lane] : 0.f;
  if (warp == 0) {
    val = warp_reduce_sum(val);
    if (lane == 0) {
      result = val;
    }
  }
  __syncthreads();
  return result;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_max(float val) {
  __shared__ float shared[NUM_WARPS];
  __shared__ float result;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;

  val = warp_reduce_max(val);
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();

  val = threadIdx.x < NUM_WARPS ? shared[lane] : -1.0e20f;
  if (warp == 0) {
    val = warp_reduce_max(val);
    if (lane == 0) {
      result = val;
    }
  }
  __syncthreads();
  return result;
}

__device__ __forceinline__ uint32_t
fp8_e5m2_pair_to_half2_bits(const uint16_t raw_pair) {
  return (static_cast<uint32_t>(raw_pair & 0x00ffu) << 8) |
         (static_cast<uint32_t>(raw_pair & 0xff00u) << 16);
}

__device__ __forceinline__ uint4 fp8_e5m2_vector_to_half8(const uint64_t raw) {
  return make_uint4(
      fp8_e5m2_pair_to_half2_bits(static_cast<uint16_t>(raw)),
      fp8_e5m2_pair_to_half2_bits(static_cast<uint16_t>(raw >> 16)),
      fp8_e5m2_pair_to_half2_bits(static_cast<uint16_t>(raw >> 32)),
      fp8_e5m2_pair_to_half2_bits(static_cast<uint16_t>(raw >> 48)));
}

__device__ __forceinline__ uint16_t fp8_e4m3fn_to_half_bits(const uint8_t raw) {
  const uint16_t sign = static_cast<uint16_t>(raw & 0x80u) << 8;
  const uint8_t magnitude = raw & 0x7fu;
  const uint8_t exponent = magnitude >> 3;
  const uint8_t mantissa = magnitude & 0x07u;
  if (magnitude == 0) {
    return sign;
  }
  if (exponent == 0) {
    // E4M3 subnormals are exact fp16 normals: mantissa * 2^-9.
    const uint16_t magnitude_bits =
        mantissa < 2
            ? 0x1800u
            : (mantissa < 4
                   ? static_cast<uint16_t>(0x1c00u | ((mantissa - 2) << 9))
                   : static_cast<uint16_t>(0x2000u | ((mantissa - 4) << 8)));
    return sign | magnitude_bits;
  }
  if (magnitude == 0x7fu) {
    return sign | 0x7e00u;
  }
  return sign | static_cast<uint16_t>((exponent + 8) << 10) |
         static_cast<uint16_t>(mantissa << 7);
}

__device__ __forceinline__ uint32_t
fp8_e4m3fn_pair_to_half2_bits(const uint16_t raw_pair) {
  return static_cast<uint32_t>(
             fp8_e4m3fn_to_half_bits(static_cast<uint8_t>(raw_pair))) |
         (static_cast<uint32_t>(
              fp8_e4m3fn_to_half_bits(static_cast<uint8_t>(raw_pair >> 8)))
          << 16);
}

__device__ __forceinline__ uint32_t
fp8_e4m3fn_pair_to_half2_bits_fast(const uint16_t raw_pair) {
  const uint8_t raw0 = static_cast<uint8_t>(raw_pair);
  const uint8_t raw1 = static_cast<uint8_t>(raw_pair >> 8);
  if ((raw0 & 0x7fu) == 0x7fu || (raw1 & 0x7fu) == 0x7fu) {
    return fp8_e4m3fn_pair_to_half2_bits(raw_pair);
  }

  // Moving a finite E4M3 encoding into the corresponding fp16 sign,
  // exponent, and mantissa fields represents exactly value / 256. A packed
  // half2 multiply restores both values without per-byte exponent branches.
  const uint32_t expanded = (static_cast<uint32_t>(raw_pair & 0x0080u) << 8) |
                            (static_cast<uint32_t>(raw_pair & 0x007fu) << 7) |
                            (static_cast<uint32_t>(raw_pair & 0x8000u) << 16) |
                            (static_cast<uint32_t>(raw_pair & 0x7f00u) << 15);
  union {
    uint32_t u;
    __half2 h2;
  } converter;
  converter.u = expanded;
  converter.h2 = __hmul2(converter.h2, __float2half2_rn(256.0f));
  return converter.u;
}

__device__ __forceinline__ uint4
fp8_e4m3fn_vector_to_half8(const uint64_t raw) {
  return make_uint4(
      fp8_e4m3fn_pair_to_half2_bits(static_cast<uint16_t>(raw)),
      fp8_e4m3fn_pair_to_half2_bits(static_cast<uint16_t>(raw >> 16)),
      fp8_e4m3fn_pair_to_half2_bits(static_cast<uint16_t>(raw >> 32)),
      fp8_e4m3fn_pair_to_half2_bits(static_cast<uint16_t>(raw >> 48)));
}

__device__ __forceinline__ uint4
fp8_e4m3fn_vector_to_half8_fast(const uint64_t raw) {
  return make_uint4(
      fp8_e4m3fn_pair_to_half2_bits_fast(static_cast<uint16_t>(raw)),
      fp8_e4m3fn_pair_to_half2_bits_fast(static_cast<uint16_t>(raw >> 16)),
      fp8_e4m3fn_pair_to_half2_bits_fast(static_cast<uint16_t>(raw >> 32)),
      fp8_e4m3fn_pair_to_half2_bits_fast(static_cast<uint16_t>(raw >> 48)));
}

__device__ __forceinline__ uint4 fp8_e4m3fn_vector_to_half8_lookup(
    const uint64_t raw, const uint16_t* __restrict__ lut) {
  return make_uint4(
      static_cast<uint32_t>(lut[static_cast<uint8_t>(raw)]) |
          (static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 8)]) << 16),
      static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 16)]) |
          (static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 24)]) << 16),
      static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 32)]) |
          (static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 40)]) << 16),
      static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 48)]) |
          (static_cast<uint32_t>(lut[static_cast<uint8_t>(raw >> 56)]) << 16));
}

// Each input byte occupies the low half of a separate 16-bit lane.
__device__ __forceinline__ uint32_t
fp8_e4m3fn_expanded_pair_to_half2_bits(const uint32_t expanded) {
  union {
    uint32_t bits;
    __half2 values;
  } pair;
  pair.bits = ((expanded & 0x007f007fu) << 7) | ((expanded & 0x00800080u) << 8);
  pair.values = __hmul2(pair.values, __float2half2_rn(256.0f));
  return pair.bits;
}

__device__ __forceinline__ uint4 fp8_e4m3fn_vector_to_half8_lut(
    const uint64_t raw, const uint16_t* __restrict__ lut) {
  const uint32_t low = static_cast<uint32_t>(raw);
  const uint32_t high = static_cast<uint32_t>(raw >> 32);
  // Detect either signed NaN code across all eight bytes. Each masked byte
  // is below 0x80, so packed subtraction identifies a zero byte by its borrow.
  const uint32_t low_check = (low ^ 0x7f7f7f7fu) & 0x7f7f7f7fu;
  const uint32_t high_check = (high ^ 0x7f7f7f7fu) & 0x7f7f7f7fu;
  if (((low_check - 0x01010101u) | (high_check - 0x01010101u)) & 0x80808080u)
    return fp8_e4m3fn_vector_to_half8_lookup(raw, lut);
  // Byte permutations expand two codes at once. The exact half2 scaling
  // handles finite normals, subnormals and signed zeros.
  return make_uint4(
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(low, 0, 0x4140)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(low, 0, 0x4342)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(high, 0, 0x4140)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(high, 0, 0x4342)));
}

template <int BLOCK_SIZE, bool CONTIGUOUS_HKV1_LAYOUT,
          int KV_DTYPE = flash_v100::KV_CACHE_DTYPE_FP16,
          bool E4M3_SHARED_LUT = false>
__device__ __forceinline__ uint4 load_xqa_tc_kv_vector(
    const void* __restrict__ kv_cache, const int* __restrict__ page_ids,
    const int copy_idx, const int panel_d_stride_uint4,
    const int tile_page_offset, const int kv_tile_start, const int block_size,
    const int kv_head_idx, const int64_t block_stride,
    const int64_t token_stride, const int64_t head_stride,
    const int panel_offset, const uint16_t* __restrict__ e4m3_lut = nullptr,
    const float* __restrict__ row_scales = nullptr) {
  const int row = copy_idx / panel_d_stride_uint4;
  const int vec_col = copy_idx % panel_d_stride_uint4;
  const int token_offset = tile_page_offset + kv_tile_start + row;
  static_assert(BLOCK_SIZE == 0 || BLOCK_SIZE == 4 || BLOCK_SIZE == 16 ||
                    BLOCK_SIZE == 784 || BLOCK_SIZE == 800 ||
                    BLOCK_SIZE == 1568 || BLOCK_SIZE == 1648 ||
                    BLOCK_SIZE == 3296,
                "Unsupported paged-KV block-size specialization");
  static_assert(!CONTIGUOUS_HKV1_LAYOUT || BLOCK_SIZE == 16 ||
                    BLOCK_SIZE == 800 || BLOCK_SIZE == 1568 ||
                    BLOCK_SIZE == 1648 || BLOCK_SIZE == 3296,
                "The fixed-stride Hkv=1 layout requires a specialized page");
  int logical_block;
  int block_offset;
  if constexpr (BLOCK_SIZE == 4) {
    logical_block = token_offset >> 2;
    block_offset = token_offset & 3;
  } else if constexpr (BLOCK_SIZE == 16) {
    logical_block = token_offset >> 4;
    block_offset = token_offset & 15;
  } else if constexpr (BLOCK_SIZE == 784) {
    logical_block = token_offset / 784;
    block_offset = token_offset - logical_block * 784;
  } else if constexpr (BLOCK_SIZE == 800) {
    logical_block = token_offset >= 800;
    block_offset = token_offset - logical_block * 800;
  } else if constexpr (BLOCK_SIZE == 1568) {
    logical_block = token_offset / 1568;
    block_offset = token_offset - logical_block * 1568;
  } else if constexpr (BLOCK_SIZE == 1648) {
    logical_block = token_offset / 1648;
    block_offset = token_offset - logical_block * 1648;
  } else if constexpr (BLOCK_SIZE == 3296) {
    logical_block = token_offset / 3296;
    block_offset = token_offset - logical_block * 3296;
  } else {
    logical_block = token_offset / block_size;
    block_offset = token_offset % block_size;
  }
  const int physical_block = page_ids[logical_block];
  int64_t physical_offset;
  if constexpr (CONTIGUOUS_HKV1_LAYOUT) {
    constexpr int64_t kHeadDim = 256;
    constexpr int64_t kBlockStride =
        BLOCK_SIZE == 16 ? 16 * kHeadDim : 2 * BLOCK_SIZE * kHeadDim;
    physical_offset = static_cast<int64_t>(physical_block) * kBlockStride +
                      static_cast<int64_t>(block_offset) * kHeadDim +
                      panel_offset;
  } else {
    physical_offset = static_cast<int64_t>(physical_block) * block_stride +
                      static_cast<int64_t>(block_offset) * token_stride +
                      static_cast<int64_t>(kv_head_idx) * head_stride +
                      panel_offset;
  }
  if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16) {
    const uint4* cache_vec = reinterpret_cast<const uint4*>(kv_cache);
    return __ldg(&cache_vec[physical_offset / 8 + vec_col]);
  } else if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
    const uint64_t* cache_vec = reinterpret_cast<const uint64_t*>(kv_cache);
    const uint64_t raw = __ldg(&cache_vec[physical_offset / 8 + vec_col]);
    if (row_scales != nullptr) {
      return flash_v100::int8_vector_to_half8_scaled_f32(raw, row_scales[row]);
    }
    return flash_v100::int8_vector_to_half8_unscaled(raw);
  } else {
    static_assert(KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3 ||
                      KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E5M2,
                  "XQA only supports fp16, FP8 E4M3, FP8 E5M2, and INT8 PTH KV");
    const uint64_t* cache_vec = reinterpret_cast<const uint64_t*>(kv_cache);
    const uint64_t raw = __ldg(&cache_vec[physical_offset / 8 + vec_col]);
    if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3) {
      if constexpr (E4M3_SHARED_LUT) {
        return fp8_e4m3fn_vector_to_half8_lut(raw, e4m3_lut);
      } else {
        return fp8_e4m3fn_vector_to_half8(raw);
      }
    } else {
      static_assert(!E4M3_SHARED_LUT,
                    "The E4M3 conversion LUT requires E4M3 KV");
      return fp8_e5m2_vector_to_half8(raw);
    }
  }
}

template <int BLOCK_SIZE, bool CONTIGUOUS_HKV1_LAYOUT, int NUM_THREADS,
          int KV_DTYPE = flash_v100::KV_CACHE_DTYPE_FP16,
          bool FP8_PAIR_LOAD = false, bool E4M3_SHARED_LUT = false>
__device__ __forceinline__ void load_xqa_tc_kv_panel(
    __half* __restrict__ shared_kv, const void* __restrict__ kv_cache,
    const int* __restrict__ page_ids, const int valid_kv_tile_rows,
    const int panel_d_stride_uint4, const int kv_smem_stride_uint4,
    const int tile_page_offset, const int kv_tile_start, const int block_size,
    const int kv_head_idx, const int64_t block_stride,
    const int64_t token_stride, const int64_t head_stride,
    const int panel_offset, const int copy_thread_idx = threadIdx.x,
    const uint16_t* __restrict__ e4m3_lut = nullptr,
    const float* __restrict__ row_scales = nullptr) {
  uint4* shared_vec = reinterpret_cast<uint4*>(shared_kv);
  if constexpr (FP8_PAIR_LOAD) {
    static_assert(KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3 ||
                      KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E5M2 ||
                      KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH,
                  "Paired XQA loads require 8-bit KV");
    static_assert(
        !E4M3_SHARED_LUT || KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3,
        "Paired LUT conversion requires E4M3");
    const int pair_stride = panel_d_stride_uint4 / 2;
    const int pair_count = valid_kv_tile_rows * pair_stride;
    for (int pair_idx = copy_thread_idx; pair_idx < pair_count;
         pair_idx += NUM_THREADS) {
      const int row = pair_idx / pair_stride;
      const int vec_pair = pair_idx % pair_stride;
      const int token_offset = tile_page_offset + kv_tile_start + row;
      int logical_block;
      int block_offset;
      if constexpr (BLOCK_SIZE == 4) {
        logical_block = token_offset >> 2;
        block_offset = token_offset & 3;
      } else if constexpr (BLOCK_SIZE == 16) {
        logical_block = token_offset >> 4;
        block_offset = token_offset & 15;
      } else if constexpr (BLOCK_SIZE == 784) {
        logical_block = token_offset / 784;
        block_offset = token_offset - logical_block * 784;
      } else if constexpr (BLOCK_SIZE == 800) {
        logical_block = token_offset >= 800;
        block_offset = token_offset - logical_block * 800;
      } else if constexpr (BLOCK_SIZE == 1568) {
        logical_block = token_offset / 1568;
        block_offset = token_offset - logical_block * 1568;
      } else if constexpr (BLOCK_SIZE == 1648) {
        logical_block = token_offset / 1648;
        block_offset = token_offset - logical_block * 1648;
      } else if constexpr (BLOCK_SIZE == 3296) {
        logical_block = token_offset / 3296;
        block_offset = token_offset - logical_block * 3296;
      } else {
        logical_block = token_offset / block_size;
        block_offset = token_offset % block_size;
      }
      const int physical_block = page_ids[logical_block];
      int64_t physical_offset;
      if constexpr (CONTIGUOUS_HKV1_LAYOUT) {
        constexpr int64_t kHeadDim = 256;
        constexpr int64_t kPhysicalBlockStride =
            BLOCK_SIZE == 16 ? 16 * kHeadDim : 2 * BLOCK_SIZE * kHeadDim;
        physical_offset =
            static_cast<int64_t>(physical_block) * kPhysicalBlockStride +
            static_cast<int64_t>(block_offset) * kHeadDim + panel_offset;
      } else {
        physical_offset = static_cast<int64_t>(physical_block) * block_stride +
                          static_cast<int64_t>(block_offset) * token_stride +
                          static_cast<int64_t>(kv_head_idx) * head_stride +
                          panel_offset;
      }
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(kv_cache) +
                              physical_offset / 16 + vec_pair);
      const int shared_offset = row * kv_smem_stride_uint4 + vec_pair * 2;
      const uint64_t raw_lo =
          static_cast<uint64_t>(raw.x) | (static_cast<uint64_t>(raw.y) << 32);
      const uint64_t raw_hi =
          static_cast<uint64_t>(raw.z) | (static_cast<uint64_t>(raw.w) << 32);
      if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
        if (row_scales != nullptr) {
          const float sc = row_scales[row];
          shared_vec[shared_offset] =
              flash_v100::int8_vector_to_half8_scaled_f32(raw_lo, sc);
          shared_vec[shared_offset + 1] =
              flash_v100::int8_vector_to_half8_scaled_f32(raw_hi, sc);
        } else {
          shared_vec[shared_offset] =
              flash_v100::int8_vector_to_half8_unscaled(raw_lo);
          shared_vec[shared_offset + 1] =
              flash_v100::int8_vector_to_half8_unscaled(raw_hi);
        }
      } else {
        shared_vec[shared_offset] =
            KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3
                ? (E4M3_SHARED_LUT
                       ? fp8_e4m3fn_vector_to_half8_lut(raw_lo, e4m3_lut)
                       : fp8_e4m3fn_vector_to_half8_fast(raw_lo))
                : fp8_e5m2_vector_to_half8(raw_lo);
        shared_vec[shared_offset + 1] =
            KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3
                ? (E4M3_SHARED_LUT
                       ? fp8_e4m3fn_vector_to_half8_lut(raw_hi, e4m3_lut)
                       : fp8_e4m3fn_vector_to_half8_fast(raw_hi))
                : fp8_e5m2_vector_to_half8(raw_hi);
      }
    }
  } else {
    const int copy_count = valid_kv_tile_rows * panel_d_stride_uint4;
    for (int copy_idx = copy_thread_idx; copy_idx < copy_count;
         copy_idx += NUM_THREADS) {
      const int row = copy_idx / panel_d_stride_uint4;
      const int vec_col = copy_idx % panel_d_stride_uint4;
      shared_vec[row * kv_smem_stride_uint4 + vec_col] =
          load_xqa_tc_kv_vector<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT, KV_DTYPE,
                                E4M3_SHARED_LUT>(
              kv_cache, page_ids, copy_idx, panel_d_stride_uint4,
              tile_page_offset, kv_tile_start, block_size, kv_head_idx,
              block_stride, token_stride, head_stride, panel_offset, e4m3_lut,
              row_scales);
    }
  }
}

template <int BLOCK_SIZE, bool CONTIGUOUS_HKV1_LAYOUT, int NUM_THREADS,
          int KV_DTYPE = flash_v100::KV_CACHE_DTYPE_FP16,
          bool E4M3_SHARED_LUT = false>
__device__ __forceinline__ void load_xqa_tc_kv_panel_and_zero(
    __half* __restrict__ shared_kv, const void* __restrict__ kv_cache,
    const int* __restrict__ page_ids, const int valid_kv_tile_rows,
    const int panel_d_stride_uint4, const int kv_smem_stride_uint4,
    const int tile_page_offset, const int kv_tile_start, const int block_size,
    const int kv_head_idx, const int64_t block_stride,
    const int64_t token_stride, const int64_t head_stride,
    const int panel_offset, const int copy_thread_idx,
    const uint16_t* __restrict__ e4m3_lut = nullptr) {
  const int copy_count = valid_kv_tile_rows * panel_d_stride_uint4;
  uint4* shared_vec = reinterpret_cast<uint4*>(shared_kv);
  constexpr int kLoadStages = 4;
  for (int copy_base = copy_thread_idx; copy_base < copy_count;
       copy_base += NUM_THREADS * kLoadStages) {
    uint4 staged[kLoadStages];
#pragma unroll
    for (int stage = 0; stage < kLoadStages; ++stage) {
      const int copy_idx = copy_base + stage * NUM_THREADS;
      if (copy_idx < copy_count) {
        staged[stage] =
            load_xqa_tc_kv_vector<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT, KV_DTYPE,
                                  E4M3_SHARED_LUT>(
                kv_cache, page_ids, copy_idx, panel_d_stride_uint4,
                tile_page_offset, kv_tile_start, block_size, kv_head_idx,
                block_stride, token_stride, head_stride, panel_offset,
                e4m3_lut);
      }
    }
#pragma unroll
    for (int stage = 0; stage < kLoadStages; ++stage) {
      const int copy_idx = copy_base + stage * NUM_THREADS;
      if (copy_idx < copy_count) {
        const int row = copy_idx / panel_d_stride_uint4;
        const int vec_col = copy_idx % panel_d_stride_uint4;
        shared_vec[row * kv_smem_stride_uint4 + vec_col] = staged[stage];
      }
    }
  }
  for (int copy_idx = copy_thread_idx + copy_count;
       copy_idx < kXQATCBlockN * panel_d_stride_uint4;
       copy_idx += NUM_THREADS) {
    const int row = copy_idx / panel_d_stride_uint4;
    const int vec_col = copy_idx % panel_d_stride_uint4;
    shared_vec[row * kv_smem_stride_uint4 + vec_col] = make_uint4(0, 0, 0, 0);
  }
}

// Keep compressed K/V panels in registers across matrix operations.
// Conversion happens at the original shared-memory handoff.
template <int BLOCK_SIZE, bool CONTIGUOUS_HKV1_LAYOUT>
__device__ __forceinline__ uint4 prefetch_kv_pair(
    const void* __restrict__ kv_cache, const int* __restrict__ page_ids,
    int pair_idx, int pair_stride, int tile_page_offset, int block_size,
    int64_t block_stride, int64_t token_stride) {
  const int row = pair_idx / pair_stride;
  const int vec_pair = pair_idx % pair_stride;
  const int token_offset = tile_page_offset + row;
  const int page_size = BLOCK_SIZE > 0 ? BLOCK_SIZE : block_size;
  const int logical_block = token_offset / page_size;
  const int block_offset = token_offset - logical_block * page_size;
  const int physical_block = page_ids[logical_block];
  int64_t physical_offset;
  if constexpr (CONTIGUOUS_HKV1_LAYOUT) {
    constexpr int64_t kHeadDim = 256;
    constexpr int64_t kPhysicalBlockStride =
        BLOCK_SIZE == 16 ? 16 * kHeadDim : 2 * BLOCK_SIZE * kHeadDim;
    physical_offset =
        static_cast<int64_t>(physical_block) * kPhysicalBlockStride +
        static_cast<int64_t>(block_offset) * kHeadDim;
  } else {
    physical_offset = static_cast<int64_t>(physical_block) * block_stride +
                      static_cast<int64_t>(block_offset) * token_stride;
  }
  const uint4* address = reinterpret_cast<const uint4*>(kv_cache) +
                         physical_offset / 16 + vec_pair;
  uint4 raw;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
               : "l"(address));
  return raw;
}

template <int D>
__device__ __forceinline__ float dot_qk_half2(const __half* __restrict__ q_ptr,
                                              const __half* __restrict__ k_ptr,
                                              const int lane) {
  static_assert(D % 2 == 0, "Head dim must be even for half2 dot");
  const __half2* q_ptr2 = reinterpret_cast<const __half2*>(q_ptr);
  const __half2* k_ptr2 = reinterpret_cast<const __half2*>(k_ptr);

  float acc = 0.f;
#pragma unroll
  for (int i = lane; i < D / 2; i += kWarpSize) {
    const float2 qv = __half22float2(q_ptr2[i]);
    const float2 kv = __half22float2(k_ptr2[i]);
    acc = fmaf(qv.x, kv.x, acc);
    acc = fmaf(qv.y, kv.y, acc);
  }
  return warp_reduce_sum(acc);
}

template <int D, int KV_DTYPE>
__device__ __forceinline__ float dot_qk_cache(const __half* __restrict__ q_ptr,
                                              const void* __restrict__ k_cache,
                                              const int64_t k_index_base,
                                              const int lane) {
  if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16) {
    const __half* k_ptr =
        reinterpret_cast<const __half*>(k_cache) + k_index_base;
    return dot_qk_half2<D>(q_ptr, k_ptr, lane);
  } else if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E5M2) {
    static_assert(D % 2 == 0, "Head dim must be even for e5m2 half2 dot");
    const __half2* q_ptr2 = reinterpret_cast<const __half2*>(q_ptr);
    float acc = 0.f;
#pragma unroll
    for (int i = lane; i < D / 2; i += kWarpSize) {
      const float2 qv = __half22float2(q_ptr2[i]);
      const __half2 k_h2 = flash_v100::load_fp8_e5m2_half2_unscaled(
          k_cache, k_index_base + static_cast<int64_t>(i) * 2);
      const float2 kv = __half22float2(k_h2);
      acc = fmaf(qv.x, kv.x, acc);
      acc = fmaf(qv.y, kv.y, acc);
    }
    return warp_reduce_sum(acc);
  } else {
    float acc = 0.f;
#pragma unroll
    for (int d = lane; d < D; d += kWarpSize) {
      const float qv = __half2float(q_ptr[d]);
      const float kv = flash_v100::load_kv_cache_float_unscaled<KV_DTYPE>(
          k_cache, k_index_base + d);
      acc = fmaf(qv, kv, acc);
    }
    return warp_reduce_sum(acc);
  }
}

template <int D, int PARTITION_SIZE, int KV_DTYPE,
          int SEQ_LEN_ROUTE = kXQARouteAllSeqLens, bool ANCHORED_SWA = false,
          typename PARTIAL_T = __half>
__global__ void flash_attention_decode_partition_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, PARTIAL_T* __restrict__ tmp_out,
    float* __restrict__ max_logits, float* __restrict__ exp_sums,
    const int* __restrict__ block_table, const int* __restrict__ seq_lens,
    const int* __restrict__ active_num_partitions, const int batch_size,
    const int max_num_blocks, const int max_num_partitions,
    const int num_heads_q, const int num_heads_kv, const int block_size,
    const int64_t q_stride0, const int64_t q_stride1,
    const int64_t tmp_out_stride0, const int64_t tmp_out_stride1,
    const int64_t tmp_out_stride2, const int64_t stats_stride0,
    const int64_t stats_stride1, const int64_t k_block_stride,
    const int64_t k_token_stride, const int64_t k_head_stride,
    const int64_t v_block_stride, const int64_t v_token_stride,
    const int64_t v_head_stride, const float softmax_scale, const float k_scale,
    const float v_scale, const int window_size_left,
    const int window_size_right, const int route_seq_len_begin,
    const int route_seq_len_end, const int route_seq_len_final,
    const int* __restrict__ anchor_lens, const int anchored_window) {
  // The anchored decode-window mask variant is only generated for the fp16-KV
  // configuration; every other instantiation keeps its original code path.
  static_assert(!ANCHORED_SWA || KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16,
                "ANCHORED_SWA requires an fp16 KV cache");
  const int batch_idx = blockIdx.x;
  const int head_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;

  if (batch_idx >= batch_size || head_idx >= num_heads_q ||
      partition_idx >= max_num_partitions) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  if (!xqa_seq_len_route_active<SEQ_LEN_ROUTE>(seq_len, route_seq_len_begin,
                                               route_seq_len_end,
                                               route_seq_len_final)) {
    return;
  }
  const int start_token_idx = partition_idx * PARTITION_SIZE;
  if (seq_len <= 0 || start_token_idx >= seq_len) {
    return;
  }
  const int runtime_num_partitions = active_num_partitions[0];
  const int seq_num_partitions =
      (seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE;
  const int effective_num_partitions =
      min(max_num_partitions, max(runtime_num_partitions, seq_num_partitions));
  if (partition_idx >= effective_num_partitions) {
    return;
  }

  const int query_pos = seq_len - 1;
  const int min_token_idx =
      window_size_left >= 0 ? max(0, query_pos - window_size_left) : 0;
  const int max_token_idx =
      window_size_right >= 0 ? min(seq_len - 1, query_pos + window_size_right)
                             : seq_len - 1;
  const int part_start = max(start_token_idx, min_token_idx);
  const int part_end = min(start_token_idx + PARTITION_SIZE, max_token_idx + 1);

  // Anchored decode window: keys below the per-request prompt length stay
  // globally visible; later (generated) keys must fall inside the sliding
  // window over generated positions. Keys inside [gap_lo, gap_hi) are masked.
  int gap_lo = seq_len;
  int gap_hi = seq_len;
  if constexpr (ANCHORED_SWA) {
    const int anchor_len = anchor_lens[batch_idx];
    gap_lo = anchor_len;
    gap_hi = max(anchor_len, query_pos - anchored_window + 1);
  }
  const int q_per_kv = num_heads_q / num_heads_kv;
  const int kv_head_idx = head_idx / q_per_kv;
  const int lane = threadIdx.x % kWarpSize;
  const int warp_idx = threadIdx.x / kWarpSize;
  const float score_scale = KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16
                                ? softmax_scale
                                : softmax_scale * k_scale;

  const int64_t tmp_out_base =
      static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
      static_cast<int64_t>(head_idx) * tmp_out_stride1 +
      static_cast<int64_t>(partition_idx) * tmp_out_stride2;
  if (part_start >= part_end) {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      tmp_out[tmp_out_base + d] = __float2half(0.f);
    }
    if (threadIdx.x == 0) {
      const int64_t stats_index =
          static_cast<int64_t>(batch_idx) * stats_stride0 +
          static_cast<int64_t>(head_idx) * stats_stride1 + partition_idx;
      max_logits[stats_index] = -1.0e20f;
      exp_sums[stats_index] = 0.f;
    }
    return;
  }

  const int part_tokens = part_end - part_start;

  __shared__ __half q_shared[D];
  __shared__ float scores_shared[PARTITION_SIZE];
  __shared__ int block_idx_shared[PARTITION_SIZE];
  __shared__ int block_offset_shared[PARTITION_SIZE];

  const __half* q_ptr = q + static_cast<int64_t>(batch_idx) * q_stride0 +
                        static_cast<int64_t>(head_idx) * q_stride1;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    q_shared[d] = q_ptr[d];
  }
  for (int i = threadIdx.x; i < part_tokens; i += blockDim.x) {
    const int token_idx = part_start + i;
    const int logical_block = token_idx / block_size;
    block_idx_shared[i] =
        block_table[batch_idx * max_num_blocks + logical_block];
    block_offset_shared[i] = token_idx - logical_block * block_size;
  }
  __syncthreads();

  float local_max = -1.0e20f;
  for (int token_local = warp_idx; token_local < part_tokens;
       token_local += kWarpsPerBlock) {
    const int physical_block = block_idx_shared[token_local];
    const int block_offset = block_offset_shared[token_local];
    const int64_t k_index =
        static_cast<int64_t>(physical_block) * k_block_stride +
        static_cast<int64_t>(block_offset) * k_token_stride +
        static_cast<int64_t>(kv_head_idx) * k_head_stride;

    float score = dot_qk_cache<D, KV_DTYPE>(q_shared, k_cache, k_index, lane);
    if (lane == 0) {
      if constexpr (ANCHORED_SWA) {
        const int token_idx = part_start + token_local;
        if (token_idx >= gap_lo && token_idx < gap_hi) {
          // Masked gap key: never contributes (nulled gap blocks included).
          scores_shared[token_local] = -1.0e30f;
        } else {
          score *= score_scale;
          scores_shared[token_local] = score;
          local_max = fmaxf(local_max, score);
        }
      } else {
        score *= score_scale;
        scores_shared[token_local] = score;
        local_max = fmaxf(local_max, score);
      }
    }
  }

  const float part_max = block_reduce_max<kWarpsPerBlock>(local_max);

  float local_sum = 0.f;
  for (int i = threadIdx.x; i < part_tokens; i += blockDim.x) {
    if constexpr (ANCHORED_SWA) {
      const int token_idx = part_start + i;
      if (token_idx >= gap_lo && token_idx < gap_hi) {
        // Exact zero weight for masked keys (no reliance on expf underflow).
        scores_shared[i] = 0.f;
        continue;
      }
    }
    const float p = __expf(scores_shared[i] - part_max);
    scores_shared[i] = p;
    local_sum += p;
  }
  const float part_sum = block_reduce_sum<kWarpsPerBlock>(local_sum);
  const float inv_part_sum = part_sum > 0.f ? 1.f / part_sum : 0.f;
  __syncthreads();

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int i = 0; i < part_tokens; ++i) {
      const int physical_block = block_idx_shared[i];
      const int block_offset = block_offset_shared[i];
      const int64_t v_index =
          static_cast<int64_t>(physical_block) * v_block_stride +
          static_cast<int64_t>(block_offset) * v_token_stride +
          static_cast<int64_t>(kv_head_idx) * v_head_stride + d;
      const float vv =
          flash_v100::load_kv_cache_float_unscaled<KV_DTYPE>(v_cache, v_index);
      acc = fmaf(scores_shared[i], vv, acc);
    }
    const float out_scale = KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16
                                ? inv_part_sum
                                : inv_part_sum * v_scale;
    if constexpr (std::is_same_v<PARTIAL_T, float>) {
      tmp_out[tmp_out_base + d] = acc * out_scale;
    } else {
      tmp_out[tmp_out_base + d] = __float2half(acc * out_scale);
    }
  }

  if (threadIdx.x == 0) {
    const int64_t stats_index =
        static_cast<int64_t>(batch_idx) * stats_stride0 +
        static_cast<int64_t>(head_idx) * stats_stride1 + partition_idx;
    max_logits[stats_index] = part_max;
    exp_sums[stats_index] = part_sum;
  }
}

template <int PARTITION_SIZE, int GROUP_SIZE, bool PADDED_SMEM, int NUM_THREADS,
          int MIN_BLOCKS_PER_SM, int BLOCK_SIZE, bool CONTIGUOUS_HKV1_LAYOUT,
          bool ALIGNED_PADDED_SMEM, int KV_DTYPE,
          int SEQ_LEN_ROUTE = kXQARouteAllSeqLens, bool QK_SW_PIPELINE = false,
          bool PARTITION_PAGE_IDS = false, bool FP8_PAIR_LOAD = false,
          bool E4M3_SHARED_LUT = false>
__global__ void __launch_bounds__(NUM_THREADS, MIN_BLOCKS_PER_SM)
    flash_attention_decode_xqa_tc_partition_kernel_256_wide(
        const __half* __restrict__ q, const void* __restrict__ k_cache,
        const void* __restrict__ v_cache, __half* __restrict__ tmp_out,
        float* __restrict__ max_logits, float* __restrict__ exp_sums,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int* __restrict__ active_num_partitions, const int batch_size,
        const int max_num_blocks, const int max_num_partitions,
        const int num_heads_q, const int num_heads_kv, const int block_size,
        const int64_t q_stride0, const int64_t q_stride1,
        const int64_t tmp_out_stride0, const int64_t tmp_out_stride1,
        const int64_t tmp_out_stride2, const int64_t stats_stride0,
        const int64_t stats_stride1, const int64_t k_block_stride,
        const int64_t k_token_stride, const int64_t k_head_stride,
        const int64_t v_block_stride, const int64_t v_token_stride,
        const int64_t v_head_stride, const float softmax_scale,
        const float k_scale, const float v_scale, const int route_seq_len_begin,
        const int route_seq_len_end, const int route_seq_len_final) {
  constexpr int D = 256;
  constexpr int WMMA_M = 8;
  constexpr int WMMA_N = 32;
  constexpr int WMMA_K = 16;
  constexpr int kPVPanelDim = kXQATCStride;
  constexpr int kNumPVPanels = D / kPVPanelDim;
  constexpr int kQKPanelDim =
      QK_SW_PIPELINE ? kXQATCQKPipelinePanelDim : kXQATCStride;
  constexpr int kNumQKPanels = D / kQKPanelDim;
  using SmemLayout = std::conditional_t<
      QK_SW_PIPELINE,
      XQATCQKPipelineSmem256WideLayout<PADDED_SMEM, ALIGNED_PADDED_SMEM>,
      XQATCSmem256WideLayout<PADDED_SMEM, ALIGNED_PADDED_SMEM>>;
  // Keep softmax P in fp32 through PV for fp16 KV, avoiding a half round-trip.
  // Preserve the half-P path for fp8_e5m2 so quantized-cache behavior remains
  // bit-exact. This branch is resolved entirely at compile time.
  constexpr bool kKeepPfp32 = (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16);
  constexpr int q_global_stride_uint4 = D / 8;
  constexpr int q_smem_stride_uint4 = SmemLayout::kQStride / 8;
  constexpr int kv_smem_stride_uint4 = SmemLayout::kKVStride / 8;
  constexpr int pv_panel_d_stride_uint4 = kPVPanelDim / 8;
  constexpr int qk_smem_stride_uint4 =
      QK_SW_PIPELINE ? SmemLayout::kQKStride / 8 : kv_smem_stride_uint4;
  constexpr int qk_panel_d_stride_uint4 = kQKPanelDim / 8;
  constexpr int kAccumsPerThread = D / kWarpSize;
  constexpr bool kPVHalf2 = CONTIGUOUS_HKV1_LAYOUT &&
                            (BLOCK_SIZE == 800 || BLOCK_SIZE == 1568) &&
                            KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3;
  static_assert(GROUP_SIZE == 4 || GROUP_SIZE == 6 || GROUP_SIZE == 8,
                "Wide D=256 TC XQA kernel supports q_per_kv in {4, 6, 8}");
  static_assert(NUM_THREADS >= GROUP_SIZE * kWarpSize,
                "Each XQA query head requires one full softmax/PV warp");
  static_assert(
      !QK_SW_PIPELINE || (GROUP_SIZE == 6 && (NUM_THREADS == 6 * kWarpSize ||
                                              NUM_THREADS == 8 * kWarpSize)),
      "The QK software pipeline requires a six- or eight-warp G6 "
      "kernel");
  static_assert(
      !E4M3_SHARED_LUT || KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3,
      "The shared conversion LUT is only valid for E4M3 KV");
  const int batch_idx = blockIdx.x;
  const int kv_head_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;

  if (batch_idx >= batch_size || kv_head_idx >= num_heads_kv ||
      partition_idx >= max_num_partitions) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  if (!xqa_seq_len_route_active<SEQ_LEN_ROUTE>(seq_len, route_seq_len_begin,
                                               route_seq_len_end,
                                               route_seq_len_final)) {
    return;
  }
  int partition_size;
  if constexpr (PARTITION_SIZE == -1) {
    static_assert(SEQ_LEN_ROUTE == kXQARouteWaveLongSeqLens,
                  "Runtime wave partitions require the wave-long route");
    partition_size = seq_len < route_seq_len_end
                         ? 512
                         : (seq_len < route_seq_len_final ? 896 : 1664);
  } else if constexpr (PARTITION_SIZE == 0) {
    const int partition_size_begin =
        route_seq_len_end > 0 ? route_seq_len_end : route_seq_len_begin;
    partition_size = seq_len < partition_size_begin ? 64 : 256;
  } else {
    partition_size = PARTITION_SIZE;
  }
  const int start_token_idx = partition_idx * partition_size;
  if (seq_len <= 0 || start_token_idx >= seq_len) {
    return;
  }
  const int runtime_num_partitions = active_num_partitions[0];
  const int seq_num_partitions =
      (seq_len + partition_size - 1) / partition_size;
  const int effective_num_partitions =
      min(max_num_partitions, max(runtime_num_partitions, seq_num_partitions));
  if (partition_idx >= effective_num_partitions) {
    return;
  }

  const int q_head_base = kv_head_idx * GROUP_SIZE;
  if (q_head_base + GROUP_SIZE > num_heads_q) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;
  const int part_tokens = min(partition_size, seq_len - start_token_idx);
  const int num_k_tiles = (part_tokens + kXQATCBlockN - 1) / kXQATCBlockN;
  const int* block_table_seq = block_table + batch_idx * max_num_blocks;

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<SmemLayout*>(smem_raw);
  uint16_t* e4m3_lut = nullptr;
  if constexpr (E4M3_SHARED_LUT) {
    e4m3_lut = reinterpret_cast<uint16_t*>(smem_raw + sizeof(SmemLayout));
    for (int raw = tid; raw < 256; raw += NUM_THREADS) {
      e4m3_lut[raw] = fp8_e4m3fn_to_half_bits(static_cast<uint8_t>(raw));
    }
  }
  __half* sQ = smem.q;
  __half* sK = smem.k_buffer(0);
  __half* sV = smem.v_buffer();
  float* sS = smem.reuse_sp.s;
  __half* sP = smem.reuse_sp.p;
  float row_max_reg = kXQANegInf;
  float row_sum_reg = 0.f;
  float out_acc[kAccumsPerThread];
#pragma unroll
  for (int i = 0; i < kAccumsPerThread; ++i) {
    out_acc[i] = 0.f;
  }

  const uint4* q_vec = reinterpret_cast<const uint4*>(q);
  uint4* sQ_vec = reinterpret_cast<uint4*>(sQ);
  for (int idx = tid; idx < GROUP_SIZE * q_global_stride_uint4;
       idx += NUM_THREADS) {
    const int row = idx / q_global_stride_uint4;
    const int vec_col = idx % q_global_stride_uint4;
    const int64_t q_offset =
        static_cast<int64_t>(batch_idx) * q_stride0 +
        static_cast<int64_t>(q_head_base + row) * q_stride1;
    sQ_vec[row * q_smem_stride_uint4 + vec_col] =
        __ldg(&q_vec[q_offset / 8 + vec_col]);
  }
  for (int idx = tid;
       idx < (kXQATC256WideBlockM - GROUP_SIZE) * q_global_stride_uint4;
       idx += NUM_THREADS) {
    const int row = GROUP_SIZE + idx / q_global_stride_uint4;
    const int vec_col = idx % q_global_stride_uint4;
    sQ_vec[row * q_smem_stride_uint4 + vec_col] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  int partition_start_page = 0;
  int partition_page_offset = 0;
  if constexpr (PARTITION_PAGE_IDS) {
    int partition_page_count;
    if constexpr (BLOCK_SIZE == 800) {
      partition_start_page = start_token_idx / 800;
      partition_page_offset = start_token_idx - partition_start_page * 800;
      partition_page_count = 1 + (partition_page_offset + part_tokens > 800);
    } else {
      partition_start_page = start_token_idx / block_size;
      partition_page_offset =
          start_token_idx - partition_start_page * block_size;
      partition_page_count =
          (partition_page_offset + part_tokens + block_size - 1) / block_size;
    }
    for (int idx = tid; idx < partition_page_count; idx += NUM_THREADS) {
      smem.page_ids[idx] = __ldg(&block_table_seq[partition_start_page + idx]);
    }
    __syncthreads();
  }

  for (int block_n = 0; block_n < num_k_tiles; ++block_n) {
    const int tile_token_start = start_token_idx + block_n * kXQATCBlockN;
    const int valid_k_rows =
        min(kXQATCBlockN, part_tokens - block_n * kXQATCBlockN);
    int start_page = partition_start_page;
    int tile_page_offset;
    int page_count = 0;
    if constexpr (PARTITION_PAGE_IDS) {
      tile_page_offset = partition_page_offset + block_n * kXQATCBlockN;
    } else if constexpr (BLOCK_SIZE == 16) {
      start_page = tile_token_start >> 4;
      tile_page_offset = tile_token_start & 15;
      page_count = (tile_page_offset + valid_k_rows + 15) >> 4;
    } else if constexpr (BLOCK_SIZE == 784) {
      start_page = tile_token_start / 784;
      tile_page_offset = tile_token_start - start_page * 784;
      page_count = (tile_page_offset + valid_k_rows + 783) / 784;
    } else if constexpr (BLOCK_SIZE == 800) {
      start_page = tile_token_start / 800;
      tile_page_offset = tile_token_start - start_page * 800;
      page_count = 1 + (tile_page_offset + valid_k_rows > 800);
    } else if constexpr (BLOCK_SIZE == 1568) {
      start_page = tile_token_start / 1568;
      tile_page_offset = tile_token_start - start_page * 1568;
      page_count = (tile_page_offset + valid_k_rows + 1567) / 1568;
    } else {
      start_page = tile_token_start / block_size;
      tile_page_offset = tile_token_start - start_page * block_size;
      page_count =
          (tile_page_offset + valid_k_rows + block_size - 1) / block_size;
    }

    if constexpr (!PARTITION_PAGE_IDS) {
      for (int idx = tid; idx < page_count; idx += NUM_THREADS) {
        smem.page_ids[idx] = __ldg(&block_table_seq[start_page + idx]);
      }
      __syncthreads();
    }

    for (int kv_tile_start = 0; kv_tile_start < valid_k_rows;
         kv_tile_start += kXQATCBlockN) {
      const int valid_kv_tile_rows =
          min(kXQATCBlockN, valid_k_rows - kv_tile_start);
      // The QK fragments die before softmax/PV. This permits the compiler to
      // reuse their registers for the memory-latency-sensitive PV phase.
      volta::fragment<volta::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                      volta::row_major>
          qk_a_frag;
      volta::fragment<volta::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                      volta::col_major>
          qk_b_frag;
      volta::fragment<volta::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
          qk_acc_frag;
      if (warp_id < (kXQATCBlockN / WMMA_N)) {
        volta::fill_fragment(qk_acc_frag, 0.0f);
      }

      if constexpr (QK_SW_PIPELINE) {
        constexpr int kConsumerWarps = kXQATCBlockN / WMMA_N;
        constexpr int kProducerThreads =
            NUM_THREADS - kConsumerWarps * kWarpSize;
        const int producer_tid = tid - kConsumerWarps * kWarpSize;
        if (producer_tid >= 0) {
          load_xqa_tc_kv_panel_and_zero<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                                        kProducerThreads, KV_DTYPE,
                                        E4M3_SHARED_LUT>(
              smem.k_buffer(0), k_cache, smem.page_ids, valid_kv_tile_rows,
              qk_panel_d_stride_uint4, qk_smem_stride_uint4, tile_page_offset,
              kv_tile_start, block_size, kv_head_idx, k_block_stride,
              k_token_stride, k_head_stride, 0, producer_tid, e4m3_lut);
        }
        __syncthreads();

#pragma unroll
        for (int panel_idx = 0; panel_idx < kNumQKPanels; ++panel_idx) {
          const int panel_offset = panel_idx * kQKPanelDim;
          if (producer_tid >= 0 && panel_idx + 1 < kNumQKPanels) {
            load_xqa_tc_kv_panel_and_zero<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                                          kProducerThreads, KV_DTYPE,
                                          E4M3_SHARED_LUT>(
                smem.k_buffer((panel_idx + 1) & 1), k_cache, smem.page_ids,
                valid_kv_tile_rows, qk_panel_d_stride_uint4,
                qk_smem_stride_uint4, tile_page_offset, kv_tile_start,
                block_size, kv_head_idx, k_block_stride, k_token_stride,
                k_head_stride, panel_offset + kQKPanelDim, producer_tid,
                e4m3_lut);
          }
          if (warp_id < kConsumerWarps) {
            const int tile_n = warp_id * WMMA_N;
            const __half* sK_panel = smem.k_buffer(panel_idx & 1);
#pragma unroll
            for (int k_tile = 0; k_tile < (kQKPanelDim / WMMA_K); ++k_tile) {
              const int k_offset = k_tile * WMMA_K;
              volta::load_matrix_sync(qk_a_frag, sQ + panel_offset + k_offset,
                                      SmemLayout::kQStride);
              volta::load_matrix_sync(
                  qk_b_frag,
                  sK_panel + tile_n * SmemLayout::kQKStride + k_offset,
                  SmemLayout::kQKStride);
              volta::mma_sync(qk_acc_frag, qk_a_frag, qk_b_frag, qk_acc_frag);
            }
          }
          __syncthreads();
        }
      } else {
#pragma unroll
        for (int panel_idx = 0; panel_idx < kNumQKPanels; ++panel_idx) {
          const int panel_offset = panel_idx * kQKPanelDim;
          load_xqa_tc_kv_panel<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT, NUM_THREADS,
                               KV_DTYPE, FP8_PAIR_LOAD, E4M3_SHARED_LUT>(
              sK, k_cache, smem.page_ids, valid_kv_tile_rows,
              qk_panel_d_stride_uint4, qk_smem_stride_uint4, tile_page_offset,
              kv_tile_start, block_size, kv_head_idx, k_block_stride,
              k_token_stride, k_head_stride, panel_offset, threadIdx.x,
              e4m3_lut);
          for (int idx = tid + valid_kv_tile_rows * qk_panel_d_stride_uint4;
               idx < kXQATCBlockN * qk_panel_d_stride_uint4;
               idx += NUM_THREADS) {
            const int row = idx / qk_panel_d_stride_uint4;
            const int vec_col = idx % qk_panel_d_stride_uint4;
            reinterpret_cast<uint4*>(sK)[row * qk_smem_stride_uint4 + vec_col] =
                make_uint4(0, 0, 0, 0);
          }
          __syncthreads();

          if (warp_id < (kXQATCBlockN / WMMA_N)) {
            const int tile_n = warp_id * WMMA_N;
#pragma unroll
            for (int k_tile = 0; k_tile < (kQKPanelDim / WMMA_K); ++k_tile) {
              const int k_offset = k_tile * WMMA_K;
              volta::load_matrix_sync(qk_a_frag, sQ + panel_offset + k_offset,
                                      SmemLayout::kQStride);
              volta::load_matrix_sync(
                  qk_b_frag, sK + tile_n * SmemLayout::kQKStride + k_offset,
                  SmemLayout::kQKStride);
              volta::mma_sync(qk_acc_frag, qk_a_frag, qk_b_frag, qk_acc_frag);
            }
          }
          __syncthreads();
        }
      }

      if (warp_id < (kXQATCBlockN / WMMA_N)) {
#pragma unroll
        for (int i = 0; i < qk_acc_frag.num_elements; ++i) {
          qk_acc_frag.x[i] *= KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16
                                  ? softmax_scale
                                  : softmax_scale * k_scale;
        }
        volta::store_matrix_sync(sS + kv_tile_start + warp_id * WMMA_N,
                                 qk_acc_frag, kXQATCBlockN,
                                 volta::mem_row_major);
      }
      __syncthreads();
    }

    if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
      const int row = tid / kXQATC256WideThreadsPerRow;
      const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
      const unsigned mask = 0xffffffffu;
      float* sS_row_f = sS + row * kXQATCBlockN;
      __half* sP_row_h = sP + row * kXQATCBlockN;
      float* sP_row_f = sS + row * kXQATCBlockN;
      const int vec_cols = valid_k_rows >> 2;
      const int tail_start = vec_cols << 2;
      const int vec_col = thread_in_row;

      float thread_max = kXQANegInf;
      __half2 packed_exp0 = __float22half2_rn(make_float2(0.f, 0.f));
      __half2 packed_exp1 = __float22half2_rn(make_float2(0.f, 0.f));
      if (vec_col < vec_cols) {
        const float4 v4 = reinterpret_cast<float4*>(sS_row_f)[vec_col];
        thread_max =
            fmaxf(thread_max, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
      }
#pragma unroll
      for (int c = tail_start + thread_in_row; c < valid_k_rows;
           c += kXQATC256WideThreadsPerRow) {
        thread_max = fmaxf(thread_max, sS_row_f[c]);
      }
#pragma unroll
      for (int o = kXQATC256WideThreadsPerRow / 2; o > 0; o >>= 1) {
        thread_max =
            fmaxf(thread_max, __shfl_down_sync(mask, thread_max, o, kWarpSize));
      }

      const float row_max = __shfl_sync(mask, thread_max, 0, kWarpSize);
      const float old_max = __shfl_sync(mask, row_max_reg, 0, kWarpSize);
      const float new_max = fmaxf(old_max, row_max);
      const float exp_diff = __expf(old_max - new_max);

      float thread_sum = 0.f;
      if (vec_col < vec_cols) {
        const float4 v4 = reinterpret_cast<float4*>(sS_row_f)[vec_col];
        const float e0 = __expf(fmaxf(v4.x - new_max, -80.0f));
        const float e1 = __expf(fmaxf(v4.y - new_max, -80.0f));
        const float e2 = __expf(fmaxf(v4.z - new_max, -80.0f));
        const float e3 = __expf(fmaxf(v4.w - new_max, -80.0f));
        thread_sum += (e0 + e1) + (e2 + e3);
        if constexpr (kKeepPfp32) {
          reinterpret_cast<float4*>(sP_row_f)[vec_col] =
              make_float4(e0, e1, e2, e3);
        } else {
          packed_exp0 = __float22half2_rn(make_float2(e0, e1));
          packed_exp1 = __float22half2_rn(make_float2(e2, e3));
        }
      }

#pragma unroll
      for (int c = tail_start + thread_in_row; c < kXQATCBlockN;
           c += kXQATC256WideThreadsPerRow) {
        const float v = (c < valid_k_rows) ? sS_row_f[c] : kXQANegInf;
        const float e = __expf(fmaxf(v - new_max, -80.0f));
        thread_sum += (c < valid_k_rows) ? e : 0.0f;
        if constexpr (kKeepPfp32) {
          sP_row_f[c] = (c < valid_k_rows) ? e : 0.0f;
        } else {
          sP_row_h[c] =
              (c < valid_k_rows) ? __float2half_rn(e) : __float2half(0.f);
        }
      }

#pragma unroll
      for (int o = kXQATC256WideThreadsPerRow / 2; o > 0; o >>= 1) {
        thread_sum += __shfl_down_sync(mask, thread_sum, o, kWarpSize);
      }

      const float row_sum = __shfl_sync(mask, thread_sum, 0, kWarpSize);
      const float old_sum = __shfl_sync(mask, row_sum_reg, 0, kWarpSize);

      if (thread_in_row == 0) {
        row_sum_reg = exp_diff * old_sum + row_sum;
        row_max_reg = new_max;
      }
      if constexpr (!kKeepPfp32) {
        __half2* sP_half2 = reinterpret_cast<__half2*>(sP_row_h);
        if (vec_col < vec_cols) {
          const int base_offset = vec_col * 2;
          sP_half2[base_offset] = packed_exp0;
          sP_half2[base_offset + 1] = packed_exp1;
        }
      }

      if (block_n > 0) {
#pragma unroll
        for (int i = 0; i < kAccumsPerThread; ++i) {
          out_acc[i] *= exp_diff;
        }
      }
    }
    __syncthreads();

    for (int panel_idx = 0; panel_idx < kNumPVPanels; ++panel_idx) {
      const int panel_offset = panel_idx * kPVPanelDim;
      for (int kv_tile_start = 0; kv_tile_start < valid_k_rows;
           kv_tile_start += kXQATCBlockN) {
        const int valid_kv_tile_rows =
            min(kXQATCBlockN, valid_k_rows - kv_tile_start);
        load_xqa_tc_kv_panel<BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT, NUM_THREADS,
                             KV_DTYPE, FP8_PAIR_LOAD, E4M3_SHARED_LUT>(
            sV, v_cache, smem.page_ids, valid_kv_tile_rows,
            pv_panel_d_stride_uint4, kv_smem_stride_uint4, tile_page_offset,
            kv_tile_start, block_size, kv_head_idx, v_block_stride,
            v_token_stride, v_head_stride, panel_offset, threadIdx.x, e4m3_lut);
        for (int idx = tid + valid_kv_tile_rows * pv_panel_d_stride_uint4;
             idx < kXQATCBlockN * pv_panel_d_stride_uint4; idx += NUM_THREADS) {
          const int row = idx / pv_panel_d_stride_uint4;
          const int vec_col = idx % pv_panel_d_stride_uint4;
          reinterpret_cast<uint4*>(sV)[row * kv_smem_stride_uint4 + vec_col] =
              make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
          const int row = tid / kXQATC256WideThreadsPerRow;
          const __half* sP_row = sP + row * kXQATCBlockN + kv_tile_start;
          const float* sP_row_f = sS + row * kXQATCBlockN + kv_tile_start;
#pragma unroll
          for (int token = 0; token < kXQATCBlockN; ++token) {
            if (token >= valid_kv_tile_rows) {
              break;
            }
            float prob;
            if constexpr (kKeepPfp32) {
              prob = sP_row_f[token];
            } else {
              prob = __half2float(sP_row[token]);
            }
            const __half* sV_row = sV + token * SmemLayout::kKVStride;
            if constexpr (kPVHalf2) {
#pragma unroll
              for (int d_iter = 0; d_iter < (kPVPanelDim / (2 * kWarpSize));
                   ++d_iter) {
                const int local_d2 = lane_id + d_iter * kWarpSize;
                const float2 value = __half22float2(
                    reinterpret_cast<const __half2*>(sV_row)[local_d2]);
                const int acc_idx =
                    panel_idx * (kPVPanelDim / kWarpSize) + d_iter * 2;
                out_acc[acc_idx] = fmaf(prob, value.x, out_acc[acc_idx]);
                out_acc[acc_idx + 1] =
                    fmaf(prob, value.y, out_acc[acc_idx + 1]);
              }
            } else {
#pragma unroll
              for (int d_iter = 0; d_iter < (kPVPanelDim / kWarpSize);
                   ++d_iter) {
                const int local_d = lane_id + d_iter * kWarpSize;
                const int acc_idx =
                    panel_idx * (kPVPanelDim / kWarpSize) + d_iter;
                out_acc[acc_idx] =
                    fmaf(prob, __half2float(sV_row[local_d]), out_acc[acc_idx]);
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
    const int row = tid / kXQATC256WideThreadsPerRow;
    const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
    if (thread_in_row == 0) {
      smem.row_max[row] = row_max_reg;
      smem.row_sum[row] = row_sum_reg;
    }
  }
  __syncthreads();

  if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
    const int row = tid / kXQATC256WideThreadsPerRow;
    const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
    const int head_idx = q_head_base + row;
    const float row_sum = smem.row_sum[row];
    const float inv_row_sum = row_sum > 0.f ? 1.f / row_sum : 0.f;
    __half* tmp_out_ptr = tmp_out +
                          static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
                          static_cast<int64_t>(head_idx) * tmp_out_stride1 +
                          static_cast<int64_t>(partition_idx) * tmp_out_stride2;
    const float output_scale = KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16
                                   ? inv_row_sum
                                   : inv_row_sum * v_scale;
    if constexpr (kPVHalf2) {
#pragma unroll
      for (int acc_idx = 0; acc_idx < kAccumsPerThread; ++acc_idx) {
        constexpr int kAccumsPerPanel = kPVPanelDim / kWarpSize;
        const int panel_idx = acc_idx / kAccumsPerPanel;
        const int panel_acc_idx = acc_idx % kAccumsPerPanel;
        const int d_iter = panel_acc_idx / 2;
        const int component = panel_acc_idx & 1;
        const int d = panel_idx * kPVPanelDim + d_iter * (2 * kWarpSize) +
                      thread_in_row * 2 + component;
        tmp_out_ptr[d] = __float2half(out_acc[acc_idx] * output_scale);
      }
    } else {
      for (int d = thread_in_row; d < D; d += kXQATC256WideThreadsPerRow) {
        tmp_out_ptr[d] = __float2half(out_acc[d / kWarpSize] * output_scale);
      }
    }
    if (thread_in_row == 0) {
      const int64_t stats_index =
          static_cast<int64_t>(batch_idx) * stats_stride0 +
          static_cast<int64_t>(head_idx) * stats_stride1 + partition_idx;
      max_logits[stats_index] = smem.row_max[row];
      exp_sums[stats_index] = row_sum;
    }
  }
}

// Exact grouped selector-verifier kernel for the admitted TP4 tensor contract.
//
// Independent-row decode scans the same paged KV prefix once for every
// verifier token. This kernel instead assigns one packed GQA group to each of
// eighty context splits. Every CTA handles all six query heads for all eight
// verifier tokens, so K/V is shared across the 48 rows before the exact
// split-softmax states are merged.
//
// The diagnostic two-pass variant intentionally uses:
//   1. QK computes the exact FP32 max/sum for each query row.
//   2. QK is recomputed, then half P x half V is accumulated with Volta WMMA.
// It remains a numerical oracle for the production one-pass register-rescale
// variant, which loads K once and preserves the same online-softmax/PV result.
//
// The verifier shape has one KV head and six query heads. Keep each CTA at 48
// rows for both supported widths: q8 packs six heads in one CTA, while q16
// packs three heads in each of two CTAs. The q16 route halves the number of
// context splits, preserving eighty CTAs and the q8 workspace byte count.
constexpr int kGroupedVerifyQ8MaxQ = 8;
constexpr int kGroupedVerifyQ16MaxQ = 16;
constexpr int kGroupedVerifyMaxSupportedQ = kGroupedVerifyQ16MaxQ;
constexpr int kGroupedVerifyHeads = 6;
constexpr int kGroupedVerifyHeadDim = 256;
constexpr int kGroupedVerifyRows = 48;
constexpr int kGroupedVerifyBlockN = 32;
constexpr int kGroupedVerifyQStride = 264;
constexpr int kGroupedVerifyKVStride = 264;
constexpr int kGroupedVerifyScoreStride = 32;
constexpr int kGroupedVerifyProbStride = 32;
constexpr int kGroupedVerifyPageIdsCapacity = 16;
// One packed head group times eighty context splits maps one 512-thread CTA to
// each of V100's eighty SMs. Short sequences still reduce active_splits using
// kGroupedVerifyMinTokensPerSplit inside the captured graph.
constexpr int kGroupedVerifyQ8Splits = 80;
constexpr int kGroupedVerifyWorkspaceRows =
    kGroupedVerifyQ8MaxQ * kGroupedVerifyQ8Splits;
// A packed CTA replaces two 256-thread head-group CTAs and can occupy only one
// SM. Use 64-token chunks to expose enough short-context parallelism without
// paying one split reduction per N32 tile; longer contexts saturate at the
// unchanged eighty splits. The single-query utility variant keeps the old
// 128-token split contract for its stricter FP32-reference error envelope.
constexpr int kGroupedVerifyMinTokensPerSplit = 64;
constexpr int kGroupedVerifySingleQueryMinTokensPerSplit = 128;
constexpr int kGroupedVerifyShortContextMaxTokens = 128;
constexpr int kGroupedVerifyThreads = 512;
constexpr int kGroupedVerifyWarps = kGroupedVerifyThreads / kWarpSize;
constexpr int kGroupedVerifyQKWarps =
    (kGroupedVerifyRows / 16) * (kGroupedVerifyBlockN / 16);
constexpr int kGroupedVerifyOutputTiles =
    (kGroupedVerifyRows / 16) * (kGroupedVerifyHeadDim / 16);
constexpr int kGroupedVerifyOutputTilesPerWarp =
    kGroupedVerifyOutputTiles / kGroupedVerifyWarps;

template <int MAX_QUERY_TOKENS>
struct GroupedVerifyTraits {
  static_assert(MAX_QUERY_TOKENS == kGroupedVerifyQ8MaxQ ||
                    MAX_QUERY_TOKENS == kGroupedVerifyQ16MaxQ,
                "grouped verifier supports q8 and q16 workspaces only");
  static constexpr int kHeadsPerCta = kGroupedVerifyRows / MAX_QUERY_TOKENS;
  static constexpr int kHeadGroups = kGroupedVerifyHeads / kHeadsPerCta;
  static constexpr int kSplits = kGroupedVerifyWorkspaceRows / MAX_QUERY_TOKENS;
  static_assert(MAX_QUERY_TOKENS * kHeadsPerCta == kGroupedVerifyRows,
                "grouped verifier CTA must retain 48 rows");
  static_assert(kGroupedVerifyHeads % kHeadsPerCta == 0,
                "query heads must divide evenly across grouped CTAs");
  static_assert(kSplits * MAX_QUERY_TOKENS == kGroupedVerifyWorkspaceRows,
                "q8 and q16 workspaces must have equal element counts");
};

template <int ROWS = kGroupedVerifyRows, int Q_STRIDE = kGroupedVerifyQStride>
struct alignas(256) GroupedVerifySmemLayout {
  union {
    struct {
      alignas(16) __half q[ROWS * Q_STRIDE];
      alignas(16) __half kv[kGroupedVerifyBlockN * kGroupedVerifyKVStride];
      alignas(16) float scores[ROWS * kGroupedVerifyScoreStride];
      alignas(16) __half probs[ROWS * kGroupedVerifyProbStride];
    } compute;
    alignas(16) float output[ROWS * kGroupedVerifyHeadDim];
  } storage;
  alignas(16) float row_max[ROWS];
  alignas(16) float row_sum[ROWS];
  alignas(16) float row_scale[ROWS];
  alignas(16) int page_ids[kGroupedVerifyPageIdsCapacity];
  alignas(16) uint32_t sparse_token_masks[kGroupedVerifyBlockN / 4];
};

// E4M3 staging follows the physical tile geometry. Wider QK tiles reuse
// one shared K/V panel after QK consumers finish.
template <int ROWS, int Q_STRIDE>
struct alignas(256) GroupedE4M3SmemLayout {
  // QK geometry follows the packed query/head rows. Online reductions
  // retain their original 32-token boundaries for every physical tile.
  static constexpr int kContextTile = ROWS == 32 ? 64 : 32;
  static constexpr int kKVStride = 272;
  struct DistinctPanels {
    alignas(16) __half keys[kContextTile * kKVStride];
    alignas(16) __half values[kContextTile * kKVStride];
  };
  union ReusedPanel {
    alignas(16) __half keys[kContextTile * kKVStride];
    alignas(16) __half values[kContextTile * kKVStride];
  };
  using Panels =
      std::conditional_t<kContextTile == 64, ReusedPanel, DistinctPanels>;
  union {
    struct {
      alignas(16) __half q[ROWS * Q_STRIDE];
      Panels panels;
      alignas(16) float scores[ROWS * kContextTile];
      alignas(16) __half probs[ROWS * kContextTile];
      alignas(16) __half residual[ROWS * kContextTile];
    } compute;
    alignas(16) float output[ROWS * kGroupedVerifyHeadDim];
  } storage;
  alignas(16) float row_max[ROWS];
  alignas(16) float row_sum[ROWS];
  alignas(16) float row_scale[ROWS];
  alignas(16) int page_ids[kGroupedVerifyPageIdsCapacity];
  alignas(16) uint32_t sparse_token_masks[kContextTile / 4];
};

using GroupedVerifySmem = GroupedVerifySmemLayout<>;

static_assert(sizeof(GroupedVerifySmem) <= 64 * 1024,
              "packed grouped verifier must fit Volta's 64 KiB opt-in budget");
static_assert(kGroupedVerifyOutputTiles % kGroupedVerifyWarps == 0,
              "output tiles must divide evenly across warps");

template <int MAX_QUERY_TOKENS, bool SINGLE_QUERY>
__device__ __forceinline__ int grouped_verify_active_splits(
    const int total_kv) {
  using Traits = GroupedVerifyTraits<MAX_QUERY_TOKENS>;
  constexpr int kMinTokensPerSplit =
      SINGLE_QUERY ? kGroupedVerifySingleQueryMinTokensPerSplit
                   : kGroupedVerifyMinTokensPerSplit;
  const int active_splits =
      min(Traits::kSplits,
          max(1, (total_kv + kMinTokensPerSplit - 1) / kMinTokensPerSplit));
  if constexpr (SINGLE_QUERY) {
    return active_splits;
  }
  return total_kv <= kGroupedVerifyShortContextMaxTokens ? 1 : active_splits;
}

// Device lengths keep the short-context policy valid as a captured graph grows.
__device__ __forceinline__ int fp16_grouped_active_splits(int total_kv,
                                                          int query_len,
                                                          int requests) {
  if (query_len == 8 && requests == 1 && total_kv > 128 && total_kv <= 2048)
    return min(80, (total_kv + 31) / 32);
  return grouped_verify_active_splits<8, false>(total_kv);
}

// Same SM70 matrix-A word map as the validated native prefill layout.
__device__ __forceinline__ int grouped_a_offset(int row, int col, int width) {
  const int local_row = row & 15;
  const int slot =
      (local_row & 3) | ((local_row & 8) >> 1) | ((local_row & 4) << 1);
  return (row / 16) * 16 * width + (col / 16) * 256 + ((col & 15) / 8) * 128 +
         slot * 8 + (col & 7);
}

__device__ __forceinline__ void load_grouped_a_swizzled(
    volta::fragment<volta::matrix_a, 16, 16, 16, half, volta::row_major>& frag,
    const __half* matrix_tile, const int k_offset) {
  const int lane = threadIdx.x & 31;
  const int row = (lane & 3) + ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8;
  const int slot = (row & 3) | ((row & 8) >> 1) | ((row & 4) << 1);
  uint32_t address = static_cast<uint32_t>(
      __cvta_generic_to_shared(matrix_tile + (k_offset / 16) * 256 + slot * 8));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(frag.x[0]), "=r"(frag.x[1]), "=r"(frag.x[2]),
                 "=r"(frag.x[3])
               : "r"(address)
               : "memory");
  address += 128 * sizeof(__half);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(frag.x[4]), "=r"(frag.x[5]), "=r"(frag.x[6]),
                 "=r"(frag.x[7])
               : "r"(address)
               : "memory");
}

// Explicit shared addressing avoids generic 64-bit address arithmetic in the
// Packed-row QK/PV loops retain the WMMA register map and arithmetic.
template <typename Layout>
__device__ __forceinline__ void load_grouped_b_shared(
    volta::fragment<volta::matrix_b, 16, 16, 16, half, Layout>& fragment,
    const __half* pointer, unsigned stride) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
  if constexpr (std::is_same_v<Layout, volta::row_major>) {
    asm volatile(
        "wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(fragment.x[0]), "=r"(fragment.x[1]), "=r"(fragment.x[2]),
          "=r"(fragment.x[3]), "=r"(fragment.x[4]), "=r"(fragment.x[5]),
          "=r"(fragment.x[6]), "=r"(fragment.x[7])
        : "r"(address), "r"(stride)
        : "memory");
  } else {
    static_assert(std::is_same_v<Layout, volta::col_major>);
    asm volatile(
        "wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
        : "=r"(fragment.x[0]), "=r"(fragment.x[1]), "=r"(fragment.x[2]),
          "=r"(fragment.x[3]), "=r"(fragment.x[4]), "=r"(fragment.x[5]),
          "=r"(fragment.x[6]), "=r"(fragment.x[7])
        : "r"(address), "r"(stride)
        : "memory");
  }
}

template <bool COMPENSATE = false, int PACKED_ROWS = 0,
          int CONTEXT_TILE = kGroupedVerifyBlockN,
          int KV_STRIDE = kGroupedVerifyKVStride>
__device__ __forceinline__ void grouped_verify_qk(
    const __half* __restrict__ shared_q, const __half* __restrict__ shared_k,
    float* __restrict__ shared_scores, const float qk_scale,
    const int active_m_tiles) {
  constexpr int kGroupedVerifyBlockN = CONTEXT_TILE;
  constexpr int kGroupedVerifyKVStride = KV_STRIDE;
  constexpr int kGroupedVerifyScoreStride = CONTEXT_TILE;
  constexpr int kGroupedVerifyQKWarps =
      (kGroupedVerifyRows / 16) * (CONTEXT_TILE / 16);
  const int warp_id = threadIdx.x / kWarpSize;
  if (warp_id >= (PACKED_ROWS ? (PACKED_ROWS / 16) * (CONTEXT_TILE / 16)
                              : kGroupedVerifyQKWarps)) {
    return;
  }

  const int m_tile = warp_id / (kGroupedVerifyBlockN / 16);
  if ((active_m_tiles & (1 << m_tile)) == 0) {
    return;
  }
  const int n_tile = warp_id % (kGroupedVerifyBlockN / 16);
  volta::fragment<volta::matrix_a, 16, 16, 16, half, volta::row_major>
      q_fragment;
  volta::fragment<volta::matrix_b, 16, 16, 16, half, volta::col_major>
      k_fragment;
  volta::fragment<volta::accumulator, 16, 16, 16, float> score_fragment;
  volta::fill_fragment(score_fragment, 0.0f);
  float correction[8] = {};

#pragma unroll 2
  for (int k_offset = 0; k_offset < kGroupedVerifyHeadDim; k_offset += 16) {
    if constexpr (PACKED_ROWS > 0) {
      load_grouped_a_swizzled(q_fragment, shared_q + m_tile * 16 * 256,
                              k_offset);
    } else {
      volta::load_matrix_sync(
          q_fragment, shared_q + m_tile * 16 * kGroupedVerifyQStride + k_offset,
          kGroupedVerifyQStride);
    }
    // K is row-major [N, D].  The same bytes represent K^T as a col-major
    // [D, N] matrix, which is the B operand needed by Q @ K^T.
    if constexpr (PACKED_ROWS > 0) {
      load_grouped_b_shared(
          k_fragment,
          shared_k + n_tile * 16 * kGroupedVerifyKVStride + k_offset,
          kGroupedVerifyKVStride);
    } else {
      volta::load_matrix_sync(
          k_fragment,
          shared_k + n_tile * 16 * kGroupedVerifyKVStride + k_offset,
          kGroupedVerifyKVStride);
    }
    if constexpr (COMPENSATE) {
      // E4M3 x FP16 products fit comfortably in FP32, but a D256 Tensor
      // Core accumulation can still lose low bits. Sum short K16 products
      // with compensated FP32 additions; explicit RN operations preserve
      // the correction under the standard fast-math build.
      volta::fragment<volta::accumulator, 16, 16, 16, float> tile_fragment;
      volta::fill_fragment(tile_fragment, 0.0f);
      volta::mma_sync(tile_fragment, q_fragment, k_fragment, tile_fragment);
#pragma unroll
      for (int i = 0; i < score_fragment.num_elements; ++i) {
        const float y = __fsub_rn(tile_fragment.x[i], correction[i]);
        const float sum = __fadd_rn(score_fragment.x[i], y);
        correction[i] = __fsub_rn(__fsub_rn(sum, score_fragment.x[i]), y);
        score_fragment.x[i] = sum;
      }
    } else {
      volta::mma_sync(score_fragment, q_fragment, k_fragment, score_fragment);
    }
  }
#pragma unroll
  for (int i = 0; i < score_fragment.num_elements; ++i) {
    score_fragment.x[i] *= qk_scale;
  }
  volta::store_matrix_sync(
      shared_scores + m_tile * 16 * kGroupedVerifyScoreStride + n_tile * 16,
      score_fragment, kGroupedVerifyScoreStride, volta::mem_row_major);
}

__device__ __forceinline__ void grouped_verify_scale_output_fragment(
    volta::fragment<volta::accumulator, 16, 16, 16, float>& fragment,
    const float* __restrict__ row_scale, const int tile_row_start) {
  const int lane = threadIdx.x & 31;
  const int row = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const float first_scale = row_scale[tile_row_start + row];
  const float second_scale = row_scale[tile_row_start + row + 2];
  fragment.x[0] *= first_scale;
  fragment.x[1] *= first_scale;
  fragment.x[2] *= second_scale;
  fragment.x[3] *= second_scale;
  fragment.x[4] *= first_scale;
  fragment.x[5] *= first_scale;
  fragment.x[6] *= second_scale;
  fragment.x[7] *= second_scale;
}

__device__ __forceinline__ void grouped_verify_add_output_tile(
    volta::fragment<volta::accumulator, 16, 16, 16, float>& output,
    const volta::fragment<volta::accumulator, 16, 16, 16, float>& tile,
    const float* row_scale, const int tile_row_start) {
  const int lane = threadIdx.x & 31;
  const int row = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const float first_scale = row_scale[tile_row_start + row];
  const float second_scale = row_scale[tile_row_start + row + 2];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float scale = (i & 2) ? second_scale : first_scale;
    output.x[i] = fmaf(output.x[i], scale, tile.x[i]);
  }
}

template <bool SPARSE_PAGE4, bool ROW_SEQLENS = false>
__device__ __forceinline__ bool grouped_verify_key_visible(
    const uint32_t* __restrict__ sparse_tile_masks, const int token_idx,
    const int query_len, const int head_idx, const int kv_idx,
    const int valid_k_rows, const int lane_or_col, const int prefix_kv_len,
    const int* row_lengths = nullptr) {
  const bool row_valid = token_idx < query_len &&
                         head_idx < kGroupedVerifyHeads &&
                         lane_or_col < valid_k_rows;
  if (!row_valid) {
    return false;
  }
  if constexpr (SPARSE_PAGE4) {
    const uint32_t token_mask =
        sparse_tile_masks[(kv_idx & (kGroupedVerifyBlockN - 1)) >> 2];
    const int mask_bit = token_idx * 4 + (kv_idx & 3);
    return (token_mask & (1u << mask_bit)) != 0;
  }
  if constexpr (ROW_SEQLENS) {
    return kv_idx < row_lengths[token_idx];
  }
  return kv_idx <= prefix_kv_len + token_idx;
}

template <int MAX_QUERY_TOKENS, bool TWO_PASS, int PAGE_BLOCK_SIZE = 0,
          bool SINGLE_QUERY = false, bool CONTIGUOUS_HKV1_LAYOUT = false,
          bool STAGE_PARTITION_PAGE_IDS = false,
          int KV_DTYPE = flash_v100::KV_CACHE_DTYPE_FP8_E5M2,
          bool SPARSE_PAGE4 = false, typename PARTIAL_T = __half,
          bool ROW_SEQLENS = false, bool COMPENSATE_P = false,
          bool PAIR_E4M3 = false, int PACKED_ROWS = 0,
          bool FULL_QUERY_TILE = false>
__global__
__launch_bounds__(512, 1) void flash_attention_grouped_verify_e5m2_partial_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const int* __restrict__ block_table,
    const int* __restrict__ seq_lens, PARTIAL_T* __restrict__ partial_out,
    float* __restrict__ partial_lse, const int runtime_query_len,
    const int max_num_blocks, const int page_block_size,
    const int64_t k_block_stride, const int64_t k_token_stride,
    const int64_t k_head_stride, const int64_t v_block_stride,
    const int64_t v_token_stride, const int64_t v_head_stride,
    const float qk_scale, const float v_scale,
    const uint32_t* __restrict__ sparse_token_masks = nullptr,
    const int num_groups = 1, const int* row_lengths = nullptr,
    const int kv_heads = 1, const float* __restrict__ k_scales = nullptr,
    const float* __restrict__ v_scales = nullptr, int64_t ks_block_stride = 0,
    int64_t ks_token_stride = 0, int64_t ks_head_stride = 0,
    int64_t vs_block_stride = 0, int64_t vs_token_stride = 0,
    int64_t vs_head_stride = 0) {
  constexpr int kGroupedVerifyBlockN =
      GroupedE4M3SmemLayout<PACKED_ROWS, 256>::kContextTile;
  constexpr int kGroupedVerifyKVStride =
      GroupedE4M3SmemLayout<16, 256>::kKVStride;
  constexpr int kGroupedVerifyScoreStride = kGroupedVerifyBlockN;
  constexpr int kGroupedVerifyProbStride = kGroupedVerifyBlockN;
  static_assert(PACKED_ROWS == 0 ||
                (PACKED_ROWS % 16 == 0 && COMPENSATE_P && ROW_SEQLENS &&
                 !SPARSE_PAGE4 && !TWO_PASS && !CONTIGUOUS_HKV1_LAYOUT &&
                 !STAGE_PARTITION_PAGE_IDS));
  static_assert(!FULL_QUERY_TILE || PACKED_ROWS > 0);
  const int query_len =
      FULL_QUERY_TILE ? PACKED_ROWS / kGroupedVerifyHeads : runtime_query_len;
  constexpr int kGroupedVerifyRows = PACKED_ROWS ? PACKED_ROWS : 48;
  constexpr bool kCompactLayout = PACKED_ROWS > 0 && PACKED_ROWS < 48;
  constexpr int kGroupedVerifyQStride = kCompactLayout ? 256 : 264;
  constexpr int kGroupedVerifyQKWarps =
      (kGroupedVerifyRows / 16) * (kGroupedVerifyBlockN / 16);
  constexpr int kGroupedVerifyOutputTilesPerWarp = kGroupedVerifyRows / 16;
  using Smem = GroupedE4M3SmemLayout<kGroupedVerifyRows, kGroupedVerifyQStride>;
  static_assert(!ROW_SEQLENS || !SPARSE_PAGE4,
                "explicit row lengths apply to dense causal groups only");
  static_assert(
      !COMPENSATE_P || (!TWO_PASS && ROW_SEQLENS &&
                        (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3 ||
                         KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) &&
                        std::is_same_v<PARTIAL_T, float>),
      "probability compensation is isolated to E4M3/INT8 FP32 groups");
  using Traits = GroupedVerifyTraits<MAX_QUERY_TOKENS>;
  const int head_group = blockIdx.x % Traits::kHeadGroups;
  const int kv_head = blockIdx.x / Traits::kHeadGroups;
  const int split_id = blockIdx.y;
  const int group_idx = blockIdx.z;
  if (kv_head >= kv_heads || split_id >= Traits::kSplits ||
      group_idx >= num_groups || query_len <= 0 ||
      query_len > MAX_QUERY_TOKENS ||
      query_len * Traits::kHeadsPerCta > kGroupedVerifyRows) {
    return;
  }

  if constexpr (ROW_SEQLENS) {
    // Runtime request width owns Q and length strides. The padded workspace
    // capacity remains independent of the live query rows.
    row_lengths += static_cast<int64_t>(group_idx) * query_len;
  }

  if constexpr (!SPARSE_PAGE4) {
    const int64_t panel = static_cast<int64_t>(group_idx) * kv_heads + kv_head;
    partial_out += panel * Traits::kSplits * MAX_QUERY_TOKENS *
                   kGroupedVerifyHeads * kGroupedVerifyHeadDim;
    partial_lse += panel * Traits::kSplits * MAX_QUERY_TOKENS *
                   kGroupedVerifyHeads * (ROW_SEQLENS ? 2 : 1);
  }

  // The public multi-KV entry uses byte caches. Offset the shared six-head
  // computation to its KV head without packing queries or copying outputs.
  if (kv_head != 0) {
    k_cache = static_cast<const uint8_t*>(k_cache) + kv_head * k_head_stride;
    v_cache = static_cast<const uint8_t*>(v_cache) + kv_head * v_head_stride;
    if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
      k_scales += kv_head * ks_head_stride;
      v_scales += kv_head * vs_head_stride;
    }
  }

  int total_kv = seq_lens[group_idx];
  if constexpr (ROW_SEQLENS) {
    total_kv = 0;
    for (int i = 0; i < query_len; ++i)
      total_kv = max(total_kv, row_lengths[i]);
  }
  if (total_kv <= 0) {
    if constexpr (SPARSE_PAGE4) {
      constexpr int kGroupOutputElements =
          kGroupedVerifyQ8MaxQ * kGroupedVerifyHeads * kGroupedVerifyHeadDim;
      const int64_t group_output_offset =
          static_cast<int64_t>(group_idx) * kGroupOutputElements;
      for (int idx = threadIdx.x; idx < kGroupOutputElements;
           idx += kGroupedVerifyThreads) {
        partial_out[group_output_offset + idx] = __float2half_rn(0.0f);
      }
      constexpr int kGroupLseElements =
          kGroupedVerifyQ8MaxQ * kGroupedVerifyHeads;
      if (threadIdx.x < kGroupLseElements) {
        partial_lse[static_cast<int64_t>(group_idx) * kGroupLseElements +
                    threadIdx.x] = kXQANegInf;
      }
    }
    return;
  }
  const int active_splits =
      SPARSE_PAGE4
          ? 1
          : grouped_verify_active_splits<MAX_QUERY_TOKENS, SINGLE_QUERY>(
                total_kv);
  if (split_id >= active_splits) {
    return;
  }
  constexpr int kReductionTile = 32;
  const int total_tiles = (total_kv + kReductionTile - 1) / kReductionTile;
  const int base_tiles = total_tiles / active_splits;
  const int extra_tiles = total_tiles - base_tiles * active_splits;
  const int split_tile_start =
      split_id * base_tiles + min(split_id, extra_tiles);
  const int split_tiles = base_tiles + (split_id < extra_tiles ? 1 : 0);
  const int split_start = split_tile_start * kReductionTile;
  const int split_end =
      min(total_kv, split_start + split_tiles * kReductionTile);
  const int prefix_kv_len = max(0, total_kv - query_len);
  const int head_start = head_group * Traits::kHeadsPerCta;
  constexpr int kTileQueryCapacity =
      PACKED_ROWS ? PACKED_ROWS / Traits::kHeadsPerCta : MAX_QUERY_TOKENS;
  __shared__ int tile_row_lengths[PACKED_ROWS ? kTileQueryCapacity : 1];
  const int* visible_row_lengths = row_lengths;
  if constexpr (PACKED_ROWS > 0 && !FULL_QUERY_TILE) {
    if (threadIdx.x < kTileQueryCapacity) {
      tile_row_lengths[threadIdx.x] =
          threadIdx.x < query_len ? row_lengths[threadIdx.x] : 0;
    }
    visible_row_lengths = tile_row_lengths;
  }
  const int visible_query_rows = PACKED_ROWS ? kTileQueryCapacity : query_len;
  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;

  __shared__ uint16_t
      e4m3_lut[KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH ? 1 : 256];
  __shared__ float
      s_kv_scales[KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH
                      ? 2 * kGroupedVerifyBlockN
                      : 2];
  float* const s_k_scale = s_kv_scales;
  float* const s_v_scale = s_kv_scales + kGroupedVerifyBlockN;
  if constexpr (KV_DTYPE != flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
    if (tid < 256)
      e4m3_lut[tid] = fp8_e4m3fn_to_half_bits(static_cast<uint8_t>(tid));
  }
  extern __shared__ char grouped_verify_smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(grouped_verify_smem_raw);
  __half* shared_q = smem.storage.compute.q;
  __half* shared_kv = smem.storage.compute.panels.keys;
  float* shared_scores = smem.storage.compute.scores;
  __half* shared_probs = smem.storage.compute.probs;
  // The compensated entry reserves one padded probability panel after the
  // legacy layout. Match P's shared-memory stride without aliasing live QK
  // rows. Legacy entries retain their existing shared-memory footprint.
  __half* shared_prob_residual = smem.storage.compute.residual;
  constexpr int kResidualStride = kGroupedVerifyProbStride;
  __half* shared_values = smem.storage.compute.panels.values;
  const int* page_ids =
      block_table + static_cast<int64_t>(group_idx) * max_num_blocks;
  int split_page_offset = 0;
  bool use_staged_page_ids = false;
  if constexpr (STAGE_PARTITION_PAGE_IDS) {
    static_assert(PAGE_BLOCK_SIZE > 0,
                  "partition page staging requires a specialized page size");
    const int split_start_page = split_start / PAGE_BLOCK_SIZE;
    split_page_offset = split_start - split_start_page * PAGE_BLOCK_SIZE;
    const int split_page_count =
        (split_page_offset + split_end - split_start + PAGE_BLOCK_SIZE - 1) /
        PAGE_BLOCK_SIZE;
    use_staged_page_ids = split_page_count <= kGroupedVerifyPageIdsCapacity;
    if (use_staged_page_ids) {
      for (int idx = tid; idx < split_page_count;
           idx += kGroupedVerifyThreads) {
        smem.page_ids[idx] = __ldg(&page_ids[split_start_page + idx]);
      }
    }
    if (use_staged_page_ids) {
      page_ids = smem.page_ids;
    }
  }

  constexpr int kVecsPerRow = kGroupedVerifyHeadDim / 8;
  constexpr int kSharedQVecsPerRow = kGroupedVerifyQStride / 8;
  const uint4* q_vec = reinterpret_cast<const uint4*>(q);
  uint4* shared_q_vec = reinterpret_cast<uint4*>(shared_q);
  for (int idx = tid; idx < kGroupedVerifyRows * kVecsPerRow;
       idx += kGroupedVerifyThreads) {
    const int row = idx / kVecsPerRow;
    const int vec_col = idx % kVecsPerRow;
    const int token_idx = row / Traits::kHeadsPerCta;
    const int local_head = row % Traits::kHeadsPerCta;
    const int head_idx = head_start + local_head;
    const int shared_offset = kCompactLayout
                                  ? grouped_a_offset(row, vec_col * 8, 256) / 8
                                  : row * kSharedQVecsPerRow + vec_col;
    if (token_idx < query_len && head_idx < kGroupedVerifyHeads) {
      const int64_t query_row =
          static_cast<int64_t>(group_idx) *
              (ROW_SEQLENS ? query_len : MAX_QUERY_TOKENS) +
          token_idx;
      shared_q_vec[shared_offset] = __ldg(
          q_vec +
          ((query_row * kv_heads + kv_head) * kGroupedVerifyHeads + head_idx) *
              kVecsPerRow +
          vec_col);
    } else {
      shared_q_vec[shared_offset] = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid < kGroupedVerifyRows) {
    smem.row_max[tid] = kXQANegInf;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
  }
  if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
    if (tid < kGroupedVerifyBlockN) {
      const int kv_idx = split_start + tid;
      if (kv_idx < split_end) {
        const int tok_off = use_staged_page_ids ? split_page_offset + tid : kv_idx;
        const int pblk = __ldg(&page_ids[tok_off / page_block_size]);
        const int poff = tok_off % page_block_size;
        s_k_scale[tid] =
            __ldg(&k_scales[static_cast<int64_t>(pblk) * ks_block_stride +
                            static_cast<int64_t>(poff) * ks_token_stride]) *
            qk_scale;
        s_v_scale[tid] =
            __ldg(&v_scales[static_cast<int64_t>(pblk) * vs_block_stride +
                            static_cast<int64_t>(poff) * vs_token_stride]);
      } else {
        s_k_scale[tid] = 0.0f;
        s_v_scale[tid] = 0.0f;
      }
    }
  }
  // This barrier publishes both Q and the optional split-local page IDs.
  __syncthreads();

  constexpr int kPanelStrideVec = kGroupedVerifyHeadDim / 8;
  constexpr int kSharedStrideVec = kGroupedVerifyKVStride / 8;

  volta::fragment<volta::accumulator, 16, 16, 16, float>
      output_fragments[kGroupedVerifyOutputTilesPerWarp];
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < kGroupedVerifyOutputTilesPerWarp;
       ++fragment_idx) {
    volta::fill_fragment(output_fragments[fragment_idx], 0.0f);
  }

  // The conservative baseline computes exact per-split FP32 max/sum in a
  // separate pass. The candidate below fuses this state update with P x V.
  if constexpr (TWO_PASS) {
    for (int tile_start = split_start; tile_start < split_end;
         tile_start += kGroupedVerifyBlockN) {
      const int valid_k_rows =
          min(kGroupedVerifyBlockN, split_end - tile_start);
      if constexpr (SPARSE_PAGE4) {
        const int valid_sparse_pages = (valid_k_rows + 3) / 4;
        if (tid < kGroupedVerifyBlockN / 4) {
          smem.sparse_token_masks[tid] =
              tid < valid_sparse_pages
                  ? __ldg(sparse_token_masks +
                          static_cast<int64_t>(group_idx) * max_num_blocks +
                          (tile_start >> 2) + tid)
                  : 0;
        }
      }
      const int tile_page_offset =
          use_staged_page_ids ? split_page_offset + tile_start - split_start
                              : tile_start;
      load_xqa_tc_kv_panel<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                           kGroupedVerifyThreads, KV_DTYPE,
                           KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E5M2 ||
                               (KV_DTYPE ==
                                    flash_v100::KV_CACHE_DTYPE_FP8_E4M3 &&
                                !SPARSE_PAGE4 && (!ROW_SEQLENS || PAIR_E4M3)),
                           true>(
          shared_kv, k_cache, page_ids, valid_k_rows, kPanelStrideVec,
          kSharedStrideVec, tile_page_offset, 0, page_block_size, 0,
          k_block_stride, k_token_stride, k_head_stride, 0, tid, e4m3_lut);
      for (int idx = tid + valid_k_rows * kSharedStrideVec;
           idx < kGroupedVerifyBlockN * kSharedStrideVec;
           idx += kGroupedVerifyThreads) {
        reinterpret_cast<uint4*>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      int active_m_tiles = 0x7;
      if constexpr (SPARSE_PAGE4) {
        uint32_t active_query_nibbles = 0;
#pragma unroll
        for (int page = 0; page < kGroupedVerifyBlockN / 4; ++page) {
          active_query_nibbles |= smem.sparse_token_masks[page];
        }
        active_m_tiles = 0;
#pragma unroll
        for (int token = 0; token < kGroupedVerifyQ8MaxQ; ++token) {
          if ((active_query_nibbles & (0xFu << (token * 4))) != 0) {
            const int first_row = token * kGroupedVerifyHeads;
            const int last_row = first_row + kGroupedVerifyHeads - 1;
            active_m_tiles |= 1 << (first_row / 16);
            active_m_tiles |= 1 << (last_row / 16);
          }
        }
      }
      grouped_verify_qk(shared_q, shared_kv, shared_scores, qk_scale,
                        active_m_tiles);
      __syncthreads();

#pragma unroll
      for (int row = warp_id; row < kGroupedVerifyRows;
           row += kGroupedVerifyWarps) {
        const int token_idx = row / Traits::kHeadsPerCta;
        const int local_head = row % Traits::kHeadsPerCta;
        const int head_idx = head_start + local_head;
        const int kv_idx = tile_start + lane_id;
        const bool visible =
            grouped_verify_key_visible<SPARSE_PAGE4, ROW_SEQLENS>(
                smem.sparse_token_masks, token_idx, visible_query_rows,
                head_idx, kv_idx, valid_k_rows, lane_id, prefix_kv_len,
                visible_row_lengths);
        const float score =
            visible ? shared_scores[row * kGroupedVerifyScoreStride + lane_id]
                    : kXQANegInf;
        const float tile_max_lane = warp_reduce_max(score);
        const float tile_max = __shfl_sync(0xffffffffu, tile_max_lane, 0);
        const float probability =
            visible ? __expf(fmaxf(score - tile_max, -80.0f)) : 0.0f;
        const float tile_sum_lane = warp_reduce_sum(probability);
        const float tile_sum = __shfl_sync(0xffffffffu, tile_sum_lane, 0);
        if (lane_id == 0 && tile_sum > 0.0f) {
          const float old_max = smem.row_max[row];
          const float old_sum = smem.row_sum[row];
          const float new_max = fmaxf(old_max, tile_max);
          smem.row_sum[row] =
              old_sum * __expf(fmaxf(old_max - new_max, -80.0f)) +
              tile_sum * __expf(fmaxf(tile_max - new_max, -80.0f));
          smem.row_max[row] = new_max;
        }
      }
      __syncthreads();
    }
  }

  int minimum_visible_length = 0;
  if constexpr (PACKED_ROWS > 0) {
    minimum_visible_length = visible_row_lengths[0];
#pragma unroll
    for (int i = 1; i < kTileQueryCapacity; ++i)
      minimum_visible_length =
          min(minimum_visible_length, visible_row_lengths[i]);
  }

  static_assert(KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3 ||
                KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH);
  constexpr int kRawPairStride = kGroupedVerifyHeadDim / 16;
  constexpr bool kPairLoadPanel =
      KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E5M2 ||
      (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3 && !SPARSE_PAGE4 &&
       (!ROW_SEQLENS || PAIR_E4M3)) ||
      (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH && PAIR_E4M3);
  constexpr bool kUseE4M3SharedLut =
      KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3;

  // Recompute QK for the conservative path, or consume it once while updating
  // the online state for the fused path. Both form half P and use identical
  // Volta WMMA P @ V arithmetic.
  for (int tile_start = split_start; tile_start < split_end;
       tile_start += kGroupedVerifyBlockN) {
    const int valid_k_rows = min(kGroupedVerifyBlockN, split_end - tile_start);

    // Overlap compressed V reads with QK before reusing the shared K panel.
    uint4 prefetched_values[kGroupedVerifyBlockN / 32];
    if constexpr (PAIR_E4M3 && kGroupedVerifyBlockN > 32) {
#pragma unroll
      for (int part = 0; part < kGroupedVerifyBlockN / 32; ++part) {
        const int index = tid + part * kGroupedVerifyThreads;
        prefetched_values[part] = make_uint4(0, 0, 0, 0);
        if (tile_start + index / 16 < split_end)
          prefetched_values[part] =
              prefetch_kv_pair<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT>(
                  v_cache, page_ids, index, 16, tile_start, page_block_size,
                  v_block_stride, v_token_stride);
      }
    }

    if constexpr (SPARSE_PAGE4) {
      const int valid_sparse_pages = (valid_k_rows + 3) / 4;
      if (tid < kGroupedVerifyBlockN / 4) {
        smem.sparse_token_masks[tid] =
            tid < valid_sparse_pages
                ? __ldg(sparse_token_masks +
                        static_cast<int64_t>(group_idx) * max_num_blocks +
                        (tile_start >> 2) + tid)
                : 0;
      }
    }
    const int tile_page_offset =
        use_staged_page_ids ? split_page_offset + tile_start - split_start
                            : tile_start;
    if (!PAIR_E4M3 || tile_start == split_start) {
      load_xqa_tc_kv_panel<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                           kGroupedVerifyThreads, KV_DTYPE, kPairLoadPanel,
                           kUseE4M3SharedLut>(
          shared_kv, k_cache, page_ids, valid_k_rows, kPanelStrideVec,
          kSharedStrideVec, tile_page_offset, 0, page_block_size, 0,
          k_block_stride, k_token_stride, k_head_stride, 0, tid, e4m3_lut);
      for (int idx = tid + valid_k_rows * kSharedStrideVec;
           idx < kGroupedVerifyBlockN * kSharedStrideVec;
           idx += kGroupedVerifyThreads) {
        reinterpret_cast<uint4*>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();
    }
    int active_m_tiles = 0x7;
    if constexpr (PACKED_ROWS > 0) {
      // The host selects the smallest physical tile covering the request.
      // Every tile contains live rows; row predicates mask its trailing lanes.
      active_m_tiles = (1 << (PACKED_ROWS / 16)) - 1;
    } else if constexpr (COMPENSATE_P) {
      // The tile capacity rounds up the live query/head rows. Skip wholly
      // padded M tiles while retaining every live row's ordered arithmetic.
      active_m_tiles =
          (1 << ((query_len * Traits::kHeadsPerCta + 15) / 16)) - 1;
    }
    if constexpr (SPARSE_PAGE4) {
      uint32_t active_query_nibbles = 0;
#pragma unroll
      for (int page = 0; page < kGroupedVerifyBlockN / 4; ++page) {
        active_query_nibbles |= smem.sparse_token_masks[page];
      }
      active_m_tiles = 0;
#pragma unroll
      for (int token = 0; token < kGroupedVerifyQ8MaxQ; ++token) {
        if ((active_query_nibbles & (0xFu << (token * 4))) != 0) {
          const int first_row = token * kGroupedVerifyHeads;
          const int last_row = first_row + kGroupedVerifyHeads - 1;
          active_m_tiles |= 1 << (first_row / 16);
          active_m_tiles |= 1 << (last_row / 16);
        }
      }
    }
    grouped_verify_qk<COMPENSATE_P, kCompactLayout ? PACKED_ROWS : 0,
                      kGroupedVerifyBlockN, kGroupedVerifyKVStride>(
        shared_q, shared_kv, shared_scores,
        KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH ? 1.0f : qk_scale,
        active_m_tiles);

    if constexpr (kGroupedVerifyBlockN == kReductionTile) {
      if (warp_id >= kGroupedVerifyQKWarps) {
        constexpr int kValueLoadThreads =
            kGroupedVerifyThreads - kGroupedVerifyQKWarps * 32;
        const int value_load_tid = tid - kGroupedVerifyQKWarps * 32;
        load_xqa_tc_kv_panel<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                             kValueLoadThreads, KV_DTYPE, kPairLoadPanel,
                             kUseE4M3SharedLut>(
            shared_values, v_cache, page_ids, valid_k_rows, kPanelStrideVec,
            kSharedStrideVec, tile_page_offset, 0, page_block_size, 0,
            v_block_stride, v_token_stride, v_head_stride, 0, value_load_tid,
            e4m3_lut,
            KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH ? s_v_scale
                                                            : nullptr);
        for (int idx = value_load_tid + valid_k_rows * kSharedStrideVec;
             idx < kGroupedVerifyBlockN * kSharedStrideVec;
             idx += kValueLoadThreads) {
          reinterpret_cast<uint4*>(shared_values)[idx] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncthreads();

    // Prefetch the next K panel while PV consumes the shared buffer.
    const int next_tile = tile_start + kGroupedVerifyBlockN;

    if constexpr (kGroupedVerifyBlockN > kReductionTile) {
      if constexpr (PAIR_E4M3) {
#pragma unroll
        for (int part = 0; part < kGroupedVerifyBlockN / 32; ++part) {
          const int index = tid + part * kGroupedVerifyThreads;
          const int row = index / 16;
          const int offset = row * kSharedStrideVec + (index % 16) * 2;
          const uint4 raw = prefetched_values[part];
          const uint64_t lo = uint64_t(raw.x) | (uint64_t(raw.y) << 32);
          const uint64_t hi = uint64_t(raw.z) | (uint64_t(raw.w) << 32);
          if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
            const float v_sc = s_v_scale[row];
            reinterpret_cast<uint4*>(shared_values)[offset] =
                flash_v100::int8_vector_to_half8_scaled_f32(lo, v_sc);
            reinterpret_cast<uint4*>(shared_values)[offset + 1] =
                flash_v100::int8_vector_to_half8_scaled_f32(hi, v_sc);
          } else {
            reinterpret_cast<uint4*>(shared_values)[offset] =
                fp8_e4m3fn_vector_to_half8_lut(lo, e4m3_lut);
            reinterpret_cast<uint4*>(shared_values)[offset + 1] =
                fp8_e4m3fn_vector_to_half8_lut(hi, e4m3_lut);
          }
        }
      } else {
        constexpr int kValueLoadThreads = kGroupedVerifyThreads;
        const int value_load_tid = tid;
        load_xqa_tc_kv_panel<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,
                             kValueLoadThreads, KV_DTYPE, kPairLoadPanel,
                             kUseE4M3SharedLut>(
            shared_values, v_cache, page_ids, valid_k_rows, kPanelStrideVec,
            kSharedStrideVec, tile_page_offset, 0, page_block_size, 0,
            v_block_stride, v_token_stride, v_head_stride, 0, value_load_tid,
            e4m3_lut,
            KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH ? s_v_scale
                                                            : nullptr);
        for (int idx = value_load_tid + valid_k_rows * kSharedStrideVec;
             idx < kGroupedVerifyBlockN * kSharedStrideVec;
             idx += kValueLoadThreads) {
          reinterpret_cast<uint4*>(shared_values)[idx] = make_uint4(0, 0, 0, 0);
        }
      }
      __syncthreads();
    }

    uint4 next_keys[kGroupedVerifyBlockN / 32];
    if constexpr (PAIR_E4M3) {
#pragma unroll
      for (int part = 0; part < kGroupedVerifyBlockN / 32; ++part) {
        next_keys[part] = make_uint4(0, 0, 0, 0);
        const int index = tid + part * kGroupedVerifyThreads;
        if (next_tile + index / 16 < split_end) {
          next_keys[part] =
              prefetch_kv_pair<PAGE_BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT>(
                  k_cache, page_ids, index, 16, next_tile, page_block_size,
                  k_block_stride, k_token_stride);
        }
      }
    }
    // Wide QK work preserves each original N32 online reduction boundary.
    for (int context_offset = 0; context_offset < valid_k_rows;
         context_offset += kReductionTile) {
      if constexpr (TWO_PASS) {
        for (int idx = tid; idx < kGroupedVerifyRows * kGroupedVerifyBlockN;
             idx += kGroupedVerifyThreads) {
          const int row = idx / kGroupedVerifyBlockN;
          const int col = idx % kGroupedVerifyBlockN;
          const int token_idx = row / Traits::kHeadsPerCta;
          const int local_head = row % Traits::kHeadsPerCta;
          const int head_idx = head_start + local_head;
          const int kv_idx = tile_start + context_offset + col;
          const bool visible =
              grouped_verify_key_visible<SPARSE_PAGE4, ROW_SEQLENS>(
                  smem.sparse_token_masks, token_idx, visible_query_rows,
                  head_idx, kv_idx, valid_k_rows, context_offset + col,
                  prefix_kv_len, visible_row_lengths) &&
              smem.row_sum[row] > 0.0f;
          const float probability =
              visible
                  ? __expf(fmaxf(shared_scores[row * kGroupedVerifyScoreStride +
                                               context_offset + col] -
                                     smem.row_max[row],
                                 -80.0f))
                  : 0.0f;
          shared_probs[grouped_a_offset(row, context_offset + col,
                                        kGroupedVerifyBlockN)] =
              __float2half_rn(probability);
        }
        __syncthreads();
      } else {
        if constexpr (PACKED_ROWS > 0) {
          // Four independent rows share a warp. Each lane contributes the
          // same number of context columns before the eight-lane reduction.
          auto online_update = [&](auto full_visible) {
            constexpr int Width =
                kGroupedVerifyBlockN == 32 && kGroupedVerifyRows < 48 ? 32 : 8;
            constexpr int Values = kReductionTile / Width;
            constexpr bool FullVisible = decltype(full_visible)::value;
            const int subgroup_lane = lane_id % Width;
            const int subgroup_base = (lane_id / Width) * Width;
            for (int row = warp_id * (32 / Width) + lane_id / Width;
                 row < kGroupedVerifyRows;
                 row += kGroupedVerifyWarps * (32 / Width)) {
              float scores[Values];
              bool visible[Values];
#pragma unroll
              for (int j = 0; j < Values; ++j) {
                const int col = subgroup_lane + j * Width;
                visible[j] = FullVisible ||
                             grouped_verify_key_visible<false, true>(
                                 smem.sparse_token_masks,
                                 row / Traits::kHeadsPerCta, visible_query_rows,
                                 head_start + row % Traits::kHeadsPerCta,
                                 tile_start + context_offset + col,
                                 valid_k_rows, context_offset + col,
                                 prefix_kv_len, visible_row_lengths);
                float raw_score =
                    shared_scores[row * kGroupedVerifyScoreStride +
                                  context_offset + col];
                if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
                  raw_score *= s_k_scale[context_offset + col];
                }
                scores[j] = visible[j] ? raw_score : kXQANegInf;
              }
              float maxima[Values];
#pragma unroll
              for (int j = 0; j < Values; ++j) maxima[j] = scores[j];
#pragma unroll
              for (int stride = Values / 2; stride > 0; stride /= 2) {
#pragma unroll
                for (int j = 0; j < stride; ++j)
                  maxima[j] = fmaxf(maxima[j], maxima[j + stride]);
              }
              float maximum = maxima[0];
#pragma unroll
              for (int stride = Width / 2; stride > 0; stride /= 2)
                maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum,
                                                          stride, Width));
              const float tile_max =
                  __shfl_sync(0xffffffffu, maximum, subgroup_base);
              const float old_max = smem.row_max[row];
              const float new_max = fmaxf(old_max, tile_max);
              float probabilities[Values];
#pragma unroll
              for (int j = 0; j < Values; ++j) {
                const int col = subgroup_lane + j * Width;
                const float probability =
                    visible[j] ? __expf(fmaxf(scores[j] - new_max, -80.f))
                               : 0.f;
                probabilities[j] = probability;
                const half rounded = __float2half_rn(probability);
                shared_probs[grouped_a_offset(row, context_offset + col,
                                              kGroupedVerifyBlockN)] = rounded;
                shared_prob_residual[grouped_a_offset(row, context_offset + col,
                                                      kGroupedVerifyBlockN)] =
                    __float2half_rn((probability - __half2float(rounded)) *
                                    2048.f);
              }
#pragma unroll
              for (int stride = Values / 2; stride > 0; stride /= 2) {
#pragma unroll
                for (int j = 0; j < stride; ++j)
                  probabilities[j] =
                      __fadd_rn(probabilities[j], probabilities[j + stride]);
              }
              float sum = probabilities[0];
#pragma unroll
              for (int stride = Width / 2; stride > 0; stride /= 2)
                sum += __shfl_down_sync(0xffffffffu, sum, stride, Width);
              const float tile_sum =
                  __shfl_sync(0xffffffffu, sum, subgroup_base);
              const float exp_diff =
                  tile_sum > 0.f ? __expf(fmaxf(old_max - new_max, -80.f))
                                 : 1.f;
              __syncwarp();
              if (subgroup_lane == 0) {
                if (tile_sum > 0.f) {
                  smem.row_sum[row] = smem.row_sum[row] * exp_diff + tile_sum;
                  smem.row_max[row] = new_max;
                }
                smem.row_scale[row] = exp_diff;
              }
            }
          };
          if (tile_start + context_offset + kReductionTile <=
              minimum_visible_length)
            online_update(std::true_type{});
          else
            online_update(std::false_type{});
        } else {
#pragma unroll
          for (int row = warp_id; row < kGroupedVerifyRows;
               row += kGroupedVerifyWarps) {
            if constexpr (COMPENSATE_P) {
              if ((active_m_tiles & (1 << (row / 16))) == 0) {
                continue;
              }
            }
            const int token_idx = row / Traits::kHeadsPerCta;
            const int local_head = row % Traits::kHeadsPerCta;
            const int head_idx = head_start + local_head;
            const int kv_idx = tile_start + context_offset + lane_id;
            const bool visible =
                grouped_verify_key_visible<SPARSE_PAGE4, ROW_SEQLENS>(
                    smem.sparse_token_masks, token_idx, visible_query_rows,
                    head_idx, kv_idx, valid_k_rows, context_offset + lane_id,
                    prefix_kv_len, visible_row_lengths);
            float raw_score = shared_scores[row * kGroupedVerifyScoreStride +
                                            context_offset + lane_id];
            if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
              raw_score *= s_k_scale[context_offset + lane_id];
            }
            const float score = visible ? raw_score : kXQANegInf;
            const float tile_max_lane = warp_reduce_max(score);
            const float tile_max = __shfl_sync(0xffffffffu, tile_max_lane, 0);
            const float old_max = smem.row_max[row];
            const float new_max = fmaxf(old_max, tile_max);
            const float probability =
                visible ? __expf(fmaxf(score - new_max, -80.0f)) : 0.0f;
            shared_probs[grouped_a_offset(row, context_offset + lane_id,
                                          kGroupedVerifyBlockN)] =
                __float2half_rn(probability);
            if constexpr (COMPENSATE_P) {
              const float rounded = __half2float(__float2half_rn(probability));
              shared_prob_residual[grouped_a_offset(
                  row, context_offset + lane_id, kGroupedVerifyBlockN)] =
                  __float2half_rn((probability - rounded) * 2048.0f);
            }
            const float tile_sum_lane = warp_reduce_sum(probability);
            const float tile_sum = __shfl_sync(0xffffffffu, tile_sum_lane, 0);
            const float exp_diff =
                tile_sum > 0.0f ? __expf(fmaxf(old_max - new_max, -80.0f))
                                : 1.0f;
            // Finish every lane's shared-state reads before lane 0 overwrites
            // the online maximum. Shuffle synchronization does not order
            // memory.
            __syncwarp();
            if (lane_id == 0) {
              if (tile_sum > 0.0f) {
                smem.row_sum[row] = smem.row_sum[row] * exp_diff + tile_sum;
                smem.row_max[row] = new_max;
              }
              smem.row_scale[row] = exp_diff;
            }
          }
        }
        __syncthreads();
        if constexpr (!COMPENSATE_P) {
#pragma unroll
          for (int fragment_idx = 0;
               fragment_idx < kGroupedVerifyOutputTilesPerWarp;
               ++fragment_idx) {
            const int output_tile =
                warp_id + fragment_idx * kGroupedVerifyWarps;
            const int m_tile = output_tile / (kGroupedVerifyHeadDim / 16);
            grouped_verify_scale_output_fragment(output_fragments[fragment_idx],
                                                 smem.row_scale, m_tile * 16);
          }
        }
      }

      volta::fragment<volta::accumulator, 16, 16, 16, float>
          tile_fragments[(kGroupedVerifyRows / 16)];
#pragma unroll
      for (int i = 0; i < (kGroupedVerifyRows / 16); ++i)
        volta::fill_fragment(tile_fragments[i], 0.0f);
      const int d_tile = warp_id;
#pragma unroll
      for (int k_offset = context_offset;
           k_offset < context_offset + kReductionTile; k_offset += 16) {
        volta::fragment<volta::matrix_b, 16, 16, 16, half, volta::row_major>
            value_fragment;
        const __half* value_pointer =
            shared_values + k_offset * kGroupedVerifyKVStride + d_tile * 16;
        if constexpr (kCompactLayout) {
          load_grouped_b_shared(value_fragment, value_pointer,
                                kGroupedVerifyKVStride);
        } else {
          volta::load_matrix_sync(value_fragment, value_pointer,
                                  kGroupedVerifyKVStride);
        }
        auto residual_value_fragment = value_fragment;
#pragma unroll
        for (int i = 0; i < value_fragment.num_elements / 2; ++i) {
          union {
            uint32_t bits;
            __half2 pair;
          } packed_value;
          packed_value.bits = value_fragment.x[i];
          packed_value.pair =
              __hmul2(packed_value.pair, __float2half2_rn(1.0f / 2048.0f));
          residual_value_fragment.x[i] = packed_value.bits;
        }
#pragma unroll
        for (int fragment_idx = 0; fragment_idx < (kGroupedVerifyRows / 16);
             ++fragment_idx) {
          const int m_tile = fragment_idx;
          if ((active_m_tiles & (1 << m_tile)) == 0) continue;
          volta::fragment<volta::matrix_a, 16, 16, 16, half, volta::row_major>
              probability_fragment;
          load_grouped_a_swizzled(
              probability_fragment,
              shared_probs + m_tile * 16 * kGroupedVerifyProbStride, k_offset);
          volta::mma_sync(tile_fragments[fragment_idx], probability_fragment,
                          value_fragment, tile_fragments[fragment_idx]);
          load_grouped_a_swizzled(
              probability_fragment,
              shared_prob_residual + m_tile * 16 * kResidualStride, k_offset);
          volta::mma_sync(tile_fragments[fragment_idx], probability_fragment,
                          residual_value_fragment,
                          tile_fragments[fragment_idx]);
        }
      }
#pragma unroll
      for (int fragment_idx = 0; fragment_idx < (kGroupedVerifyRows / 16);
           ++fragment_idx) {
        const int m_tile = fragment_idx;
        if ((active_m_tiles & (1 << m_tile)) == 0) continue;
        grouped_verify_add_output_tile(output_fragments[fragment_idx],
                                       tile_fragments[fragment_idx],
                                       smem.row_scale, m_tile * 16);
      }

      if constexpr (kGroupedVerifyBlockN > kReductionTile) __syncthreads();
    }
    if constexpr (PAIR_E4M3) {
      // Reused panels retire V consumers before publishing the next K.
      if (next_tile < split_end) {
#pragma unroll
        for (int part = 0; part < kGroupedVerifyBlockN / 32; ++part) {
          const int index = tid + part * kGroupedVerifyThreads;
          const int offset = (index / 16) * kSharedStrideVec + (index % 16) * 2;
          const uint4 raw = next_keys[part];
          const uint64_t lo = static_cast<uint64_t>(raw.x) |
                              (static_cast<uint64_t>(raw.y) << 32);
          const uint64_t hi = static_cast<uint64_t>(raw.z) |
                              (static_cast<uint64_t>(raw.w) << 32);
          if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
            reinterpret_cast<uint4*>(shared_kv)[offset] =
                flash_v100::int8_vector_to_half8_unscaled(lo);
            reinterpret_cast<uint4*>(shared_kv)[offset + 1] =
                flash_v100::int8_vector_to_half8_unscaled(hi);
          } else {
            reinterpret_cast<uint4*>(shared_kv)[offset] =
                fp8_e4m3fn_vector_to_half8_lut(lo, e4m3_lut);
            reinterpret_cast<uint4*>(shared_kv)[offset + 1] =
                fp8_e4m3fn_vector_to_half8_lut(hi, e4m3_lut);
          }
        }
      }
    }
    if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_INT8_PTH) {
      if (next_tile < split_end && tid < kGroupedVerifyBlockN) {
        const int kv_idx = next_tile + tid;
        if (kv_idx < split_end) {
          const int tok_off =
              use_staged_page_ids
                  ? split_page_offset + (next_tile - split_start) + tid
                  : kv_idx;
          const int pblk = __ldg(&page_ids[tok_off / page_block_size]);
          const int poff = tok_off % page_block_size;
          s_k_scale[tid] =
              __ldg(&k_scales[static_cast<int64_t>(pblk) * ks_block_stride +
                              static_cast<int64_t>(poff) * ks_token_stride]) *
              qk_scale;
          s_v_scale[tid] =
              __ldg(&v_scales[static_cast<int64_t>(pblk) * vs_block_stride +
                              static_cast<int64_t>(poff) * vs_token_stride]);
        } else {
          s_k_scale[tid] = 0.0f;
          s_v_scale[tid] = 0.0f;
        }
      }
    }

    __syncthreads();
  }

  // The compute buffers are dead. Reuse their storage for the dense FP32
  // partial output, then normalize and write only real query/head rows.
  __syncthreads();
  float* shared_output = smem.storage.output;
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < kGroupedVerifyOutputTilesPerWarp;
       ++fragment_idx) {
    const int output_tile = warp_id + fragment_idx * kGroupedVerifyWarps;
    const int m_tile = output_tile / (kGroupedVerifyHeadDim / 16);
    const int d_tile = output_tile % (kGroupedVerifyHeadDim / 16);
    volta::store_matrix_sync(
        shared_output + m_tile * 16 * kGroupedVerifyHeadDim + d_tile * 16,
        output_fragments[fragment_idx], kGroupedVerifyHeadDim,
        volta::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < kGroupedVerifyRows * kGroupedVerifyHeadDim;
       idx += kGroupedVerifyThreads) {
    const int row = idx / kGroupedVerifyHeadDim;
    const int d = idx % kGroupedVerifyHeadDim;
    const int token_idx = row / Traits::kHeadsPerCta;
    const int local_head = row % Traits::kHeadsPerCta;
    const int head_idx = head_start + local_head;
    if (token_idx < query_len && head_idx < kGroupedVerifyHeads) {
      const float sum = smem.row_sum[row];
      // Explicit-row FP32 groups retain the numerator until the final merge.
      // Normalizing each partition and encoding its weight as m+log(sum)
      // introduces avoidable rounding, including at FP16 output midpoints.
      const float scale =
          sum > 0.0f ? (ROW_SEQLENS ? v_scale : v_scale / sum) : 0.0f;
      int64_t output_idx;
      if constexpr (SPARSE_PAGE4) {
        const int64_t global_token_idx =
            static_cast<int64_t>(group_idx) * MAX_QUERY_TOKENS + token_idx;
        output_idx = (global_token_idx * kGroupedVerifyHeads + head_idx) *
                         kGroupedVerifyHeadDim +
                     d;
      } else {
        output_idx =
            (((static_cast<int64_t>(split_id) * MAX_QUERY_TOKENS + token_idx) *
                  kGroupedVerifyHeads +
              head_idx) *
                 kGroupedVerifyHeadDim +
             d);
      }
      if constexpr (std::is_same_v<PARTIAL_T, float>) {
        partial_out[output_idx] = shared_output[idx] * scale;
      } else {
        partial_out[output_idx] = __float2half_rn(shared_output[idx] * scale);
      }
    }
  }
  if (tid < kGroupedVerifyRows) {
    const int token_idx = tid / Traits::kHeadsPerCta;
    const int local_head = tid % Traits::kHeadsPerCta;
    const int head_idx = head_start + local_head;
    if (token_idx < query_len && head_idx < kGroupedVerifyHeads) {
      const float sum = smem.row_sum[tid];
      int64_t lse_idx;
      if constexpr (SPARSE_PAGE4) {
        const int64_t global_token_idx =
            static_cast<int64_t>(group_idx) * MAX_QUERY_TOKENS + token_idx;
        lse_idx = global_token_idx * kGroupedVerifyHeads + head_idx;
      } else {
        lse_idx =
            (static_cast<int64_t>(split_id) * MAX_QUERY_TOKENS + token_idx) *
                kGroupedVerifyHeads +
            head_idx;
      }
      if constexpr (ROW_SEQLENS) {
        partial_lse[2 * lse_idx] = sum > 0.0f ? smem.row_max[tid] : kXQANegInf;
        partial_lse[2 * lse_idx + 1] = sum;
      } else {
        partial_lse[lse_idx] =
            sum > 0.0f ? smem.row_max[tid] + logf(sum) : kXQANegInf;
      }
    }
  }
}

// FP16 KV verifier: one context read serves all query rows. Keep the
// softmax probability, PV products, numerator and partition state in FP32.
// Padded rows retain their explicit zero lengths throughout graph replay.
template <bool SHORT_SPLITS>
__global__ __launch_bounds__(
    kGroupedVerifyThreads,
    1) void flash_attention_grouped_verify_fp16_fp32_partial_kernel(const __half*
                                                                        q,
                                                                    const void*
                                                                        k,
                                                                    const void*
                                                                        v,
                                                                    const int*
                                                                        blocks,
                                                                    const int*
                                                                        lengths,
                                                                    float*
                                                                        partial,
                                                                    float* lse,
                                                                    int query_len,
                                                                    int max_blocks,
                                                                    int page,
                                                                    int64_t kb,
                                                                    int64_t kt,
                                                                    int64_t kh,
                                                                    int64_t vb,
                                                                    int64_t vt,
                                                                    int64_t vh,
                                                                    float scale,
                                                                    int kv_heads =
                                                                        1) {
  const int split = blockIdx.x, panel = blockIdx.y;
  const int request = panel / kv_heads, kv_head = panel % kv_heads;
  const int num_requests = gridDim.y / kv_heads;
  lengths += static_cast<int64_t>(request) * query_len;
  blocks += static_cast<int64_t>(request) * max_blocks;
  partial += static_cast<int64_t>(panel) * 80 * 8 * 6 * 256;
  lse += static_cast<int64_t>(panel) * 80 * 8 * 6 * 2;
  int total = 0;
  for (int r = 0; r < query_len; r++) total = max(total, lengths[r]);
  if (total <= 0) return;
  const int active =
      SHORT_SPLITS ? fp16_grouped_active_splits(total, query_len, num_requests)
                   : grouped_verify_active_splits<8, false>(total);
  if (split >= active) return;
  const int tiles = (total + 31) / 32, base = tiles / active,
            extra = tiles % active;
  const int first = (split * base + min(split, extra)) * 32;
  const int last = min(total, first + (base + (split < extra)) * 32);
  extern __shared__ char raw[];
  GroupedVerifySmem& smem = *reinterpret_cast<GroupedVerifySmem*>(raw);
  auto sq = smem.storage.compute.q;
  auto kv = smem.storage.compute.kv;
  auto scores = smem.storage.compute.scores;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  for (int i = tid; i < 48 * 32; i += 512) {
    const int row = i / 32, col = i % 32;
    const int q_tok = row / 6, q_head = row % 6;
    const int64_t q_vec =
        ((static_cast<int64_t>(request) * query_len + q_tok) * kv_heads +
         kv_head) *
            (6 * 32) +
        q_head * 32 + col;
    reinterpret_cast<uint4*>(sq)[row * 33 + col] =
        q_tok < query_len ? reinterpret_cast<const uint4*>(q)[q_vec]
                          : make_uint4(0, 0, 0, 0);
  }
  if (tid < 48) {
    smem.row_max[tid] = kXQANegInf;
    smem.row_sum[tid] = 0;
    smem.row_scale[tid] = 1;
  }
  float accum[3][8] = {};
  __syncthreads();
  for (int tile = first; tile < last; tile += 32) {
    const int valid = min(32, last - tile);
    load_xqa_tc_kv_panel<0, false, 512, flash_v100::KV_CACHE_DTYPE_FP16, false>(
        kv, k, blocks, valid, 32, 33, tile, 0, page, kv_head, kb, kt, kh, 0,
        tid);
    for (int i = tid + valid * 33; i < 32 * 33; i += 512)
      reinterpret_cast<uint4*>(kv)[i] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    grouped_verify_qk<false>(sq, kv, scores, scale,
                             (1 << ((query_len * 6 + 15) / 16)) - 1);
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 3; rr++) {
      const int row = warp + rr * 16;
      const bool visible =
          row / 6 < query_len && lane < valid && tile + lane < lengths[row / 6];
      const float score = visible ? scores[row * 32 + lane] : kXQANegInf;
      const float tilemax = __shfl_sync(0xffffffffu, warp_reduce_max(score), 0);
      const float oldmax = smem.row_max[row], newmax = fmaxf(oldmax, tilemax);
      const float probability =
          visible ? __expf(fmaxf(score - newmax, -80.f)) : 0.f;
      const float sum =
          __shfl_sync(0xffffffffu, warp_reduce_sum(probability), 0);
      const float diff = sum > 0 ? __expf(fmaxf(oldmax - newmax, -80.f)) : 1.f;
      scores[row * 32 + lane] = probability;
      __syncwarp();
      if (lane == 0) {
        if (sum > 0) {
          smem.row_sum[row] = fmaf(smem.row_sum[row], diff, sum);
          smem.row_max[row] = newmax;
        }
        smem.row_scale[row] = diff;
      }
#pragma unroll
      for (int d = 0; d < 8; d++) accum[rr][d] *= diff;
    }
    __syncthreads();
    load_xqa_tc_kv_panel<0, false, 512, flash_v100::KV_CACHE_DTYPE_FP16, false>(
        kv, v, blocks, valid, 32, 33, tile, 0, page, kv_head, vb, vt, vh, 0,
        tid);
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 3; rr++) {
      const int row = warp + rr * 16;
      if (row / 6 < query_len) {
#pragma unroll
        for (int token = 0; token < 32; token++) {
          if (token >= valid) break;
          const float probability = scores[row * 32 + token];
#pragma unroll
          for (int d = 0; d < 4; d++) {
            const float2 value =
                __half22float2(reinterpret_cast<const __half2*>(
                    kv + token * 264)[lane + d * 32]);
            accum[rr][2 * d] = fmaf(probability, value.x, accum[rr][2 * d]);
            accum[rr][2 * d + 1] =
                fmaf(probability, value.y, accum[rr][2 * d + 1]);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int rr = 0; rr < 3; rr++) {
    const int row = warp + rr * 16;
    if (row / 6 < query_len) {
#pragma unroll
      for (int d = 0; d < 4; d++) {
        const int64_t offset = (static_cast<int64_t>(split) * 48 + row) * 256 +
                               (lane + d * 32) * 2;
        partial[offset] = accum[rr][2 * d];
        partial[offset + 1] = accum[rr][2 * d + 1];
      }
      if (lane == 0) {
        const int off = (split * 48 + row) * 2;
        lse[off] = smem.row_sum[row] > 0 ? smem.row_max[row] : kXQANegInf;
        lse[off + 1] = smem.row_sum[row];
      }
    }
  }
}
template <int MAX_QUERY_TOKENS, bool SINGLE_QUERY, typename PARTIAL_T = __half,
          bool ROW_SEQLENS = false, bool FP16_SHORT_SPLITS = false>
__global__
__launch_bounds__(kGroupedVerifyThreads) void flash_attention_grouped_verify_e5m2_combine_kernel(
    const PARTIAL_T* __restrict__ partial_out,
    const float* __restrict__ partial_lse, const int* __restrict__ seq_lens,
    __half* __restrict__ out, const int query_len,
    const int* row_lengths = nullptr, const int kv_heads = 1) {
  using Traits = GroupedVerifyTraits<MAX_QUERY_TOKENS>;
  const int token_idx = blockIdx.x;
  const int head_idx = blockIdx.y % kGroupedVerifyHeads;
  const int kv_head = blockIdx.y / kGroupedVerifyHeads;
  const int request_idx = blockIdx.z;
  if (token_idx >= query_len || kv_head >= kv_heads) {
    return;
  }
  const int64_t panel = static_cast<int64_t>(request_idx) * kv_heads + kv_head;
  partial_out += panel * Traits::kSplits * MAX_QUERY_TOKENS *
                 kGroupedVerifyHeads * kGroupedVerifyHeadDim;
  partial_lse += panel * Traits::kSplits * MAX_QUERY_TOKENS *
                 kGroupedVerifyHeads * (ROW_SEQLENS ? 2 : 1);
  seq_lens += request_idx;
  out += (static_cast<int64_t>(request_idx) * query_len * kv_heads + kv_head) *
         kGroupedVerifyHeads * kGroupedVerifyHeadDim;

  if constexpr (ROW_SEQLENS) {
    row_lengths += static_cast<int64_t>(request_idx) * query_len;
  }

  int total_kv = seq_lens[0];
  if constexpr (ROW_SEQLENS) {
    total_kv = 0;
    for (int i = 0; i < query_len; ++i)
      total_kv = max(total_kv, row_lengths[i]);
    // Padding may leave every partial unwritten. Never read stale workspace.
    if (row_lengths[token_idx] <= 0) {
      for (int d = threadIdx.x; d < kGroupedVerifyHeadDim; d += blockDim.x)
        out[(token_idx * kv_heads * kGroupedVerifyHeads + head_idx) *
                kGroupedVerifyHeadDim +
            d] = __float2half_rn(0.0f);
      return;
    }
  }
  const int active_splits =
      FP16_SHORT_SPLITS
          ? fp16_grouped_active_splits(total_kv, query_len, gridDim.z)
          : grouped_verify_active_splits<MAX_QUERY_TOKENS, SINGLE_QUERY>(
                total_kv);
  __shared__ float split_lse[Traits::kSplits];
  __shared__ float split_sum[ROW_SEQLENS ? Traits::kSplits : 1];
  __shared__ float split_weight[Traits::kSplits];
  __shared__ float final_inv_sum;

  if (threadIdx.x < Traits::kSplits) {
    const int64_t lse_idx =
        (static_cast<int64_t>(threadIdx.x) * MAX_QUERY_TOKENS + token_idx) *
            kGroupedVerifyHeads +
        head_idx;
    if constexpr (ROW_SEQLENS) {
      split_lse[threadIdx.x] =
          threadIdx.x < active_splits ? partial_lse[2 * lse_idx] : kXQANegInf;
      split_sum[threadIdx.x] =
          threadIdx.x < active_splits ? partial_lse[2 * lse_idx + 1] : 0.0f;
    } else {
      split_lse[threadIdx.x] =
          threadIdx.x < active_splits ? partial_lse[lse_idx] : kXQANegInf;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float max_lse = kXQANegInf;
    for (int split = 0; split < active_splits; ++split) {
      max_lse = fmaxf(max_lse, split_lse[split]);
    }
    float sum = 0.0f;
    for (int split = 0; split < active_splits; ++split) {
      if (split_lse[split] > -1.0e20f) {
        const float weight = __expf(fmaxf(split_lse[split] - max_lse, -80.0f));
        split_weight[split] = weight;
        if constexpr (ROW_SEQLENS) {
          sum = fmaf(weight, split_sum[split], sum);
        } else {
          sum += weight;
        }
      }
    }
    final_inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
  }
  __syncthreads();

  // Reuse each split's weight across output channels, preserving the serial
  // denominator and ordered FP32 accumulation.
  for (int d = threadIdx.x; d < kGroupedVerifyHeadDim; d += blockDim.x) {
    float accumulator = 0.0f;
    for (int split = 0; split < active_splits; ++split) {
      if (split_lse[split] > -1.0e20f) {
        const float weight = split_weight[split] * final_inv_sum;
        const int64_t partial_idx =
            (((static_cast<int64_t>(split) * MAX_QUERY_TOKENS + token_idx) *
                  kGroupedVerifyHeads +
              head_idx) *
                 kGroupedVerifyHeadDim +
             d);
        if constexpr (std::is_same_v<PARTIAL_T, float>) {
          accumulator = fmaf(weight, partial_out[partial_idx], accumulator);
        } else {
          accumulator =
              fmaf(weight, __half2float(partial_out[partial_idx]), accumulator);
        }
      }
    }
    out[(token_idx * kv_heads * kGroupedVerifyHeads + head_idx) *
            kGroupedVerifyHeadDim +
        d] = __float2half_rn(accumulator);
  }
}

template <int D, int PARTITION_SIZE, int SEQ_LEN_ROUTE = kXQARouteAllSeqLens,
          typename PARTIAL_T = __half>
__global__ void flash_attention_decode_reduce_kernel(
    const PARTIAL_T* __restrict__ tmp_out, const float* __restrict__ max_logits,
    const float* __restrict__ exp_sums, const int* __restrict__ seq_lens,
    const int* __restrict__ active_num_partitions, __half* __restrict__ out,
    const int batch_size, const int max_num_partitions, const int num_heads_q,
    const int64_t tmp_out_stride0, const int64_t tmp_out_stride1,
    const int64_t tmp_out_stride2, const int64_t stats_stride0,
    const int64_t stats_stride1, const int64_t out_stride0,
    const int64_t out_stride1, const int route_partition_size_begin,
    const int route_seq_len_begin, const int route_seq_len_end,
    const int route_seq_len_final) {
  const int batch_idx = blockIdx.x;
  const int head_idx = blockIdx.y;

  if (batch_idx >= batch_size || head_idx >= num_heads_q) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  if (!xqa_seq_len_route_active<SEQ_LEN_ROUTE>(seq_len, route_seq_len_begin,
                                               route_seq_len_end,
                                               route_seq_len_final)) {
    return;
  }
  int partition_size;
  if constexpr (PARTITION_SIZE == -1) {
    static_assert(SEQ_LEN_ROUTE == kXQARouteWaveLongSeqLens,
                  "Runtime wave partitions require the wave-long route");
    partition_size = seq_len < route_seq_len_end
                         ? 512
                         : (seq_len < route_seq_len_final ? 896 : 1664);
  } else if constexpr (PARTITION_SIZE == 0) {
    partition_size = seq_len < route_partition_size_begin ? 64 : 256;
  } else {
    partition_size = PARTITION_SIZE;
  }
  const int num_partitions =
      min(max_num_partitions, (seq_len + partition_size - 1) / partition_size);
  (void)active_num_partitions;

  if (seq_len <= 0 || num_partitions <= 0) {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      out[static_cast<int64_t>(batch_idx) * out_stride0 +
          static_cast<int64_t>(head_idx) * out_stride1 + d] = __float2half(0.f);
    }
    return;
  }

  extern __shared__ float shared_mem[];
  float* max_shared = shared_mem;
  float* weight_shared = shared_mem + max_num_partitions;

  float local_max = -1.0e20f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const int64_t stats_index =
        static_cast<int64_t>(batch_idx) * stats_stride0 +
        static_cast<int64_t>(head_idx) * stats_stride1 + i;
    const float m = max_logits[stats_index];
    max_shared[i] = m;
    local_max = fmaxf(local_max, m);
  }
  const float global_max = block_reduce_max<kWarpsPerBlock>(local_max);

  float local_sum = 0.f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const int64_t stats_index =
        static_cast<int64_t>(batch_idx) * stats_stride0 +
        static_cast<int64_t>(head_idx) * stats_stride1 + i;
    const float weight =
        exp_sums[stats_index] * __expf(max_shared[i] - global_max);
    weight_shared[i] = weight;
    local_sum += weight;
  }
  const float global_sum = block_reduce_sum<kWarpsPerBlock>(local_sum);
  const float inv_global_sum = global_sum > 0.f ? 1.f / global_sum : 0.f;
  __syncthreads();

  const int64_t out_base = static_cast<int64_t>(batch_idx) * out_stride0 +
                           static_cast<int64_t>(head_idx) * out_stride1;
  const int64_t tmp_out_base =
      static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
      static_cast<int64_t>(head_idx) * tmp_out_stride1;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int i = 0; i < num_partitions; ++i) {
      acc = fmaf(weight_shared[i],
                 static_cast<float>(
                     tmp_out[tmp_out_base +
                             static_cast<int64_t>(i) * tmp_out_stride2 + d]),
                 acc);
    }
    out[out_base + d] = __float2half(acc * inv_global_sum);
  }
}

// This separates only the cross-partition reducer. The stats kernel preserves
// the original block-wide max/sum tree, and each output dimension retains its
// original ascending-partition FMA order.
template <int PARTITION_SIZE, int GROUP_SIZE, bool PADDED_SMEM, int NUM_THREADS,
          int MIN_BLOCKS_PER_SM>
__global__ void __launch_bounds__(NUM_THREADS, MIN_BLOCKS_PER_SM)
    flash_attention_decode_xqa_tc_qk_softmax_staged_kernel_256_wide(
        const __half* __restrict__ q, const __half* __restrict__ k_cache,
        __half* __restrict__ probabilities, float* __restrict__ max_logits,
        float* __restrict__ exp_sums, float* __restrict__ online_rescales,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int* __restrict__ active_num_partitions, const int batch_size,
        const int max_num_blocks, const int max_num_partitions,
        const int num_heads_q, const int num_heads_kv, const int block_size,
        const int64_t q_stride0, const int64_t q_stride1,
        const int64_t probability_stride0, const int64_t probability_stride1,
        const int64_t probability_stride2, const int64_t stats_stride0,
        const int64_t stats_stride1, const int64_t online_rescale_stride0,
        const int64_t online_rescale_stride1, const int64_t k_block_stride,
        const int64_t k_token_stride, const int64_t k_head_stride,
        const float softmax_scale) {
  constexpr int D = 256;
  constexpr int WMMA_M = 8;
  constexpr int WMMA_N = 32;
  constexpr int WMMA_K = 16;
  constexpr int kPanelDim = kXQATCStride;
  constexpr int kNumPanels = D / kPanelDim;
  using SmemLayout = XQATCSmem256WideLayout<PADDED_SMEM>;
  constexpr int q_global_stride_uint4 = D / 8;
  constexpr int q_smem_stride_uint4 = SmemLayout::kQStride / 8;
  constexpr int kv_smem_stride_uint4 = SmemLayout::kKVStride / 8;
  constexpr int panel_d_stride_uint4 = kPanelDim / 8;
  static_assert(GROUP_SIZE == 6,
                "Staged D=256 TC XQA is specialized for q_per_kv=6");
  static_assert(NUM_THREADS >= GROUP_SIZE * kWarpSize,
                "Each XQA query head requires one softmax warp");

  const int batch_idx = blockIdx.x;
  const int kv_head_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;
  if (batch_idx >= batch_size || kv_head_idx >= num_heads_kv ||
      partition_idx >= max_num_partitions) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  const int start_token_idx = partition_idx * PARTITION_SIZE;
  if (seq_len <= 0 || start_token_idx >= seq_len) {
    return;
  }
  const int runtime_num_partitions = active_num_partitions[0];
  const int seq_num_partitions =
      (seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE;
  const int effective_num_partitions =
      min(max_num_partitions, max(runtime_num_partitions, seq_num_partitions));
  if (partition_idx >= effective_num_partitions) {
    return;
  }

  const int q_head_base = kv_head_idx * GROUP_SIZE;
  if (q_head_base + GROUP_SIZE > num_heads_q) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int part_tokens = min(PARTITION_SIZE, seq_len - start_token_idx);
  const int num_k_tiles = (part_tokens + kXQATCBlockN - 1) / kXQATCBlockN;
  const int* block_table_seq = block_table + batch_idx * max_num_blocks;

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<SmemLayout*>(smem_raw);
  __half* sQ = smem.q;
  __half* sK = smem.reuse_kv.k;
  float* sS = smem.reuse_sp.s;
  __half* sP = smem.reuse_sp.p;
  float row_max_reg = kXQANegInf;
  float row_sum_reg = 0.f;
  float row_rescale_reg = 1.f;

  const uint4* q_vec = reinterpret_cast<const uint4*>(q);
  uint4* sQ_vec = reinterpret_cast<uint4*>(sQ);
  for (int idx = tid; idx < GROUP_SIZE * q_global_stride_uint4;
       idx += NUM_THREADS) {
    const int row = idx / q_global_stride_uint4;
    const int vec_col = idx % q_global_stride_uint4;
    const int64_t q_offset =
        static_cast<int64_t>(batch_idx) * q_stride0 +
        static_cast<int64_t>(q_head_base + row) * q_stride1;
    sQ_vec[row * q_smem_stride_uint4 + vec_col] =
        __ldg(&q_vec[q_offset / 8 + vec_col]);
  }
  for (int idx = tid;
       idx < (kXQATC256WideBlockM - GROUP_SIZE) * q_global_stride_uint4;
       idx += NUM_THREADS) {
    const int row = GROUP_SIZE + idx / q_global_stride_uint4;
    const int vec_col = idx % q_global_stride_uint4;
    sQ_vec[row * q_smem_stride_uint4 + vec_col] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  for (int block_n = 0; block_n < num_k_tiles; ++block_n) {
    const int tile_token_start = start_token_idx + block_n * kXQATCBlockN;
    const int valid_k_rows =
        min(kXQATCBlockN, part_tokens - block_n * kXQATCBlockN);
    const int start_page = tile_token_start / block_size;
    const int tile_page_offset = tile_token_start - start_page * block_size;
    const int page_count =
        (tile_page_offset + valid_k_rows + block_size - 1) / block_size;

    for (int idx = tid; idx < page_count; idx += NUM_THREADS) {
      smem.page_ids[idx] = __ldg(&block_table_seq[start_page + idx]);
    }
    __syncthreads();

    volta::fragment<volta::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                    volta::row_major>
        qk_a_frag;
    volta::fragment<volta::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                    volta::col_major>
        qk_b_frag;
    volta::fragment<volta::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
        qk_acc_frag;
    if (warp_id < (kXQATCBlockN / WMMA_N)) {
      volta::fill_fragment(qk_acc_frag, 0.0f);
    }

    for (int panel_idx = 0; panel_idx < kNumPanels; ++panel_idx) {
      const int panel_offset = panel_idx * kPanelDim;
      for (int idx = tid; idx < valid_k_rows * panel_d_stride_uint4;
           idx += NUM_THREADS) {
        const int row = idx / panel_d_stride_uint4;
        const int vec_col = idx % panel_d_stride_uint4;
        const int token_offset = tile_page_offset + row;
        const int physical_block = smem.page_ids[token_offset / block_size];
        const int block_offset = token_offset % block_size;
        const int64_t physical_offset_half_elements =
            static_cast<int64_t>(physical_block) * k_block_stride +
            static_cast<int64_t>(block_offset) * k_token_stride +
            static_cast<int64_t>(kv_head_idx) * k_head_stride + panel_offset;
        const uint4* k_vec = reinterpret_cast<const uint4*>(k_cache);
        reinterpret_cast<uint4*>(sK)[row * kv_smem_stride_uint4 + vec_col] =
            __ldg(&k_vec[physical_offset_half_elements / 8 + vec_col]);
      }
      for (int idx = tid + valid_k_rows * panel_d_stride_uint4;
           idx < kXQATCBlockN * panel_d_stride_uint4; idx += NUM_THREADS) {
        reinterpret_cast<uint4*>(sK)[idx] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      if (warp_id < (kXQATCBlockN / WMMA_N)) {
        const int tile_n = warp_id * WMMA_N;
#pragma unroll
        for (int k_tile = 0; k_tile < (kPanelDim / WMMA_K); ++k_tile) {
          const int k_offset = k_tile * WMMA_K;
          volta::load_matrix_sync(qk_a_frag, sQ + panel_offset + k_offset,
                                  SmemLayout::kQStride);
          volta::load_matrix_sync(
              qk_b_frag, sK + tile_n * SmemLayout::kKVStride + k_offset,
              SmemLayout::kKVStride);
          volta::mma_sync(qk_acc_frag, qk_a_frag, qk_b_frag, qk_acc_frag);
        }
      }
      __syncthreads();
    }

    if (warp_id < (kXQATCBlockN / WMMA_N)) {
#pragma unroll
      for (int i = 0; i < qk_acc_frag.num_elements; ++i) {
        qk_acc_frag.x[i] *= softmax_scale;
      }
      volta::store_matrix_sync(sS + warp_id * WMMA_N, qk_acc_frag, kXQATCBlockN,
                               volta::mem_row_major);
    }
    __syncthreads();

    if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
      const int row = tid / kXQATC256WideThreadsPerRow;
      const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
      const unsigned mask = 0xffffffffu;
      float* sS_row_f = sS + row * kXQATCBlockN;
      __half* sP_row_h = sP + row * kXQATCBlockN;
      const int vec_cols = valid_k_rows >> 2;
      const int tail_start = vec_cols << 2;
      const int vec_col = thread_in_row;

      float thread_max = kXQANegInf;
      __half2 packed_exp0 = __float22half2_rn(make_float2(0.f, 0.f));
      __half2 packed_exp1 = __float22half2_rn(make_float2(0.f, 0.f));
      if (vec_col < vec_cols) {
        const float4 v4 = reinterpret_cast<float4*>(sS_row_f)[vec_col];
        thread_max =
            fmaxf(thread_max, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
      }
#pragma unroll
      for (int c = tail_start + thread_in_row; c < valid_k_rows;
           c += kXQATC256WideThreadsPerRow) {
        thread_max = fmaxf(thread_max, sS_row_f[c]);
      }
#pragma unroll
      for (int o = kXQATC256WideThreadsPerRow / 2; o > 0; o >>= 1) {
        thread_max =
            fmaxf(thread_max, __shfl_down_sync(mask, thread_max, o, kWarpSize));
      }

      const float row_max = __shfl_sync(mask, thread_max, 0, kWarpSize);
      const float old_max = __shfl_sync(mask, row_max_reg, 0, kWarpSize);
      const float new_max = fmaxf(old_max, row_max);
      const float exp_diff = __expf(old_max - new_max);

      float thread_sum = 0.f;
      if (vec_col < vec_cols) {
        const float4 v4 = reinterpret_cast<float4*>(sS_row_f)[vec_col];
        const float e0 = __expf(fmaxf(v4.x - new_max, -80.0f));
        const float e1 = __expf(fmaxf(v4.y - new_max, -80.0f));
        const float e2 = __expf(fmaxf(v4.z - new_max, -80.0f));
        const float e3 = __expf(fmaxf(v4.w - new_max, -80.0f));
        thread_sum += (e0 + e1) + (e2 + e3);
        packed_exp0 = __float22half2_rn(make_float2(e0, e1));
        packed_exp1 = __float22half2_rn(make_float2(e2, e3));
      }
#pragma unroll
      for (int c = tail_start + thread_in_row; c < kXQATCBlockN;
           c += kXQATC256WideThreadsPerRow) {
        const float v = (c < valid_k_rows) ? sS_row_f[c] : kXQANegInf;
        const float e = __expf(fmaxf(v - new_max, -80.0f));
        thread_sum += (c < valid_k_rows) ? e : 0.0f;
        sP_row_h[c] =
            (c < valid_k_rows) ? __float2half_rn(e) : __float2half(0.f);
      }
#pragma unroll
      for (int o = kXQATC256WideThreadsPerRow / 2; o > 0; o >>= 1) {
        thread_sum += __shfl_down_sync(mask, thread_sum, o, kWarpSize);
      }

      const float row_sum = __shfl_sync(mask, thread_sum, 0, kWarpSize);
      const float old_sum = __shfl_sync(mask, row_sum_reg, 0, kWarpSize);
      if (thread_in_row == 0) {
        row_sum_reg = exp_diff * old_sum + row_sum;
        row_max_reg = new_max;
      }
      if (block_n > 0) {
        row_rescale_reg = exp_diff;
      }

      __half2* sP_half2 = reinterpret_cast<__half2*>(sP_row_h);
      if (vec_col < vec_cols) {
        const int base_offset = vec_col * 2;
        sP_half2[base_offset] = packed_exp0;
        sP_half2[base_offset + 1] = packed_exp1;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < GROUP_SIZE * valid_k_rows; idx += NUM_THREADS) {
      const int row = idx / valid_k_rows;
      const int token = idx % valid_k_rows;
      const int head_idx = q_head_base + row;
      __half* probability_ptr =
          probabilities +
          static_cast<int64_t>(batch_idx) * probability_stride0 +
          static_cast<int64_t>(head_idx) * probability_stride1 +
          static_cast<int64_t>(partition_idx) * probability_stride2 +
          block_n * kXQATCBlockN + token;
      *probability_ptr = sP[row * kXQATCBlockN + token];
    }
    __syncthreads();
  }

  if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
    const int row = tid / kXQATC256WideThreadsPerRow;
    const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
    if (thread_in_row == 0) {
      const int head_idx = q_head_base + row;
      const int64_t stats_index =
          static_cast<int64_t>(batch_idx) * stats_stride0 +
          static_cast<int64_t>(head_idx) * stats_stride1 + partition_idx;
      max_logits[stats_index] = row_max_reg;
      exp_sums[stats_index] = row_sum_reg;
      online_rescales[static_cast<int64_t>(batch_idx) * online_rescale_stride0 +
                      static_cast<int64_t>(head_idx) * online_rescale_stride1 +
                      partition_idx] = row_rescale_reg;
    }
  }
}

template <int PARTITION_SIZE, int GROUP_SIZE, bool PADDED_SMEM, int NUM_THREADS,
          int MIN_BLOCKS_PER_SM>
__global__ void __launch_bounds__(NUM_THREADS, MIN_BLOCKS_PER_SM)
    flash_attention_decode_xqa_tc_pv_staged_kernel_256_wide(
        const __half* __restrict__ v_cache, const __half* probabilities,
        __half* tmp_out, const float* __restrict__ exp_sums,
        const float* __restrict__ online_rescales,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int* __restrict__ active_num_partitions, const int batch_size,
        const int max_num_blocks, const int max_num_partitions,
        const int num_heads_q, const int num_heads_kv, const int block_size,
        const int64_t tmp_out_stride0, const int64_t tmp_out_stride1,
        const int64_t tmp_out_stride2, const int64_t stats_stride0,
        const int64_t stats_stride1, const int64_t online_rescale_stride0,
        const int64_t online_rescale_stride1, const int64_t v_block_stride,
        const int64_t v_token_stride, const int64_t v_head_stride) {
  constexpr int D = 256;
  constexpr int kPanelDim = kXQATCStride;
  constexpr int kNumPanels = D / kPanelDim;
  constexpr int kAccumsPerThread = D / kWarpSize;
  using SmemLayout = XQATCStagedPVSmem256Wide<PADDED_SMEM>;
  constexpr int kv_smem_stride_uint4 = SmemLayout::kKVStride / 8;
  constexpr int panel_d_stride_uint4 = kPanelDim / 8;
  static_assert(GROUP_SIZE == 6,
                "Staged D=256 TC XQA is specialized for q_per_kv=6");
  static_assert(NUM_THREADS >= GROUP_SIZE * kWarpSize,
                "Each XQA query head requires one PV warp");

  const int batch_idx = blockIdx.x;
  const int kv_head_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;
  if (batch_idx >= batch_size || kv_head_idx >= num_heads_kv ||
      partition_idx >= max_num_partitions) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  const int start_token_idx = partition_idx * PARTITION_SIZE;
  if (seq_len <= 0 || start_token_idx >= seq_len) {
    return;
  }
  const int runtime_num_partitions = active_num_partitions[0];
  const int seq_num_partitions =
      (seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE;
  const int effective_num_partitions =
      min(max_num_partitions, max(runtime_num_partitions, seq_num_partitions));
  if (partition_idx >= effective_num_partitions) {
    return;
  }

  const int q_head_base = kv_head_idx * GROUP_SIZE;
  if (q_head_base + GROUP_SIZE > num_heads_q) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane_id = tid % kWarpSize;
  const int part_tokens = min(PARTITION_SIZE, seq_len - start_token_idx);
  const int num_k_tiles = (part_tokens + kXQATCBlockN - 1) / kXQATCBlockN;
  const int* block_table_seq = block_table + batch_idx * max_num_blocks;
  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<SmemLayout*>(smem_raw);
  __half* sV = smem.v;
  float out_acc[kAccumsPerThread];
#pragma unroll
  for (int i = 0; i < kAccumsPerThread; ++i) {
    out_acc[i] = 0.f;
  }

  for (int block_n = 0; block_n < num_k_tiles; ++block_n) {
    const int tile_token_start = start_token_idx + block_n * kXQATCBlockN;
    const int valid_k_rows =
        min(kXQATCBlockN, part_tokens - block_n * kXQATCBlockN);
    const int start_page = tile_token_start / block_size;
    const int tile_page_offset = tile_token_start - start_page * block_size;
    const int page_count =
        (tile_page_offset + valid_k_rows + block_size - 1) / block_size;
    for (int idx = tid; idx < page_count; idx += NUM_THREADS) {
      smem.page_ids[idx] = __ldg(&block_table_seq[start_page + idx]);
    }
    __syncthreads();

    if (block_n > 0 && tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
      const int row = tid / kXQATC256WideThreadsPerRow;
      const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
      float rescale = 1.f;
      if (thread_in_row == 0) {
        const int head_idx = q_head_base + row;
        rescale = online_rescales[static_cast<int64_t>(batch_idx) *
                                      online_rescale_stride0 +
                                  static_cast<int64_t>(head_idx) *
                                      online_rescale_stride1 +
                                  partition_idx];
      }
      rescale = __shfl_sync(0xffffffffu, rescale, 0, kWarpSize);
#pragma unroll
      for (int i = 0; i < kAccumsPerThread; ++i) {
        out_acc[i] *= rescale;
      }
    }

    for (int panel_idx = 0; panel_idx < kNumPanels; ++panel_idx) {
      const int panel_offset = panel_idx * kPanelDim;
      for (int v_tile_start = 0; v_tile_start < valid_k_rows;
           v_tile_start += kXQATCStagedPVTileRows) {
        const int valid_v_rows =
            min(kXQATCStagedPVTileRows, valid_k_rows - v_tile_start);
        for (int idx = tid; idx < valid_v_rows * panel_d_stride_uint4;
             idx += NUM_THREADS) {
          const int row = idx / panel_d_stride_uint4;
          const int vec_col = idx % panel_d_stride_uint4;
          const int token_offset = tile_page_offset + v_tile_start + row;
          const int physical_block = smem.page_ids[token_offset / block_size];
          const int block_offset = token_offset % block_size;
          const int64_t physical_offset_half_elements =
              static_cast<int64_t>(physical_block) * v_block_stride +
              static_cast<int64_t>(block_offset) * v_token_stride +
              static_cast<int64_t>(kv_head_idx) * v_head_stride + panel_offset;
          const uint4* v_vec = reinterpret_cast<const uint4*>(v_cache);
          reinterpret_cast<uint4*>(sV)[row * kv_smem_stride_uint4 + vec_col] =
              __ldg(&v_vec[physical_offset_half_elements / 8 + vec_col]);
        }
        for (int idx = tid + valid_v_rows * panel_d_stride_uint4;
             idx < kXQATCStagedPVTileRows * panel_d_stride_uint4;
             idx += NUM_THREADS) {
          reinterpret_cast<uint4*>(sV)[idx] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
          const int row = tid / kXQATC256WideThreadsPerRow;
          const int head_idx = q_head_base + row;
          const __half* probability_ptr =
              probabilities +
              static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
              static_cast<int64_t>(head_idx) * tmp_out_stride1 +
              static_cast<int64_t>(partition_idx) * tmp_out_stride2 +
              block_n * kXQATCBlockN + v_tile_start;
#pragma unroll
          for (int token = 0; token < kXQATCStagedPVTileRows; ++token) {
            if (token >= valid_v_rows) {
              break;
            }
            float prob = 0.f;
            if (lane_id == 0) {
              prob = __half2float(probability_ptr[token]);
            }
            prob = __shfl_sync(0xffffffffu, prob, 0, kWarpSize);
            const __half* sV_row = sV + token * SmemLayout::kKVStride;
#pragma unroll
            for (int d_iter = 0; d_iter < (kPanelDim / kWarpSize); ++d_iter) {
              const int local_d = lane_id + d_iter * kWarpSize;
              const int acc_idx = panel_idx * (kPanelDim / kWarpSize) + d_iter;
              out_acc[acc_idx] =
                  fmaf(prob, __half2float(sV_row[local_d]), out_acc[acc_idx]);
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid < GROUP_SIZE * kXQATC256WideThreadsPerRow) {
    const int row = tid / kXQATC256WideThreadsPerRow;
    const int thread_in_row = tid % kXQATC256WideThreadsPerRow;
    const int head_idx = q_head_base + row;
    const float row_sum =
        exp_sums[static_cast<int64_t>(batch_idx) * stats_stride0 +
                 static_cast<int64_t>(head_idx) * stats_stride1 +
                 partition_idx];
    const float inv_row_sum = row_sum > 0.f ? 1.f / row_sum : 0.f;
    __half* tmp_out_ptr = tmp_out +
                          static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
                          static_cast<int64_t>(head_idx) * tmp_out_stride1 +
                          static_cast<int64_t>(partition_idx) * tmp_out_stride2;
    for (int d = thread_in_row; d < D; d += kXQATC256WideThreadsPerRow) {
      tmp_out_ptr[d] = __float2half(out_acc[d / kWarpSize] * inv_row_sum);
    }
  }
}

template <int PARTITION_SIZE, int SEQ_LEN_ROUTE = kXQARouteAllSeqLens>
__global__ void flash_attention_decode_xqa_reduce_stats_kernel(
    float* __restrict__ max_logits, float* __restrict__ exp_sums,
    const int* __restrict__ seq_lens, const int batch_size,
    const int max_num_partitions, const int num_heads_q,
    const int64_t stats_stride0, const int64_t stats_stride1,
    const int route_seq_len_begin, const int route_seq_len_end,
    const int route_seq_len_final) {
  const int batch_idx = blockIdx.x;
  const int head_idx = blockIdx.y;
  if (batch_idx >= batch_size || head_idx >= num_heads_q) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  if (!xqa_seq_len_route_active<SEQ_LEN_ROUTE>(seq_len, route_seq_len_begin,
                                               route_seq_len_end,
                                               route_seq_len_final)) {
    return;
  }
  const int partition_size =
      PARTITION_SIZE == 0
          ? xqa_sawtooth_partition_size(seq_len, route_seq_len_begin,
                                        route_seq_len_end, route_seq_len_final)
          : PARTITION_SIZE;
  const int num_partitions =
      min(max_num_partitions, (seq_len + partition_size - 1) / partition_size);
  if (seq_len <= 0 || num_partitions <= 0) {
    return;
  }

  extern __shared__ float max_shared[];
  const int64_t stats_base = static_cast<int64_t>(batch_idx) * stats_stride0 +
                             static_cast<int64_t>(head_idx) * stats_stride1;

  float local_max = -1.0e20f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const float m = max_logits[stats_base + i];
    max_shared[i] = m;
    local_max = fmaxf(local_max, m);
  }
  const float global_max = block_reduce_max<kWarpsPerBlock>(local_max);

  float local_sum = 0.f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const float weight =
        exp_sums[stats_base + i] * __expf(max_shared[i] - global_max);
    max_logits[stats_base + i] = weight;
    local_sum += weight;
  }
  const float global_sum = block_reduce_sum<kWarpsPerBlock>(local_sum);
  if (threadIdx.x == 0) {
    // The partition sum is dead after weights have been materialized.
    exp_sums[stats_base] = global_sum;
  }
}

template <int D, int PARTITION_SIZE, int D_TILE,
          int SEQ_LEN_ROUTE = kXQARouteAllSeqLens>
__global__ void flash_attention_decode_xqa_reduce_output_kernel(
    const __half* __restrict__ tmp_out, const float* __restrict__ weights,
    const float* __restrict__ global_sums, const int* __restrict__ seq_lens,
    __half* __restrict__ out, const int batch_size,
    const int max_num_partitions, const int num_heads_q,
    const int64_t tmp_out_stride0, const int64_t tmp_out_stride1,
    const int64_t tmp_out_stride2, const int64_t stats_stride0,
    const int64_t stats_stride1, const int64_t out_stride0,
    const int64_t out_stride1, const int route_seq_len_begin,
    const int route_seq_len_end, const int route_seq_len_final) {
  static_assert(D_TILE > 0 && D_TILE <= kWarpSize,
                "Split-reduce dimension tile must fit in one warp");
  const int batch_idx = blockIdx.x;
  const int head_idx = blockIdx.y;
  const int d = blockIdx.z * D_TILE + threadIdx.x;
  if (batch_idx >= batch_size || head_idx >= num_heads_q || d >= D) {
    return;
  }

  const int64_t out_index = static_cast<int64_t>(batch_idx) * out_stride0 +
                            static_cast<int64_t>(head_idx) * out_stride1 + d;
  const int seq_len = seq_lens[batch_idx];
  if (!xqa_seq_len_route_active<SEQ_LEN_ROUTE>(seq_len, route_seq_len_begin,
                                               route_seq_len_end,
                                               route_seq_len_final)) {
    return;
  }
  const int partition_size =
      PARTITION_SIZE == 0
          ? xqa_sawtooth_partition_size(seq_len, route_seq_len_begin,
                                        route_seq_len_end, route_seq_len_final)
          : PARTITION_SIZE;
  const int num_partitions =
      min(max_num_partitions, (seq_len + partition_size - 1) / partition_size);
  if (seq_len <= 0 || num_partitions <= 0) {
    out[out_index] = __float2half(0.f);
    return;
  }

  const int64_t stats_base = static_cast<int64_t>(batch_idx) * stats_stride0 +
                             static_cast<int64_t>(head_idx) * stats_stride1;
  const int64_t tmp_out_base =
      static_cast<int64_t>(batch_idx) * tmp_out_stride0 +
      static_cast<int64_t>(head_idx) * tmp_out_stride1;
  const float global_sum = global_sums[stats_base];
  const float inv_global_sum = global_sum > 0.f ? 1.f / global_sum : 0.f;

  float acc = 0.f;
  for (int i = 0; i < num_partitions; ++i) {
    acc = fmaf(
        weights[stats_base + i],
        __half2float(tmp_out[tmp_out_base +
                             static_cast<int64_t>(i) * tmp_out_stride2 + d]),
        acc);
  }
  out[out_index] = __float2half(acc * inv_global_sum);
}

template <int D, int PARTITION_SIZE, int KV_DTYPE>
__global__ void flash_attention_decode_qk_scores_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ seq_lens,
    float* __restrict__ scores, const int batch_size, const int max_num_blocks,
    const int max_num_partitions, const int num_heads_q, const int num_heads_kv,
    const int block_size, const int64_t q_stride0, const int64_t q_stride1,
    const int64_t scores_stride0, const int64_t scores_stride1,
    const int64_t scores_stride2, const int64_t k_block_stride,
    const int64_t k_token_stride, const int64_t k_head_stride,
    const float softmax_scale, const float k_scale) {
  const int batch_idx = blockIdx.x;
  const int head_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;

  if (batch_idx >= batch_size || head_idx >= num_heads_q ||
      partition_idx >= max_num_partitions) {
    return;
  }

  const int seq_len = seq_lens[batch_idx];
  const int start_token_idx = partition_idx * PARTITION_SIZE;
  if (seq_len <= 0 || start_token_idx >= seq_len) {
    return;
  }

  const int part_tokens = min(PARTITION_SIZE, seq_len - start_token_idx);
  const int q_per_kv = num_heads_q / num_heads_kv;
  const int kv_head_idx = head_idx / q_per_kv;
  const int lane = threadIdx.x % kWarpSize;
  const int warp_idx = threadIdx.x / kWarpSize;
  const float score_scale = KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16
                                ? softmax_scale
                                : softmax_scale * k_scale;

  __shared__ __half q_shared[D];
  __shared__ int block_idx_shared[PARTITION_SIZE];
  __shared__ int block_offset_shared[PARTITION_SIZE];

  const __half* q_ptr = q + static_cast<int64_t>(batch_idx) * q_stride0 +
                        static_cast<int64_t>(head_idx) * q_stride1;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    q_shared[d] = q_ptr[d];
  }
  for (int i = threadIdx.x; i < part_tokens; i += blockDim.x) {
    const int token_idx = start_token_idx + i;
    const int logical_block = token_idx / block_size;
    block_idx_shared[i] =
        block_table[batch_idx * max_num_blocks + logical_block];
    block_offset_shared[i] = token_idx - logical_block * block_size;
  }
  __syncthreads();

  const int64_t score_base =
      static_cast<int64_t>(batch_idx) * scores_stride0 +
      static_cast<int64_t>(head_idx) * scores_stride1 +
      static_cast<int64_t>(partition_idx) * scores_stride2;
  for (int token_local = warp_idx; token_local < part_tokens;
       token_local += kWarpsPerBlock) {
    const int physical_block = block_idx_shared[token_local];
    const int block_offset = block_offset_shared[token_local];
    const int64_t k_index =
        static_cast<int64_t>(physical_block) * k_block_stride +
        static_cast<int64_t>(block_offset) * k_token_stride +
        static_cast<int64_t>(kv_head_idx) * k_head_stride;

    float score = dot_qk_cache<D, KV_DTYPE>(q_shared, k_cache, k_index, lane);
    if (lane == 0) {
      scores[score_base + token_local] = score * score_scale;
    }
  }
}

template <int D, int PARTITION_SIZE, int KV_DTYPE,
          int SEQ_LEN_ROUTE = kXQARouteAllSeqLens, typename PARTIAL_T = __half>
void launch_flash_attention_decode_paged(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor& out, const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& tmp_out, at::Tensor& max_logits, at::Tensor& exp_sums,
    const at::Tensor& active_num_partitions, const float softmax_scale,
    const int launch_num_partitions, const float k_scale, const float v_scale,
    const int window_size_left, const int window_size_right,
    cudaStream_t stream, const int route_seq_len_begin = 0,
    const int route_seq_len_end = 0, const int route_seq_len_final = 0,
    const bool launch_reduce = true, const int* anchor_lens = nullptr,
    const int anchored_window = 0) {
  const int batch_size = q.size(0);
  const int num_heads_q = q.size(1);
  const int num_heads_kv = k_cache.size(2);
  const int block_size = k_cache.size(1);
  const int max_num_blocks = block_table.size(1);
  const int max_num_partitions = launch_num_partitions;

  const dim3 partition_grid(batch_size, num_heads_q, max_num_partitions);
  const dim3 reduce_grid(batch_size, num_heads_q, 1);
  const dim3 block(kThreadsPerBlock);
  const size_t reduce_shared_mem =
      static_cast<size_t>(2 * max_num_partitions) * sizeof(float);

  const bool use_anchored = anchor_lens != nullptr && anchored_window > 0;
  // Second kernel version: the anchored decode-window mask is a separate
  // template instantiation, generated only for the fp16-KV configuration;
  // the non-anchored instantiations stay untouched.
  const auto launch_partition = [&](auto anchored_tag) {
    constexpr bool kAnchored = decltype(anchored_tag)::value;
    flash_attention_decode_partition_kernel<D, PARTITION_SIZE, KV_DTYPE,
                                            SEQ_LEN_ROUTE, kAnchored, PARTIAL_T>
        <<<partition_grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            k_cache.data_ptr(), v_cache.data_ptr(),
            reinterpret_cast<PARTIAL_T*>(tmp_out.data_ptr()),
            max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
            block_table.data_ptr<int>(), seq_lens.data_ptr<int>(),
            active_num_partitions.data_ptr<int>(), batch_size, max_num_blocks,
            max_num_partitions, num_heads_q, num_heads_kv, block_size,
            q.stride(0), q.stride(1), tmp_out.stride(0), tmp_out.stride(1),
            tmp_out.stride(2), max_logits.stride(0), max_logits.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            softmax_scale, k_scale, v_scale, window_size_left,
            window_size_right, route_seq_len_begin, route_seq_len_end,
            route_seq_len_final, anchor_lens, anchored_window);
  };
  if constexpr (KV_DTYPE == flash_v100::KV_CACHE_DTYPE_FP16) {
    if (use_anchored) {
      launch_partition(std::true_type{});
    } else {
      launch_partition(std::false_type{});
    }
  } else {
    TORCH_CHECK(!use_anchored,
                "anchored decode window requires an fp16 KV cache");
    launch_partition(std::false_type{});
  }

  if (!launch_reduce) {
    return;
  }

  flash_attention_decode_reduce_kernel<D, PARTITION_SIZE, kXQARouteAllSeqLens,
                                       PARTIAL_T>
      <<<reduce_grid, block, reduce_shared_mem, stream>>>(
          reinterpret_cast<const PARTIAL_T*>(tmp_out.data_ptr()),
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          seq_lens.data_ptr<int>(), active_num_partitions.data_ptr<int>(),
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()), batch_size,
          max_num_partitions, num_heads_q, tmp_out.stride(0), tmp_out.stride(1),
          tmp_out.stride(2), max_logits.stride(0), max_logits.stride(1),
          out.stride(0), out.stride(1), 0, 0, 0, 0);
}

template <int PARTITION_SIZE, int SEQ_LEN_ROUTE = kXQARouteAllSeqLens>
void launch_flash_attention_decode_xqa_split_reduce(
    at::Tensor& out, const at::Tensor& seq_lens, const at::Tensor& tmp_out,
    at::Tensor& max_logits, at::Tensor& exp_sums,
    const int launch_num_partitions, const int dim_tile, cudaStream_t stream,
    const int route_seq_len_begin = 0, const int route_seq_len_end = 0,
    const int route_seq_len_final = 0) {
  const int batch_size = out.size(0);
  const int num_heads_q = out.size(1);
  const dim3 stats_grid(batch_size, num_heads_q, 1);
  const dim3 stats_block(kThreadsPerBlock);
  const size_t stats_shared_mem =
      static_cast<size_t>(launch_num_partitions) * sizeof(float);
  flash_attention_decode_xqa_reduce_stats_kernel<PARTITION_SIZE, SEQ_LEN_ROUTE>
      <<<stats_grid, stats_block, stats_shared_mem, stream>>>(
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          seq_lens.data_ptr<int>(), batch_size, launch_num_partitions,
          num_heads_q, max_logits.stride(0), max_logits.stride(1),
          route_seq_len_begin, route_seq_len_end, route_seq_len_final);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

#define LAUNCH_SPLIT_REDUCE_OUTPUT(D_TILE)                                   \
  do {                                                                       \
    const dim3 output_grid(batch_size, num_heads_q,                          \
                           (256 + D_TILE - 1) / D_TILE);                     \
    const dim3 output_block(D_TILE);                                         \
    flash_attention_decode_xqa_reduce_output_kernel<256, PARTITION_SIZE,     \
                                                    D_TILE, SEQ_LEN_ROUTE>   \
        <<<output_grid, output_block, 0, stream>>>(                          \
            reinterpret_cast<const __half*>(tmp_out.data_ptr<at::Half>()),   \
            max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),        \
            seq_lens.data_ptr<int>(),                                        \
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), batch_size, \
            launch_num_partitions, num_heads_q, tmp_out.stride(0),           \
            tmp_out.stride(1), tmp_out.stride(2), max_logits.stride(0),      \
            max_logits.stride(1), out.stride(0), out.stride(1),              \
            route_seq_len_begin, route_seq_len_end, route_seq_len_final);    \
  } while (0)

  switch (dim_tile) {
    case 16:
      LAUNCH_SPLIT_REDUCE_OUTPUT(16);
      break;
    case 32:
      LAUNCH_SPLIT_REDUCE_OUTPUT(32);
      break;
    default:
      LAUNCH_SPLIT_REDUCE_OUTPUT(8);
      break;
  }
#undef LAUNCH_SPLIT_REDUCE_OUTPUT
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int PARTITION_SIZE, int GROUP_SIZE, bool PADDED_SMEM,
          int NUM_THREADS = kXQATC256WideThreads, int MIN_BLOCKS_PER_SM = 1,
          int BLOCK_SIZE = 0, bool CONTIGUOUS_HKV1_LAYOUT = false,
          bool ALIGNED_PADDED_SMEM = false,
          int SEQ_LEN_ROUTE = kXQARouteAllSeqLens, bool QK_SW_PIPELINE = false,
          bool PARTITION_PAGE_IDS = false, bool FP8_PAIR_LOAD = false,
          int KV_DTYPE_OVERRIDE = -1, bool E4M3_SHARED_LUT = false>
void launch_flash_attention_decode_paged_xqa_tc_256_wide(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor& out, const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& tmp_out, at::Tensor& max_logits, at::Tensor& exp_sums,
    const at::Tensor& active_num_partitions, const float softmax_scale,
    const float k_scale, const float v_scale, const int launch_num_partitions,
    const bool use_split_reduce, const int split_reduce_dim_tile,
    cudaStream_t stream, const int route_seq_len_begin = 0,
    const int route_seq_len_end = 0, const int route_seq_len_final = 0,
    const bool launch_reduce = true) {
  static_assert(!E4M3_SHARED_LUT ||
                    KV_DTYPE_OVERRIDE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3,
                "The shared conversion LUT requires an E4M3 specialization");
  const int batch_size = q.size(0);
  const int num_heads_q = q.size(1);
  const int num_heads_kv = k_cache.size(2);
  const int max_num_blocks = block_table.size(1);
  const dim3 partition_grid(batch_size, num_heads_kv, launch_num_partitions);
  using SmemLayout = std::conditional_t<
      QK_SW_PIPELINE,
      XQATCQKPipelineSmem256WideLayout<PADDED_SMEM, ALIGNED_PADDED_SMEM>,
      XQATCSmem256WideLayout<PADDED_SMEM, ALIGNED_PADDED_SMEM>>;
  const size_t shared_mem =
      sizeof(SmemLayout) + (E4M3_SHARED_LUT ? 256 * sizeof(uint16_t) : 0);
#define LAUNCH_XQA_PARTITION(KV_DTYPE)                                         \
  do {                                                                         \
    auto partition_kernel =                                                    \
        (void*)flash_attention_decode_xqa_tc_partition_kernel_256_wide<        \
            PARTITION_SIZE, GROUP_SIZE, PADDED_SMEM, NUM_THREADS,              \
            MIN_BLOCKS_PER_SM, BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,             \
            ALIGNED_PADDED_SMEM, KV_DTYPE, SEQ_LEN_ROUTE, QK_SW_PIPELINE,      \
            PARTITION_PAGE_IDS, FP8_PAIR_LOAD, E4M3_SHARED_LUT>;               \
    cudaFuncSetAttribute(partition_kernel,                                     \
                         cudaFuncAttributeMaxDynamicSharedMemorySize,          \
                         shared_mem);                                          \
    if constexpr (MIN_BLOCKS_PER_SM > 1) {                                     \
      cudaFuncSetAttribute(partition_kernel,                                   \
                           cudaFuncAttributePreferredSharedMemoryCarveout,     \
                           100);                                               \
    }                                                                          \
    flash_attention_decode_xqa_tc_partition_kernel_256_wide<                   \
        PARTITION_SIZE, GROUP_SIZE, PADDED_SMEM, NUM_THREADS,                  \
        MIN_BLOCKS_PER_SM, BLOCK_SIZE, CONTIGUOUS_HKV1_LAYOUT,                 \
        ALIGNED_PADDED_SMEM, KV_DTYPE, SEQ_LEN_ROUTE, QK_SW_PIPELINE,          \
        PARTITION_PAGE_IDS, FP8_PAIR_LOAD, E4M3_SHARED_LUT>                    \
        <<<partition_grid, NUM_THREADS, shared_mem, stream>>>(                 \
            reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),           \
            k_cache.data_ptr(), v_cache.data_ptr(),                            \
            reinterpret_cast<__half*>(tmp_out.data_ptr<at::Half>()),           \
            max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),          \
            block_table.data_ptr<int>(), seq_lens.data_ptr<int>(),             \
            active_num_partitions.data_ptr<int>(), batch_size, max_num_blocks, \
            launch_num_partitions, num_heads_q, num_heads_kv, k_cache.size(1), \
            q.stride(0), q.stride(1), tmp_out.stride(0), tmp_out.stride(1),    \
            tmp_out.stride(2), max_logits.stride(0), max_logits.stride(1),     \
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),           \
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),           \
            softmax_scale, k_scale, v_scale, route_seq_len_begin,              \
            route_seq_len_end, route_seq_len_final);                           \
  } while (0)

  if constexpr (KV_DTYPE_OVERRIDE == flash_v100::KV_CACHE_DTYPE_FP8_E4M3) {
    static_assert(!(FP8_PAIR_LOAD && E4M3_SHARED_LUT),
                  "Paired E4M3 conversion and the shared LUT are exclusive");
    TORCH_CHECK(k_cache.scalar_type() == at::kByte,
                "E4M3 XQA requires uint8 KV cache");
    LAUNCH_XQA_PARTITION(flash_v100::KV_CACHE_DTYPE_FP8_E4M3);
  } else if constexpr (FP8_PAIR_LOAD) {
    static_assert(!E4M3_SHARED_LUT, "The E4M3 conversion LUT requires E4M3 KV");
    TORCH_CHECK(k_cache.scalar_type() == at::kByte,
                "Paired XQA loads require uint8 FP8 KV cache");
    LAUNCH_XQA_PARTITION(flash_v100::KV_CACHE_DTYPE_FP8_E5M2);
  } else if (k_cache.scalar_type() == at::kByte) {
    LAUNCH_XQA_PARTITION(flash_v100::KV_CACHE_DTYPE_FP8_E5M2);
  } else {
    LAUNCH_XQA_PARTITION(flash_v100::KV_CACHE_DTYPE_FP16);
  }
#undef LAUNCH_XQA_PARTITION
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (!launch_reduce) {
    return;
  }

  if constexpr (PARTITION_SIZE == -1) {
    TORCH_CHECK(!use_split_reduce,
                "Runtime wave partitions do not support split reduction");
  }
  if (use_split_reduce) {
    if constexpr (PARTITION_SIZE != -1) {
      launch_flash_attention_decode_xqa_split_reduce<PARTITION_SIZE>(
          out, seq_lens, tmp_out, max_logits, exp_sums, launch_num_partitions,
          split_reduce_dim_tile, stream);
    }
  } else {
    const dim3 reduce_grid(batch_size, num_heads_q, 1);
    const dim3 block(kThreadsPerBlock);
    const size_t reduce_shared_mem =
        static_cast<size_t>(2 * launch_num_partitions) * sizeof(float);
    flash_attention_decode_reduce_kernel<256, PARTITION_SIZE, SEQ_LEN_ROUTE>
        <<<reduce_grid, block, reduce_shared_mem, stream>>>(
            reinterpret_cast<const __half*>(tmp_out.data_ptr<at::Half>()),
            max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
            seq_lens.data_ptr<int>(), active_num_partitions.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), batch_size,
            launch_num_partitions, num_heads_q, tmp_out.stride(0),
            tmp_out.stride(1), tmp_out.stride(2), max_logits.stride(0),
            max_logits.stride(1), out.stride(0), out.stride(1),
            route_seq_len_end > 0 ? route_seq_len_end : route_seq_len_begin,
            route_seq_len_begin, route_seq_len_end, route_seq_len_final);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int PARTITION_SIZE, int SEQ_LEN_ROUTE = kXQARouteAllSeqLens,
          bool FIXED_INTERLEAVED_HKV1_LAYOUT = false>
void launch_flash_attention_decode_paged_xqa_e4m3_g6_page1568(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor& out, const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& tmp_out, at::Tensor& max_logits, at::Tensor& exp_sums,
    const at::Tensor& active_num_partitions, const float softmax_scale,
    const float k_scale, const float v_scale, const int launch_num_partitions,
    cudaStream_t stream, const int route_seq_len_begin = 0,
    const int route_seq_len_end = 0, const int route_seq_len_final = 0,
    const bool launch_reduce = true) {
  launch_flash_attention_decode_paged_xqa_tc_256_wide<
      PARTITION_SIZE, 6, true, kXQATCG6DualCtaThreads, 2, 1568,
      FIXED_INTERLEAVED_HKV1_LAYOUT, false, SEQ_LEN_ROUTE, false, true, false,
      flash_v100::KV_CACHE_DTYPE_FP8_E4M3, true>(
      q, k_cache, v_cache, out, block_table, seq_lens, tmp_out, max_logits,
      exp_sums, active_num_partitions, softmax_scale, k_scale, v_scale,
      launch_num_partitions, false, 8, stream, route_seq_len_begin,
      route_seq_len_end, route_seq_len_final, launch_reduce);
}

void launch_flash_attention_decode_paged_xqa_tc_256_staged(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    at::Tensor& out, const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& tmp_out, at::Tensor& max_logits, at::Tensor& exp_sums,
    at::Tensor& online_rescales, const at::Tensor& active_num_partitions,
    const float softmax_scale, const int launch_num_partitions,
    const bool use_split_reduce, const int split_reduce_dim_tile,
    cudaStream_t stream) {
  constexpr int kGroupSize = 6;
  constexpr int kQKThreads = kXQATCG6DualCtaThreads;
  constexpr int kPVThreads = kXQATCG6DualCtaThreads;
  constexpr int kQKMinBlocksPerSM = 2;
  constexpr int kPVMinBlocksPerSM = 4;
  using QKSmem = XQATCSmem256WideLayout<true>;
  using PVSmem = XQATCStagedPVSmem256Wide<true>;

  const int batch_size = q.size(0);
  const int num_heads_q = q.size(1);
  const int num_heads_kv = k_cache.size(2);
  const int max_num_blocks = block_table.size(1);
  const dim3 partition_grid(batch_size, num_heads_kv, launch_num_partitions);
  const size_t qk_shared_mem = sizeof(QKSmem);
  const size_t pv_shared_mem = sizeof(PVSmem);
  auto qk_kernel =
      (void*)flash_attention_decode_xqa_tc_qk_softmax_staged_kernel_256_wide<
          256, kGroupSize, true, kQKThreads, kQKMinBlocksPerSM>;
  auto pv_kernel =
      (void*)flash_attention_decode_xqa_tc_pv_staged_kernel_256_wide<
          256, kGroupSize, true, kPVThreads, kPVMinBlocksPerSM>;
  const cudaError_t qk_smem_status = cudaFuncSetAttribute(
      qk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, qk_shared_mem);
  TORCH_CHECK(qk_smem_status == cudaSuccess,
              "Failed to set staged XQA QK shared memory: ",
              cudaGetErrorString(qk_smem_status));
  const cudaError_t qk_carveout_status = cudaFuncSetAttribute(
      qk_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  TORCH_CHECK(qk_carveout_status == cudaSuccess,
              "Failed to set staged XQA QK shared-memory carveout: ",
              cudaGetErrorString(qk_carveout_status));
  const cudaError_t pv_smem_status = cudaFuncSetAttribute(
      pv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pv_shared_mem);
  TORCH_CHECK(pv_smem_status == cudaSuccess,
              "Failed to set staged XQA PV shared memory: ",
              cudaGetErrorString(pv_smem_status));
  const cudaError_t pv_carveout_status = cudaFuncSetAttribute(
      pv_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  TORCH_CHECK(pv_carveout_status == cudaSuccess,
              "Failed to set staged XQA PV shared-memory carveout: ",
              cudaGetErrorString(pv_carveout_status));

  flash_attention_decode_xqa_tc_qk_softmax_staged_kernel_256_wide<
      256, kGroupSize, true, kQKThreads, kQKMinBlocksPerSM>
      <<<partition_grid, kQKThreads, qk_shared_mem, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(tmp_out.data_ptr<at::Half>()),
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          online_rescales.data_ptr<float>(), block_table.data_ptr<int>(),
          seq_lens.data_ptr<int>(), active_num_partitions.data_ptr<int>(),
          batch_size, max_num_blocks, launch_num_partitions, num_heads_q,
          num_heads_kv, k_cache.size(1), q.stride(0), q.stride(1),
          tmp_out.stride(0), tmp_out.stride(1), tmp_out.stride(2),
          max_logits.stride(0), max_logits.stride(1), online_rescales.stride(0),
          online_rescales.stride(1), k_cache.stride(0), k_cache.stride(1),
          k_cache.stride(2), softmax_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  flash_attention_decode_xqa_tc_pv_staged_kernel_256_wide<
      256, kGroupSize, true, kPVThreads, kPVMinBlocksPerSM>
      <<<partition_grid, kPVThreads, pv_shared_mem, stream>>>(
          reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(tmp_out.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(tmp_out.data_ptr<at::Half>()),
          exp_sums.data_ptr<float>(), online_rescales.data_ptr<float>(),
          block_table.data_ptr<int>(), seq_lens.data_ptr<int>(),
          active_num_partitions.data_ptr<int>(), batch_size, max_num_blocks,
          launch_num_partitions, num_heads_q, num_heads_kv, v_cache.size(1),
          tmp_out.stride(0), tmp_out.stride(1), tmp_out.stride(2),
          max_logits.stride(0), max_logits.stride(1), online_rescales.stride(0),
          online_rescales.stride(1), v_cache.stride(0), v_cache.stride(1),
          v_cache.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (use_split_reduce) {
    launch_flash_attention_decode_xqa_split_reduce<256>(
        out, seq_lens, tmp_out, max_logits, exp_sums, launch_num_partitions,
        split_reduce_dim_tile, stream);
  } else {
    const dim3 reduce_grid(batch_size, num_heads_q, 1);
    const dim3 reduce_block(kThreadsPerBlock);
    const size_t reduce_shared_mem =
        static_cast<size_t>(2 * launch_num_partitions) * sizeof(float);
    flash_attention_decode_reduce_kernel<256, 256>
        <<<reduce_grid, reduce_block, reduce_shared_mem, stream>>>(
            reinterpret_cast<const __half*>(tmp_out.data_ptr<at::Half>()),
            max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
            seq_lens.data_ptr<int>(), active_num_partitions.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), batch_size,
            launch_num_partitions, num_heads_q, tmp_out.stride(0),
            tmp_out.stride(1), tmp_out.stride(2), max_logits.stride(0),
            max_logits.stride(1), out.stride(0), out.stride(1), 0, 0, 0, 0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D, int PARTITION_SIZE, int KV_DTYPE>
void launch_flash_attention_decode_qk_scores(
    const at::Tensor& q, const at::Tensor& k_cache,
    const at::Tensor& block_table, const at::Tensor& seq_lens,
    at::Tensor& scores, const float softmax_scale, const float k_scale,
    cudaStream_t stream) {
  const int batch_size = q.size(0);
  const int num_heads_q = q.size(1);
  const int num_heads_kv = k_cache.size(2);
  const int block_size = k_cache.size(1);
  const int max_num_blocks = block_table.size(1);
  const int max_num_partitions = scores.size(2);

  const dim3 grid(batch_size, num_heads_q, max_num_partitions);
  const dim3 block(kThreadsPerBlock);

  flash_attention_decode_qk_scores_kernel<D, PARTITION_SIZE, KV_DTYPE>
      <<<grid, block, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          k_cache.data_ptr(), block_table.data_ptr<int>(),
          seq_lens.data_ptr<int>(), scores.data_ptr<float>(), batch_size,
          max_num_blocks, max_num_partitions, num_heads_q, num_heads_kv,
          block_size, q.stride(0), q.stride(1), scores.stride(0),
          scores.stride(1), scores.stride(2), k_cache.stride(0),
          k_cache.stride(1), k_cache.stride(2), softmax_scale, k_scale);
}

constexpr int kGroupedSparseQueries = 8;
constexpr int kGroupedSparsePlannerThreads = 512;
constexpr int kGroupedSparseHashCapacity = 8192;
constexpr unsigned long long kGroupedSparseEmptyEntry = 0x00000000ffffffffULL;
constexpr int kGroupedSparseItemsPerThread =
    kGroupedSparseHashCapacity / kGroupedSparsePlannerThreads;
using GroupedSparseSort =
    cub::BlockRadixSort<unsigned long long, kGroupedSparsePlannerThreads,
                        kGroupedSparseItemsPerThread, unsigned long long>;
// Hash entries plus logical owners exactly fit Volta's 96 KiB opt-in limit.
// After loading both into registers, reuse this storage for sorting and scans.
constexpr size_t kGroupedSparsePlannerSharedMemory =
    kGroupedSparseHashCapacity *
    (sizeof(unsigned long long) + sizeof(uint32_t));
static_assert(sizeof(GroupedSparseSort::TempStorage) <=
              kGroupedSparsePlannerSharedMemory);

__device__ __forceinline__ void grouped_sparse_hash_insert(
    unsigned long long* __restrict__ hash_table,
    uint32_t* __restrict__ logical_owners, const int physical_microblock,
    const uint32_t token_mask, const int query, const int logical_token) {
  if (physical_microblock < 0 || token_mask == 0) {
    return;
  }
  int slot = (static_cast<uint32_t>(physical_microblock) * 2654435761u) &
             (kGroupedSparseHashCapacity - 1);
  const unsigned long long desired =
      (static_cast<unsigned long long>(token_mask) << 32) |
      static_cast<uint32_t>(physical_microblock);
#pragma unroll 1
  for (int probe = 0; probe < kGroupedSparseHashCapacity; ++probe) {
    const unsigned long long old =
        atomicCAS(hash_table + slot, kGroupedSparseEmptyEntry, desired);
    if (old == kGroupedSparseEmptyEntry ||
        static_cast<uint32_t>(old) ==
            static_cast<uint32_t>(physical_microblock)) {
      atomicOr(hash_table + slot, static_cast<unsigned long long>(token_mask)
                                      << 32);
      // Nonnegative int32 tokens use at most 29 bits after division by four.
      // The first contributing query owns shared pages, independent of request
      // slot IDs, physical allocation, insertion order, and hash collisions.
      const uint32_t owner = (static_cast<uint32_t>(query) << 29) |
                             (static_cast<uint32_t>(logical_token) >> 2);
      atomicMin(logical_owners + slot, owner);
      return;
    }
    slot = (slot + 1) & (kGroupedSparseHashCapacity - 1);
  }
}

__device__ __forceinline__ int grouped_sparse_physical_microblock(
    const int token, const int request_idx,
    const int* __restrict__ request_block_table,
    const int64_t request_block_table_stride, const int block_table_width,
    const int page_size, const int physical_page_stride,
    const int num_cache_blocks) {
  if (token < 0) {
    return -1;
  }
  const int logical_page = token / page_size;
  if (logical_page < 0 || logical_page >= block_table_width) {
    return -1;
  }
  const int page_offset = token - logical_page * page_size;
  const int physical_page =
      __ldg(request_block_table +
            static_cast<int64_t>(request_idx) * request_block_table_stride +
            logical_page);
  if (physical_page < 0 || physical_page >= num_cache_blocks) {
    return -1;
  }
  return physical_page * physical_page_stride + page_offset / 4;
}

__device__ __forceinline__ int grouped_sparse_active_m_tiles(
    const uint32_t token_mask) {
  int active_m_tiles = 0;
#pragma unroll
  for (int query = 0; query < kGroupedSparseQueries; ++query) {
    if ((token_mask & (0xFu << (query * 4))) != 0) {
      const int first_row = query * kGroupedVerifyHeads;
      const int last_row = first_row + kGroupedVerifyHeads - 1;
      active_m_tiles |= 1 << (first_row / 16);
      active_m_tiles |= 1 << (last_row / 16);
    }
  }
  return active_m_tiles;
}

__global__
__launch_bounds__(kGroupedSparsePlannerThreads, 1) void grouped_sparse_page4_plan_kernel(
    const int* __restrict__ logical_indices,
    const int* __restrict__ request_block_table,
    const int* __restrict__ token_to_req,
    const int64_t* __restrict__ query_positions,
    const int* __restrict__ sequence_lengths, int* __restrict__ output_blocks,
    uint32_t* __restrict__ output_masks, int* __restrict__ output_seq_lens,
    const int selection_width, const int64_t logical_indices_stride,
    const int64_t request_block_table_stride, const int num_requests,
    const int block_table_width, const int output_width, const int page_size,
    const int physical_page_stride, const int num_cache_blocks) {
  const int group_idx = blockIdx.x;
  const int tid = threadIdx.x;
  extern __shared__ unsigned long long hash_table[];
  auto* logical_owners =
      reinterpret_cast<uint32_t*>(hash_table + kGroupedSparseHashCapacity);
  for (int slot = tid; slot < kGroupedSparseHashCapacity;
       slot += kGroupedSparsePlannerThreads) {
    hash_table[slot] = kGroupedSparseEmptyEntry;
    logical_owners[slot] = UINT_MAX;
  }
  __syncthreads();

  const int full_page4_count = selection_width / 4;
  for (int selected_page = tid; selected_page < full_page4_count;
       selected_page += kGroupedSparsePlannerThreads) {
#pragma unroll
    for (int query = 0; query < kGroupedSparseQueries; ++query) {
      const int row = group_idx * kGroupedSparseQueries + query;
      const int request_idx = __ldg(token_to_req + row);
      if (request_idx < 0 || request_idx >= num_requests) {
        continue;
      }
      const int sequence_length = __ldg(sequence_lengths + request_idx);
      const int64_t query_visible_tokens = __ldg(query_positions + row) + 1;
      const int visible_tokens =
          query_visible_tokens <= 0
              ? 0
              : (query_visible_tokens < sequence_length
                     ? static_cast<int>(query_visible_tokens)
                     : max(sequence_length, 0));
      const int row_complete_page4_count =
          min(min(visible_tokens / 4, sequence_length / 4), full_page4_count);
      if (selected_page >= row_complete_page4_count) {
        continue;
      }
      const int* selected = logical_indices +
                            static_cast<int64_t>(row) * logical_indices_stride +
                            selected_page * 4;
      const int first_token = __ldg(selected);
      if (first_token < 0) {
        continue;
      }
      const bool full_page4 = __ldg(selected + 1) == first_token + 1 &&
                              __ldg(selected + 2) == first_token + 2 &&
                              __ldg(selected + 3) == first_token + 3 &&
                              (first_token & 3) == 0 &&
                              first_token + 3 < sequence_length;
      if (full_page4) {
        const int physical_microblock = grouped_sparse_physical_microblock(
            first_token, request_idx, request_block_table,
            request_block_table_stride, block_table_width, page_size,
            physical_page_stride, num_cache_blocks);
        grouped_sparse_hash_insert(hash_table, logical_owners,
                                   physical_microblock, 0xFu << (query * 4),
                                   query, first_token);
      } else {
#pragma unroll
        for (int token_offset = 0; token_offset < 4; ++token_offset) {
          const int token = __ldg(selected + token_offset);
          if (token >= 0 && token < sequence_length) {
            const int physical_microblock = grouped_sparse_physical_microblock(
                token, request_idx, request_block_table,
                request_block_table_stride, block_table_width, page_size,
                physical_page_stride, num_cache_blocks);
            grouped_sparse_hash_insert(
                hash_table, logical_owners, physical_microblock,
                1u << (query * 4 + (token & 3)), query, token);
          }
        }
      }
    }
  }
  if (tid < kGroupedSparseQueries) {
    const int query = tid;
    const int row = group_idx * kGroupedSparseQueries + query;
    const int request_idx = __ldg(token_to_req + row);
    if (request_idx >= 0 && request_idx < num_requests) {
      const int sequence_length = __ldg(sequence_lengths + request_idx);
      const int64_t query_visible_tokens = __ldg(query_positions + row) + 1;
      const int visible_tokens =
          query_visible_tokens <= 0
              ? 0
              : (query_visible_tokens < sequence_length
                     ? static_cast<int>(query_visible_tokens)
                     : max(sequence_length, 0));
      const int complete_page4_count =
          min(min(visible_tokens / 4, sequence_length / 4), full_page4_count);
      const int tail_count = visible_tokens & 3;
      const int tail_index = complete_page4_count * 4;
      const int selected_tail_token =
          tail_index < selection_width
              ? __ldg(logical_indices +
                      static_cast<int64_t>(row) * logical_indices_stride +
                      tail_index)
              : -1;
      const int expected_tail_token = (visible_tokens / 4) * 4;
      if (tail_count > 0 && selected_tail_token == expected_tail_token &&
          selected_tail_token < sequence_length) {
        const int physical_microblock = grouped_sparse_physical_microblock(
            selected_tail_token, request_idx, request_block_table,
            request_block_table_stride, block_table_width, page_size,
            physical_page_stride, num_cache_blocks);
        const uint32_t tail_mask = ((1u << tail_count) - 1) << (query * 4);
        grouped_sparse_hash_insert(hash_table, logical_owners,
                                   physical_microblock, tail_mask, query,
                                   selected_tail_token);
      }
    }
  }
  __syncthreads();

  // Keep the existing physical-page union and masks, but never let physical
  // hash slots determine the attention reduction order. Category is primary
  // to preserve active-tile packing; the logical owner orders each category.
  unsigned long long entries[kGroupedSparseItemsPerThread];
  unsigned long long sort_keys[kGroupedSparseItemsPerThread];
#pragma unroll
  for (int item = 0; item < kGroupedSparseItemsPerThread; ++item) {
    const int slot = tid * kGroupedSparseItemsPerThread + item;
    const unsigned long long entry = hash_table[slot];
    entries[item] = entry;
    const int category =
        grouped_sparse_active_m_tiles(static_cast<uint32_t>(entry >> 32));
    sort_keys[item] = static_cast<uint32_t>(entry) == 0xffffffffu
                          ? ULLONG_MAX
                          : (static_cast<unsigned long long>(category) << 32) |
                                logical_owners[slot];
  }
  __syncthreads();
  auto& sort_storage =
      *reinterpret_cast<GroupedSparseSort::TempStorage*>(hash_table);
  // Three category bits, 32 owner bits, and one bit separating empty slots.
  GroupedSparseSort(sort_storage).Sort(sort_keys, entries, 0, 36);
  __syncthreads();
#pragma unroll
  for (int item = 0; item < kGroupedSparseItemsPerThread; ++item) {
    hash_table[tid * kGroupedSparseItemsPerThread + item] = entries[item];
  }
  auto* category_counts = reinterpret_cast<int*>(logical_owners);
  int* category_offsets = category_counts + 8;
  int* category_cursors = category_offsets + 8;
  int* warp_category_prefix = category_cursors + 8;
  __syncthreads();

  if (tid < 8) {
    category_counts[tid] = 0;
    category_offsets[tid] = 0;
    category_cursors[tid] = 0;
  }
  __syncthreads();
  for (int slot = tid; slot < kGroupedSparseHashCapacity;
       slot += kGroupedSparsePlannerThreads) {
    const unsigned long long entry = hash_table[slot];
    if (static_cast<uint32_t>(entry) != 0xffffffffu) {
      const int category =
          grouped_sparse_active_m_tiles(static_cast<uint32_t>(entry >> 32));
      atomicAdd(category_counts + category, 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int padded_offset = 0;
#pragma unroll
    for (int category = 1; category < 8; ++category) {
      category_offsets[category] = padded_offset;
      padded_offset += (category_counts[category] + 7) & ~7;
    }
    category_offsets[0] = padded_offset;
  }
  __syncthreads();
  constexpr int kPlannerWarps = kGroupedSparsePlannerThreads / kWarpSize;
  const int lane = tid & (kWarpSize - 1);
  const int warp = tid / kWarpSize;
  for (int chunk_start = 0; chunk_start < kGroupedSparseHashCapacity;
       chunk_start += kGroupedSparsePlannerThreads) {
    const unsigned long long entry = hash_table[chunk_start + tid];
    const uint32_t physical_microblock = static_cast<uint32_t>(entry);
    int category = 0;
    if (physical_microblock != 0xffffffffu) {
      const uint32_t token_mask = static_cast<uint32_t>(entry >> 32);
      category = grouped_sparse_active_m_tiles(token_mask);
    }
    unsigned category_lanes = 0;
#pragma unroll
    for (int scan_category = 1; scan_category < 8; ++scan_category) {
      const unsigned lanes =
          __ballot_sync(0xffffffffu, category == scan_category);
      if (category == scan_category) {
        category_lanes = lanes;
      }
      if (lane == 0) {
        warp_category_prefix[warp * 8 + scan_category] = __popc(lanes);
      }
    }
    __syncthreads();
    if (tid > 0 && tid < 8) {
      int prefix = category_cursors[tid];
#pragma unroll
      for (int scan_warp = 0; scan_warp < kPlannerWarps; ++scan_warp) {
        const int count = warp_category_prefix[scan_warp * 8 + tid];
        warp_category_prefix[scan_warp * 8 + tid] = prefix;
        prefix += count;
      }
      category_cursors[tid] = prefix;
    }
    __syncthreads();
    if (category != 0) {
      const int category_rank = warp_category_prefix[warp * 8 + category] +
                                __popc(category_lanes & ((1u << lane) - 1));
      const int output_idx = category_offsets[category] + category_rank;
      if (output_idx < output_width) {
        output_blocks[static_cast<int64_t>(group_idx) * output_width +
                      output_idx] = static_cast<int>(physical_microblock);
        output_masks[static_cast<int64_t>(group_idx) * output_width +
                     output_idx] = static_cast<uint32_t>(entry >> 32);
      }
    }
    __syncthreads();
  }
  __syncthreads();
  if (tid > 0 && tid < 8) {
    const int category = tid;
    const int padded_count = (category_counts[category] + 7) & ~7;
    for (int local_idx = category_counts[category]; local_idx < padded_count;
         ++local_idx) {
      const int output_idx = category_offsets[category] + local_idx;
      if (output_idx < output_width) {
        output_blocks[static_cast<int64_t>(group_idx) * output_width +
                      output_idx] = 0;
        output_masks[static_cast<int64_t>(group_idx) * output_width +
                     output_idx] = 0;
      }
    }
  }
  if (tid == 0) {
    output_seq_lens[group_idx] = min(category_offsets[0], output_width) * 4;
  }
}

__device__ __forceinline__ uint4 e4m3_2cta_vec8_to_half8(uint64_t raw) {
  const uint32_t low = static_cast<uint32_t>(raw);
  const uint32_t high = static_cast<uint32_t>(raw >> 32);
  const uint32_t low_check = (low ^ 0x7f7f7f7fu) & 0x7f7f7f7fu;
  const uint32_t high_check = (high ^ 0x7f7f7f7fu) & 0x7f7f7f7fu;
  if (__builtin_expect(
          ((low_check - 0x01010101u) | (high_check - 0x01010101u)) &
              0x80808080u,
          0)) {
    return fp8_e4m3fn_vector_to_half8(raw);
  }
  return make_uint4(
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(low, 0, 0x4140)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(low, 0, 0x4342)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(high, 0, 0x4140)),
      fp8_e4m3fn_expanded_pair_to_half2_bits(__byte_perm(high, 0, 0x4342)));
}

__device__ __forceinline__ void e4m3_2cta_mma_m8n8k4_rc(float c[8], uint32_t a0,
                                                        uint32_t a1,
                                                        uint32_t b0,
                                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void e4m3_2cta_mma_m8n8k4_rr(float c[8], uint32_t a0,
                                                        uint32_t a1,
                                                        uint32_t b0,
                                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half* e4m3_2cta_kv_row_ptr(__half* smem_kv,
                                                        int tok) {
  return smem_kv + (tok >> 2) * 1092 + (tok & 2) * 272 + (tok & 1) * 260;
}

template <bool PAIRED>
__device__ __forceinline__ void e4m3_2cta_load_kv_32B(
    uint64_t& lo0, uint64_t& hi0, uint64_t& lo1, uint64_t& hi1,
    const uint8_t* row_base, int ld_sub, bool valid) {
  if (!valid) {
    lo0 = hi0 = lo1 = hi1 = 0ull;
    return;
  }
  const int off0 = ld_sub << 4;
  if constexpr (PAIRED) {
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(row_base + off0));
    const uint4 r1 =
        __ldg(reinterpret_cast<const uint4*>(row_base + 128 + off0));
    lo0 = static_cast<uint64_t>(r0.x) | (static_cast<uint64_t>(r0.y) << 32);
    hi0 = static_cast<uint64_t>(r0.z) | (static_cast<uint64_t>(r0.w) << 32);
    lo1 = static_cast<uint64_t>(r1.x) | (static_cast<uint64_t>(r1.y) << 32);
    hi1 = static_cast<uint64_t>(r1.z) | (static_cast<uint64_t>(r1.w) << 32);
  } else {
    const uint64_t* p0 = reinterpret_cast<const uint64_t*>(row_base + off0);
    const uint64_t* p1 =
        reinterpret_cast<const uint64_t*>(row_base + 128 + off0);
    lo0 = __ldg(p0 + 0);
    hi0 = __ldg(p0 + 1);
    lo1 = __ldg(p1 + 0);
    hi1 = __ldg(p1 + 1);
  }
}

__device__ __forceinline__ void e4m3_2cta_store_kv_half8_u2(uint2* dst,
                                                            uint64_t raw) {
  const uint4 h8 = e4m3_2cta_vec8_to_half8(raw);
  dst[0] = make_uint2(h8.x, h8.y);
  dst[1] = make_uint2(h8.z, h8.w);
}

__device__ __forceinline__ void e4m3_2cta_unpack_kv_32B(
    __half* smem_kv, int tok, int ld_sub, uint64_t lo0, uint64_t hi0,
    uint64_t lo1, uint64_t hi1) {
  uint2* dst = reinterpret_cast<uint2*>(e4m3_2cta_kv_row_ptr(smem_kv, tok)) +
               (ld_sub << 2);
  e4m3_2cta_store_kv_half8_u2(dst + 0, lo0);
  e4m3_2cta_store_kv_half8_u2(dst + 2, hi0);
  e4m3_2cta_store_kv_half8_u2(dst + 32, lo1);
  e4m3_2cta_store_kv_half8_u2(dst + 34, hi1);
}

__device__ __forceinline__ void int8_2cta_store_kv_half8_unscaled_u2(
    uint2* dst, uint64_t raw) {
  const uint4 h8 = flash_v100::int8_vector_to_half8_unscaled(raw);
  dst[0] = make_uint2(h8.x, h8.y);
  dst[1] = make_uint2(h8.z, h8.w);
}

__device__ __forceinline__ void int8_2cta_store_kv_half8_scaled_u2(
    uint2* dst, uint64_t raw, float sc) {
  const uint4 h8 = flash_v100::int8_vector_to_half8_scaled_f32(raw, sc);
  dst[0] = make_uint2(h8.x, h8.y);
  dst[1] = make_uint2(h8.z, h8.w);
}

__device__ __forceinline__ void int8_2cta_unpack_k_32B(
    __half* smem_kv, int tok, int ld_sub, uint64_t lo0, uint64_t hi0,
    uint64_t lo1, uint64_t hi1) {
  uint2* dst = reinterpret_cast<uint2*>(e4m3_2cta_kv_row_ptr(smem_kv, tok)) +
               (ld_sub << 2);
  int8_2cta_store_kv_half8_unscaled_u2(dst + 0, lo0);
  int8_2cta_store_kv_half8_unscaled_u2(dst + 2, hi0);
  int8_2cta_store_kv_half8_unscaled_u2(dst + 32, lo1);
  int8_2cta_store_kv_half8_unscaled_u2(dst + 34, hi1);
}

__device__ __forceinline__ void int8_2cta_unpack_v_32B(
    __half* smem_kv, int tok, int ld_sub, uint64_t lo0, uint64_t hi0,
    uint64_t lo1, uint64_t hi1, float v_sc) {
  uint2* dst = reinterpret_cast<uint2*>(e4m3_2cta_kv_row_ptr(smem_kv, tok)) +
               (ld_sub << 2);
  int8_2cta_store_kv_half8_scaled_u2(dst + 0, lo0, v_sc);
  int8_2cta_store_kv_half8_scaled_u2(dst + 2, hi0, v_sc);
  int8_2cta_store_kv_half8_scaled_u2(dst + 32, lo1, v_sc);
  int8_2cta_store_kv_half8_scaled_u2(dst + 34, hi1, v_sc);
}

__device__ __forceinline__ int e4m3_2cta_active_splits(int total_kv,
                                                       int max_splits,
                                                       int min_tok_per_split,
                                                       int query_len = 1) {
  (void)query_len;
  if (total_kv <= 256) return 1;
  const int min_tok = total_kv <= 4096
                          ? max(64, min_tok_per_split)
                          : (total_kv <= 16384 ? max(128, min_tok_per_split)
                                               : max(256, min_tok_per_split));
  return min(max_splits, max(1, (total_kv + min_tok - 1) / min_tok));
}

template <int ROW_TILES, bool COMPENSATE_P, bool IS_INT8_PTH = false>
struct E4M3Long2CtaSmem {
  static constexpr int Q_STRIDE = ROW_TILES <= 4 ? 264 : 256;
  static constexpr int P_STRIDE = ROW_TILES <= 4 ? 36 : 32;
  static constexpr int K_WARPS =
      ROW_TILES == 1 ? 8 : (ROW_TILES == 2 ? 4 : (ROW_TILES <= 4 ? 2 : 1));
  alignas(16) __half q[ROW_TILES * 8 * Q_STRIDE];
  alignas(16) __half kv[8704];
  alignas(16) float scores[K_WARPS > 1 ? 8 * 256 : 4];
  alignas(16) __half p_hi[ROW_TILES * 8 * P_STRIDE];
  alignas(16) __half p_lo[COMPENSATE_P ? (ROW_TILES * 8 * P_STRIDE) : 8];
  alignas(16) float row_max[ROW_TILES * 8];
  alignas(16) float row_sum[ROW_TILES * 8];
  alignas(16) float row_scale[ROW_TILES * 8];
  alignas(16) int row_lens[8];
  uint32_t p_nz_mask;
  alignas(16) float k_scales[IS_INT8_PTH ? 32 : 4];
};

template <bool COMPENSATE_P, int P_STRIDE>
__device__ __forceinline__ uint32_t e4m3_2cta_softmax_subrow(
    int row, int c0, float v0, float v1, float v2, float v3, int valid_k,
    int tile_start, int query_len, const int* row_lens, float* row_max,
    float* row_sum, float* row_scale, __half* p_hi, __half* p_lo, int lane) {
  const int tok_idx = row / 6;
  const bool row_valid = tok_idx < query_len;
  const int rlen = row_valid ? row_lens[tok_idx] : 0;

  const bool vis0 =
      row_valid && (c0 + 0 < valid_k) && (tile_start + c0 + 0 < rlen);
  const bool vis1 =
      row_valid && (c0 + 1 < valid_k) && (tile_start + c0 + 1 < rlen);
  const bool vis2 =
      row_valid && (c0 + 4 < valid_k) && (tile_start + c0 + 4 < rlen);
  const bool vis3 =
      row_valid && (c0 + 5 < valid_k) && (tile_start + c0 + 5 < rlen);

  v0 = vis0 ? v0 : kXQANegInf;
  v1 = vis1 ? v1 : kXQANegInf;
  v2 = vis2 ? v2 : kXQANegInf;
  v3 = vis3 ? v3 : kXQANegInf;

  float m = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  const float tile_max = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));

  const float old_max = row_max[row];
  const float new_max = fmaxf(old_max, tile_max);

  const float p0 = vis0 ? __expf(fmaxf(v0 - new_max, -80.0f)) : 0.0f;
  const float p1 = vis1 ? __expf(fmaxf(v1 - new_max, -80.0f)) : 0.0f;
  const float p2 = vis2 ? __expf(fmaxf(v2 - new_max, -80.0f)) : 0.0f;
  const float p3 = vis3 ? __expf(fmaxf(v3 - new_max, -80.0f)) : 0.0f;

  const __half h0 = __float2half_rn(p0), h1 = __float2half_rn(p1);
  const __half h2 = __float2half_rn(p2), h3 = __float2half_rn(p3);
  const __half2 hi01 = __halves2half2(h0, h1);
  const __half2 hi23 = __halves2half2(h2, h3);
  *reinterpret_cast<__half2*>(p_hi + row * P_STRIDE + c0) = hi01;
  *reinterpret_cast<__half2*>(p_hi + row * P_STRIDE + c0 + 4) = hi23;
  uint32_t nz_flags = (((*reinterpret_cast<const uint32_t*>(&hi01) |
                         *reinterpret_cast<const uint32_t*>(&hi23)) &
                        0x7fff7fffu) != 0u)
                          ? 1u
                          : 0u;

  float s;
  if constexpr (COMPENSATE_P) {
    s = (p0 + p1) + (p2 + p3);
    const __half l0 = __float2half_rn((p0 - __half2float(h0)) * 2048.0f);
    const __half l1 = __float2half_rn((p1 - __half2float(h1)) * 2048.0f);
    const __half l2 = __float2half_rn((p2 - __half2float(h2)) * 2048.0f);
    const __half l3 = __float2half_rn((p3 - __half2float(h3)) * 2048.0f);
    const __half2 lo01 = __halves2half2(l0, l1);
    const __half2 lo23 = __halves2half2(l2, l3);
    *reinterpret_cast<__half2*>(p_lo + row * P_STRIDE + c0) = lo01;
    *reinterpret_cast<__half2*>(p_lo + row * P_STRIDE + c0 + 4) = lo23;
    if (((*reinterpret_cast<const uint32_t*>(&lo01) |
          *reinterpret_cast<const uint32_t*>(&lo23)) &
         0x7fff7fffu) != 0u) {
      nz_flags |= 2u;
    }
  } else {
    s = (__half2float(h0) + __half2float(h1)) +
        (__half2float(h2) + __half2float(h3));
  }
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  s += __shfl_xor_sync(0xffffffffu, s, 4);
  const float tile_sum = s + __shfl_xor_sync(0xffffffffu, s, 8);
  const float exp_diff =
      tile_sum > 0.0f ? __expf(fmaxf(old_max - new_max, -80.0f)) : 1.0f;

  if ((lane & 14) == 0) {
    if (tile_sum > 0.0f) {
      row_sum[row] = fmaf(row_sum[row], exp_diff, tile_sum);
      row_max[row] = new_max;
    }
    row_scale[row] = exp_diff;
  }
  return nz_flags;
}

template <int ROW_TILES, bool PAIRED, bool COMPENSATE_P,
          bool IS_INT8_PTH = false>
__global__ __launch_bounds__(256, ROW_TILES == 1 ? 3 : 2) void grouped_e4m3_2cta_partial_kernel(
    const __half* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int* __restrict__ block_table,
    const int* __restrict__ row_lengths, float* __restrict__ partial_out,
    float* __restrict__ partial_lse, int query_len, int max_splits,
    int min_tok_per_split, int max_num_blocks, int page_size, int64_t kb,
    int64_t kt, int64_t kh, int64_t vb, int64_t vt, int64_t vh, float qk_scale,
    float v_scale, int batch_size, int kv_heads,
    const float* __restrict__ k_scales = nullptr,
    const float* __restrict__ v_scales = nullptr, int64_t ksb = 0,
    int64_t kst = 0, int64_t ksh = 0, int64_t vsb = 0, int64_t vst = 0,
    int64_t vsh = 0) {
  using Smem = E4M3Long2CtaSmem<ROW_TILES, COMPENSATE_P, IS_INT8_PTH>;
  constexpr int Q_STRIDE = Smem::Q_STRIDE;
  constexpr int K_WARPS = Smem::K_WARPS;
  constexpr int K_SLICE = 256 / K_WARPS;
  constexpr int P_STRIDE = Smem::P_STRIDE;

  const int kv_head = blockIdx.x;
  const int split_id = blockIdx.y;
  const int group_idx = blockIdx.z;
  if (kv_head >= kv_heads || split_id >= max_splits ||
      group_idx >= batch_size) {
    return;
  }

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<Smem*>(smem_raw);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int a_row = ((lane & 16) ? 4 : 0) + (lane & 3);
  const int b_tok = qp * 8 + a_row;
  const int c0 = qp * 8 + (((lane >> 1) & 1) << 1);

  const int* req_lens =
      row_lengths + static_cast<int64_t>(group_idx) * query_len;
  int total_kv = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < query_len) total_kv = max(total_kv, __ldg(req_lens + i));
  }
  if (total_kv <= 0) return;

  const int active_splits = e4m3_2cta_active_splits(
      total_kv, max_splits, min_tok_per_split, query_len);
  if (split_id >= active_splits) return;

  if (tid < 8) {
    smem.row_lens[tid] = tid < query_len ? req_lens[tid] : 0;
  }
  if (tid < ROW_TILES * 8) {
    smem.row_max[tid] = kXQANegInf;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
  }
  __syncthreads();

  const int total_tiles = (total_kv + 31) >> 5;
  const int base_tiles = total_tiles / active_splits;
  const int extra_tiles = total_tiles - base_tiles * active_splits;
  const int split_tile_start =
      split_id * base_tiles + min(split_id, extra_tiles);
  const int split_tiles = base_tiles + (split_id < extra_tiles ? 1 : 0);
  const int split_start = split_tile_start << 5;
  const int split_end = min(total_kv, split_start + (split_tiles << 5));

  const int64_t panel = static_cast<int64_t>(group_idx) * kv_heads + kv_head;
  partial_out += panel * max_splits * query_len * 6 * 256;
  partial_lse += panel * max_splits * query_len * 6 * 2;

  if (split_start >= split_end) {
    if (tid < ROW_TILES * 8) {
      const int tok_idx = tid / 6;
      const int h_idx = tid % 6;
      if (tok_idx < query_len) {
        const int64_t lse_idx =
            (static_cast<int64_t>(split_id) * query_len + tok_idx) * 6 + h_idx;
        partial_lse[2 * lse_idx] = kXQANegInf;
        partial_lse[2 * lse_idx + 1] = 0.0f;
      }
    }
    return;
  }

  const uint4* q_vec = reinterpret_cast<const uint4*>(q);
  for (int idx = tid; idx < ROW_TILES * 8 * 32; idx += 256) {
    const int row = idx >> 5;
    const int vcol = idx & 31;
    const int tok_idx = row / 6;
    const int h_idx = row % 6;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (tok_idx < query_len) {
      const int64_t q_row =
          static_cast<int64_t>(group_idx) * query_len + tok_idx;
      val = __ldg(q_vec + (((q_row * kv_heads + kv_head) * 6 + h_idx) << 5) +
                  vcol);
    }
    *reinterpret_cast<uint4*>(smem.q + row * Q_STRIDE + (vcol << 3)) = val;
  }

  if (kv_head != 0) {
    k_cache += kv_head * kh;
    v_cache += kv_head * vh;
    if constexpr (IS_INT8_PTH) {
      k_scales += kv_head * ksh;
      v_scales += kv_head * vsh;
    }
  }
  const int* page_ids =
      block_table + static_cast<int64_t>(group_idx) * max_num_blocks;

  float out_acc[ROW_TILES][8] = {};
  const int ld_tok = tid >> 3;
  const int ld_sub = tid & 7;
  const int qk_rt = warp / K_WARPS;
  const int qk_kw = warp % K_WARPS;

  uint64_t v_lo0 = 0, v_hi0 = 0, v_lo1 = 0, v_hi1 = 0;
  float cur_v_sc = 0.0f;
  {
    const int kv_idx = split_start + ld_tok;
    const bool valid_kv = kv_idx < split_end;
    int64_t k_off = 0;
    int64_t v_off = 0;
    int page = 0;
    int in_page = 0;
    if (valid_kv) {
      if (page_size == 2048) {
        page = __ldg(&page_ids[kv_idx >> 11]);
        in_page = kv_idx & 2047;
      } else {
        page = __ldg(&page_ids[kv_idx / page_size]);
        in_page = kv_idx % page_size;
      }
      k_off = page * kb + in_page * kt;
      v_off = page * vb + in_page * vt;
    }
    uint64_t lo0, hi0, lo1, hi1;
    e4m3_2cta_load_kv_32B<PAIRED>(lo0, hi0, lo1, hi1, k_cache + k_off, ld_sub,
                                  valid_kv);
    e4m3_2cta_load_kv_32B<PAIRED>(v_lo0, v_hi0, v_lo1, v_hi1, v_cache + v_off,
                                  ld_sub, valid_kv);
    if constexpr (IS_INT8_PTH) {
      if (ld_sub == 0) {
        smem.k_scales[ld_tok] =
            valid_kv
                ? __ldg(&k_scales[static_cast<int64_t>(page) * ksb +
                                  static_cast<int64_t>(in_page) * kst]) *
                      qk_scale
                : 0.0f;
      }
      cur_v_sc = valid_kv
                     ? __ldg(&v_scales[static_cast<int64_t>(page) * vsb +
                                       static_cast<int64_t>(in_page) * vst])
                     : 0.0f;
      int8_2cta_unpack_k_32B(smem.kv, ld_tok, ld_sub, lo0, hi0, lo1, hi1);
    } else {
      e4m3_2cta_unpack_kv_32B(smem.kv, ld_tok, ld_sub, lo0, hi0, lo1, hi1);
    }
  }
  __syncthreads();

  for (int tile_start = split_start; tile_start < split_end; tile_start += 32) {
    const int valid_k = min(32, split_end - tile_start);
    const int next_tile = tile_start + 32;

    constexpr bool kEarlyPrefetchK = (ROW_TILES <= 4);
    uint64_t nk_lo0 = 0, nk_hi0 = 0, nk_lo1 = 0, nk_hi1 = 0;
    int64_t next_v_off = 0;
    int npage = 0;
    int next_in_page = 0;
    bool next_valid_kv = false;
    if (next_tile < split_end) {
      const int nkv_idx = next_tile + ld_tok;
      next_valid_kv = nkv_idx < split_end;
      int64_t next_k_off = 0;
      if (next_valid_kv) {
        if (page_size == 2048) {
          npage = __ldg(&page_ids[nkv_idx >> 11]);
          next_in_page = nkv_idx & 2047;
        } else {
          npage = __ldg(&page_ids[nkv_idx / page_size]);
          next_in_page = nkv_idx % page_size;
        }
        next_k_off = npage * kb + next_in_page * kt;
        next_v_off = npage * vb + next_in_page * vt;
      }
      if constexpr (kEarlyPrefetchK) {
        e4m3_2cta_load_kv_32B<PAIRED>(nk_lo0, nk_hi0, nk_lo1, nk_hi1,
                                      k_cache + next_k_off, ld_sub,
                                      next_valid_kv);
      }
    }

    float s_acc[8] = {};
    if (qk_rt < ROW_TILES) {
      const __half* q_row_ptr =
          smem.q + (qk_rt * 8 + a_row) * Q_STRIDE + qk_kw * K_SLICE;
      const __half* k_row_ptr =
          e4m3_2cta_kv_row_ptr(smem.kv, b_tok) + qk_kw * K_SLICE;
#pragma unroll
      for (int s = 0; s < (K_SLICE / 4); ++s) {
        const uint2 a = *reinterpret_cast<const uint2*>(q_row_ptr + s * 4);
        const uint2 b = *reinterpret_cast<const uint2*>(k_row_ptr + s * 4);
        e4m3_2cta_mma_m8n8k4_rc(s_acc, a.x, a.y, b.x, b.y);
      }
      if constexpr (K_WARPS > 1) {
        float* s_dst0 =
            &smem.scores[((qk_rt * 2 + 0) * K_WARPS + qk_kw) * 128 + lane * 4];
        float* s_dst1 =
            &smem.scores[((qk_rt * 2 + 1) * K_WARPS + qk_kw) * 128 + lane * 4];
        *reinterpret_cast<float4*>(s_dst0) =
            make_float4(s_acc[0], s_acc[1], s_acc[4], s_acc[5]);
        *reinterpret_cast<float4*>(s_dst1) =
            make_float4(s_acc[2], s_acc[3], s_acc[6], s_acc[7]);
      }
    }
    if (tid == 0) smem.p_nz_mask = 0u;
    __syncthreads();

    if constexpr (IS_INT8_PTH) {
      int8_2cta_unpack_v_32B(smem.kv, ld_tok, ld_sub, v_lo0, v_hi0, v_lo1,
                             v_hi1, cur_v_sc);
    } else {
      e4m3_2cta_unpack_kv_32B(smem.kv, ld_tok, ld_sub, v_lo0, v_hi0, v_lo1,
                              v_hi1);
    }
    if (next_tile < split_end) {
      e4m3_2cta_load_kv_32B<PAIRED>(v_lo0, v_hi0, v_lo1, v_hi1,
                                    v_cache + next_v_off, ld_sub,
                                    next_valid_kv);
      if constexpr (IS_INT8_PTH) {
        cur_v_sc = next_valid_kv
                       ? __ldg(&v_scales[static_cast<int64_t>(npage) * vsb +
                                         static_cast<int64_t>(next_in_page) *
                                             vst])
                       : 0.0f;
      }
    }

    const float sc_c0 = IS_INT8_PTH ? smem.k_scales[c0 + 0] : qk_scale;
    const float sc_c1 = IS_INT8_PTH ? smem.k_scales[c0 + 1] : qk_scale;
    const float sc_c2 = IS_INT8_PTH ? smem.k_scales[c0 + 4] : qk_scale;
    const float sc_c3 = IS_INT8_PTH ? smem.k_scales[c0 + 5] : qk_scale;

    if constexpr (K_WARPS == 1) {
      if (warp < ROW_TILES) {
        const int r0 = warp * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
        uint32_t nz = e4m3_2cta_softmax_subrow<COMPENSATE_P, P_STRIDE>(
            r0, c0, s_acc[0] * sc_c0, s_acc[1] * sc_c1, s_acc[4] * sc_c2,
            s_acc[5] * sc_c3, valid_k, tile_start, query_len, smem.row_lens,
            smem.row_max, smem.row_sum, smem.row_scale, smem.p_hi, smem.p_lo,
            lane);
        nz |= e4m3_2cta_softmax_subrow<COMPENSATE_P, P_STRIDE>(
            r0 + 2, c0, s_acc[2] * sc_c0, s_acc[3] * sc_c1, s_acc[6] * sc_c2,
            s_acc[7] * sc_c3, valid_k, tile_start, query_len, smem.row_lens,
            smem.row_max, smem.row_sum, smem.row_scale, smem.p_hi, smem.p_lo,
            lane);
        uint32_t wmask = 0u;
        if (__any_sync(0xffffffffu, (nz & 1u) != 0u)) wmask |= (1u << warp);
        if constexpr (COMPENSATE_P) {
          if (__any_sync(0xffffffffu, (nz & 2u) != 0u))
            wmask |= (1u << (warp + 8));
        }
        if (lane == 0 && wmask != 0u) atomicOr(&smem.p_nz_mask, wmask);
      }
    } else {
      if (warp < ROW_TILES * 2) {
        float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int kw = 0; kw < K_WARPS; ++kw) {
          const float4 p4 = *reinterpret_cast<const float4*>(
              &smem.scores[(warp * K_WARPS + kw) * 128 + lane * 4]);
          sum4.x += p4.x;
          sum4.y += p4.y;
          sum4.z += p4.z;
          sum4.w += p4.w;
        }
        const int rt = warp >> 1;
        const int sr = warp & 1;
        const int r0 = rt * 8 + sr * 2 + ((lane & 16) ? 4 : 0) + (lane & 1);
        const uint32_t nz = e4m3_2cta_softmax_subrow<COMPENSATE_P, P_STRIDE>(
            r0, c0, sum4.x * sc_c0, sum4.y * sc_c1, sum4.z * sc_c2,
            sum4.w * sc_c3, valid_k, tile_start, query_len, smem.row_lens,
            smem.row_max, smem.row_sum, smem.row_scale, smem.p_hi, smem.p_lo,
            lane);
        uint32_t wmask = 0u;
        if (__any_sync(0xffffffffu, (nz & 1u) != 0u)) wmask |= (1u << rt);
        if constexpr (COMPENSATE_P) {
          if (__any_sync(0xffffffffu, (nz & 2u) != 0u))
            wmask |= (1u << (rt + 8));
        }
        if (lane == 0 && wmask != 0u) atomicOr(&smem.p_nz_mask, wmask);
      }
    }
    __syncthreads();

    const uint32_t p_nz_mask = smem.p_nz_mask;
    if (p_nz_mask != 0u) {
      const int v_bk = lane & 3;
      const int v_bc = warp * 32 + qp * 8 + ((lane & 16) ? 4 : 0);
      const __half* v_base_ptr =
          smem.kv + (v_bk & 2) * 272 + (v_bk & 1) * 260 + v_bc;
      uint2 v_hi_all[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        v_hi_all[s] = *reinterpret_cast<const uint2*>(v_base_ptr + s * 1092);
      }
      const __half2 scale_lo = __float2half2_rn(1.0f / 2048.0f);
#pragma unroll
      for (int rt = 0; rt < ROW_TILES; ++rt) {
        const bool has_phi = (p_nz_mask & (1u << rt)) != 0u;
        const bool has_plo =
            COMPENSATE_P && ((p_nz_mask & (1u << (rt + 8))) != 0u);
        const int r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
        const float s0 = smem.row_scale[r0];
        const float s1 = smem.row_scale[r0 + 2];
        if (!has_phi && !has_plo) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            out_acc[rt][i] *= (i & 2) ? s1 : s0;
          }
          continue;
        }
        float tile_acc[8] = {};
        float tile_acc_lo[ROW_TILES > 1 ? 8 : 1] = {};
        const int pr = rt * 8 + a_row;
        if (has_phi) {
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const uint2 phi = *reinterpret_cast<const uint2*>(
                smem.p_hi + pr * P_STRIDE + s * 4);
            e4m3_2cta_mma_m8n8k4_rr(tile_acc, phi.x, phi.y, v_hi_all[s].x,
                                    v_hi_all[s].y);
          }
        }
        if constexpr (COMPENSATE_P) {
          if (has_plo) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
              const uint2 plo = *reinterpret_cast<const uint2*>(
                  smem.p_lo + pr * P_STRIDE + s * 4);
              if constexpr (ROW_TILES == 1) {
                union {
                  uint32_t u;
                  __half2 h2;
                } p0{v_hi_all[s].x}, p1{v_hi_all[s].y};
                p0.h2 = __hmul2(p0.h2, scale_lo);
                p1.h2 = __hmul2(p1.h2, scale_lo);
                e4m3_2cta_mma_m8n8k4_rr(tile_acc, plo.x, plo.y, p0.u, p1.u);
              } else {
                e4m3_2cta_mma_m8n8k4_rr(tile_acc_lo, plo.x, plo.y,
                                        v_hi_all[s].x, v_hi_all[s].y);
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float t = tile_acc[i];
          if constexpr (COMPENSATE_P && ROW_TILES > 1) {
            if (has_plo) t = fmaf(tile_acc_lo[i], 1.0f / 2048.0f, t);
          }
          out_acc[rt][i] = fmaf(out_acc[rt][i], (i & 2) ? s1 : s0, t);
        }
      }
    } else {
#pragma unroll
      for (int rt = 0; rt < ROW_TILES; ++rt) {
        const int r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
        const float s0 = smem.row_scale[r0];
        const float s1 = smem.row_scale[r0 + 2];
        if (s0 != 1.0f || s1 != 1.0f) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            out_acc[rt][i] *= (i & 2) ? s1 : s0;
          }
        }
      }
    }

    if (next_tile < split_end) {
      if constexpr (!kEarlyPrefetchK) {
        const int kv_idx = next_tile + ld_tok;
        const bool valid_kv = kv_idx < split_end;
        int64_t k_off = 0;
        if (valid_kv) {
          const int page = __ldg(&page_ids[kv_idx / page_size]);
          k_off = page * kb + (kv_idx % page_size) * kt;
        }
        e4m3_2cta_load_kv_32B<PAIRED>(nk_lo0, nk_hi0, nk_lo1, nk_hi1,
                                      k_cache + k_off, ld_sub, valid_kv);
      }
      float next_k_sc = 0.0f;
      if constexpr (IS_INT8_PTH) {
        if (ld_sub == 0 && next_valid_kv) {
          next_k_sc =
              __ldg(&k_scales[static_cast<int64_t>(npage) * ksb +
                              static_cast<int64_t>(next_in_page) * kst]) *
              qk_scale;
        }
      }
      __syncthreads();
      if constexpr (IS_INT8_PTH) {
        if (ld_sub == 0) {
          smem.k_scales[ld_tok] = next_k_sc;
        }
        int8_2cta_unpack_k_32B(smem.kv, ld_tok, ld_sub, nk_lo0, nk_hi0, nk_lo1,
                               nk_hi1);
      } else {
        e4m3_2cta_unpack_kv_32B(smem.kv, ld_tok, ld_sub, nk_lo0, nk_hi0, nk_lo1,
                                nk_hi1);
      }
      __syncthreads();
    }
  }

  const int d_col = warp * 32 + c0;
#pragma unroll
  for (int rt = 0; rt < ROW_TILES; ++rt) {
    const int r0 = rt * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
#pragma unroll
    for (int sr = 0; sr < 2; ++sr) {
      const int row = r0 + sr * 2;
      const int tok_idx = row / 6;
      const int h_idx = row % 6;
      if (tok_idx < query_len) {
        const float sum = smem.row_sum[row];
        const float sc = sum > 0.0f ? v_scale : 0.0f;
        float* dst =
            partial_out +
            (((static_cast<int64_t>(split_id) * query_len + tok_idx) * 6 +
              h_idx) *
                 256 +
             d_col);
        const int b = sr * 2;
        *reinterpret_cast<float2*>(dst + 0) =
            make_float2(out_acc[rt][b] * sc, out_acc[rt][b + 1] * sc);
        *reinterpret_cast<float2*>(dst + 4) =
            make_float2(out_acc[rt][b + 4] * sc, out_acc[rt][b + 5] * sc);
      }
    }
  }
  if (tid < ROW_TILES * 8) {
    const int tok_idx = tid / 6;
    const int h_idx = tid % 6;
    if (tok_idx < query_len) {
      const float sum = smem.row_sum[tid];
      const int64_t lse_idx =
          (static_cast<int64_t>(split_id) * query_len + tok_idx) * 6 + h_idx;
      partial_lse[2 * lse_idx] = sum > 0.0f ? smem.row_max[tid] : kXQANegInf;
      partial_lse[2 * lse_idx + 1] = sum;
    }
  }
}

template <int MAX_SPLITS = 240>
__global__ __launch_bounds__(256, 4) void grouped_e4m3_parallel_combine_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse, const int* __restrict__ row_lengths,
    __half* __restrict__ out, int query_len, int max_splits,
    int min_tok_per_split, int kv_heads) {
  const int token_idx = blockIdx.x >> 2;
  const int d_base = (blockIdx.x & 3) << 6;
  const int head_idx = blockIdx.y % 6;
  const int kv_head = blockIdx.y / 6;
  const int req_idx = blockIdx.z;
  if (token_idx >= query_len || kv_head >= kv_heads) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t out_row_base =
      ((static_cast<int64_t>(req_idx) * query_len + token_idx) * kv_heads +
       kv_head) *
          6 * 256 +
      head_idx * 256 + d_base;

  const int* req_lens = row_lengths + static_cast<int64_t>(req_idx) * query_len;
  if (req_lens[token_idx] <= 0) {
    if (tid < 64) {
      out[out_row_base + tid] = __float2half_rn(0.0f);
    }
    return;
  }

  int total_kv = 0;
  for (int i = 0; i < query_len; ++i) total_kv = max(total_kv, req_lens[i]);
  const int active_splits = e4m3_2cta_active_splits(
      total_kv, max_splits, min_tok_per_split, query_len);

  const int64_t panel = static_cast<int64_t>(req_idx) * kv_heads + kv_head;
  partial_out += panel * max_splits * query_len * 6 * 256;
  partial_lse += panel * max_splits * query_len * 6 * 2;

  if (active_splits == 1) {
    if (tid < 64) {
      const int64_t idx = (static_cast<int64_t>(token_idx) * 6 + head_idx) * 2;
      const float sum = partial_lse[idx + 1];
      const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
      const float val =
          partial_out[(token_idx * 6 + head_idx) * 256 + d_base + tid] *
          inv_sum;
      out[out_row_base + tid] = __float2half_rn(val);
    }
    return;
  }

  __shared__ float s_lse[MAX_SPLITS];
  __shared__ float s_sum[MAX_SPLITS];
  __shared__ float s_weight[MAX_SPLITS];
  __shared__ float s_warp[8];
  __shared__ float4 s_acc[16][16];

  float local_max = kXQANegInf;
  for (int s = tid; s < active_splits; s += 256) {
    const int64_t idx =
        ((static_cast<int64_t>(s) * query_len + token_idx) * 6 + head_idx) * 2;
    const float2 v = *reinterpret_cast<const float2*>(partial_lse + idx);
    s_lse[s] = v.x;
    s_sum[s] = v.y;
    local_max = fmaxf(local_max, v.x);
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, m));
  }
  if (lane == 0) s_warp[warp] = local_max;
  __syncthreads();
  float max_lse = s_warp[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) max_lse = fmaxf(max_lse, s_warp[w]);

  float local_denom = 0.0f;
  for (int s = tid; s < active_splits; s += 256) {
    const float m = s_lse[s];
    float w = 0.0f;
    if (m > -1.0e20f) {
      w = __expf(fmaxf(m - max_lse, -80.0f));
      local_denom = fmaf(w, s_sum[s], local_denom);
    }
    s_weight[s] = w;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    local_denom += __shfl_xor_sync(0xffffffffu, local_denom, m);
  }
  if (lane == 0) s_warp[warp] = local_denom;
  __syncthreads();
  float total_denom = s_warp[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) total_denom += s_warp[w];
  const float inv_sum = total_denom > 0.0f ? 1.0f / total_denom : 0.0f;

  const int d_vec = tid & 15;
  const int s_grp = tid >> 4;
  float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float* p_base =
      partial_out + (token_idx * 6 + head_idx) * 256 + d_base + (d_vec << 2);
  const int64_t split_stride = static_cast<int64_t>(query_len) * 6 * 256;
  for (int s = s_grp; s < active_splits; s += 16) {
    const float w = s_weight[s] * inv_sum;
    if (w > 0.0f) {
      const float4 p4 =
          *reinterpret_cast<const float4*>(p_base + s * split_stride);
      acc4.x = fmaf(w, p4.x, acc4.x);
      acc4.y = fmaf(w, p4.y, acc4.y);
      acc4.z = fmaf(w, p4.z, acc4.z);
      acc4.w = fmaf(w, p4.w, acc4.w);
    }
  }
  s_acc[s_grp][d_vec] = acc4;
  __syncthreads();

  if (tid < 64) {
    const int dv = tid >> 2;
    const int comp = tid & 3;
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      acc += reinterpret_cast<const float*>(&s_acc[g][dv])[comp];
    }
    out[out_row_base + tid] = __float2half_rn(acc);
  }
}

constexpr int kMaxWorkspacePanelSplits = 160;

struct E4M3Split160Workspace {
  int device = -1;
  cudaStream_t stream = nullptr;
  const void* caller_ptr = nullptr;
  int64_t panel_splits = 0;
  at::Tensor partial;
  at::Tensor lse;
};

std::mutex& e4m3_split160_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<E4M3Split160Workspace>& e4m3_split160_bank() {
  static std::vector<E4M3Split160Workspace> bank;
  return bank;
}

void warm_e4m3_split160_workspace(const at::Tensor& partial,
                                  const at::Tensor& lse, int64_t panel_splits,
                                  cudaStream_t stream) {
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture_err =
      cudaStreamIsCapturing(stream, &capture_status);
  if (capture_err != cudaSuccess ||
      capture_status != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return;
  }
  const int device = partial.get_device();
  const void* caller_ptr = partial.data_ptr();
  const int64_t needed =
      std::max<int64_t>(panel_splits, kMaxWorkspacePanelSplits);
  auto& bank = e4m3_split160_bank();
  std::lock_guard<std::mutex> lock(e4m3_split160_mutex());
  for (const auto& entry : bank) {
    if (entry.device == device && entry.panel_splits >= needed) {
      return;
    }
  }
  try {
    auto ws_partial = at::empty({needed, 8, 6, 256}, partial.options());
    auto ws_lse = at::empty({needed, 8, 6, 2}, lse.options());
    bank.push_back({device, stream, caller_ptr, needed, std::move(ws_partial),
                    std::move(ws_lse)});
  } catch (...) {
    (void)cudaGetLastError();
  }
}

void resolve_e4m3_split160_workspace(at::Tensor& partial, at::Tensor& lse,
                                     int64_t batch_size, int64_t panels,
                                     int query_len, cudaStream_t stream,
                                     float*& partial_ptr, float*& lse_ptr,
                                     int& max_splits) {
  const int64_t kv_heads = panels / std::max<int64_t>(1, batch_size);
  const int base_splits =
      query_len == 1 ? 240 : (query_len <= 5 ? 160 : 80);
  const int target_splits = std::max(
      20, base_splits / static_cast<int>(std::max<int64_t>(1, batch_size)));
  const int64_t panel_splits = panels * target_splits;
  if (target_splits * query_len <= 80 * 8) {
    partial_ptr = partial.data_ptr<float>();
    lse_ptr = lse.data_ptr<float>();
    max_splits = target_splits;
    return;
  }
  const int device = partial.get_device();
  const void* caller_ptr = partial.data_ptr();
  auto& bank = e4m3_split160_bank();
  std::lock_guard<std::mutex> lock(e4m3_split160_mutex());
  for (const auto& entry : bank) {
    if (entry.device == device && entry.caller_ptr == caller_ptr &&
        entry.panel_splits >= panel_splits) {
      partial_ptr = entry.partial.data_ptr<float>();
      lse_ptr = entry.lse.data_ptr<float>();
      max_splits = target_splits;
      return;
    }
  }
  for (const auto& entry : bank) {
    if (entry.device == device && entry.stream == stream &&
        entry.panel_splits >= panel_splits) {
      partial_ptr = entry.partial.data_ptr<float>();
      lse_ptr = entry.lse.data_ptr<float>();
      max_splits = target_splits;
      return;
    }
  }
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture_err =
      cudaStreamIsCapturing(stream, &capture_status);
  if (capture_err == cudaSuccess &&
      capture_status == cudaStreamCaptureStatusNone) {
    try {
      const int64_t alloc_ps =
          std::max<int64_t>(panel_splits, kv_heads * kMaxWorkspacePanelSplits);
      auto ws_partial = at::empty({alloc_ps, 8, 6, 256}, partial.options());
      auto ws_lse = at::empty({alloc_ps, 8, 6, 2}, lse.options());
      partial_ptr = ws_partial.data_ptr<float>();
      lse_ptr = ws_lse.data_ptr<float>();
      max_splits = target_splits;
      bank.push_back({device, stream, caller_ptr, alloc_ps,
                      std::move(ws_partial), std::move(ws_lse)});
      return;
    } catch (...) {
      (void)cudaGetLastError();
    }
  } else {
    (void)cudaGetLastError();
  }
  for (const auto& entry : bank) {
    if (entry.device == device && entry.panel_splits >= panel_splits) {
      partial_ptr = entry.partial.data_ptr<float>();
      lse_ptr = entry.lse.data_ptr<float>();
      max_splits = target_splits;
      return;
    }
  }
  partial_ptr = partial.data_ptr<float>();
  lse_ptr = lse.data_ptr<float>();
  max_splits = (80 * 8) / query_len;
}

}  // namespace

at::Tensor private_grouped_e4m3_fp32_paged(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor& out, const at::Tensor& block_table,
    const at::Tensor& row_lengths, at::Tensor& partial, at::Tensor& lse,
    float scale, float k_scale, float v_scale) {
  TORCH_CHECK(
      q.is_cuda() && q.scalar_type() == at::kHalf && q.is_contiguous() &&
          q.dim() == 3 && q.size(0) >= 1 && q.size(1) > 0 &&
          q.size(1) % 6 == 0 && q.size(2) == 256,
      "E4M3 grouped FP32 requires contiguous CUDA FP16 Q [rows,6*Hkv,256]");
  TORCH_CHECK(k.dim() == 4 && k.size(2) * 6 == q.size(1) && k.size(3) == 256 &&
                  k.size(1) > 0 && k.size(1) % 16 == 0 &&
                  k.scalar_type() == at::kByte &&
                  v.scalar_type() == at::kByte && v.sizes() == k.sizes(),
              "E4M3 grouped FP32 requires supported uint8 paged KV "
              "[pages,page,Hkv,256]");
  const int64_t batch_size = block_table.dim() == 2 ? block_table.size(0) : 0;
  TORCH_CHECK(
      block_table.dim() == 2 && batch_size >= 1 &&
          block_table.is_contiguous() &&
          block_table.scalar_type() == at::kInt && block_table.size(1) > 0 &&
          block_table.size(1) <= (INT_MAX - 4096) / k.size(1) &&
          q.size(0) % batch_size == 0 && q.size(0) / batch_size >= 1 &&
          q.size(0) / batch_size <= 8 &&
          row_lengths.sizes() == at::IntArrayRef({q.size(0)}) &&
          row_lengths.scalar_type() == at::kInt && row_lengths.is_contiguous(),
      "E4M3 grouped FP32 requires request-major q1..8 "
      "and per-query int32 lengths");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() &&
                  out.scalar_type() == at::kHalf,
              "E4M3 grouped FP32 output must be contiguous FP16 and Q-shaped");
  const int64_t panels = batch_size * k.size(2);
  const bool workspace_shapes =
      panels == 1
          ? (partial.sizes() == at::IntArrayRef({80, 8, 6, 256}) &&
             lse.sizes() == at::IntArrayRef({80, 8, 6, 2}))
          : (partial.sizes() == at::IntArrayRef({panels, 80, 8, 6, 256}) &&
             lse.sizes() == at::IntArrayRef({panels, 80, 8, 6, 2}));
  TORCH_CHECK(workspace_shapes && partial.is_contiguous() &&
                  partial.scalar_type() == at::kFloat && lse.is_contiguous() &&
                  lse.scalar_type() == at::kFloat,
              "E4M3 grouped FP32 requires request-major FP32 numerator "
              "and max/sum workspaces");
  TORCH_CHECK(
      std::isfinite(scale) && std::isfinite(k_scale) &&
          std::isfinite(v_scale) && k_scale > 0 && v_scale > 0,
      "E4M3 grouped FP32 requires finite scale and positive finite KV scales");
  for (const auto* t :
       {&k, &v, static_cast<const at::Tensor*>(&out), &block_table,
        &row_lengths, static_cast<const at::Tensor*>(&partial),
        static_cast<const at::Tensor*>(&lse)}) {
    TORCH_CHECK(t->device() == q.device(),
                "E4M3 grouped tensors must share device");
  }
  for (const auto* t : {&k, &v}) {
    // Explicit-row FP32 groups retain the 8-byte loader. The dense q8
    // verifier's paired loader requires 16-byte strides and is gated there;
    // inheriting it here would truncate valid 8-but-not-16-byte offsets.
    TORCH_CHECK(t->stride(3) == 1 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "E4M3 grouped KV requires aligned contiguous head dimension");
    for (int i = 0; i < 3; ++i)
      TORCH_CHECK(t->stride(i) % 8 == 0,
                  "E4M3 grouped KV strides must be multiples of 8");
  }
  c10::cuda::CUDAGuard guard(q.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "E4M3 grouped FP32 supports SM70 only");
  TORCH_CHECK(batch_size <= properties->maxGridSize[2],
              "request count exceeds the device grid capacity");
  TORCH_CHECK(k.size(2) <= properties->maxGridSize[0] &&
                  q.size(1) <= properties->maxGridSize[1],
              "head count exceeds the device grid capacity");
  // A contiguous FP16 view can start at a half-element storage offset.
  // The shared-Q feed uses uint4 loads; only those exceptional views need
  // an aligned, stream-local copy. Ordinary model Q keeps the original path.
  const at::Tensor aligned_q =
      reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 ? q : q.clone();
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  bool paired = true;
  for (const auto* tensor : {&k, &v}) {
    for (int dim = 0; dim < 3; ++dim)
      paired = paired && tensor->stride(dim) % 16 == 0;
  }
  const int query_len = static_cast<int>(q.size(0) / batch_size);
  if (query_len * kGroupedVerifyHeads > 32) {
    // Six to eight rows per request (the DFlash2 q8 verifier) keep the
    // 48-row packed kernel: one 512-thread CTA per split reads each KV tile
    // once for all 48 rows. The 2-CTA kernel below runs these widths with a
    // single K warp and is ~12% slower per step at 64K, B1 and B4.
    auto kernel =
        query_len == 8
            ? (paired ? flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_FP8_E4M3, false, float,
                            true, true, true, 48, true>
                      : flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_FP8_E4M3, false, float,
                            true, true, false, 48, true>)
            : (paired ? flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_FP8_E4M3, false, float,
                            true, true, true, 48>
                      : flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_FP8_E4M3, false, float,
                            true, true, false, 48>);
    constexpr int kSmemBytes = sizeof(GroupedE4M3SmemLayout<48, 264>);
    TORCH_CHECK(properties->sharedMemPerBlockOptin >= kSmemBytes,
                "E4M3 attention exceeds device opt-in shared memory");
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<dim3(k.size(2), 80, static_cast<unsigned>(batch_size)),
             kGroupedVerifyThreads, kSmemBytes, stream>>>(
        reinterpret_cast<const __half*>(aligned_q.data_ptr()), k.data_ptr(),
        v.data_ptr(), block_table.data_ptr<int>(), row_lengths.data_ptr<int>(),
        partial.data_ptr<float>(), lse.data_ptr<float>(), query_len,
        block_table.size(1), k.size(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), scale * k_scale, v_scale,
        nullptr, static_cast<int>(batch_size), row_lengths.data_ptr<int>(),
        k.size(2), nullptr, nullptr, 0, 0, 0, 0, 0, 0);
    flash_attention_grouped_verify_e5m2_combine_kernel<8, false, float, true>
        <<<dim3(query_len, q.size(1), static_cast<unsigned>(batch_size)),
           kGroupedVerifyHeadDim, 0, stream>>>(
            partial.data_ptr<float>(), lse.data_ptr<float>(),
            row_lengths.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr()), query_len,
            row_lengths.data_ptr<int>(), k.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  const int row_tiles = (query_len * kGroupedVerifyHeads + 7) / 8;
  constexpr int kMinTokensPerSplit = 32;
  float* partial_ptr = nullptr;
  float* lse_ptr = nullptr;
  int max_splits = 80;
  resolve_e4m3_split160_workspace(partial, lse, batch_size, panels, query_len,
                                  stream, partial_ptr, lse_ptr, max_splits);
  const int64_t max_possible_kv = block_table.size(1) * k.size(1);
  const int panel_split_cap = std::max(
      20, (row_tiles == 1 ? 240 : (query_len <= 5 ? 160 : 80)) /
              static_cast<int>(std::max<int64_t>(1, batch_size)));
  const int l2_split_cap = std::max(
      10,
      static_cast<int>(800 / std::max<int64_t>(1, batch_size * query_len)));
  const int split_cap =
      std::min(max_splits, std::min(panel_split_cap, l2_split_cap));
  const int launch_splits = max_possible_kv <= 256
                                ? 1
                                : static_cast<int>(std::min<int64_t>(
                                      split_cap, (max_possible_kv + 63) / 64));

  auto launch = [&](auto rt_tag, auto paired_tag) {
    constexpr int RT = decltype(rt_tag)::value;
    constexpr bool P = decltype(paired_tag)::value;
    constexpr bool kCompP = (RT == 1);
    constexpr int kSmemBytes = sizeof(E4M3Long2CtaSmem<RT, kCompP>);
    TORCH_CHECK(properties->sharedMemPerBlockOptin >= kSmemBytes,
                "E4M3 attention exceeds device opt-in shared memory");
    auto kernel = grouped_e4m3_2cta_partial_kernel<RT, P, kCompP>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<dim3(k.size(2), launch_splits, static_cast<unsigned>(batch_size)),
             256, kSmemBytes, stream>>>(
        reinterpret_cast<const __half*>(aligned_q.data_ptr()),
        k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(),
        block_table.data_ptr<int>(), row_lengths.data_ptr<int>(), partial_ptr,
        lse_ptr, query_len, launch_splits, kMinTokensPerSplit,
        block_table.size(1), k.size(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), scale * k_scale, v_scale,
        static_cast<int>(batch_size), static_cast<int>(k.size(2)), nullptr,
        nullptr, 0, 0, 0, 0, 0, 0);
  };
  auto dispatch_rt = [&](auto paired_tag) {
    if (row_tiles == 1) {
      launch(std::integral_constant<int, 1>{}, paired_tag);
    } else if (row_tiles == 2) {
      launch(std::integral_constant<int, 2>{}, paired_tag);
    } else if (row_tiles == 3) {
      launch(std::integral_constant<int, 3>{}, paired_tag);
    } else if (row_tiles == 4) {
      launch(std::integral_constant<int, 4>{}, paired_tag);
    } else {
      launch(std::integral_constant<int, 6>{}, paired_tag);
    }
  };
  if (paired) {
    dispatch_rt(std::true_type{});
  } else {
    dispatch_rt(std::false_type{});
  }
  grouped_e4m3_parallel_combine_kernel<240>
      <<<dim3(query_len * 4, q.size(1), static_cast<unsigned>(batch_size)), 256,
         0, stream>>>(partial_ptr, lse_ptr, row_lengths.data_ptr<int>(),
                      reinterpret_cast<__half*>(out.data_ptr()), query_len,
                      launch_splits, kMinTokensPerSplit,
                      static_cast<int>(k.size(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor private_grouped_fp16_fp32_paged(const at::Tensor& q,
                                           const at::Tensor& k,
                                           const at::Tensor& v, at::Tensor& out,
                                           const at::Tensor& block_table,
                                           const at::Tensor& row_lengths,
                                           at::Tensor& partial, at::Tensor& lse,
                                           float scale, bool short_splits) {
  TORCH_CHECK(
      k.dim() == 4 && k.size(2) >= 1 && k.size(3) == 256 && k.size(1) > 0 &&
          k.size(1) % 16 == 0 && k.scalar_type() == at::kHalf &&
          v.scalar_type() == at::kHalf && v.sizes() == k.sizes(),
      "FP16 grouped FP32 requires supported FP16 paged KV [pages,page,Hkv,256]");
  const int64_t kv_heads = k.size(2);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf &&
                  q.is_contiguous() && q.dim() == 3 && q.size(0) >= 2 &&
                  q.size(1) == 6 * kv_heads && q.size(2) == 256,
              "FP16 grouped FP32 requires contiguous CUDA FP16 Q [rows,6*Hkv,256]");
  const int64_t batch_size = block_table.dim() == 2 ? block_table.size(0) : 0;
  const int64_t panels = batch_size * kv_heads;
  TORCH_CHECK(
      block_table.dim() == 2 && batch_size >= 1 && batch_size <= 16 &&
          panels <= 65535 && block_table.is_contiguous() &&
          block_table.scalar_type() == at::kInt && block_table.size(1) > 0 &&
          block_table.size(1) <= (INT_MAX - 4096) / k.size(1) &&
          q.size(0) % batch_size == 0 && q.size(0) / batch_size >= 2 &&
          q.size(0) / batch_size <= 8 &&
          row_lengths.sizes() == at::IntArrayRef({q.size(0)}) &&
          row_lengths.scalar_type() == at::kInt && row_lengths.is_contiguous(),
      "FP16 grouped FP32 requires request-major q2..8/B1..16 "
      "and per-query int32 lengths");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() &&
                  out.scalar_type() == at::kHalf,
              "FP16 grouped FP32 output must be contiguous FP16 and Q-shaped");
  const bool workspace_shapes =
      panels == 1
          ? ((partial.sizes() == at::IntArrayRef({80, 8, 6, 256}) &&
              lse.sizes() == at::IntArrayRef({80, 8, 6, 2})) ||
             (partial.sizes() == at::IntArrayRef({1, 80, 8, 6, 256}) &&
              lse.sizes() == at::IntArrayRef({1, 80, 8, 6, 2})))
          : (partial.sizes() == at::IntArrayRef({panels, 80, 8, 6, 256}) &&
             lse.sizes() == at::IntArrayRef({panels, 80, 8, 6, 2}));
  TORCH_CHECK(workspace_shapes && partial.is_contiguous() &&
                  partial.scalar_type() == at::kFloat && lse.is_contiguous() &&
                  lse.scalar_type() == at::kFloat,
              "FP16 grouped FP32 requires panel-major FP32 numerator "
              "and max/sum workspaces");
  TORCH_CHECK(std::isfinite(scale),
              "FP16 grouped FP32 requires finite attention scale");
  for (const auto* t :
       {&k, &v, static_cast<const at::Tensor*>(&out), &block_table,
        &row_lengths, static_cast<const at::Tensor*>(&partial),
        static_cast<const at::Tensor*>(&lse)}) {
    TORCH_CHECK(t->device() == q.device(),
                "FP16 grouped tensors must share device");
  }
  for (const auto* t : {&k, &v}) {
    // The FP16 loader reads eight half elements per aligned vector.
    TORCH_CHECK(t->stride(3) == 1 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "FP16 grouped KV requires aligned contiguous head dimension");
    for (int i = 0; i < 3; ++i)
      TORCH_CHECK(t->stride(i) % 8 == 0,
                  "FP16 grouped KV strides must be multiples of 8");
  }
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
              "FP16 grouped Q must be aligned for vector loads");
  c10::cuda::CUDAGuard guard(q.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "FP16 grouped FP32 supports SM70 only");
  TORCH_CHECK(properties->sharedMemPerBlockOptin >= sizeof(GroupedVerifySmem),
              "FP16 grouped workspace exceeds opt-in shared memory");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto kernel =
      short_splits
          ? flash_attention_grouped_verify_fp16_fp32_partial_kernel<true>
          : flash_attention_grouped_verify_fp16_fp32_partial_kernel<false>;
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           sizeof(GroupedVerifySmem)));
  const int query_len = static_cast<int>(q.size(0) / batch_size);
  const int kv_heads_i32 = static_cast<int>(kv_heads);
  kernel<<<dim3(80, static_cast<unsigned>(panels)), kGroupedVerifyThreads,
           sizeof(GroupedVerifySmem), stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), k.data_ptr(), v.data_ptr(),
      block_table.data_ptr<int>(), row_lengths.data_ptr<int>(),
      partial.data_ptr<float>(), lse.data_ptr<float>(), query_len,
      block_table.size(1), k.size(1), k.stride(0), k.stride(1), k.stride(2),
      v.stride(0), v.stride(1), v.stride(2), scale, kv_heads_i32);
  if (short_splits) {
    flash_attention_grouped_verify_e5m2_combine_kernel<8, false, float, true,
                                                       true>
        <<<dim3(query_len, static_cast<unsigned>(6 * kv_heads),
                static_cast<unsigned>(batch_size)),
           kGroupedVerifyHeadDim, 0, stream>>>(
            partial.data_ptr<float>(), lse.data_ptr<float>(),
            row_lengths.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr()), query_len,
            row_lengths.data_ptr<int>(), kv_heads_i32);
  } else {
    flash_attention_grouped_verify_e5m2_combine_kernel<8, false, float, true>
        <<<dim3(query_len, static_cast<unsigned>(6 * kv_heads),
                static_cast<unsigned>(batch_size)),
           kGroupedVerifyHeadDim, 0, stream>>>(
            partial.data_ptr<float>(), lse.data_ptr<float>(),
            row_lengths.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr()), query_len,
            row_lengths.data_ptr<int>(), kv_heads_i32);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
at::Tensor private_grouped_int8_pth_fp32_paged(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& k_scales, const at::Tensor& v_scales, at::Tensor& out,
    const at::Tensor& block_table, const at::Tensor& row_lengths,
    at::Tensor& partial, at::Tensor& lse, float scale) {
  TORCH_CHECK(
      q.is_cuda() && q.scalar_type() == at::kHalf && q.is_contiguous() &&
          q.dim() == 3 && q.size(0) >= 1 && q.size(1) > 0 &&
          q.size(1) % 6 == 0 && q.size(2) == 256,
      "INT8 PTH grouped FP32 requires contiguous CUDA FP16 Q [rows,6*Hkv,256]");
  TORCH_CHECK(k.dim() == 4 && k.size(2) * 6 == q.size(1) && k.size(3) == 256 &&
                  k.size(1) > 0 && k.size(1) % 16 == 0 &&
                  k.scalar_type() == at::kChar &&
                  v.scalar_type() == at::kChar && v.sizes() == k.sizes(),
              "INT8 PTH grouped FP32 requires int8 paged KV [pages,page,Hkv,256]");
  TORCH_CHECK(
      k_scales.dim() == 3 && v_scales.sizes() == k_scales.sizes() &&
          k_scales.scalar_type() == at::kFloat &&
          v_scales.scalar_type() == at::kFloat &&
          k_scales.size(0) == k.size(0) && k_scales.size(1) == k.size(1) &&
          k_scales.size(2) == k.size(2),
      "INT8 PTH grouped FP32 requires matching float32 per-token-head scales");
  const int64_t batch_size = block_table.dim() == 2 ? block_table.size(0) : 0;
  TORCH_CHECK(
      block_table.dim() == 2 && batch_size >= 1 &&
          block_table.is_contiguous() &&
          block_table.scalar_type() == at::kInt && block_table.size(1) > 0 &&
          block_table.size(1) <= (INT_MAX - 4096) / k.size(1) &&
          q.size(0) % batch_size == 0 && q.size(0) / batch_size >= 1 &&
          q.size(0) / batch_size <= 8 &&
          row_lengths.sizes() == at::IntArrayRef({q.size(0)}) &&
          row_lengths.scalar_type() == at::kInt && row_lengths.is_contiguous(),
      "INT8 PTH grouped FP32 requires request-major q1..8 and per-query int32 lengths");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() &&
                  out.scalar_type() == at::kHalf,
              "INT8 PTH grouped FP32 output must be contiguous FP16 and Q-shaped");
  const int64_t panels = batch_size * k.size(2);
  const bool workspace_shapes =
      panels == 1
          ? ((partial.sizes() == at::IntArrayRef({80, 8, 6, 256}) &&
              lse.sizes() == at::IntArrayRef({80, 8, 6, 2})) ||
             (partial.sizes() == at::IntArrayRef({1, 80, 8, 6, 256}) &&
              lse.sizes() == at::IntArrayRef({1, 80, 8, 6, 2})))
          : (partial.sizes() == at::IntArrayRef({panels, 80, 8, 6, 256}) &&
             lse.sizes() == at::IntArrayRef({panels, 80, 8, 6, 2}));
  TORCH_CHECK(workspace_shapes && partial.is_contiguous() &&
                  partial.scalar_type() == at::kFloat && lse.is_contiguous() &&
                  lse.scalar_type() == at::kFloat,
              "INT8 PTH grouped FP32 requires FP32 numerator and max/sum workspaces");
  TORCH_CHECK(std::isfinite(scale),
              "INT8 PTH grouped FP32 requires finite attention scale");
  for (const auto* t :
       {&k, &v, &k_scales, &v_scales, static_cast<const at::Tensor*>(&out),
        &block_table, &row_lengths, static_cast<const at::Tensor*>(&partial),
        static_cast<const at::Tensor*>(&lse)}) {
    TORCH_CHECK(t->device() == q.device(),
                "INT8 PTH grouped tensors must share device");
  }
  for (const auto* t : {&k, &v}) {
    TORCH_CHECK(t->stride(3) == 1 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "INT8 PTH grouped KV requires aligned contiguous head dimension");
    for (int i = 0; i < 3; ++i)
      TORCH_CHECK(t->stride(i) % 8 == 0,
                  "INT8 PTH grouped KV strides must be multiples of 8");
  }
  c10::cuda::CUDAGuard guard(q.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "INT8 PTH grouped FP32 supports SM70 only");
  const at::Tensor aligned_q =
      reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 ? q : q.clone();
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  bool paired = true;
  for (const auto* tensor : {&k, &v}) {
    for (int dim = 0; dim < 3; ++dim)
      paired = paired && tensor->stride(dim) % 16 == 0;
  }
  const int query_len = static_cast<int>(q.size(0) / batch_size);
  if (query_len * kGroupedVerifyHeads > 32) {
    auto kernel =
        query_len == 8
            ? (paired ? flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_INT8_PTH, false, float,
                            true, true, true, 48, true>
                      : flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_INT8_PTH, false, float,
                            true, true, false, 48, true>)
            : (paired ? flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_INT8_PTH, false, float,
                            true, true, true, 48>
                      : flash_attention_grouped_verify_e5m2_partial_kernel<
                            8, false, 0, false, false, false,
                            flash_v100::KV_CACHE_DTYPE_INT8_PTH, false, float,
                            true, true, false, 48>);
    constexpr int kSmemBytes = sizeof(GroupedE4M3SmemLayout<48, 264>);
    TORCH_CHECK(properties->sharedMemPerBlockOptin >= kSmemBytes,
                "INT8 PTH attention exceeds device opt-in shared memory");
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<dim3(k.size(2), 80, static_cast<unsigned>(batch_size)),
             kGroupedVerifyThreads, kSmemBytes, stream>>>(
        reinterpret_cast<const __half*>(aligned_q.data_ptr()), k.data_ptr(),
        v.data_ptr(), block_table.data_ptr<int>(), row_lengths.data_ptr<int>(),
        partial.data_ptr<float>(), lse.data_ptr<float>(), query_len,
        block_table.size(1), k.size(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), scale, 1.0f, nullptr,
        static_cast<int>(batch_size), row_lengths.data_ptr<int>(), k.size(2),
        k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        v_scales.stride(0), v_scales.stride(1), v_scales.stride(2));
    flash_attention_grouped_verify_e5m2_combine_kernel<8, false, float, true>
        <<<dim3(query_len, q.size(1), static_cast<unsigned>(batch_size)),
           kGroupedVerifyHeadDim, 0, stream>>>(
            partial.data_ptr<float>(), lse.data_ptr<float>(),
            row_lengths.data_ptr<int>(),
            reinterpret_cast<__half*>(out.data_ptr()), query_len,
            row_lengths.data_ptr<int>(), k.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  const int row_tiles = (query_len * kGroupedVerifyHeads + 7) / 8;
  constexpr int kMinTokensPerSplit = 32;
  float* partial_ptr = nullptr;
  float* lse_ptr = nullptr;
  int max_splits = 80;
  resolve_e4m3_split160_workspace(partial, lse, batch_size, panels, query_len,
                                  stream, partial_ptr, lse_ptr, max_splits);
  const int64_t max_possible_kv = block_table.size(1) * k.size(1);
  const int panel_split_cap = std::max(
      20, (row_tiles == 1 ? 240 : (query_len <= 5 ? 160 : 80)) /
              static_cast<int>(std::max<int64_t>(1, batch_size)));
  const int l2_split_cap = std::max(
      10,
      static_cast<int>(800 / std::max<int64_t>(1, batch_size * query_len)));
  const int split_cap =
      std::min(max_splits, std::min(panel_split_cap, l2_split_cap));
  const int launch_splits = max_possible_kv <= 256
                                ? 1
                                : static_cast<int>(std::min<int64_t>(
                                      split_cap, (max_possible_kv + 63) / 64));

  auto launch = [&](auto rt_tag, auto paired_tag) {
    constexpr int RT = decltype(rt_tag)::value;
    constexpr bool P = decltype(paired_tag)::value;
    constexpr bool kCompP = (RT == 1);
    constexpr int kSmemBytes = sizeof(E4M3Long2CtaSmem<RT, kCompP, true>);
    TORCH_CHECK(properties->sharedMemPerBlockOptin >= kSmemBytes,
                "INT8 PTH attention exceeds device opt-in shared memory");
    auto kernel = grouped_e4m3_2cta_partial_kernel<RT, P, kCompP, true>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    kernel<<<dim3(k.size(2), launch_splits, static_cast<unsigned>(batch_size)),
             256, kSmemBytes, stream>>>(
        reinterpret_cast<const __half*>(aligned_q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k.data_ptr()),
        reinterpret_cast<const uint8_t*>(v.data_ptr()),
        block_table.data_ptr<int>(), row_lengths.data_ptr<int>(), partial_ptr,
        lse_ptr, query_len, launch_splits, kMinTokensPerSplit,
        block_table.size(1), k.size(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), scale, 1.0f,
        static_cast<int>(batch_size), static_cast<int>(k.size(2)),
        k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        v_scales.stride(0), v_scales.stride(1), v_scales.stride(2));
  };
  auto dispatch_rt = [&](auto paired_tag) {
    if (row_tiles == 1) {
      launch(std::integral_constant<int, 1>{}, paired_tag);
    } else if (row_tiles == 2) {
      launch(std::integral_constant<int, 2>{}, paired_tag);
    } else if (row_tiles == 3) {
      launch(std::integral_constant<int, 3>{}, paired_tag);
    } else if (row_tiles == 4) {
      launch(std::integral_constant<int, 4>{}, paired_tag);
    } else {
      launch(std::integral_constant<int, 6>{}, paired_tag);
    }
  };
  if (paired) {
    dispatch_rt(std::true_type{});
  } else {
    dispatch_rt(std::false_type{});
  }
  grouped_e4m3_parallel_combine_kernel<240>
       <<<dim3(query_len * 4, q.size(1), static_cast<unsigned>(batch_size)), 256,
          0, stream>>>(partial_ptr, lse_ptr, row_lengths.data_ptr<int>(),
                       reinterpret_cast<__half*>(out.data_ptr()), query_len,
                       launch_splits, kMinTokensPerSplit,
                       static_cast<int>(k.size(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Registered into the shipped FA2 extension rather than a private pybind
// module, so the long-context route is available by default instead of
// requiring an externally built DSO selected by an environment variable.
// TORCH_LIBRARY schemas spell float arguments as double, so the operator keeps
// its validated float signature behind a thin adapter rather than having its
// numeric body touched.
namespace {
at::Tensor sm70_grouped_long_entry(const at::Tensor& q, const at::Tensor& k,
                                   const at::Tensor& v, at::Tensor& out,
                                   const at::Tensor& block_table,
                                   const at::Tensor& row_lengths,
                                   at::Tensor& partial, at::Tensor& lse,
                                   double scale, double k_scale,
                                   double v_scale) {
  return private_grouped_e4m3_fp32_paged(
      q, k, v, out, block_table, row_lengths, partial, lse,
      static_cast<float>(scale), static_cast<float>(k_scale),
      static_cast<float>(v_scale));
}
at::Tensor sm70_grouped_int8_pth_entry(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& k_scales, const at::Tensor& v_scales, at::Tensor& out,
    const at::Tensor& block_table, const at::Tensor& row_lengths,
    at::Tensor& partial, at::Tensor& lse, double scale) {
  return private_grouped_int8_pth_fp32_paged(
      q, k, v, k_scales, v_scales, out, block_table, row_lengths, partial, lse,
      static_cast<float>(scale));
}
at::Tensor sm70_grouped_fp16_entry(const at::Tensor& q, const at::Tensor& k,
                                   const at::Tensor& v, at::Tensor& out,
                                   const at::Tensor& block_table,
                                   const at::Tensor& row_lengths,
                                   at::Tensor& partial, at::Tensor& lse,
                                   double scale, bool short_splits) {
  return private_grouped_fp16_fp32_paged(
      q, k, v, out, block_table, row_lengths, partial, lse,
      static_cast<float>(scale), short_splits);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_vllm_fa2_C, ops) {
  ops.def("sm70_grouped_fp16_context_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def("sm70_grouped_long_context_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def("sm70_grouped_int8_pth_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def(
      "sm70_grouped_fp16_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, "
      "Tensor block_table, Tensor row_lengths, Tensor(b!) partial, "
      "Tensor(c!) lse, float scale, bool short_splits=True) -> Tensor(a!)");
  ops.def("sm70_grouped_fp16_short_split_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def("sm70_grouped_fp16_kv_heads_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def("sm70_grouped_fp16_page_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def("sm70_grouped_fp16_query_rows_revision() -> int",
          []() -> int64_t { return 1; });
  // The runtime-page specialization is compiled alongside the fixed pages.
  // Python uses this capability to avoid widening admission for stale DSOs.
  ops.def("sm70_grouped_long_page_revision() -> int",
          []() -> int64_t { return 1; });
  // Older builds only admit B1. Python must query the loaded binary before
  // capturing a request-major batch with its larger workspace.
  ops.def("sm70_grouped_long_max_batch_size() -> int", []() -> int64_t {
    return at::cuda::getCurrentDeviceProperties()->maxGridSize[2];
  });
  ops.def("sm70_grouped_long_query_rows_revision() -> int",
          []() -> int64_t { return 2; });
  ops.def("sm70_grouped_long_kv_heads_revision() -> int",
          []() -> int64_t { return 1; });
  ops.def(
      "sm70_grouped_long_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, "
      "Tensor block_table, Tensor row_lengths, Tensor(a!) partial, "
      "Tensor(a!) lse, float scale, float k_scale, float v_scale) -> "
      "Tensor(a!)");
  ops.def(
      "sm70_grouped_int8_pth_fwd(Tensor q, Tensor k, Tensor v, Tensor "
      "k_scales, Tensor v_scales, Tensor(a!) out, Tensor block_table, Tensor "
      "row_lengths, Tensor(a!) partial, Tensor(a!) lse, float scale) -> "
      "Tensor(a!)");
}
TORCH_LIBRARY_IMPL(_vllm_fa2_C, CUDA, ops) {
  ops.impl("sm70_grouped_fp16_fwd", &sm70_grouped_fp16_entry);
  ops.impl("sm70_grouped_long_fwd", &sm70_grouped_long_entry);
  ops.impl("sm70_grouped_int8_pth_fwd", &sm70_grouped_int8_pth_entry);
}
