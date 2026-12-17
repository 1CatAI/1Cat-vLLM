// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure C ABI common types (L0-L2 boundary).
// STRICT HYGIENE: Standard C headers only. Zero CUDA, Torch, or Python headers.
#ifndef ONECAT_TYPES_H
#define ONECAT_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ONECAT_ABI_VERSION 20303u

typedef enum OnecatStatus {
  ONECAT_OK = 0,
  ONECAT_ERR_INVALID_ARG = 1,
  ONECAT_ERR_CUDA = 2,
  ONECAT_ERR_OOM = 3,
  ONECAT_ERR_UNSUPPORTED = 4,
  ONECAT_ERR_COMM = 5,
  ONECAT_ERR_IO = 6,
  ONECAT_ERR_CHECKSUM = 7,
  ONECAT_ERR_ABORTED = 8,
  ONECAT_ERR_FALLBACK_FORBIDDEN = 9,
  ONECAT_ERR_INTERNAL = 10
} OnecatStatus;

typedef enum OnecatDtype {
  ONECAT_DTYPE_FP16 = 0,
  ONECAT_DTYPE_BF16 = 1,
  ONECAT_DTYPE_FP32 = 2,
  ONECAT_DTYPE_FP8_E4M3 = 3,
  ONECAT_DTYPE_FP8_E5M2 = 4,
  ONECAT_DTYPE_INT8 = 5,
  ONECAT_DTYPE_UINT8 = 6,
  ONECAT_DTYPE_INT32 = 7,
  ONECAT_DTYPE_INT64 = 8,
  ONECAT_DTYPE_NVFP4_E2M1 = 9,
  ONECAT_DTYPE_MXFP4_E2M1 = 10,
  ONECAT_DTYPE_INT4_AWQ = 11,
  ONECAT_DTYPE_INT4_GPTQ = 12,
  ONECAT_DTYPE_W8A16 = 13,
  ONECAT_DTYPE_GGUF_RAW = 14
} OnecatDtype;

// Exact official GGML block-quantization type IDs for native SM70 __dp4a &
// tile-dequant execution (covers all 15 production K-quant & IQ formats).
typedef enum OnecatGgmlType {
  ONECAT_GGML_Q4_0 = 2,
  ONECAT_GGML_Q8_0 = 8,
  ONECAT_GGML_Q2_K = 10,
  ONECAT_GGML_Q3_K = 11,
  ONECAT_GGML_Q4_K = 12,
  ONECAT_GGML_Q5_K = 13,
  ONECAT_GGML_Q6_K = 14,
  ONECAT_GGML_IQ2_XXS = 16,
  ONECAT_GGML_IQ2_XS = 17,
  ONECAT_GGML_IQ3_XXS = 18,
  ONECAT_GGML_IQ4_NL = 20,
  ONECAT_GGML_IQ3_S = 21,
  ONECAT_GGML_IQ2_S = 22,
  ONECAT_GGML_IQ4_XS = 23,
  ONECAT_GGML_IQ1_M = 29
} OnecatGgmlType;

typedef enum OnecatKvCodec {
  ONECAT_KV_FP16 = 0,
  ONECAT_KV_INT8_PER_TOKEN_HEAD = 1,
  ONECAT_KV_FP8_E4M3 = 2,
  ONECAT_KV_NVFP4_PLANAR = 3,
  ONECAT_KV_TQ4_NC = 4
} OnecatKvCodec;

typedef enum OnecatQuantLayout {
  ONECAT_LAYOUT_ROW_MAJOR = 0,
  ONECAT_LAYOUT_NVFP4_RAW =
      1,  // Packed uint8 [N, K/2] + FP8 E4M3 scales [N, K/16] + FP32 global
  ONECAT_LAYOUT_NVFP4_QPN2 =
      2,  // SM70 QPN2 pre-packed [N/32, K/16, lane, uint2]
  ONECAT_LAYOUT_NVFP4_TURBOMIND = 3,  // SM70 HMMA884 TurboMind B/Pack1
  ONECAT_LAYOUT_FP8_BLOCK32 = 4,      // Blockwise FP8 E4M3 (32x32 or 128x128)
  ONECAT_LAYOUT_FP8_QPN8 = 5,         // SM70 QPN8 pre-packed FP8
  ONECAT_LAYOUT_MXFP4_V41 = 6,        // DeepSeek-V4.1 UE8M0 MXFP4
  ONECAT_LAYOUT_AWQ_QPN = 7,          // WNA16 (AWQ/GPTQ/W8A16) SM70 QPN
  ONECAT_LAYOUT_MARLIN = 8,           // WNA16 SM70 Marlin packed
  ONECAT_LAYOUT_GGUF_NATIVE = 9       // Native raw GGML block stream
} OnecatQuantLayout;

typedef enum OnecatMoeActivation {
  ONECAT_MOE_ACT_SWIGLU = 0,
  ONECAT_MOE_ACT_GEGLU = 1
} OnecatMoeActivation;

typedef struct OnecatDeviceInfo {
  int32_t device_id;
  int32_t sm_major;
  int32_t sm_minor;
  int32_t sm_count;
  int32_t sm_clock_mhz;
  int32_t mem_clock_mhz;
  uint64_t total_vram_bytes;
  uint64_t free_vram_bytes;
  uint32_t nvlink_peers_mask;
  uint32_t p2p_peers_mask;
  uint32_t peer_atomic_mask;
  uint32_t can_map_host_memory;
  uint64_t ecc_uncorrected;
  char name[64];
} OnecatDeviceInfo;

// Opaque C handles owned by lib1cat_sm70.so.
typedef struct OnecatSessionImpl* OnecatSession;
typedef struct OnecatStreamImpl* OnecatStream;
typedef struct OnecatEventImpl* OnecatEvent;
typedef struct OnecatVramPoolImpl* OnecatVramPool;
typedef struct OnecatPinnedRingImpl* OnecatPinnedRing;
typedef struct OnecatGraphCacheImpl* OnecatGraphCache;
typedef struct OnecatAbortCoordImpl* OnecatAbortCoord;
typedef struct OnecatTracerImpl* OnecatTracer;
typedef struct OnecatCommImpl* OnecatComm;
typedef struct OnecatHcPeerPoolImpl* OnecatHcPeerPool;
typedef struct OnecatSmPartitionImpl* OnecatSmPartition;

// Returns ABI version compiled into lib1cat_sm70.so.
uint32_t onecat_abi_version(void);

// Returns human-readable error message for the last failure on this thread.
const char* onecat_last_error(void);

// Clears thread-local error state.
void onecat_clear_error(void);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_TYPES_H
