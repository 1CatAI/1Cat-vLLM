// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Runtime ABI version & thread-local error state.
#include "runtime/internal.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

constexpr size_t kErrorBufBytes = 1024;
thread_local char g_last_error[kErrorBufBytes] = {};

const char* cublas_status_name(cublasStatus_t st) noexcept {
  switch (st) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
    default:
      return "CUBLAS_STATUS_UNKNOWN";
  }
}

}  // namespace

namespace onecat::detail {

void set_last_error(const char* fmt, ...) {
  if (!fmt) {
    g_last_error[0] = '\0';
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_last_error, kErrorBufBytes, fmt, ap);
  va_end(ap);
  g_last_error[kErrorBufBytes - 1] = '\0';
}

OnecatStatus check_cuda(cudaError_t err, const char* file, int line) {
  if (err == cudaSuccess) {
    return ONECAT_OK;
  }
  const char* name = cudaGetErrorName(err);
  const char* desc = cudaGetErrorString(err);
  if (line > 0) {
    set_last_error("CUDA error %d (%s) at %s:%d: %s", static_cast<int>(err),
                   name ? name : "unknown", file ? file : "<unknown>", line,
                   desc ? desc : "");
  } else {
    set_last_error("CUDA error %d (%s) in %s: %s", static_cast<int>(err),
                   name ? name : "unknown", file ? file : "<unknown>",
                   desc ? desc : "");
  }
  switch (err) {
    case cudaErrorMemoryAllocation:
      return ONECAT_ERR_OOM;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidDevice:
    case cudaErrorInvalidDevicePointer:
      return ONECAT_ERR_INVALID_ARG;
    case cudaErrorNotSupported:
      return ONECAT_ERR_UNSUPPORTED;
    default:
      return ONECAT_ERR_CUDA;
  }
}

OnecatStatus check_cublas(cublasStatus_t st, const char* file, int line) {
  if (st == CUBLAS_STATUS_SUCCESS) {
    return ONECAT_OK;
  }
  if (line > 0) {
    set_last_error("cuBLAS error %d (%s) at %s:%d", static_cast<int>(st),
                   cublas_status_name(st), file ? file : "<unknown>", line);
  } else {
    set_last_error("cuBLAS error %d (%s) in %s", static_cast<int>(st),
                   cublas_status_name(st), file ? file : "<unknown>");
  }
  switch (st) {
    case CUBLAS_STATUS_ALLOC_FAILED:
      return ONECAT_ERR_OOM;
    case CUBLAS_STATUS_INVALID_VALUE:
      return ONECAT_ERR_INVALID_ARG;
    case CUBLAS_STATUS_NOT_SUPPORTED:
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return ONECAT_ERR_UNSUPPORTED;
    default:
      return ONECAT_ERR_CUDA;
  }
}

}  // namespace onecat::detail

extern "C" {

uint32_t onecat_abi_version(void) { return ONECAT_ABI_VERSION; }

OnecatStatus onecat_query_backend_info(OnecatBackendInfo* out) {
  if (!out) {
    onecat::detail::set_last_error("onecat_query_backend_info: out is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::memset(out, 0, sizeof(OnecatBackendInfo));
  out->abi_version = ONECAT_ABI_VERSION;
  out->min_sm = 70u;
  out->max_sm = 70u;
  out->caps_mask = static_cast<uint32_t>(ONECAT_CAP_WMMA_FP16) |
                   static_cast<uint32_t>(ONECAT_CAP_NVLINK_P2P_LL) |
                   static_cast<uint32_t>(ONECAT_CAP_FP8_EMULATED) |
                   static_cast<uint32_t>(ONECAT_CAP_LORA_BGMV) |
                   static_cast<uint32_t>(ONECAT_CAP_MOE_GEGLU) |
                   static_cast<uint32_t>(ONECAT_CAP_GREEN_CTX_LANE) |
                   static_cast<uint32_t>(ONECAT_CAP_KV_TQ4_QSA_D256);
  std::snprintf(out->arch_name, sizeof(out->arch_name), "%s", "sm70");
  std::snprintf(out->backend_lib, sizeof(out->backend_lib), "%s",
                "lib1cat_sm70.so");
  return ONECAT_OK;
}

const char* onecat_last_error(void) { return g_last_error; }

void onecat_clear_error(void) { g_last_error[0] = '\0'; }

}  // extern "C"
