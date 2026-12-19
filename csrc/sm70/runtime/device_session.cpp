// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Device Probe, Session, Stream & Event Management.
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>

struct OnecatEventImpl {
  cudaEvent_t event = nullptr;
  int32_t device_id = -1;
  bool timing_enabled = false;
};

struct OnecatSessionImpl {
  int32_t device_id = -1;
  OnecatStreamImpl compute_stream{};
  OnecatStreamImpl copy_stream{};
  OnecatStreamImpl comm_stream{};
  cublasHandle_t cublas = nullptr;
  cublasLtHandle_t cublaslt = nullptr;
  void* cublas_workspace = nullptr;
  size_t cublas_workspace_bytes = 0;
  float* fp16_tiny_n_partial = nullptr;
  unsigned int* fp16_tiny_n_done = nullptr;

  ~OnecatSessionImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    if (fp16_tiny_n_done != nullptr) {
      (void)cudaFree(fp16_tiny_n_done);
      fp16_tiny_n_done = nullptr;
    }
    if (fp16_tiny_n_partial != nullptr) {
      (void)cudaFree(fp16_tiny_n_partial);
      fp16_tiny_n_partial = nullptr;
    }
    if (cublas_workspace != nullptr) {
      (void)cudaFree(cublas_workspace);
      cublas_workspace = nullptr;
    }
    if (cublaslt != nullptr) {
      (void)cublasLtDestroy(cublaslt);
      cublaslt = nullptr;
    }
    if (cublas != nullptr) {
      (void)cublasDestroy(cublas);
      cublas = nullptr;
    }
    onecat::detail::free_mla_topk_mcta_scratch(comm_stream);
    onecat::detail::free_mla_topk_mcta_scratch(copy_stream);
    onecat::detail::free_mla_topk_mcta_scratch(compute_stream);
    if (comm_stream.stream != nullptr) {
      (void)cudaStreamDestroy(comm_stream.stream);
      comm_stream.stream = nullptr;
    }
    if (copy_stream.stream != nullptr) {
      (void)cudaStreamDestroy(copy_stream.stream);
      copy_stream.stream = nullptr;
    }
    if (compute_stream.stream != nullptr) {
      (void)cudaStreamDestroy(compute_stream.stream);
      compute_stream.stream = nullptr;
    }
  }
};

namespace onecat::detail {

cudaStream_t unwrap_stream(OnecatStream s) { return s ? s->stream : nullptr; }

int unwrap_stream_device(OnecatStream s) { return s ? s->device_id : -1; }

int unwrap_device(OnecatSession s) { return s ? s->device_id : -1; }

cublasHandle_t unwrap_cublas(OnecatSession s) {
  return s ? s->cublas : nullptr;
}

cublasLtHandle_t unwrap_cublaslt(OnecatSession s) {
  return s ? s->cublaslt : nullptr;
}

void* unwrap_cublas_ws(OnecatSession s, size_t* out_bytes) {
  if (!s) {
    if (out_bytes) {
      *out_bytes = 0;
    }
    return nullptr;
  }
  if (out_bytes) {
    *out_bytes = s->cublas_workspace_bytes;
  }
  return s->cublas_workspace;
}

void unwrap_fp16_tiny_n_scratch(OnecatSession s, float** out_partial,
                                unsigned int** out_done) {
  if (out_partial) {
    *out_partial = s ? s->fp16_tiny_n_partial : nullptr;
  }
  if (out_done) {
    *out_done = s ? s->fp16_tiny_n_done : nullptr;
  }
}

namespace {
std::mutex g_mla_topk_mcta_lazy_mu;
}  // namespace

OnecatStatus alloc_mla_topk_mcta_scratch(OnecatStreamImpl& s) {
  if (s.mla_topk_part_hist != nullptr && s.mla_topk_meta != nullptr) {
    s.mla_topk_preallocated = true;
    return ONECAT_OK;
  }
  ScopedDevice sd(s.device_id);
  ONECAT_CUDA_CHECK(sd.err);
  uint32_t* hist = nullptr;
  uint32_t* meta = nullptr;
  ONECAT_CUDA_CHECK(
      cudaMalloc(&hist, kMlaTopkMctaPartHistElems * sizeof(uint32_t)));
  cudaError_t meta_err =
      cudaMalloc(&meta, kMlaTopkMctaMetaElems * sizeof(uint32_t));
  if (meta_err != cudaSuccess) {
    (void)cudaFree(hist);
    return check_cuda(meta_err, __FILE__, __LINE__);
  }
  s.mla_topk_part_hist = hist;
  s.mla_topk_meta = meta;
  s.mla_topk_preallocated = true;
  return ONECAT_OK;
}

void free_mla_topk_mcta_scratch(OnecatStreamImpl& s) noexcept {
  if (s.mla_topk_part_hist == nullptr && s.mla_topk_meta == nullptr) {
    s.mla_topk_preallocated = false;
    return;
  }
  ScopedDevice sd(s.device_id);
  if (s.mla_topk_meta != nullptr) {
    (void)cudaFree(s.mla_topk_meta);
    s.mla_topk_meta = nullptr;
  }
  if (s.mla_topk_part_hist != nullptr) {
    (void)cudaFree(s.mla_topk_part_hist);
    s.mla_topk_part_hist = nullptr;
  }
  s.mla_topk_preallocated = false;
}

void unwrap_mla_topk_mcta_scratch(OnecatStream s, uint32_t** out_hist,
                                  uint32_t** out_meta) {
  if (out_hist) {
    *out_hist = nullptr;
  }
  if (out_meta) {
    *out_meta = nullptr;
  }
  if (s == nullptr) {
    return;
  }
  if (s->mla_topk_preallocated) {
    if (out_hist) {
      *out_hist = s->mla_topk_part_hist;
    }
    if (out_meta) {
      *out_meta = s->mla_topk_meta;
    }
    return;
  }
  std::lock_guard<std::mutex> lk(g_mla_topk_mcta_lazy_mu);
  if (s->mla_topk_part_hist == nullptr || s->mla_topk_meta == nullptr) {
    if (s->device_id < 0) {
      return;
    }
    ScopedDevice sd(s->device_id);
    if (sd.err != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s->stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return;
    }
    uint32_t* hist = nullptr;
    uint32_t* meta = nullptr;
    if (cudaMalloc(&hist, kMlaTopkMctaPartHistElems * sizeof(uint32_t)) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (cudaMalloc(&meta, kMlaTopkMctaMetaElems * sizeof(uint32_t)) !=
        cudaSuccess) {
      (void)cudaFree(hist);
      (void)cudaGetLastError();
      return;
    }
    s->mla_topk_part_hist = hist;
    s->mla_topk_meta = meta;
  }
  if (out_hist) {
    *out_hist = s->mla_topk_part_hist;
  }
  if (out_meta) {
    *out_meta = s->mla_topk_meta;
  }
}

bool is_nvlink_disabled_by_env() noexcept {
  static const bool disabled = []() {
    const char* v = std::getenv("ONECAT_DISABLE_NVLINK");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return disabled;
}

}  // namespace onecat::detail

extern "C" {

OnecatStatus onecat_device_count(int32_t* out_count) {
  if (!out_count) {
    onecat::detail::set_last_error("onecat_device_count: out_count is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err == cudaErrorNoDevice) {
    (void)cudaGetLastError();
    *out_count = 0;
    return ONECAT_OK;
  }
  ONECAT_CUDA_CHECK(err);
  *out_count = static_cast<int32_t>(count);
  return ONECAT_OK;
}

OnecatStatus onecat_device_pci_bus_id(int32_t device_id, char* out,
                                      int32_t len) {
  if (out == nullptr || len < 13) {
    onecat::detail::set_last_error(
        "onecat_device_pci_bus_id: need a buffer of >= 13 bytes");
    return ONECAT_ERR_INVALID_ARG;
  }
  out[0] = '\0';
  ONECAT_CUDA_CHECK(cudaDeviceGetPCIBusId(out, len, device_id));
  return ONECAT_OK;
}

OnecatStatus onecat_device_query(int32_t device_id,
                                 OnecatDeviceInfo* out_info) {
  if (!out_info) {
    onecat::detail::set_last_error("onecat_device_query: out_info is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t count = 0;
  OnecatStatus st = onecat_device_count(&count);
  if (st != ONECAT_OK) {
    return st;
  }
  if (device_id < 0 || device_id >= count) {
    onecat::detail::set_last_error(
        "onecat_device_query: device_id %d out of range [0, %d)", device_id,
        count);
    return ONECAT_ERR_INVALID_ARG;
  }

  std::memset(out_info, 0, sizeof(*out_info));
  out_info->device_id = device_id;

  cudaDeviceProp prop{};
  ONECAT_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
  out_info->sm_major = prop.major;
  out_info->sm_minor = prop.minor;
  out_info->sm_count = prop.multiProcessorCount;
  std::snprintf(out_info->name, sizeof(out_info->name), "%.63s", prop.name);

  int clock_khz = 0;
  ONECAT_CUDA_CHECK(
      cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device_id));
  out_info->sm_clock_mhz = clock_khz / 1000;

  int mem_clock_khz = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &mem_clock_khz, cudaDevAttrMemoryClockRate, device_id));
  out_info->mem_clock_mhz = mem_clock_khz / 1000;

  {
    onecat::detail::ScopedDevice sd(device_id);
    ONECAT_CUDA_CHECK(sd.err);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ONECAT_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    out_info->free_vram_bytes = static_cast<uint64_t>(free_bytes);
    out_info->total_vram_bytes = static_cast<uint64_t>(total_bytes);
  }

  uint32_t peers_mask = 0;
  if (!onecat::detail::is_nvlink_disabled_by_env()) {
    const int32_t max_peers = std::min<int32_t>(count, 32);
    for (int32_t peer = 0; peer < max_peers; ++peer) {
      if (peer == device_id) {
        continue;
      }
      int can_access = 0;
      int native_atomic = 0;
      cudaError_t perr = cudaDeviceCanAccessPeer(&can_access, device_id, peer);
      cudaError_t aerr = cudaDeviceGetP2PAttribute(
          &native_atomic, cudaDevP2PAttrNativeAtomicSupported, device_id, peer);
      if (perr == cudaSuccess && aerr == cudaSuccess && can_access != 0 &&
          native_atomic != 0) {
        peers_mask |= (1u << static_cast<uint32_t>(peer));
      } else if (perr != cudaSuccess || aerr != cudaSuccess) {
        (void)cudaGetLastError();
      }
    }
  }
  out_info->nvlink_peers_mask = peers_mask;
  out_info->ecc_uncorrected = 0;

  return ONECAT_OK;
}

OnecatStatus onecat_session_create(int32_t device_id, OnecatSession* out_sess) {
  if (!out_sess) {
    onecat::detail::set_last_error("onecat_session_create: out_sess is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_sess = nullptr;

  int32_t count = 0;
  OnecatStatus st = onecat_device_count(&count);
  if (st != ONECAT_OK) {
    return st;
  }
  if (device_id < 0 || device_id >= count) {
    onecat::detail::set_last_error(
        "onecat_session_create: device_id %d out of range [0, %d)", device_id,
        count);
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice sd(device_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatSessionImpl> impl(new (std::nothrow)
                                              OnecatSessionImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_session_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = device_id;

  int least_prio = 0;
  int greatest_prio = 0;
  ONECAT_CUDA_CHECK(
      cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));

  ONECAT_CUDA_CHECK(cudaStreamCreateWithPriority(
      &impl->compute_stream.stream, cudaStreamNonBlocking, least_prio));
  impl->compute_stream.device_id = device_id;
  impl->compute_stream.owned = false;

  ONECAT_CUDA_CHECK(cudaStreamCreateWithPriority(
      &impl->copy_stream.stream, cudaStreamNonBlocking, least_prio));
  impl->copy_stream.device_id = device_id;
  impl->copy_stream.owned = false;

  ONECAT_CUDA_CHECK(cudaStreamCreateWithPriority(
      &impl->comm_stream.stream, cudaStreamNonBlocking, greatest_prio));
  impl->comm_stream.device_id = device_id;
  impl->comm_stream.owned = false;

  ONECAT_CUBLAS_CHECK(cublasCreate(&impl->cublas));
  ONECAT_CUBLAS_CHECK(cublasSetMathMode(impl->cublas, CUBLAS_TENSOR_OP_MATH));
  ONECAT_CUBLAS_CHECK(
      cublasSetStream(impl->cublas, impl->compute_stream.stream));

  ONECAT_CUBLAS_CHECK(cublasLtCreate(&impl->cublaslt));

  ONECAT_CUDA_CHECK(cudaMalloc(&impl->cublas_workspace,
                               onecat::detail::kCublasWorkspaceBytes));
  impl->cublas_workspace_bytes = onecat::detail::kCublasWorkspaceBytes;

  // Bind workspace to cuBLAS handle to prevent hidden cudaMalloc during CUDA
  // Graph capture.
  ONECAT_CUBLAS_CHECK(cublasSetWorkspace(impl->cublas, impl->cublas_workspace,
                                         impl->cublas_workspace_bytes));

  // Pre-allocate private per-session Split-K scratch for tiny-N FP16 HMMA so
  // concurrent Main Path and Mini-PD Prefill Lane sessions never share BSS.
  ONECAT_CUDA_CHECK(cudaMalloc(
      &impl->fp16_tiny_n_partial,
      onecat::detail::kFp16TinyNPartialElems * sizeof(float)));
  ONECAT_CUDA_CHECK(cudaMalloc(
      &impl->fp16_tiny_n_done,
      onecat::detail::kFp16TinyNDoneElems * sizeof(unsigned int)));
  ONECAT_CUDA_CHECK(cudaMemset(
      impl->fp16_tiny_n_done, 0,
      onecat::detail::kFp16TinyNDoneElems * sizeof(unsigned int)));

  // Pre-allocate private per-stream Multi-CTA MLA Top-K scratch on compute_stream
  // before any CUDA Graph capture on primary / Mini-PD lanes.
  st = onecat::detail::alloc_mla_topk_mcta_scratch(impl->compute_stream);
  if (st != ONECAT_OK) {
    return st;
  }

  *out_sess = impl.release();
  return ONECAT_OK;
}

void onecat_session_destroy(OnecatSession sess) { delete sess; }

int32_t onecat_session_device_id(OnecatSession sess) {
  return sess ? sess->device_id : -1;
}

OnecatStream onecat_session_compute_stream(OnecatSession sess) {
  return sess ? &sess->compute_stream : nullptr;
}

OnecatStream onecat_session_copy_stream(OnecatSession sess) {
  return sess ? &sess->copy_stream : nullptr;
}

OnecatStream onecat_session_comm_stream(OnecatSession sess) {
  return sess ? &sess->comm_stream : nullptr;
}

OnecatStatus onecat_session_bind_thread(OnecatSession sess) {
  if (!sess) {
    onecat::detail::set_last_error("onecat_session_bind_thread: sess is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  ONECAT_CUDA_CHECK(cudaSetDevice(sess->device_id));
  return ONECAT_OK;
}

OnecatStatus onecat_session_sync(OnecatSession sess) {
  if (!sess) {
    onecat::detail::set_last_error("onecat_session_sync: sess is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(sess->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaDeviceSynchronize());
  return ONECAT_OK;
}

OnecatStatus onecat_stream_create(OnecatSession sess, int32_t high_priority,
                                  OnecatStream* out_stream) {
  if (!sess || !out_stream) {
    onecat::detail::set_last_error(
        "onecat_stream_create: sess or out_stream is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_stream = nullptr;

  onecat::detail::ScopedDevice sd(sess->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatStreamImpl> impl(new (std::nothrow) OnecatStreamImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_stream_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = sess->device_id;
  impl->owned = true;

  if (high_priority != 0) {
    int least_prio = 0;
    int greatest_prio = 0;
    ONECAT_CUDA_CHECK(
        cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    ONECAT_CUDA_CHECK(cudaStreamCreateWithPriority(
        &impl->stream, cudaStreamNonBlocking, greatest_prio));
  } else {
    ONECAT_CUDA_CHECK(
        cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking));
  }

  *out_stream = impl.release();
  return ONECAT_OK;
}

void onecat_stream_destroy(OnecatStream stream) {
  if (!stream || !stream->owned) {
    return;
  }
  onecat::detail::ScopedDevice sd(stream->device_id);
  onecat::detail::free_mla_topk_mcta_scratch(*stream);
  if (stream->stream != nullptr) {
    (void)cudaStreamDestroy(stream->stream);
  }
  delete stream;
}

OnecatStatus onecat_stream_sync(OnecatStream stream) {
  if (stream && stream->device_id >= 0) {
    onecat::detail::ScopedDevice sd(stream->device_id);
    ONECAT_CUDA_CHECK(sd.err);
    ONECAT_CUDA_CHECK(cudaStreamSynchronize(stream->stream));
    return ONECAT_OK;
  }
  ONECAT_CUDA_CHECK(
      cudaStreamSynchronize(onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_event_create(OnecatSession sess, bool enable_timing,
                                 OnecatEvent* out_event) {
  if (!sess || !out_event) {
    onecat::detail::set_last_error(
        "onecat_event_create: sess or out_event is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_event = nullptr;

  onecat::detail::ScopedDevice sd(sess->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatEventImpl> impl(new (std::nothrow) OnecatEventImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_event_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = sess->device_id;
  impl->timing_enabled = enable_timing;

  const unsigned int flags =
      enable_timing ? cudaEventDefault : cudaEventDisableTiming;
  ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->event, flags));

  *out_event = impl.release();
  return ONECAT_OK;
}

void onecat_event_destroy(OnecatEvent event) {
  if (!event) {
    return;
  }
  onecat::detail::ScopedDevice sd(event->device_id);
  if (event->event != nullptr) {
    (void)cudaEventDestroy(event->event);
  }
  delete event;
}

OnecatStatus onecat_event_record(OnecatEvent event, OnecatStream stream) {
  if (!event) {
    onecat::detail::set_last_error("onecat_event_record: event is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = (stream && stream->device_id >= 0) ? stream->device_id
                                                     : event->device_id;
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(
      cudaEventRecord(event->event, onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

OnecatStatus onecat_stream_wait_event(OnecatStream stream, OnecatEvent event) {
  if (!event) {
    onecat::detail::set_last_error("onecat_stream_wait_event: event is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = (stream && stream->device_id >= 0) ? stream->device_id
                                                     : event->device_id;
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaStreamWaitEvent(onecat::detail::unwrap_stream(stream),
                                        event->event, 0));
  return ONECAT_OK;
}

OnecatStatus onecat_event_sync(OnecatEvent event) {
  if (!event) {
    onecat::detail::set_last_error("onecat_event_sync: event is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(event->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(cudaEventSynchronize(event->event));
  return ONECAT_OK;
}

OnecatStatus onecat_event_query(OnecatEvent event, bool* out_ready) {
  if (!event || !out_ready) {
    onecat::detail::set_last_error(
        "onecat_event_query: event or out_ready is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(event->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const cudaError_t err = cudaEventQuery(event->event);
  if (err == cudaSuccess) {
    *out_ready = true;
    return ONECAT_OK;
  }
  if (err == cudaErrorNotReady) {
    *out_ready = false;
    return ONECAT_OK;
  }
  ONECAT_CUDA_CHECK(err);
  return ONECAT_OK;
}

OnecatStatus onecat_event_elapsed_us(OnecatEvent start, OnecatEvent end,
                                     float* out_us) {
  if (!start || !end || !out_us) {
    onecat::detail::set_last_error(
        "onecat_event_elapsed_us: start, end, or out_us is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!start->timing_enabled || !end->timing_enabled) {
    onecat::detail::set_last_error(
        "onecat_event_elapsed_us: both events must be created with "
        "enable_timing=true");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(start->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  float ms = 0.0f;
  ONECAT_CUDA_CHECK(cudaEventElapsedTime(&ms, start->event, end->event));
  *out_us = ms * 1000.0f;
  return ONECAT_OK;
}

}  // extern "C"
