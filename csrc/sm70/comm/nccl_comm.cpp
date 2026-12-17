// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Dynamic-dlopen NCCL/IB Backend & Comm C ABI Dispatcher.
// Links ZERO libnccl at compile time; resolves libnccl.so.2 lazily at runtime.
#include "comm/comm_internal.hpp"

#include <dlfcn.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <new>

namespace {

// Minimal NCCL 2.x stable C ABI definitions (no <nccl.h> build dependency).
struct NcclCommOpaque;
using ncclComm_t = NcclCommOpaque*;

struct ncclUniqueId {
  char internal[ONECAT_NCCL_ID_BYTES];
};

enum ncclResult_t : int {
  ncclSuccess = 0,
  ncclInProgress = 7,
};

enum ncclDataType_t : int {
  ncclInt8 = 0,
  ncclUint8 = 1,
  ncclInt32 = 2,
  ncclUint32 = 3,
  ncclInt64 = 4,
  ncclUint64 = 5,
  ncclFloat16 = 6,
  ncclFloat32 = 7,
  ncclFloat64 = 8,
  ncclBfloat16 = 9,
};

enum ncclRedOp_t : int {
  ncclSum = 0,
};

struct NcclApi {
  void* dl_handle = nullptr;
  ncclResult_t (*getUniqueId)(ncclUniqueId*) = nullptr;
  ncclResult_t (*commInitRank)(ncclComm_t*, int, ncclUniqueId, int) = nullptr;
  ncclResult_t (*commDestroy)(ncclComm_t) = nullptr;
  ncclResult_t (*commAbort)(ncclComm_t) = nullptr;
  ncclResult_t (*commGetAsyncError)(ncclComm_t, ncclResult_t*) = nullptr;
  ncclResult_t (*allReduce)(const void*, void*, size_t, ncclDataType_t,
                            ncclRedOp_t, ncclComm_t, cudaStream_t) = nullptr;
  ncclResult_t (*broadcast)(const void*, void*, size_t, ncclDataType_t, int,
                            ncclComm_t, cudaStream_t) = nullptr;
  ncclResult_t (*allGather)(const void*, void*, size_t, ncclDataType_t,
                            ncclComm_t, cudaStream_t) = nullptr;
  ncclResult_t (*send)(const void*, size_t, ncclDataType_t, int, ncclComm_t,
                       cudaStream_t) = nullptr;
  ncclResult_t (*recv)(void*, size_t, ncclDataType_t, int, ncclComm_t,
                       cudaStream_t) = nullptr;
  ncclResult_t (*groupStart)() = nullptr;
  ncclResult_t (*groupEnd)() = nullptr;
  const char* (*getErrorString)(ncclResult_t) = nullptr;
};

std::mutex g_nccl_mu;
NcclApi g_nccl;
bool g_nccl_loaded = false;

template <typename Fn>
bool load_sym(void* handle, const char* name, Fn& out_fn) {
  void* sym = dlsym(handle, name);
  if (!sym) {
    onecat::detail::set_last_error("NCCL dlsym('%s') failed: %s", name,
                                   dlerror() ? dlerror() : "unknown");
    return false;
  }
  out_fn = reinterpret_cast<Fn>(sym);
  return true;
}

OnecatStatus ensure_nccl_loaded() {
  std::lock_guard<std::mutex> lock(g_nccl_mu);
  if (g_nccl_loaded) {
    return ONECAT_OK;
  }

  static constexpr const char* kSearchPaths[] = {
      "libnccl.so.2",
      "/opt/1cat-venv/lib/python3.12/site-packages/nvidia/nccl/lib/"
      "libnccl.so.2",
      "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
      "/usr/local/cuda/lib64/libnccl.so.2",
      "libnccl.so",
  };

  void* handle = nullptr;
  const char* last_dlerr = nullptr;
  for (const char* path : kSearchPaths) {
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle != nullptr) {
      break;
    }
    last_dlerr = dlerror();
  }
  if (!handle) {
    onecat::detail::set_last_error(
        "Failed to dlopen libnccl.so.2 in standard paths or "
        "/opt/1cat-venv/.../nvidia/nccl/lib: %s",
        last_dlerr ? last_dlerr : "not found");
    return ONECAT_ERR_UNSUPPORTED;
  }

  NcclApi api{};
  api.dl_handle = handle;
  const bool ok = load_sym(handle, "ncclGetUniqueId", api.getUniqueId) &&
                  load_sym(handle, "ncclCommInitRank", api.commInitRank) &&
                  load_sym(handle, "ncclCommDestroy", api.commDestroy) &&
                  load_sym(handle, "ncclAllReduce", api.allReduce) &&
                  load_sym(handle, "ncclBroadcast", api.broadcast) &&
                  load_sym(handle, "ncclAllGather", api.allGather) &&
                  load_sym(handle, "ncclSend", api.send) &&
                  load_sym(handle, "ncclRecv", api.recv) &&
                  load_sym(handle, "ncclGroupStart", api.groupStart) &&
                  load_sym(handle, "ncclGroupEnd", api.groupEnd) &&
                  load_sym(handle, "ncclGetErrorString", api.getErrorString);
  if (!ok) {
    (void)dlclose(handle);
    return ONECAT_ERR_COMM;
  }
  api.commAbort = reinterpret_cast<decltype(api.commAbort)>(
      dlsym(handle, "ncclCommAbort"));
  api.commGetAsyncError = reinterpret_cast<decltype(api.commGetAsyncError)>(
      dlsym(handle, "ncclCommGetAsyncError"));

  g_nccl = api;
  g_nccl_loaded = true;
  return ONECAT_OK;
}

OnecatStatus check_nccl(ncclResult_t res, const char* op_name) {
  if (res == ncclSuccess || res == ncclInProgress) {
    return ONECAT_OK;
  }
  const char* msg = (g_nccl_loaded && g_nccl.getErrorString)
                        ? g_nccl.getErrorString(res)
                        : "unknown";
  onecat::detail::set_last_error("NCCL %s failed (%d): %s", op_name,
                                 static_cast<int>(res), msg ? msg : "");
  return ONECAT_ERR_COMM;
}

bool to_nccl_dtype(OnecatDtype dtype, ncclDataType_t* out_dt) {
  switch (dtype) {
    case ONECAT_DTYPE_FP16:
      *out_dt = ncclFloat16;
      return true;
    case ONECAT_DTYPE_BF16:
      *out_dt = ncclBfloat16;
      return true;
    case ONECAT_DTYPE_FP32:
      *out_dt = ncclFloat32;
      return true;
    case ONECAT_DTYPE_INT8:
      *out_dt = ncclInt8;
      return true;
    case ONECAT_DTYPE_UINT8:
    case ONECAT_DTYPE_FP8_E4M3:
    case ONECAT_DTYPE_FP8_E5M2:
      *out_dt = ncclUint8;
      return true;
    case ONECAT_DTYPE_INT32:
      *out_dt = ncclInt32;
      return true;
    case ONECAT_DTYPE_INT64:
      *out_dt = ncclInt64;
      return true;
    default:
      return false;
  }
}

}  // namespace

namespace onecat::comm {

void nccl_destroy_handle(void* nccl_comm_ptr, int32_t device_id,
                         void* barrier_buf) {
  detail::ScopedDevice sd(device_id);
  const cudaError_t sticky = cudaPeekAtLastError();
  ncclResult_t async_err = ncclSuccess;
  if (nccl_comm_ptr != nullptr && g_nccl_loaded && g_nccl.commGetAsyncError) {
    (void)g_nccl.commGetAsyncError(static_cast<ncclComm_t>(nccl_comm_ptr),
                                   &async_err);
  }
  const bool unhealthy = (sticky != cudaSuccess) || (async_err != ncclSuccess);
  if (unhealthy) {
    if (nccl_comm_ptr != nullptr && g_nccl_loaded && g_nccl.commAbort) {
      (void)g_nccl.commAbort(static_cast<ncclComm_t>(nccl_comm_ptr));
    }
    return;
  }
  if (barrier_buf != nullptr) {
    (void)cudaFree(barrier_buf);
  }
  if (nccl_comm_ptr != nullptr && g_nccl_loaded && g_nccl.commDestroy) {
    (void)g_nccl.commDestroy(static_cast<ncclComm_t>(nccl_comm_ptr));
  }
}

OnecatStatus nccl_create_local_group(const OnecatSession* sessions,
                                     int32_t world_size,
                                     OnecatInterconnectTier detected_tier,
                                     OnecatComm* out_comms) {
  OnecatStatus st = ensure_nccl_loaded();
  if (st != ONECAT_OK) {
    return st;
  }
  ncclUniqueId uid{};
  st = check_nccl(g_nccl.getUniqueId(&uid), "ncclGetUniqueId");
  if (st != ONECAT_OK) {
    return st;
  }
  int32_t dev_ids[kMaxP2PRanks] = {};
  ncclComm_t raw_comms[kMaxP2PRanks] = {};
  for (int32_t r = 0; r < world_size; ++r) {
    dev_ids[r] = onecat::detail::unwrap_device(sessions[r]);
    out_comms[r] = nullptr;
  }

  st = check_nccl(g_nccl.groupStart(), "ncclGroupStart(local)");
  if (st != ONECAT_OK) {
    return st;
  }
  OnecatStatus init_err = ONECAT_OK;
  for (int32_t r = 0; r < world_size; ++r) {
    onecat::detail::ScopedDevice sd(dev_ids[r]);
    if (sd.err != cudaSuccess) {
      init_err = onecat::detail::check_cuda(sd.err, __FILE__, __LINE__);
      break;
    }
    ncclResult_t nres = g_nccl.commInitRank(&raw_comms[r], world_size, uid, r);
    if (nres != ncclSuccess && nres != ncclInProgress) {
      init_err = check_nccl(nres, "ncclCommInitRank(local)");
      break;
    }
  }
  OnecatStatus end_st = check_nccl(g_nccl.groupEnd(), "ncclGroupEnd(local)");
  if (init_err != ONECAT_OK || end_st != ONECAT_OK) {
    for (int32_t r = 0; r < world_size; ++r) {
      if (raw_comms[r]) {
        nccl_destroy_handle(raw_comms[r], dev_ids[r], nullptr);
      }
    }
    return (init_err != ONECAT_OK) ? init_err : end_st;
  }

  std::unique_ptr<OnecatCommImpl> handles[kMaxP2PRanks];
  for (int32_t r = 0; r < world_size; ++r) {
    onecat::detail::ScopedDevice sd(dev_ids[r]);
    void* barrier_buf = nullptr;
    if (sd.err != cudaSuccess ||
        cudaMalloc(&barrier_buf, sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(barrier_buf, 0, sizeof(int32_t)) != cudaSuccess) {
      cudaError_t cerr = (sd.err != cudaSuccess) ? sd.err : cudaGetLastError();
      if (barrier_buf) (void)cudaFree(barrier_buf);
      for (int32_t j = r; j < world_size; ++j) {
        nccl_destroy_handle(raw_comms[j], dev_ids[j], nullptr);
      }
      return onecat::detail::check_cuda(cerr, __FILE__, __LINE__);
    }
    handles[r].reset(new (std::nothrow) OnecatCommImpl());
    if (!handles[r]) {
      (void)cudaFree(barrier_buf);
      for (int32_t j = r; j < world_size; ++j) {
        nccl_destroy_handle(raw_comms[j], dev_ids[j], nullptr);
      }
      onecat::detail::set_last_error("nccl_create_local_group: host OOM");
      return ONECAT_ERR_OOM;
    }
    handles[r]->backend = CommBackend::NCCL;
    handles[r]->rank = r;
    handles[r]->world_size = world_size;
    handles[r]->device_id = dev_ids[r];
    handles[r]->has_nvlink_p2p = false;
    handles[r]->interconnect_tier = detected_tier;
    handles[r]->active_mode = ONECAT_COMM_MODE_NCCL;
    handles[r]->cap_flags = ONECAT_COMM_CAP_GRAPH_SAFE;
    handles[r]->nccl_comm = raw_comms[r];
    handles[r]->nccl_barrier_buf = barrier_buf;
  }
  for (int32_t r = 0; r < world_size; ++r) {
    out_comms[r] = handles[r].release();
  }
  return ONECAT_OK;
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_get_nccl_unique_id(
    uint8_t out_id[ONECAT_NCCL_ID_BYTES]) {
  if (!out_id) {
    onecat::detail::set_last_error(
        "onecat_comm_get_nccl_unique_id: out_id is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  OnecatStatus st = ensure_nccl_loaded();
  if (st != ONECAT_OK) {
    return st;
  }
  ncclUniqueId id{};
  st = check_nccl(g_nccl.getUniqueId(&id), "ncclGetUniqueId");
  if (st != ONECAT_OK) {
    return st;
  }
  std::memcpy(out_id, id.internal, ONECAT_NCCL_ID_BYTES);
  return ONECAT_OK;
}

OnecatStatus onecat_comm_create(OnecatSession sess, int32_t rank,
                                int32_t world_size, int32_t local_rank,
                                int32_t local_world_size,
                                const uint8_t* unique_id_128b,
                                const char* /*ipc_shm_prefix*/,
                                OnecatComm* out_comm) {
  if (!sess || !out_comm || world_size <= 0 || rank < 0 || rank >= world_size ||
      local_world_size <= 0 || local_rank < 0 ||
      local_rank >= local_world_size) {
    onecat::detail::set_last_error(
        "onecat_comm_create: invalid arg (rank=%d/%d, local=%d/%d)", rank,
        world_size, local_rank, local_world_size);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_comm = nullptr;

  const int32_t dev_id = onecat::detail::unwrap_device(sess);
  std::unique_ptr<OnecatCommImpl> impl(new (std::nothrow) OnecatCommImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_comm_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->rank = rank;
  impl->world_size = world_size;
  impl->device_id = dev_id;

  if (world_size == 1) {
    impl->backend = onecat::comm::CommBackend::SINGLE_GPU;
    impl->has_nvlink_p2p = false;
    *out_comm = impl.release();
    return ONECAT_OK;
  }

  if (!unique_id_128b) {
    onecat::detail::set_last_error(
        "onecat_comm_create: unique_id_128b is required when world_size > 1 "
        "(use onecat_comm_create_local_p2p for single-process NVLink P2P)");
    return ONECAT_ERR_INVALID_ARG;
  }

  OnecatStatus st = ensure_nccl_loaded();
  if (st != ONECAT_OK) {
    return st;
  }

  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  ncclUniqueId uid{};
  std::memcpy(uid.internal, unique_id_128b, ONECAT_NCCL_ID_BYTES);

  ncclComm_t nccl_handle = nullptr;
  st = check_nccl(g_nccl.commInitRank(&nccl_handle, world_size, uid, rank),
                  "ncclCommInitRank");
  if (st != ONECAT_OK) {
    return st;
  }

  void* barrier_buf = nullptr;
  cudaError_t cerr = cudaMalloc(&barrier_buf, sizeof(int32_t));
  if (cerr != cudaSuccess) {
    (void)g_nccl.commDestroy(nccl_handle);
    return onecat::detail::check_cuda(cerr, __FILE__, __LINE__);
  }
  cerr = cudaMemset(barrier_buf, 0, sizeof(int32_t));
  if (cerr != cudaSuccess) {
    (void)cudaFree(barrier_buf);
    (void)g_nccl.commDestroy(nccl_handle);
    return onecat::detail::check_cuda(cerr, __FILE__, __LINE__);
  }

  OnecatDeviceInfo info{};
  bool has_p2p = false;
  if (local_world_size > 1 && onecat_device_query(dev_id, &info) == ONECAT_OK) {
    has_p2p = (info.nvlink_peers_mask != 0u);
  }

  impl->backend = onecat::comm::CommBackend::NCCL;
  impl->nccl_comm = nccl_handle;
  impl->nccl_barrier_buf = barrier_buf;
  impl->has_nvlink_p2p = has_p2p;
  impl->interconnect_tier = has_p2p ? ONECAT_INTERCONNECT_NVLINK_FULL_MESH
                                    : ONECAT_INTERCONNECT_NCCL_ONLY;
  impl->active_mode = ONECAT_COMM_MODE_NCCL;
  impl->cap_flags = ONECAT_COMM_CAP_GRAPH_SAFE;
  *out_comm = impl.release();
  return ONECAT_OK;
}

void onecat_comm_destroy(OnecatComm comm) { delete comm; }

int32_t onecat_comm_rank(OnecatComm comm) { return comm ? comm->rank : -1; }

int32_t onecat_comm_world_size(OnecatComm comm) {
  return comm ? comm->world_size : 0;
}

bool onecat_comm_has_nvlink_p2p(OnecatComm comm) {
  return comm ? comm->has_nvlink_p2p : false;
}

OnecatStatus onecat_comm_get_caps(OnecatComm comm, OnecatCommCaps* out_caps) {
  if (!comm || !out_caps) {
    onecat::detail::set_last_error("onecat_comm_get_caps: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  out_caps->tier = static_cast<int32_t>(comm->interconnect_tier);
  out_caps->active_mode = static_cast<int32_t>(comm->active_mode);
  out_caps->flags = comm->cap_flags;
  out_caps->world_size = comm->world_size;
  out_caps->rank = comm->rank;
  out_caps->device_id = comm->device_id;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_all_reduce: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) {
    return ONECAT_OK;
  }
  if (!send_buf || !recv_buf) {
    onecat::detail::set_last_error(
        "onecat_comm_all_reduce: send_buf or recv_buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) {
    onecat::detail::set_last_error(
        "onecat_comm_all_reduce: unsupported dtype %d (expected FP16 or FP32)",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    if (send_buf != recv_buf) {
      const size_t nbytes = count * onecat::comm::dtype_element_bytes(dtype);
      return onecat_memcpy_d2d_async(recv_buf, send_buf, nbytes, stream);
    }
    return ONECAT_OK;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_all_reduce(comm, send_buf, recv_buf, count, dtype,
                                        stream);
  }

  ncclDataType_t nccl_dt = ncclFloat16;
  if (!to_nccl_dtype(dtype, &nccl_dt)) {
    onecat::detail::set_last_error(
        "onecat_comm_all_reduce: cannot map dtype %d to NCCL",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(
      g_nccl.allReduce(send_buf, recv_buf, count, nccl_dt, ncclSum,
                       static_cast<ncclComm_t>(comm->nccl_comm),
                       onecat::detail::unwrap_stream(stream)),
      "ncclAllReduce");
}

OnecatStatus onecat_comm_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_broadcast: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (root_rank < 0 || root_rank >= comm->world_size) {
    onecat::detail::set_last_error(
        "onecat_comm_broadcast: root_rank %d out of range [0, %d)", root_rank,
        comm->world_size);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!buf) {
    onecat::detail::set_last_error("onecat_comm_broadcast: buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    return ONECAT_OK;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_broadcast(comm, buf, nbytes, root_rank, stream);
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(g_nccl.broadcast(buf, buf, nbytes, ncclUint8, root_rank,
                                     static_cast<ncclComm_t>(comm->nccl_comm),
                                     onecat::detail::unwrap_stream(stream)),
                    "ncclBroadcast");
}

OnecatStatus onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t send_count,
                                    OnecatDtype dtype, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_all_gather: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (send_count == 0) {
    return ONECAT_OK;
  }
  if (!send_buf || !recv_buf) {
    onecat::detail::set_last_error(
        "onecat_comm_all_gather: send_buf or recv_buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t elem_bytes = onecat::comm::dtype_element_bytes(dtype);
  if (elem_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_comm_all_gather: unsupported dtype %d",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    if (send_buf != recv_buf) {
      return onecat_memcpy_d2d_async(recv_buf, send_buf,
                                     send_count * elem_bytes, stream);
    }
    return ONECAT_OK;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_all_gather(comm, send_buf, recv_buf, send_count,
                                        dtype, stream);
  }

  ncclDataType_t nccl_dt = ncclUint8;
  if (!to_nccl_dtype(dtype, &nccl_dt)) {
    onecat::detail::set_last_error(
        "onecat_comm_all_gather: cannot map dtype %d to NCCL",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(g_nccl.allGather(send_buf, recv_buf, send_count, nccl_dt,
                                     static_cast<ncclComm_t>(comm->nccl_comm),
                                     onecat::detail::unwrap_stream(stream)),
                    "ncclAllGather");
}

OnecatStatus onecat_comm_all_to_all(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_count,
                                    OnecatDtype dtype, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_all_to_all: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (slice_count == 0) {
    return ONECAT_OK;
  }
  if (!send_buf || !recv_buf) {
    onecat::detail::set_last_error(
        "onecat_comm_all_to_all: send_buf or recv_buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t elem_bytes = onecat::comm::dtype_element_bytes(dtype);
  if (elem_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_comm_all_to_all: unsupported dtype %d",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t slice_bytes = slice_count * elem_bytes;

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    if (send_buf != recv_buf) {
      return onecat_memcpy_d2d_async(recv_buf, send_buf, slice_bytes, stream);
    }
    return ONECAT_OK;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_all_to_all(comm, send_buf, recv_buf, slice_count,
                                        dtype, stream);
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ncclComm_t nc = static_cast<ncclComm_t>(comm->nccl_comm);
  const auto* sb = static_cast<const uint8_t*>(send_buf);
  auto* rb = static_cast<uint8_t*>(recv_buf);
  if (send_buf != recv_buf) {
    const size_t self_off = static_cast<size_t>(comm->rank) * slice_bytes;
    OnecatStatus st = onecat_memcpy_d2d_async(rb + self_off, sb + self_off,
                                              slice_bytes, stream);
    if (st != ONECAT_OK) return st;
  }
  OnecatStatus st = check_nccl(g_nccl.groupStart(), "ncclGroupStart");
  if (st != ONECAT_OK) return st;
  for (int32_t p = 0; p < comm->world_size; ++p) {
    if (p == comm->rank) continue;
    const size_t off = static_cast<size_t>(p) * slice_bytes;
    st = check_nccl(
        g_nccl.send(sb + off, slice_bytes, ncclUint8, p, nc, cu_stream),
        "ncclSend");
    if (st != ONECAT_OK) {
      (void)g_nccl.groupEnd();
      return st;
    }
    st = check_nccl(
        g_nccl.recv(rb + off, slice_bytes, ncclUint8, p, nc, cu_stream),
        "ncclRecv");
    if (st != ONECAT_OK) {
      (void)g_nccl.groupEnd();
      return st;
    }
  }
  return check_nccl(g_nccl.groupEnd(), "ncclGroupEnd");
}

OnecatStatus onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, void* self_dst,
                                       size_t nbytes, int32_t peer_rank,
                                       OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_pair_exchange: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!send_buf || !recv_buf) {
    onecat::detail::set_last_error(
        "onecat_comm_pair_exchange: send_buf or recv_buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (peer_rank < 0 || peer_rank >= comm->world_size ||
      peer_rank == comm->rank) {
    onecat::detail::set_last_error(
        "onecat_comm_pair_exchange: invalid peer_rank %d", peer_rank);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_pair_exchange(comm, send_buf, recv_buf, self_dst,
                                           nbytes, peer_rank, stream);
  }
  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    onecat::detail::set_last_error(
        "onecat_comm_pair_exchange: requires world_size >= 2");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  if (self_dst != nullptr && self_dst != send_buf) {
    OnecatStatus st = onecat_memcpy_d2d_async(self_dst, send_buf, nbytes, stream);
    if (st != ONECAT_OK) return st;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ncclComm_t nc = static_cast<ncclComm_t>(comm->nccl_comm);
  OnecatStatus st = check_nccl(g_nccl.groupStart(), "ncclGroupStart");
  if (st != ONECAT_OK) return st;
  st = check_nccl(g_nccl.send(send_buf, nbytes, ncclUint8, peer_rank, nc,
                              cu_stream),
                  "ncclSend");
  if (st != ONECAT_OK) return st;
  st = check_nccl(g_nccl.recv(recv_buf, nbytes, ncclUint8, peer_rank, nc,
                              cu_stream),
                  "ncclRecv");
  if (st != ONECAT_OK) return st;
  return check_nccl(g_nccl.groupEnd(), "ncclGroupEnd");
}

OnecatStatus onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_send: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (peer_rank < 0 || peer_rank >= comm->world_size) {
    onecat::detail::set_last_error(
        "onecat_comm_send: peer_rank %d out of range [0, %d)", peer_rank,
        comm->world_size);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!buf) {
    onecat::detail::set_last_error("onecat_comm_send: buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    onecat::detail::set_last_error(
        "onecat_comm_send: cannot send in world_size == 1 communicator");
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_send(comm, buf, nbytes, peer_rank, stream);
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(g_nccl.send(buf, nbytes, ncclUint8, peer_rank,
                                static_cast<ncclComm_t>(comm->nccl_comm),
                                onecat::detail::unwrap_stream(stream)),
                    "ncclSend");
}

OnecatStatus onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_recv: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (peer_rank < 0 || peer_rank >= comm->world_size) {
    onecat::detail::set_last_error(
        "onecat_comm_recv: peer_rank %d out of range [0, %d)", peer_rank,
        comm->world_size);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!buf) {
    onecat::detail::set_last_error("onecat_comm_recv: buf is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    onecat::detail::set_last_error(
        "onecat_comm_recv: cannot recv in world_size == 1 communicator");
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_recv(comm, buf, nbytes, peer_rank, stream);
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(g_nccl.recv(buf, nbytes, ncclUint8, peer_rank,
                                static_cast<ncclComm_t>(comm->nccl_comm),
                                onecat::detail::unwrap_stream(stream)),
                    "ncclRecv");
}

OnecatStatus onecat_comm_all_reduce_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_all_reduce_rms_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* hidden_inout = desc->hidden_inout;
  void* residual_inout = desc->residual_inout;
  const void* norm_weight = desc->norm_weight;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  if (num_tokens == 0) {
    return ONECAT_OK;
  }

  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    return onecat::comm::launch_rms_norm_residual_fp16(
        comm->device_id, hidden_inout, residual_inout, norm_weight, eps,
        gemma_style, num_tokens, hidden_size, stream);
  }

  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_all_reduce_rms_norm_fp16(
        comm, hidden_inout, residual_inout, norm_weight, eps, gemma_style,
        num_tokens, hidden_size, stream);
  }

  const size_t total_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  OnecatStatus st = onecat_comm_all_reduce(
      comm, hidden_inout, hidden_inout, total_elems, ONECAT_DTYPE_FP16, stream);
  if (st != ONECAT_OK) {
    return st;
  }
  return onecat::comm::launch_rms_norm_residual_fp16(
      comm->device_id, hidden_inout, residual_inout, norm_weight, eps,
      gemma_style, num_tokens, hidden_size, stream);
}

OnecatStatus onecat_comm_barrier(OnecatComm comm, OnecatStream stream) {
  if (!comm) {
    onecat::detail::set_last_error("onecat_comm_barrier: comm is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend == onecat::comm::CommBackend::SINGLE_GPU) {
    return ONECAT_OK;
  }
  if (comm->backend == onecat::comm::CommBackend::LOCAL_P2P) {
    return onecat::comm::p2p_barrier(comm, stream);
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  return check_nccl(
      g_nccl.allReduce(comm->nccl_barrier_buf, comm->nccl_barrier_buf, 1,
                       ncclInt32, ncclSum,
                       static_cast<ncclComm_t>(comm->nccl_comm),
                       onecat::detail::unwrap_stream(stream)),
      "ncclAllReduce(barrier)");
}

}  // extern "C"
