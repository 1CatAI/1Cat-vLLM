// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L0/L1 Hardware SM Partitioning via CUDA 12.5+ Green Contexts.
// Dynamically loads CUDA Driver API symbols via dlopen("libcuda.so.1") so
// lib1cat_sm70.so retains zero hard link-time dependency on libcuda.so and
// degrades cleanly on drivers older than 12.5.
#include "runtime/internal.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>

namespace {

constexpr int32_t kMinGreenCtxDriverVersion = 12050;

template <typename Fn>
bool load_sym_opt(void* handle, const char* name, Fn& out_fn) noexcept {
  void* sym = dlsym(handle, name);
  if (sym == nullptr) {
    return false;
  }
  out_fn = reinterpret_cast<Fn>(sym);
  return true;
}

struct DriverApi {
  void* dl_handle = nullptr;
  bool core_ok = false;
  bool green_ctx_ok = false;

  decltype(&cuInit) init = nullptr;
  decltype(&cuDriverGetVersion) driver_get_version = nullptr;
  decltype(&cuDeviceGet) device_get = nullptr;
  decltype(&cuGetErrorName) get_error_name = nullptr;
  decltype(&cuGetErrorString) get_error_string = nullptr;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  decltype(&cuDeviceGetDevResource) device_get_dev_resource = nullptr;
  decltype(&cuDevSmResourceSplitByCount) dev_sm_resource_split_by_count =
      nullptr;
  decltype(&cuDevResourceGenerateDesc) dev_resource_generate_desc = nullptr;
  decltype(&cuGreenCtxCreate) green_ctx_create = nullptr;
  decltype(&cuGreenCtxStreamCreate) green_ctx_stream_create = nullptr;
  decltype(&cuGreenCtxDestroy) green_ctx_destroy = nullptr;
  decltype(&cuStreamDestroy) stream_destroy = nullptr;
#endif
};

std::once_flag g_driver_once;
DriverApi g_driver;

const DriverApi& get_driver_api() {
  std::call_once(g_driver_once, []() {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
      h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (h == nullptr) {
      return;
    }
    g_driver.dl_handle = h;
    g_driver.core_ok =
        load_sym_opt(h, "cuInit", g_driver.init) &&
        load_sym_opt(h, "cuDriverGetVersion", g_driver.driver_get_version) &&
        load_sym_opt(h, "cuDeviceGet", g_driver.device_get);
    (void)load_sym_opt(h, "cuGetErrorName", g_driver.get_error_name);
    (void)load_sym_opt(h, "cuGetErrorString", g_driver.get_error_string);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
    if (g_driver.core_ok) {
      const bool has_stream_destroy =
          load_sym_opt(h, "cuStreamDestroy_v2", g_driver.stream_destroy) ||
          load_sym_opt(h, "cuStreamDestroy", g_driver.stream_destroy);
      g_driver.green_ctx_ok =
          has_stream_destroy &&
          load_sym_opt(h, "cuDeviceGetDevResource",
                       g_driver.device_get_dev_resource) &&
          load_sym_opt(h, "cuDevSmResourceSplitByCount",
                       g_driver.dev_sm_resource_split_by_count) &&
          load_sym_opt(h, "cuDevResourceGenerateDesc",
                       g_driver.dev_resource_generate_desc) &&
          load_sym_opt(h, "cuGreenCtxCreate", g_driver.green_ctx_create) &&
          load_sym_opt(h, "cuGreenCtxStreamCreate",
                       g_driver.green_ctx_stream_create) &&
          load_sym_opt(h, "cuGreenCtxDestroy", g_driver.green_ctx_destroy);
    }
#endif
  });
  return g_driver;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
void set_cu_error(const DriverApi& drv, CUresult err, const char* op) {
  const char* name = nullptr;
  const char* desc = nullptr;
  if (drv.get_error_name != nullptr) {
    (void)drv.get_error_name(err, &name);
  }
  if (drv.get_error_string != nullptr) {
    (void)drv.get_error_string(err, &desc);
  }
  onecat::detail::set_last_error(
      "CUDA Driver error %d (%s) in %s: %s", static_cast<int>(err),
      name ? name : "unknown", op ? op : "sm_partition", desc ? desc : "");
}
#endif

void sm_granularity_for_arch(int32_t sm_major, int32_t* out_min_sm,
                             int32_t* out_step_sm) noexcept {
  if (sm_major >= 9) {
    *out_min_sm = 8;
    *out_step_sm = 8;
  } else if (sm_major >= 8) {
    *out_min_sm = 4;
    *out_step_sm = 2;
  } else if (sm_major >= 7) {
    *out_min_sm = 2;
    *out_step_sm = 2;
  } else {
    *out_min_sm = 1;
    *out_step_sm = 1;
  }
}

int32_t round_up_sm_count(int32_t requested, int32_t min_sm,
                          int32_t step_sm) noexcept {
  int32_t val = std::max(requested, min_sm);
  if (step_sm > 1) {
    const int32_t rem = val % step_sm;
    if (rem != 0) {
      val += (step_sm - rem);
    }
  }
  return val;
}

int32_t query_driver_version_best_effort(const DriverApi& drv) noexcept {
  int drv_ver = 0;
  if (drv.core_ok && drv.driver_get_version != nullptr &&
      drv.driver_get_version(&drv_ver) == CUDA_SUCCESS && drv_ver > 0) {
    return static_cast<int32_t>(drv_ver);
  }
  int rt_drv_ver = 0;
  if (cudaDriverGetVersion(&rt_drv_ver) == cudaSuccess && rt_drv_ver > 0) {
    return static_cast<int32_t>(rt_drv_ver);
  }
  (void)cudaGetLastError();
  return 0;
}

}  // namespace

struct OnecatSmPartitionImpl {
  OnecatStreamImpl stream_wrapper{};
  OnecatSmPartitionInfo info{};
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  CUgreenCtx green_ctx = nullptr;
#endif

  ~OnecatSmPartitionImpl() {
    if (info.device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(info.device_id);
    onecat::detail::free_mla_topk_mcta_scratch(stream_wrapper);
    if (info.green_ctx_active) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
      const DriverApi& drv = get_driver_api();
      if (stream_wrapper.stream != nullptr && drv.stream_destroy != nullptr) {
        (void)drv.stream_destroy(
            reinterpret_cast<CUstream>(stream_wrapper.stream));
        stream_wrapper.stream = nullptr;
      }
      if (green_ctx != nullptr && drv.green_ctx_destroy != nullptr) {
        (void)drv.green_ctx_destroy(green_ctx);
        green_ctx = nullptr;
      }
#endif
    } else if (stream_wrapper.stream != nullptr) {
      (void)cudaStreamDestroy(stream_wrapper.stream);
      stream_wrapper.stream = nullptr;
    }
  }
};

extern "C" {

OnecatStatus onecat_sm_partition_supported(int32_t device_id,
                                           int32_t* out_driver_version,
                                           int32_t* out_min_sm_granularity,
                                           bool* out_supported) {
  if (out_supported == nullptr) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_supported: out_supported is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_supported = false;
  if (out_driver_version != nullptr) {
    *out_driver_version = 0;
  }
  if (out_min_sm_granularity != nullptr) {
    *out_min_sm_granularity = 0;
  }

  int32_t dev_count = 0;
  OnecatStatus st = onecat_device_count(&dev_count);
  if (st != ONECAT_OK) {
    return st;
  }
  if (device_id < 0 || device_id >= dev_count) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_supported: device_id %d out of range [0, %d)",
        device_id, dev_count);
    return ONECAT_ERR_INVALID_ARG;
  }

  int sm_major = 0;
  int total_sms = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_major, cudaDevAttrComputeCapabilityMajor, device_id));
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &total_sms, cudaDevAttrMultiProcessorCount, device_id));

  int32_t min_sm = 2;
  int32_t step_sm = 2;
  sm_granularity_for_arch(static_cast<int32_t>(sm_major), &min_sm, &step_sm);
  if (out_min_sm_granularity != nullptr) {
    *out_min_sm_granularity = min_sm;
  }

  const DriverApi& drv = get_driver_api();
  const int32_t drv_ver = query_driver_version_best_effort(drv);
  if (out_driver_version != nullptr) {
    *out_driver_version = drv_ver;
  }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  if (!drv.green_ctx_ok || drv_ver < kMinGreenCtxDriverVersion ||
      sm_major < 7 || total_sms <= min_sm) {
    *out_supported = false;
    return ONECAT_OK;
  }

  if (drv.init(0u) != CUDA_SUCCESS) {
    *out_supported = false;
    return ONECAT_OK;
  }
  CUdevice cu_dev = 0;
  if (drv.device_get(&cu_dev, device_id) != CUDA_SUCCESS) {
    *out_supported = false;
    return ONECAT_OK;
  }
  CUdevResource full{};
  if (drv.device_get_dev_resource(cu_dev, &full, CU_DEV_RESOURCE_TYPE_SM) !=
      CUDA_SUCCESS) {
    *out_supported = false;
    return ONECAT_OK;
  }
  *out_supported = (full.sm.smCount > static_cast<unsigned int>(min_sm));
  return ONECAT_OK;
#else
  *out_supported = false;
  return ONECAT_OK;
#endif
}

OnecatStatus onecat_sm_partition_create(OnecatSession sess,
                                        int32_t requested_sms,
                                        OnecatSmPartition* out_part) {
  if (!sess || !out_part) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create: sess or out_part is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_part = nullptr;

  if (requested_sms < 0) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create: requested_sms (%d) must be >= 0",
        requested_sms);
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t device_id = onecat::detail::unwrap_device(sess);
  if (device_id < 0) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create: invalid session device_id %d", device_id);
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice sd(device_id);
  ONECAT_CUDA_CHECK(sd.err);

  int sm_major = 0;
  int total_sms = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_major, cudaDevAttrComputeCapabilityMajor, device_id));
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &total_sms, cudaDevAttrMultiProcessorCount, device_id));

  const DriverApi& drv = get_driver_api();
  const int32_t drv_ver = query_driver_version_best_effort(drv);

  std::unique_ptr<OnecatSmPartitionImpl> impl(new (std::nothrow)
                                                  OnecatSmPartitionImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_sm_partition_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->info.device_id = device_id;
  impl->info.requested_sms = requested_sms;
  impl->info.total_sms = static_cast<int32_t>(total_sms);
  impl->info.driver_version = drv_ver;

  // Full Tier (whole-GPU dedicated non-blocking stream) when requested_sms == 0
  // or requested_sms >= total_sms.
  if (requested_sms == 0 || requested_sms >= total_sms) {
    ONECAT_CUDA_CHECK(cudaStreamCreateWithFlags(&impl->stream_wrapper.stream,
                                                cudaStreamNonBlocking));
    impl->stream_wrapper.device_id = device_id;
    impl->stream_wrapper.owned = false;
    OnecatStatus scratch_st =
        onecat::detail::alloc_mla_topk_mcta_scratch(impl->stream_wrapper);
    if (scratch_st != ONECAT_OK) {
      return scratch_st;
    }
    impl->info.granted_sms = static_cast<int32_t>(total_sms);
    impl->info.green_ctx_active = false;
    *out_part = impl.release();
    return ONECAT_OK;
  }

  int32_t min_sm = 2;
  int32_t step_sm = 2;
  sm_granularity_for_arch(static_cast<int32_t>(sm_major), &min_sm, &step_sm);
  const int32_t want = round_up_sm_count(requested_sms, min_sm, step_sm);
  if (want >= total_sms) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create: requested_sms=%d rounds up to %d >= "
        "total_sms=%d on device %d (pass 0 for whole-GPU stream)",
        requested_sms, want, total_sms, device_id);
    return ONECAT_ERR_INVALID_ARG;
  }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  if (!drv.green_ctx_ok || drv_ver < kMinGreenCtxDriverVersion) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create: CUDA 12.5+ Green Contexts unsupported "
        "(driver_version=%d, symbols_loaded=%d)",
        drv_ver, static_cast<int>(drv.green_ctx_ok));
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUresult r = drv.init(0u);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuInit");
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUdevice cu_dev = 0;
  r = drv.device_get(&cu_dev, device_id);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuDeviceGet");
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUdevResource full{};
  r = drv.device_get_dev_resource(cu_dev, &full, CU_DEV_RESOURCE_TYPE_SM);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuDeviceGetDevResource");
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUdevResource group{};
  CUdevResource remainder{};
  unsigned int nb_groups = 1u;
  r = drv.dev_sm_resource_split_by_count(&group, &nb_groups, &full, &remainder,
                                         0u, static_cast<unsigned int>(want));
  if (r != CUDA_SUCCESS || nb_groups < 1u) {
    if (r != CUDA_SUCCESS) {
      set_cu_error(drv, r, "cuDevSmResourceSplitByCount");
    } else {
      onecat::detail::set_last_error(
          "onecat_sm_partition_create: cuDevSmResourceSplitByCount returned 0 "
          "groups for want=%d on device %d",
          want, device_id);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUdevResourceDesc desc = nullptr;
  r = drv.dev_resource_generate_desc(&desc, &group, 1u);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuDevResourceGenerateDesc");
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUgreenCtx green = nullptr;
  r = drv.green_ctx_create(&green, desc, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM);
  if (r != CUDA_SUCCESS || green == nullptr) {
    if (r != CUDA_SUCCESS) {
      set_cu_error(drv, r, "cuGreenCtxCreate");
    } else {
      onecat::detail::set_last_error(
          "onecat_sm_partition_create: cuGreenCtxCreate returned NULL context");
    }
    return ONECAT_ERR_UNSUPPORTED;
  }
  impl->green_ctx = green;
  impl->info.green_ctx_active = true;

  CUstream cu_stream = nullptr;
  r = drv.green_ctx_stream_create(&cu_stream, green, CU_STREAM_NON_BLOCKING, 0);
  if (r != CUDA_SUCCESS || cu_stream == nullptr) {
    if (r != CUDA_SUCCESS) {
      set_cu_error(drv, r, "cuGreenCtxStreamCreate");
    } else {
      onecat::detail::set_last_error(
          "onecat_sm_partition_create: cuGreenCtxStreamCreate returned NULL "
          "stream");
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t granted =
      (group.sm.smCount > 0u) ? static_cast<int32_t>(group.sm.smCount) : want;
  impl->stream_wrapper.stream = reinterpret_cast<cudaStream_t>(cu_stream);
  impl->stream_wrapper.device_id = device_id;
  impl->stream_wrapper.owned = false;
  OnecatStatus scratch_st =
      onecat::detail::alloc_mla_topk_mcta_scratch(impl->stream_wrapper);
  if (scratch_st != ONECAT_OK) {
    return scratch_st;
  }
  impl->info.granted_sms = granted;

  *out_part = impl.release();
  return ONECAT_OK;
#else
  onecat::detail::set_last_error(
      "onecat_sm_partition_create: built with CUDA toolkit < 12.5; Green "
      "Contexts unavailable");
  return ONECAT_ERR_UNSUPPORTED;
#endif
}

OnecatStatus onecat_sm_partition_create_pair(OnecatSession sess,
                                             int32_t primary_sms,
                                             OnecatSmPartition* out_primary,
                                             OnecatSmPartition* out_remainder) {
  if (!sess || !out_primary || !out_remainder) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create_pair: sess or output pointer is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_primary = nullptr;
  *out_remainder = nullptr;

  if (primary_sms <= 0) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create_pair: primary_sms (%d) must be > 0",
        primary_sms);
    return ONECAT_ERR_INVALID_ARG;
  }

  const int32_t device_id = onecat::detail::unwrap_device(sess);
  if (device_id < 0) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create_pair: invalid session device_id %d",
        device_id);
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice sd(device_id);
  ONECAT_CUDA_CHECK(sd.err);

  int sm_major = 0;
  int total_sms = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_major, cudaDevAttrComputeCapabilityMajor, device_id));
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(
      &total_sms, cudaDevAttrMultiProcessorCount, device_id));

  int32_t min_sm = 2;
  int32_t step_sm = 2;
  sm_granularity_for_arch(static_cast<int32_t>(sm_major), &min_sm, &step_sm);
  const int32_t want = round_up_sm_count(primary_sms, min_sm, step_sm);
  if (want >= total_sms || (total_sms - want) < min_sm) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create_pair: primary_sms=%d (rounded=%d) leaves "
        "insufficient remainder out of total_sms=%d (min_sm=%d)",
        primary_sms, want, total_sms, min_sm);
    return ONECAT_ERR_INVALID_ARG;
  }

  const DriverApi& drv = get_driver_api();
  const int32_t drv_ver = query_driver_version_best_effort(drv);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  if (!drv.green_ctx_ok || drv_ver < kMinGreenCtxDriverVersion) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_create_pair: CUDA 12.5+ Green Contexts "
        "unsupported (driver_version=%d, symbols_loaded=%d)",
        drv_ver, static_cast<int>(drv.green_ctx_ok));
    return ONECAT_ERR_UNSUPPORTED;
  }

  CUresult r = drv.init(0u);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuInit");
    return ONECAT_ERR_UNSUPPORTED;
  }
  CUdevice cu_dev = 0;
  r = drv.device_get(&cu_dev, device_id);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuDeviceGet");
    return ONECAT_ERR_UNSUPPORTED;
  }
  CUdevResource full{};
  r = drv.device_get_dev_resource(cu_dev, &full, CU_DEV_RESOURCE_TYPE_SM);
  if (r != CUDA_SUCCESS) {
    set_cu_error(drv, r, "cuDeviceGetDevResource");
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Single hardware split producing strictly disjoint SM sets:
  //   group     -> [0 .. want)            (Prefill Lane restricted partition)
  //   remainder -> [want .. total_sms)    (Main Decode complementary partition)
  CUdevResource group{};
  CUdevResource remainder{};
  unsigned int nb_groups = 1u;
  r = drv.dev_sm_resource_split_by_count(&group, &nb_groups, &full, &remainder,
                                         0u, static_cast<unsigned int>(want));
  if (r != CUDA_SUCCESS || nb_groups < 1u || remainder.sm.smCount == 0u) {
    if (r != CUDA_SUCCESS) {
      set_cu_error(drv, r, "cuDevSmResourceSplitByCount");
    } else {
      onecat::detail::set_last_error(
          "onecat_sm_partition_create_pair: disjoint split failed "
          "(nb_groups=%u, rem_sms=%u)",
          nb_groups, remainder.sm.smCount);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto build_from_res =
      [&](CUdevResource* res, int32_t req_sms,
          std::unique_ptr<OnecatSmPartitionImpl>& out) -> OnecatStatus {
    out.reset(new (std::nothrow) OnecatSmPartitionImpl());
    if (!out) {
      onecat::detail::set_last_error("onecat_sm_partition_create_pair: OOM");
      return ONECAT_ERR_OOM;
    }
    out->info.device_id = device_id;
    out->info.requested_sms = req_sms;
    out->info.total_sms = static_cast<int32_t>(total_sms);
    out->info.driver_version = drv_ver;

    CUdevResourceDesc desc = nullptr;
    CUresult cr = drv.dev_resource_generate_desc(&desc, res, 1u);
    if (cr != CUDA_SUCCESS) {
      set_cu_error(drv, cr, "cuDevResourceGenerateDesc");
      return ONECAT_ERR_UNSUPPORTED;
    }
    CUgreenCtx green = nullptr;
    cr = drv.green_ctx_create(&green, desc, cu_dev,
                              CU_GREEN_CTX_DEFAULT_STREAM);
    if (cr != CUDA_SUCCESS || green == nullptr) {
      if (cr != CUDA_SUCCESS) {
        set_cu_error(drv, cr, "cuGreenCtxCreate");
      } else {
        onecat::detail::set_last_error(
            "onecat_sm_partition_create_pair: cuGreenCtxCreate returned NULL");
      }
      return ONECAT_ERR_UNSUPPORTED;
    }
    out->green_ctx = green;
    out->info.green_ctx_active = true;

    CUstream cu_stream = nullptr;
    cr = drv.green_ctx_stream_create(&cu_stream, green, CU_STREAM_NON_BLOCKING,
                                     0);
    if (cr != CUDA_SUCCESS || cu_stream == nullptr) {
      if (cr != CUDA_SUCCESS) {
        set_cu_error(drv, cr, "cuGreenCtxStreamCreate");
      } else {
        onecat::detail::set_last_error(
            "onecat_sm_partition_create_pair: cuGreenCtxStreamCreate NULL");
      }
      return ONECAT_ERR_UNSUPPORTED;
    }
    out->stream_wrapper.stream = reinterpret_cast<cudaStream_t>(cu_stream);
    out->stream_wrapper.device_id = device_id;
    out->stream_wrapper.owned = false;
    OnecatStatus scratch_st =
        onecat::detail::alloc_mla_topk_mcta_scratch(out->stream_wrapper);
    if (scratch_st != ONECAT_OK) {
      return scratch_st;
    }
    out->info.granted_sms = static_cast<int32_t>(res->sm.smCount);
    return ONECAT_OK;
  };

  std::unique_ptr<OnecatSmPartitionImpl> p_impl;
  std::unique_ptr<OnecatSmPartitionImpl> r_impl;
  OnecatStatus st = build_from_res(&group, primary_sms, p_impl);
  if (st != ONECAT_OK) {
    return st;
  }
  st = build_from_res(&remainder, total_sms - p_impl->info.granted_sms, r_impl);
  if (st != ONECAT_OK) {
    return st;
  }

  *out_primary = p_impl.release();
  *out_remainder = r_impl.release();
  return ONECAT_OK;
#else
  onecat::detail::set_last_error(
      "onecat_sm_partition_create_pair: built with CUDA toolkit < 12.5");
  return ONECAT_ERR_UNSUPPORTED;
#endif
}

void onecat_sm_partition_destroy(OnecatSmPartition part) { delete part; }

OnecatStream onecat_sm_partition_stream(OnecatSmPartition part) {
  return part ? &part->stream_wrapper : nullptr;
}

OnecatStatus onecat_sm_partition_query(OnecatSmPartition part,
                                       OnecatSmPartitionInfo* out_info) {
  if (!part || !out_info) {
    onecat::detail::set_last_error(
        "onecat_sm_partition_query: part or out_info is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_info = part->info;
  return ONECAT_OK;
}

}  // extern "C"
