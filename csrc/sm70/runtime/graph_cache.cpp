// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Fixed-Bucket CUDA Graph Cache.
#include "runtime/internal.hpp"

#include <cinttypes>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

struct OnecatGraphCacheImpl {
  int32_t device_id = -1;
  bool capturing = false;
  cudaStream_t capturing_stream = nullptr;
  std::mutex mu;
  std::unordered_map<uint64_t, cudaGraphExec_t> execs;

  ~OnecatGraphCacheImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    for (auto& kv : execs) {
      if (kv.second != nullptr) {
        (void)cudaGraphExecDestroy(kv.second);
      }
    }
    execs.clear();
  }
};

extern "C" {

OnecatStatus onecat_graph_cache_create(OnecatSession sess,
                                       OnecatGraphCache* out_cache) {
  if (!sess || !out_cache) {
    onecat::detail::set_last_error(
        "onecat_graph_cache_create: sess or out_cache is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_cache = nullptr;

  std::unique_ptr<OnecatGraphCacheImpl> impl(new (std::nothrow)
                                                 OnecatGraphCacheImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_graph_cache_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = onecat::detail::unwrap_device(sess);
  *out_cache = impl.release();
  return ONECAT_OK;
}

void onecat_graph_cache_destroy(OnecatGraphCache cache) { delete cache; }

OnecatStatus onecat_graph_begin_capture(OnecatGraphCache cache,
                                        OnecatStream stream) {
  if (!cache || !stream) {
    onecat::detail::set_last_error(
        "onecat_graph_begin_capture: cache and non-null non-default stream "
        "required");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (cu_stream == nullptr) {
    onecat::detail::set_last_error(
        "onecat_graph_begin_capture: cannot capture on legacy default stream");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(cache->mu);
  if (cache->capturing) {
    onecat::detail::set_last_error(
        "onecat_graph_begin_capture: capture already active on this cache");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice sd(cache->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(
      cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeRelaxed));
  cache->capturing = true;
  cache->capturing_stream = cu_stream;
  return ONECAT_OK;
}

OnecatStatus onecat_graph_end_capture(OnecatGraphCache cache,
                                      uint64_t bucket_key,
                                      OnecatStream stream) {
  if (!cache || !stream) {
    onecat::detail::set_last_error(
        "onecat_graph_end_capture: cache or stream is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  std::lock_guard<std::mutex> lock(cache->mu);
  if (!cache->capturing || cache->capturing_stream != cu_stream) {
    onecat::detail::set_last_error(
        "onecat_graph_end_capture: no matching active capture on this stream");
    return ONECAT_ERR_INVALID_ARG;
  }
  cache->capturing = false;
  cache->capturing_stream = nullptr;

  onecat::detail::ScopedDevice sd(cache->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  cudaGraph_t graph = nullptr;
  cudaError_t end_err = cudaStreamEndCapture(cu_stream, &graph);
  if (end_err != cudaSuccess) {
    if (graph != nullptr) {
      (void)cudaGraphDestroy(graph);
    }
    return onecat::detail::check_cuda(end_err, __FILE__, __LINE__);
  }
  if (graph == nullptr) {
    onecat::detail::set_last_error(
        "onecat_graph_end_capture: cudaStreamEndCapture returned NULL graph");
    return ONECAT_ERR_CUDA;
  }

  cudaGraphExec_t exec = nullptr;
  cudaError_t inst_err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
  (void)cudaGraphDestroy(graph);
  if (inst_err != cudaSuccess) {
    return onecat::detail::check_cuda(inst_err, __FILE__, __LINE__);
  }

  auto it = cache->execs.find(bucket_key);
  if (it != cache->execs.end()) {
    if (it->second != nullptr) {
      (void)cudaGraphExecDestroy(it->second);
    }
    it->second = exec;
  } else {
    cache->execs.emplace(bucket_key, exec);
  }
  return ONECAT_OK;
}

bool onecat_graph_has(OnecatGraphCache cache, uint64_t bucket_key) {
  if (!cache) {
    return false;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  return cache->execs.find(bucket_key) != cache->execs.end();
}

OnecatStatus onecat_graph_launch(OnecatGraphCache cache, uint64_t bucket_key,
                                 OnecatStream stream) {
  if (!cache) {
    onecat::detail::set_last_error("onecat_graph_launch: cache is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  cudaGraphExec_t exec = nullptr;
  {
    std::lock_guard<std::mutex> lock(cache->mu);
    auto it = cache->execs.find(bucket_key);
    if (it == cache->execs.end() || it->second == nullptr) {
      onecat::detail::set_last_error(
          "onecat_graph_launch: bucket_key 0x%" PRIx64 " not in cache",
          bucket_key);
      return ONECAT_ERR_INVALID_ARG;
    }
    exec = it->second;
  }

  onecat::detail::ScopedDevice sd(cache->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  ONECAT_CUDA_CHECK(
      cudaGraphLaunch(exec, onecat::detail::unwrap_stream(stream)));
  return ONECAT_OK;
}

uint32_t onecat_graph_count(OnecatGraphCache cache) {
  if (!cache) {
    return 0;
  }
  std::lock_guard<std::mutex> lock(cache->mu);
  return static_cast<uint32_t>(cache->execs.size());
}

}  // extern "C"
