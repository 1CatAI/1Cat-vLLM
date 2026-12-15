// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L0 Hardware Microsecond Profiler (Chrome / Perfetto JSON).
#include "onecat/trace.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void write_json_escaped(FILE* f, const char* s) {
  std::fputc('"', f);
  if (s != nullptr) {
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
         *p != '\0'; ++p) {
      const unsigned char c = *p;
      switch (c) {
        case '"':
          std::fputs("\\\"", f);
          break;
        case '\\':
          std::fputs("\\\\", f);
          break;
        case '\b':
          std::fputs("\\b", f);
          break;
        case '\f':
          std::fputs("\\f", f);
          break;
        case '\n':
          std::fputs("\\n", f);
          break;
        case '\r':
          std::fputs("\\r", f);
          break;
        case '\t':
          std::fputs("\\t", f);
          break;
        default:
          if (c < 0x20u) {
            std::fprintf(f, "\\u%04x", static_cast<unsigned int>(c));
          } else {
            std::fputc(static_cast<int>(c), f);
          }
          break;
      }
    }
  }
  std::fputc('"', f);
}

}  // namespace

struct OnecatTracerImpl {
  struct Span {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t end_event = nullptr;
    char category[64] = {};
    char name[128] = {};
    uint32_t stream_lane = 0;
    bool started = false;
    bool ended = false;
  };

  int32_t device_id = -1;
  uint32_t max_spans = 0;
  uint32_t next_span = 0;
  bool origin_recorded = false;
  cudaEvent_t origin_event = nullptr;
  std::mutex mu;
  std::vector<Span> spans;
  std::unordered_map<uintptr_t, uint32_t> stream_lanes;

  ~OnecatTracerImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    if (origin_event != nullptr) {
      (void)cudaEventDestroy(origin_event);
      origin_event = nullptr;
    }
    for (auto& s : spans) {
      if (s.start_event != nullptr) {
        (void)cudaEventDestroy(s.start_event);
        s.start_event = nullptr;
      }
      if (s.end_event != nullptr) {
        (void)cudaEventDestroy(s.end_event);
        s.end_event = nullptr;
      }
    }
  }

  uint32_t resolve_lane(cudaStream_t s) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(s);
    auto it = stream_lanes.find(key);
    if (it != stream_lanes.end()) {
      return it->second;
    }
    const uint32_t lane = static_cast<uint32_t>(stream_lanes.size() + 1u);
    stream_lanes.emplace(key, lane);
    return lane;
  }
};

extern "C" {

OnecatStatus onecat_tracer_create(OnecatSession sess, uint32_t max_spans,
                                  OnecatTracer* out_tracer) {
  if (!sess || !out_tracer || max_spans == 0) {
    onecat::detail::set_last_error(
        "onecat_tracer_create: invalid arg (sess=%p, max_spans=%u)",
        static_cast<void*>(sess), max_spans);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_tracer = nullptr;

  const int dev_id = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatTracerImpl> impl(new (std::nothrow) OnecatTracerImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_tracer_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = dev_id;
  impl->max_spans = max_spans;
  impl->spans.resize(max_spans);

  ONECAT_CUDA_CHECK(
      cudaEventCreateWithFlags(&impl->origin_event, cudaEventDefault));
  for (uint32_t i = 0; i < max_spans; ++i) {
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->spans[i].start_event,
                                               cudaEventDefault));
    ONECAT_CUDA_CHECK(
        cudaEventCreateWithFlags(&impl->spans[i].end_event, cudaEventDefault));
  }

  *out_tracer = impl.release();
  return ONECAT_OK;
}

void onecat_tracer_destroy(OnecatTracer tracer) { delete tracer; }

OnecatStatus onecat_tracer_begin(OnecatTracer tracer, const char* category,
                                 const char* name, OnecatStream stream,
                                 uint32_t* out_span_id) {
  if (!tracer || !out_span_id) {
    onecat::detail::set_last_error(
        "onecat_tracer_begin: tracer or out_span_id is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(tracer->mu);
  if (tracer->next_span >= tracer->max_spans) {
    onecat::detail::set_last_error(
        "onecat_tracer_begin: span buffer full (%u/%u); call "
        "onecat_tracer_reset",
        tracer->next_span, tracer->max_spans);
    return ONECAT_ERR_OOM;
  }

  const uint32_t id = tracer->next_span++;
  auto& span = tracer->spans[id];
  std::snprintf(span.category, sizeof(span.category), "%s",
                (category && category[0] != '\0') ? category : "gpu");
  std::snprintf(span.name, sizeof(span.name), "%s",
                (name && name[0] != '\0') ? name : "op");

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  span.stream_lane = tracer->resolve_lane(cu_stream);
  span.started = true;
  span.ended = false;

  if (!tracer->origin_recorded) {
    ONECAT_CUDA_CHECK(cudaEventRecord(tracer->origin_event, cu_stream));
    tracer->origin_recorded = true;
  }
  ONECAT_CUDA_CHECK(cudaEventRecord(span.start_event, cu_stream));

  *out_span_id = id;
  return ONECAT_OK;
}

OnecatStatus onecat_tracer_end(OnecatTracer tracer, uint32_t span_id,
                               OnecatStream stream) {
  if (!tracer) {
    onecat::detail::set_last_error("onecat_tracer_end: tracer is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(tracer->mu);
  if (span_id >= tracer->next_span) {
    onecat::detail::set_last_error(
        "onecat_tracer_end: span_id %u out of range (active=%u)", span_id,
        tracer->next_span);
    return ONECAT_ERR_INVALID_ARG;
  }
  auto& span = tracer->spans[span_id];
  if (!span.started || span.ended) {
    onecat::detail::set_last_error(
        "onecat_tracer_end: span_id %u invalid state (started=%d, ended=%d)",
        span_id, static_cast<int>(span.started), static_cast<int>(span.ended));
    return ONECAT_ERR_INVALID_ARG;
  }

  ONECAT_CUDA_CHECK(
      cudaEventRecord(span.end_event, onecat::detail::unwrap_stream(stream)));
  span.ended = true;
  return ONECAT_OK;
}

OnecatStatus onecat_tracer_flush_json(OnecatTracer tracer, const char* path) {
  if (!tracer || !path || path[0] == '\0') {
    onecat::detail::set_last_error(
        "onecat_tracer_flush_json: tracer or path is NULL/empty");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(tracer->mu);
  onecat::detail::ScopedDevice sd(tracer->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  if (tracer->origin_recorded) {
    ONECAT_CUDA_CHECK(cudaEventSynchronize(tracer->origin_event));
    for (uint32_t i = 0; i < tracer->next_span; ++i) {
      auto& span = tracer->spans[i];
      if (span.started && span.ended) {
        ONECAT_CUDA_CHECK(cudaEventSynchronize(span.end_event));
      }
    }
  }

  FILE* f = std::fopen(path, "w");
  if (!f) {
    onecat::detail::set_last_error(
        "onecat_tracer_flush_json: fopen('%s') failed: %s", path,
        std::strerror(errno));
    return ONECAT_ERR_IO;
  }

  std::fputs("{\"traceEvents\":[\n", f);
  bool first = true;
  for (uint32_t i = 0; i < tracer->next_span; ++i) {
    const auto& span = tracer->spans[i];
    if (!span.started || !span.ended) {
      continue;
    }
    float start_ms = 0.0f;
    float dur_ms = 0.0f;
    cudaError_t e1 =
        cudaEventElapsedTime(&start_ms, tracer->origin_event, span.start_event);
    cudaError_t e2 =
        cudaEventElapsedTime(&dur_ms, span.start_event, span.end_event);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      std::fclose(f);
      return onecat::detail::check_cuda(e1 != cudaSuccess ? e1 : e2, __FILE__,
                                        __LINE__);
    }

    const double ts_us = std::max(0.0, static_cast<double>(start_ms) * 1000.0);
    const double dur_us = std::max(0.0, static_cast<double>(dur_ms) * 1000.0);

    if (!first) {
      std::fputs(",\n", f);
    }
    first = false;

    std::fputs("{\"name\":", f);
    write_json_escaped(f, span.name);
    std::fputs(",\"cat\":", f);
    write_json_escaped(f, span.category);
    std::fprintf(
        f, ",\"ph\":\"X\",\"ts\":%.3f,\"dur\":%.3f,\"pid\":%d,\"tid\":%u}",
        ts_us, dur_us, tracer->device_id, span.stream_lane);
  }
  std::fputs("\n]}\n", f);

  const bool io_err = (std::ferror(f) != 0);
  if (std::fclose(f) != 0 || io_err) {
    onecat::detail::set_last_error(
        "onecat_tracer_flush_json: write/close error for '%s'", path);
    return ONECAT_ERR_IO;
  }
  return ONECAT_OK;
}

void onecat_tracer_reset(OnecatTracer tracer) {
  if (!tracer) {
    return;
  }
  std::lock_guard<std::mutex> lock(tracer->mu);
  for (uint32_t i = 0; i < tracer->next_span; ++i) {
    tracer->spans[i].started = false;
    tracer->spans[i].ended = false;
  }
  tracer->next_span = 0;
  tracer->origin_recorded = false;
}

}  // extern "C"
