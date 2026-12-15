// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Hardware Microsecond Profiler C ABI (Perfetto / Chrome
// Trace).
#ifndef ONECAT_TRACE_H
#define ONECAT_TRACE_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

OnecatStatus onecat_tracer_create(OnecatSession sess, uint32_t max_spans,
                                  OnecatTracer* out_tracer);
void onecat_tracer_destroy(OnecatTracer tracer);

// Records start/end cudaEvent on `stream` (zero CPU sync on hot path).
OnecatStatus onecat_tracer_begin(OnecatTracer tracer, const char* category,
                                 const char* name, OnecatStream stream,
                                 uint32_t* out_span_id);
OnecatStatus onecat_tracer_end(OnecatTracer tracer, uint32_t span_id,
                               OnecatStream stream);

// Synchronizes recorded spans and writes Chrome/Perfetto JSON trace to disk.
OnecatStatus onecat_tracer_flush_json(OnecatTracer tracer, const char* path);
void onecat_tracer_reset(OnecatTracer tracer);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_TRACE_H
