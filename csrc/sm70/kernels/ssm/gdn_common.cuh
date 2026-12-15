// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM/GDN Common Device Helpers & Internal Launchers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "../common/sm70_common.cuh"

#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::sigmoid_f32;
using onecat::sm70::silu_f32;
using onecat::sm70::softplus_f32;
using onecat::sm70::warp_reduce_sum;

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_chunk_prefill(const OnecatGdnStepDesc* desc,
                                          int target_dev,
                                          cudaStream_t cu_stream,
                                          bool state_vk,
                                          bool* ran_chunked_wy);

}  // namespace onecat::gdn_detail
