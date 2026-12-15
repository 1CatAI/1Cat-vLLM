// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Capability-Family SM70 Kernel C ABI (Umbrella Header).
// STRICT RULES:
//   1. Grouped ONLY by capability family (gemm, norm_quant, attention, moe,
//      ssm, spec_decode, vision).
//   2. ALL runtime behavior comes from explicit descriptor fields — ZERO
//      getenv() in hot paths!
//   3. Zero libtorch / libpython / CUDA headers exposed here.
#ifndef ONECAT_OPS_H
#define ONECAT_OPS_H

#include "onecat/types.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_attention.h"
#include "onecat/ops_attention_mla.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_ssm.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/ops_vision.h"

#endif  // ONECAT_OPS_H
