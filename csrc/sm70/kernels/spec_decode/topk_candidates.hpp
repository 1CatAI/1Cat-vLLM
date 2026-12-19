// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "onecat/ops_spec_decode.h"

namespace onecat::sm70 {

// Splits each row of `desc` over several CTAs and merges the partial lists: same values and token
// ids as the one-CTA-per-row kernel. Returns false when the shape is not eligible.
bool split_local_topk_fp16(const OnecatLocalTopkDesc& desc, OnecatStream stream,
                           OnecatStatus* out_status);

}  // namespace onecat::sm70
