#pragma once

// Metadata helpers shared by the SM70 dense (_C) and MoE (_moe_C) Marlin
// dispatchers. Scales and biases arrive in logical column order (in the SM70
// build marlin_permute_scales, marlin_moe_permute_scales and
// marlin_permute_bias return it); only the packed zero points keep Marlin's
// order, which the zero-point adapters undo.
// Internal linkage: each extension compiles its own copy.

#include <cuda_fp16.h>

namespace {

__device__ __forceinline__ int sm70_inverse_zp_interleave(int idx,
                                                          int num_bits) {
  if (num_bits == 4) {
    constexpr int inv[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    return inv[idx];
  }
  constexpr int inv[4] = {0, 2, 1, 3};
  return inv[idx];
}

// Inverse of Marlin's 64-element scale permutation, used for the zero points.
__device__ __forceinline__ int sm70_inverse_scale_perm(int idx) {
  return (idx % 8) * 8 + idx / 8;
}

}  // namespace
