// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for NVFP4 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

namespace onecat::sm70::nvfp4_detail {

struct DirectPushMailbox {
  uint4* slot0[3];
  uint4* slot1[3];
  const uint32_t* push_gen;
};

static __device__ __forceinline__ uint2 load_u2_unaligned(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
    return *reinterpret_cast<const uint2*>(ptr);
  }
  uint32_t lo = static_cast<uint32_t>(ptr[0]) |
                (static_cast<uint32_t>(ptr[1]) << 8) |
                (static_cast<uint32_t>(ptr[2]) << 16) |
                (static_cast<uint32_t>(ptr[3]) << 24);
  uint32_t hi = static_cast<uint32_t>(ptr[4]) |
                (static_cast<uint32_t>(ptr[5]) << 8) |
                (static_cast<uint32_t>(ptr[6]) << 16) |
                (static_cast<uint32_t>(ptr[7]) << 24);
  return make_uint2(lo, hi);
}

static __device__ __forceinline__ uint32_t pack_h2_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ uint32_t dp_ld_cv_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void dp_st_vol_v4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ uint16_t dp_escape_u16(uint16_t bits) {
  return (bits == 0x7F7Fu) ? 0x7E00u : bits;
}

static __device__ __forceinline__ size_t k16_half_index(int row, int col, int m) {
  return ((static_cast<size_t>(col >> 4) * static_cast<size_t>(m) +
           static_cast<size_t>(row))
          << 4) +
         static_cast<size_t>(col & 15);
}

// Internal cross-TU host launchers (no cross-TU __global__ launches).
OnecatStatus launch_pack_k16(const half* src, half* dst, int m, int k,
                             cudaStream_t stream);

OnecatStatus launch_nvfp4_qpn2_sota(
    const uint8_t* codes, const uint8_t* scales, const half* a_fp16,
    const half* a_k16, float global_scale, half* output, half* out_k16,
    void* workspace, size_t workspace_bytes, int m, int n_out, int k,
    bool fuse_silu_mul, bool direct_push, DirectPushMailbox mb,
    int push_world, cudaStream_t stream);

OnecatStatus launch_nvfp4_direct_kernel(const OnecatGemmNvfp4Desc* desc,
                                        cudaStream_t stream);

OnecatStatus launch_nvfp4_warp_gemm(const OnecatGemmNvfp4Desc* desc,
                                    cudaStream_t stream);

OnecatStatus launch_nvfp4_qp_split_gated(const uint8_t* codes,
                                         const uint8_t* scales,
                                         const half* packed_in, half* output,
                                         half* out_k16, int m, int n_out, int k,
                                         float global_scale,
                                         cudaStream_t stream);

OnecatStatus launch_nvfp4_coop_batch_dp(const uint8_t* codes,
                                        const uint8_t* scales,
                                        const half* packed_in, half* output,
                                        int m, int n_out, int k,
                                        float global_scale,
                                        DirectPushMailbox mb, int push_world,
                                        cudaStream_t stream);

OnecatStatus launch_nvfp4_coop_batch_std(const uint8_t* codes,
                                         const uint8_t* scales,
                                         const half* packed_in, half* output,
                                         int m, int n_out, int k,
                                         float global_scale,
                                         cudaStream_t stream);

}  // namespace onecat::sm70::nvfp4_detail
