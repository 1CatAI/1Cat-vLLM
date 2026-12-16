// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Volta SM70 Global-Only TQ4-NC Writer & Prefill FWHT Helpers (D=128).
//
// Keeps rel_paged_attention.cu <= 1,500 LOC while providing:
//   1. attn_kv_clip_norm_write_tq4_d128_kernel: 1 warp per (tok, kvh), K L2-clip + V RMSNorm +
//      128-pt orthonormal FWHT + 4-bit Lloyd-Max + exact norm-corrected FP32 scale.
//   2. tq4_fwht_swizzled_smem_rows / tq4_fwht_linear_smem_rows: O(1) Q/O-side Hadamard transforms
//      for rel_paged_attn_prefill_d128_kernel so the inner HMMA884 loop has zero Hadamard ALU.
// STRICT HYGIENE: Zero local-memory spills (lmem == 0), unconditional __syncthreads, graph-safe.

#pragma once

__global__ __launch_bounds__(128, 2) void attn_kv_clip_norm_write_tq4_d128_kernel(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int32_t num_tokens, int32_t num_kv_heads,
    int32_t block_size, float qk_thr, float eps, bool norm_v) {
  const int32_t warp_global =
      static_cast<int32_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int32_t lane = threadIdx.x & 31;
  const int32_t total = num_tokens * num_kv_heads;
  if (warp_global >= total) {
    return;
  }

  const int32_t tok = warp_global / num_kv_heads;
  const int32_t kvh = warp_global - tok * num_kv_heads;
  const int32_t slot = slot_mapping[tok];
  if (slot < 0) {
    return;
  }

  const int64_t in_base = static_cast<int64_t>(warp_global) * 128LL;
  const int32_t block_idx = slot / block_size;
  const int32_t block_off = slot - block_idx * block_size;
  const int64_t slot_head_idx =
      (static_cast<int64_t>(block_idx) * block_size + block_off) *
          num_kv_heads +
      kvh;
  const int64_t byte_base = slot_head_idx * 64LL;

  // Step A: K L2-clip (rounded to FP16 to match FP8/INT8 contract) + TQ4-NC encode.
  {
    const float x0 = __half2float(k_in[in_base + lane + 0]);
    const float x1 = __half2float(k_in[in_base + lane + 32]);
    const float x2 = __half2float(k_in[in_base + lane + 64]);
    const float x3 = __half2float(k_in[in_base + lane + 96]);
    const float k_ss =
        warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float k_norm = (k_ss > 0.0f) ? sqrtf(k_ss) : 0.0f;
    const float k_cf =
        (qk_thr > 0.0f) ? fminf(qk_thr / (k_norm + eps), 1.0f) : 1.0f;
    const float k0 = __half2float(__float2half_rn(x0 * k_cf));
    const float k1 = __half2float(__float2half_rn(x1 * k_cf));
    const float k2 = __half2float(__float2half_rn(x2 * k_cf));
    const float k3 = __half2float(__float2half_rn(x3 * k_cf));
    onecat::sm70::tq4_d128::encode_tq4_d128_warp(
        k0, k1, k2, k3, static_cast<uint8_t*>(k_cache) + byte_base,
        k_scales + slot_head_idx);
  }

  // Step B: V param-free RMSNorm (rounded to FP16) + TQ4-NC encode.
  {
    const float x0 = __half2float(v_in[in_base + lane + 0]);
    const float x1 = __half2float(v_in[in_base + lane + 32]);
    const float x2 = __half2float(v_in[in_base + lane + 64]);
    const float x3 = __half2float(v_in[in_base + lane + 96]);
    float v_scale_norm = 1.0f;
    if (norm_v) {
      const float v_ss =
          warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
      v_scale_norm = rsqrtf(v_ss * (1.0f / 128.0f) + eps);
    }
    const float v0 = __half2float(__float2half_rn(x0 * v_scale_norm));
    const float v1 = __half2float(__float2half_rn(x1 * v_scale_norm));
    const float v2 = __half2float(__float2half_rn(x2 * v_scale_norm));
    const float v3 = __half2float(__float2half_rn(x3 * v_scale_norm));
    onecat::sm70::tq4_d128::encode_tq4_d128_warp(
        v0, v1, v2, v3, static_cast<uint8_t*>(v_cache) + byte_base,
        v_scales + slot_head_idx);
  }
}

// In-place 128-pt orthonormal FWHT on swizzled s_q[kBM][128] (4 warps, warp-uniform).
template <int32_t kBM>
__device__ __forceinline__ void tq4_fwht_swizzled_smem_rows(
    __half (&s_q)[kBM][128], int32_t warp, int32_t lane) {
  const int32_t c0 = lane + 0;
  const int32_t c1 = lane + 32;
  const int32_t c2 = lane + 64;
  const int32_t c3 = lane + 96;
#pragma unroll 1
  for (int32_t r = warp; r < kBM; r += 4) {
    const int32_t p0 = swizzle_c4(r, c0 >> 2) * 4 + (c0 & 3);
    const int32_t p1 = swizzle_c4(r, c1 >> 2) * 4 + (c1 & 3);
    const int32_t p2 = swizzle_c4(r, c2 >> 2) * 4 + (c2 & 3);
    const int32_t p3 = swizzle_c4(r, c3 >> 2) * 4 + (c3 & 3);
    float v0 = __half2float(s_q[r][p0]);
    float v1 = __half2float(s_q[r][p1]);
    float v2 = __half2float(s_q[r][p2]);
    float v3 = __half2float(s_q[r][p3]);
    onecat::sm70::tq4_d128::fwht128_warp_ortho(v0, v1, v2, v3);
    s_q[r][p0] = __float2half_rn(v0);
    s_q[r][p1] = __float2half_rn(v1);
    s_q[r][p2] = __float2half_rn(v2);
    s_q[r][p3] = __float2half_rn(v3);
  }
}

// In-place 128-pt orthonormal FWHT on unswizzled s_q[kBM][128] (4 warps, warp-uniform).
template <int32_t kBM>
__device__ __forceinline__ void tq4_fwht_linear_smem_rows(
    __half (&s_q)[kBM][128], int32_t warp, int32_t lane) {
#pragma unroll 1
  for (int32_t r = warp; r < kBM; r += 4) {
    float v0 = __half2float(s_q[r][lane + 0]);
    float v1 = __half2float(s_q[r][lane + 32]);
    float v2 = __half2float(s_q[r][lane + 64]);
    float v3 = __half2float(s_q[r][lane + 96]);
    onecat::sm70::tq4_d128::fwht128_warp_ortho(v0, v1, v2, v3);
    s_q[r][lane + 0] = __float2half_rn(v0);
    s_q[r][lane + 32] = __float2half_rn(v1);
    s_q[r][lane + 64] = __float2half_rn(v2);
    s_q[r][lane + 96] = __float2half_rn(v3);
  }
}
