// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Decode Context Parallelism (DCP) Virtual->Physical
// KV Slot Mapper & Numerically Exact Log-Sum-Exp (LSE) Cross-Shard Reduction Kernel.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0B.

#include "paged_attn_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

__host__ __device__ __forceinline__ int32_t pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

// ============================================================================
// 1. Virtual -> Physical DCP KV Slot Mapper
// ============================================================================

__global__ __launch_bounds__(256, 4) void dcp_map_slots_kernel(
    const int32_t* __restrict__ virtual_slots,
    int32_t* __restrict__ phys_slots, int32_t num_tokens, int32_t block_size,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t t = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= num_tokens) {
    return;
  }
  const int32_t vs = __ldg(virtual_slots + t);
  if (vs < 0) {
    phys_slots[t] = -1;
    return;
  }
  const int32_t vb = vs / block_size;
  const int32_t off = vs - vb * block_size;
  if (vb == virtual_dummy_block) {
    phys_slots[t] = phys_dummy_block * block_size + off;
  } else if ((vb & dcp_mask) == dcp_rank) {
    phys_slots[t] = (vb >> dcp_shift) * block_size + off;
  } else {
    phys_slots[t] = -1;
  }
}

// ============================================================================
// 2. Exact FP32 LSE Combine Across DCP Shards (2-Shard Fast Path + General N)
//    Optional Fused q_gate Sigmoid Epilogue; Vectorized uint4 (8 FP16/lane).
// ============================================================================

__device__ __forceinline__ uint32_t combine2_pair_u32(uint32_t a, uint32_t b,
                                                      float w0, float w1,
                                                      bool has_gate,
                                                      uint32_t gb) {
  const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&a));
  const float2 fb = __half22float2(*reinterpret_cast<const half2*>(&b));
  float x0 = fmaf(w0, fa.x, w1 * fb.x);
  float x1 = fmaf(w0, fa.y, w1 * fb.y);
  if (has_gate) {
    const float2 fg = __half22float2(*reinterpret_cast<const half2*>(&gb));
    x0 = __half2float(__float2half_rn(x0)) * paged_attn_sigmoid_f32(fg.x);
    x1 = __half2float(__float2half_rn(x1)) * paged_attn_sigmoid_f32(fg.y);
  }
  const half2 out = __floats2half2_rn(x0, x1);
  return *reinterpret_cast<const uint32_t*>(&out);
}

template <bool kHasGate>
__global__ __launch_bounds__(128, 4) void dcp_lse_combine2_vec8_kernel(
    const __half* __restrict__ out0, const float* __restrict__ lse0,
    const __half* __restrict__ out1, const float* __restrict__ lse1,
    const __half* __restrict__ q_gate, __half* __restrict__ output,
    int32_t total_rows, int32_t head_dim) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= total_rows) {
    return;
  }

  const float l0 = __ldg(lse0 + row);
  const float l1 = __ldg(lse1 + row);
  const float m = fmaxf(l0, l1);
  float w0 = 0.0f;
  float w1 = 0.0f;
  if (isfinite(m)) {
    const float e0 = isfinite(l0) ? expf(l0 - m) : 0.0f;
    const float e1 = isfinite(l1) ? expf(l1 - m) : 0.0f;
    const float inv = 1.0f / (e0 + e1);
    w0 = e0 * inv;
    w1 = e1 * inv;
  }

  const int32_t vec_d = head_dim >> 3;
  const int64_t row_off = static_cast<int64_t>(row) * vec_d;
  const uint4* p0 = reinterpret_cast<const uint4*>(out0) + row_off;
  const uint4* p1 = reinterpret_cast<const uint4*>(out1) + row_off;
  const uint4* pg =
      kHasGate ? (reinterpret_cast<const uint4*>(q_gate) + row_off) : nullptr;
  uint4* pd = reinterpret_cast<uint4*>(output) + row_off;

  for (int32_t i = lane; i < vec_d; i += 32) {
    const uint4 v0 = __ldg(p0 + i);
    const uint4 v1 = __ldg(p1 + i);
    const uint4 vg = kHasGate ? __ldg(pg + i) : make_uint4(0u, 0u, 0u, 0u);
    uint4 r;
    r.x = combine2_pair_u32(v0.x, v1.x, w0, w1, kHasGate, vg.x);
    r.y = combine2_pair_u32(v0.y, v1.y, w0, w1, kHasGate, vg.y);
    r.z = combine2_pair_u32(v0.z, v1.z, w0, w1, kHasGate, vg.z);
    r.w = combine2_pair_u32(v0.w, v1.w, w0, w1, kHasGate, vg.w);
    pd[i] = r;
  }
}

template <bool kHasGate>
__global__ __launch_bounds__(128, 4) void dcp_lse_combine_n_kernel(
    const uint8_t* __restrict__ out_base, const uint8_t* __restrict__ lse_base,
    const __half* __restrict__ q_gate, __half* __restrict__ output,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t total_rows,
    int32_t head_dim, int32_t num_shards) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (row >= total_rows) {
    return;
  }

  float m = -INFINITY;
  for (int32_t s = 0; s < num_shards; ++s) {
    const float ls = __ldg(
        reinterpret_cast<const float*>(lse_base + s * lse_stride_bytes) + row);
    m = fmaxf(m, ls);
  }
  const bool valid = isfinite(m);
  float denom = 0.0f;
  if (valid) {
    for (int32_t s = 0; s < num_shards; ++s) {
      const float ls = __ldg(
          reinterpret_cast<const float*>(lse_base + s * lse_stride_bytes) +
          row);
      if (isfinite(ls)) {
        denom += expf(ls - m);
      }
    }
  }
  const float inv_denom = (valid && denom > 0.0f) ? (1.0f / denom) : 0.0f;

  const int64_t row_off = static_cast<int64_t>(row) * head_dim;
  const __half* pg = kHasGate ? (q_gate + row_off) : nullptr;
  __half* pd = output + row_off;

  for (int32_t d = lane; d < head_dim; d += 32) {
    float acc = 0.0f;
    if (inv_denom > 0.0f) {
      for (int32_t s = 0; s < num_shards; ++s) {
        const float ls = __ldg(
            reinterpret_cast<const float*>(lse_base + s * lse_stride_bytes) +
            row);
        if (isfinite(ls)) {
          const float w = expf(ls - m) * inv_denom;
          const __half* ps =
              reinterpret_cast<const __half*>(out_base + s * out_stride_bytes) +
              row_off;
          acc = fmaf(w, __half2float(__ldg(ps + d)), acc);
        }
      }
    }
    if constexpr (kHasGate) {
      pd[d] = paged_attn_apply_gate_f32(acc, __ldg(pg + d));
    } else {
      pd[d] = __float2half_rn(acc);
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_dcp_map_slots(const OnecatDcpSlotMapDesc* desc,
                                       OnecatStream stream) {
  if (desc == nullptr || desc->virtual_slots == nullptr ||
      desc->phys_slots == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_map_slots: null descriptor or pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (desc->block_size <= 0 || desc->dcp_size < 2 ||
      (desc->dcp_size & (desc->dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= desc->dcp_size) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_map_slots: invalid block_size/dcp_size/dcp_rank");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_dcp_map_slots");
  }
  const int32_t mask = desc->dcp_size - 1;
  const int32_t shift = pow2_shift(desc->dcp_size);
  const dim3 grid(ceil_div(desc->num_tokens, 256));
  const dim3 block(256);
  dcp_map_slots_kernel<<<grid, block, 0,
                         onecat::detail::unwrap_stream(stream)>>>(
      desc->virtual_slots, desc->phys_slots, desc->num_tokens, desc->block_size,
      mask, shift, desc->dcp_rank, desc->virtual_dummy_block,
      desc->phys_dummy_block);
  return check_kernel_launch("onecat_attn_dcp_map_slots");
}

OnecatStatus onecat_attn_dcp_lse_combine(const OnecatDcpLseCombineDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr || desc->out_partials == nullptr ||
      desc->lse_partials == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_lse_combine: null descriptor or pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->num_q_heads <= 0) {
    return ONECAT_OK;
  }
  if (desc->head_dim <= 0 || desc->num_shards < 2) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_lse_combine: invalid head_dim or num_shards");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_dcp_lse_combine");
  }
  const int32_t total_rows = desc->num_tokens * desc->num_q_heads;
  const dim3 grid(ceil_div(total_rows, 4));
  const dim3 block(128);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_gate = (desc->q_gate != nullptr);
  const __half* gate_ptr = static_cast<const __half*>(desc->q_gate);
  __half* dst_ptr = static_cast<__half*>(desc->output);

  const int64_t default_out_stride =
      static_cast<int64_t>(total_rows) * desc->head_dim * sizeof(__half);
  const int64_t default_lse_stride =
      static_cast<int64_t>(total_rows) * sizeof(float);
  const int64_t out_stride =
      (desc->peer_stride_bytes > 0) ? desc->peer_stride_bytes
                                    : default_out_stride;
  const int64_t lse_stride =
      (desc->peer_stride_bytes > 0) ? desc->peer_stride_bytes
                                    : default_lse_stride;

  if (desc->num_shards == 2 && (desc->head_dim % 8) == 0) {
    const __half* o0 = static_cast<const __half*>(desc->out_partials);
    const float* l0 = desc->lse_partials;
    const __half* o1 =
        (desc->peer_out_base != nullptr)
            ? static_cast<const __half*>(desc->peer_out_base)
            : reinterpret_cast<const __half*>(
                  static_cast<const uint8_t*>(desc->out_partials) + out_stride);
    const float* l1 =
        (desc->peer_lse_base != nullptr)
            ? desc->peer_lse_base
            : reinterpret_cast<const float*>(
                  reinterpret_cast<const uint8_t*>(desc->lse_partials) +
                  lse_stride);
    if (has_gate) {
      dcp_lse_combine2_vec8_kernel<true><<<grid, block, 0, cu_stream>>>(
          o0, l0, o1, l1, gate_ptr, dst_ptr, total_rows, desc->head_dim);
    } else {
      dcp_lse_combine2_vec8_kernel<false><<<grid, block, 0, cu_stream>>>(
          o0, l0, o1, l1, nullptr, dst_ptr, total_rows, desc->head_dim);
    }
    return check_kernel_launch("onecat_attn_dcp_lse_combine(2-shard)");
  }

  if (desc->peer_out_base != nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_lse_combine: peer_out_base requires num_shards == 2 and head_dim % 8 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const uint8_t* ob = static_cast<const uint8_t*>(desc->out_partials);
  const uint8_t* lb = reinterpret_cast<const uint8_t*>(desc->lse_partials);
  if (has_gate) {
    dcp_lse_combine_n_kernel<true><<<grid, block, 0, cu_stream>>>(
        ob, lb, gate_ptr, dst_ptr, out_stride, lse_stride, total_rows,
        desc->head_dim, desc->num_shards);
  } else {
    dcp_lse_combine_n_kernel<false><<<grid, block, 0, cu_stream>>>(
        ob, lb, nullptr, dst_ptr, out_stride, lse_stride, total_rows,
        desc->head_dim, desc->num_shards);
  }
  return check_kernel_launch("onecat_attn_dcp_lse_combine(N-shard)");
}

}  // extern "C"
