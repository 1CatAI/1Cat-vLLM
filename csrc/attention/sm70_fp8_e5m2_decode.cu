// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native SM70 (Volta) 2-stage FlashDecoding kernel for fp8_e5m2 KV cache.
// Exploits the exact IEEE/OCP bit layout identity between fp8_e5m2 (1s/5e/2m,
// bias 15) and IEEE fp16 (1s/5e/10m, bias 15): for all 256 byte values
// (normal, subnormal, +/-0, +/-Inf, NaN), fp16(b) == (uint16_t(b) << 8).
//
// Unpacking 4 packed fp8_e5m2 bytes in uint32_t w takes two __byte_perm ops:
//   lo_h2 = __byte_perm(w, 0, 0x1404) -> half2(fp16(b0), fp16(b1))
//   hi_h2 = __byte_perm(w, 0, 0x3424) -> half2(fp16(b2), fp16(b3))

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/all.h>
#include <torch/library.h>
#include <optional>

namespace {

__device__ __forceinline__ float2 unpack_e5m2_lo(uint32_t w) {
  uint32_t h2_bits = __byte_perm(w, 0u, 0x1404u);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

__device__ __forceinline__ float2 unpack_e5m2_hi(uint32_t w) {
  uint32_t h2_bits = __byte_perm(w, 0u, 0x3424u);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

template <int HEAD_DIM>
__global__ void sm70_fp8_e5m2_decode_stage1_kernel(
    const void* __restrict__ q_raw,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const float* __restrict__ q_scale_ptr,
    const float* __restrict__ k_scale_ptr,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t bt_stride,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int sliding_window,
    int q_is_fp8,
    float scale,
    float softcap) {
  constexpr int ELEMS_PER_THREAD = HEAD_DIM / 32;
  constexpr int WORDS_PER_THREAD = ELEMS_PER_THREAD / 4;

  const int seq_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int split_idx = blockIdx.z;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int gqa_ratio = num_q_heads / num_kv_heads;
  if (warp >= gqa_ratio) return;
  const int q_head = kv_head * gqa_ratio + warp;

  const int seq_len = seq_lens[seq_idx];
  const int win_lo = (sliding_window > 0 && seq_len > sliding_window)
                         ? (seq_len - sliding_window)
                         : 0;
  const int eff_len = seq_len - win_lo;
  const int tokens_per_split = (eff_len + num_splits - 1) / num_splits;
  const int t_start = win_lo + split_idx * tokens_per_split;
  const int t_end = min(seq_len, t_start + tokens_per_split);

  const int64_t stat_idx =
      (static_cast<int64_t>(seq_idx) * num_q_heads + q_head) * num_splits +
      split_idx;
  if (t_start >= t_end) {
    if (lane == 0) {
      part_max[stat_idx] = -INFINITY;
      part_sum[stat_idx] = 0.0f;
    }
    return;
  }

  const float q_scale = (q_scale_ptr != nullptr) ? (*q_scale_ptr) : 1.0f;
  const float k_scale = (k_scale_ptr != nullptr) ? (*k_scale_ptr) : 1.0f;
  const float eff_scale = scale * q_scale * k_scale;

  float q_reg[ELEMS_PER_THREAD];
  if (q_is_fp8) {
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_raw) +
                        seq_idx * q_s0 + q_head * q_s1 +
                        lane * ELEMS_PER_THREAD;
#pragma unroll
    for (int w = 0; w < WORDS_PER_THREAD; ++w) {
      uint32_t qw = *reinterpret_cast<const uint32_t*>(qp + w * 4);
      float2 lo = unpack_e5m2_lo(qw);
      float2 hi = unpack_e5m2_hi(qw);
      q_reg[w * 4 + 0] = lo.x * eff_scale;
      q_reg[w * 4 + 1] = lo.y * eff_scale;
      q_reg[w * 4 + 2] = hi.x * eff_scale;
      q_reg[w * 4 + 3] = hi.y * eff_scale;
    }
  } else {
    const __half* qp = reinterpret_cast<const __half*>(q_raw) +
                       seq_idx * q_s0 + q_head * q_s1 +
                       lane * ELEMS_PER_THREAD;
#pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
      q_reg[i] = __half2float(qp[i]) * eff_scale;
    }
  }

  float acc[ELEMS_PER_THREAD];
#pragma unroll
  for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
    acc[i] = 0.0f;
  }
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const int32_t* bt_row = block_table + seq_idx * bt_stride;
  const int64_t k_head_off = kv_head * k_s2 + lane * ELEMS_PER_THREAD;
  const int64_t v_head_off = kv_head * v_s2 + lane * ELEMS_PER_THREAD;

  const bool use_softcap = (softcap > 0.0f);
  const float inv_softcap = use_softcap ? (1.0f / softcap) : 0.0f;

  for (int t = t_start; t < t_end; ++t) {
    const int blk_pos = t / block_size;
    const int blk_off = t - blk_pos * block_size;
    const int64_t phys_blk = static_cast<int64_t>(bt_row[blk_pos]);

    const uint8_t* k_ptr =
        k_cache + phys_blk * k_s0 + blk_off * k_s1 + k_head_off;
    uint32_t kw[WORDS_PER_THREAD];
    if constexpr (WORDS_PER_THREAD == 4) {
      uint4 v4 = *reinterpret_cast<const uint4*>(k_ptr);
      kw[0] = v4.x;
      kw[1] = v4.y;
      kw[2] = v4.z;
      kw[3] = v4.w;
    } else if constexpr (WORDS_PER_THREAD == 2) {
      uint2 v2 = *reinterpret_cast<const uint2*>(k_ptr);
      kw[0] = v2.x;
      kw[1] = v2.y;
    } else {
      kw[0] = *reinterpret_cast<const uint32_t*>(k_ptr);
    }

    float dot = 0.0f;
#pragma unroll
    for (int w = 0; w < WORDS_PER_THREAD; ++w) {
      float2 lo = unpack_e5m2_lo(kw[w]);
      float2 hi = unpack_e5m2_hi(kw[w]);
      dot = fmaf(q_reg[w * 4 + 0], lo.x, dot);
      dot = fmaf(q_reg[w * 4 + 1], lo.y, dot);
      dot = fmaf(q_reg[w * 4 + 2], hi.x, dot);
      dot = fmaf(q_reg[w * 4 + 3], hi.y, dot);
    }
    dot = warp_sum(dot);
    if (use_softcap) {
      dot = tanhf(dot * inv_softcap) * softcap;
    }

    const float new_m = fmaxf(m_val, dot);
    const float alpha = __expf(m_val - new_m);
    const float p = __expf(dot - new_m);
    l_val = l_val * alpha + p;
    m_val = new_m;

    const uint8_t* v_ptr =
        v_cache + phys_blk * v_s0 + blk_off * v_s1 + v_head_off;
    uint32_t vw[WORDS_PER_THREAD];
    if constexpr (WORDS_PER_THREAD == 4) {
      uint4 v4 = *reinterpret_cast<const uint4*>(v_ptr);
      vw[0] = v4.x;
      vw[1] = v4.y;
      vw[2] = v4.z;
      vw[3] = v4.w;
    } else if constexpr (WORDS_PER_THREAD == 2) {
      uint2 v2 = *reinterpret_cast<const uint2*>(v_ptr);
      vw[0] = v2.x;
      vw[1] = v2.y;
    } else {
      vw[0] = *reinterpret_cast<const uint32_t*>(v_ptr);
    }

#pragma unroll
    for (int w = 0; w < WORDS_PER_THREAD; ++w) {
      float2 lo = unpack_e5m2_lo(vw[w]);
      float2 hi = unpack_e5m2_hi(vw[w]);
      acc[w * 4 + 0] = fmaf(p, lo.x, acc[w * 4 + 0] * alpha);
      acc[w * 4 + 1] = fmaf(p, lo.y, acc[w * 4 + 1] * alpha);
      acc[w * 4 + 2] = fmaf(p, hi.x, acc[w * 4 + 2] * alpha);
      acc[w * 4 + 3] = fmaf(p, hi.y, acc[w * 4 + 3] * alpha);
    }
  }

  if (lane == 0) {
    part_max[stat_idx] = m_val;
    part_sum[stat_idx] = l_val;
  }
  float* out_dst = part_out + stat_idx * HEAD_DIM + lane * ELEMS_PER_THREAD;
#pragma unroll
  for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
    out_dst[i] = acc[i];
  }
}

template <int HEAD_DIM>
__global__ void sm70_fp8_e5m2_decode_stage2_kernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const float* __restrict__ v_scale_ptr,
    __half* __restrict__ out,
    int64_t o_s0, int64_t o_s1,
    int num_q_heads,
    int num_splits) {
  const int seq_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t base_stat =
      (static_cast<int64_t>(seq_idx) * num_q_heads + q_head) * num_splits;

  __shared__ float s_weight[128];
  __shared__ float s_inv_sum;

  if (tid == 0) {
    float g_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
      float m = part_max[base_stat + s];
      if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      float m = part_max[base_stat + s];
      float l = part_sum[base_stat + s];
      float w = (l > 0.0f && isfinite(m)) ? __expf(m - g_max) : 0.0f;
      s_weight[s] = w;
      g_sum += l * w;
    }
    float v_scale = (v_scale_ptr != nullptr) ? (*v_scale_ptr) : 1.0f;
    s_inv_sum = (g_sum > 0.0f) ? (v_scale / g_sum) : 0.0f;
  }
  __syncthreads();

  const float inv_sum = s_inv_sum;
  const float* po_base = part_out + base_stat * HEAD_DIM;
  __half* out_row = out + seq_idx * o_s0 + q_head * o_s1;

  for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
    float sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      float w = s_weight[s];
      if (w != 0.0f) {
        sum = fmaf(po_base[static_cast<int64_t>(s) * HEAD_DIM + d], w, sum);
      }
    }
    out_row[d] = __float2half(sum * inv_sum);
  }
}

void sm70_fp8_e5m2_decode(
    torch::Tensor& out,
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& q_scale,
    const std::optional<torch::Tensor>& k_scale,
    const std::optional<torch::Tensor>& v_scale,
    torch::Tensor& part_out,
    torch::Tensor& part_max,
    torch::Tensor& part_sum,
    int64_t sliding_window,
    double scale,
    double softcap) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int num_seqs = static_cast<int>(seq_lens.size(0));
  const int block_size = static_cast<int>(k_cache.size(1));
  const int num_q_heads = static_cast<int>(q.size(1));
  const int num_kv_heads = static_cast<int>(k_cache.size(2));
  const int head_dim = static_cast<int>(q.size(2));
  const int num_splits = static_cast<int>(part_max.size(2));
  const int gqa_ratio = num_q_heads / num_kv_heads;
  const int q_is_fp8 = (q.scalar_type() == at::kFloat8_e5m2) ? 1 : 0;

  TORCH_CHECK(head_dim == 128 || head_dim == 256 || head_dim == 512,
              "sm70_fp8_e5m2_decode supports head_dim in {128, 256, 512}");
  TORCH_CHECK(num_splits >= 1 && num_splits <= 128,
              "sm70_fp8_e5m2_decode requires 1 <= num_splits <= 128");
  TORCH_CHECK(gqa_ratio >= 1 && gqa_ratio <= 32,
              "sm70_fp8_e5m2_decode requires 1 <= gqa_ratio <= 32");

  const float* qs_ptr =
      (q_is_fp8 && q_scale.has_value()) ? q_scale->data_ptr<float>() : nullptr;
  const float* ks_ptr =
      k_scale.has_value() ? k_scale->data_ptr<float>() : nullptr;
  const float* vs_ptr =
      v_scale.has_value() ? v_scale->data_ptr<float>() : nullptr;

  dim3 grid1(num_seqs, num_kv_heads, num_splits);
  dim3 block1(gqa_ratio * 32);
  dim3 grid2(num_seqs, num_q_heads);
  dim3 block2(head_dim <= 256 ? head_dim : 256);

#define LAUNCH_SM70_FP8_DECODE(HD)                                           \
  sm70_fp8_e5m2_decode_stage1_kernel<HD><<<grid1, block1, 0, stream>>>(      \
      q.data_ptr(), reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),    \
      reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),                  \
      block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),         \
      qs_ptr, ks_ptr, part_out.data_ptr<float>(), part_max.data_ptr<float>(),\
      part_sum.data_ptr<float>(), q.stride(0), q.stride(1),                  \
      k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),               \
      v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),               \
      block_table.stride(0), block_size, num_q_heads, num_kv_heads,          \
      num_splits, static_cast<int>(sliding_window), q_is_fp8,                \
      static_cast<float>(scale), static_cast<float>(softcap));               \
  sm70_fp8_e5m2_decode_stage2_kernel<HD><<<grid2, block2, 0, stream>>>(      \
      part_out.data_ptr<float>(), part_max.data_ptr<float>(),                \
      part_sum.data_ptr<float>(), vs_ptr,                                    \
      reinterpret_cast<__half*>(out.data_ptr()), out.stride(0),              \
      out.stride(1), num_q_heads, num_splits);

  if (head_dim == 512) {
    LAUNCH_SM70_FP8_DECODE(512);
  } else if (head_dim == 256) {
    LAUNCH_SM70_FP8_DECODE(256);
  } else {
    LAUNCH_SM70_FP8_DECODE(128);
  }
#undef LAUNCH_SM70_FP8_DECODE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_fp8_e5m2_decode(Tensor(a!) out, Tensor q, Tensor k_cache, "
      "Tensor v_cache, Tensor block_table, Tensor seq_lens, "
      "Tensor? q_scale, Tensor? k_scale, Tensor? v_scale, "
      "Tensor(b!) part_out, Tensor(c!) part_max, Tensor(d!) part_sum, "
      "int sliding_window, float scale, float softcap) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_fp8_e5m2_decode", &sm70_fp8_e5m2_decode);
}
