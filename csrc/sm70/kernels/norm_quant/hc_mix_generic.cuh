// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic runtime-dimension fallback kernels for HyperConnection
// combine / RMSNorm / down-SiLU-inj / up-mix (SM70, lmem == 0).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "hc_common.cuh"

namespace onecat::sm70::hc_detail {

template <bool kPerBranchWeight>
__global__ __launch_bounds__(256, 4) void hc_combine_rms_norm_generic_kernel(
    const __half* __restrict__ x_residual, const __half* __restrict__ block_out,
    const __half* __restrict__ inj_logits, const __half* __restrict__ norm_w,
    __half* __restrict__ out_hyper, __half* __restrict__ out_normed,
    int32_t total_streams, int32_t hc_count, int32_t hidden_size, float eps) {
  __shared__ float s_reduce[8];

  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= total_streams) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t branch = stream_idx - tok * hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  const int64_t row_off = static_cast<int64_t>(stream_idx) * hidden_size;
  const int64_t blk_off = static_cast<int64_t>(tok) * hidden_size;
  const int64_t w_off =
      kPerBranchWeight ? (static_cast<int64_t>(branch) * hidden_size) : 0;

  const float w_inj =
      2.0f * fast_sigmoid_f32(__half2float(__ldg(inj_logits + stream_idx)) *
                              inv_hc);

  float ss = 0.0f;
  for (int32_t d = tid; d < hidden_size; d += 256) {
    const float rv = __half2float(__ldg(x_residual + row_off + d));
    const float bv = __half2float(__ldg(block_out + blk_off + d));
    const __half h = __float2half_rn(clamp_fp16_f32(fmaf(bv, w_inj, rv)));
    out_hyper[row_off + d] = h;
    const float hf = __half2float(h);
    ss = fmaf(hf, hf, ss);
  }

  const float total_ss = block_reduce_sum_256(ss, s_reduce);
  const float inv_rms =
      rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);

  for (int32_t d = tid; d < hidden_size; d += 256) {
    const float hf = __half2float(out_hyper[row_off + d]);
    const float wf = __half2float(__ldg(norm_w + w_off + d));
    out_normed[row_off + d] = __float2half_rn(hf * inv_rms * (1.0f + wf));
  }
}

template <bool kPerBranchWeight, bool kHasNextInj>
__global__
__launch_bounds__(256, 4) void hc_combine_rms_norm_inj_generic_kernel(
    const __half* __restrict__ x_residual, const __half* __restrict__ block_out,
    const __half* __restrict__ cur_inj_logits,
    const __half* __restrict__ norm_w, const __half* __restrict__ next_w_inj,
    __half* __restrict__ out_hyper, __half* __restrict__ out_normed,
    __half* __restrict__ out_next_inj, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size, float eps) {
  __shared__ float s_reduce[8];
  __shared__ float s_old_inj[32];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int64_t inj_base = static_cast<int64_t>(tok) * hc_count;
  const int64_t blk_off = static_cast<int64_t>(tok) * hidden_size;
  const int64_t total_cols = static_cast<int64_t>(hc_count) * hidden_size;

  // Snapshot old injection logits for hc_count <= 32 so out_next_inj may alias.
  if (tid < hc_count && tid < 32) {
    s_old_inj[tid] =
        2.0f * fast_sigmoid_f32(
                   __half2float(__ldg(cur_inj_logits + inj_base + tid)) *
                   inv_hc);
  }
  __syncthreads();

  for (int32_t br = 0; br < hc_count; ++br) {
    const float w_inj =
        (br < 32)
            ? s_old_inj[br]
            : (2.0f * fast_sigmoid_f32(
                          __half2float(__ldg(cur_inj_logits + inj_base + br)) *
                          inv_hc));
    const int64_t row_off =
        (static_cast<int64_t>(tok) * hc_count + br) * hidden_size;
    const int64_t w_off =
        kPerBranchWeight ? (static_cast<int64_t>(br) * hidden_size) : 0;

    float ss = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float rv = __half2float(__ldg(x_residual + row_off + d));
      const float bv = __half2float(__ldg(block_out + blk_off + d));
      const __half h = __float2half_rn(clamp_fp16_f32(fmaf(bv, w_inj, rv)));
      out_hyper[row_off + d] = h;
      const float hf = __half2float(h);
      ss = fmaf(hf, hf, ss);
    }
    const float total_ss = block_reduce_sum_256(ss, s_reduce);
    const float inv_rms =
        rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);

    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float hf = __half2float(out_hyper[row_off + d]);
      const float wf = __half2float(__ldg(norm_w + w_off + d));
      out_normed[row_off + d] = __float2half_rn(hf * inv_rms * (1.0f + wf));
    }
  }

  if constexpr (kHasNextInj) {
    __syncthreads();
    const __half* normed_tok = out_normed + static_cast<int64_t>(tok) * total_cols;
    for (int32_t r_idx = 0; r_idx < hc_count; ++r_idx) {
      const __half* wi_row = next_w_inj + static_cast<int64_t>(r_idx) * total_cols;
      float dot = 0.0f;
      for (int64_t c = tid; c < total_cols; c += 256) {
        dot = fmaf(__half2float(normed_tok[c]), __half2float(__ldg(wi_row + c)),
                   dot);
      }
      const float tot = block_reduce_sum_256(dot, s_reduce);
      if (tid == 0) {
        out_next_inj[inj_base + r_idx] = __float2half_rn(tot);
      }
    }
  }
}

template <bool kPerBranchWeight>
__global__ __launch_bounds__(256, 4) void hc_rms_norm_inj_generic_kernel(
    const __half* __restrict__ x, const __half* __restrict__ norm_w,
    const __half* __restrict__ w_inj, __half* __restrict__ out_normed,
    __half* __restrict__ out_inj, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size, float eps) {
  __shared__ float s_reduce[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total_cols = static_cast<int64_t>(hc_count) * hidden_size;

  for (int32_t br = 0; br < hc_count; ++br) {
    const int64_t row_off =
        (static_cast<int64_t>(tok) * hc_count + br) * hidden_size;
    const int64_t w_off =
        kPerBranchWeight ? (static_cast<int64_t>(br) * hidden_size) : 0;

    float ss = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float xv = __half2float(__ldg(x + row_off + d));
      ss = fmaf(xv, xv, ss);
    }
    const float total_ss = block_reduce_sum_256(ss, s_reduce);
    const float inv_rms =
        rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);

    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float xv = __half2float(__ldg(x + row_off + d));
      const float wf = __half2float(__ldg(norm_w + w_off + d));
      out_normed[row_off + d] = __float2half_rn(xv * inv_rms * (1.0f + wf));
    }
  }
  __syncthreads();

  const __half* normed_tok = out_normed + static_cast<int64_t>(tok) * total_cols;
  const int64_t inj_base = static_cast<int64_t>(tok) * hc_count;
  for (int32_t r_idx = 0; r_idx < hc_count; ++r_idx) {
    const __half* wi_row = w_inj + static_cast<int64_t>(r_idx) * total_cols;
    float dot = 0.0f;
    for (int64_t c = tid; c < total_cols; c += 256) {
      dot = fmaf(__half2float(normed_tok[c]), __half2float(__ldg(wi_row + c)),
                 dot);
    }
    const float tot = block_reduce_sum_256(dot, s_reduce);
    if (tid == 0) {
      out_inj[inj_base + r_idx] = __float2half_rn(tot);
    }
  }
}

__global__ __launch_bounds__(256, 4) void hc_down_silu_inj_generic_kernel(
    const __half* __restrict__ x_normed, const __half* __restrict__ w_down,
    const __half* __restrict__ w_inj, __half* __restrict__ out_lora,
    __half* __restrict__ out_inj, int32_t num_tokens, int32_t total_cols,
    int32_t lora_dim, int32_t hc_count) {
  __shared__ float s_reduce[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t out_row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const __half* x_row = x_normed + static_cast<int64_t>(tok) * total_cols;
  const bool is_inj = (out_row >= lora_dim);
  if (is_inj) {
    const int32_t inj_idx = out_row - lora_dim;
    if (inj_idx >= hc_count || w_inj == nullptr || out_inj == nullptr) return;
    const __half* w_row = w_inj + static_cast<int64_t>(inj_idx) * total_cols;
    float acc = 0.0f;
    for (int32_t c = tid; c < total_cols; c += 256) {
      acc = fmaf(__half2float(__ldg(x_row + c)), __half2float(__ldg(w_row + c)),
                 acc);
    }
    const float tot = block_reduce_sum_256(acc, s_reduce);
    if (tid == 0) {
      out_inj[static_cast<int64_t>(tok) * hc_count + inj_idx] =
          __float2half_rn(tot);
    }
  } else {
    const __half* w_row = w_down + static_cast<int64_t>(out_row) * total_cols;
    float acc = 0.0f;
    for (int32_t c = tid; c < total_cols; c += 256) {
      acc = fmaf(__half2float(__ldg(x_row + c)), __half2float(__ldg(w_row + c)),
                 acc);
    }
    const float tot = block_reduce_sum_256(acc, s_reduce);
    if (tid == 0) {
      const float scaled = __half2float(__float2half_rn(tot)) *
                           (1.0f / static_cast<float>(hc_count));
      out_lora[static_cast<int64_t>(tok) * lora_dim + out_row] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

__global__ __launch_bounds__(256, 4) void hc_up_mix_generic_kernel(
    const __half* __restrict__ lora, const __half* __restrict__ w_up,
    const __half* __restrict__ x_normed, __half* __restrict__ out_hidden,
    int32_t num_tokens, int32_t hidden_size, int32_t lora_dim,
    int32_t hc_count) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t col = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (col >= hidden_size || tok >= num_tokens) return;

  const __half* lora_row = lora + static_cast<int64_t>(tok) * lora_dim;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  float sum = 0.0f;
  for (int32_t br = 0; br < hc_count; ++br) {
    const __half* w_row =
        w_up + (static_cast<int64_t>(br) * hidden_size + col) * lora_dim;
    float gate_acc = 0.0f;
    for (int32_t k = 0; k < lora_dim; ++k) {
      gate_acc = fmaf(__half2float(__ldg(lora_row + k)),
                      __half2float(__ldg(w_row + k)), gate_acc);
    }
    const float g = fast_sigmoid_f32(__half2float(__float2half_rn(gate_acc)));
    const float xv = __half2float(
        __ldg(x_normed + (static_cast<int64_t>(tok) * hc_count + br) *
                             hidden_size +
              col));
    sum = fmaf(g, xv, sum);
  }
  out_hidden[static_cast<int64_t>(tok) * hidden_size + col] =
      __float2half_rn(sum * inv_hc);
}

}  // namespace onecat::sm70::hc_detail
