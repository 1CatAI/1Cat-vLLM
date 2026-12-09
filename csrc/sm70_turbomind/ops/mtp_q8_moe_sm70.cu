// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>

#include "gguf_q8_1.cuh"

namespace {

using vllm::sm70_gguf::Q8_1;

constexpr int kBlockSize = 32;
constexpr int kQ80Bytes = 34;
constexpr int kMaxTopK = 16;

__device__ __forceinline__ uint32_t load_u32_2(const uint8_t* p) {
  return uint32_t(*reinterpret_cast<const uint16_t*>(p)) |
         (uint32_t(*reinterpret_cast<const uint16_t*>(p + 2)) << 16);
}

__global__ __launch_bounds__(256) void mtp_quantize_q8_1_kernel(
    Q8_1* __restrict__ out, const half* __restrict__ x, int hidden_groups) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = blockIdx.x * 8 + warp;
  if (group >= hidden_groups) return;
  const int token = blockIdx.y;
  const float val = __half2float(
      x[(static_cast<size_t>(token) * hidden_groups + group) * kBlockSize +
        lane]);
  vllm::sm70_gguf::quantize_q8_1_warp(
      out + static_cast<size_t>(token) * hidden_groups + group, val);
}

template <int Warps, int MinBlocks = 0>
__global__
__launch_bounds__(Warps * 32, MinBlocks) void mtp_q8_0_w13_swiglu_q8_1_kernel(
    Q8_1* __restrict__ inter_out, const Q8_1* __restrict__ x_q8,
    const uint8_t* __restrict__ w13, const int32_t* __restrict__ topk_ids,
    int num_experts, int inter, int hidden_groups, int top_k) {
  static_assert(Warps == 8 || Warps == 16);
  constexpr int kThreads = Warps * 32;
  constexpr int kRowsPerWarp = 32 / Warps;
  constexpr int kLanesPerRow = 32 / kRowsPerWarp;
  constexpr int kGroupStride = kLanesPerRow / 8;

  extern __shared__ Q8_1 smem_x[];
  __shared__ half smem_act[32];

  const int route = blockIdx.y;
  const int inter_groups = inter / kBlockSize;
  const int expert = topk_ids[route];
  if (expert < 0 || expert >= num_experts) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(
        inter_out + static_cast<size_t>(route) * inter_groups + blockIdx.x);
    if (threadIdx.x < 9) dst[threadIdx.x] = 0;
    return;
  }

  const int token = route / top_k;
  const uint32_t* src_x = reinterpret_cast<const uint32_t*>(
      x_q8 + static_cast<size_t>(token) * hidden_groups);
  uint32_t* dst_x = reinterpret_cast<uint32_t*>(smem_x);
  for (int i = threadIdx.x; i < hidden_groups * 9; i += kThreads) {
    dst_x[i] = src_x[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_warp = lane / kLanesPerRow;
  const int lane_in_row = lane % kLanesPerRow;
  const int grp_off = lane_in_row >> 3;
  const int sub = lane_in_row & 7;
  const int local_row = warp * kRowsPerWarp + row_in_warp;
  const int row = blockIdx.x * 32 + local_row;

  const size_t row_bytes = static_cast<size_t>(hidden_groups) * kQ80Bytes;
  const uint8_t* expert_base =
      w13 + static_cast<size_t>(expert) * (2 * inter) * row_bytes;
  const uint8_t* g_row = expert_base + static_cast<size_t>(row) * row_bytes;
  const uint8_t* u_row =
      expert_base + static_cast<size_t>(inter + row) * row_bytes;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
#pragma unroll 4
  for (int group = grp_off; group < hidden_groups; group += kGroupStride) {
    const uint8_t* bg = g_row + group * kQ80Bytes;
    const uint8_t* bu = u_row + group * kQ80Bytes;
    const float dg = __half2float(*reinterpret_cast<const half*>(bg));
    const float du = __half2float(*reinterpret_cast<const half*>(bu));
    const int wg = static_cast<int>(load_u32_2(bg + 2 + sub * 4));
    const int wu = static_cast<int>(load_u32_2(bu + 2 + sub * 4));
    const Q8_1& xq = smem_x[group];
    const float dx = __low2float(xq.ds);
    const int xw = reinterpret_cast<const int*>(xq.qs)[sub];
    acc_g += (dg * dx) * static_cast<float>(__dp4a(wg, xw, 0));
    acc_u += (du * dx) * static_cast<float>(__dp4a(wu, xw, 0));
  }

#pragma unroll
  for (int offset = kLanesPerRow / 2; offset > 0; offset >>= 1) {
    acc_g += __shfl_down_sync(0xffffffff, acc_g, offset, kLanesPerRow);
    acc_u += __shfl_down_sync(0xffffffff, acc_u, offset, kLanesPerRow);
  }

  if (lane_in_row == 0) {
    const float silu_f = acc_g / (1.0f + expf(-acc_g));
    const float act_f = fminf(fmaxf(silu_f * acc_u, -65504.0f), 65504.0f);
    smem_act[local_row] = __float2half_rn(act_f);
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    vllm::sm70_gguf::quantize_q8_1_warp(
        inter_out + static_cast<size_t>(route) * inter_groups + blockIdx.x,
        __half2float(smem_act[threadIdx.x]));
  }
}

__device__ int32_t g_mtp_q8_off[257];
__device__ int32_t g_mtp_q8_perm[1024];

__global__ __launch_bounds__(256) void mtp_q8_plan_experts_kernel(
    Q8_1* __restrict__ inter_out, const int32_t* __restrict__ topk_ids,
    int routes, int num_experts, int inter_groups) {
  __shared__ int32_t cnt[256];
  __shared__ int32_t pos[256];
  __shared__ int32_t w_sum[8];
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  cnt[t] = 0;
  __syncthreads();

  for (int r = t; r < routes; r += 256) {
    const int e = topk_ids[r];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&cnt[e], 1);
    } else {
      uint32_t* dst = reinterpret_cast<uint32_t*>(
          inter_out + static_cast<size_t>(r) * inter_groups);
      for (int i = 0; i < inter_groups * 9; ++i) dst[i] = 0;
    }
  }
  __syncthreads();

  int val = cnt[t];
  int incl = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += n;
  }
  if (lane == 31) w_sum[warp] = incl;
  __syncthreads();

  if (warp == 0) {
    int ws = lane < 8 ? w_sum[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane < 8) w_sum[lane] = ws - w_sum[lane];
  }
  __syncthreads();

  const int excl = w_sum[warp] + (incl - val);
  pos[t] = excl;
  g_mtp_q8_off[t] = excl;
  if (t == 255) g_mtp_q8_off[256] = excl + val;
  __syncthreads();

  for (int r = t; r < routes; r += 256) {
    const int e = topk_ids[r];
    if (e >= 0 && e < num_experts) {
      const int slot = atomicAdd(&pos[e], 1);
      g_mtp_q8_perm[slot] = r;
    }
  }
}

// Grouped-expert W13+SwiGLU+Q8_1 kernel for large MTP verification batches
// (e.g. step-0 M=30..40, routes=240..320): 1 warp per output row (32 lanes
// read 4 contiguous Q8_0 blocks = 136B in parallel) and loads each active
// expert's Q8_0 weights ONCE across up to 4 routed tokens per tile.
__global__
__launch_bounds__(256, 4) void mtp_q8_0_w13_grouped_swiglu_q8_1_kernel(
    Q8_1* __restrict__ inter_out, const Q8_1* __restrict__ x_q8,
    const uint8_t* __restrict__ w13, int inter, int hidden_groups, int top_k) {
  constexpr int kMaxTile = 4;
  const int expert = blockIdx.y;
  const int start = g_mtp_q8_off[expert];
  const int end = g_mtp_q8_off[expert + 1];
  const int count = end - start;
  if (count <= 0) return;

  __shared__ Q8_1 smem_x[kMaxTile][64];
  __shared__ int32_t smem_route[kMaxTile];
  __shared__ half smem_act[kMaxTile][32];

  const int inter_groups = inter / kBlockSize;
  const int warp = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;
  const int g_off = lane >> 3;  // 0..3 (4 Q8_0 blocks per step)
  const int sub = lane & 7;     // 0..7

  const size_t row_bytes = static_cast<size_t>(hidden_groups) * kQ80Bytes;
  const uint8_t* expert_base =
      w13 + static_cast<size_t>(expert) * (2 * inter) * row_bytes;

  for (int base = 0; base < count; base += kMaxTile) {
    const int bt = min(kMaxTile, count - base);
    if (threadIdx.x < bt) {
      smem_route[threadIdx.x] = g_mtp_q8_perm[start + base + threadIdx.x];
    }
    __syncthreads();

    const int words_per_tok = hidden_groups * 9;
    const int total_words = bt * words_per_tok;
    for (int i = threadIdx.x; i < total_words; i += 256) {
      const int b = i / words_per_tok;
      const int wi = i - b * words_per_tok;
      const int token = smem_route[b] / top_k;
      const uint32_t* src_x = reinterpret_cast<const uint32_t*>(
          x_q8 + static_cast<size_t>(token) * hidden_groups);
      reinterpret_cast<uint32_t*>(smem_x[b])[wi] = __ldg(src_x + wi);
    }
    __syncthreads();

#pragma unroll
    for (int r_iter = 0; r_iter < 4; ++r_iter) {
      const int local_row = r_iter * 8 + warp;
      const int row = blockIdx.x * 32 + local_row;
      const uint8_t* g_row = expert_base + static_cast<size_t>(row) * row_bytes;
      const uint8_t* u_row =
          expert_base + static_cast<size_t>(inter + row) * row_bytes;
      float acc_g[kMaxTile] = {};
      float acc_u[kMaxTile] = {};
#pragma unroll 4
      for (int group = g_off; group < hidden_groups; group += 4) {
        const uint8_t* bg = g_row + group * kQ80Bytes;
        const uint8_t* bu = u_row + group * kQ80Bytes;
        const float dg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const float du = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint16_t glo =
            __ldg(reinterpret_cast<const uint16_t*>(bg + 2 + sub * 4));
        const uint16_t ghi =
            __ldg(reinterpret_cast<const uint16_t*>(bg + 4 + sub * 4));
        const int wg = static_cast<int>(uint32_t(glo) | (uint32_t(ghi) << 16));
        const uint16_t ulo =
            __ldg(reinterpret_cast<const uint16_t*>(bu + 2 + sub * 4));
        const uint16_t uhi =
            __ldg(reinterpret_cast<const uint16_t*>(bu + 4 + sub * 4));
        const int wu = static_cast<int>(uint32_t(ulo) | (uint32_t(uhi) << 16));
#pragma unroll
        for (int b = 0; b < kMaxTile; ++b) {
          if (b < bt) {
            const Q8_1& xq = smem_x[b][group];
            const float dx = __low2float(xq.ds);
            const int xw = reinterpret_cast<const int*>(xq.qs)[sub];
            acc_g[b] += (dg * dx) * static_cast<float>(__dp4a(wg, xw, 0));
            acc_u[b] += (du * dx) * static_cast<float>(__dp4a(wu, xw, 0));
          }
        }
      }
#pragma unroll
      for (int b = 0; b < kMaxTile; ++b) {
        if (b < bt) {
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            acc_g[b] += __shfl_down_sync(0xffffffffu, acc_g[b], offset);
            acc_u[b] += __shfl_down_sync(0xffffffffu, acc_u[b], offset);
          }
          if (lane == 0) {
            const float silu_f = acc_g[b] / (1.0f + expf(-acc_g[b]));
            const float act_f =
                fminf(fmaxf(silu_f * acc_u[b], -65504.0f), 65504.0f);
            smem_act[b][local_row] = __float2half_rn(act_f);
          }
        }
      }
    }
    __syncthreads();

    if (warp < bt) {
      vllm::sm70_gguf::quantize_q8_1_warp(
          inter_out + static_cast<size_t>(smem_route[warp]) * inter_groups +
              blockIdx.x,
          __half2float(smem_act[warp][lane]));
    }
    if (base + kMaxTile < count) __syncthreads();
  }
}

// Coalesced one-warp-per-route W2 reduce, with 4 or 8 Q8_0 groups.
// G4 retains the TP4 mapping; G8 reads two four-group segments per row.
//   - 8 warps = 1 warp per routed slot; each warp streams 32 contiguous output
//     rows (32 * 136 B = 4352 B contiguous per expert!) where all 32 lanes read
//     one 136-byte row (4 Q8_0 blocks x 8 sub-words) in a single coalesced
//     burst per four-group segment (compile-time unrolled).
template <int InterGroups>
__global__ __launch_bounds__(256, 4) void mtp_q8_0_w2_reduce_k8_kernel(
    half* __restrict__ out, const Q8_1* __restrict__ inter_q8,
    const uint8_t* __restrict__ w2, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids, int num_experts, int hidden) {
  constexpr int kCols = 32;
  static_assert(InterGroups == 4 || InterGroups == 8);
  constexpr int kInterGroups = InterGroups;
  constexpr int kTopK = 8;
  constexpr size_t kRowBytes = kInterGroups * kQ80Bytes;

  __shared__ Q8_1 smem_inter[kTopK * kInterGroups];
  __shared__ float smem_routed[kTopK][kCols];

  const int token = blockIdx.y;
  const uint32_t* src_inter = reinterpret_cast<const uint32_t*>(
      inter_q8 + static_cast<size_t>(token) * (kTopK * kInterGroups));
  uint32_t* dst_inter = reinterpret_cast<uint32_t*>(smem_inter);
  for (int i = threadIdx.x; i < kTopK * kInterGroups * 9; i += 256) {
    dst_inter[i] = src_inter[i];
  }
  __syncthreads();

  const int slot = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;
  const int g = lane >> 3;   // 0..3 (which Q8_0 block)
  const int sub = lane & 7;  // 0..7 (which 4-byte chunk inside block)
  const int route = token * kTopK + slot;
  const int expert = topk_ids[route];
  const float prob = topk_weights[route];
  const int col_base = blockIdx.x * kCols;

  const Q8_1& xq = smem_inter[slot * kInterGroups + g];
  const float dx = __low2float(xq.ds);
  const int xw = reinterpret_cast<const int*>(xq.qs)[sub];

  if (expert >= 0 && expert < num_experts) {
    const uint8_t* base_ptr =
        w2 + (static_cast<size_t>(expert) * hidden + col_base) * kRowBytes +
        g * kQ80Bytes;
#pragma unroll 4
    for (int lc = 0; lc < kCols; ++lc) {
      const int col = col_base + lc;
      float val = 0.0f;
      if (col < hidden) {
        const uint8_t* b = base_ptr + static_cast<size_t>(lc) * kRowBytes;
        const float dw = __half2float(__ldg(reinterpret_cast<const half*>(b)));
        const uint16_t lo =
            __ldg(reinterpret_cast<const uint16_t*>(b + 2 + sub * 4));
        const uint16_t hi =
            __ldg(reinterpret_cast<const uint16_t*>(b + 4 + sub * 4));
        const int ww = static_cast<int>(uint32_t(lo) | (uint32_t(hi) << 16));
        val = (dw * dx) * static_cast<float>(__dp4a(ww, xw, 0));
        if constexpr (InterGroups == 8) {
          const uint8_t* b2 = b + 4 * kQ80Bytes;
          const Q8_1& xq2 = smem_inter[slot * kInterGroups + g + 4];
          const float dw2 =
              __half2float(__ldg(reinterpret_cast<const half*>(b2)));
          const float dx2 = __low2float(xq2.ds);
          const int xw2 = reinterpret_cast<const int*>(xq2.qs)[sub];
          const int ww2 = static_cast<int>(load_u32_2(b2 + 2 + sub * 4));
          val += (dw2 * dx2) * static_cast<float>(__dp4a(ww2, xw2, 0));
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
      }
      if (lane == 0) {
        smem_routed[slot][lc] = val * prob;
      }
    }
  } else if (lane == 0) {
#pragma unroll
    for (int lc = 0; lc < kCols; ++lc) {
      smem_routed[slot][lc] = 0.0f;
    }
  }
  __syncthreads();

  if (threadIdx.x < kCols) {
    const int lc = threadIdx.x;
    const int out_col = col_base + lc;
    if (out_col < hidden) {
      float sum = 0.0f;
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        sum += smem_routed[s][lc];
      }
      out[static_cast<size_t>(token) * hidden + out_col] = __float2half_rn(sum);
    }
  }
}

template <int ColsPerCTA>
__global__ __launch_bounds__(256) void mtp_q8_0_w2_reduce_kernel(
    half* __restrict__ out, const Q8_1* __restrict__ inter_q8,
    const uint8_t* __restrict__ w2, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids, int num_experts, int hidden,
    int inter_groups, int top_k) {
  static_assert(ColsPerCTA == 8 || ColsPerCTA == 16);
  constexpr int kColWarps = ColsPerCTA / 4;
  constexpr int kRouteGroups = 8 / kColWarps;

  extern __shared__ Q8_1 smem_inter[];
  __shared__ float smem_routed[kMaxTopK][ColsPerCTA];

  const int token = blockIdx.y;
  const int total_blocks = top_k * inter_groups;
  const uint32_t* src_inter = reinterpret_cast<const uint32_t*>(
      inter_q8 + static_cast<size_t>(token) * total_blocks);
  uint32_t* dst_inter = reinterpret_cast<uint32_t*>(smem_inter);
  for (int i = threadIdx.x; i < total_blocks * 9; i += 256) {
    dst_inter[i] = src_inter[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col_warp = warp % kColWarps;
  const int route_grp = warp / kColWarps;
  const int local_col = col_warp * 4 + (lane >> 3);
  const int sub = lane & 7;
  const int col = blockIdx.x * ColsPerCTA + local_col;

  const size_t w2_row_bytes = static_cast<size_t>(inter_groups) * kQ80Bytes;
  for (int slot = route_grp; slot < top_k; slot += kRouteGroups) {
    const int route = token * top_k + slot;
    const int expert = topk_ids[route];
    float acc = 0.0f;
    if (col < hidden && expert >= 0 && expert < num_experts) {
      const uint8_t* row_ptr =
          w2 + (static_cast<size_t>(expert) * hidden + col) * w2_row_bytes;
      const Q8_1* x_slot = smem_inter + slot * inter_groups;
#pragma unroll 5
      for (int g = 0; g < inter_groups; ++g) {
        const uint8_t* b = row_ptr + g * kQ80Bytes;
        const float dw = __half2float(*reinterpret_cast<const half*>(b));
        const int ww = static_cast<int>(load_u32_2(b + 2 + sub * 4));
        const float dx = __low2float(x_slot[g].ds);
        const int xw = reinterpret_cast<const int*>(x_slot[g].qs)[sub];
        acc += (dw * dx) * static_cast<float>(__dp4a(ww, xw, 0));
      }
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xffffffff, acc, offset, 8);
    }
    if (sub == 0) {
      const float prob = topk_weights[route];
      smem_routed[slot][local_col] = acc * prob;
    }
  }
  __syncthreads();

  if (threadIdx.x < ColsPerCTA) {
    const int lc = threadIdx.x;
    const int out_col = blockIdx.x * ColsPerCTA + lc;
    if (out_col < hidden) {
      float sum = 0.0f;
      for (int slot = 0; slot < top_k; ++slot) {
        sum += smem_routed[slot][lc];
      }
      out[static_cast<size_t>(token) * hidden + out_col] = __float2half_rn(sum);
    }
  }
}

void sm70_mtp_q8_0_moe_out_impl(torch::Tensor out, torch::Tensor workspace,
                           torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
                           torch::Tensor topk_weights, torch::Tensor topk_ids,
                           bool enable_g8) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                  x.scalar_type() == at::kHalf,
              "sm70_mtp_q8_0_moe_out requires contiguous CUDA FP16 x [M, H]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0,
              "sm70_mtp_q8_0_moe_out requires SM70");

  const int tokens = x.size(0);
  const int hidden = x.size(1);
  TORCH_CHECK(tokens >= 1 && tokens <= 64 && hidden >= kBlockSize &&
                  hidden % kBlockSize == 0,
              "Invalid x shape for sm70_mtp_q8_0_moe_out");
  TORCH_CHECK(out.is_cuda() && out.device() == x.device() &&
                  out.is_contiguous() && out.scalar_type() == at::kHalf &&
                  out.sizes() == x.sizes(),
              "Invalid out tensor for sm70_mtp_q8_0_moe_out");
  TORCH_CHECK(w13.is_cuda() && w13.device() == x.device() &&
                  w13.is_contiguous() && w13.scalar_type() == at::kByte &&
                  w13.dim() == 3,
              "Invalid w13 tensor for sm70_mtp_q8_0_moe_out");
  TORCH_CHECK(w2.is_cuda() && w2.device() == x.device() && w2.is_contiguous() &&
                  w2.scalar_type() == at::kByte && w2.dim() == 3,
              "Invalid w2 tensor for sm70_mtp_q8_0_moe_out");

  const int num_experts = w13.size(0);
  const int two_inter = w13.size(1);
  TORCH_CHECK(num_experts > 0 && two_inter >= 2 * kBlockSize &&
                  two_inter % (2 * kBlockSize) == 0,
              "Invalid w13 expert/intermediate shape");
  const int inter = two_inter / 2;
  const int hidden_groups = hidden / kBlockSize;
  const int inter_groups = inter / kBlockSize;
  TORCH_CHECK(w13.size(2) == hidden_groups * kQ80Bytes &&
                  w2.sizes() == at::IntArrayRef({num_experts, hidden,
                                                 inter_groups * kQ80Bytes}),
              "Q8_0 packed weight byte geometry mismatch");

  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == x.device() &&
                  topk_ids.is_contiguous() &&
                  topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 &&
                  topk_ids.size(0) == tokens,
              "Invalid topk_ids tensor");
  const int top_k = topk_ids.size(1);
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK, "Unsupported top_k");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == x.device() &&
                  topk_weights.is_contiguous() &&
                  topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.sizes() == topk_ids.sizes(),
              "Invalid topk_weights tensor");

  const size_t x_q8_elems = static_cast<size_t>(tokens) * hidden_groups;
  const size_t routes = static_cast<size_t>(tokens) * top_k;
  const size_t inter_q8_elems = routes * inter_groups;
  const size_t needed_bytes = (x_q8_elems + inter_q8_elems) * sizeof(Q8_1);
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == x.device() &&
                  workspace.is_contiguous() &&
                  workspace.scalar_type() == at::kByte &&
                  static_cast<size_t>(workspace.numel()) >= needed_bytes &&
                  reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 4 == 0,
              "Insufficient or unaligned workspace for sm70_mtp_q8_0_moe_out");

  const size_t w13_smem = hidden_groups * sizeof(Q8_1);
  const size_t w2_smem =
      static_cast<size_t>(top_k) * inter_groups * sizeof(Q8_1);
  TORCH_CHECK(w13_smem <= 44 * 1024 && w2_smem <= 44 * 1024,
              "Shared memory requirement exceeds SM70 static limit");

  auto* x_q8 = reinterpret_cast<Q8_1*>(workspace.data_ptr());
  auto* inter_q8 = x_q8 + x_q8_elems;
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

  mtp_quantize_q8_1_kernel<<<dim3((hidden_groups + 7) / 8, tokens), 256, 0,
                             stream>>>(
      x_q8, reinterpret_cast<const half*>(x.data_ptr()), hidden_groups);

  if (routes > 160 && num_experts <= 256 && hidden_groups <= 64) {
    mtp_q8_plan_experts_kernel<<<1, 256, 0, stream>>>(
        inter_q8, topk_ids.data_ptr<int32_t>(), static_cast<int>(routes),
        num_experts, inter_groups);
    mtp_q8_0_w13_grouped_swiglu_q8_1_kernel<<<dim3(inter_groups, num_experts),
                                              256, 0, stream>>>(
        inter_q8, x_q8, w13.data_ptr<uint8_t>(), inter, hidden_groups, top_k);
  } else if (routes <= 40) {
    mtp_q8_0_w13_swiglu_q8_1_kernel<16, 0>
        <<<dim3(inter_groups, routes), 512, w13_smem, stream>>>(
            inter_q8, x_q8, w13.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(), num_experts, inter, hidden_groups,
            top_k);
  } else if (routes <= 160) {
    mtp_q8_0_w13_swiglu_q8_1_kernel<16, 2>
        <<<dim3(inter_groups, routes), 512, w13_smem, stream>>>(
            inter_q8, x_q8, w13.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(), num_experts, inter, hidden_groups,
            top_k);
  } else {
    mtp_q8_0_w13_swiglu_q8_1_kernel<8, 3>
        <<<dim3(inter_groups, routes), 256, w13_smem, stream>>>(
            inter_q8, x_q8, w13.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int32_t>(), num_experts, inter, hidden_groups,
            top_k);
  }

  if (inter_groups == 4 && top_k == 8) {
    mtp_q8_0_w2_reduce_k8_kernel<4><<<dim3((hidden + 31) / 32, tokens), 256, 0,
                                      stream>>>(
        reinterpret_cast<half*>(out.data_ptr()), inter_q8,
        w2.data_ptr<uint8_t>(), topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), num_experts, hidden);
  } else if (enable_g8 && hidden == 2048 && inter_groups == 8 &&
             top_k == 8 && tokens <= 8) {
    mtp_q8_0_w2_reduce_k8_kernel<8>
        <<<dim3(hidden / 32, tokens), 256, 0, stream>>>(
            reinterpret_cast<half*>(out.data_ptr()), inter_q8,
            w2.data_ptr<uint8_t>(), topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), num_experts, hidden);
  } else if (tokens < 4) {
    mtp_q8_0_w2_reduce_kernel<8>
        <<<dim3((hidden + 7) / 8, tokens), 256, w2_smem, stream>>>(
            reinterpret_cast<half*>(out.data_ptr()), inter_q8,
            w2.data_ptr<uint8_t>(), topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), num_experts, hidden, inter_groups,
            top_k);
  } else {
    mtp_q8_0_w2_reduce_kernel<16>
        <<<dim3((hidden + 15) / 16, tokens), 256, w2_smem, stream>>>(
            reinterpret_cast<half*>(out.data_ptr()), inter_q8,
            w2.data_ptr<uint8_t>(), topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), num_experts, hidden, inter_groups,
            top_k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Preserve the serving entry point and its dispatch. The experimental op
// exists for direct CUDA-graph A/B and is never chosen by the serving owner.
void sm70_mtp_q8_0_moe_out(torch::Tensor out, torch::Tensor workspace,
                           torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
                           torch::Tensor weights, torch::Tensor ids) {
  sm70_mtp_q8_0_moe_out_impl(out, workspace, x, w13, w2, weights, ids, false);
}

void sm70_mtp_q8_0_moe_g8_candidate_out(
    torch::Tensor out, torch::Tensor workspace, torch::Tensor x,
    torch::Tensor w13, torch::Tensor w2, torch::Tensor weights,
    torch::Tensor ids) {
  sm70_mtp_q8_0_moe_out_impl(out, workspace, x, w13, w2, weights, ids, true);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_mtp_q8_0_moe_out(Tensor(a!) out, Tensor(b!) workspace, Tensor x, "
      "Tensor w13, Tensor w2, Tensor topk_weights, Tensor topk_ids) -> ()");
  m.impl("sm70_mtp_q8_0_moe_out", torch::kCUDA, &sm70_mtp_q8_0_moe_out);
  m.def(
      "sm70_mtp_q8_0_moe_g8_candidate_out(Tensor(a!) out, "
      "Tensor(b!) workspace, Tensor x, Tensor w13, Tensor w2, "
      "Tensor topk_weights, Tensor topk_ids) -> ()");
  m.impl("sm70_mtp_q8_0_moe_g8_candidate_out", torch::kCUDA,
         &sm70_mtp_q8_0_moe_g8_candidate_out);
}
