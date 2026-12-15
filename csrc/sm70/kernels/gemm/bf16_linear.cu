// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — L2 On-the-Fly BF16 Weight Linear & Dense FP16/BF16 MoE (SM70).
// Expands raw BF16 weight bits (uint16_t << 16) directly to FP32 so weights
// outside FP16 range (> 65504 or < 6.1e-5) never overflow or flush to zero.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::resolve_device;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float load_bias_f32(const void* bias, int col,
                                               bool bias_fp32) {
  if (bias == nullptr) return 0.0f;
  if (bias_fp32) {
    return __ldg(static_cast<const float*>(bias) + col);
  }
  return __half2float(__ldg(static_cast<const half*>(bias) + col));
}

__device__ __forceinline__ void store_out_elem(void* output, size_t idx,
                                               float val, bool out_fp32) {
  if (out_fp32) {
    static_cast<float*>(output)[idx] = val;
  } else {
    static_cast<half*>(output)[idx] = __float2half_rn(val);
  }
}

// ============================================================================
// 1. Decode BF16 Weight Linear (M = 1..8, 4 warps/CTA, 1 column/warp)
//    Ported from v1.6.1 csrc/sm70_turbomind/ops/bf16_weight_sm70.cu and
//    extended to M = 1..8, optional FP32 input/output, bias, and alpha.
// ============================================================================

template <int M, bool InFp32>
__global__ __launch_bounds__(128, 8) void bf16_weight_linear_warp_kernel(
    void* __restrict__ output, const void* __restrict__ input,
    const uint16_t* __restrict__ weight, const void* __restrict__ bias, int n,
    int k, float alpha, bool out_fp32, bool bias_fp32) {
  const int column = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (column >= n) return;

  const uint16_t* w_row = weight + static_cast<size_t>(column) * k;
  float sums[M];
#pragma unroll
  for (int row = 0; row < M; ++row) sums[row] = 0.0f;

  if constexpr (!InFp32) {
    const auto* x_h = static_cast<const half*>(input);
    const bool vec4 = ((k & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x_h) & 7u) == 0u);
    if (vec4) {
      const int k4 = k >> 2;
      const uint2* w_u2 = reinterpret_cast<const uint2*>(w_row);
      for (int idx = lane; idx < k4; idx += 32) {
        const uint2 wv = __ldcs(w_u2 + idx);
        const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
#pragma unroll
        for (int row = 0; row < M; ++row) {
          const uint2 xv = __ldg(
              reinterpret_cast<const uint2*>(x_h + static_cast<size_t>(row) * k) +
              idx);
          const float2 f01 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.x));
          const float2 f23 =
              __half22float2(*reinterpret_cast<const half2*>(&xv.y));
          sums[row] = __fmaf_rn(f01.x, w0, sums[row]);
          sums[row] = __fmaf_rn(f01.y, w1, sums[row]);
          sums[row] = __fmaf_rn(f23.x, w2, sums[row]);
          sums[row] = __fmaf_rn(f23.y, w3, sums[row]);
        }
      }
    } else {
      for (int idx = lane; idx < k; idx += 32) {
        const float w = bf16_bits_to_f32(__ldg(w_row + idx));
#pragma unroll
        for (int row = 0; row < M; ++row) {
          const float x =
              __half2float(__ldg(x_h + static_cast<size_t>(row) * k + idx));
          sums[row] = __fmaf_rn(x, w, sums[row]);
        }
      }
    }
  } else {
    const auto* x_f = static_cast<const float*>(input);
    for (int idx = lane; idx < k; idx += 32) {
      const float w = bf16_bits_to_f32(__ldg(w_row + idx));
#pragma unroll
      for (int row = 0; row < M; ++row) {
        const float x = __ldg(x_f + static_cast<size_t>(row) * k + idx);
        sums[row] = __fmaf_rn(x, w, sums[row]);
      }
    }
  }

  const float bval = (lane == 0) ? load_bias_f32(bias, column, bias_fp32) : 0.0f;
#pragma unroll
  for (int row = 0; row < M; ++row) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sums[row] =
          __fadd_rn(sums[row], __shfl_down_sync(0xFFFFFFFFu, sums[row], delta));
    }
    if (lane == 0) {
      const float v = __fmaf_rn(sums[row], alpha, bval);
      store_out_elem(output, static_cast<size_t>(row) * n + column, v,
                     out_fp32);
    }
  }
}

// ============================================================================
// 2. General M > 8 Zero-Workspace Tiled Kernel (8 rows x 4 cols per CTA)
// ============================================================================

template <bool InFp32>
__global__ __launch_bounds__(128, 6) void bf16_weight_linear_m8_tiled_kernel(
    void* __restrict__ output, const void* __restrict__ input,
    const uint16_t* __restrict__ weight, const void* __restrict__ bias, int m,
    int n, int k, float alpha, bool out_fp32, bool bias_fp32) {
  const int column = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (column >= n) return;

  const uint16_t* w_row = weight + static_cast<size_t>(column) * k;
  const float bval = (lane == 0) ? load_bias_f32(bias, column, bias_fp32) : 0.0f;
  const int row_stride = static_cast<int>(gridDim.y) * 8;
  for (int row_base = static_cast<int>(blockIdx.y) * 8; row_base < m;
       row_base += row_stride) {
    const int rows = min(8, m - row_base);
    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = lane; idx < k; idx += 32) {
      const float w = bf16_bits_to_f32(__ldg(w_row + idx));
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          const size_t x_off = static_cast<size_t>(row_base + r) * k + idx;
          const float x =
              InFp32
                  ? __ldg(static_cast<const float*>(input) + x_off)
                  : __half2float(__ldg(static_cast<const half*>(input) + x_off));
          sums[r] = __fmaf_rn(x, w, sums[r]);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < rows) {
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          sums[r] =
              __fadd_rn(sums[r], __shfl_down_sync(0xFFFFFFFFu, sums[r], delta));
        }
        if (lane == 0) {
          const float v = __fmaf_rn(sums[r], alpha, bval);
          store_out_elem(output, static_cast<size_t>(row_base + r) * n + column,
                         v, out_fp32);
        }
      }
    }
  }
}

// ============================================================================
// 3. Large-M Tiled BF16->FP32 Conversion & Epilogue Helpers (for cuBLAS SGEMM)
// ============================================================================

__global__ __launch_bounds__(256, 4) void fp16_to_fp32_vec_kernel(
    const half* __restrict__ src, float* __restrict__ dst, size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += stride) {
    dst[idx] = __half2float(__ldg(src + idx));
  }
}

__global__ __launch_bounds__(256, 4) void bf16_to_fp32_slice_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += stride) {
    dst[idx] = bf16_bits_to_f32(__ldg(src + idx));
  }
}

__global__ __launch_bounds__(256, 4) void bf16_gemm_tile_epilogue_kernel(
    const float* __restrict__ tile_c, const void* __restrict__ bias,
    void* __restrict__ output, int m, int n, int n_offset, int tile_n,
    bool out_fp32, bool bias_fp32) {
  const size_t total = static_cast<size_t>(m) * tile_n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(tile_n));
    const int col_local = static_cast<int>(idx - static_cast<size_t>(row) * tile_n);
    const int col = n_offset + col_local;
    float v = tile_c[idx];
    if (bias != nullptr) {
      v += load_bias_f32(bias, col, bias_fp32);
    }
    store_out_elem(output, static_cast<size_t>(row) * n + col, v, out_fp32);
  }
}

// ============================================================================
// 4. Dense FP16 / BF16 MoE Kernels (Zero Atomics, Zero BF16 Overflow)
// ============================================================================

template <bool IsBf16>
__global__ __launch_bounds__(128, 8) void moe_dense_w13_swiglu_kernel(
    const half* __restrict__ hidden_states, const uint16_t* __restrict__ w13,
    const int32_t* __restrict__ expert_ids, half* __restrict__ inter_slots,
    int num_experts, int top_k, int hidden_size, int inter_size,
    float swiglu_limit) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int slot = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31;
  if (col >= inter_size) return;

  const int32_t e = __ldg(expert_ids + slot);
  if (e < 0 || e >= num_experts) {
    if (lane == 0) {
      inter_slots[static_cast<size_t>(slot) * inter_size + col] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int tok = slot / top_k;
  const half* x_row = hidden_states + static_cast<size_t>(tok) * hidden_size;
  const size_t expert_stride =
      static_cast<size_t>(2 * inter_size) * hidden_size;
  const uint16_t* e_w13 = w13 + static_cast<size_t>(e) * expert_stride;
  const uint16_t* g_row = e_w13 + static_cast<size_t>(col) * hidden_size;
  const uint16_t* u_row =
      e_w13 + static_cast<size_t>(inter_size + col) * hidden_size;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (int k = lane; k < hidden_size; k += 32) {
    const float xv = __half2float(__ldg(x_row + k));
    const uint16_t gb = __ldg(g_row + k);
    const uint16_t ub = __ldg(u_row + k);
    const float gw =
        IsBf16 ? bf16_bits_to_f32(gb) : __half2float(__ushort_as_half(gb));
    const float uw =
        IsBf16 ? bf16_bits_to_f32(ub) : __half2float(__ushort_as_half(ub));
    g_acc = __fmaf_rn(xv, gw, g_acc);
    u_acc = __fmaf_rn(xv, uw, u_acc);
  }

  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);

  if (lane == 0) {
    apply_swiglu_limit(g_acc, u_acc, swiglu_limit);
    inter_slots[static_cast<size_t>(slot) * inter_size + col] =
        __float2half_rn(silu_f32(g_acc) * u_acc);
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(128, 8) void moe_dense_w2_reduce_kernel(
    const half* __restrict__ inter_slots, const uint16_t* __restrict__ w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int num_experts, int top_k, int hidden_size, int inter_size,
    bool out_fp32) {
  const int col = static_cast<int>(blockIdx.y) * 4 + (threadIdx.x >> 5);
  const int tok = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31;
  if (col >= hidden_size) return;

  const size_t expert_stride = static_cast<size_t>(hidden_size) * inter_size;
  float total = 0.0f;
  for (int tk = 0; tk < top_k; ++tk) {
    const int slot = tok * top_k + tk;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) continue;
    const float wt = __ldg(expert_weights + slot);
    const half* a_row = inter_slots + static_cast<size_t>(slot) * inter_size;
    const uint16_t* w_row =
        w2 + static_cast<size_t>(e) * expert_stride +
        static_cast<size_t>(col) * inter_size;
    float acc = 0.0f;
    for (int i = lane; i < inter_size; i += 32) {
      const float av = __half2float(__ldg(a_row + i));
      const uint16_t wb = __ldg(w_row + i);
      const float wv =
          IsBf16 ? bf16_bits_to_f32(wb) : __half2float(__ushort_as_half(wb));
      acc = __fmaf_rn(av, wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      total = __fmaf_rn(wt, acc, total);
    }
  }
  if (lane == 0) {
    store_out_elem(output, static_cast<size_t>(tok) * hidden_size + col, total,
                   out_fp32);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_gemm_bf16_forward(OnecatSession sess,
                                      const OnecatGemmBf16Desc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_bf16_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->weight == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error("onecat_gemm_bf16_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_bf16_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* w_u16 = static_cast<const uint16_t*>(desc->weight);
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const float alpha = desc->alpha;

  if (m <= 8) {
    const unsigned int grid_x =
        static_cast<unsigned int>(ceil_div<int32_t>(n, 4));
#define LAUNCH_BF16_WARP(M_VAL)                                                \
  do {                                                                         \
    if (desc->input_fp32) {                                                    \
      bf16_weight_linear_warp_kernel<M_VAL, true><<<grid_x, 128, 0,            \
                                                    cu_stream>>>(              \
          desc->output, desc->input, w_u16, desc->bias, n, k, alpha,           \
          desc->out_fp32, desc->bias_fp32);                                    \
    } else {                                                                   \
      bf16_weight_linear_warp_kernel<M_VAL, false><<<grid_x, 128, 0,           \
                                                     cu_stream>>>(             \
          desc->output, desc->input, w_u16, desc->bias, n, k, alpha,           \
          desc->out_fp32, desc->bias_fp32);                                    \
    }                                                                          \
  } while (0)
    switch (m) {
      case 1: LAUNCH_BF16_WARP(1); break;
      case 2: LAUNCH_BF16_WARP(2); break;
      case 3: LAUNCH_BF16_WARP(3); break;
      case 4: LAUNCH_BF16_WARP(4); break;
      case 5: LAUNCH_BF16_WARP(5); break;
      case 6: LAUNCH_BF16_WARP(6); break;
      case 7: LAUNCH_BF16_WARP(7); break;
      default: LAUNCH_BF16_WARP(8); break;
    }
#undef LAUNCH_BF16_WARP
    return check_kernel_launch("bf16_weight_linear_warp_kernel");
  }

  // Large-M prefill path: tile-dequant BF16 -> FP32 into workspace + cuBLAS
  // SGEMM when session & sufficient scratch are available (zero FP16 overflow).
  if (m >= 16 && sess != nullptr && desc->workspace != nullptr &&
      desc->workspace_bytes > 0) {
    cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
    if (handle != nullptr) {
      const size_t x_f32_bytes =
          desc->input_fp32
              ? 0u
              : align_up_size(static_cast<size_t>(m) * k * sizeof(float), 256u);
      const size_t per_col_bytes =
          (static_cast<size_t>(k) + static_cast<size_t>(m)) * sizeof(float);
      if (desc->workspace_bytes > x_f32_bytes + 512u && per_col_bytes > 0) {
        const size_t avail = desc->workspace_bytes - x_f32_bytes - 512u;
        int32_t tile_n = static_cast<int32_t>(
            std::min<size_t>(static_cast<size_t>(n), avail / per_col_bytes));
        tile_n = std::min<int32_t>(tile_n, 2048);
        if (tile_n >= 32) {
          auto* ws = static_cast<uint8_t*>(desc->workspace);
          const float* a_f32 = nullptr;
          if (desc->input_fp32) {
            a_f32 = static_cast<const float*>(desc->input);
          } else {
            auto* a_dst = reinterpret_cast<float*>(ws);
            const size_t x_numel = static_cast<size_t>(m) * k;
            const unsigned int blocks = static_cast<unsigned int>(
                std::min<size_t>(ceil_div<size_t>(x_numel, 256u), 65535u));
            fp16_to_fp32_vec_kernel<<<blocks, 256, 0, cu_stream>>>(
                static_cast<const half*>(desc->input), a_dst, x_numel);
            OnecatStatus st = check_kernel_launch("fp16_to_fp32_vec_kernel");
            if (st != ONECAT_OK) return st;
            a_f32 = a_dst;
          }
          const size_t w_tile_bytes = align_up_size(
              static_cast<size_t>(tile_n) * k * sizeof(float), 256u);
          auto* w_tile = reinterpret_cast<float*>(ws + x_f32_bytes);
          auto* c_tile =
              reinterpret_cast<float*>(ws + x_f32_bytes + w_tile_bytes);
          OnecatStatus st = check_cublas(cublasSetStream(handle, cu_stream),
                                         "cublasSetStream(bf16)");
          if (st != ONECAT_OK) return st;
          const float beta0 = 0.0f;
          for (int32_t n_off = 0; n_off < n; n_off += tile_n) {
            const int32_t cur_n = std::min<int32_t>(tile_n, n - n_off);
            const size_t w_cnt = static_cast<size_t>(cur_n) * k;
            const unsigned int w_blk = static_cast<unsigned int>(
                std::min<size_t>(ceil_div<size_t>(w_cnt, 256u), 65535u));
            bf16_to_fp32_slice_kernel<<<w_blk, 256, 0, cu_stream>>>(
                w_u16 + static_cast<size_t>(n_off) * k, w_tile, w_cnt);
            st = check_kernel_launch("bf16_to_fp32_slice_kernel");
            if (st != ONECAT_OK) return st;

            // Row-major C[m, cur_n] = A[m, k] @ W[cur_n, k]^T
            // <-> Col-major C^T[cur_n, m] = W^T[cur_n, k] @ A^T[k, m]
            st = check_cublas(
                cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, cur_n, m, k,
                            &alpha, w_tile, k, a_f32, k, &beta0, c_tile, cur_n),
                "cublasSgemm(bf16)");
            if (st != ONECAT_OK) return st;

            const size_t c_cnt = static_cast<size_t>(m) * cur_n;
            const unsigned int c_blk = static_cast<unsigned int>(
                std::min<size_t>(ceil_div<size_t>(c_cnt, 256u), 65535u));
            bf16_gemm_tile_epilogue_kernel<<<c_blk, 256, 0, cu_stream>>>(
                c_tile, desc->bias, desc->output, m, n, n_off, cur_n,
                desc->out_fp32, desc->bias_fp32);
            st = check_kernel_launch("bf16_gemm_tile_epilogue_kernel");
            if (st != ONECAT_OK) return st;
          }
          return ONECAT_OK;
        }
      }
    }
  }

  // Zero-workspace general M > 8 fallback (exact FP32 accumulation).
  const dim3 grid(
      static_cast<unsigned int>(ceil_div<int32_t>(n, 4)),
      static_cast<unsigned int>(
          std::min<int32_t>(ceil_div<int32_t>(m, 8), 65535)),
      1u);
  if (desc->input_fp32) {
    bf16_weight_linear_m8_tiled_kernel<true><<<grid, 128, 0, cu_stream>>>(
        desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
        desc->out_fp32, desc->bias_fp32);
  } else {
    bf16_weight_linear_m8_tiled_kernel<false><<<grid, 128, 0, cu_stream>>>(
        desc->output, desc->input, w_u16, desc->bias, m, n, k, alpha,
        desc->out_fp32, desc->bias_fp32);
  }
  return check_kernel_launch("bf16_weight_linear_m8_tiled_kernel");
}

OnecatStatus onecat_moe_dense_forward(OnecatSession sess,
                                      const OnecatMoeDenseDesc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_dense_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_states == nullptr || desc->w13_weight == nullptr ||
      desc->w2_weight == nullptr || desc->expert_ids == nullptr ||
      desc->expert_weights == nullptr || desc->output == nullptr ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_dense_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->weight_dtype != ONECAT_DTYPE_FP16 &&
      desc->weight_dtype != ONECAT_DTYPE_BF16) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_forward: weight_dtype must be FP16 or BF16");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t S = desc->num_tokens * desc->top_k;
  const size_t inter_bytes =
      static_cast<size_t>(S) * desc->intermediate_size * sizeof(half);
  if (desc->workspace == nullptr || desc->workspace_bytes < inter_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_dense_forward: workspace too small");
    return ONECAT_ERR_OOM;
  }

  onecat::detail::ScopedDevice dev_guard(resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_dense_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* inter_slots = static_cast<half*>(desc->workspace);
  const auto* hidden = static_cast<const half*>(desc->hidden_states);
  const auto* w13 = static_cast<const uint16_t*>(desc->w13_weight);
  const auto* w2 = static_cast<const uint16_t*>(desc->w2_weight);
  const dim3 grid_w13(
      static_cast<unsigned int>(S),
      static_cast<unsigned int>(ceil_div<int32_t>(desc->intermediate_size, 4)),
      1u);
  const dim3 grid_w2(
      static_cast<unsigned int>(desc->num_tokens),
      static_cast<unsigned int>(ceil_div<int32_t>(desc->hidden_size, 4)), 1u);

  if (desc->weight_dtype == ONECAT_DTYPE_BF16) {
    moe_dense_w13_swiglu_kernel<true><<<grid_w13, 128, 0, cu_stream>>>(
        hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
        desc->top_k, desc->hidden_size, desc->intermediate_size,
        desc->swiglu_limit);
    OnecatStatus st = check_kernel_launch("moe_dense_w13_swiglu_kernel(bf16)");
    if (st != ONECAT_OK) return st;
    moe_dense_w2_reduce_kernel<true><<<grid_w2, 128, 0, cu_stream>>>(
        inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
        desc->num_experts, desc->top_k, desc->hidden_size,
        desc->intermediate_size, desc->out_fp32);
    return check_kernel_launch("moe_dense_w2_reduce_kernel(bf16)");
  }

  moe_dense_w13_swiglu_kernel<false><<<grid_w13, 128, 0, cu_stream>>>(
      hidden, w13, desc->expert_ids, inter_slots, desc->num_experts,
      desc->top_k, desc->hidden_size, desc->intermediate_size,
      desc->swiglu_limit);
  OnecatStatus st = check_kernel_launch("moe_dense_w13_swiglu_kernel(fp16)");
  if (st != ONECAT_OK) return st;
  moe_dense_w2_reduce_kernel<false><<<grid_w2, 128, 0, cu_stream>>>(
      inter_slots, w2, desc->expert_ids, desc->expert_weights, desc->output,
      desc->num_experts, desc->top_k, desc->hidden_size,
      desc->intermediate_size, desc->out_fp32);
  return check_kernel_launch("moe_dense_w2_reduce_kernel(fp16)");
}

}  // extern "C"
