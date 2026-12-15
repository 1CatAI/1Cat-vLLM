// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Full 15-Format Native GGUF MoE SM70 Kernels:
//   - Independent `w13_type` and `w2_type` across all 15 GGML formats
//     (first-class support for mixed-quant IQ3_S + IQ4_XS / Q4_K / Q6_K MoE).
//   - Stage 1: Fused W13 __dp4a + SwiGLU (+ optional swiglu_limit clamp) +
//     direct warp-level Q8_1 quantization (zero intermediate FP16 traffic!).
//   - Stage 2: W2 __dp4a + deterministic FP32 weighted top_k accumulation.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().
// Zero local/stack memory spill (lmem == 0B), regs <= 128 on all kernels.

#include "../common/sm70_common.cuh"
#include "../gemm/gguf_blocks_iq.cuh"
#include "../gemm/gguf_blocks_q.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::gguf::BlockQ8_1;
using onecat::sm70::gguf::GgufFormat;
using onecat::sm70::gguf::ggml_row_bytes;
using onecat::sm70::gguf::ggml_type_block_elems;
using onecat::sm70::gguf::ggml_type_supported;

// ============================================================================
// Stage 1: Fused W13 (__dp4a) + SwiGLU (+ Clamp) + Direct Q8_1 Quantization
// One CTA (4 warps = 128 threads) computes one 32-column Q8_1 intermediate
// group for one active (token, top_k) slot.
// ============================================================================

template <OnecatGgmlType W13Type>
__global__ __launch_bounds__(128, 4) void moe_gguf_w13_swiglu_q8_kernel(
    const BlockQ8_1* __restrict__ x_q8, const uint8_t* __restrict__ w13_weight,
    const int32_t* __restrict__ expert_ids, BlockQ8_1* __restrict__ inter_q8,
    int num_experts, int top_k, int hidden_groups, int inter_size,
    int inter_groups, float swiglu_limit, size_t w13_row_bytes,
    size_t w13_expert_bytes) {
  using Fmt = GgufFormat<W13Type>;
  constexpr int kAllocWords =
      (Fmt::kSmemBookWords > 0) ? Fmt::kSmemBookWords : 1;
  __shared__ uint32_t s_book[kAllocWords];
  __shared__ float s_inter[32];

  const int col_group = blockIdx.x;
  const int slot = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int32_t e = __ldg(expert_ids + slot);

  // CTA-uniform check for padded/invalid expert IDs.
  if (e < 0 || e >= num_experts) {
    if (warp == 0) {
      BlockQ8_1* dst =
          inter_q8 + static_cast<size_t>(slot) * inter_groups + col_group;
      dst->qs[lane] = 0;
      if (lane == 0) {
        dst->ds = __floats2half2_rn(0.0f, 0.0f);
      }
    }
    return;
  }

  Fmt::init_smem_book(s_book);

  const int tok = slot / top_k;
  const BlockQ8_1* x_tok =
      x_q8 + static_cast<size_t>(tok) * static_cast<size_t>(hidden_groups);
  const uint8_t* e_w13 =
      w13_weight + static_cast<size_t>(e) * w13_expert_bytes;

#pragma unroll 1
  for (int r = 0; r < 8; ++r) {
    const int local_c = warp * 8 + r;
    const int col = col_group * 32 + local_c;
    const uint8_t* gate_row = e_w13 + static_cast<size_t>(col) * w13_row_bytes;
    const uint8_t* up_row =
        e_w13 + static_cast<size_t>(inter_size + col) * w13_row_bytes;

    float g_acc = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int g = lane; g < hidden_groups; g += 32) {
      Fmt::template dot_group_multi<1>(gate_row, g, x_tok + g, nullptr, nullptr,
                                       nullptr, s_book, g_acc, d1, d2, d3);
    }
    g_acc = warp_reduce_sum(g_acc);

    float u_acc = 0.0f;
    for (int g = lane; g < hidden_groups; g += 32) {
      Fmt::template dot_group_multi<1>(up_row, g, x_tok + g, nullptr, nullptr,
                                       nullptr, s_book, u_acc, d1, d2, d3);
    }
    u_acc = warp_reduce_sum(u_acc);

    if (lane == 0) {
      apply_swiglu_limit(g_acc, u_acc, swiglu_limit);
      s_inter[local_c] = silu_f32(g_acc) * u_acc;
    }
  }

  __syncthreads();

  if (warp == 0) {
    const float val = s_inter[lane];
    const float amax = warp_reduce_max(fabsf(val));
    const float sum = warp_reduce_sum(val);
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (amax > 0.0f) ? __float2int_rn(val * inv_d) : 0;
    q = max(-127, min(127, q));
    BlockQ8_1* dst =
        inter_q8 + static_cast<size_t>(slot) * inter_groups + col_group;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
      dst->ds = __floats2half2_rn(d, sum);
    }
  }
}

// ============================================================================
// Stage 2: W2 (__dp4a) + Deterministic FP32 Weighted Top-K Accumulation
// One warp owns one (token, hidden_col) output element, accumulating across
// all top_k experts in FP32 with zero atomic contention.
// ============================================================================

template <OnecatGgmlType W2Type>
__global__ __launch_bounds__(128, 4) void moe_gguf_w2_accum_kernel(
    const BlockQ8_1* __restrict__ inter_q8,
    const uint8_t* __restrict__ w2_weight,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, half* __restrict__ output,
    int num_experts, int top_k, int hidden_size, int inter_groups,
    size_t w2_row_bytes, size_t w2_expert_bytes) {
  using Fmt = GgufFormat<W2Type>;
  constexpr int kAllocWords =
      (Fmt::kSmemBookWords > 0) ? Fmt::kSmemBookWords : 1;
  __shared__ uint32_t s_book[kAllocWords];

  Fmt::init_smem_book(s_book);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * 4 + warp;
  const int tok = blockIdx.y;
  if (col >= hidden_size) {
    return;
  }

  float total = 0.0f;
#pragma unroll 1
  for (int k_idx = 0; k_idx < top_k; ++k_idx) {
    const int slot = tok * top_k + k_idx;
    const int32_t e = __ldg(expert_ids + slot);
    if (e < 0 || e >= num_experts) {
      continue;
    }
    const float w_tok = __ldg(expert_weights + slot);
    const uint8_t* w2_row = w2_weight + static_cast<size_t>(e) * w2_expert_bytes +
                            static_cast<size_t>(col) * w2_row_bytes;
    const BlockQ8_1* inter_slot =
        inter_q8 + static_cast<size_t>(slot) * static_cast<size_t>(inter_groups);

    float acc = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int g = lane; g < inter_groups; g += 32) {
      Fmt::template dot_group_multi<1>(w2_row, g, inter_slot + g, nullptr,
                                       nullptr, nullptr, s_book, acc, d1, d2,
                                       d3);
    }
    acc = warp_reduce_sum(acc);
    total = fmaf(acc, w_tok, total);
  }

  if (lane == 0) {
    output[static_cast<size_t>(tok) * hidden_size + col] =
        __float2half_rn(total);
  }
}

// ============================================================================
// Typed Launchers & Exhaustive 15-Format Dispatch
// ============================================================================

template <OnecatGgmlType W13Type>
OnecatStatus launch_moe_w13_typed(const BlockQ8_1* x_q8, const void* w13_weight,
                                  const int32_t* expert_ids,
                                  BlockQ8_1* inter_q8, int num_slots,
                                  int num_experts, int top_k, int hidden_size,
                                  int inter_size, float swiglu_limit,
                                  cudaStream_t cu_stream) {
  const int hidden_groups = hidden_size / 32;
  const int inter_groups = inter_size / 32;
  const size_t w13_row_bytes = ggml_row_bytes(W13Type, hidden_size);
  const size_t w13_expert_bytes =
      static_cast<size_t>(2 * inter_size) * w13_row_bytes;
  const dim3 grid(inter_groups, num_slots, 1);
  constexpr int kThreads = 128;
  moe_gguf_w13_swiglu_q8_kernel<W13Type><<<grid, kThreads, 0, cu_stream>>>(
      x_q8, static_cast<const uint8_t*>(w13_weight), expert_ids, inter_q8,
      num_experts, top_k, hidden_groups, inter_size, inter_groups, swiglu_limit,
      w13_row_bytes, w13_expert_bytes);
  return check_kernel_launch("moe_gguf_w13_swiglu_q8_kernel");
}

template <OnecatGgmlType W2Type>
OnecatStatus launch_moe_w2_typed(const BlockQ8_1* inter_q8,
                                 const void* w2_weight,
                                 const int32_t* expert_ids,
                                 const float* expert_weights, void* output,
                                 int num_tokens, int num_experts, int top_k,
                                 int hidden_size, int inter_size,
                                 cudaStream_t cu_stream) {
  const int inter_groups = inter_size / 32;
  const size_t w2_row_bytes = ggml_row_bytes(W2Type, inter_size);
  const size_t w2_expert_bytes = static_cast<size_t>(hidden_size) * w2_row_bytes;
  const dim3 grid(ceil_div(hidden_size, 4), num_tokens, 1);
  constexpr int kThreads = 128;
  moe_gguf_w2_accum_kernel<W2Type><<<grid, kThreads, 0, cu_stream>>>(
      inter_q8, static_cast<const uint8_t*>(w2_weight), expert_ids,
      expert_weights, static_cast<half*>(output), num_experts, top_k,
      hidden_size, inter_groups, w2_row_bytes, w2_expert_bytes);
  return check_kernel_launch("moe_gguf_w2_accum_kernel");
}

#define ONECAT_MOE_DISPATCH_GGML_TYPE(GGML_TYPE, FUNC, ...)                  \
  [&]() -> OnecatStatus {                                                    \
    switch (GGML_TYPE) {                                                     \
      case ONECAT_GGML_Q4_0:                                                 \
        return FUNC<ONECAT_GGML_Q4_0>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q8_0:                                                 \
        return FUNC<ONECAT_GGML_Q8_0>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q2_K:                                                 \
        return FUNC<ONECAT_GGML_Q2_K>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q3_K:                                                 \
        return FUNC<ONECAT_GGML_Q3_K>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q4_K:                                                 \
        return FUNC<ONECAT_GGML_Q4_K>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q5_K:                                                 \
        return FUNC<ONECAT_GGML_Q5_K>(__VA_ARGS__);                          \
      case ONECAT_GGML_Q6_K:                                                 \
        return FUNC<ONECAT_GGML_Q6_K>(__VA_ARGS__);                          \
      case ONECAT_GGML_IQ2_XXS:                                              \
        return FUNC<ONECAT_GGML_IQ2_XXS>(__VA_ARGS__);                       \
      case ONECAT_GGML_IQ2_XS:                                               \
        return FUNC<ONECAT_GGML_IQ2_XS>(__VA_ARGS__);                        \
      case ONECAT_GGML_IQ3_XXS:                                              \
        return FUNC<ONECAT_GGML_IQ3_XXS>(__VA_ARGS__);                       \
      case ONECAT_GGML_IQ4_NL:                                               \
        return FUNC<ONECAT_GGML_IQ4_NL>(__VA_ARGS__);                        \
      case ONECAT_GGML_IQ3_S:                                                \
        return FUNC<ONECAT_GGML_IQ3_S>(__VA_ARGS__);                         \
      case ONECAT_GGML_IQ2_S:                                                \
        return FUNC<ONECAT_GGML_IQ2_S>(__VA_ARGS__);                         \
      case ONECAT_GGML_IQ4_XS:                                               \
        return FUNC<ONECAT_GGML_IQ4_XS>(__VA_ARGS__);                        \
      case ONECAT_GGML_IQ1_M:                                                \
        return FUNC<ONECAT_GGML_IQ1_M>(__VA_ARGS__);                         \
      default:                                                               \
        onecat::detail::set_last_error("GGUF MoE: unsupported ggml_type=%d", \
                                       static_cast<int>(GGML_TYPE));         \
        return ONECAT_ERR_UNSUPPORTED;                                       \
    }                                                                        \
  }()

}  // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" OnecatStatus onecat_moe_gguf_forward(OnecatSession sess,
                                                const OnecatMoeGgufDesc* desc,
                                                OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k < 0 ||
      desc->hidden_size < 0 || desc->intermediate_size < 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0 || desc->hidden_size == 0) {
    return ONECAT_OK;
  }
  if (desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: null output pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_gguf_forward");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (desc->top_k == 0) {
    const size_t out_bytes = static_cast<size_t>(desc->num_tokens) *
                             static_cast<size_t>(desc->hidden_size) *
                             sizeof(half);
    ONECAT_CUDA_CHECK(cudaMemsetAsync(desc->output, 0, out_bytes, cu_stream));
    return ONECAT_OK;
  }

  if (desc->intermediate_size == 0 || desc->hidden_states == nullptr ||
      desc->w13_weight == nullptr || desc->w2_weight == nullptr ||
      desc->expert_ids == nullptr || desc->expert_weights == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: null tensor pointer or zero inter size");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!ggml_type_supported(desc->w13_type) ||
      !ggml_type_supported(desc->w2_type)) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: unsupported w13_type=%d or w2_type=%d",
        static_cast<int>(desc->w13_type), static_cast<int>(desc->w2_type));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int w13_qk = ggml_type_block_elems(desc->w13_type);
  const int w2_qk = ggml_type_block_elems(desc->w2_type);
  if ((desc->hidden_size % w13_qk) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: hidden_size (%d) must be a multiple of %d",
        desc->hidden_size, w13_qk);
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((desc->intermediate_size % w2_qk) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: intermediate_size (%d) must be a multiple of "
        "%d",
        desc->intermediate_size, w2_qk);
    return ONECAT_ERR_INVALID_ARG;
  }

  const int num_tokens = desc->num_tokens;
  const int top_k = desc->top_k;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const size_t x_q8_per_tok =
      static_cast<size_t>(H / 32) * sizeof(BlockQ8_1);
  const size_t inter_q8_per_tok =
      static_cast<size_t>(top_k) * static_cast<size_t>(I / 32) *
      sizeof(BlockQ8_1);
  const size_t min_ws_bytes =
      align_up_size(x_q8_per_tok, 256u) + inter_q8_per_tok;

  void* ws_ptr = desc->workspace;
  size_t ws_cap = desc->workspace_bytes;
  if (ws_ptr == nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      size_t sess_ws_bytes = 0;
      void* sess_ws = onecat::detail::unwrap_cublas_ws(sess, &sess_ws_bytes);
      if (sess_ws != nullptr && sess_ws_bytes >= min_ws_bytes) {
        ws_ptr = sess_ws;
        ws_cap = sess_ws_bytes;
      }
    }
  }
  if (ws_ptr == nullptr || ws_cap < min_ws_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_forward: workspace too small (need >= %zu B)",
        min_ws_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }

  const size_t per_tok_bytes = x_q8_per_tok + inter_q8_per_tok;
  size_t chunk_t = (ws_cap > 256u) ? ((ws_cap - 256u) / per_tok_bytes) : 1u;
  if (chunk_t == 0) {
    chunk_t = 1u;
  }
  const size_t max_t_grid = static_cast<size_t>(65535 / std::max(top_k, 1));
  if (chunk_t > max_t_grid) {
    chunk_t = std::max<size_t>(max_t_grid, 1u);
  }
  if (chunk_t > static_cast<size_t>(num_tokens)) {
    chunk_t = static_cast<size_t>(num_tokens);
  }

  auto* ws_u8 = static_cast<uint8_t*>(ws_ptr);
  const auto* hidden_fp16 = static_cast<const half*>(desc->hidden_states);
  auto* out_fp16 = static_cast<half*>(desc->output);

  for (int t0 = 0; t0 < num_tokens; t0 += static_cast<int>(chunk_t)) {
    const int cur_t = std::min<int>(static_cast<int>(chunk_t), num_tokens - t0);
    const int cur_slots = cur_t * top_k;
    const size_t x_q8_bytes =
        align_up_size(static_cast<size_t>(cur_t) * x_q8_per_tok, 256u);
    auto* x_q8_buf = reinterpret_cast<BlockQ8_1*>(ws_u8);
    auto* inter_q8_buf = reinterpret_cast<BlockQ8_1*>(ws_u8 + x_q8_bytes);

    OnecatStatus st = onecat_gguf_quantize_q8_1(
        hidden_fp16 + static_cast<size_t>(t0) * H, x_q8_buf, cur_t, H, stream);
    if (st != ONECAT_OK) {
      return st;
    }

    const int32_t* cur_ids =
        desc->expert_ids + static_cast<size_t>(t0) * top_k;
    const float* cur_wts =
        desc->expert_weights + static_cast<size_t>(t0) * top_k;

    st = ONECAT_MOE_DISPATCH_GGML_TYPE(
        desc->w13_type, launch_moe_w13_typed, x_q8_buf, desc->w13_weight,
        cur_ids, inter_q8_buf, cur_slots, desc->num_experts, top_k, H, I,
        desc->swiglu_limit, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }

    st = ONECAT_MOE_DISPATCH_GGML_TYPE(
        desc->w2_type, launch_moe_w2_typed, inter_q8_buf, desc->w2_weight,
        cur_ids, cur_wts, out_fp16 + static_cast<size_t>(t0) * H, cur_t,
        desc->num_experts, top_k, H, I, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  }

  return ONECAT_OK;
}
