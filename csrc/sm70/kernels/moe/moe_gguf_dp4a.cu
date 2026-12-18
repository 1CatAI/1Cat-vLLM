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

// Base of expert `e`: from the optional per-expert table (device bank or
// device-mapped pinned host memory, addressed alike) or base + e * bytes.
__device__ __forceinline__ const uint8_t* moe_gguf_expert_base(
    const uint8_t* base, const uint8_t* const* table, int e,
    size_t expert_bytes) {
  if (table != nullptr) {
    return reinterpret_cast<const uint8_t*>(
        __ldg(reinterpret_cast<const unsigned long long*>(table) + e));
  }
  return base + static_cast<size_t>(e) * expert_bytes;
}

// ============================================================================
// Stage 1: Fused W13 (__dp4a) + SwiGLU (+ Clamp) + Direct Q8_1 Quantization
// One CTA (4 warps = 128 threads) computes one 32-column Q8_1 intermediate
// group for one active (token, top_k) slot.
// ============================================================================

template <OnecatGgmlType W13Type>
__global__ __launch_bounds__(128, 4) void moe_gguf_w13_swiglu_q8_kernel(
    const BlockQ8_1* __restrict__ x_q8, const uint8_t* __restrict__ w13_weight,
    const uint8_t* const* __restrict__ w13_table,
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
      moe_gguf_expert_base(w13_weight, w13_table, e, w13_expert_bytes);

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
//
// kRanked: the intermediate arrives as `inter_ranks` rank-major blocks (an
// all-gather of per-rank W13 outputs, each [num_slots, inter_local_groups]),
// so Q8_1 group g of a slot lives in block g / inter_local_groups. The
// unranked instantiation is the original single-block addressing. Output row
// `tok` starts at tok * out_ld + out_col_offset, so a rank that owns a slice
// of the hidden rows writes its columns of a full-width buffer.
// ============================================================================

template <bool kRanked>
__device__ __forceinline__ const BlockQ8_1* moe_gguf_inter_group(
    const BlockQ8_1* inter_q8, int slot, int g, int inter_local_groups,
    size_t inter_rank_stride) {
  if constexpr (kRanked) {
    const int r = g / inter_local_groups;
    return inter_q8 + static_cast<size_t>(r) * inter_rank_stride +
           static_cast<size_t>(slot) * static_cast<size_t>(inter_local_groups) +
           static_cast<size_t>(g - r * inter_local_groups);
  } else {
    return inter_q8 +
           static_cast<size_t>(slot) * static_cast<size_t>(inter_local_groups) +
           static_cast<size_t>(g);
  }
}

__device__ __forceinline__ void moe_gguf_store_out(half* out, size_t idx,
                                                   float v) {
  out[idx] = __float2half_rn(v);
}
__device__ __forceinline__ void moe_gguf_store_out(float* out, size_t idx,
                                                   float v) {
  out[idx] = v;
}

template <OnecatGgmlType W2Type, bool kRanked, typename OutT>
__global__ __launch_bounds__(128, 4) void moe_gguf_w2_accum_kernel(
    const BlockQ8_1* __restrict__ inter_q8,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* const* __restrict__ w2_table,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, OutT* __restrict__ output,
    int num_experts, int top_k, int hidden_size, int inter_groups,
    int inter_local_groups, size_t inter_rank_stride, size_t out_ld,
    int out_col_offset, size_t w2_row_bytes, size_t w2_expert_bytes) {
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
    const uint8_t* w2_row =
        moe_gguf_expert_base(w2_weight, w2_table, e, w2_expert_bytes) +
        static_cast<size_t>(col) * w2_row_bytes;
    float acc = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int g = lane; g < inter_groups; g += 32) {
      Fmt::template dot_group_multi<1>(
          w2_row, g,
          moe_gguf_inter_group<kRanked>(inter_q8, slot, g, inter_local_groups,
                                        inter_rank_stride),
          nullptr, nullptr, nullptr, s_book, acc, d1, d2, d3);
    }
    acc = warp_reduce_sum(acc);
    total = fmaf(acc, w_tok, total);
  }

  if (lane == 0) {
    moe_gguf_store_out(output,
                       static_cast<size_t>(tok) * out_ld +
                           static_cast<size_t>(out_col_offset + col),
                       total);
  }
}

// ============================================================================
// Typed Launchers & Exhaustive 15-Format Dispatch
// ============================================================================

template <OnecatGgmlType W13Type>
OnecatStatus launch_moe_w13_typed(const BlockQ8_1* x_q8, const void* w13_weight,
                                  const void* const* w13_table,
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
      x_q8, static_cast<const uint8_t*>(w13_weight),
      reinterpret_cast<const uint8_t* const*>(w13_table), expert_ids, inter_q8,
      num_experts, top_k, hidden_groups, inter_size, inter_groups, swiglu_limit,
      w13_row_bytes, w13_expert_bytes);
  return check_kernel_launch("moe_gguf_w13_swiglu_q8_kernel");
}

// `hidden_size` is the number of W2 rows this call computes (the whole hidden
// size, or one rank's slice of it); `inter_size` is the full W2 K.
template <OnecatGgmlType W2Type>
OnecatStatus launch_moe_w2_typed(const BlockQ8_1* inter_q8,
                                 const void* w2_weight,
                                 const void* const* w2_table,
                                 const int32_t* expert_ids,
                                 const float* expert_weights, void* output,
                                 int num_tokens, int num_experts, int top_k,
                                 int hidden_size, int inter_size,
                                 int inter_ranks, size_t inter_rank_stride,
                                 size_t out_ld, int out_col_offset,
                                 bool output_fp32, cudaStream_t cu_stream) {
  const int inter_groups = inter_size / 32;
  const int inter_local_groups = inter_groups / inter_ranks;
  const size_t w2_row_bytes = ggml_row_bytes(W2Type, inter_size);
  const size_t w2_expert_bytes = static_cast<size_t>(hidden_size) * w2_row_bytes;
  const dim3 grid(ceil_div(hidden_size, 4), num_tokens, 1);
  constexpr int kThreads = 128;
  const auto* w2 = static_cast<const uint8_t*>(w2_weight);
  const auto* w2_tab = reinterpret_cast<const uint8_t* const*>(w2_table);
#define ONECAT_MOE_W2_LAUNCH(RANKED, OUT_T)                                    \
  moe_gguf_w2_accum_kernel<W2Type, RANKED, OUT_T>                              \
      <<<grid, kThreads, 0, cu_stream>>>(                                      \
          inter_q8, w2, w2_tab, expert_ids, expert_weights,                    \
          static_cast<OUT_T*>(output), num_experts, top_k, hidden_size,        \
          inter_groups, inter_local_groups, inter_rank_stride, out_ld,         \
          out_col_offset, w2_row_bytes, w2_expert_bytes)
  if (inter_ranks > 1) {
    if (output_fp32) {
      ONECAT_MOE_W2_LAUNCH(true, float);
    } else {
      ONECAT_MOE_W2_LAUNCH(true, half);
    }
  } else if (output_fp32) {
    ONECAT_MOE_W2_LAUNCH(false, float);
  } else {
    ONECAT_MOE_W2_LAUNCH(false, half);
  }
#undef ONECAT_MOE_W2_LAUNCH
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
        nullptr,
        cur_ids, inter_q8_buf, cur_slots, desc->num_experts, top_k, H, I,
        desc->swiglu_limit, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }

    st = ONECAT_MOE_DISPATCH_GGML_TYPE(
        desc->w2_type, launch_moe_w2_typed, inter_q8_buf, desc->w2_weight,
        nullptr,
        cur_ids, cur_wts, out_fp16 + static_cast<size_t>(t0) * H, cur_t,
        desc->num_experts, top_k, H, I, 1, size_t{0},
        static_cast<size_t>(H), 0, false, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  }

  return ONECAT_OK;
}

// ============================================================================
// Split stages for tensor parallelism over the intermediate dimension
// ("down rows"): each rank holds W13 rows for its slice of the intermediate
// and W2 rows for its slice of the hidden size with the full intermediate as
// K. A rank runs W13 on its slice, the caller all-gathers the Q8_1
// intermediate (rank-major blocks), and W2 writes the rank's hidden columns.
// With inter_ranks = 1 and the full hidden size the pair computes exactly what
// onecat_moe_gguf_forward computes.
// ============================================================================

extern "C" OnecatStatus onecat_moe_gguf_w13_q8(OnecatSession sess,
                                               const OnecatMoeGgufW13Desc* desc,
                                               OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_w13_q8: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_gguf_w13_q8: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr ||
      (desc->w13_weight == nullptr && desc->w13_expert_ptrs == nullptr) ||
      desc->expert_ids == nullptr || desc->inter_q8 == nullptr ||
      desc->workspace == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_w13_q8: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!ggml_type_supported(desc->w13_type)) {
    onecat::detail::set_last_error("onecat_moe_gguf_w13_q8: unsupported w13_type=%d",
                                   static_cast<int>(desc->w13_type));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  if ((H % ggml_type_block_elems(desc->w13_type)) != 0 || (I % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_w13_q8: hidden_size (%d) must be a multiple of the "
        "w13 block and intermediate_size (%d) of 32",
        H, I);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_gguf_w13_q8");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int top_k = desc->top_k;
  const size_t x_q8_per_tok = static_cast<size_t>(H / 32) * sizeof(BlockQ8_1);
  size_t chunk_t = desc->workspace_bytes / x_q8_per_tok;
  if (chunk_t == 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_w13_q8: workspace too small (need >= %zu B)", x_q8_per_tok);
    return ONECAT_ERR_INVALID_ARG;
  }
  chunk_t = std::min<size_t>(chunk_t, static_cast<size_t>(65535 / top_k));
  chunk_t = std::min<size_t>(chunk_t, static_cast<size_t>(desc->num_tokens));

  const int inter_groups = I / 32;
  auto* x_q8_buf = static_cast<BlockQ8_1*>(desc->workspace);
  auto* inter = static_cast<BlockQ8_1*>(desc->inter_q8);
  const auto* hidden_fp16 = static_cast<const half*>(desc->hidden_states);
  for (int t0 = 0; t0 < desc->num_tokens; t0 += static_cast<int>(chunk_t)) {
    const int cur_t = std::min<int>(static_cast<int>(chunk_t), desc->num_tokens - t0);
    OnecatStatus st = onecat_gguf_quantize_q8_1(
        hidden_fp16 + static_cast<size_t>(t0) * H, x_q8_buf, cur_t, H, stream);
    if (st != ONECAT_OK) {
      return st;
    }
    st = ONECAT_MOE_DISPATCH_GGML_TYPE(
        desc->w13_type, launch_moe_w13_typed, x_q8_buf, desc->w13_weight,
        desc->w13_expert_ptrs,
        desc->expert_ids + static_cast<size_t>(t0) * top_k,
        inter + static_cast<size_t>(t0) * top_k * inter_groups, cur_t * top_k,
        desc->num_experts, top_k, H, I, desc->swiglu_limit, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_gguf_w2_accum(OnecatSession sess,
                                                 const OnecatMoeGgufW2Desc* desc,
                                                 OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_w2_accum: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_slots < desc->num_tokens * desc->top_k ||
      desc->num_experts <= 0 || desc->top_k <= 0 || desc->out_rows <= 0 ||
      desc->intermediate_size <= 0 || desc->inter_ranks <= 0 ||
      desc->out_col_offset < 0 ||
      static_cast<int64_t>(desc->out_col_offset) + desc->out_rows > desc->out_ld) {
    onecat::detail::set_last_error("onecat_moe_gguf_w2_accum: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->inter_q8 == nullptr ||
      (desc->w2_weight == nullptr && desc->w2_expert_ptrs == nullptr) ||
      desc->expert_ids == nullptr || desc->expert_weights == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_w2_accum: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!ggml_type_supported(desc->w2_type)) {
    onecat::detail::set_last_error("onecat_moe_gguf_w2_accum: unsupported w2_type=%d",
                                   static_cast<int>(desc->w2_type));
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int I = desc->intermediate_size;
  const int R = desc->inter_ranks;
  if ((I % ggml_type_block_elems(desc->w2_type)) != 0 || (I % (32 * R)) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_w2_accum: intermediate_size (%d) must be a multiple of the "
        "w2 block and of 32 * inter_ranks (%d)",
        I, R);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_gguf_w2_accum");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Each rank block holds num_slots rows of I / R / 32 groups.
  const size_t rank_stride =
      static_cast<size_t>(desc->num_slots) * static_cast<size_t>(I / 32 / R);
  const size_t out_elem = desc->output_fp32 ? sizeof(float) : sizeof(half);
  const int top_k = desc->top_k;
  const int inter_local_groups = I / 32 / R;
  for (int t0 = 0; t0 < desc->num_tokens; t0 += 65535) {
    const int cur_t = std::min(65535, desc->num_tokens - t0);
    // The kernel indexes slots from the chunk's first token, so the
    // intermediate base moves by whole slots inside every rank block.
    const auto* inter = static_cast<const BlockQ8_1*>(desc->inter_q8) +
                        static_cast<size_t>(t0) * top_k * inter_local_groups;
    void* out = static_cast<uint8_t*>(desc->output) +
                static_cast<size_t>(t0) * static_cast<size_t>(desc->out_ld) * out_elem;
    const OnecatStatus st = ONECAT_MOE_DISPATCH_GGML_TYPE(
        desc->w2_type, launch_moe_w2_typed, inter, desc->w2_weight,
        desc->w2_expert_ptrs,
        desc->expert_ids + static_cast<size_t>(t0) * top_k,
        desc->expert_weights + static_cast<size_t>(t0) * top_k, out, cur_t,
        desc->num_experts, top_k, desc->out_rows, I, R, rank_stride,
        static_cast<size_t>(desc->out_ld), desc->out_col_offset,
        desc->output_fp32 != 0, cu_stream);
    if (st != ONECAT_OK) {
      return st;
    }
  }
  return ONECAT_OK;
}
