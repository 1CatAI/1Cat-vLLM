// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 mHC RMSNorm, Mix, Combine, Up-Gate-Mix & 5-Way Concat (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"
#include "hc_mix_generic.cuh"

namespace {

using onecat::sm70::hc_detail::block_reduce_sum_256;
using onecat::sm70::hc_detail::ceil_div;
using onecat::sm70::hc_detail::clamp_fp16_f32;
using onecat::sm70::hc_detail::fast_sigmoid_f32;
using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::silu_f32;
using onecat::sm70::hc_detail::unpack_u4_to_f32x8;
using onecat::sm70::hc_detail::warp_reduce_sum;

// ============================================================================
// 1. onecat_hc_rms_norm_fp16 — Gemma (1 + w) RMSNorm per HC stream
// ============================================================================

// Fast path for hidden_size in {2048, 2560} (Qwen4-35B & Flash-Next 48L):
// (kHidden / 8) threads x 8 FP16 = kHidden, single pass into registers (zero
// second global read of x!). Uses 4 CTAs/SM at H=2048 (256T) and 3 CTAs/SM at
// H=2560 (320T) so both retain >=64 regs/thread and lmem == 0B.
template <int kHidden, bool kPerBranchWeight>
__global__ __launch_bounds__(kHidden / 8, (kHidden == 2048) ? 4 : 3) void
hc_rms_norm_fixed_kernel(
    const __half* __restrict__ x, const __half* __restrict__ weight,
    __half* __restrict__ output, int32_t total_streams, int32_t hc_count,
    float eps) {
  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  __shared__ float s_reduce[kWarps];

  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= total_streams) {
    return;
  }
  const int32_t branch = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t row_off = static_cast<int64_t>(stream_idx) * kHidden;
  const int64_t w_off =
      kPerBranchWeight ? (static_cast<int64_t>(branch) * kHidden) : 0;

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + row_off) + tid);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + w_off) + tid);

  float x0, x1, x2, x3, x4, x5, x6, x7;
  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_u4_to_f32x8(xv, x0, x1, x2, x3, x4, x5, x6, x7);
  unpack_u4_to_f32x8(wv, w0, w1, w2, w3, w4, w5, w6, w7);

  float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
  ss = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, ss))));

  const float total_ss = onecat::sm70::block_reduce_sum<kWarps>(ss, s_reduce);
  const float inv_rms =
      rsqrtf(total_ss * (1.0f / static_cast<float>(kHidden)) + eps);

  const uint4 out_v =
      pack_f32x8_to_u4(x0 * inv_rms * (1.0f + w0), x1 * inv_rms * (1.0f + w1),
                       x2 * inv_rms * (1.0f + w2), x3 * inv_rms * (1.0f + w3),
                       x4 * inv_rms * (1.0f + w4), x5 * inv_rms * (1.0f + w5),
                       x6 * inv_rms * (1.0f + w6), x7 * inv_rms * (1.0f + w7));
  *(reinterpret_cast<uint4*>(output + row_off) + tid) = out_v;
}

template <bool kPerBranchWeight, bool kVec8>
__global__ __launch_bounds__(256, 4) void hc_rms_norm_generic_kernel(
    const __half* __restrict__ x, const __half* __restrict__ weight,
    __half* __restrict__ output, int32_t total_streams, int32_t hc_count,
    int32_t hidden_size, float eps) {
  __shared__ float s_reduce[8];

  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= total_streams) {
    return;
  }
  const int32_t branch = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row_off = static_cast<int64_t>(stream_idx) * hidden_size;
  const int64_t w_off =
      kPerBranchWeight ? (static_cast<int64_t>(branch) * hidden_size) : 0;

  const __half* x_row = x + row_off;
  const __half* w_row = weight + w_off;
  __half* out_row = output + row_off;

  float ss = 0.0f;
  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
    for (int32_t i = tid; i < vec_n; i += 256) {
      const uint4 raw = __ldg(xv_ptr + i);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      unpack_u4_to_f32x8(raw, x0, x1, x2, x3, x4, x5, x6, x7);
      ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss))));
      ss = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, ss))));
    }
  } else {
    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float v = __half2float(__ldg(x_row + d));
      ss = fmaf(v, v, ss);
    }
  }

  const float total_ss = block_reduce_sum_256(ss, s_reduce);
  const float inv_rms =
      rsqrtf(total_ss / static_cast<float>(hidden_size) + eps);

  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
    const uint4* wv_ptr = reinterpret_cast<const uint4*>(w_row);
    uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);
    for (int32_t i = tid; i < vec_n; i += 256) {
      const uint4 xv = __ldg(xv_ptr + i);
      const uint4 wv = __ldg(wv_ptr + i);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_u4_to_f32x8(xv, x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_u4_to_f32x8(wv, w0, w1, w2, w3, w4, w5, w6, w7);
      ov_ptr[i] = pack_f32x8_to_u4(
          x0 * inv_rms * (1.0f + w0), x1 * inv_rms * (1.0f + w1),
          x2 * inv_rms * (1.0f + w2), x3 * inv_rms * (1.0f + w3),
          x4 * inv_rms * (1.0f + w4), x5 * inv_rms * (1.0f + w5),
          x6 * inv_rms * (1.0f + w6), x7 * inv_rms * (1.0f + w7));
    }
  } else {
    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float v = __half2float(__ldg(x_row + d));
      const float w = __half2float(__ldg(w_row + d));
      out_row[d] = __float2half_rn(v * inv_rms * (1.0f + w));
    }
  }
}

// ============================================================================
// 2. onecat_silu_scale_fp16 — out[i] = silu(x[i] * scale)
// ============================================================================

template <bool kVec8>
__global__ __launch_bounds__(256, 4) void silu_scale_fp16_kernel(
    const __half* __restrict__ x, __half* __restrict__ output, int64_t numel,
    float scale) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  if constexpr (kVec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* ov = reinterpret_cast<uint4*>(output);
    for (int64_t i = tid; i < vec_n; i += stride) {
      const uint4 raw = __ldg(xv + i);
      float f0, f1, f2, f3, f4, f5, f6, f7;
      unpack_u4_to_f32x8(raw, f0, f1, f2, f3, f4, f5, f6, f7);
      ov[i] = pack_f32x8_to_u4(silu_f32(f0 * scale), silu_f32(f1 * scale),
                               silu_f32(f2 * scale), silu_f32(f3 * scale),
                               silu_f32(f4 * scale), silu_f32(f5 * scale),
                               silu_f32(f6 * scale), silu_f32(f7 * scale));
    }
    const int64_t tail_base = vec_n << 3;
    for (int64_t i = tail_base + tid; i < numel; i += stride) {
      output[i] = __float2half_rn(silu_f32(__half2float(__ldg(x + i)) * scale));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      output[i] = __float2half_rn(silu_f32(__half2float(__ldg(x + i)) * scale));
    }
  }
}

// ============================================================================
// 3. onecat_hc_mix_epilogue_fp16 — mean_hc(sigmoid(gate_logits) * x_normed)
// ============================================================================

template <bool kVec8, int kThreads = 256>
__global__ __launch_bounds__(kThreads, (kThreads == 256) ? 4 : 3) void
hc_mix_epilogue_fp16_kernel(
    const __half* __restrict__ x_normed, const __half* __restrict__ gate_logits,
    __half* __restrict__ out_mixed, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int64_t tok_hyper_off =
      static_cast<int64_t>(tok) * hc_count * hidden_size;
  const int64_t tok_out_off = static_cast<int64_t>(tok) * hidden_size;

  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    uint4* out_v = reinterpret_cast<uint4*>(out_mixed + tok_out_off);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (int32_t c = 0; c < hc_count; ++c) {
        const int64_t br_off =
            tok_hyper_off + static_cast<int64_t>(c) * hidden_size;
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(x_normed + br_off) + i);
        const uint4 gv =
            __ldg(reinterpret_cast<const uint4*>(gate_logits + br_off) + i);
        float x0, x1, x2, x3, x4, x5, x6, x7;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        unpack_u4_to_f32x8(xv, x0, x1, x2, x3, x4, x5, x6, x7);
        unpack_u4_to_f32x8(gv, g0, g1, g2, g3, g4, g5, g6, g7);
        a0 = fmaf(fast_sigmoid_f32(g0), x0, a0);
        a1 = fmaf(fast_sigmoid_f32(g1), x1, a1);
        a2 = fmaf(fast_sigmoid_f32(g2), x2, a2);
        a3 = fmaf(fast_sigmoid_f32(g3), x3, a3);
        a4 = fmaf(fast_sigmoid_f32(g4), x4, a4);
        a5 = fmaf(fast_sigmoid_f32(g5), x5, a5);
        a6 = fmaf(fast_sigmoid_f32(g6), x6, a6);
        a7 = fmaf(fast_sigmoid_f32(g7), x7, a7);
      }
      out_v[i] =
          pack_f32x8_to_u4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc,
                           a4 * inv_hc, a5 * inv_hc, a6 * inv_hc, a7 * inv_hc);
    }
  } else {
    __half* out_row = out_mixed + tok_out_off;
    for (int32_t d = tid; d < hidden_size; d += kThreads) {
      float acc = 0.0f;
      for (int32_t c = 0; c < hc_count; ++c) {
        const int64_t idx =
            tok_hyper_off + static_cast<int64_t>(c) * hidden_size + d;
        const float xv = __half2float(__ldg(x_normed + idx));
        const float gv = __half2float(__ldg(gate_logits + idx));
        acc = fmaf(fast_sigmoid_f32(gv), xv, acc);
      }
      out_row[d] = __float2half_rn(acc * inv_hc);
    }
  }
}

// ============================================================================
// 4. onecat_hc_combine_fp16 — res + block_out * (2 * sigmoid(inj / hc_count))
// ============================================================================


template <bool kVec8, int kThreads = 256>
__global__ __launch_bounds__(kThreads, (kThreads == 256) ? 4 : 3) void
hc_combine_fp16_kernel(
    const __half* __restrict__ x_residual, const __half* __restrict__ block_out,
    const __half* __restrict__ inj_logits, __half* __restrict__ out_hyper,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int64_t tok_hyper_off =
      static_cast<int64_t>(tok) * hc_count * hidden_size;
  const int64_t tok_blk_off = static_cast<int64_t>(tok) * hidden_size;
  const __half* inj_row = inj_logits + static_cast<int64_t>(tok) * hc_count;

  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    const uint4* blk_v =
        reinterpret_cast<const uint4*>(block_out + tok_blk_off);
    for (int32_t i = tid; i < vec_n; i += kThreads) {
      const uint4 bv = __ldg(blk_v + i);
      float b0, b1, b2, b3, b4, b5, b6, b7;
      unpack_u4_to_f32x8(bv, b0, b1, b2, b3, b4, b5, b6, b7);
      for (int32_t c = 0; c < hc_count; ++c) {
        const float w_inj =
            2.0f * fast_sigmoid_f32(__half2float(__ldg(inj_row + c)) * inv_hc);
        const int64_t br_off =
            tok_hyper_off + static_cast<int64_t>(c) * hidden_size;
        const uint4 rv =
            __ldg(reinterpret_cast<const uint4*>(x_residual + br_off) + i);
        float r0, r1, r2, r3, r4, r5, r6, r7;
        unpack_u4_to_f32x8(rv, r0, r1, r2, r3, r4, r5, r6, r7);
        *(reinterpret_cast<uint4*>(out_hyper + br_off) + i) =
            pack_f32x8_to_u4(clamp_fp16_f32(fmaf(b0, w_inj, r0)),
                             clamp_fp16_f32(fmaf(b1, w_inj, r1)),
                             clamp_fp16_f32(fmaf(b2, w_inj, r2)),
                             clamp_fp16_f32(fmaf(b3, w_inj, r3)),
                             clamp_fp16_f32(fmaf(b4, w_inj, r4)),
                             clamp_fp16_f32(fmaf(b5, w_inj, r5)),
                             clamp_fp16_f32(fmaf(b6, w_inj, r6)),
                             clamp_fp16_f32(fmaf(b7, w_inj, r7)));
      }
    }
  } else {
    const __half* blk_row = block_out + tok_blk_off;
    for (int32_t d = tid; d < hidden_size; d += kThreads) {
      const float bv = __half2float(__ldg(blk_row + d));
      for (int32_t c = 0; c < hc_count; ++c) {
        const float w_inj =
            2.0f * fast_sigmoid_f32(__half2float(__ldg(inj_row + c)) * inv_hc);
        const int64_t idx =
            tok_hyper_off + static_cast<int64_t>(c) * hidden_size + d;
        const float rv = __half2float(__ldg(x_residual + idx));
        out_hyper[idx] = __float2half_rn(clamp_fp16_f32(fmaf(bv, w_inj, rv)));
      }
    }
  }
}


// ============================================================================
// 8. Fused mHC Combine + Next HC RMSNorm (H in {2048, 2560}, Decode & Prefill)
//    Replaces hc_combine + hc_rms_norm in ONE register pass (zero second HBM
//    read of [T, HC*H] d_hyper). Bit-exact FP16 rounding between combine & norm.
// ============================================================================

template <int kHidden, bool kPerBranchWeight>
__global__ __launch_bounds__(kHidden / 8, (kHidden == 2048) ? 4 : 3) void
hc_combine_rms_norm_fixed_kernel(
    const __half* __restrict__ x_residual, const __half* __restrict__ block_out,
    const __half* __restrict__ inj_logits, const __half* __restrict__ norm_w,
    __half* __restrict__ out_hyper, __half* __restrict__ out_normed,
    int32_t total_streams, int32_t hc_count, float eps) {
  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  __shared__ float s_reduce[kWarps];

  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= total_streams) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t branch = stream_idx - tok * hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  const int64_t row_off = static_cast<int64_t>(stream_idx) * kHidden;
  const int64_t blk_off = static_cast<int64_t>(tok) * kHidden;
  const int64_t w_off =
      kPerBranchWeight ? (static_cast<int64_t>(branch) * kHidden) : 0;

  const float w_inj =
      2.0f * fast_sigmoid_f32(
                 __half2float(__ldg(inj_logits + stream_idx)) * inv_hc);
  const uint4 rv = __ldg(reinterpret_cast<const uint4*>(x_residual + row_off) + tid);
  const uint4 bv = __ldg(reinterpret_cast<const uint4*>(block_out + blk_off) + tid);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + w_off) + tid);

  float r0, r1, r2, r3, r4, r5, r6, r7;
  float b0, b1, b2, b3, b4, b5, b6, b7;
  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_u4_to_f32x8(rv, r0, r1, r2, r3, r4, r5, r6, r7);
  unpack_u4_to_f32x8(bv, b0, b1, b2, b3, b4, b5, b6, b7);
  unpack_u4_to_f32x8(wv, w0, w1, w2, w3, w4, w5, w6, w7);

  const uint4 h_u4 = pack_f32x8_to_u4(
      clamp_fp16_f32(fmaf(b0, w_inj, r0)), clamp_fp16_f32(fmaf(b1, w_inj, r1)),
      clamp_fp16_f32(fmaf(b2, w_inj, r2)), clamp_fp16_f32(fmaf(b3, w_inj, r3)),
      clamp_fp16_f32(fmaf(b4, w_inj, r4)), clamp_fp16_f32(fmaf(b5, w_inj, r5)),
      clamp_fp16_f32(fmaf(b6, w_inj, r6)), clamp_fp16_f32(fmaf(b7, w_inj, r7)));
  *(reinterpret_cast<uint4*>(out_hyper + row_off) + tid) = h_u4;

  // Unpack exact FP16-rounded combined values for bit-identical RMSNorm.
  float h0, h1, h2, h3, h4, h5, h6, h7;
  unpack_u4_to_f32x8(h_u4, h0, h1, h2, h3, h4, h5, h6, h7);
  float ss = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, h3 * h3)));
  ss = fmaf(h4, h4, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, ss))));

  const float total_ss = onecat::sm70::block_reduce_sum<kWarps>(ss, s_reduce);
  const float inv_rms =
      rsqrtf(total_ss * (1.0f / static_cast<float>(kHidden)) + eps);

  *(reinterpret_cast<uint4*>(out_normed + row_off) + tid) =
      pack_f32x8_to_u4(h0 * inv_rms * (1.0f + w0), h1 * inv_rms * (1.0f + w1),
                       h2 * inv_rms * (1.0f + w2), h3 * inv_rms * (1.0f + w3),
                       h4 * inv_rms * (1.0f + w4), h5 * inv_rms * (1.0f + w5),
                       h6 * inv_rms * (1.0f + w6), h7 * inv_rms * (1.0f + w7));
}

// 1-CTA-per-token fused Combine + Next HC RMSNorm + Optional Next Inject
// (H in {2048, 2560}, HC=4):
//   - Reads block_out[tok, 0..H-1] ONCE instead of 4x
//   - Computes next_hc.inject ([T, 4*H] x [4*H, 4]) directly from live FP16
//     out_normed registers (w_inj is 64-80 KiB -> L2 resident, eliminates
//     separate cuBLAS hc.inject GEMM launches!)
//   - Safe in-place on inj_logits (all 4 old logits loaded before writing new!).
template <int kHidden, bool kPerBranchWeight, bool kHasNextInj>
__global__ __launch_bounds__(kHidden / 8, (kHidden == 2048) ? 4 : 3) void
hc_combine_rms_norm_inj_fixed_kernel(
    const __half* __restrict__ x_residual, const __half* __restrict__ block_out,
    const __half* __restrict__ cur_inj_logits,
    const __half* __restrict__ norm_w, const __half* __restrict__ next_w_inj,
    __half* __restrict__ out_hyper, __half* __restrict__ out_normed,
    __half* __restrict__ out_next_inj, int32_t num_tokens, float eps) {
  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr int64_t kTotalCols = 4LL * kHidden;
  __shared__ float s_reduce[kWarps];
  __shared__ float s_inj[4][kWarps];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  // Load all 4 old injection logits into scalar regs so out_next_inj may alias cur_inj_logits!
  const int64_t inj_base = static_cast<int64_t>(tok) * 4;
  const float w_inj0 =
      2.0f * fast_sigmoid_f32(__half2float(__ldg(cur_inj_logits + inj_base + 0)) * 0.25f);
  const float w_inj1 =
      2.0f * fast_sigmoid_f32(__half2float(__ldg(cur_inj_logits + inj_base + 1)) * 0.25f);
  const float w_inj2 =
      2.0f * fast_sigmoid_f32(__half2float(__ldg(cur_inj_logits + inj_base + 2)) * 0.25f);
  const float w_inj3 =
      2.0f * fast_sigmoid_f32(__half2float(__ldg(cur_inj_logits + inj_base + 3)) * 0.25f);

  // Load block_out[tok, tid*8..+7] ONCE across all 4 branches!
  const uint4 bv = __ldg(
      reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(tok) * kHidden) + tid);
  float b0, b1, b2, b3, b4, b5, b6, b7;
  unpack_u4_to_f32x8(bv, b0, b1, b2, b3, b4, b5, b6, b7);

  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll 1
  for (int br = 0; br < 4; ++br) {
    const int64_t row_off = (static_cast<int64_t>(tok) * 4 + br) * kHidden;
    const int64_t w_off = kPerBranchWeight ? (static_cast<int64_t>(br) * kHidden) : 0;
    const float w_inj =
        (br == 0) ? w_inj0 : ((br == 1) ? w_inj1 : ((br == 2) ? w_inj2 : w_inj3));

    const uint4 rv = __ldg(reinterpret_cast<const uint4*>(x_residual + row_off) + tid);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + w_off) + tid);
    float r0, r1, r2, r3, r4, r5, r6, r7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_u4_to_f32x8(rv, r0, r1, r2, r3, r4, r5, r6, r7);
    unpack_u4_to_f32x8(wv, w0, w1, w2, w3, w4, w5, w6, w7);

    const uint4 h_u4 = pack_f32x8_to_u4(
        clamp_fp16_f32(fmaf(b0, w_inj, r0)), clamp_fp16_f32(fmaf(b1, w_inj, r1)),
        clamp_fp16_f32(fmaf(b2, w_inj, r2)), clamp_fp16_f32(fmaf(b3, w_inj, r3)),
        clamp_fp16_f32(fmaf(b4, w_inj, r4)), clamp_fp16_f32(fmaf(b5, w_inj, r5)),
        clamp_fp16_f32(fmaf(b6, w_inj, r6)), clamp_fp16_f32(fmaf(b7, w_inj, r7)));
    *(reinterpret_cast<uint4*>(out_hyper + row_off) + tid) = h_u4;

    float h0, h1, h2, h3, h4, h5, h6, h7;
    unpack_u4_to_f32x8(h_u4, h0, h1, h2, h3, h4, h5, h6, h7);
    float ss = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, h3 * h3)));
    ss = fmaf(h4, h4, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, ss))));
    const float total_ss = onecat::sm70::block_reduce_sum<kWarps>(ss, s_reduce);
    const float inv_rms = rsqrtf(total_ss * (1.0f / static_cast<float>(kHidden)) + eps);

    const uint4 n_u4 = pack_f32x8_to_u4(
        h0 * inv_rms * (1.0f + w0), h1 * inv_rms * (1.0f + w1),
        h2 * inv_rms * (1.0f + w2), h3 * inv_rms * (1.0f + w3),
        h4 * inv_rms * (1.0f + w4), h5 * inv_rms * (1.0f + w5),
        h6 * inv_rms * (1.0f + w6), h7 * inv_rms * (1.0f + w7));
    *(reinterpret_cast<uint4*>(out_normed + row_off) + tid) = n_u4;

    if constexpr (kHasNextInj) {
      float n0, n1, n2, n3, n4, n5, n6, n7;
      unpack_u4_to_f32x8(n_u4, n0, n1, n2, n3, n4, n5, n6, n7);
      const int64_t br_col = static_cast<int64_t>(br) * kHidden;
      auto dot_row = [&](int r_idx, float& acc) {
        const uint4 iv = __ldg(
            reinterpret_cast<const uint4*>(next_w_inj + static_cast<int64_t>(r_idx) * kTotalCols +
                                           br_col) +
            tid);
        float i0, i1, i2, i3, i4, i5, i6, i7;
        unpack_u4_to_f32x8(iv, i0, i1, i2, i3, i4, i5, i6, i7);
        acc = fmaf(n0, i0, fmaf(n1, i1, fmaf(n2, i2, fmaf(n3, i3, acc))));
        acc = fmaf(n4, i4, fmaf(n5, i5, fmaf(n6, i6, fmaf(n7, i7, acc))));
      };
      dot_row(0, inj0);
      dot_row(1, inj1);
      dot_row(2, inj2);
      dot_row(3, inj3);
    }
  }

  if constexpr (kHasNextInj) {
    inj0 = warp_reduce_sum(inj0);
    inj1 = warp_reduce_sum(inj1);
    inj2 = warp_reduce_sum(inj2);
    inj3 = warp_reduce_sum(inj3);
    if (lane == 0) {
      s_inj[0][warp] = inj0;
      s_inj[1][warp] = inj1;
      s_inj[2][warp] = inj2;
      s_inj[3][warp] = inj3;
    }
    __syncthreads();
    if (tid < 4) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += s_inj[tid][w];
      out_next_inj[static_cast<int64_t>(tok) * 4 + tid] = __float2half_rn(tot);
    }
  }
}

template <int kHidden, bool kPerBranchWeight>
__global__ __launch_bounds__(kHidden / 8, (kHidden == 2048) ? 4 : 3) void
hc_rms_norm_inj_fixed_kernel(
    const __half* __restrict__ x, const __half* __restrict__ norm_w,
    const __half* __restrict__ w_inj, __half* __restrict__ out_normed,
    __half* __restrict__ out_inj, int32_t num_tokens, float eps) {
  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr int64_t kTotalCols = 4LL * kHidden;
  __shared__ float s_reduce[kWarps];
  __shared__ float s_inj[4][kWarps];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll 1
  for (int br = 0; br < 4; ++br) {
    const int64_t row_off = (static_cast<int64_t>(tok) * 4 + br) * kHidden;
    const int64_t w_off = kPerBranchWeight ? (static_cast<int64_t>(br) * kHidden) : 0;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + row_off) + tid);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + w_off) + tid);
    float h0, h1, h2, h3, h4, h5, h6, h7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_u4_to_f32x8(xv, h0, h1, h2, h3, h4, h5, h6, h7);
    unpack_u4_to_f32x8(wv, w0, w1, w2, w3, w4, w5, w6, w7);
    float ss = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, h3 * h3)));
    ss = fmaf(h4, h4, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, ss))));
    const float total_ss = onecat::sm70::block_reduce_sum<kWarps>(ss, s_reduce);
    const float inv_rms = rsqrtf(total_ss * (1.0f / static_cast<float>(kHidden)) + eps);

    const uint4 n_u4 = pack_f32x8_to_u4(
        h0 * inv_rms * (1.0f + w0), h1 * inv_rms * (1.0f + w1),
        h2 * inv_rms * (1.0f + w2), h3 * inv_rms * (1.0f + w3),
        h4 * inv_rms * (1.0f + w4), h5 * inv_rms * (1.0f + w5),
        h6 * inv_rms * (1.0f + w6), h7 * inv_rms * (1.0f + w7));
    *(reinterpret_cast<uint4*>(out_normed + row_off) + tid) = n_u4;

    float n0, n1, n2, n3, n4, n5, n6, n7;
    unpack_u4_to_f32x8(n_u4, n0, n1, n2, n3, n4, n5, n6, n7);
    const int64_t br_col = static_cast<int64_t>(br) * kHidden;
    auto dot_row = [&](int r_idx, float& acc) {
      const uint4 iv = __ldg(
          reinterpret_cast<const uint4*>(w_inj + static_cast<int64_t>(r_idx) * kTotalCols +
                                         br_col) +
          tid);
      float i0, i1, i2, i3, i4, i5, i6, i7;
      unpack_u4_to_f32x8(iv, i0, i1, i2, i3, i4, i5, i6, i7);
      acc = fmaf(n0, i0, fmaf(n1, i1, fmaf(n2, i2, fmaf(n3, i3, acc))));
      acc = fmaf(n4, i4, fmaf(n5, i5, fmaf(n6, i6, fmaf(n7, i7, acc))));
    };
    dot_row(0, inj0);
    dot_row(1, inj1);
    dot_row(2, inj2);
    dot_row(3, inj3);
  }

  inj0 = warp_reduce_sum(inj0);
  inj1 = warp_reduce_sum(inj1);
  inj2 = warp_reduce_sum(inj2);
  inj3 = warp_reduce_sum(inj3);
  if (lane == 0) {
    s_inj[0][warp] = inj0;
    s_inj[1][warp] = inj1;
    s_inj[2][warp] = inj2;
    s_inj[3][warp] = inj3;
  }
  __syncthreads();
  if (tid < 4) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_inj[tid][w];
    out_inj[static_cast<int64_t>(tok) * 4 + tid] = __float2half_rn(tot);
  }
}

// ============================================================================
// 9. Algebraically conflict-free 128-bit shared memory indexing (+1 uint4 per 4
//    rows): Zero bank conflicts on A stores, B stores, A MMA multicast loads,
//    and B MMA loads. Ported from flashnext_prefill_sm70.cu.
// ============================================================================
__device__ __forceinline__ int hc_smem_idx17(int row, int slot4) {
  const int swz = slot4 ^ (row & 2) ^ ((row >> 3) & 1);
  return (row >> 2) * 17 + (row & 3) * 4 + swz;
}

// All-4-Stream Fused SM70 Tensor Core HC Up-Projection + Gate Mix for
// (H=2048, LORA=256) and (H=2560, LORA=320) (prefill & medium-batch).
// grid = ((rows + 63) / 64, kHd / 32), 256 threads, __launch_bounds__(256, 2),
// 26,112 B smem <= 48 KiB -> 2 CTAs/SM = 16 warps/SM!
// Eliminates writing & re-reading [T, 4*H] FP16 gate_logits.
template <int kHd, int kLora>
__global__ __launch_bounds__(256, 2) void hc_up_all4_gate_mix_kernel(
    const __half* __restrict__ lora, const __half* __restrict__ full_up,
    const __half* __restrict__ x_normed, __half* __restrict__ out_hidden,
    int32_t num_tokens) {
  static_assert(kHd % 32 == 0, "kHd must be a multiple of 32");
  static_assert(kLora % 32 == 0, "kLora must be a multiple of 32");
  const int m_start = static_cast<int>(blockIdx.x) * 64;
  const int c_blk = static_cast<int>(blockIdx.y);  // 0..(kHd/32-1) -> 32 cols each
  const int m_count = max(0, min(64, num_tokens - m_start));
  if (m_count <= 0) {
    return;
  }

  constexpr int kStepK = 32;
  constexpr int kNumStages = kLora / kStepK;  // 8 (256) or 10 (320)

  union SharedHcUpAll4 {
    struct {
      uint4 s_A[2][16 * 17];               //  8,704 B: [64, 32] lora
      uint4 s_B[2][32 * 17];               // 17,408 B: [4 * 32, 32] full_up
    } mainloop;                            // 26,112 B <= 48 KiB -> 2 CTAs/SM!
    alignas(16) __half s_gate[64][4][40];  // 20,480 B
  };
  __shared__ __align__(16) SharedHcUpAll4 smem;

  const int tx = static_cast<int>(threadIdx.x);  // 0..255
  const int lane = tx & 31;                      // 0..31
  const int warp = tx >> 5;                      // 0..7
  const int warp_m = warp >> 2;                  // 0..1 -> 32 rows each
  const int warp_s = warp & 3;                   // 0..3 -> stream 0..3

  const int a_r = tx >> 2;  // 0..63
  const int a_s = tx & 3;   // 0..3
  const int a_smem_idx = hc_smem_idx17(a_r, a_s);
  const __half* a_base =
      (a_r < m_count)
          ? (lora + static_cast<size_t>(m_start + a_r) * kLora + a_s * 8)
          : nullptr;

  const int b_r0 = tx >> 2;    // 0..63   -> streams 0..1, cols 0..31
  const int b_r1 = b_r0 + 64;  // 64..127 -> streams 2..3, cols 0..31
  const int b_s = tx & 3;      // 0..3
  const int b_smem_idx0 = hc_smem_idx17(b_r0, b_s);
  const int b_smem_idx1 = hc_smem_idx17(b_r1, b_s);
  const __half* b_ptr0 =
      full_up +
      static_cast<size_t>((b_r0 >> 5) * kHd + c_blk * 32 + (b_r0 & 31)) *
          kLora +
      b_s * 8;
  const __half* b_ptr1 =
      full_up +
      static_cast<size_t>((b_r1 >> 5) * kHd + c_blk * 32 + (b_r1 & 31)) *
          kLora +
      b_s * 8;

  {
    const uint4 av = (a_base != nullptr)
                         ? __ldg(reinterpret_cast<const uint4*>(a_base))
                         : make_uint4(0u, 0u, 0u, 0u);
    const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(b_ptr0));
    const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(b_ptr1));
    smem.mainloop.s_A[0][a_smem_idx] = av;
    smem.mainloop.s_B[0][b_smem_idx0] = bv0;
    smem.mainloop.s_B[0][b_smem_idx1] = bv1;
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int b_col = warp_s * 32 + quad * 8 + mma_row;
  const int m_base = warp_m * 32;
  const int r0 = m_base + mma_row;

  float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int st = 0; st < kNumStages; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
    if (st + 1 < kNumStages) {
      const int k_next = (st + 1) * kStepK;
      if (a_base != nullptr) {
        av = __ldg(reinterpret_cast<const uint4*>(a_base + k_next));
      }
      bv0 = __ldg(reinterpret_cast<const uint4*>(b_ptr0 + k_next));
      bv1 = __ldg(reinterpret_cast<const uint4*>(b_ptr1 + k_next));
    }

    if (m_base < m_count) {
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
        const uint4 b = smem.mainloop.s_B[cur][hc_smem_idx17(b_col, sl)];
        uint4 a = smem.mainloop.s_A[cur][hc_smem_idx17(r0, sl)];
        HC_MMA_8N8K4(acc0, a.x, a.y, b.x, b.y);
        HC_MMA_8N8K4(acc0, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][hc_smem_idx17(r0 + 8, sl)];
        HC_MMA_8N8K4(acc1, a.x, a.y, b.x, b.y);
        HC_MMA_8N8K4(acc1, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][hc_smem_idx17(r0 + 16, sl)];
        HC_MMA_8N8K4(acc2, a.x, a.y, b.x, b.y);
        HC_MMA_8N8K4(acc2, a.z, a.w, b.z, b.w);
        a = smem.mainloop.s_A[cur][hc_smem_idx17(r0 + 24, sl)];
        HC_MMA_8N8K4(acc3, a.x, a.y, b.x, b.y);
        HC_MMA_8N8K4(acc3, a.z, a.w, b.z, b.w);
      }
    }

    if (st + 1 < kNumStages) {
      smem.mainloop.s_A[nxt][a_smem_idx] = av;
      smem.mainloop.s_B[nxt][b_smem_idx0] = bv0;
      smem.mainloop.s_B[nxt][b_smem_idx1] = bv1;
    }
    __syncthreads();
  }

  const int r_sub = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_sub = quad * 8 + (((lane >> 1) & 1) << 1);
  auto stage_gate8 = [&](const float (&acc)[8], int row_base) {
    if (row_base >= m_count) return;
    const int rb0 = row_base + r_sub;
    const int rb2 = rb0 + 2;
    *reinterpret_cast<__half2*>(&smem.s_gate[rb0][warp_s][c_sub]) =
        __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb2][warp_s][c_sub]) =
        __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb0][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb2][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[6], acc[7]);
  };
  stage_gate8(acc0, m_base + 0);
  stage_gate8(acc1, m_base + 8);
  stage_gate8(acc2, m_base + 16);
  stage_gate8(acc3, m_base + 24);
  __syncthreads();

  const int orow = tx >> 2;        // 0..63
  const int ocol8 = (tx & 3) * 8;  // 0, 8, 16, 24
  if (orow < m_count) {
    const int col_glb = c_blk * 32 + ocol8;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int64_t x_off =
          (static_cast<int64_t>(m_start + orow) * 4 + s) * kHd + col_glb;
      const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x_normed + x_off));
      const uint4 gu =
          *reinterpret_cast<const uint4*>(&smem.s_gate[orow][s][ocol8]);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float g0, g1, g2, g3, g4, g5, g6, g7;
      unpack_u4_to_f32x8(xu, x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_u4_to_f32x8(gu, g0, g1, g2, g3, g4, g5, g6, g7);
      m0 = fmaf(fast_sigmoid_f32(g0), x0, m0);
      m1 = fmaf(fast_sigmoid_f32(g1), x1, m1);
      m2 = fmaf(fast_sigmoid_f32(g2), x2, m2);
      m3 = fmaf(fast_sigmoid_f32(g3), x3, m3);
      m4 = fmaf(fast_sigmoid_f32(g4), x4, m4);
      m5 = fmaf(fast_sigmoid_f32(g5), x5, m5);
      m6 = fmaf(fast_sigmoid_f32(g6), x6, m6);
      m7 = fmaf(fast_sigmoid_f32(g7), x7, m7);
    }
    *reinterpret_cast<uint4*>(
        out_hidden + static_cast<int64_t>(m_start + orow) * kHd + col_glb) =
        pack_f32x8_to_u4(m0 * 0.25f, m1 * 0.25f, m2 * 0.25f, m3 * 0.25f,
                         m4 * 0.25f, m5 * 0.25f, m6 * 0.25f, m7 * 0.25f);
  }
}

// ============================================================================
// 10b. Single-Launch 5-Way Concat for DFlash2 Aux Feature Tap (replaces 4x
//      concat_2way_fp16 + 3 intermediate buffers in MTP_SYNC_GRAPH & prefill)
// ============================================================================

__global__ __launch_bounds__(256, 4) void concat_5way_fp16_kernel(
    const __half* __restrict__ src0, const __half* __restrict__ src1,
    const __half* __restrict__ src2, const __half* __restrict__ src3,
    const __half* __restrict__ src4, __half* __restrict__ dst, int num_rows,
    int cols_per_src) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= num_rows) return;
  const int vec_cols = cols_per_src >> 3;  // uint4 count per source
  const int tid = static_cast<int>(blockIdx.y) * 256 + threadIdx.x;
  const int total_vec = vec_cols * 5;
  if (tid >= total_vec) return;
  const int which = tid / vec_cols;
  const int c = tid - which * vec_cols;
  const __half* sp =
      (which == 0) ? src0
                   : ((which == 1) ? src1
                                   : ((which == 2) ? src2
                                                   : ((which == 3) ? src3
                                                                   : src4)));
  const uint4 v =
      __ldg(reinterpret_cast<const uint4*>(sp + static_cast<size_t>(row) *
                                                    cols_per_src) +
            c);
  *(reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * cols_per_src * 5) +
    tid) = v;
}


template <int kHidden>
OnecatStatus launch_hc_rms_norm_fixed(const __half* xh, const __half* wh,
                                      __half* oh, int32_t total_streams,
                                      int32_t hc_count, float eps,
                                      bool per_branch_weight,
                                      cudaStream_t cu_stream) {
  constexpr unsigned kThreads = static_cast<unsigned>(kHidden / 8);
  if (per_branch_weight) {
    hc_rms_norm_fixed_kernel<kHidden, true>
        <<<static_cast<unsigned int>(total_streams), kThreads, 0, cu_stream>>>(
            xh, wh, oh, total_streams, hc_count, eps);
  } else {
    hc_rms_norm_fixed_kernel<kHidden, false>
        <<<static_cast<unsigned int>(total_streams), kThreads, 0, cu_stream>>>(
            xh, wh, oh, total_streams, hc_count, eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_rms_norm_fp16(fixed)");
}

template <int kHidden>
OnecatStatus launch_hc_combine_rms_norm_fixed(
    const __half* xr, const __half* bo, const __half* ci, const __half* nw,
    __half* oh, __half* on, int32_t total_streams, int32_t hc_count, float eps,
    bool per_branch_weight, cudaStream_t cu_stream) {
  constexpr unsigned kThreads = static_cast<unsigned>(kHidden / 8);
  if (per_branch_weight) {
    hc_combine_rms_norm_fixed_kernel<kHidden, true>
        <<<static_cast<unsigned int>(total_streams), kThreads, 0, cu_stream>>>(
            xr, bo, ci, nw, oh, on, total_streams, hc_count, eps);
  } else {
    hc_combine_rms_norm_fixed_kernel<kHidden, false>
        <<<static_cast<unsigned int>(total_streams), kThreads, 0, cu_stream>>>(
            xr, bo, ci, nw, oh, on, total_streams, hc_count, eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_combine_rms_norm_fp16(fixed)");
}

template <int kHidden>
OnecatStatus launch_hc_combine_rms_norm_inj_fixed(
    const __half* xr, const __half* bo, const __half* ci, const __half* nw,
    const __half* ni, __half* oh, __half* on, __half* oi, int32_t num_tokens,
    float eps, bool per_branch_weight, bool has_inj, cudaStream_t cu_stream) {
  constexpr unsigned kThreads = static_cast<unsigned>(kHidden / 8);
  const unsigned grid = static_cast<unsigned>(num_tokens);
  if (per_branch_weight && has_inj) {
    hc_combine_rms_norm_inj_fixed_kernel<kHidden, true, true>
        <<<grid, kThreads, 0, cu_stream>>>(xr, bo, ci, nw, ni, oh, on, oi,
                                           num_tokens, eps);
  } else if (per_branch_weight) {
    hc_combine_rms_norm_inj_fixed_kernel<kHidden, true, false>
        <<<grid, kThreads, 0, cu_stream>>>(xr, bo, ci, nw, ni, oh, on, oi,
                                           num_tokens, eps);
  } else if (has_inj) {
    hc_combine_rms_norm_inj_fixed_kernel<kHidden, false, true>
        <<<grid, kThreads, 0, cu_stream>>>(xr, bo, ci, nw, ni, oh, on, oi,
                                           num_tokens, eps);
  } else {
    hc_combine_rms_norm_inj_fixed_kernel<kHidden, false, false>
        <<<grid, kThreads, 0, cu_stream>>>(xr, bo, ci, nw, ni, oh, on, oi,
                                           num_tokens, eps);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_combine_rms_norm_inj_fp16(fixed)");
}

template <int kHidden>
OnecatStatus launch_hc_rms_norm_inj_fixed(const __half* x, const __half* nw,
                                          const __half* wi, __half* on,
                                          __half* oi, int32_t num_tokens,
                                          float eps, bool per_branch_weight,
                                          cudaStream_t cu_stream) {
  constexpr unsigned kThreads = static_cast<unsigned>(kHidden / 8);
  const unsigned grid = static_cast<unsigned>(num_tokens);
  if (per_branch_weight) {
    hc_rms_norm_inj_fixed_kernel<kHidden, true>
        <<<grid, kThreads, 0, cu_stream>>>(x, nw, wi, on, oi, num_tokens, eps);
  } else {
    hc_rms_norm_inj_fixed_kernel<kHidden, false>
        <<<grid, kThreads, 0, cu_stream>>>(x, nw, wi, on, oi, num_tokens, eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_rms_norm_inj_fp16(fixed)");
}

template <int kHd, int kLora>
OnecatStatus launch_hc_up_all4_gate_mix(
    const __half* lora, const __half* w_up, const __half* x_normed,
    __half* out_hidden, int32_t num_tokens, int dev_id,
    cudaStream_t cu_stream) {
  static bool s_carveout_set[16] = {};
  if (dev_id >= 0 && dev_id < 16 && !s_carveout_set[dev_id]) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(hc_up_all4_gate_mix_kernel<kHd, kLora>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_carveout_set[dev_id] = true;
    }
  }
  const dim3 grid(static_cast<unsigned int>(ceil_div<int32_t>(num_tokens, 64)),
                  static_cast<unsigned int>(kHd / 32));
  hc_up_all4_gate_mix_kernel<kHd, kLora><<<grid, 256, 0, cu_stream>>>(
      lora, w_up, x_normed, out_hidden, num_tokens);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_hc_up_mix");
}

}  // namespace

extern "C" {

OnecatStatus onecat_hc_rms_norm_fp16(const OnecatHcNormDesc* desc,
                                     OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_rms_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* x = desc->x;
  const void* weight = desc->weight;
  void* output = desc->output;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const float eps = desc->eps;
  const bool per_branch_weight = desc->per_branch_weight;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_rms_norm_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (x == nullptr || weight == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_hc_rms_norm_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_rms_norm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_streams = num_tokens * hc_count;
  const auto* xh = static_cast<const __half*>(x);
  const auto* wh = static_cast<const __half*>(weight);
  auto* oh = static_cast<__half*>(output);

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);

  if (aligned16 && hidden_size == 2048) {
    return launch_hc_rms_norm_fixed<2048>(xh, wh, oh, total_streams, hc_count,
                                          eps, per_branch_weight, cu_stream);
  }
  if (aligned16 && hidden_size == 2560) {
    return launch_hc_rms_norm_fixed<2560>(xh, wh, oh, total_streams, hc_count,
                                          eps, per_branch_weight, cu_stream);
  }

  const bool vec8 = ((hidden_size & 7) == 0) && aligned16;
  if (per_branch_weight) {
    if (vec8) {
      hc_rms_norm_generic_kernel<true, true>
          <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
              xh, wh, oh, total_streams, hc_count, hidden_size, eps);
    } else {
      hc_rms_norm_generic_kernel<true, false>
          <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
              xh, wh, oh, total_streams, hc_count, hidden_size, eps);
    }
  } else {
    if (vec8) {
      hc_rms_norm_generic_kernel<false, true>
          <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
              xh, wh, oh, total_streams, hc_count, hidden_size, eps);
    } else {
      hc_rms_norm_generic_kernel<false, false>
          <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
              xh, wh, oh, total_streams, hc_count, hidden_size, eps);
    }
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_rms_norm_fp16");
}

OnecatStatus onecat_silu_scale_fp16(const void* x, void* output, int64_t numel,
                                    float scale, OnecatStream stream) {
  if (numel < 0) {
    onecat::detail::set_last_error("onecat_silu_scale_fp16: negative numel");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  if (x == nullptr || output == nullptr) {
    onecat::detail::set_last_error("onecat_silu_scale_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_silu_scale_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = (numel >= 8) &&
                    ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
  const int threads = 256;
  const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<int64_t>(ceil_div<int64_t>(work, threads), 65535));
  if (vec8) {
    silu_scale_fp16_kernel<true><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const __half*>(x), static_cast<__half*>(output), numel,
        scale);
  } else {
    silu_scale_fp16_kernel<false><<<blocks, threads, 0, cu_stream>>>(
        static_cast<const __half*>(x), static_cast<__half*>(output), numel,
        scale);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_silu_scale_fp16");
}

OnecatStatus onecat_hc_mix_epilogue_fp16(const void* x_normed,
                                         const void* gate_logits,
                                         void* out_mixed, int32_t num_tokens,
                                         int32_t hc_count, int32_t hidden_size,
                                         OnecatStream stream) {
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_mix_epilogue_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (x_normed == nullptr || gate_logits == nullptr || out_mixed == nullptr) {
    onecat::detail::set_last_error("onecat_hc_mix_epilogue_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_mix_epilogue_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x_normed) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(gate_logits) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(out_mixed) & 15u) == 0u);
  if (vec8 && hidden_size == 2560) {
    hc_mix_epilogue_fp16_kernel<true, 320>
        <<<static_cast<unsigned int>(num_tokens), 320, 0, cu_stream>>>(
            static_cast<const __half*>(x_normed),
            static_cast<const __half*>(gate_logits),
            static_cast<__half*>(out_mixed), num_tokens, hc_count, hidden_size);
  } else if (vec8) {
    hc_mix_epilogue_fp16_kernel<true, 256>
        <<<static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_normed),
            static_cast<const __half*>(gate_logits),
            static_cast<__half*>(out_mixed), num_tokens, hc_count, hidden_size);
  } else {
    hc_mix_epilogue_fp16_kernel<false, 256>
        <<<static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_normed),
            static_cast<const __half*>(gate_logits),
            static_cast<__half*>(out_mixed), num_tokens, hc_count, hidden_size);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_mix_epilogue_fp16");
}

OnecatStatus onecat_hc_combine_fp16(const OnecatHcCombineDesc* desc,
                                    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_combine_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* x_residual = desc->x_residual;
  const void* block_out = desc->block_out;
  const void* inj_logits = desc->inj_logits;
  void* out_hyper = desc->out_hyper;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (x_residual == nullptr || block_out == nullptr || inj_logits == nullptr ||
      out_hyper == nullptr) {
    onecat::detail::set_last_error("onecat_hc_combine_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_combine_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x_residual) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(out_hyper) & 15u) == 0u);
  if (vec8 && hidden_size == 2560) {
    hc_combine_fp16_kernel<true, 320>
        <<<static_cast<unsigned int>(num_tokens), 320, 0, cu_stream>>>(
            static_cast<const __half*>(x_residual),
            static_cast<const __half*>(block_out),
            static_cast<const __half*>(inj_logits),
            static_cast<__half*>(out_hyper), num_tokens, hc_count, hidden_size);
  } else if (vec8) {
    hc_combine_fp16_kernel<true, 256>
        <<<static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_residual),
            static_cast<const __half*>(block_out),
            static_cast<const __half*>(inj_logits),
            static_cast<__half*>(out_hyper), num_tokens, hc_count, hidden_size);
  } else {
    hc_combine_fp16_kernel<false, 256>
        <<<static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_residual),
            static_cast<const __half*>(block_out),
            static_cast<const __half*>(inj_logits),
            static_cast<__half*>(out_hyper), num_tokens, hc_count, hidden_size);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_combine_fp16");
}

OnecatStatus onecat_hc_combine_rms_norm_fp16(const OnecatHcCombineDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_combine_rms_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* x_residual = desc->x_residual;
  const void* block_out = desc->block_out;
  const void* inj_logits = desc->inj_logits;
  const void* norm_w = desc->norm_w;
  void* out_hyper = desc->out_hyper;
  void* out_normed = desc->out_normed;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const float eps = desc->eps;
  const bool per_branch_weight = desc->per_branch_weight;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_rms_norm_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (x_residual == nullptr || block_out == nullptr || inj_logits == nullptr ||
      norm_w == nullptr || out_hyper == nullptr || out_normed == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_rms_norm_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_combine_rms_norm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_streams = num_tokens * hc_count;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(x_residual) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_hyper) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_normed) & 15u) == 0u);
  const auto* xr = static_cast<const __half*>(x_residual);
  const auto* bo = static_cast<const __half*>(block_out);
  const auto* ci = static_cast<const __half*>(inj_logits);
  const auto* nw = static_cast<const __half*>(norm_w);
  auto* oh = static_cast<__half*>(out_hyper);
  auto* on = static_cast<__half*>(out_normed);
  if (aligned16 && hidden_size == 2048) {
    return launch_hc_combine_rms_norm_fixed<2048>(
        xr, bo, ci, nw, oh, on, total_streams, hc_count, eps, per_branch_weight,
        cu_stream);
  }
  if (aligned16 && hidden_size == 2560) {
    return launch_hc_combine_rms_norm_fixed<2560>(
        xr, bo, ci, nw, oh, on, total_streams, hc_count, eps, per_branch_weight,
        cu_stream);
  }
  if (per_branch_weight) {
    onecat::sm70::hc_detail::hc_combine_rms_norm_generic_kernel<true>
        <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, oh, on, total_streams, hc_count, hidden_size, eps);
  } else {
    onecat::sm70::hc_detail::hc_combine_rms_norm_generic_kernel<false>
        <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, oh, on, total_streams, hc_count, hidden_size, eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_combine_rms_norm_fp16(generic)");
}

OnecatStatus onecat_hc_down_silu_inj(const void* x_normed, const void* w_down,
                                     const void* w_inj, void* out_lora,
                                     void* out_inj, int32_t num_tokens,
                                     OnecatStream stream) {
  if (num_tokens < 0) {
    onecat::detail::set_last_error("onecat_hc_down_silu_inj: negative tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (x_normed == nullptr || w_down == nullptr || out_lora == nullptr) {
    onecat::detail::set_last_error("onecat_hc_down_silu_inj: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_down_silu_inj");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t lora_dim = 256;
  const int32_t hc_count = 4;
  const int32_t total_cols = 8192;
  const bool has_inj = (w_inj != nullptr && out_inj != nullptr);
  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>(lora_dim + (has_inj ? hc_count : 0)));
  onecat::sm70::hc_detail::hc_down_silu_inj_generic_kernel<<<grid, 256, 0,
                                                             cu_stream>>>(
      static_cast<const __half*>(x_normed), static_cast<const __half*>(w_down),
      static_cast<const __half*>(w_inj), static_cast<__half*>(out_lora),
      static_cast<__half*>(out_inj), num_tokens, total_cols, lora_dim,
      hc_count);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_down_silu_inj");
}

OnecatStatus onecat_hc_up_mix(const void* lora, const void* w_up,
                              const void* x_normed, void* out_hidden,
                              int32_t num_tokens, OnecatStream stream) {
  if (num_tokens < 0) {
    onecat::detail::set_last_error("onecat_hc_up_mix: negative tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (lora == nullptr || w_up == nullptr || x_normed == nullptr ||
      out_hidden == nullptr) {
    onecat::detail::set_last_error("onecat_hc_up_mix: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_hc_up_mix");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(lora) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_up) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x_normed) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_hidden) & 15u) == 0u);
  if (aligned16) {
    return launch_hc_up_all4_gate_mix<2048, 256>(
        static_cast<const __half*>(lora), static_cast<const __half*>(w_up),
        static_cast<const __half*>(x_normed), static_cast<__half*>(out_hidden),
        num_tokens, dev_id, cu_stream);
  }
  const dim3 grid(static_cast<unsigned>(num_tokens),
                  static_cast<unsigned>(ceil_div<int32_t>(2048, 256)));
  onecat::sm70::hc_detail::hc_up_mix_generic_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(lora), static_cast<const __half*>(w_up),
      static_cast<const __half*>(x_normed), static_cast<__half*>(out_hidden),
      num_tokens, 2048, 256, 4);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_up_mix(generic)");
}

OnecatStatus onecat_concat_5way_fp16(const OnecatConcat5WayDesc* desc,
                                     OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_concat_5way_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_rows = desc->num_rows;
  const int32_t cols_per_src = desc->cols_per_src;
  if (num_rows < 0 || cols_per_src <= 0 || (cols_per_src & 7) != 0) {
    onecat::detail::set_last_error("onecat_concat_5way_fp16: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  if (desc->src0 == nullptr || desc->src1 == nullptr || desc->src2 == nullptr ||
      desc->src3 == nullptr || desc->src4 == nullptr || desc->dst == nullptr) {
    onecat::detail::set_last_error("onecat_concat_5way_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_concat_5way_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int total_vec = (cols_per_src >> 3) * 5;
  const dim3 grid(static_cast<unsigned>(num_rows),
                  static_cast<unsigned>(ceil_div(total_vec, 256)));
  concat_5way_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->src0),
      static_cast<const __half*>(desc->src1),
      static_cast<const __half*>(desc->src2),
      static_cast<const __half*>(desc->src3),
      static_cast<const __half*>(desc->src4),
      static_cast<__half*>(desc->dst), num_rows, cols_per_src);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_concat_5way_fp16");
}

OnecatStatus onecat_hc_combine_rms_norm_inj_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_rms_norm_inj_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const float eps = desc->eps;
  const bool per_branch_weight = desc->per_branch_weight;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_rms_norm_inj_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  const bool has_inj =
      (desc->next_w_inj != nullptr && desc->out_next_inj != nullptr);
  if (desc->x_residual == nullptr || desc->block_out == nullptr ||
      desc->inj_logits == nullptr || desc->norm_w == nullptr ||
      desc->out_hyper == nullptr || desc->out_normed == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_combine_rms_norm_inj_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_combine_rms_norm_inj_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* xr = static_cast<const __half*>(desc->x_residual);
  const auto* bo = static_cast<const __half*>(desc->block_out);
  const auto* ci = static_cast<const __half*>(desc->inj_logits);
  const auto* nw = static_cast<const __half*>(desc->norm_w);
  const auto* ni = static_cast<const __half*>(desc->next_w_inj);
  auto* oh = static_cast<__half*>(desc->out_hyper);
  auto* on = static_cast<__half*>(desc->out_normed);
  auto* oi = static_cast<__half*>(desc->out_next_inj);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(nw) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(oh) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(on) & 15u) == 0u) &&
                         (!has_inj || ((reinterpret_cast<uintptr_t>(ni) & 15u) == 0u));
  if (hc_count == 4 && aligned16 && hidden_size == 2048) {
    return launch_hc_combine_rms_norm_inj_fixed<2048>(
        xr, bo, ci, nw, ni, oh, on, oi, num_tokens, eps, per_branch_weight,
        has_inj, cu_stream);
  }
  if (hc_count == 4 && aligned16 && hidden_size == 2560) {
    return launch_hc_combine_rms_norm_inj_fixed<2560>(
        xr, bo, ci, nw, ni, oh, on, oi, num_tokens, eps, per_branch_weight,
        has_inj, cu_stream);
  }
  if (per_branch_weight && has_inj) {
    onecat::sm70::hc_detail::hc_combine_rms_norm_inj_generic_kernel<true, true>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, ni, oh, on, oi, num_tokens, hc_count, hidden_size,
            eps);
  } else if (per_branch_weight) {
    onecat::sm70::hc_detail::hc_combine_rms_norm_inj_generic_kernel<true, false>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, ni, oh, on, oi, num_tokens, hc_count, hidden_size,
            eps);
  } else if (has_inj) {
    onecat::sm70::hc_detail::hc_combine_rms_norm_inj_generic_kernel<false, true>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, ni, oh, on, oi, num_tokens, hc_count, hidden_size,
            eps);
  } else {
    onecat::sm70::hc_detail::hc_combine_rms_norm_inj_generic_kernel<false, false>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xr, bo, ci, nw, ni, oh, on, oi, num_tokens, hc_count, hidden_size,
            eps);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_combine_rms_norm_inj_fp16(generic)");
}

OnecatStatus onecat_hc_rms_norm_inj_fp16(const OnecatHcNormDesc* desc,
                                         OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_rms_norm_inj_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const float eps = desc->eps;
  const bool per_branch_weight = desc->per_branch_weight;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_hc_rms_norm_inj_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (desc->x == nullptr || desc->weight == nullptr || desc->w_inj == nullptr ||
      desc->output == nullptr || desc->out_inj == nullptr) {
    onecat::detail::set_last_error("onecat_hc_rms_norm_inj_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_rms_norm_inj_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->weight) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->w_inj) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->output) & 15u) == 0u);
  const auto* xh = static_cast<const __half*>(desc->x);
  const auto* nw = static_cast<const __half*>(desc->weight);
  const auto* wi = static_cast<const __half*>(desc->w_inj);
  auto* on = static_cast<__half*>(desc->output);
  auto* oi = static_cast<__half*>(desc->out_inj);
  if (hc_count == 4 && aligned16 && hidden_size == 2048) {
    return launch_hc_rms_norm_inj_fixed<2048>(
        xh, nw, wi, on, oi, num_tokens, eps, per_branch_weight, cu_stream);
  }
  if (hc_count == 4 && aligned16 && hidden_size == 2560) {
    return launch_hc_rms_norm_inj_fixed<2560>(
        xh, nw, wi, on, oi, num_tokens, eps, per_branch_weight, cu_stream);
  }
  if (per_branch_weight) {
    onecat::sm70::hc_detail::hc_rms_norm_inj_generic_kernel<true>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xh, nw, wi, on, oi, num_tokens, hc_count, hidden_size, eps);
  } else {
    onecat::sm70::hc_detail::hc_rms_norm_inj_generic_kernel<false>
        <<<static_cast<unsigned>(num_tokens), 256, 0, cu_stream>>>(
            xh, nw, wi, on, oi, num_tokens, hc_count, hidden_size, eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_rms_norm_inj_fp16(generic)");
}


}  // extern "C"
