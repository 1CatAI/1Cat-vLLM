// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Qwen4 PLE Gate/Norm/Dilated-Conv & GDN Sigmoid Gate (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

namespace {

using onecat::sm70::hc_detail::block_reduce_sum_256;
using onecat::sm70::hc_detail::ceil_div;
using onecat::sm70::hc_detail::fast_sigmoid_f32;
using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::silu_f32;
using onecat::sm70::hc_detail::unpack_u4_to_f32x8;
using onecat::sm70::hc_detail::warp_reduce_sum;

// ============================================================================
// 4b. Qwen4 GDN Sigmoid Output-Gate Epilogue (output_gate_type = "sigmoid")
//     Exact conversion from onecat_gdn_forward(z=1.0) -> RMSNorm(o)*sigmoid(z):
//     out[i] = out[i] * (1.0 / silu(1.0)) * sigmoid(z[i])
// ============================================================================

template <bool kVec8>
__global__ __launch_bounds__(256, 4) void qwen4_gdn_sigmoid_gate_fp16_kernel(
    __half* __restrict__ out_inout, const __half* __restrict__ z,
    int64_t numel) {
  // 1.0 / silu(1.0) = 1.0 + exp(-1.0) = 1.3678794411714423f (exact!)
  constexpr float kInvSilu1 = 1.3678794411714423f;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  if constexpr (kVec8) {
    const int64_t vec_n = numel >> 3;
    uint4* ov = reinterpret_cast<uint4*>(out_inout);
    const uint4* zv = reinterpret_cast<const uint4*>(z);
    for (int64_t i = tid; i < vec_n; i += stride) {
      const uint4 o_raw = ov[i];
      const uint4 z_raw = __ldg(zv + i);
      float o0, o1, o2, o3, o4, o5, o6, o7;
      float z0, z1, z2, z3, z4, z5, z6, z7;
      unpack_u4_to_f32x8(o_raw, o0, o1, o2, o3, o4, o5, o6, o7);
      unpack_u4_to_f32x8(z_raw, z0, z1, z2, z3, z4, z5, z6, z7);
      ov[i] = pack_f32x8_to_u4((o0 * kInvSilu1) * fast_sigmoid_f32(z0),
                               (o1 * kInvSilu1) * fast_sigmoid_f32(z1),
                               (o2 * kInvSilu1) * fast_sigmoid_f32(z2),
                               (o3 * kInvSilu1) * fast_sigmoid_f32(z3),
                               (o4 * kInvSilu1) * fast_sigmoid_f32(z4),
                               (o5 * kInvSilu1) * fast_sigmoid_f32(z5),
                               (o6 * kInvSilu1) * fast_sigmoid_f32(z6),
                               (o7 * kInvSilu1) * fast_sigmoid_f32(z7));
    }
    const int64_t tail_base = vec_n << 3;
    for (int64_t i = tail_base + tid; i < numel; i += stride) {
      const float o = __half2float(out_inout[i]) * kInvSilu1;
      const float zv_s = __half2float(__ldg(z + i));
      out_inout[i] = __float2half_rn(o * fast_sigmoid_f32(zv_s));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      const float o = __half2float(out_inout[i]) * kInvSilu1;
      const float zv_s = __half2float(__ldg(z + i));
      out_inout[i] = __float2half_rn(o * fast_sigmoid_f32(zv_s));
    }
  }
}

// ============================================================================
// 5. Qwen4 Layer-1 PLE Gate + Value Multiply (Exact ple_layer.py:3369-3371)
//    dot[t, c] = sum_d(key[t, c, d] * query[t, c, d]) / sqrt(H)
//    gate[t, c] = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//    out_gated[t, c, d] = gate[t, c] * value[t, d]
// ============================================================================

template <bool kVec8>
__global__ __launch_bounds__(256, 4) void qwen4_ple_gate_mul_fp16_kernel(
    const __half* __restrict__ key, const __half* __restrict__ query,
    const __half* __restrict__ value, __half* __restrict__ out_gated,
    int32_t total_streams, int32_t hc_count, int32_t hidden_size,
    float inv_sqrt_h) {
  __shared__ float s_reduce[8];

  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= total_streams) {
    return;
  }
  const int32_t tok = stream_idx / hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t stream_off = static_cast<int64_t>(stream_idx) * hidden_size;
  const int64_t val_off = static_cast<int64_t>(tok) * hidden_size;

  float dot = 0.0f;
  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    const uint4* kv_ptr = reinterpret_cast<const uint4*>(key + stream_off);
    const uint4* qv_ptr = reinterpret_cast<const uint4*>(query + stream_off);
    for (int32_t i = tid; i < vec_n; i += 256) {
      const uint4 kv = __ldg(kv_ptr + i);
      const uint4 qv = __ldg(qv_ptr + i);
      float k0, k1, k2, k3, k4, k5, k6, k7;
      float q0, q1, q2, q3, q4, q5, q6, q7;
      unpack_u4_to_f32x8(kv, k0, k1, k2, k3, k4, k5, k6, k7);
      unpack_u4_to_f32x8(qv, q0, q1, q2, q3, q4, q5, q6, q7);
      dot = fmaf(k0, q0, fmaf(k1, q1, fmaf(k2, q2, fmaf(k3, q3, dot))));
      dot = fmaf(k4, q4, fmaf(k5, q5, fmaf(k6, q6, fmaf(k7, q7, dot))));
    }
  } else {
    const __half* k_row = key + stream_off;
    const __half* q_row = query + stream_off;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      dot = fmaf(__half2float(__ldg(k_row + d)), __half2float(__ldg(q_row + d)),
                 dot);
    }
  }

  const float raw_gate = block_reduce_sum_256(dot, s_reduce) * inv_sqrt_h;
  const float sign_v =
      (raw_gate > 0.0f) ? 1.0f : ((raw_gate < 0.0f) ? -1.0f : 0.0f);
  const float gate =
      fast_sigmoid_f32(sign_v * sqrtf(fmaxf(fabsf(raw_gate), 1.0e-6f)));

  if constexpr (kVec8) {
    const int32_t vec_n = hidden_size >> 3;
    const uint4* vv_ptr = reinterpret_cast<const uint4*>(value + val_off);
    uint4* ov_ptr = reinterpret_cast<uint4*>(out_gated + stream_off);
    for (int32_t i = tid; i < vec_n; i += 256) {
      const uint4 vv = __ldg(vv_ptr + i);
      float v0, v1, v2, v3, v4, v5, v6, v7;
      unpack_u4_to_f32x8(vv, v0, v1, v2, v3, v4, v5, v6, v7);
      ov_ptr[i] = pack_f32x8_to_u4(gate * v0, gate * v1, gate * v2, gate * v3,
                                   gate * v4, gate * v5, gate * v6, gate * v7);
    }
  } else {
    const __half* v_row = value + val_off;
    __half* o_row = out_gated + stream_off;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      o_row[d] = __float2half_rn(gate * __half2float(__ldg(v_row + d)));
    }
  }
}

// ============================================================================
// 6. Qwen4 Layer-1 PLE Dilated Causal Conv1D (dilation=3, kernel=4, state=9)
//    + SiLU + Residual Add: hyper_inout += gated_value + silu(conv_out)
// ============================================================================

__global__ __launch_bounds__(256, 4) void qwen4_ple_dilated_conv_decode_kernel(
    const __half* __restrict__ conv_in, const __half* __restrict__ gated_value,
    const __half* __restrict__ conv_weight,  // [channels, 4]
    __half* __restrict__ conv_state,         // [max_slots, channels, 9]
    const int32_t* __restrict__ state_slots, __half* __restrict__ hyper_inout,
    int32_t num_seqs, int32_t channels) {
  constexpr int kStateLen = 9;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t ch = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (ch >= channels || seq >= num_seqs) {
    return;
  }

  const int32_t slot = __ldg(state_slots + seq);
  const int64_t tok_off = static_cast<int64_t>(seq) * channels + ch;
  const float x_cur = __half2float(__ldg(conv_in + tok_off));
  const float gv = __half2float(__ldg(gated_value + tok_off));
  const float h_in = __half2float(__ldg(hyper_inout + tok_off));

  if (slot < 0) {
    hyper_inout[tok_off] = __float2half_rn(h_in + gv);
    return;
  }

  const __half* w_ptr = conv_weight + static_cast<int64_t>(ch) * 4;
  const float w0 = __half2float(__ldg(w_ptr + 0));
  const float w1 = __half2float(__ldg(w_ptr + 1));
  const float w2 = __half2float(__ldg(w_ptr + 2));
  const float w3 = __half2float(__ldg(w_ptr + 3));

  __half* st =
      conv_state + (static_cast<int64_t>(slot) * channels + ch) * kStateLen;
  const __half s0 = st[0];
  const __half s1 = st[1];
  const __half s2 = st[2];
  const __half s3 = st[3];
  const __half s4 = st[4];
  const __half s5 = st[5];
  const __half s6 = st[6];
  const __half s7 = st[7];
  const __half s8 = st[8];

  const float acc =
      fmaf(w0, __half2float(s0),
           fmaf(w1, __half2float(s3), fmaf(w2, __half2float(s6), w3 * x_cur)));
  const float c_out = silu_f32(acc);
  hyper_inout[tok_off] = __float2half_rn(h_in + gv + c_out);

  st[0] = s1;
  st[1] = s2;
  st[2] = s3;
  st[3] = s4;
  st[4] = s5;
  st[5] = s6;
  st[6] = s7;
  st[7] = s8;
  st[8] = __float2half_rn(x_cur);
}

// General multi-token kernel: parallel across channels AND tokens for fast 8K
// prefill. Runs before state update (reads conv_state read-only!).
__global__ __launch_bounds__(256, 4) void qwen4_ple_dilated_conv_general_kernel(
    const __half* __restrict__ conv_in, const __half* __restrict__ gated_value,
    const __half* __restrict__ conv_weight,  // [channels, 4]
    const __half* __restrict__ conv_state,   // [max_slots, channels, 9]
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    __half* __restrict__ hyper_inout, int32_t num_seqs, int32_t num_tokens,
    int32_t channels) {
  constexpr int kStateLen = 9;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t ch = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (ch >= channels || tok >= num_tokens) {
    return;
  }

  // Binary search sequence owning `tok`.
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (__ldg(query_start_loc + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t seq = lo;
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t local_pos = tok - seq_start;
  const int32_t slot = __ldg(state_slots + seq);

  const int64_t tok_off = static_cast<int64_t>(tok) * channels + ch;
  const float gv = __half2float(__ldg(gated_value + tok_off));
  const float h_in = __half2float(__ldg(hyper_inout + tok_off));
  if (slot < 0) {
    hyper_inout[tok_off] = __float2half_rn(h_in + gv);
    return;
  }

  const __half* w_ptr = conv_weight + static_cast<int64_t>(ch) * 4;
  const float w0 = __half2float(__ldg(w_ptr + 0));
  const float w1 = __half2float(__ldg(w_ptr + 1));
  const float w2 = __half2float(__ldg(w_ptr + 2));
  const float w3 = __half2float(__ldg(w_ptr + 3));

  const __half* st =
      conv_state + (static_cast<int64_t>(slot) * channels + ch) * kStateLen;

  // Tap at history[local_pos + tap*3] where history[0..8]=st[0..8],
  // history[9+p]=conv_in[seq_start+p].
  auto load_hist = [&](int32_t h_idx) -> float {
    if (h_idx < kStateLen) {
      return __half2float(__ldg(st + h_idx));
    }
    const int32_t src_tok = seq_start + (h_idx - kStateLen);
    return __half2float(
        __ldg(conv_in + static_cast<int64_t>(src_tok) * channels + ch));
  };

  const float x0 = load_hist(local_pos + 0);
  const float x1 = load_hist(local_pos + 3);
  const float x2 = load_hist(local_pos + 6);
  const float x3 = __half2float(__ldg(conv_in + tok_off));

  const float acc = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
  hyper_inout[tok_off] = __float2half_rn(h_in + gv + silu_f32(acc));
}

// Updates conv_state after multi-token prefill/verify (supports optional
// per-token out_state_slots).
__global__
__launch_bounds__(256, 4) void qwen4_ple_dilated_conv_update_state_kernel(
    const __half* __restrict__ conv_in,
    __half* __restrict__ conv_state,  // [max_slots, channels, 9]
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,  // Optional [num_tokens]
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t channels) {
  constexpr int kStateLen = 9;
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t ch = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
  if (ch >= channels || seq >= num_seqs) {
    return;
  }

  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) {
    return;
  }
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0) {
    return;
  }

  __half* in_st =
      conv_state + (static_cast<int64_t>(in_slot) * channels + ch) * kStateLen;
  // Snapshot initial 9 state elements into scalar registers (zero lmem!).
  const __half o0 = in_st[0], o1 = in_st[1], o2 = in_st[2];
  const __half o3 = in_st[3], o4 = in_st[4], o5 = in_st[5];
  const __half o6 = in_st[6], o7 = in_st[7], o8 = in_st[8];

  auto read_old = [&](int32_t idx) -> __half {
    switch (idx) {
      case 0:
        return o0;
      case 1:
        return o1;
      case 2:
        return o2;
      case 3:
        return o3;
      case 4:
        return o4;
      case 5:
        return o5;
      case 6:
        return o6;
      case 7:
        return o7;
      default:
        return o8;
    }
  };

  if (out_state_slots == nullptr) {
    // In-place update for seq's committed slot: last 9 elements of [old(9),
    // seq_in(seq_len)].
#pragma unroll
    for (int32_t k = 0; k < kStateLen; ++k) {
      const int32_t h_idx = seq_len + k;
      if (h_idx < kStateLen) {
        in_st[k] = read_old(h_idx);
      } else {
        const int32_t src_tok = seq_start + (h_idx - kStateLen);
        in_st[k] =
            __ldg(conv_in + static_cast<int64_t>(src_tok) * channels + ch);
      }
    }
  } else {
    // Speculative verify: write per-token candidate state into
    // out_state_slots[tok].
    for (int32_t step = 0; step < seq_len; ++step) {
      const int32_t tok = seq_start + step;
      const int32_t dst_slot = __ldg(out_state_slots + tok);
      if (dst_slot < 0) {
        continue;
      }
      __half* dst_st =
          conv_state +
          (static_cast<int64_t>(dst_slot) * channels + ch) * kStateLen;
      const int32_t prefix_len = step + 1;
#pragma unroll
      for (int32_t k = 0; k < kStateLen; ++k) {
        const int32_t h_idx = prefix_len + k;
        if (h_idx < kStateLen) {
          dst_st[k] = read_old(h_idx);
        } else {
          const int32_t src_tok = seq_start + (h_idx - kStateLen);
          dst_st[k] =
              __ldg(conv_in + static_cast<int64_t>(src_tok) * channels + ch);
        }
      }
    }
  }
}

// Fused speculative verify PLE dilated conv + out_state_slots update in 1 CTA
// launch (128 threads/CTA -> 64 CTAs on H=8192 for C=1, loads w[0..3] and
// in_state[0..8] ONCE per sequence instead of per token + eliminates 1 launch).
__global__
__launch_bounds__(128, 4) void qwen4_ple_dilated_conv_verify_fused_kernel(
    const __half* __restrict__ conv_in, const __half* __restrict__ gated_value,
    const __half* __restrict__ conv_weight, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc,
    __half* __restrict__ hyper_inout, int32_t num_seqs, int32_t channels) {
  constexpr int kStateLen = 9;
  const int32_t ch = static_cast<int32_t>(blockIdx.x) * 128 + threadIdx.x;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  if (ch >= channels || seq >= num_seqs) {
    return;
  }

  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0) {
    return;
  }

  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) {
    for (int32_t step = 0; step < seq_len; ++step) {
      const int64_t tok_off =
          static_cast<int64_t>(seq_start + step) * channels + ch;
      const float gv = __half2float(__ldg(gated_value + tok_off));
      const float h_in = __half2float(__ldg(hyper_inout + tok_off));
      hyper_inout[tok_off] = __float2half_rn(h_in + gv);
    }
    return;
  }

  // Load 4 half weights via single 64-bit coalesced load (ch * 4 halves = 8B).
  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(
      conv_weight + static_cast<int64_t>(ch) * 4));
  const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wu.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wu.y));
  const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

  const __half* in_st =
      conv_state + (static_cast<int64_t>(in_slot) * channels + ch) * kStateLen;
  // Snapshot initial 9 state elements into scalar registers (zero lmem).
  const __half o0 = __ldg(in_st + 0), o1 = __ldg(in_st + 1),
               o2 = __ldg(in_st + 2);
  const __half o3 = __ldg(in_st + 3), o4 = __ldg(in_st + 4),
               o5 = __ldg(in_st + 5);
  const __half o6 = __ldg(in_st + 6), o7 = __ldg(in_st + 7),
               o8 = __ldg(in_st + 8);

  auto read_old = [&](int32_t idx) -> __half {
    switch (idx) {
      case 0:
        return o0;
      case 1:
        return o1;
      case 2:
        return o2;
      case 3:
        return o3;
      case 4:
        return o4;
      case 5:
        return o5;
      case 6:
        return o6;
      case 7:
        return o7;
      default:
        return o8;
    }
  };

  auto load_hist_h = [&](int32_t h_idx) -> __half {
    if (h_idx < kStateLen) {
      return read_old(h_idx);
    }
    const int32_t src_tok = seq_start + (h_idx - kStateLen);
    return __ldg(conv_in + static_cast<int64_t>(src_tok) * channels + ch);
  };

  for (int32_t step = 0; step < seq_len; ++step) {
    const int32_t tok = seq_start + step;
    const int64_t tok_off = static_cast<int64_t>(tok) * channels + ch;
    const float gv = __half2float(__ldg(gated_value + tok_off));
    const float h_in = __half2float(__ldg(hyper_inout + tok_off));
    const __half x3_h = __ldg(conv_in + tok_off);
    const float x0 = __half2float(load_hist_h(step + 0));
    const float x1 = __half2float(load_hist_h(step + 3));
    const float x2 = __half2float(load_hist_h(step + 6));
    const float x3 = __half2float(x3_h);
    const float acc = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
    hyper_inout[tok_off] = __float2half_rn(h_in + gv + silu_f32(acc));

    const int32_t dst_slot = __ldg(out_state_slots + tok);
    if (dst_slot >= 0) {
      __half* dst_st =
          conv_state +
          (static_cast<int64_t>(dst_slot) * channels + ch) * kStateLen;
      const int32_t prefix_len = step + 1;
#pragma unroll
      for (int32_t k = 0; k < kStateLen; ++k) {
        const int32_t h_idx = prefix_len + k;
        dst_st[k] = (h_idx == kStateLen + step) ? x3_h : load_hist_h(h_idx);
      }
    }
  }
}


// ============================================================================
// 11. Fused Layer-1 PLE Gate + Key/Query/Conv RMSNorm (H=2048, HC=4)
//     Absorbed from v1.6.1 qwen38_ple_spec_sm70.cu. Replaces 4 separate
//     kernels (norm_key + norm_query + ple_gate_mul + norm_conv) in 1 pass.
// ============================================================================

__global__ __launch_bounds__(256, 3) void qwen4_ple_gate_norm_h2048_kernel(
    const __half* __restrict__ key_in, const __half* __restrict__ hidden_states,
    const __half* __restrict__ val_in, const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_conv_w,
    __half* __restrict__ gated_value_out, __half* __restrict__ normalized_out,
    float eps) {
  constexpr int kHd = 2048;
  constexpr int kWarps = 8;
  constexpr float kInvHd = 1.0f / 2048.0f;
  constexpr float kSqrtHd = 45.254833995939045f;

  const int row = static_cast<int>(blockIdx.x);  // 0..M-1
  const int b = static_cast<int>(blockIdx.y);    // 0..3
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 8;
  const size_t hb_off = (static_cast<size_t>(row) * 4 + b) * kHd + c0;
  const size_t w_off = static_cast<size_t>(b) * kHd + c0;

  const uint4 kv = __ldg(reinterpret_cast<const uint4*>(key_in + hb_off));
  const uint4 qv =
      __ldg(reinterpret_cast<const uint4*>(hidden_states + hb_off));
  const uint4 vv = __ldg(reinterpret_cast<const uint4*>(
      val_in + static_cast<size_t>(row) * kHd + c0));
  const uint4 nkw_v = __ldg(reinterpret_cast<const uint4*>(norm_key_w + w_off));
  const uint4 nqw_v =
      __ldg(reinterpret_cast<const uint4*>(norm_query_w + w_off));
  const uint4 ncw_v =
      __ldg(reinterpret_cast<const uint4*>(norm_conv_w + w_off));

  const auto* kh = reinterpret_cast<const __half*>(&kv);
  const auto* qh = reinterpret_cast<const __half*>(&qv);
  const auto* vh = reinterpret_cast<const __half*>(&vv);
  const auto* nkw = reinterpret_cast<const __half*>(&nkw_v);
  const auto* nqw = reinterpret_cast<const __half*>(&nqw_v);
  const auto* ncw = reinterpret_cast<const __half*>(&ncw_v);

  float kf[8], qf[8];
  float ksq = 0.0f, qsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    kf[j] = __half2float(kh[j]);
    qf[j] = __half2float(qh[j]);
    ksq = fmaf(kf[j], kf[j], ksq);
    qsq = fmaf(qf[j], qf[j], qsq);
  }
  ksq = warp_reduce_sum(ksq);
  qsq = warp_reduce_sum(qsq);

  __shared__ float s_red[2][kWarps];
  __shared__ float s_scalars[3];
  if (lane == 0) {
    s_red[0][warp] = ksq;
    s_red[1][warp] = qsq;
  }
  __syncthreads();
  if (tid == 0) {
    float tk = 0.0f, tq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tk += s_red[0][w];
      tq += s_red[1][w];
    }
    s_scalars[0] = rsqrtf(tk * kInvHd + eps);
    s_scalars[1] = rsqrtf(tq * kInvHd + eps);
  }
  __syncthreads();

  const float inv_k = s_scalars[0];
  const float inv_q = s_scalars[1];
  float dot = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float kn = __half2float(__float2half_rn(
        kf[j] * inv_k * (1.0f + __half2float(nkw[j]))));
    const float qn = __half2float(__float2half_rn(
        qf[j] * inv_q * (1.0f + __half2float(nqw[j]))));
    dot = fmaf(kn, qn, dot);
  }
  dot = warp_reduce_sum(dot);
  if (lane == 0) s_red[0][warp] = dot;
  __syncthreads();
  if (tid == 0) {
    float tdot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tdot += s_red[0][w];
    const float raw_gate = tdot / kSqrtHd;
    const float sign_v =
        (raw_gate > 0.0f) ? 1.0f : ((raw_gate < 0.0f) ? -1.0f : 0.0f);
    s_scalars[2] =
        fast_sigmoid_f32(sign_v * sqrtf(fmaxf(fabsf(raw_gate), 1.0e-6f)));
  }
  __syncthreads();

  const float gate = s_scalars[2];
  __half gv_h[8];
  float gv_f[8];
  float gvsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    gv_h[j] = __float2half_rn(gate * __half2float(vh[j]));
    gv_f[j] = __half2float(gv_h[j]);
    gvsq = fmaf(gv_f[j], gv_f[j], gvsq);
  }
  *reinterpret_cast<uint4*>(gated_value_out + hb_off) =
      *reinterpret_cast<const uint4*>(gv_h);

  gvsq = warp_reduce_sum(gvsq);
  if (lane == 0) s_red[0][warp] = gvsq;
  __syncthreads();
  if (tid == 0) {
    float tgv = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tgv += s_red[0][w];
    s_scalars[0] = rsqrtf(tgv * kInvHd + eps);
  }
  __syncthreads();

  const float inv_gv = s_scalars[0];
  __half norm_h[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    norm_h[j] = __float2half_rn(
        gv_f[j] * inv_gv * (1.0f + __half2float(ncw[j])));
  }
  *reinterpret_cast<uint4*>(normalized_out + hb_off) =
      *reinterpret_cast<const uint4*>(norm_h);
}

__global__ __launch_bounds__(256, 4) void ngram_embed_gate_norm_generic_kernel(
    const __half* __restrict__ key_in, const __half* __restrict__ hidden_states,
    const __half* __restrict__ val_in, const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_conv_w,
    __half* __restrict__ gated_value_out, __half* __restrict__ normalized_out,
    int32_t hc_count, int32_t hidden_size, float eps) {
  __shared__ float s_red[8];
  __shared__ float s_scalars[3];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t hb_off =
      (static_cast<int64_t>(row) * hc_count + b) * hidden_size;
  const int64_t v_off = static_cast<int64_t>(row) * hidden_size;
  const int64_t w_off = static_cast<int64_t>(b) * hidden_size;

  float ksq = 0.0f;
  float qsq = 0.0f;
  for (int32_t c = tid; c < hidden_size; c += 256) {
    const float kf = __half2float(__ldg(key_in + hb_off + c));
    const float qf = __half2float(__ldg(hidden_states + hb_off + c));
    ksq = fmaf(kf, kf, ksq);
    qsq = fmaf(qf, qf, qsq);
  }
  const float tk = block_reduce_sum_256(ksq, s_red);
  const float tq = block_reduce_sum_256(qsq, s_red);
  if (tid == 0) {
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    s_scalars[0] = rsqrtf(tk * inv_h + eps);
    s_scalars[1] = rsqrtf(tq * inv_h + eps);
  }
  __syncthreads();

  const float inv_k = s_scalars[0];
  const float inv_q = s_scalars[1];
  float dot = 0.0f;
  for (int32_t c = tid; c < hidden_size; c += 256) {
    const float kf = __half2float(__ldg(key_in + hb_off + c));
    const float qf = __half2float(__ldg(hidden_states + hb_off + c));
    const float kw = __half2float(__ldg(norm_key_w + w_off + c));
    const float qw = __half2float(__ldg(norm_query_w + w_off + c));
    const float kn = __half2float(__float2half_rn(kf * inv_k * (1.0f + kw)));
    const float qn = __half2float(__float2half_rn(qf * inv_q * (1.0f + qw)));
    dot = fmaf(kn, qn, dot);
  }
  const float tdot = block_reduce_sum_256(dot, s_red);
  if (tid == 0) {
    const float raw_gate = tdot / sqrtf(static_cast<float>(hidden_size));
    const float sign_v =
        (raw_gate > 0.0f) ? 1.0f : ((raw_gate < 0.0f) ? -1.0f : 0.0f);
    s_scalars[2] =
        fast_sigmoid_f32(sign_v * sqrtf(fmaxf(fabsf(raw_gate), 1.0e-6f)));
  }
  __syncthreads();

  const float gate = s_scalars[2];
  float gvsq = 0.0f;
  for (int32_t c = tid; c < hidden_size; c += 256) {
    const __half gvh =
        __float2half_rn(gate * __half2float(__ldg(val_in + v_off + c)));
    gated_value_out[hb_off + c] = gvh;
    const float gvf = __half2float(gvh);
    gvsq = fmaf(gvf, gvf, gvsq);
  }
  const float tgv = block_reduce_sum_256(gvsq, s_red);
  if (tid == 0) {
    s_scalars[0] = rsqrtf(tgv / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();

  const float inv_gv = s_scalars[0];
  for (int32_t c = tid; c < hidden_size; c += 256) {
    const float gvf = __half2float(gated_value_out[hb_off + c]);
    const float cw = __half2float(__ldg(norm_conv_w + w_off + c));
    normalized_out[hb_off + c] =
        __float2half_rn(gvf * inv_gv * (1.0f + cw));
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_ngram_embed_gate_mul_fp16(const OnecatNgramGateDesc* desc,
                                              OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_mul_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_mul_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->key == nullptr || desc->query == nullptr || desc->value == nullptr ||
      desc->out_gated == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_mul_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ngram_embed_gate_mul_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_streams = num_tokens * hc_count;
  const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden_size));
  const bool vec8 =
      ((hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->key) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->query) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->value) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out_gated) & 15u) == 0u);
  if (vec8) {
    qwen4_ple_gate_mul_fp16_kernel<true>
        <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
            static_cast<const __half*>(desc->key),
            static_cast<const __half*>(desc->query),
            static_cast<const __half*>(desc->value),
            static_cast<__half*>(desc->out_gated), total_streams, hc_count,
            hidden_size, inv_sqrt_h);
  } else {
    qwen4_ple_gate_mul_fp16_kernel<false>
        <<<static_cast<unsigned int>(total_streams), 256, 0, cu_stream>>>(
            static_cast<const __half*>(desc->key),
            static_cast<const __half*>(desc->query),
            static_cast<const __half*>(desc->value),
            static_cast<__half*>(desc->out_gated), total_streams, hc_count,
            hidden_size, inv_sqrt_h);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ngram_embed_gate_mul_fp16");
}

OnecatStatus onecat_ngram_embed_dilated_conv_add_fp16(
    const OnecatNgramDilatedConvDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_dilated_conv_add_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t channels = desc->channels;
  if (num_seqs < 0 || num_tokens < 0 || channels <= 0) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_dilated_conv_add_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_seqs == 0 || num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->conv_in == nullptr || desc->gated_value == nullptr ||
      desc->conv_weight == nullptr || desc->conv_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->hyper_inout == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_dilated_conv_add_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_ngram_embed_dilated_conv_add_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned int ch_blocks =
      static_cast<unsigned int>(ceil_div<int32_t>(channels, 256));

  if (num_tokens == num_seqs && desc->out_state_slots == nullptr) {
    const dim3 grid(static_cast<unsigned int>(num_seqs), ch_blocks);
    qwen4_ple_dilated_conv_decode_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->conv_in),
        static_cast<const __half*>(desc->gated_value),
        static_cast<const __half*>(desc->conv_weight),
        static_cast<__half*>(desc->conv_state), desc->state_slots,
        static_cast<__half*>(desc->hyper_inout), num_seqs, channels);
    return onecat::detail::check_cuda(
        cudaGetLastError(),
        "onecat_ngram_embed_dilated_conv_add_fp16(decode)");
  }

  if (desc->out_state_slots != nullptr && num_seqs <= 16 && num_tokens <= 128 &&
      ((reinterpret_cast<uintptr_t>(desc->conv_weight) & 7u) == 0u)) {
    const unsigned int ch_blocks128 =
        static_cast<unsigned int>(ceil_div<int32_t>(channels, 128));
    const dim3 fused_grid(ch_blocks128, static_cast<unsigned int>(num_seqs));
    qwen4_ple_dilated_conv_verify_fused_kernel<<<fused_grid, 128, 0,
                                                 cu_stream>>>(
        static_cast<const __half*>(desc->conv_in),
        static_cast<const __half*>(desc->gated_value),
        static_cast<const __half*>(desc->conv_weight),
        static_cast<__half*>(desc->conv_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc,
        static_cast<__half*>(desc->hyper_inout), num_seqs, channels);
    return onecat::detail::check_cuda(
        cudaGetLastError(),
        "onecat_ngram_embed_dilated_conv_add_fp16(verify_fused)");
  }

  const dim3 conv_grid(static_cast<unsigned int>(num_tokens), ch_blocks);
  qwen4_ple_dilated_conv_general_kernel<<<conv_grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->conv_in),
      static_cast<const __half*>(desc->gated_value),
      static_cast<const __half*>(desc->conv_weight),
      static_cast<const __half*>(desc->conv_state), desc->state_slots,
      desc->query_start_loc, static_cast<__half*>(desc->hyper_inout), num_seqs,
      num_tokens, channels);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_ngram_embed_dilated_conv_add_fp16(general)");
  if (st != ONECAT_OK) {
    return st;
  }

  const dim3 upd_grid(static_cast<unsigned int>(num_seqs), ch_blocks);
  qwen4_ple_dilated_conv_update_state_kernel<<<upd_grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->conv_in),
      static_cast<__half*>(desc->conv_state), desc->state_slots,
      desc->out_state_slots, desc->query_start_loc, num_seqs, channels);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_ngram_embed_dilated_conv_add_fp16(state)");
}

OnecatStatus onecat_ssm_gdn_sigmoid_gate_fp16(void* out_inout, const void* z,
                                              int64_t numel,
                                              OnecatStream stream) {
  if (numel < 0) {
    onecat::detail::set_last_error(
        "onecat_ssm_gdn_sigmoid_gate_fp16: negative numel");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (numel == 0) {
    return ONECAT_OK;
  }
  if (out_inout == nullptr || z == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ssm_gdn_sigmoid_gate_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ssm_gdn_sigmoid_gate_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((reinterpret_cast<uintptr_t>(out_inout) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(z) & 15u) == 0u);
  if (vec8) {
    const int64_t work = std::max<int64_t>(numel >> 3, 1);
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>(ceil_div<int64_t>(work, 256), 65535));
    qwen4_gdn_sigmoid_gate_fp16_kernel<true><<<blocks, 256, 0, cu_stream>>>(
        static_cast<__half*>(out_inout), static_cast<const __half*>(z), numel);
  } else {
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>(ceil_div<int64_t>(numel, 256), 65535));
    qwen4_gdn_sigmoid_gate_fp16_kernel<false><<<blocks, 256, 0, cu_stream>>>(
        static_cast<__half*>(out_inout), static_cast<const __half*>(z), numel);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ssm_gdn_sigmoid_gate_fp16");
}

OnecatStatus onecat_ngram_embed_gate_norm_fp16(const OnecatNgramGateDesc* desc,
                                               OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const float eps = desc->eps;
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_norm_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (desc->key == nullptr || desc->query == nullptr || desc->value == nullptr ||
      desc->norm_key_w == nullptr || desc->norm_query_w == nullptr ||
      desc->norm_conv_w == nullptr || desc->out_gated == nullptr ||
      desc->out_normalized == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_gate_norm_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ngram_embed_gate_norm_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->key) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->query) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->value) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->norm_key_w) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->norm_query_w) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->norm_conv_w) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out_gated) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->out_normalized) & 15u) == 0u);
  if (hidden_size == 2048 && hc_count == 4 && aligned16) {
    qwen4_ple_gate_norm_h2048_kernel
        <<<dim3(static_cast<unsigned>(num_tokens), 4u), 256, 0, cu_stream>>>(
            static_cast<const __half*>(desc->key),
            static_cast<const __half*>(desc->query),
            static_cast<const __half*>(desc->value),
            static_cast<const __half*>(desc->norm_key_w),
            static_cast<const __half*>(desc->norm_query_w),
            static_cast<const __half*>(desc->norm_conv_w),
            static_cast<__half*>(desc->out_gated),
            static_cast<__half*>(desc->out_normalized), eps);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_ngram_embed_gate_norm_fp16(h2048)");
  }
  ngram_embed_gate_norm_generic_kernel<<<
      dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(hc_count)),
      256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->key),
      static_cast<const __half*>(desc->query),
      static_cast<const __half*>(desc->value),
      static_cast<const __half*>(desc->norm_key_w),
      static_cast<const __half*>(desc->norm_query_w),
      static_cast<const __half*>(desc->norm_conv_w),
      static_cast<__half*>(desc->out_gated),
      static_cast<__half*>(desc->out_normalized), hc_count, hidden_size, eps);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_ngram_embed_gate_norm_fp16(generic)");
}

}  // extern "C"
