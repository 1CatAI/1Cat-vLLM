// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM/GDN: Qwen3.5/3.8/4 Gated DeltaNet Decode & Dispatch.
// 100% Pure AOT SM70 CUDA — ZERO Triton JIT!
// Implements:
//   - onecat_gdn_split_qkvz_ba: bitwise FP16 split of [mixed_qkvz, mixed_ba]
//   - onecat_gdn_forward / onecat_gdn_forward_vk: fused CausalConv1D + SiLU +
//     L2-Norm(Q,K) + Scale(1/sqrt(K)) + Sigmoid/Softplus Gating + DeltaRule +
//     Gated RMSNorm + race-free conv_state update (delegates chunked WY prefill
//     to gdn_chunk_prefill.cu).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "gdn_common.cuh"

namespace {

// ============================================================================
// Explicit 32-Row Register State Tile (Zero Arrays -> Guaranteed LOCAL == 0)
// Holds S[k_base .. k_base + 31, v_col] resident in 32 FP32 registers across
// the entire sequence token loop (zero global state traffic per token!).
// ============================================================================

struct State32 {
  float s0, s1, s2, s3, s4, s5, s6, s7;
  float s8, s9, s10, s11, s12, s13, s14, s15;
  float s16, s17, s18, s19, s20, s21, s22, s23;
  float s24, s25, s26, s27, s28, s29, s30, s31;

  __device__ __forceinline__ void load(const float* __restrict__ base,
                                       int32_t stride) {
    s0 = __ldg(base + 0 * stride);
    s1 = __ldg(base + 1 * stride);
    s2 = __ldg(base + 2 * stride);
    s3 = __ldg(base + 3 * stride);
    s4 = __ldg(base + 4 * stride);
    s5 = __ldg(base + 5 * stride);
    s6 = __ldg(base + 6 * stride);
    s7 = __ldg(base + 7 * stride);
    s8 = __ldg(base + 8 * stride);
    s9 = __ldg(base + 9 * stride);
    s10 = __ldg(base + 10 * stride);
    s11 = __ldg(base + 11 * stride);
    s12 = __ldg(base + 12 * stride);
    s13 = __ldg(base + 13 * stride);
    s14 = __ldg(base + 14 * stride);
    s15 = __ldg(base + 15 * stride);
    s16 = __ldg(base + 16 * stride);
    s17 = __ldg(base + 17 * stride);
    s18 = __ldg(base + 18 * stride);
    s19 = __ldg(base + 19 * stride);
    s20 = __ldg(base + 20 * stride);
    s21 = __ldg(base + 21 * stride);
    s22 = __ldg(base + 22 * stride);
    s23 = __ldg(base + 23 * stride);
    s24 = __ldg(base + 24 * stride);
    s25 = __ldg(base + 25 * stride);
    s26 = __ldg(base + 26 * stride);
    s27 = __ldg(base + 27 * stride);
    s28 = __ldg(base + 28 * stride);
    s29 = __ldg(base + 29 * stride);
    s30 = __ldg(base + 30 * stride);
    s31 = __ldg(base + 31 * stride);
  }

  __device__ __forceinline__ void store(float* __restrict__ base,
                                        int32_t stride) const {
    base[0 * stride] = s0;
    base[1 * stride] = s1;
    base[2 * stride] = s2;
    base[3 * stride] = s3;
    base[4 * stride] = s4;
    base[5 * stride] = s5;
    base[6 * stride] = s6;
    base[7 * stride] = s7;
    base[8 * stride] = s8;
    base[9 * stride] = s9;
    base[10 * stride] = s10;
    base[11 * stride] = s11;
    base[12 * stride] = s12;
    base[13 * stride] = s13;
    base[14 * stride] = s14;
    base[15 * stride] = s15;
    base[16 * stride] = s16;
    base[17 * stride] = s17;
    base[18 * stride] = s18;
    base[19 * stride] = s19;
    base[20 * stride] = s20;
    base[21 * stride] = s21;
    base[22 * stride] = s22;
    base[23 * stride] = s23;
    base[24 * stride] = s24;
    base[25 * stride] = s25;
    base[26 * stride] = s26;
    base[27 * stride] = s27;
    base[28 * stride] = s28;
    base[29 * stride] = s29;
    base[30 * stride] = s30;
    base[31 * stride] = s31;
  }

  // Applies scalar decay and returns partial sum_{r=0..31} S[r, v] * k[r].
  __device__ __forceinline__ float decay_and_kv_dot(
      float decay, const float* __restrict__ k_smem) {
    s0 *= decay;
    float acc = s0 * k_smem[0];
    s1 *= decay;
    acc = fmaf(s1, k_smem[1], acc);
    s2 *= decay;
    acc = fmaf(s2, k_smem[2], acc);
    s3 *= decay;
    acc = fmaf(s3, k_smem[3], acc);
    s4 *= decay;
    acc = fmaf(s4, k_smem[4], acc);
    s5 *= decay;
    acc = fmaf(s5, k_smem[5], acc);
    s6 *= decay;
    acc = fmaf(s6, k_smem[6], acc);
    s7 *= decay;
    acc = fmaf(s7, k_smem[7], acc);
    s8 *= decay;
    acc = fmaf(s8, k_smem[8], acc);
    s9 *= decay;
    acc = fmaf(s9, k_smem[9], acc);
    s10 *= decay;
    acc = fmaf(s10, k_smem[10], acc);
    s11 *= decay;
    acc = fmaf(s11, k_smem[11], acc);
    s12 *= decay;
    acc = fmaf(s12, k_smem[12], acc);
    s13 *= decay;
    acc = fmaf(s13, k_smem[13], acc);
    s14 *= decay;
    acc = fmaf(s14, k_smem[14], acc);
    s15 *= decay;
    acc = fmaf(s15, k_smem[15], acc);
    s16 *= decay;
    acc = fmaf(s16, k_smem[16], acc);
    s17 *= decay;
    acc = fmaf(s17, k_smem[17], acc);
    s18 *= decay;
    acc = fmaf(s18, k_smem[18], acc);
    s19 *= decay;
    acc = fmaf(s19, k_smem[19], acc);
    s20 *= decay;
    acc = fmaf(s20, k_smem[20], acc);
    s21 *= decay;
    acc = fmaf(s21, k_smem[21], acc);
    s22 *= decay;
    acc = fmaf(s22, k_smem[22], acc);
    s23 *= decay;
    acc = fmaf(s23, k_smem[23], acc);
    s24 *= decay;
    acc = fmaf(s24, k_smem[24], acc);
    s25 *= decay;
    acc = fmaf(s25, k_smem[25], acc);
    s26 *= decay;
    acc = fmaf(s26, k_smem[26], acc);
    s27 *= decay;
    acc = fmaf(s27, k_smem[27], acc);
    s28 *= decay;
    acc = fmaf(s28, k_smem[28], acc);
    s29 *= decay;
    acc = fmaf(s29, k_smem[29], acc);
    s30 *= decay;
    acc = fmaf(s30, k_smem[30], acc);
    s31 *= decay;
    acc = fmaf(s31, k_smem[31], acc);
    return acc;
  }

  // Applies rank-1 DeltaRule update S[r, v] += k[r] * delta and returns
  // partial query output sum_{r=0..31} S[r, v] * q[r].
  __device__ __forceinline__ float update_and_q_dot(
      float delta, const float* __restrict__ k_smem,
      const float* __restrict__ q_smem) {
    s0 = fmaf(k_smem[0], delta, s0);
    float acc = s0 * q_smem[0];
    s1 = fmaf(k_smem[1], delta, s1);
    acc = fmaf(s1, q_smem[1], acc);
    s2 = fmaf(k_smem[2], delta, s2);
    acc = fmaf(s2, q_smem[2], acc);
    s3 = fmaf(k_smem[3], delta, s3);
    acc = fmaf(s3, q_smem[3], acc);
    s4 = fmaf(k_smem[4], delta, s4);
    acc = fmaf(s4, q_smem[4], acc);
    s5 = fmaf(k_smem[5], delta, s5);
    acc = fmaf(s5, q_smem[5], acc);
    s6 = fmaf(k_smem[6], delta, s6);
    acc = fmaf(s6, q_smem[6], acc);
    s7 = fmaf(k_smem[7], delta, s7);
    acc = fmaf(s7, q_smem[7], acc);
    s8 = fmaf(k_smem[8], delta, s8);
    acc = fmaf(s8, q_smem[8], acc);
    s9 = fmaf(k_smem[9], delta, s9);
    acc = fmaf(s9, q_smem[9], acc);
    s10 = fmaf(k_smem[10], delta, s10);
    acc = fmaf(s10, q_smem[10], acc);
    s11 = fmaf(k_smem[11], delta, s11);
    acc = fmaf(s11, q_smem[11], acc);
    s12 = fmaf(k_smem[12], delta, s12);
    acc = fmaf(s12, q_smem[12], acc);
    s13 = fmaf(k_smem[13], delta, s13);
    acc = fmaf(s13, q_smem[13], acc);
    s14 = fmaf(k_smem[14], delta, s14);
    acc = fmaf(s14, q_smem[14], acc);
    s15 = fmaf(k_smem[15], delta, s15);
    acc = fmaf(s15, q_smem[15], acc);
    s16 = fmaf(k_smem[16], delta, s16);
    acc = fmaf(s16, q_smem[16], acc);
    s17 = fmaf(k_smem[17], delta, s17);
    acc = fmaf(s17, q_smem[17], acc);
    s18 = fmaf(k_smem[18], delta, s18);
    acc = fmaf(s18, q_smem[18], acc);
    s19 = fmaf(k_smem[19], delta, s19);
    acc = fmaf(s19, q_smem[19], acc);
    s20 = fmaf(k_smem[20], delta, s20);
    acc = fmaf(s20, q_smem[20], acc);
    s21 = fmaf(k_smem[21], delta, s21);
    acc = fmaf(s21, q_smem[21], acc);
    s22 = fmaf(k_smem[22], delta, s22);
    acc = fmaf(s22, q_smem[22], acc);
    s23 = fmaf(k_smem[23], delta, s23);
    acc = fmaf(s23, q_smem[23], acc);
    s24 = fmaf(k_smem[24], delta, s24);
    acc = fmaf(s24, q_smem[24], acc);
    s25 = fmaf(k_smem[25], delta, s25);
    acc = fmaf(s25, q_smem[25], acc);
    s26 = fmaf(k_smem[26], delta, s26);
    acc = fmaf(s26, q_smem[26], acc);
    s27 = fmaf(k_smem[27], delta, s27);
    acc = fmaf(s27, q_smem[27], acc);
    s28 = fmaf(k_smem[28], delta, s28);
    acc = fmaf(s28, q_smem[28], acc);
    s29 = fmaf(k_smem[29], delta, s29);
    acc = fmaf(s29, q_smem[29], acc);
    s30 = fmaf(k_smem[30], delta, s30);
    acc = fmaf(s30, q_smem[30], acc);
    s31 = fmaf(k_smem[31], delta, s31);
    acc = fmaf(s31, q_smem[31], acc);
    return acc;
  }
};

// ============================================================================
// Kernel 1: Pure AOT Split of Qwen3.5/3.8 [mixed_qkvz, mixed_ba] -> qkv, z, b,
// a
// ============================================================================

__global__ __launch_bounds__(256, 4) void gdn_split_qkvz_ba_kernel(
    const uint16_t* __restrict__ mixed_qkvz,
    const uint16_t* __restrict__ mixed_ba, uint16_t* __restrict__ out_qkv,
    uint16_t* __restrict__ out_z, uint16_t* __restrict__ out_b,
    uint16_t* __restrict__ out_a, int32_t qkv_dim, int32_t z_dim,
    int32_t ba_dim) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (mixed_qkvz != nullptr) {
    const int64_t qkvz_stride = static_cast<int64_t>(qkv_dim) + z_dim;
    const uint16_t* src_row = mixed_qkvz + row * qkvz_stride;

    if (out_qkv != nullptr && qkv_dim > 0) {
      uint16_t* dst = out_qkv + row * qkv_dim;
      const bool vec8 = ((qkv_dim & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
      if (vec8) {
        const int32_t n8 = qkv_dim >> 3;
        const auto* sv = reinterpret_cast<const uint4*>(src_row);
        auto* dv = reinterpret_cast<uint4*>(dst);
        for (int32_t i = tid; i < n8; i += 256) {
          dv[i] = sv[i];
        }
      } else {
        for (int32_t i = tid; i < qkv_dim; i += 256) {
          dst[i] = src_row[i];
        }
      }
    }

    if (out_z != nullptr && z_dim > 0) {
      const uint16_t* z_src = src_row + qkv_dim;
      uint16_t* dst = out_z + row * z_dim;
      const bool vec8 = ((z_dim & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(z_src) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
      if (vec8) {
        const int32_t n8 = z_dim >> 3;
        const auto* sv = reinterpret_cast<const uint4*>(z_src);
        auto* dv = reinterpret_cast<uint4*>(dst);
        for (int32_t i = tid; i < n8; i += 256) {
          dv[i] = sv[i];
        }
      } else {
        for (int32_t i = tid; i < z_dim; i += 256) {
          dst[i] = z_src[i];
        }
      }
    }
  }

  if (mixed_ba != nullptr && ba_dim > 0) {
    const uint16_t* ba_src =
        mixed_ba + row * (static_cast<int64_t>(ba_dim) * 2);
    uint16_t* b_dst = out_b + row * ba_dim;
    uint16_t* a_dst = out_a + row * ba_dim;
    for (int32_t i = tid; i < ba_dim; i += 256) {
      b_dst[i] = ba_src[i];
      a_dst[i] = ba_src[ba_dim + i];
    }
  }
}

// ============================================================================
// Kernel 2A: Fast Register-Resident Fused GDN (K, V in {64, 128},
// conv_kernel=4) 1 CTA per (v_head, seq). S[K, V] stays 100% resident in
// registers for all T! Supports speculative verify via out_state_slots
// (per-token state snapshot).
// ============================================================================

template <int kKDim, int kVDim, int kKGroups, bool StateVK = false>
__global__
__launch_bounds__(kKGroups* kVDim, (kKGroups * kVDim >= 512) ? 1 : 2) void gdn_fused_delta_fast_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ z,
    const __half* __restrict__ b, const __half* __restrict__ a,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    const __half* __restrict__ conv_state_ro, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, float rms_eps, bool dt_bias_fp32,
    bool gemma_norm) {
  static_assert(kKDim == kKGroups * 32, "kKDim must be kKGroups * 32");
  constexpr int kKWarps = kKDim / 32;
  constexpr int kVWarps = kVDim / 32;

  __shared__ float s_q[kKDim];
  __shared__ float s_k[kKDim];
  __shared__ float s_v[kVDim];
  __shared__ float s_reduce_kv[kKGroups][kVDim];
  __shared__ float s_reduce_o[kKGroups][kVDim];
  __shared__ float s_q_win[3][kKDim];
  __shared__ float s_k_win[3][kKDim];
  __shared__ float s_v_win[3][kVDim];
  __shared__ float s_qw[4][kKDim];
  __shared__ float s_kw[4][kKDim];
  __shared__ float s_vw[4][kVDim];
  __shared__ float s_qb[kKDim];
  __shared__ float s_kb[kKDim];
  __shared__ float s_vb[kVDim];
  __shared__ float s_norm_w[kVDim];
  __shared__ float s_q_warp[kKWarps];
  __shared__ float s_k_warp[kKWarps];
  __shared__ float s_o_warp[kVWarps];
  __shared__ float
      s_scalars[4];  // [0]=neg_exp_a, [1]=dt_bias, [2]=decay, [3]=beta

  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t k_group = tid / kVDim;
  const int32_t v_col = tid - k_group * kVDim;
  const int32_t k_base = k_group * 32;

  const int32_t bos = query_start_loc[seq];
  const int32_t eos = query_start_loc[seq + 1];
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) {
    return;
  }

  const int32_t v_dim = num_v_heads * kVDim;
  const int32_t slot = state_slots[seq];
  if (slot < 0) {
    if (k_group == 0) {
      for (int32_t t = 0; t < seq_len; ++t) {
        output[static_cast<int64_t>(bos + t) * v_dim + vh * kVDim + v_col] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t gqa_ratio = num_v_heads / num_k_heads;
  const int32_t kh = vh / gqa_ratio;
  const int32_t q_dim = num_k_heads * kKDim;
  const int32_t qkv_dim = 2 * q_dim + v_dim;

  const int32_t q_ch_base = kh * kKDim;
  const int32_t k_ch_base = q_dim + kh * kKDim;
  const int32_t v_ch_base = 2 * q_dim + vh * kVDim;

  // Load 32-row slice of S[k_base..k_base+31, v_col] into explicit registers.
  const int64_t state_head_off =
      (static_cast<int64_t>(slot) * num_v_heads + vh) *
      (static_cast<int64_t>(kKDim) * kVDim);
  constexpr int32_t kStateStride = StateVK ? 1 : kVDim;
  float* st_ptr =
      ssm_state + state_head_off +
      (StateVK ? (static_cast<int64_t>(v_col) * kKDim + k_base)
               : (static_cast<int64_t>(k_base) * kVDim + v_col));
  State32 st;
  st.load(st_ptr, kStateStride);

  // Stage conv_weight, conv_bias, initial conv_state, and norm_weight once.
  const int64_t conv_slot_off = static_cast<int64_t>(slot) * qkv_dim * 3;
  if (tid < kKDim) {
    const int32_t q_ch = q_ch_base + tid;
    const int32_t k_ch = k_ch_base + tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s_qw[j][tid] =
          __half2float(__ldg(conv_weight + static_cast<int64_t>(q_ch) * 4 + j));
      s_kw[j][tid] =
          __half2float(__ldg(conv_weight + static_cast<int64_t>(k_ch) * 4 + j));
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s_q_win[j][tid] = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                           static_cast<int64_t>(q_ch) * 3 + j));
      s_k_win[j][tid] = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                           static_cast<int64_t>(k_ch) * 3 + j));
    }
    s_qb[tid] =
        (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + q_ch)) : 0.0f;
    s_kb[tid] =
        (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + k_ch)) : 0.0f;
  }
  if (tid < kVDim) {
    const int32_t v_ch = v_ch_base + tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s_vw[j][tid] =
          __half2float(__ldg(conv_weight + static_cast<int64_t>(v_ch) * 4 + j));
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s_v_win[j][tid] = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                           static_cast<int64_t>(v_ch) * 3 + j));
    }
    s_vb[tid] =
        (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + v_ch)) : 0.0f;
    float nw = __half2float(__ldg(norm_weight + tid));
    if (gemma_norm) {
      nw += 1.0f;
    }
    s_norm_w[tid] = nw;
  }
  if (tid == 0) {
    s_scalars[0] = -expf(__ldg(a_log + vh));
    s_scalars[1] =
        dt_bias_fp32
            ? __ldg(static_cast<const float*>(dt_bias) + vh)
            : __half2float(__ldg(static_cast<const __half*>(dt_bias) + vh));
  }
  __syncthreads();

  const float neg_exp_a = s_scalars[0];
  const float dt_b = s_scalars[1];
  const float inv_sqrt_k = rsqrtf(static_cast<float>(kKDim));
  const float inv_v_dim = 1.0f / static_cast<float>(kVDim);

  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);
    const __half* qkv_row = qkv + tok * qkv_dim;

    // 1. Fused CausalConv1D (W=4) + SiLU + partial L2 sum-of-squares for Q, K,
    // V.
    if (tid < kKDim) {
      const float xq = __half2float(__ldg(qkv_row + q_ch_base + tid));
      const float cq = fmaf(s_q_win[0][tid], s_qw[0][tid],
                            fmaf(s_q_win[1][tid], s_qw[1][tid],
                                 fmaf(s_q_win[2][tid], s_qw[2][tid],
                                      fmaf(xq, s_qw[3][tid], s_qb[tid]))));
      s_q_win[0][tid] = s_q_win[1][tid];
      s_q_win[1][tid] = s_q_win[2][tid];
      s_q_win[2][tid] = xq;
      const float q_act = silu_f32(cq);
      s_q[tid] = q_act;
      const float q_wsq = warp_reduce_sum(q_act * q_act);
      if (lane == 0) {
        s_q_warp[warp] = q_wsq;
      }

      const float xk = __half2float(__ldg(qkv_row + k_ch_base + tid));
      const float ck = fmaf(s_k_win[0][tid], s_kw[0][tid],
                            fmaf(s_k_win[1][tid], s_kw[1][tid],
                                 fmaf(s_k_win[2][tid], s_kw[2][tid],
                                      fmaf(xk, s_kw[3][tid], s_kb[tid]))));
      s_k_win[0][tid] = s_k_win[1][tid];
      s_k_win[1][tid] = s_k_win[2][tid];
      s_k_win[2][tid] = xk;
      const float k_act = silu_f32(ck);
      s_k[tid] = k_act;
      const float k_wsq = warp_reduce_sum(k_act * k_act);
      if (lane == 0) {
        s_k_warp[warp] = k_wsq;
      }
    }
    if (tid < kVDim) {
      const float xv = __half2float(__ldg(qkv_row + v_ch_base + tid));
      const float cv = fmaf(s_v_win[0][tid], s_vw[0][tid],
                            fmaf(s_v_win[1][tid], s_vw[1][tid],
                                 fmaf(s_v_win[2][tid], s_vw[2][tid],
                                      fmaf(xv, s_vw[3][tid], s_vb[tid]))));
      s_v_win[0][tid] = s_v_win[1][tid];
      s_v_win[1][tid] = s_v_win[2][tid];
      s_v_win[2][tid] = xv;
      s_v[tid] = silu_f32(cv);
    }
    if (tid == 0) {
      const float a_val = __half2float(__ldg(a + tok * num_v_heads + vh));
      const float b_val = __half2float(__ldg(b + tok * num_v_heads + vh));
      const float g_val = neg_exp_a * softplus_f32(a_val + dt_b);
      s_scalars[2] = expf(g_val);
      s_scalars[3] = sigmoid_f32(b_val);
    }
    __syncthreads();

    // 2. Finalize L2-norm on Q (scaled by 1/sqrt(K)) and K.
    if (tid < kKDim) {
      float q_sq_tot = 0.0f;
      float k_sq_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kKWarps; ++w) {
        q_sq_tot += s_q_warp[w];
        k_sq_tot += s_k_warp[w];
      }
      s_q[tid] *= rsqrtf(q_sq_tot + 1e-6f) * inv_sqrt_k;
      s_k[tid] *= rsqrtf(k_sq_tot + 1e-6f);
    }
    __syncthreads();

    // 3. Decay state and compute partial kv_mem = S^T @ k.
    const float decay = s_scalars[2];
    const float beta = s_scalars[3];
    const float p_kv = st.decay_and_kv_dot(decay, &s_k[k_base]);
    s_reduce_kv[k_group][v_col] = p_kv;
    __syncthreads();

    // 4. Compute delta = (v - kv_mem) * beta, update S, compute partial o = S^T
    // @ q.
    float kv_mem = 0.0f;
#pragma unroll
    for (int g = 0; g < kKGroups; ++g) {
      kv_mem += s_reduce_kv[g][v_col];
    }
    const float delta = (s_v[v_col] - kv_mem) * beta;
    const float p_o = st.update_and_q_dot(delta, &s_k[k_base], &s_q[k_base]);
    s_reduce_o[k_group][v_col] = p_o;
    if (out_state_slots != nullptr) {
      const int32_t out_slot = __ldg(out_state_slots + tok);
      if (out_slot >= 0) {
        const int64_t out_head_off =
            (static_cast<int64_t>(out_slot) * num_v_heads + vh) *
            (static_cast<int64_t>(kKDim) * kVDim);
        st.store(ssm_state + out_head_off +
                     (StateVK ? (static_cast<int64_t>(v_col) * kKDim + k_base)
                              : (static_cast<int64_t>(k_base) * kVDim + v_col)),
                 kStateStride);
      }
    }
    __syncthreads();

    // 5. Reduce o across k_groups and run fused Gated RMSNorm
    // (norm_before_gate=True).
    float o_val = 0.0f;
    if (k_group == 0) {
#pragma unroll
      for (int g = 0; g < kKGroups; ++g) {
        o_val += s_reduce_o[g][v_col];
      }
      const float o_wsq = warp_reduce_sum(o_val * o_val);
      if (lane == 0) {
        s_o_warp[warp] = o_wsq;
      }
    }
    __syncthreads();

    if (k_group == 0) {
      float o_sq_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kVWarps; ++w) {
        o_sq_tot += s_o_warp[w];
      }
      const bool is_sigmoid = (rms_eps < 0.0f);
      const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
      const float rstd = rsqrtf(o_sq_tot * inv_v_dim + eps_abs);
      const float zv =
          __half2float(__ldg(z + tok * v_dim + vh * kVDim + v_col));
      const float gate =
          is_sigmoid ? (1.0f / (1.0f + __expf(-zv))) : silu_f32(zv);
      const float out_val = (o_val * rstd) * s_norm_w[v_col] * gate;
      output[tok * v_dim + vh * kVDim + v_col] = __float2half_rn(out_val);
    }
    __syncthreads();
  }

  // Persist final updated FP32 state back to HBM once per sequence (in-place
  // mode).
  if (out_state_slots == nullptr) {
    st.store(st_ptr, kStateStride);
  }
}

// ============================================================================
// Kernel 2B: General Fallback Fused GDN (Arbitrary K, V, conv_kernel)
// Zero local memory (LOCAL == 0, STACK == 0).
// ============================================================================

__global__ __launch_bounds__(128, 4) void gdn_fused_delta_general_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ z,
    const __half* __restrict__ b, const __half* __restrict__ a,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ norm_weight,
    const __half* __restrict__ conv_state_ro, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_k_heads, int32_t num_v_heads, int32_t k_head_dim,
    int32_t v_head_dim, int32_t conv_kernel, float rms_eps, bool dt_bias_fp32,
    bool gemma_norm) {
  extern __shared__ float s_mem[];
  __shared__ float s_warp[4];
  __shared__ float s_scalars[4];

  float* s_q = s_mem;
  float* s_k = s_q + k_head_dim;
  float* s_v = s_k + k_head_dim;
  float* s_o = s_v + v_head_dim;

  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t bos = query_start_loc[seq];
  const int32_t eos = query_start_loc[seq + 1];
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) {
    return;
  }

  const int32_t v_dim = num_v_heads * v_head_dim;
  const int32_t slot = state_slots[seq];
  if (slot < 0) {
    for (int32_t t = 0; t < seq_len; ++t) {
      for (int32_t vd = tid; vd < v_head_dim; vd += 128) {
        output[static_cast<int64_t>(bos + t) * v_dim + vh * v_head_dim + vd] =
            __float2half_rn(0.0f);
      }
    }
    return;
  }

  const int32_t gqa_ratio = num_v_heads / num_k_heads;
  const int32_t kh = vh / gqa_ratio;
  const int32_t q_dim = num_k_heads * k_head_dim;
  const int32_t qkv_dim = 2 * q_dim + v_dim;
  const int32_t q_ch_base = kh * k_head_dim;
  const int32_t k_ch_base = q_dim + kh * k_head_dim;
  const int32_t v_ch_base = 2 * q_dim + vh * v_head_dim;
  const int32_t state_len = conv_kernel - 1;

  if (tid == 0) {
    s_scalars[0] = -expf(__ldg(a_log + vh));
    s_scalars[1] =
        dt_bias_fp32
            ? __ldg(static_cast<const float*>(dt_bias) + vh)
            : __half2float(__ldg(static_cast<const __half*>(dt_bias) + vh));
  }
  __syncthreads();

  const float neg_exp_a = s_scalars[0];
  const float dt_b = s_scalars[1];
  const float inv_sqrt_k = rsqrtf(static_cast<float>(k_head_dim));
  const float inv_v_dim = 1.0f / static_cast<float>(v_head_dim);
  const int64_t conv_slot_off =
      static_cast<int64_t>(slot) * qkv_dim * state_len;

  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t tok = static_cast<int64_t>(bos + t);

    // 1. CausalConv1D + SiLU for Q, K, V (stateless read from conv_state_ro +
    // qkv).
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int32_t kd = tid; kd < k_head_dim; kd += 128) {
      const int32_t q_ch = q_ch_base + kd;
      const int32_t k_ch = k_ch_base + kd;
      float cq =
          (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + q_ch)) : 0.0f;
      float ck =
          (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + k_ch)) : 0.0f;
      for (int32_t j = 0; j < conv_kernel; ++j) {
        const int32_t hpos = t - state_len + j;
        float xq = 0.0f;
        float xk = 0.0f;
        if (hpos < 0) {
          const int32_t st_idx = state_len + hpos;
          xq = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                  static_cast<int64_t>(q_ch) * state_len +
                                  st_idx));
          xk = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                  static_cast<int64_t>(k_ch) * state_len +
                                  st_idx));
        } else {
          const int64_t rtok = static_cast<int64_t>(bos + hpos);
          xq = __half2float(__ldg(qkv + rtok * qkv_dim + q_ch));
          xk = __half2float(__ldg(qkv + rtok * qkv_dim + k_ch));
        }
        cq = fmaf(
            xq,
            __half2float(__ldg(conv_weight +
                               static_cast<int64_t>(q_ch) * conv_kernel + j)),
            cq);
        ck = fmaf(
            xk,
            __half2float(__ldg(conv_weight +
                               static_cast<int64_t>(k_ch) * conv_kernel + j)),
            ck);
      }
      const float qa = silu_f32(cq);
      const float ka = silu_f32(ck);
      s_q[kd] = qa;
      s_k[kd] = ka;
      q_sq = fmaf(qa, qa, q_sq);
      k_sq = fmaf(ka, ka, k_sq);
    }

    for (int32_t vd = tid; vd < v_head_dim; vd += 128) {
      const int32_t v_ch = v_ch_base + vd;
      float cv =
          (conv_bias != nullptr) ? __half2float(__ldg(conv_bias + v_ch)) : 0.0f;
      for (int32_t j = 0; j < conv_kernel; ++j) {
        const int32_t hpos = t - state_len + j;
        float xv = 0.0f;
        if (hpos < 0) {
          const int32_t st_idx = state_len + hpos;
          xv = __half2float(__ldg(conv_state_ro + conv_slot_off +
                                  static_cast<int64_t>(v_ch) * state_len +
                                  st_idx));
        } else {
          const int64_t rtok = static_cast<int64_t>(bos + hpos);
          xv = __half2float(__ldg(qkv + rtok * qkv_dim + v_ch));
        }
        cv = fmaf(
            xv,
            __half2float(__ldg(conv_weight +
                               static_cast<int64_t>(v_ch) * conv_kernel + j)),
            cv);
      }
      s_v[vd] = silu_f32(cv);
    }

    // Reduce q_sq
    q_sq = warp_reduce_sum(q_sq);
    if (lane == 0) s_warp[warp] = q_sq;
    __syncthreads();
    const float q_rstd =
        rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + 1e-6f) *
        inv_sqrt_k;
    __syncthreads();

    // Reduce k_sq
    k_sq = warp_reduce_sum(k_sq);
    if (lane == 0) s_warp[warp] = k_sq;
    if (tid == 0) {
      const float a_val = __half2float(__ldg(a + tok * num_v_heads + vh));
      const float b_val = __half2float(__ldg(b + tok * num_v_heads + vh));
      s_scalars[2] = expf(neg_exp_a * softplus_f32(a_val + dt_b));
      s_scalars[3] = sigmoid_f32(b_val);
    }
    __syncthreads();
    const float k_rstd =
        rsqrtf(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + 1e-6f);

    for (int32_t kd = tid; kd < k_head_dim; kd += 128) {
      s_q[kd] *= q_rstd;
      s_k[kd] *= k_rstd;
    }
    __syncthreads();

    const float decay = s_scalars[2];
    const float beta = s_scalars[3];

    // 2. DeltaRule recurrence per column vd (non-mutating on state_slots[seq]
    // when out_state_slots != nullptr).
    const int64_t head_elems = static_cast<int64_t>(k_head_dim) * v_head_dim;
    int32_t src_slot = slot;
    int32_t dst_slot = slot;
    if (out_state_slots != nullptr) {
      if (t > 0) {
        const int32_t prev = __ldg(out_state_slots + bos + t - 1);
        if (prev >= 0) {
          src_slot = prev;
        }
      }
      dst_slot = __ldg(out_state_slots + tok);
    }
    const float* src_head =
        ssm_state +
        (static_cast<int64_t>(src_slot) * num_v_heads + vh) * head_elems;
    float* dst_head =
        (dst_slot >= 0)
            ? (ssm_state +
               (static_cast<int64_t>(dst_slot) * num_v_heads + vh) * head_elems)
            : nullptr;

    float o_sq = 0.0f;
    for (int32_t vd = tid; vd < v_head_dim; vd += 128) {
      float kv_mem = 0.0f;
      for (int32_t kd = 0; kd < k_head_dim; ++kd) {
        const int64_t idx = static_cast<int64_t>(kd) * v_head_dim + vd;
        kv_mem = fmaf(src_head[idx] * decay, s_k[kd], kv_mem);
      }
      const float delta = (s_v[vd] - kv_mem) * beta;
      float o_val = 0.0f;
      for (int32_t kd = 0; kd < k_head_dim; ++kd) {
        const int64_t idx = static_cast<int64_t>(kd) * v_head_dim + vd;
        const float s_new = fmaf(s_k[kd], delta, src_head[idx] * decay);
        if (dst_head != nullptr) {
          dst_head[idx] = s_new;
        }
        o_val = fmaf(s_new, s_q[kd], o_val);
      }
      s_o[vd] = o_val;
      o_sq = fmaf(o_val, o_val, o_sq);
    }

    // 3. Gated RMSNorm epilogue.
    o_sq = warp_reduce_sum(o_sq);
    if (lane == 0) s_warp[warp] = o_sq;
    __syncthreads();
    const bool is_sigmoid = (rms_eps < 0.0f);
    const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
    const float o_rstd = rsqrtf(
        (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * inv_v_dim + eps_abs);

    for (int32_t vd = tid; vd < v_head_dim; vd += 128) {
      float nw = __half2float(__ldg(norm_weight + vd));
      if (gemma_norm) nw += 1.0f;
      const float zv =
          __half2float(__ldg(z + tok * v_dim + vh * v_head_dim + vd));
      const float gate =
          is_sigmoid ? (1.0f / (1.0f + __expf(-zv))) : silu_f32(zv);
      output[tok * v_dim + vh * v_head_dim + vd] =
          __float2half_rn((s_o[vd] * o_rstd) * nw * gate);
    }
    __syncthreads();
  }
}

// ============================================================================
// Kernel 3: Race-Free Post-Step Conv State Shift/Update (Stream-Ordered)
// Runs after DeltaRule finishes reading conv_state_ro across all GQA v_heads.
// When out_state_slots != nullptr, writes per-token post-step conv_state into
// out_state_slots[bos + t] without mutating state_slots[seq].
// ============================================================================

__global__ __launch_bounds__(256, 4) void gdn_update_conv_state_kernel(
    const __half* __restrict__ qkv, __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t qkv_dim,
    int32_t state_len) {
  const int32_t c =
      static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
      static_cast<int32_t>(threadIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  if (c >= qkv_dim) {
    return;
  }

  const int32_t slot = state_slots[seq];
  const int32_t bos = query_start_loc[seq];
  const int32_t eos = query_start_loc[seq + 1];
  const int32_t seq_len = eos - bos;
  if (slot < 0 || seq_len <= 0) {
    return;
  }

  __half* src =
      conv_state + (static_cast<int64_t>(slot) * qkv_dim + c) * state_len;
  if (out_state_slots != nullptr) {
    // Iterate backwards so even if the last token aliases slot, src is intact.
    for (int32_t t = seq_len - 1; t >= 0; --t) {
      const int32_t out_slot = __ldg(out_state_slots + bos + t);
      if (out_slot < 0) {
        continue;
      }
      __half* dst = conv_state +
                    (static_cast<int64_t>(out_slot) * qkv_dim + c) * state_len;
      for (int32_t j = 0; j < state_len; ++j) {
        const int32_t h_idx = (t + 1) + j;
        dst[j] =
            (h_idx < state_len)
                ? src[h_idx]
                : qkv[static_cast<int64_t>(bos + h_idx - state_len) * qkv_dim +
                      c];
      }
    }
    return;
  }

  if (seq_len >= state_len) {
    const int32_t start = eos - state_len;
    for (int32_t j = 0; j < state_len; ++j) {
      src[j] = qkv[static_cast<int64_t>(start + j) * qkv_dim + c];
    }
  } else {
    // Shift existing history left in ascending j order (alias-safe, zero temp).
    const int32_t keep = state_len - seq_len;
    for (int32_t j = 0; j < keep; ++j) {
      src[j] = src[j + seq_len];
    }
    for (int32_t j = 0; j < seq_len; ++j) {
      src[keep + j] = qkv[static_cast<int64_t>(bos + j) * qkv_dim + c];
    }
  }
}


template <bool StateVK>
OnecatStatus gdn_forward_impl(OnecatSession sess,
                              const OnecatGdnStepDesc* desc,
                              OnecatStream stream) {
  (void)sess;
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gdn_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->num_k_heads <= 0 ||
      desc->num_v_heads <= 0 || (desc->num_v_heads % desc->num_k_heads) != 0 ||
      desc->k_head_dim <= 0 || desc->v_head_dim <= 0 ||
      desc->conv_kernel <= 0) {
    onecat::detail::set_last_error("onecat_gdn_forward: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qkv == nullptr || desc->z == nullptr || desc->b == nullptr ||
      desc->a == nullptr || desc->conv_weight == nullptr ||
      desc->a_log == nullptr || desc->dt_bias == nullptr ||
      desc->norm_weight == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr ||
      (desc->conv_kernel > 1 && desc->conv_state == nullptr)) {
    onecat::detail::set_last_error("onecat_gdn_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(desc->num_v_heads),
                  static_cast<unsigned int>(desc->num_seqs));

  const auto* qkv_ptr = static_cast<const __half*>(desc->qkv);
  const auto* z_ptr = static_cast<const __half*>(desc->z);
  const auto* b_ptr = static_cast<const __half*>(desc->b);
  const auto* a_ptr = static_cast<const __half*>(desc->a);
  const auto* cw_ptr = static_cast<const __half*>(desc->conv_weight);
  const auto* cb_ptr = static_cast<const __half*>(desc->conv_bias);
  const auto* alog_ptr = static_cast<const float*>(desc->a_log);
  const auto* nw_ptr = static_cast<const __half*>(desc->norm_weight);
  const auto* cst_ro = static_cast<const __half*>(desc->conv_state);
  auto* ssm_ptr = static_cast<float*>(desc->ssm_state);
  auto* out_ptr = static_cast<__half*>(desc->output);

  // Keep sub-chunk prefills and hot-prefix tails (< 64 tok/seq, i.e. smaller than
  // one full C=64 WY chunk such as 16/32/48-token prefix splits) on exact 1-kernel
  // FP32 recurrence instead of under-utilized C=64 FP16 WY chunks, making short
  // prefix-cache splits (e.g. 48 vs 16+32 vs 32+16) bit-identical while preserving
  // full-chunk (>= 64 tok/seq) WY prefill throughput.
  const bool eligible_chunk =
      (desc->out_state_slots == nullptr) && (desc->workspace != nullptr) &&
      (desc->conv_kernel == 4) && (desc->k_head_dim == 128) &&
      (desc->v_head_dim == 128) && (desc->num_tokens >= 64) &&
      (desc->num_tokens >= 64 * desc->num_seqs);

  bool ran_chunked_wy = false;
  if (eligible_chunk) {
    OnecatStatus st_wy = onecat::gdn_detail::try_launch_gdn_chunk_prefill(
        desc, target_dev, cu_stream, StateVK, &ran_chunked_wy);
    if (st_wy != ONECAT_OK) {
      return st_wy;
    }
  }

  if (!ran_chunked_wy) {
    if (desc->conv_kernel == 4 && desc->k_head_dim == 128 &&
        desc->v_head_dim == 128) {
      gdn_fused_delta_fast_kernel<128, 128, 4, StateVK>
          <<<grid, 512, 0, cu_stream>>>(
              qkv_ptr, z_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog_ptr,
              desc->dt_bias, nw_ptr, cst_ro, ssm_ptr, desc->state_slots,
              desc->out_state_slots, desc->query_start_loc, out_ptr,
              desc->num_k_heads, desc->num_v_heads, desc->rms_eps,
              desc->dt_bias_fp32, desc->gemma_norm);
    } else if (!StateVK && desc->conv_kernel == 4 && desc->k_head_dim == 64 &&
               desc->v_head_dim == 64) {
      gdn_fused_delta_fast_kernel<64, 64, 2, false>
          <<<grid, 128, 0, cu_stream>>>(
              qkv_ptr, z_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog_ptr,
              desc->dt_bias, nw_ptr, cst_ro, ssm_ptr, desc->state_slots,
              desc->out_state_slots, desc->query_start_loc, out_ptr,
              desc->num_k_heads, desc->num_v_heads, desc->rms_eps,
              desc->dt_bias_fp32, desc->gemma_norm);
    } else if (!StateVK && desc->conv_kernel == 4 && desc->k_head_dim == 64 &&
               desc->v_head_dim == 128) {
      gdn_fused_delta_fast_kernel<64, 128, 2, false>
          <<<grid, 256, 0, cu_stream>>>(
              qkv_ptr, z_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog_ptr,
              desc->dt_bias, nw_ptr, cst_ro, ssm_ptr, desc->state_slots,
              desc->out_state_slots, desc->query_start_loc, out_ptr,
              desc->num_k_heads, desc->num_v_heads, desc->rms_eps,
              desc->dt_bias_fp32, desc->gemma_norm);
    } else if (!StateVK) {
      const size_t smem_bytes =
          static_cast<size_t>(2 * desc->k_head_dim + 2 * desc->v_head_dim) *
          sizeof(float);
      gdn_fused_delta_general_kernel<<<grid, 128, smem_bytes, cu_stream>>>(
          qkv_ptr, z_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog_ptr, desc->dt_bias,
          nw_ptr, cst_ro, ssm_ptr, desc->state_slots, desc->out_state_slots,
          desc->query_start_loc, out_ptr, desc->num_k_heads, desc->num_v_heads,
          desc->k_head_dim, desc->v_head_dim, desc->conv_kernel, desc->rms_eps,
          desc->dt_bias_fp32, desc->gemma_norm);
    } else {
      onecat::detail::set_last_error(
          "onecat_gdn_forward_vk: requires K=V=128 and conv_kernel=4");
      return ONECAT_ERR_UNSUPPORTED;
    }

    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gdn_forward(delta_rule)");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  if (desc->conv_kernel > 1) {
    const int32_t qkv_dim = 2 * desc->num_k_heads * desc->k_head_dim +
                            desc->num_v_heads * desc->v_head_dim;
    const dim3 ugrid(static_cast<unsigned int>((qkv_dim + 255) / 256),
                     static_cast<unsigned int>(desc->num_seqs));
    gdn_update_conv_state_kernel<<<ugrid, 256, 0, cu_stream>>>(
        qkv_ptr, static_cast<__half*>(desc->conv_state), desc->state_slots,
        desc->out_state_slots, desc->query_start_loc, qkv_dim,
        desc->conv_kernel - 1);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_gdn_forward(update_conv_state)");
  }

  return ONECAT_OK;
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_gdn_split_qkvz_ba(const OnecatGdnSplitDesc* desc,
                                      OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gdn_split_qkvz_ba: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t qkv_dim = desc->qkv_dim;
  const int32_t z_dim = desc->z_dim;
  const int32_t ba_dim = desc->ba_dim;
  if (num_tokens < 0 || qkv_dim < 0 || z_dim < 0 || ba_dim < 0) {
    onecat::detail::set_last_error(
        "onecat_gdn_split_qkvz_ba: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if ((qkv_dim > 0 || z_dim > 0) && desc->mixed_qkvz == nullptr) {
    onecat::detail::set_last_error("onecat_gdn_split_qkvz_ba: null mixed_qkvz");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (z_dim > 0 && desc->out_z == nullptr) {
    onecat::detail::set_last_error("onecat_gdn_split_qkvz_ba: null out_z");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (ba_dim > 0 && (desc->mixed_ba == nullptr || desc->out_b == nullptr ||
                     desc->out_a == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_gdn_split_qkvz_ba: null mixed_ba/out_b/out_a");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  gdn_split_qkvz_ba_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0,
                             cu_stream>>>(
      static_cast<const uint16_t*>(desc->mixed_qkvz),
      static_cast<const uint16_t*>(desc->mixed_ba),
      static_cast<uint16_t*>(desc->out_qkv),
      static_cast<uint16_t*>(desc->out_z), static_cast<uint16_t*>(desc->out_b),
      static_cast<uint16_t*>(desc->out_a), qkv_dim, z_dim, ba_dim);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gdn_split_qkvz_ba");
}

OnecatStatus onecat_gdn_forward(OnecatSession sess,
                                const OnecatGdnStepDesc* desc,
                                OnecatStream stream) {
  return gdn_forward_impl<false>(sess, desc, stream);
}

OnecatStatus onecat_gdn_forward_vk(OnecatSession sess,
                                   const OnecatGdnStepDesc* desc,
                                   OnecatStream stream) {
  return gdn_forward_impl<true>(sess, desc, stream);
}


}  // extern "C"
