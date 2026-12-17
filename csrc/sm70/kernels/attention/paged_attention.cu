// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Unified Flash-V100 Paged Attention Entry,
// Scalar Split-K Decode, Split-K Combine & General Fallback.
// Supports head_dim = 64/128/256 (plus general fallback), arbitrary GQA,
// sliding window, causal/non-causal, FP16 / INT8_PER_TOKEN_HEAD / FP8_E4M3 KV.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env-var
// lookups. Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.

#include "paged_attn_common.cuh"

namespace {

// ============================================================================
// Explicit Register Vectors (NO arrays -> guaranteed LOCAL == 0 on SM70!)
// ============================================================================

template <int kElems>
struct RegVec;

template <>
struct RegVec<2> {
  float v0, v1;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
  }

  __device__ __forceinline__ void load_half(const __half* ptr) {
    const half2 h = *reinterpret_cast<const half2*>(ptr);
    v0 = __low2float(h);
    v1 = __high2float(h);
  }

  template <OnecatKvCodec kCodec>
  __device__ __forceinline__ void load_kv(const void* base, int64_t elem_off,
                                          float kv_scale) {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      const half2 h = __ldg(reinterpret_cast<const half2*>(
          static_cast<const __half*>(base) + elem_off));
      v0 = __low2float(h);
      v1 = __high2float(h);
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const int8_t* p = static_cast<const int8_t*>(base) + elem_off;
      v0 = static_cast<float>(__ldg(p + 0)) * kv_scale;
      v1 = static_cast<float>(__ldg(p + 1)) * kv_scale;
    } else {
      const uint8_t* p = static_cast<const uint8_t*>(base) + elem_off;
      v0 = fp8_e4m3fn_to_f32(__ldg(p + 0)) * kv_scale;
      v1 = fp8_e4m3fn_to_f32(__ldg(p + 1)) * kv_scale;
    }
  }

  __device__ __forceinline__ float dot(const RegVec<2>& o) const {
    return fmaf(v0, o.v0, v1 * o.v1);
  }

  __device__ __forceinline__ void fma_into(float p, const RegVec<2>& v) {
    v0 = fmaf(p, v.v0, v0);
    v1 = fmaf(p, v.v1, v1);
  }

  __device__ __forceinline__ void store_half(__half* ptr, float inv_l) const {
    const half2 h = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
    *reinterpret_cast<half2*>(ptr) = h;
  }

  __device__ __forceinline__ void store_fp32(float* ptr, float inv_l) const {
    ptr[0] = v0 * inv_l;
    ptr[1] = v1 * inv_l;
  }

  __device__ __forceinline__ void store_smem_fp32(float* row, int lane) const {
    const int base = lane * 2;
    row[base + 0] = v0;
    row[base + 1] = v1;
  }
};

template <>
struct RegVec<4> {
  float v0, v1, v2, v3;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
  }

  __device__ __forceinline__ void load_half(const __half* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    v0 = __low2float(h01);
    v1 = __high2float(h01);
    v2 = __low2float(h23);
    v3 = __high2float(h23);
  }

  template <OnecatKvCodec kCodec>
  __device__ __forceinline__ void load_kv(const void* base, int64_t elem_off,
                                          float kv_scale) {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
          static_cast<const __half*>(base) + elem_off));
      const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
      const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
      v0 = __low2float(h01);
      v1 = __high2float(h01);
      v2 = __low2float(h23);
      v3 = __high2float(h23);
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(
          static_cast<const int8_t*>(base) + elem_off));
      const int8_t b0 = static_cast<int8_t>(packed & 0xFFu);
      const int8_t b1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
      const int8_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
      const int8_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
      v0 = static_cast<float>(b0) * kv_scale;
      v1 = static_cast<float>(b1) * kv_scale;
      v2 = static_cast<float>(b2) * kv_scale;
      v3 = static_cast<float>(b3) * kv_scale;
    } else {
      const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(
          static_cast<const uint8_t*>(base) + elem_off));
      v0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed & 0xFFu)) * kv_scale;
      v1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)) *
           kv_scale;
      v2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)) *
           kv_scale;
      v3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)) *
           kv_scale;
    }
  }

  __device__ __forceinline__ float dot(const RegVec<4>& o) const {
    return fmaf(v0, o.v0, fmaf(v1, o.v1, fmaf(v2, o.v2, v3 * o.v3)));
  }

  __device__ __forceinline__ void fma_into(float p, const RegVec<4>& v) {
    v0 = fmaf(p, v.v0, v0);
    v1 = fmaf(p, v.v1, v1);
    v2 = fmaf(p, v.v2, v2);
    v3 = fmaf(p, v.v3, v3);
  }

  __device__ __forceinline__ void store_half(__half* ptr, float inv_l) const {
    const half2 h01 = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
    const half2 h23 = __floats2half2_rn(v2 * inv_l, v3 * inv_l);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int*>(&h01);
    out.y = *reinterpret_cast<const unsigned int*>(&h23);
    *reinterpret_cast<uint2*>(ptr) = out;
  }

  __device__ __forceinline__ void store_fp32(float* ptr, float inv_l) const {
    ptr[0] = v0 * inv_l;
    ptr[1] = v1 * inv_l;
    ptr[2] = v2 * inv_l;
    ptr[3] = v3 * inv_l;
  }

  __device__ __forceinline__ void store_smem_fp32(float* row, int lane) const {
    const int base = lane * 4;
    row[base + 0] = v0;
    row[base + 1] = v1;
    row[base + 2] = v2;
    row[base + 3] = v3;
  }
};

template <>
struct RegVec<8> {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
  }

  __device__ __forceinline__ void load_half(const __half* ptr) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
    const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
    v0 = __low2float(h01);
    v1 = __high2float(h01);
    v2 = __low2float(h23);
    v3 = __high2float(h23);
    v4 = __low2float(h45);
    v5 = __high2float(h45);
    v6 = __low2float(h67);
    v7 = __high2float(h67);
  }

  template <OnecatKvCodec kCodec>
  __device__ __forceinline__ void load_kv(const void* base, int64_t elem_off,
                                          float kv_scale) {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
          static_cast<const __half*>(base) + elem_off));
      const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
      const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
      const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
      const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
      v0 = __low2float(h01);
      v1 = __high2float(h01);
      v2 = __low2float(h23);
      v3 = __high2float(h23);
      v4 = __low2float(h45);
      v5 = __high2float(h45);
      v6 = __low2float(h67);
      v7 = __high2float(h67);
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
          static_cast<const int8_t*>(base) + elem_off));
      v0 = static_cast<float>(static_cast<int8_t>(packed.x & 0xFFu)) * kv_scale;
      v1 = static_cast<float>(static_cast<int8_t>((packed.x >> 8) & 0xFFu)) *
           kv_scale;
      v2 = static_cast<float>(static_cast<int8_t>((packed.x >> 16) & 0xFFu)) *
           kv_scale;
      v3 = static_cast<float>(static_cast<int8_t>((packed.x >> 24) & 0xFFu)) *
           kv_scale;
      v4 = static_cast<float>(static_cast<int8_t>(packed.y & 0xFFu)) * kv_scale;
      v5 = static_cast<float>(static_cast<int8_t>((packed.y >> 8) & 0xFFu)) *
           kv_scale;
      v6 = static_cast<float>(static_cast<int8_t>((packed.y >> 16) & 0xFFu)) *
           kv_scale;
      v7 = static_cast<float>(static_cast<int8_t>((packed.y >> 24) & 0xFFu)) *
           kv_scale;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(
          static_cast<const uint8_t*>(base) + (elem_off >> 1)));
      onecat::tq4::decode8_h8_f32(packed, kv_scale, v0, v1, v2, v3, v4, v5, v6,
                                  v7);
    } else {
      const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
          static_cast<const uint8_t*>(base) + elem_off));
      v0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.x & 0xFFu)) * kv_scale;
      v1 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 8) & 0xFFu)) *
           kv_scale;
      v2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 16) & 0xFFu)) *
           kv_scale;
      v3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 24) & 0xFFu)) *
           kv_scale;
      v4 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.y & 0xFFu)) * kv_scale;
      v5 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 8) & 0xFFu)) *
           kv_scale;
      v6 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 16) & 0xFFu)) *
           kv_scale;
      v7 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 24) & 0xFFu)) *
           kv_scale;
    }
  }

  __device__ __forceinline__ float dot(const RegVec<8>& o) const {
    const float lo = fmaf(v0, o.v0, fmaf(v1, o.v1, fmaf(v2, o.v2, v3 * o.v3)));
    const float hi = fmaf(v4, o.v4, fmaf(v5, o.v5, fmaf(v6, o.v6, v7 * o.v7)));
    return lo + hi;
  }

  __device__ __forceinline__ void fma_into(float p, const RegVec<8>& v) {
    v0 = fmaf(p, v.v0, v0);
    v1 = fmaf(p, v.v1, v1);
    v2 = fmaf(p, v.v2, v2);
    v3 = fmaf(p, v.v3, v3);
    v4 = fmaf(p, v.v4, v4);
    v5 = fmaf(p, v.v5, v5);
    v6 = fmaf(p, v.v6, v6);
    v7 = fmaf(p, v.v7, v7);
  }

  __device__ __forceinline__ void store_half(__half* ptr, float inv_l) const {
    const half2 h01 = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
    const half2 h23 = __floats2half2_rn(v2 * inv_l, v3 * inv_l);
    const half2 h45 = __floats2half2_rn(v4 * inv_l, v5 * inv_l);
    const half2 h67 = __floats2half2_rn(v6 * inv_l, v7 * inv_l);
    uint4 out;
    out.x = *reinterpret_cast<const unsigned int*>(&h01);
    out.y = *reinterpret_cast<const unsigned int*>(&h23);
    out.z = *reinterpret_cast<const unsigned int*>(&h45);
    out.w = *reinterpret_cast<const unsigned int*>(&h67);
    *reinterpret_cast<uint4*>(ptr) = out;
  }

  __device__ __forceinline__ void store_fp32(float* ptr, float inv_l) const {
    ptr[0] = v0 * inv_l;
    ptr[1] = v1 * inv_l;
    ptr[2] = v2 * inv_l;
    ptr[3] = v3 * inv_l;
    ptr[4] = v4 * inv_l;
    ptr[5] = v5 * inv_l;
    ptr[6] = v6 * inv_l;
    ptr[7] = v7 * inv_l;
  }

  __device__ __forceinline__ void store_smem_fp32(float* row, int lane) const {
    const int base = lane * 8;
    row[base + 0] = v0;
    row[base + 1] = v1;
    row[base + 2] = v2;
    row[base + 3] = v3;
    row[base + 4] = v4;
    row[base + 5] = v5;
    row[base + 6] = v6;
    row[base + 7] = v7;
  }
};

// ============================================================================
// Fast Decode / Verify Path (max_q_len <= 8): Split-K Warp-Cooperative Kernel
// ============================================================================

template <int kHeadDim, OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void flash_v100_paged_decode_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    float* __restrict__ partial_o, float* __restrict__ partial_lse,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t block_size, int32_t sliding_window,
    float softmax_scale, bool is_causal, int32_t num_splits) {
  constexpr int kWarps = 4;
  constexpr int kElems = kHeadDim / 32;

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ alignas(16) float s_o[kWarps][kHeadDim];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t kv_len = seq_lens[seq];
  const int32_t qi = tok - q_start;
  const int32_t q_pos = (kv_len - q_len) + qi;

  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
  int32_t kv_hi = kv_len;
  if (is_causal) {
    kv_hi = min(kv_len, q_pos + 1);
  } else if (sliding_window > 0) {
    kv_hi = min(kv_len, q_pos + sliding_window);
  }

  const int32_t total_kv = max(0, kv_hi - kv_lo);
  const int32_t chunk = (total_kv + num_splits - 1) / num_splits;
  const int32_t split_begin = kv_lo + split_idx * chunk;
  const int32_t split_end = min(kv_hi, split_begin + chunk);

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  // Load query slice into explicit registers (zero spill).
  RegVec<kElems> q_reg;
  q_reg.load_half(
      q + (static_cast<int64_t>(tok) * num_q_heads + q_head) * kHeadDim +
      lane * kElems);

  RegVec<kElems> o_reg;
  o_reg.zero();
  float m_val = -FLT_MAX;
  float l_val = 0.0f;

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t t = split_begin + warp; t < split_end; t += kWarps) {
    const int32_t logical_block = t / block_size;
    if (logical_block < 0 || logical_block >= max_blocks_per_seq) {
      continue;
    }
    const int32_t block_off = t - logical_block * block_size;
    const int32_t phys_block = __ldg(seq_blocks + logical_block);
    if (phys_block < 0) {
      continue;
    }

    const int64_t slot_head =
        (static_cast<int64_t>(phys_block) * block_size + block_off) *
            num_kv_heads +
        kv_head;
    const int64_t elem_off = slot_head * kHeadDim + lane * kElems;

    float k_sc = 1.0f;
    float v_sc = 1.0f;
    if constexpr (kCodec != ONECAT_KV_FP16) {
      k_sc = __ldg(k_scales + slot_head);
      v_sc = __ldg(v_scales + slot_head);
    }

    RegVec<kElems> k_reg;
    k_reg.template load_kv<kCodec>(k_cache, elem_off, k_sc);

    const float qk = warp_reduce_sum(q_reg.dot(k_reg));
    const float score = qk * softmax_scale;

    const float m_new = fmaxf(m_val, score);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_val = l_val * alpha + p;
    o_reg.scale(alpha);

    RegVec<kElems> v_reg;
    v_reg.template load_kv<kCodec>(v_cache, elem_off, v_sc);
    o_reg.fma_into(p, v_reg);
    m_val = m_new;
  }

  // Merge the 4 warps in shared memory.
  if (lane == 0) {
    s_m[warp] = m_val;
    s_l[warp] = l_val;
  }
  o_reg.store_smem_fp32(&s_o[warp][0], lane);
  __syncthreads();

  if (warp == 0) {
    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f) {
        m_all = fmaxf(m_all, s_m[w]);
      }
    }

    float w_sc0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - m_all) : 0.0f;
    float w_sc1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - m_all) : 0.0f;
    float w_sc2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - m_all) : 0.0f;
    float w_sc3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - m_all) : 0.0f;

    const float l_all =
        s_l[0] * w_sc0 + s_l[1] * w_sc1 + s_l[2] * w_sc2 + s_l[3] * w_sc3;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    const int32_t d_base = lane * kElems;
    if (num_splits == 1) {
      __half* out_ptr =
          output +
          (static_cast<int64_t>(tok) * num_q_heads + q_head) * kHeadDim +
          d_base;
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        const int32_t d = d_base + e;
        const float acc = s_o[0][d] * w_sc0 + s_o[1][d] * w_sc1 +
                          s_o[2][d] * w_sc2 + s_o[3][d] * w_sc3;
        out_ptr[e] = __float2half_rn(acc * inv_l);
      }
    } else {
      const int64_t split_row =
          (static_cast<int64_t>(tok) * num_q_heads + q_head) * num_splits +
          split_idx;
      float* po_ptr = partial_o + split_row * kHeadDim + d_base;
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        const int32_t d = d_base + e;
        const float acc = s_o[0][d] * w_sc0 + s_o[1][d] * w_sc1 +
                          s_o[2][d] * w_sc2 + s_o[3][d] * w_sc3;
        po_ptr[e] = acc * inv_l;
      }
      if (lane == 0) {
        partial_lse[split_row] =
            (l_all > 0.0f) ? (m_all + logf(l_all)) : -FLT_MAX;
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void flash_v100_splitk_combine_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_lse,
    __half* __restrict__ output, int32_t num_q_heads, int32_t head_dim,
    int32_t num_splits) {
  __shared__ float s_weights[64];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t row_base =
      (static_cast<int64_t>(tok) * num_q_heads + q_head) * num_splits;

  // Warp-parallel softmax weight reduction over up to 64 splits (2 steps/lane).
  if (tid < 32) {
    const float lse0 =
        (tid < num_splits) ? __ldg(partial_lse + row_base + tid) : -FLT_MAX;
    const float lse1 = ((tid + 32) < num_splits)
                           ? __ldg(partial_lse + row_base + tid + 32)
                           : -FLT_MAX;
    const float v0 = (lse0 > -1e30f) ? lse0 : -FLT_MAX;
    const float v1 = (lse1 > -1e30f) ? lse1 : -FLT_MAX;
    const float m_max = warp_reduce_max(fmaxf(v0, v1));
    const float w0 = (lse0 > -1e30f) ? __expf(lse0 - m_max) : 0.0f;
    const float w1 = (lse1 > -1e30f) ? __expf(lse1 - m_max) : 0.0f;
    const float denom = warp_reduce_sum(w0 + w1);
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (tid < num_splits) {
      s_weights[tid] = w0 * inv_denom;
    }
    if ((tid + 32) < num_splits) {
      s_weights[tid + 32] = w1 * inv_denom;
    }
  }
  __syncthreads();

  __half* out_ptr =
      output + (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;

  if ((head_dim & 1) == 0 &&
      (reinterpret_cast<uintptr_t>(out_ptr) & 3u) == 0u) {
    const int32_t hd2 = head_dim >> 1;
    half2* out_h2 = reinterpret_cast<half2*>(out_ptr);
    for (int32_t d2 = tid; d2 < hd2; d2 += 128) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (int32_t sp = 0; sp < num_splits; ++sp) {
        const float w = s_weights[sp];
        if (w > 0.0f) {
          const float2 pv = __ldg(reinterpret_cast<const float2*>(
              partial_o + (row_base + sp) * head_dim + (d2 << 1)));
          acc0 = fmaf(w, pv.x, acc0);
          acc1 = fmaf(w, pv.y, acc1);
        }
      }
      out_h2[d2] = __floats2half2_rn(acc0, acc1);
    }
  } else {
    for (int32_t d = tid; d < head_dim; d += 128) {
      float acc = 0.0f;
      for (int32_t sp = 0; sp < num_splits; ++sp) {
        const float w = s_weights[sp];
        if (w > 0.0f) {
          acc = fmaf(w, __ldg(partial_o + (row_base + sp) * head_dim + d), acc);
        }
      }
      out_ptr[d] = __float2half_rn(acc);
    }
  }
}


__global__ __launch_bounds__(256, 4) void paged_attn_sigmoid_mul_fallback_kernel(
    __half* __restrict__ inout, const __half* __restrict__ gate,
    int64_t numel) {
  const int64_t vec_n = numel >> 3;
  uint4* xv = reinterpret_cast<uint4*>(inout);
  const uint4* gv = reinterpret_cast<const uint4*>(gate);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vec_n; i += stride) {
    const uint4 x4 = xv[i];
    const uint4 g4 = __ldg(gv + i);
    xv[i] = make_uint4(paged_attn_gate_pair_u32(x4.x, g4.x),
                       paged_attn_gate_pair_u32(x4.y, g4.y),
                       paged_attn_gate_pair_u32(x4.z, g4.z),
                       paged_attn_gate_pair_u32(x4.w, g4.w));
  }
  const int64_t tail = vec_n << 3;
  for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
       i < numel; i += stride) {
    const float xf = __half2float(inout[i]);
    const float gf = __half2float(__ldg(gate + i));
    inout[i] = __float2half_rn(xf * paged_attn_sigmoid_f32(gf));
  }
}

__global__ __launch_bounds__(256, 4) void flash_v100_splitk_combine_fp16_kernel(
    const __half* __restrict__ partial_o, const float* __restrict__ partial_lse,
    __half* __restrict__ output, const __half* __restrict__ gate,
    int32_t num_q_heads, int32_t head_dim, int32_t num_splits,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t num_kv_heads, int32_t sliding_window, bool is_causal,
    int32_t gqa_bm) {
  __shared__ float s_w[256];
  __shared__ float s_wmax[8];
  __shared__ float s_wsum[8];
  __shared__ float s_inv_denom;
  __shared__ float s_red[8][128];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int64_t row_base =
      (static_cast<int64_t>(tok) * num_q_heads + q_head) * num_splits;

  int32_t eff_splits = num_splits;
  if (seq_lens != nullptr && gqa_bm > 0) {
    const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
    const int32_t q_start = query_start_loc[seq];
    const int32_t q_len = query_start_loc[seq + 1] - q_start;
    const int32_t kv_len = seq_lens[seq];
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t num_group_queries = q_len * gqa_ratio;
    const int32_t qi = tok - q_start;
    const int32_t gq = qi * gqa_ratio + (q_head % gqa_ratio);
    const int32_t q_tile_base = (gq / gqa_bm) * gqa_bm;
    const int32_t gq_tile_end = min(num_group_queries, q_tile_base + gqa_bm);
    const int32_t qi_min = q_tile_base / gqa_ratio;
    const int32_t qi_max = (gq_tile_end - 1) / gqa_ratio;
    const int32_t prefix_len = kv_len - q_len;
    const int32_t q_pos_min = prefix_len + qi_min;
    const int32_t q_pos_max = prefix_len + qi_max;
    const int32_t tile_kv_lo =
        (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
    int32_t tile_kv_hi = kv_len;
    if (is_causal) {
      tile_kv_hi = min(kv_len, q_pos_max + 1);
    } else if (sliding_window > 0) {
      tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
    }
    const int32_t total_kv = max(0, tile_kv_hi - tile_kv_lo);
    eff_splits = flash_v100_2cta_active_splits(total_kv, num_splits);
  }

  float inv_denom = 0.0f;
  if (eff_splits <= 32) {
    // Fast single-warp LSE softmax: 1 __syncthreads(), zero compaction!
    if (warp == 0) {
      const float v = (lane < eff_splits)
                          ? __ldg(partial_lse + row_base + lane)
                          : -FLT_MAX;
      const float valid_v = (v > -1e30f) ? v : -FLT_MAX;
      const float m_max = warp_reduce_max(valid_v);
      const float w0 = (valid_v > -1e30f) ? __expf(valid_v - m_max) : 0.0f;
      const float denom = warp_reduce_sum(w0);
      if (lane < eff_splits) {
        s_w[lane] = w0;
      }
      if (lane == 0) {
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
      }
    }
    __syncthreads();
    inv_denom = s_inv_denom;
  } else {
    // Register-resident 2-barrier LSE softmax (zero serial compaction loop!).
    float v_reg = -FLT_MAX;
    float local_max = -FLT_MAX;
    if (tid < eff_splits) {
      v_reg = __ldg(partial_lse + row_base + tid);
      if (v_reg > -1e30f) {
        local_max = v_reg;
      }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
      s_wmax[warp] = local_max;
    }
    __syncthreads();

    const float m_max =
        fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
              fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));

    float local_sum = 0.0f;
    if (tid < eff_splits) {
      const float w = (v_reg > -1e30f) ? __expf(v_reg - m_max) : 0.0f;
      s_w[tid] = w;
      local_sum = w;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
      s_wsum[warp] = local_sum;
    }
    __syncthreads();

    const float denom =
        ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
        ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }

  const int64_t row_elem_base =
      (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;
  __half* out_ptr = output + row_elem_base;
  const __half* gate_ptr = (gate != nullptr) ? (gate + row_elem_base) : nullptr;

  if (head_dim == 256 && gridDim.z == 8u) {
    // 8-chunk D=256 combine (32 dims/CTA -> 240 CTAs = 3.0 CTAs/SM for 6x5,
    // 48 CTAs for 6x1!): 64 sub-groups x 4 lanes x uint4 (64B = two 32B
    // sectors, <= 4 iters for 240 splits!), 0-way bank-conflict s_red[8][32]!
    const int32_t chunk_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t chunk_off = chunk_idx * 32;
    const int32_t sub_group = tid >> 2;  // 0..63
    const int32_t sub_lane = tid & 3;    // 0..3
    const uint4* po_u4 = reinterpret_cast<const uint4*>(partial_o);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int32_t sp = sub_group; sp < eff_splits; sp += 64) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const uint4 pv =
            __ldg(po_u4 + (row_base + sp) * 32 + chunk_idx * 4 + sub_lane);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.y));
        const float2 f2 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.z));
        const float2 f3 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.w));
        a0 = fmaf(w, f0.x, a0);
        a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f1.x, a2);
        a3 = fmaf(w, f1.y, a3);
        a4 = fmaf(w, f2.x, a4);
        a5 = fmaf(w, f2.y, a5);
        a6 = fmaf(w, f3.x, a6);
        a7 = fmaf(w, f3.y, a7);
      }
    }
    auto shfl_sum8 = [](float v) -> float {
      v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      return v;
    };
    a0 = shfl_sum8(a0); a1 = shfl_sum8(a1); a2 = shfl_sum8(a2); a3 = shfl_sum8(a3);
    a4 = shfl_sum8(a4); a5 = shfl_sum8(a5); a6 = shfl_sum8(a6); a7 = shfl_sum8(a7);
    if (lane < 4) {
      const int32_t col = lane * 8;
      s_red[warp][col + 0] = a0; s_red[warp][col + 1] = a1;
      s_red[warp][col + 2] = a2; s_red[warp][col + 3] = a3;
      s_red[warp][col + 4] = a4; s_red[warp][col + 5] = a5;
      s_red[warp][col + 6] = a6; s_red[warp][col + 7] = a7;
    }
    __syncthreads();

    if (tid < 32) {
      const float tot =
          (((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
           ((s_red[4][tid] + s_red[5][tid]) +
            (s_red[6][tid] + s_red[7][tid]))) *
          inv_denom;
      if (gate_ptr != nullptr) {
        out_ptr[chunk_off + tid] =
            paged_attn_apply_gate_f32(tot, __ldg(gate_ptr + chunk_off + tid));
      } else {
        out_ptr[chunk_off + tid] = __float2half_rn(tot);
      }
    }
  } else if (head_dim == 256 && gridDim.z == 4u) {
    // 4-chunk D=256 combine (64 dims/CTA): 32 sub-groups x 8 lanes x uint4.
    const int32_t chunk_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t chunk_off = chunk_idx * 64;
    const int32_t sub_group = tid >> 3;  // 0..31
    const int32_t sub_lane = tid & 7;    // 0..7
    const uint4* po_u4 = reinterpret_cast<const uint4*>(partial_o);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int32_t sp = sub_group; sp < eff_splits; sp += 32) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const uint4 pv =
            __ldg(po_u4 + (row_base + sp) * 32 + chunk_idx * 8 + sub_lane);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.y));
        const float2 f2 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.z));
        const float2 f3 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.w));
        a0 = fmaf(w, f0.x, a0);
        a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f1.x, a2);
        a3 = fmaf(w, f1.y, a3);
        a4 = fmaf(w, f2.x, a4);
        a5 = fmaf(w, f2.y, a5);
        a6 = fmaf(w, f3.x, a6);
        a7 = fmaf(w, f3.y, a7);
      }
    }
    auto shfl_sum4 = [](float v) -> float {
      v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      return v;
    };
    a0 = shfl_sum4(a0); a1 = shfl_sum4(a1); a2 = shfl_sum4(a2); a3 = shfl_sum4(a3);
    a4 = shfl_sum4(a4); a5 = shfl_sum4(a5); a6 = shfl_sum4(a6); a7 = shfl_sum4(a7);
    if (lane < 8) {
      const int32_t col = lane * 8;
      s_red[warp][col + 0] = a0; s_red[warp][col + 1] = a1;
      s_red[warp][col + 2] = a2; s_red[warp][col + 3] = a3;
      s_red[warp][col + 4] = a4; s_red[warp][col + 5] = a5;
      s_red[warp][col + 6] = a6; s_red[warp][col + 7] = a7;
    }
    __syncthreads();

    if (tid < 64) {
      const float tot =
          (((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
           ((s_red[4][tid] + s_red[5][tid]) +
            (s_red[6][tid] + s_red[7][tid]))) *
          inv_denom;
      if (gate_ptr != nullptr) {
        out_ptr[chunk_off + tid] =
            paged_attn_apply_gate_f32(tot, __ldg(gate_ptr + chunk_off + tid));
      } else {
        out_ptr[chunk_off + tid] = __float2half_rn(tot);
      }
    }
  } else if (head_dim == 128) {
    // 1 warp = 32 lanes x 4 halves (uint2) = full 128-dim vector!
    const uint2* po_u2 = reinterpret_cast<const uint2*>(partial_o);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t sp = warp; sp < eff_splits; sp += 8) {
      const float w = s_w[sp];
      if (w > 0.0f) {
        const uint2 pv = __ldg(po_u2 + (row_base + sp) * 32 + lane);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&pv.y));
        a0 = fmaf(w, f0.x, a0);
        a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f1.x, a2);
        a3 = fmaf(w, f1.y, a3);
      }
    }
    const int32_t col = lane * 4;
    s_red[warp][col + 0] = a0;
    s_red[warp][col + 1] = a1;
    s_red[warp][col + 2] = a2;
    s_red[warp][col + 3] = a3;
    __syncthreads();

    if (tid < 128) {
      const float tot =
          (((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
           ((s_red[4][tid] + s_red[5][tid]) +
            (s_red[6][tid] + s_red[7][tid]))) *
          inv_denom;
      if (gate_ptr != nullptr) {
        out_ptr[tid] = paged_attn_apply_gate_f32(tot, __ldg(gate_ptr + tid));
      } else {
        out_ptr[tid] = __float2half_rn(tot);
      }
    }
  } else {
    const int32_t hd2 = head_dim >> 1;
    const half2* po_h2 = reinterpret_cast<const half2*>(partial_o);
    half2* out_h2 = reinterpret_cast<half2*>(out_ptr);
    for (int32_t d2 = tid; d2 < hd2; d2 += 256) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (int32_t sp = 0; sp < eff_splits; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) {
          const float2 pv =
              __half22float2(__ldg(po_h2 + (row_base + sp) * hd2 + d2));
          acc0 = fmaf(w, pv.x, acc0);
          acc1 = fmaf(w, pv.y, acc1);
        }
      }
      acc0 *= inv_denom;
      acc1 *= inv_denom;
      if (gate_ptr != nullptr) {
        out_h2[d2] = __halves2half2(
            paged_attn_apply_gate_f32(acc0, __ldg(gate_ptr + d2 * 2)),
            paged_attn_apply_gate_f32(acc1, __ldg(gate_ptr + d2 * 2 + 1)));
      } else {
        out_h2[d2] = __floats2half2_rn(acc0, acc1);
      }
    }
  }
}


// ============================================================================
// General Fallback Kernel (Arbitrary head_dim, Zero Local Memory)
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void flash_v100_paged_general_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, int32_t block_size,
    int32_t sliding_window, float softmax_scale, bool is_causal) {
  extern __shared__ float s_mem[];  // [2 * head_dim]
  __shared__ float s_warp[4];

  float* s_q = s_mem;
  float* s_o = s_mem + head_dim;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t q_head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  const int32_t kv_len = seq_lens[seq];
  const int32_t qi = tok - q_start;
  const int32_t q_pos = (kv_len - q_len) + qi;

  const int32_t kv_lo =
      (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
  int32_t kv_hi = kv_len;
  if (is_causal) {
    kv_hi = min(kv_len, q_pos + 1);
  } else if (sliding_window > 0) {
    kv_hi = min(kv_len, q_pos + sliding_window);
  }

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  const __half* q_ptr =
      q + (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_q[d] = __half2float(q_ptr[d]);
    s_o[d] = 0.0f;
  }
  __syncthreads();

  float m_val = -FLT_MAX;
  float l_val = 0.0f;
  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t t = kv_lo; t < kv_hi; ++t) {
    const int32_t logical_block = t / block_size;
    if (logical_block < 0 || logical_block >= max_blocks_per_seq) {
      continue;
    }
    const int32_t block_off = t - logical_block * block_size;
    const int32_t phys_block = __ldg(seq_blocks + logical_block);
    if (phys_block < 0) {
      continue;
    }

    const int64_t slot_head =
        (static_cast<int64_t>(phys_block) * block_size + block_off) *
            num_kv_heads +
        kv_head;
    const int64_t base_off = slot_head * head_dim;
    float k_sc = 1.0f;
    float v_sc = 1.0f;
    if constexpr (kCodec != ONECAT_KV_FP16) {
      k_sc = __ldg(k_scales + slot_head);
      v_sc = __ldg(v_scales + slot_head);
    }

    float partial = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      float kv = 0.0f;
      if constexpr (kCodec == ONECAT_KV_FP16) {
        kv = __half2float(
            __ldg(static_cast<const __half*>(k_cache) + base_off + d));
      } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        kv = static_cast<float>(
                 __ldg(static_cast<const int8_t*>(k_cache) + base_off + d)) *
             k_sc;
      } else {
        kv = fp8_e4m3fn_to_f32(
                 __ldg(static_cast<const uint8_t*>(k_cache) + base_off + d)) *
             k_sc;
      }
      partial = fmaf(s_q[d], kv, partial);
    }

    partial = warp_reduce_sum(partial);
    if (lane == 0) {
      s_warp[warp] = partial;
    }
    __syncthreads();

    const float dot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    const float score = dot * softmax_scale;
    const float m_new = fmaxf(m_val, score);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;

    for (int32_t d = tid; d < head_dim; d += 128) {
      float vv = 0.0f;
      if constexpr (kCodec == ONECAT_KV_FP16) {
        vv = __half2float(
            __ldg(static_cast<const __half*>(v_cache) + base_off + d));
      } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        vv = static_cast<float>(
                 __ldg(static_cast<const int8_t*>(v_cache) + base_off + d)) *
             v_sc;
      } else {
        vv = fp8_e4m3fn_to_f32(
                 __ldg(static_cast<const uint8_t*>(v_cache) + base_off + d)) *
             v_sc;
      }
      s_o[d] = fmaf(p, vv, s_o[d] * alpha);
    }
    __syncthreads();
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __half* out_ptr =
      output + (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    out_ptr[d] = __float2half_rn(s_o[d] * inv_l);
  }
}

// ============================================================================
// Host Dispatch Helpers
// ============================================================================

template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus dispatch_paged_attn_dim_codec(OnecatSession sess,
                                           const OnecatPagedAttnDesc* desc,
                                           const __half* gate,
                                           bool& gate_applied,
                                           cudaStream_t cu_stream) {
  gate_applied = (gate == nullptr);
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int64_t max_group_queries64 =
      static_cast<int64_t>(desc->max_q_len) * gqa_ratio;
  if constexpr (kHeadDim == 256 && kCodec != ONECAT_KV_TQ4_NC) {
    // Route small-grid D=256 tail prefill chunks (e.g. 16-tok tail at 128K KV)
    // to multi-CTA Split-K GQA decode so all 80 V100 SMs stay saturated instead
    // of stalling on 1-8 prefill CTAs.
    const int64_t prefill_q_tiles = (max_group_queries64 + 63) / 64;
    const int64_t prefill_ctas = static_cast<int64_t>(desc->num_seqs) *
                                 desc->num_kv_heads * prefill_q_tiles;
    const bool use_2cta_tail_prefill =
        (desc->max_q_len > 8) &&
        ((desc->max_q_len <= 32 && desc->max_kv_len >= 512) ||
         (desc->max_q_len <= 64 && desc->max_kv_len >= 4096 &&
          desc->workspace != nullptr)) &&
        (prefill_ctas <= 8) && (max_group_queries64 >= 4);
    if (use_2cta_tail_prefill) {
      return onecat::paged_attn_detail::launch_paged_gqa_decode_2cta(
          desc, gate, gate_applied, cu_stream);
    }
  }
  if (desc->max_q_len <= 8) {
    const int32_t max_group_queries = static_cast<int32_t>(max_group_queries64);

    if (max_group_queries >= 4) {
      if constexpr (kHeadDim == 256 && kCodec != ONECAT_KV_TQ4_NC) {
        return onecat::paged_attn_detail::launch_paged_gqa_decode_2cta(
            desc, gate, gate_applied, cu_stream);
      } else if constexpr (kHeadDim != 256) {
        return onecat::paged_attn_detail::launch_paged_gqa_decode(
            desc, gate, gate_applied, cu_stream);
      }
    }

    // Fast MHA / tiny-group Decode Path with adaptive Split-K.
    int32_t num_splits = 1;
    float* partial_o = nullptr;
    float* partial_lse = nullptr;

    if (desc->workspace != nullptr && desc->max_kv_len >= 256) {
      const int64_t base_blocks =
          static_cast<int64_t>(desc->num_tokens) * desc->num_q_heads;
      const int32_t target_waves = 320;  // 4 waves x 80 SMs on V100
      int32_t desired =
          static_cast<int32_t>((target_waves + base_blocks - 1) /
                               (base_blocks > 0 ? base_blocks : 1));
      const int32_t max_by_len = desc->max_kv_len / 128;
      if (desired > max_by_len) desired = max_by_len;
      if (desired > 32) desired = 32;
      if (desired < 1) desired = 1;

      const size_t bytes_per_split = static_cast<size_t>(base_blocks) *
                                     static_cast<size_t>(kHeadDim + 1) *
                                     sizeof(float);
      // Reserve 256B alignment between partial_o and partial_lse.
      while (desired > 1) {
        const size_t po_bytes = (static_cast<size_t>(base_blocks) * desired *
                                     kHeadDim * sizeof(float) +
                                 255u) &
                                ~static_cast<size_t>(255u);
        const size_t lse_bytes =
            static_cast<size_t>(base_blocks) * desired * sizeof(float);
        if (po_bytes + lse_bytes <= desc->workspace_bytes) {
          num_splits = desired;
          partial_o = static_cast<float*>(desc->workspace);
          partial_lse = reinterpret_cast<float*>(
              static_cast<uint8_t*>(desc->workspace) + po_bytes);
          break;
        }
        desired /= 2;
      }
      (void)bytes_per_split;
    }

    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(desc->num_q_heads),
                    static_cast<unsigned int>(num_splits));
    flash_v100_paged_decode_kernel<kHeadDim, kCodec>
        <<<grid, 128, 0, cu_stream>>>(
            static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
            static_cast<const float*>(desc->k_scales),
            static_cast<const float*>(desc->v_scales), desc->block_table,
            desc->seq_lens, desc->query_start_loc,
            static_cast<__half*>(desc->output), partial_o, partial_lse,
            desc->num_seqs, desc->max_blocks_per_seq, desc->num_q_heads,
            desc->num_kv_heads, desc->block_size, desc->sliding_window,
            desc->softmax_scale, desc->is_causal, num_splits);

    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_paged_attention(decode)");
    if (st != ONECAT_OK) {
      return st;
    }

    if (num_splits > 1) {
      const dim3 cgrid(static_cast<unsigned int>(desc->num_q_heads),
                       static_cast<unsigned int>(desc->num_tokens));
      flash_v100_splitk_combine_kernel<<<cgrid, 128, 0, cu_stream>>>(
          partial_o, partial_lse, static_cast<__half*>(desc->output),
          desc->num_q_heads, kHeadDim, num_splits);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_paged_attention(splitk_combine)");
    }
    return ONECAT_OK;
  }

  // Fast Prefill Path (max_q_len > 8): Volta SM70 HMMA884 Flash-V100 Prefill.
  if constexpr (kHeadDim == 256) {
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    bool ran_fast_prefix = false;
    OnecatStatus pst = onecat::paged_attn_detail::try_launch_paged_prefill_d256(
        sess, desc, cur_dev, cu_stream, ran_fast_prefix);
    if (pst != ONECAT_OK) {
      return pst;
    }
    if (ran_fast_prefix) {
      return ONECAT_OK;
    }
    return onecat::paged_attn_detail::launch_paged_prefill(desc, cur_dev,
                                                           cu_stream);
  }
  return onecat::paged_attn_detail::launch_paged_prefill(desc, 0, cu_stream);
}

template <OnecatKvCodec kCodec>
OnecatStatus dispatch_paged_attn_codec(OnecatSession sess,
                                       const OnecatPagedAttnDesc* desc,
                                       const __half* gate,
                                       cudaStream_t cu_stream) {
  bool gate_applied = (gate == nullptr);
  OnecatStatus st = ONECAT_OK;
  if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    if (desc->head_dim != 256) {
      onecat::detail::set_last_error(
          "onecat_paged_attention: ONECAT_KV_TQ4_NC requires head_dim==256");
      return ONECAT_ERR_UNSUPPORTED;
    }
    st = dispatch_paged_attn_dim_codec<256, kCodec>(sess, desc, gate,
                                                    gate_applied, cu_stream);
  } else {
    switch (desc->head_dim) {
      case 64:
        st = dispatch_paged_attn_dim_codec<64, kCodec>(sess, desc, gate,
                                                       gate_applied, cu_stream);
        break;
      case 128:
        st = dispatch_paged_attn_dim_codec<128, kCodec>(
            sess, desc, gate, gate_applied, cu_stream);
        break;
      case 256:
        st = dispatch_paged_attn_dim_codec<256, kCodec>(
            sess, desc, gate, gate_applied, cu_stream);
        break;
      default: {
        const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                        static_cast<unsigned int>(desc->num_q_heads));
        const size_t smem_bytes =
            static_cast<size_t>(desc->head_dim) * 2u * sizeof(float);
        flash_v100_paged_general_kernel<kCodec>
            <<<grid, 128, smem_bytes, cu_stream>>>(
                static_cast<const __half*>(desc->q), desc->k_cache,
                desc->v_cache, static_cast<const float*>(desc->k_scales),
                static_cast<const float*>(desc->v_scales), desc->block_table,
                desc->seq_lens, desc->query_start_loc,
                static_cast<__half*>(desc->output), desc->num_seqs,
                desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
                desc->head_dim, desc->block_size, desc->sliding_window,
                desc->softmax_scale, desc->is_causal);
        st = onecat::detail::check_cuda(cudaGetLastError(),
                                        "onecat_paged_attention(general)");
        break;
      }
    }
  }
  if (st == ONECAT_OK && gate != nullptr && !gate_applied) {
    const int64_t numel = static_cast<int64_t>(desc->num_tokens) *
                          desc->num_q_heads * desc->head_dim;
    const int64_t vec_n = numel >> 3;
    const int blocks = static_cast<int>(
        std::min<int64_t>(std::max<int64_t>(1, (vec_n + 255) / 256), 65535));
    paged_attn_sigmoid_mul_fallback_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<__half*>(desc->output), gate, numel);
    st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_paged_attention_gated_fp16(gate_fallback)");
  }
  return st;
}

OnecatStatus paged_attention_entry(OnecatSession sess,
                                   const OnecatPagedAttnDesc* desc,
                                   const void* gate, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_paged_attention: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->num_q_heads <= 0 ||
      desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0 || desc->head_dim <= 0 ||
      desc->block_size <= 0 || desc->max_blocks_per_seq <= 0) {
    onecat::detail::set_last_error(
        "onecat_paged_attention: invalid shape or GQA parameters");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->seq_lens == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_paged_attention: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_paged_attention: quantized KV codec requires scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* gate_h = static_cast<const __half*>(gate);
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_paged_attn_codec<ONECAT_KV_FP16>(sess, desc, gate_h,
                                                       cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_paged_attn_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          sess, desc, gate_h, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_paged_attn_codec<ONECAT_KV_FP8_E4M3>(sess, desc, gate_h,
                                                           cu_stream);
    case ONECAT_KV_TQ4_NC:
      return dispatch_paged_attn_codec<ONECAT_KV_TQ4_NC>(sess, desc, gate_h,
                                                         cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus launch_splitk_combine_fp16(
    const __half* partial_o, const float* partial_lse, __half* output,
    const __half* gate, int32_t num_tokens, int32_t num_q_heads,
    int32_t head_dim, int32_t num_splits, const int32_t* seq_lens,
    const int32_t* query_start_loc, int32_t num_seqs, int32_t num_kv_heads,
    int32_t sliding_window, bool is_causal, int32_t gqa_bm, unsigned int grid_z,
    cudaStream_t cu_stream) {
  const dim3 cgrid(static_cast<unsigned int>(num_q_heads),
                   static_cast<unsigned int>(num_tokens), grid_z);
  flash_v100_splitk_combine_fp16_kernel<<<cgrid, 256, 0, cu_stream>>>(
      partial_o, partial_lse, output, gate, num_q_heads, head_dim, num_splits,
      seq_lens, query_start_loc, num_seqs, num_kv_heads, sliding_window,
      is_causal, gqa_bm);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(splitk_combine_fp16)");
}

}  // namespace onecat::paged_attn_detail

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_paged_attention(OnecatSession sess,
                                    const OnecatPagedAttnDesc* desc,
                                    OnecatStream stream) {
  return paged_attention_entry(sess, desc, nullptr, stream);
}

OnecatStatus onecat_paged_attention_gated_fp16(OnecatSession sess,
                                               const OnecatPagedAttnDesc* desc,
                                               const void* gate,
                                               OnecatStream stream) {
  return paged_attention_entry(sess, desc, gate, stream);
}

}  // extern "C"
